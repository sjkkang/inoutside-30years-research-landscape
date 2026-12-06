#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
04_visualize_bertopic_custom.py (aka 04_c)

기존 04_visualize_bertopic_patched.py의 IO/유틸을 재사용해서
추가 시각화(커스텀 분석표/추세/통계/특수 그래프 등)만 별도로 생성한다.

사용 예:
  python src/04_visualize_bertopic_custom.py
  python src/04_visualize_bertopic_custom.py --run_dir data_processed/runs/papers_YYYYMMDD_HHMMSS
  python src/04_visualize_bertopic_custom.py --early 1 20 --late 41 59 --top_k 20
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Tuple, Dict, Any, List

import pandas as pd
import plotly.graph_objects as go

import numpy as np
import math

try:
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler
except Exception:  # sklearn optional
    KMeans = None  # type: ignore
    StandardScaler = None  # type: ignore

try:
    import networkx as nx
except Exception:  # networkx optional
    nx = None  # type: ignore

import importlib.util
from topic_visual_style import build_topic_color_map, color_for_topic_id

def load_base_module():
    base_path = Path(__file__).resolve().parent / "04_visualize_bertopic_patched.py"
    if not base_path.exists():
        raise FileNotFoundError(f"Base script not found: {base_path}")

    spec = importlib.util.spec_from_file_location("viz_base", str(base_path))
    if spec is None or spec.loader is None:
        raise RuntimeError("Failed to create import spec for base module")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[attr-defined]
    return module


def load_04b_module():
    src_04b = Path(__file__).resolve().parent / "04_b_visualize_subtopic.py"
    if not src_04b.exists():
        raise FileNotFoundError(f"04_b script not found: {src_04b}")

    spec = importlib.util.spec_from_file_location("viz_04b", str(src_04b))
    if spec is None or spec.loader is None:
        raise RuntimeError("Failed to create import spec for 04_b module")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[attr-defined]
    return module


base = load_base_module()
base_04b = load_04b_module()

RUNTIME_USE_CUSTOM_TOPIC_SETTINGS: bool = True

# Single source of truth: 04_b 설정을 그대로 사용
TOPIC_CUSTOM_NAME_OVERRIDES: Dict[int, str] = dict(
    getattr(base_04b, "TOPIC_CUSTOM_NAME_OVERRIDES", {})
)
TOPIC_CUSTOM_COLOR_OVERRIDES: Dict[int, str] = dict(
    getattr(
        base_04b,
        "TOPIC_CUSTOM_COLOR_OVERRIDES",
        build_topic_color_map(sorted(TOPIC_CUSTOM_NAME_OVERRIDES.keys())),
    )
)


def apply_custom_topic_names(topic_summary: pd.DataFrame) -> pd.DataFrame:
    """Apply TOPIC_CUSTOM_NAME_OVERRIDES to topic_summary.

    This updates both `CustomName` and `Name` so downstream code that uses
    `base.pick_name_col(topic_summary)` will pick up the custom names.
    """
    if topic_summary is None or topic_summary.empty:
        return topic_summary
    if not RUNTIME_USE_CUSTOM_TOPIC_SETTINGS:
        return topic_summary
    if "Topic" not in topic_summary.columns:
        return topic_summary

    df = topic_summary.copy()

    # Ensure columns exist
    if "CustomName" not in df.columns:
        df["CustomName"] = ""
    if "Name" not in df.columns:
        df["Name"] = df["CustomName"].fillna("").astype(str)

    def _override_name(row) -> str:
        try:
            tid = int(row["Topic"])
        except Exception:
            return str(row.get("CustomName", "") or row.get("Name", ""))
        return TOPIC_CUSTOM_NAME_OVERRIDES.get(
            tid,
            str(row.get("CustomName", "") or row.get("Name", "")),
        )

    df["CustomName"] = df.apply(_override_name, axis=1).fillna("").astype(str)
    df["Name"] = df["CustomName"]  # enforce downstream name usage
    return df


def _topic_color_map_for_summary(topic_summary: pd.DataFrame, papers_df: pd.DataFrame | None = None) -> Dict[int, str]:
    topic_ids: List[int] = sorted(TOPIC_CUSTOM_NAME_OVERRIDES.keys()) if RUNTIME_USE_CUSTOM_TOPIC_SETTINGS else []
    if topic_summary is not None and (not topic_summary.empty) and "Topic" in topic_summary.columns:
        for v in topic_summary["Topic"].tolist():
            try:
                tid = int(v)
            except Exception:
                continue
            if tid >= 0:
                topic_ids.append(tid)

    if (not topic_ids) and papers_df is not None and (not papers_df.empty) and "topic_id" in papers_df.columns:
        for v in papers_df["topic_id"].tolist():
            try:
                tid = int(v)
            except Exception:
                continue
            if tid >= 0:
                topic_ids.append(tid)

    mp = build_topic_color_map(topic_ids)
    if RUNTIME_USE_CUSTOM_TOPIC_SETTINGS:
        mp.update(TOPIC_CUSTOM_COLOR_OVERRIDES)
    return mp

def resolve_topics_inputs(run_dir: Path):
    summary_csv = run_dir / "topic_summary.csv"
    if not summary_csv.exists():
        raise FileNotFoundError(f"topic_summary.csv not found in {run_dir}")

    candidates = [
        ("papers", run_dir / "papers_with_topics.jsonl"),
        ("chunks", run_dir / "chunks_with_topics.jsonl"),
        ("sections", run_dir / "sections_with_topics.jsonl"),
    ]
    for mode, p in candidates:
        if p.exists():
            return p, summary_csv, mode

    raise FileNotFoundError(
        "No *_with_topics.jsonl found. Expected papers_with_topics.jsonl / chunks_with_topics.jsonl / sections_with_topics.jsonl"
    )


def _safe_int(x) -> int | None:
    try:
        if x is None:
            return None
        s = str(x).strip()
        if not s:
            return None
        if re.fullmatch(r"\d+(\.0+)?", s):
            return int(float(s))
        s2 = "".join(ch for ch in s if ch.isdigit())
        return int(s2) if s2 else None
    except Exception:
        return None


def _find_paper_id_col(df: pd.DataFrame) -> str | None:
    for c in ("paper_id", "doc_id", "id", "paperId", "paper"):
        if c in df.columns:
            return c
    return None


def aggregate_chunks_to_papers_normalized(chunks_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate chunk assignments to paper-normalized long-form rows.

    Output rows: (paper_id, topic_id, weight, ...meta)
    where each paper has sum(weight)=1 over non-outlier topics.
    """
    if chunks_df is None or chunks_df.empty:
        return chunks_df
    if "topic_id" not in chunks_df.columns:
        raise ValueError("chunks_df에 topic_id 컬럼이 없습니다.")

    pid_col = _find_paper_id_col(chunks_df)
    if pid_col is None:
        raise ValueError("chunks_df에 paper_id 계열 컬럼이 없습니다. paper 집계를 하려면 paper_id가 필요합니다.")

    df = chunks_df.copy()
    df[pid_col] = df[pid_col].astype(str)
    df["topic_id"] = pd.to_numeric(df["topic_id"], errors="coerce")
    df = df.dropna(subset=[pid_col, "topic_id"]).copy()
    df["topic_id"] = df["topic_id"].astype(int)
    df = df[df["topic_id"] >= 0].copy()
    if df.empty:
        return pd.DataFrame(columns=["paper_id", "topic_id", "weight"])

    valid_topic_ids = set(df["topic_id"].astype(int).unique().tolist())
    has_soft = "top_topics" in df.columns

    keep_first = [
        "title", "paper_title", "paperTitle",
        "year", "issue_year", "issue_no_num", "issue_no",
        "corner_tag_norm", "issue_role", "function_label",
    ]
    cols_present = [c for c in keep_first if c in df.columns]

    meta = (
        df.sort_values([pid_col])
          .groupby(pid_col)[cols_present]
          .agg(lambda x: x.dropna().iloc[0] if len(x.dropna()) else (x.iloc[0] if len(x) else None))
          .reset_index()
          .rename(columns={pid_col: "paper_id"})
    )

    rows = []

    if has_soft:
        def _iter_top_topics(v):
            return v if isinstance(v, list) else []

        n_chunks_map = df.groupby(pid_col).size().to_dict()
        hard_backoff = 0.02

        for pid, sub in df.groupby(pid_col):
            acc = {}
            hard_vc = sub["topic_id"].value_counts()
            hard_total = float(hard_vc.sum())
            hard_dist = {}
            if hard_total > 0:
                hard_dist = {int(tid): float(cnt) / hard_total for tid, cnt in hard_vc.items()}

            for _, r in sub.iterrows():
                for item in _iter_top_topics(r.get("top_topics")):
                    try:
                        tid = int(item.get("topic_id"))
                        pr = float(item.get("prob"))
                    except Exception:
                        continue
                    if tid < 0:
                        continue
                    if tid not in valid_topic_ids:
                        continue
                    acc[tid] = acc.get(tid, 0.0) + pr

            denom = float(n_chunks_map.get(pid, len(sub)) or 1)
            if denom <= 0:
                denom = 1.0
            for tid in list(acc.keys()):
                acc[tid] = acc[tid] / denom

            if hard_dist:
                for tid in hard_dist.keys():
                    if tid not in acc:
                        acc[tid] = 0.0

            soft_total = float(sum(acc.values()))
            if soft_total > 0 and hard_dist:
                for tid in list(acc.keys()):
                    soft_w = float(acc.get(tid, 0.0)) / soft_total
                    hard_w = float(hard_dist.get(tid, 0.0))
                    acc[tid] = (1.0 - hard_backoff) * soft_w + hard_backoff * hard_w
            elif soft_total <= 0 and hard_dist:
                acc = dict(hard_dist)

            total = float(sum(acc.values()))
            if total <= 0:
                continue

            for tid, w in acc.items():
                rows.append({"paper_id": str(pid), "topic_id": int(tid), "weight": float(w) / total})
    else:
        for pid, sub in df.groupby(pid_col):
            vc = sub["topic_id"].value_counts()
            total = float(vc.sum())
            if total <= 0:
                continue
            for tid, cnt in vc.items():
                rows.append({"paper_id": str(pid), "topic_id": int(tid), "weight": float(cnt) / total})

    out = pd.DataFrame(rows)
    if out.empty:
        return out
    return out.merge(meta, on="paper_id", how="left")


def restore_issue_no_num_from_chunks(agg_df: pd.DataFrame, chunks_df: pd.DataFrame) -> pd.DataFrame:
    """Fill missing issue_no_num in aggregated paper rows using chunk-level metadata."""
    if agg_df is None or agg_df.empty:
        return agg_df
    if "issue_no_num" in agg_df.columns and not agg_df["issue_no_num"].isna().all():
        return agg_df

    pid_col = _find_paper_id_col(chunks_df)
    if pid_col is None:
        return agg_df

    cdf = chunks_df.copy()
    cdf[pid_col] = cdf[pid_col].astype(str)
    cdf = ensure_issue_no_num_strict(cdf)

    issue_map = (
        cdf.dropna(subset=["issue_no_num"]).copy()
           .groupby(pid_col)["issue_no_num"]
           .agg(lambda s: s.iloc[0] if len(s) else None)
           .to_dict()
    )

    out = agg_df.copy()
    if "paper_id" not in out.columns:
        return out
    fill_vals = out["paper_id"].map(issue_map)
    if "issue_no_num" not in out.columns:
        out["issue_no_num"] = fill_vals
    else:
        out["issue_no_num"] = out["issue_no_num"].fillna(fill_vals)
    return out



def _topic_mass_map(df: pd.DataFrame) -> Dict[int, float]:
    if "weight" in df.columns:
        w = pd.to_numeric(df["weight"], errors="coerce").fillna(0.0)
        return pd.DataFrame({"topic_id": df["topic_id"], "w": w}).groupby("topic_id")["w"].sum().to_dict()
    vc = df["topic_id"].value_counts()
    return {int(k): float(v) for k, v in vc.items()}

# --- Validator for paper-normalized weights ---
def validate_paper_normalized_weights(df: pd.DataFrame, tol: float = 1e-2) -> None:
    """Validate whether `df` looks paper-normalized (sum of weights per paper ≈ 1).

    Prints diagnostics; does not raise.
    """
    if df is None or df.empty:
        return
    if "weight" not in df.columns or "paper_id" not in df.columns:
        return

    w = pd.to_numeric(df["weight"], errors="coerce").fillna(0.0)
    tmp = pd.DataFrame({"paper_id": df["paper_id"].astype(str), "w": w})
    sums = tmp.groupby("paper_id")["w"].sum()
    if sums.empty:
        return

    mean_v = float(sums.mean())
    min_v = float(sums.min())
    max_v = float(sums.max())
    p_below = float((sums < (1.0 - tol)).mean() * 100.0)
    p_above = float((sums > (1.0 + tol)).mean() * 100.0)

    print(f"[CHECK] paper-normalized weight sums per paper: mean={mean_v:.4f}, min={min_v:.4f}, max={max_v:.4f}")
    print(f"[CHECK] out of tolerance (±{tol}): below={p_below:.1f}%, above={p_above:.1f}%")


# ---- (NEW) Paper-level topic diversity/concentration helpers ----

def _paper_topic_matrix(df: pd.DataFrame, topic_col: str = "topic_id", weight_col: str = "weight") -> pd.DataFrame:
    """Return paper×topic matrix.

    - If weight_col exists: sums weights per (paper_id, topic_id).
    - Else: counts rows per (paper_id, topic_id).
    """
    if df is None or df.empty:
        return pd.DataFrame()
    if "paper_id" not in df.columns or topic_col not in df.columns:
        return pd.DataFrame()

    d = df.copy()
    d["paper_id"] = d["paper_id"].astype(str)
    d[topic_col] = pd.to_numeric(d[topic_col], errors="coerce")
    d = d.dropna(subset=["paper_id", topic_col]).copy()
    d[topic_col] = d[topic_col].astype(int)
    d = d[d[topic_col] >= 0]
    if d.empty:
        return pd.DataFrame()

    has_w = weight_col in d.columns
    if has_w:
        d[weight_col] = pd.to_numeric(d[weight_col], errors="coerce").fillna(0.0)
        mat = d.pivot_table(index="paper_id", columns=topic_col, values=weight_col, aggfunc="sum", fill_value=0.0)
    else:
        mat = pd.crosstab(d["paper_id"], d[topic_col]).astype(float)

    # normalize rows to sum=1 when possible
    rs = mat.sum(axis=1)
    rs[rs == 0] = 1.0
    mat = mat.div(rs, axis=0)
    return mat


def _shannon_entropy(p: np.ndarray, eps: float = 1e-12) -> float:
    p = np.asarray(p, dtype=float)
    p = p[p > 0]
    if p.size == 0:
        return 0.0
    return float(-(p * np.log(p + eps)).sum())


def _herfindahl(p: np.ndarray) -> float:
    p = np.asarray(p, dtype=float)
    return float((p ** 2).sum())


def _paper_diversity_metrics(paper_topic_mat: pd.DataFrame) -> pd.DataFrame:
    """Compute diversity/concentration metrics per paper.

    Returns columns:
      - paper_id
      - entropy (Shannon)
      - entropy_norm (entropy / log(K))
      - max_share
      - herfindahl
      - eff_topics (exp(entropy))
    """
    if paper_topic_mat is None or paper_topic_mat.empty:
        return pd.DataFrame(columns=["paper_id", "entropy", "entropy_norm", "max_share", "herfindahl", "eff_topics"])

    K = int(paper_topic_mat.shape[1])
    logK = math.log(K) if K > 1 else 1.0

    rows = []
    for pid, row in paper_topic_mat.iterrows():
        p = row.to_numpy(dtype=float)
        ent = _shannon_entropy(p)
        rows.append({
            "paper_id": str(pid),
            "entropy": ent,
            "entropy_norm": float(ent / logK) if logK > 0 else 0.0,
            "max_share": float(np.max(p)) if p.size else 0.0,
            "herfindahl": _herfindahl(p),
            "eff_topics": float(np.exp(ent)),
        })

    return pd.DataFrame(rows)


def _attach_issue_year(df_metrics: pd.DataFrame, papers_df: pd.DataFrame) -> pd.DataFrame:
    """Attach issue_no_num and year to per-paper metrics using paper_id merge."""
    if df_metrics is None or df_metrics.empty:
        return df_metrics
    if papers_df is None or papers_df.empty or "paper_id" not in papers_df.columns:
        return df_metrics

    cols = [c for c in ("paper_id", "issue_no_num", "year") if c in papers_df.columns]
    meta = papers_df[cols].drop_duplicates(subset=["paper_id"]).copy()
    out = df_metrics.merge(meta, on="paper_id", how="left")
    if "issue_no_num" in out.columns:
        out["issue_no_num"] = pd.to_numeric(out["issue_no_num"], errors="coerce")
    if "year" in out.columns:
        out["year"] = pd.to_numeric(out["year"], errors="coerce")
    return out


def ensure_issue_no_num_strict(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure issue_no_num exists and fill missing values from issue-like fields.

    This avoids early-return behavior where an existing but all-NaN issue_no_num
    column prevents recovery from `issue_no` values like '10호'.
    """
    out = df.copy()
    if "issue_no_num" in out.columns:
        out["issue_no_num"] = pd.to_numeric(out["issue_no_num"], errors="coerce")
    else:
        out["issue_no_num"] = pd.Series([None] * len(out), dtype="float64")

    miss = out["issue_no_num"].isna()
    if not miss.any():
        return out

    filled = []
    for _, row in out.loc[miss].iterrows():
        n = None
        for k in ("issue_no_num", "issue_no", "issue", "issue_num"):
            if k in out.columns:
                n = _safe_int(row.get(k))
                if n is not None:
                    break
        if n is None and isinstance(row.get("paper_info"), dict):
            info = row.get("paper_info") or {}
            for k in ("issue_no_num", "issue_no", "issue", "issue_num"):
                n = _safe_int(info.get(k))
                if n is not None:
                    break
        filled.append(n)

    out.loc[miss, "issue_no_num"] = pd.to_numeric(pd.Series(filled, index=out.loc[miss].index), errors="coerce")
    return out


def create_topic_rise_fall_table(
    papers_df: pd.DataFrame,
    topic_summary: pd.DataFrame,
    out_path: Path,
    early_issue_range: Tuple[int, int] = (1, 20),
    late_issue_range: Tuple[int, int] = (41, 59),
    top_k: int = 15,
) -> None:
    """권호 구간(early→late) 토픽 점유율 변화(pp) 상승/하강 표(HTML)."""
    if papers_df is None or papers_df.empty:
        print("[SKIP] papers_df가 비어있어 상승·하강 토픽 표를 생성하지 않습니다.")
        return
    if "topic_id" not in papers_df.columns:
        print("[SKIP] topic_id가 없어 상승·하강 토픽 표를 생성하지 않습니다.")
        return

    df = papers_df.copy()
    df = ensure_issue_no_num_strict(df)

    if "issue_no_num" not in df.columns or df["issue_no_num"].isna().all():
        print("[SKIP] issue_no_num 정보를 찾지 못해 상승·하강 토픽 표를 생략합니다.")
        return

    df = df.dropna(subset=["issue_no_num", "topic_id"]).copy()
    df["issue_no_num"] = pd.to_numeric(df["issue_no_num"], errors="coerce").astype(int)
    df["topic_id"] = pd.to_numeric(df["topic_id"], errors="coerce").astype(int)

    # outlier 제외
    df = df[df["topic_id"] >= 0].copy()
    if df.empty:
        print("[SKIP] 유효한 topic_id 데이터가 없어 상승·하강 토픽 표를 생략합니다.")
        return

    e1, e2 = int(early_issue_range[0]), int(early_issue_range[1])
    l1, l2 = int(late_issue_range[0]), int(late_issue_range[1])

    df_early = df[(df["issue_no_num"] >= e1) & (df["issue_no_num"] <= e2)].copy()
    df_late = df[(df["issue_no_num"] >= l1) & (df["issue_no_num"] <= l2)].copy()

    has_weight = "weight" in df.columns
    if has_weight:
        df["weight"] = pd.to_numeric(df["weight"], errors="coerce").fillna(0.0)

    n_early = float(df_early["weight"].sum()) if has_weight else float(len(df_early))
    n_late = float(df_late["weight"].sum()) if has_weight else float(len(df_late))
    if n_early <= 0 or n_late <= 0:
        print("[SKIP] 지정한 권호 구간에 데이터가 없어 상승·하강 토픽 표를 생략합니다.")
        return

    c_early = _topic_mass_map(df_early)
    c_late = _topic_mass_map(df_late)
    metric_name = "Weight" if has_weight else "Count"

    # topic name map (시각화 표시명)
    topic_name_map = _topic_name_map(topic_summary)

    all_tids = sorted(set(c_early.keys()) | set(c_late.keys()))
    rows: List[Dict[str, Any]] = []
    for tid in all_tids:
        ce = float(c_early.get(tid, 0.0))
        cl = float(c_late.get(tid, 0.0))
        pe = (ce / n_early) * 100.0
        pl = (cl / n_late) * 100.0
        delta_pp = pl - pe
        nm = topic_name_map.get(int(tid), f"Topic {int(tid)}")
        rows.append(
            {
                "Topic": int(tid),
                "Name": str(nm),
                f"{metric_name}_{e1}-{e2}": ce,
                f"Share%_{e1}-{e2}": pe,
                f"{metric_name}_{l1}-{l2}": cl,
                f"Share%_{l1}-{l2}": pl,
                "Δ pp (late-early)": delta_pp,
            }
        )

    out_df = pd.DataFrame(rows)
    if out_df.empty:
        print("[SKIP] 상승·하강 토픽 표를 만들 데이터가 없습니다.")
        return

    out_df = out_df.sort_values("Δ pp (late-early)", ascending=False).reset_index(drop=True)

    top_df = out_df.head(int(top_k)).copy()
    bot_df = out_df.tail(int(top_k)).copy().sort_values("Δ pp (late-early)", ascending=True)

    def _fmt(df_in: pd.DataFrame) -> pd.DataFrame:
        df2 = df_in.copy()
        for c in df2.columns:
            if isinstance(c, str) and c.startswith("Count_"):
                df2[c] = df2[c].map(lambda x: f"{float(x):.4f}" if has_weight else f"{int(round(float(x)))}")
            if isinstance(c, str) and c.startswith("Weight_"):
                df2[c] = df2[c].map(lambda x: f"{float(x):.4f}")
        for c in df2.columns:
            if isinstance(c, str) and c.startswith("Share%_"):
                df2[c] = df2[c].map(lambda x: f"{float(x):.2f}")
        df2["Δ pp (late-early)"] = df2["Δ pp (late-early)"].map(lambda x: f"{float(x):+.2f}")
        return df2

    top_df = _fmt(top_df)
    bot_df = _fmt(bot_df)

    title = f"주요 상승·하강 토픽 통계: 권호 구간({e1}–{e2}호 → {l1}–{l2}호) 점유율 변화(pp)"

    html_top = top_df.to_html(index=False, escape=False)
    html_bot = bot_df.to_html(index=False, escape=False)

    out_path.write_text(
        "\n".join(
            [
                "<!doctype html>",
                "<html lang='ko'><head><meta charset='utf-8'>",
                f"<title>{title}</title>",
                "<style>",
                "body{font-family:Arial, sans-serif;}",
                "table{border-collapse:collapse;width:100%;margin-bottom:18px;}",
                "th,td{border:1px solid #ddd;padding:6px;font-size:12px;}",
                "th{background:#f3f3f3;position:sticky;top:0;}",
                ".note{color:#555;font-size:12px;margin:6px 0 14px 0;}",
                "</style>",
                "</head><body>",
                f"<h2>{title}</h2>",
                "<div class='note'>점유율(Share%) = 해당 구간 내 전체 문서 수 대비 토픽 문서 수 비율. Δpp = (후반 점유율 − 전반 점유율).</div>",
                f"<h3>상승 토픽 (Δpp 상위 {int(top_k)}개)</h3>",
                html_top,
                f"<h3>하강 토픽 (Δpp 하위 {int(top_k)}개)</h3>",
                html_bot,
                "</body></html>",
            ]
        ),
        encoding="utf-8",
    )
    print(f"[OUTPUT] {out_path}")

    # Also export to Excel (same stem)
    try:
        xlsx_path = out_path.with_suffix(".xlsx")
        with pd.ExcelWriter(xlsx_path, engine="openpyxl") as xw:
            out_df.to_excel(xw, index=False, sheet_name="all_topics")
            top_df.to_excel(xw, index=False, sheet_name="rising_top")
            bot_df.to_excel(xw, index=False, sheet_name="falling_top")
        print(f"[OUTPUT] {xlsx_path}")
    except Exception as e:
        print(f"[WARNING] Failed to write Excel for 01: {e}")


def create_topic_rise_fall_table_3ranges(
    papers_df: pd.DataFrame,
    topic_summary: pd.DataFrame,
    out_path: Path,
    r1_issue_range: Tuple[int, int] = (1, 20),
    r2_issue_range: Tuple[int, int] = (21, 40),
    r3_issue_range: Tuple[int, int] = (41, 59),
    top_k: int = 15,
) -> None:
    """3개 권호 구간 토픽 점유율(%) 및 점유율 변화(pp) 통계(HTML).

    - 구간1: r1 (기본 1–20호)
    - 구간2: r2 (기본 21–40호)
    - 구간3: r3 (기본 41–59호)

    산출:
    - 각 구간 점유율(Share%)
    - Δpp_2-1 = (r2 점유율 − r1 점유율)
    - Δpp_3-2 = (r3 점유율 − r2 점유율)
    - Δpp_3-1 = (r3 점유율 − r1 점유율)

    NOTE: 점유율은 해당 구간 내 전체 문서 수 대비 토픽 문서 수 비율.
    """
    if papers_df is None or papers_df.empty:
        print("[SKIP] papers_df가 비어있어 3구간 점유율(pp) 표를 생성하지 않습니다.")
        return
    if "topic_id" not in papers_df.columns:
        print("[SKIP] topic_id가 없어 3구간 점유율(pp) 표를 생성하지 않습니다.")
        return

    df = papers_df.copy()
    df = ensure_issue_no_num_strict(df)

    if "issue_no_num" not in df.columns or df["issue_no_num"].isna().all():
        print("[SKIP] issue_no_num(권호 번호) 정보를 찾지 못했습니다. 3구간 점유율(pp) 표는 권호 구간 비교가 필요하므로 생략합니다.")
        return

    df = df.dropna(subset=["issue_no_num", "topic_id"]).copy()
    df["issue_no_num"] = pd.to_numeric(df["issue_no_num"], errors="coerce").astype(int)
    df["topic_id"] = pd.to_numeric(df["topic_id"], errors="coerce").astype(int)

    # outlier 제외
    df = df[df["topic_id"] >= 0].copy()
    if df.empty:
        print("[SKIP] 유효한 topic_id 데이터가 없어 3구간 점유율(pp) 표를 생략합니다.")
        return

    a1, a2 = int(r1_issue_range[0]), int(r1_issue_range[1])
    b1, b2 = int(r2_issue_range[0]), int(r2_issue_range[1])
    c1, c2 = int(r3_issue_range[0]), int(r3_issue_range[1])

    df_r1 = df[(df["issue_no_num"] >= a1) & (df["issue_no_num"] <= a2)].copy()
    df_r2 = df[(df["issue_no_num"] >= b1) & (df["issue_no_num"] <= b2)].copy()
    df_r3 = df[(df["issue_no_num"] >= c1) & (df["issue_no_num"] <= c2)].copy()

    has_weight = "weight" in df.columns
    if has_weight:
        df["weight"] = pd.to_numeric(df["weight"], errors="coerce").fillna(0.0)

    n1 = float(df_r1["weight"].sum()) if has_weight else float(len(df_r1))
    n2 = float(df_r2["weight"].sum()) if has_weight else float(len(df_r2))
    n3 = float(df_r3["weight"].sum()) if has_weight else float(len(df_r3))
    if n1 <= 0 or n2 <= 0 or n3 <= 0:
        print("[SKIP] 지정한 3개 권호 구간 중 데이터가 없는 구간이 있어 3구간 점유율(pp) 표를 생략합니다.")
        print(f"        counts: r1({a1}-{a2})={n1}, r2({b1}-{b2})={n2}, r3({c1}-{c2})={n3}")
        return

    c1_map = _topic_mass_map(df_r1)
    c2_map = _topic_mass_map(df_r2)
    c3_map = _topic_mass_map(df_r3)
    metric_name = "Weight" if has_weight else "Count"

    topic_name_map = _topic_name_map(topic_summary)

    all_tids = sorted(set(c1_map.keys()) | set(c2_map.keys()) | set(c3_map.keys()))

    rows: List[Dict[str, Any]] = []
    for tid in all_tids:
        k1 = float(c1_map.get(tid, 0.0))
        k2 = float(c2_map.get(tid, 0.0))
        k3 = float(c3_map.get(tid, 0.0))

        s1 = (k1 / n1) * 100.0
        s2 = (k2 / n2) * 100.0
        s3 = (k3 / n3) * 100.0

        d21 = s2 - s1
        d32 = s3 - s2
        d31 = s3 - s1

        nm = topic_name_map.get(int(tid), f"Topic {int(tid)}")
        rows.append(
            {
                "Topic": int(tid),
                "Name": str(nm),
                f"{metric_name}_{a1}-{a2}": k1,
                f"Share%_{a1}-{a2}": s1,
                f"{metric_name}_{b1}-{b2}": k2,
                f"Share%_{b1}-{b2}": s2,
                f"{metric_name}_{c1}-{c2}": k3,
                f"Share%_{c1}-{c2}": s3,
                "Δpp_2-1": d21,
                "Δpp_3-2": d32,
                "Δpp_3-1": d31,
            }
        )

    out_df = pd.DataFrame(rows)
    if out_df.empty:
        print("[SKIP] 3구간 점유율(pp) 표를 만들 데이터가 없습니다.")
        return

    # 정렬 기준: 전체 변화(3-1) 우선
    out_df = out_df.sort_values("Δpp_3-1", ascending=False).reset_index(drop=True)

    # 상/하위 토픽 선택 (전체 변화 기준)
    top_df = out_df.head(int(top_k)).copy()
    bot_df = out_df.tail(int(top_k)).copy().sort_values("Δpp_3-1", ascending=True)

    def _fmt(df_in: pd.DataFrame) -> pd.DataFrame:
        df2 = df_in.copy()
        for c in df2.columns:
            if isinstance(c, str) and c.startswith("Count_"):
                df2[c] = df2[c].map(lambda x: f"{float(x):.4f}" if has_weight else f"{int(round(float(x)))}")
            if isinstance(c, str) and c.startswith("Weight_"):
                df2[c] = df2[c].map(lambda x: f"{float(x):.4f}")
        for c in df2.columns:
            if isinstance(c, str) and c.startswith("Share%_"):
                df2[c] = df2[c].map(lambda x: f"{float(x):.2f}")
        for c in ("Δpp_2-1", "Δpp_3-2", "Δpp_3-1"):
            if c in df2.columns:
                df2[c] = df2[c].map(lambda x: f"{float(x):+.2f}")
        return df2

    top_df = _fmt(top_df)
    bot_df = _fmt(bot_df)

    title = f"토픽 상승·하강 통계: 구간별({a1}–{a2}호, {b1}–{b2}호, {c1}–{c2}호) 점유율 변화"

    html_top = top_df.to_html(index=False, escape=False)
    html_bot = bot_df.to_html(index=False, escape=False)

    out_path.write_text(
        "\n".join(
            [
                "<!doctype html>",
                "<html lang='ko'><head><meta charset='utf-8'>",
                f"<title>{title}</title>",
                "<style>",
                "body{font-family:Arial, sans-serif;}",
                "table{border-collapse:collapse;width:100%;margin-bottom:18px;}",
                "th,td{border:1px solid #ddd;padding:6px;font-size:12px;}",
                "th{background:#f3f3f3;position:sticky;top:0;}",
                ".note{color:#555;font-size:12px;margin:6px 0 14px 0;}",
                "</style>",
                "</head><body>",
                f"<h2>{title}</h2>",
                "<div class='note'>점유율(Share%) = 해당 구간 내 전체 문서 수 대비 토픽 문서 수 비율. Δpp는 퍼센트포인트 변화입니다.</div>",
                "<div class='note'>Δpp_2-1 = (2구간 − 1구간), Δpp_3-2 = (3구간 − 2구간), Δpp_3-1 = (3구간 − 1구간). 정렬은 Δpp_3-1 기준.</div>",
                "<hr />",
                "<h3>상승 토픽 (Δpp_3-1)</h3>",
                html_top,
                "<h3>하강 토픽 (Δpp_3-1)</h3>",
                html_bot,
                "</body></html>",
            ]
        ),
        encoding="utf-8",
    )
    print(f"[OUTPUT] {out_path}")

# ---- (NEW) 02_a-1: 3구간(연도)에서 상승 토픽(top_n) 추세를 선그래프로 시각화 ----
def create_rising_topics_linechart_a1(
    papers_df: pd.DataFrame,
    topic_summary: pd.DataFrame,
    out_path: Path,
    top_n: int = 15,
) -> None:
    """02_a-1: 1996–2025년 범위를 10년 단위 3구간(1996–2005, 2006–2015, 2016–2025)으로 나눠
    상승 토픽(top_n) 추세를 선그래프로 시각화.
    """
    if papers_df is None or papers_df.empty:
        print("[SKIP] papers_df가 비어 있어 02_a-1을 생성하지 않습니다.")
        return
    if "topic_id" not in papers_df.columns:
        print("[SKIP] topic_id가 없어 02_a-1을 생성하지 않습니다.")
        return

    df = papers_df.copy()
    if "year" not in df.columns or df["year"].isna().all():
        print("[SKIP] year 정보가 없어 02_a-1을 생성하지 않습니다.")
        return

    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    df = df.dropna(subset=["year", "topic_id"]).copy()
    if df.empty:
        print("[SKIP] year/topic_id 유효 데이터가 없어 02_a-1을 생성하지 않습니다.")
        return

    df["year"] = df["year"].astype(int)
    df["topic_id"] = pd.to_numeric(df["topic_id"], errors="coerce").astype(int)
    df = df[df["topic_id"] >= 0].copy()
    if df.empty:
        print("[SKIP] 유효한 topic_id 데이터가 없어 02_a-1을 생성하지 않습니다.")
        return

    has_weight = "weight" in df.columns
    if has_weight:
        df["weight"] = pd.to_numeric(df["weight"], errors="coerce").fillna(0.0)

    bins = [(1996, 2005), (2006, 2015), (2016, 2025)]
    y_min = int(df["year"].min())
    y_max = int(df["year"].max())
    bins = [(a, b) for (a, b) in bins if not (b < y_min or a > y_max)]
    if len(bins) < 1:
        print("[SKIP] year 범위(1996–2025)에서 유효 구간이 없어 02_a-1을 생략합니다.")
        return

    x_labels = [f"{a}-{b}" for (a, b) in bins]

    totals: List[float] = []
    maps: List[Dict[int, float]] = []
    for (a, b) in bins:
        sub = df[(df["year"] >= int(a)) & (df["year"] <= int(b))].copy()
        n = float(sub["weight"].sum()) if has_weight else float(len(sub))
        totals.append(n)
        maps.append(_topic_mass_map(sub))

    if any(t <= 0 for t in totals):
        print("[SKIP] 일부 연도 구간에 데이터가 없어 02_a-1을 생략합니다.")
        return

    topic_name_map = _topic_name_map(topic_summary)

    all_tids: set[int] = set()
    for m in maps:
        all_tids |= set(int(k) for k in m.keys())

    rows: List[Dict[str, Any]] = []
    for tid in sorted(all_tids):
        shares: List[float] = []
        for i in range(len(bins)):
            mass = float(maps[i].get(int(tid), 0.0))
            shares.append((mass / float(totals[i])) * 100.0)
        delta_last_first = float(shares[-1] - shares[0])

        nm = topic_name_map.get(int(tid), f"Topic {int(tid)}")
        nm_short = str(nm)
        if len(nm_short) > 42:
            nm_short = nm_short[:39] + "…"

        row = {"topic_id": int(tid), "name": nm_short, "delta_pp_last_first": delta_last_first}
        for i, lab in enumerate(x_labels):
            row[f"share_{lab}"] = float(shares[i])
        rows.append(row)

    all_df = pd.DataFrame(rows)
    if all_df.empty:
        print("[SKIP] 02_a-1을 만들 데이터가 없습니다.")
        return

    top_df = all_df.sort_values("delta_pp_last_first", ascending=False).head(int(top_n)).copy()
    topic_color_map = _topic_color_map_for_summary(topic_summary, papers_df)

    fig = go.Figure()
    for r in top_df.to_dict("records"):
        tid = int(r["topic_id"])
        nm = str(r["name"])
        y = [float(r[f"share_{lab}"]) for lab in x_labels]
        fig.add_trace(go.Scatter(
            x=x_labels, y=y, mode="lines+markers",
            name=f"{tid}. {nm}",
            line=dict(width=2.6, color=color_for_topic_id(tid, topic_color_map)),
            marker=dict(size=7),
            hovertemplate=(f"<b>Topic {tid}</b><br>{nm}<br>구간=%{{x}}<br>Share=%{{y:.2f}}%<extra></extra>"),
            showlegend=False, connectgaps=True
        ))

    fig.update_layout(
        title="구간별 토픽의 점유율 추세 — 02_a-1(연도 3구간)",
        xaxis_title="구간(연도)",
        yaxis_title="구간 내 점유율",
        height=620,
        margin=dict(l=60, r=40, t=80, b=90),
    )

    keep_cols = ["topic_id", "name", "delta_pp_last_first"] + [f"share_{lab}" for lab in x_labels]
    tbl = top_df[keep_cols].copy()
    rename = {"topic_id": "Topic", "name": "Name", "delta_pp_last_first": "Δpp(last-first)"}
    for lab in x_labels:
        rename[f"share_{lab}"] = f"Share%_{lab}"
    tbl = tbl.rename(columns=rename)

    title = "02_a-1 상승 토픽 선그래프(연도 3구간)"
    html = "\n".join([
        "<!doctype html>",
        "<html lang='ko'><head><meta charset='utf-8'>",
        f"<title>{title}</title>",
        "</head><body>",
        f"<h2>{title}</h2>",
        fig.to_html(full_html=False, include_plotlyjs='cdn'),
        "<h3>선정 토픽 요약</h3>",
        tbl.to_html(index=False, escape=False),
        "</body></html>",
    ])
    out_path.write_text(html, encoding="utf-8")
    print(f"[OUTPUT] {out_path}")

    # Excel
    try:
        xlsx_path = out_path.with_suffix(".xlsx")
        with pd.ExcelWriter(xlsx_path, engine="openpyxl") as xw:
            tbl.to_excel(xw, index=False, sheet_name="selected_topics")
            top_df.to_excel(xw, index=False, sheet_name="selected_topics_raw")
        print(f"[OUTPUT] {xlsx_path}")
    except Exception as e:
        print(f"[WARNING] Failed to write Excel for 02_a-1: {e}")

# ---- (NEW) 02_a-2: 6구간(x축 6포인트)에서 상승 토픽(top_n) 추세를 선그래프로 시각화 ----
def create_rising_topics_linechart_a2(
    papers_df: pd.DataFrame,
    topic_summary: pd.DataFrame,
    out_path: Path,
    r1_issue_range: Tuple[int, int] = (1, 20),
    r2_issue_range: Tuple[int, int] = (21, 40),
    r3_issue_range: Tuple[int, int] = (41, 59),
    top_n: int = 15,
) -> None:
    """02_a-2: 6구간(x축 6포인트)에서 상승 토픽(top_n) 추세를 선그래프로 시각화.

    - 구간은 (권호 1~최대) 범위를 6개로 나눈 뒤 사용합니다.
      기본: [1-10, 11-20, 21-30, 31-40, 41-50, 51-59]
    - 모든 토픽에 대해 Δpp_last-first = (마지막 구간 Share% − 첫 구간 Share%)를 계산하고, Δpp 내림차순으로 정렬하여 표시합니다. (토픽 수가 15개라면 전부 표시됩니다.)
    - paper-normalized(weight) 입력이면 weight 합 기반으로 점유율 계산

    NOTE: 사용자가 early/mid/late를 바꿔 실행하더라도, 이 그래프는 가독성을 위해 6구간으로 고정합니다.
    """
    if papers_df is None or papers_df.empty:
        print("[SKIP] papers_df가 비어 있어 02_a(상승 토픽 선그래프)를 생성하지 않습니다.")
        return
    if "topic_id" not in papers_df.columns:
        print("[SKIP] topic_id가 없어 02_a(상승 토픽 선그래프)를 생성하지 않습니다.")
        return

    df = ensure_issue_no_num_strict(papers_df.copy())
    if "issue_no_num" not in df.columns or df["issue_no_num"].isna().all():
        print("[SKIP] issue_no_num 정보가 없어 02_a(상승 토픽 선그래프)를 생성하지 않습니다.")
        return

    df = df.dropna(subset=["issue_no_num", "topic_id"]).copy()
    df["issue_no_num"] = pd.to_numeric(df["issue_no_num"], errors="coerce").astype(int)
    df["topic_id"] = pd.to_numeric(df["topic_id"], errors="coerce").astype(int)
    df = df[df["topic_id"] >= 0].copy()
    if df.empty:
        print("[SKIP] 유효한 topic_id 데이터가 없어 02_a를 생성하지 않습니다.")
        return

    has_weight = "weight" in df.columns
    if has_weight:
        df["weight"] = pd.to_numeric(df["weight"], errors="coerce").fillna(0.0)

    # 6-bin ranges (fixed for readability)
    # If max issue is smaller than 59, adapt the last bin.
    max_issue = int(df["issue_no_num"].max())
    max_issue = max(1, max_issue)
    bins = [(1, 10), (11, 20), (21, 30), (31, 40), (41, 50), (51, max_issue)]
    # remove bins that are completely out of range
    bins = [(a, b) for (a, b) in bins if a <= max_issue and b >= a]
    if len(bins) < 3:
        print("[SKIP] 권호 범위를 6구간으로 나누기에 데이터가 충분하지 않아 02_a를 생략합니다.")
        return

    # per-bin totals and per-topic masses
    totals: List[float] = []
    maps: List[Dict[int, float]] = []
    for (a, b) in bins:
        sub = df[(df["issue_no_num"] >= int(a)) & (df["issue_no_num"] <= int(b))].copy()
        n = float(sub["weight"].sum()) if has_weight else float(len(sub))
        totals.append(n)
        maps.append(_topic_mass_map(sub))

    if any(t <= 0 for t in totals):
        print("[SKIP] 일부 구간에 데이터가 없어 02_a를 생략합니다.")
        return

    topic_name_map = _topic_name_map(topic_summary)

    all_tids: set[int] = set()
    for m in maps:
        all_tids |= set(int(k) for k in m.keys())
    all_tids_list = sorted(all_tids)

    rows: List[Dict[str, Any]] = []
    for tid in all_tids_list:
        shares: List[float] = []
        for i in range(len(bins)):
            mass = float(maps[i].get(int(tid), 0.0))
            shares.append((mass / float(totals[i])) * 100.0)

        delta_last_first = float(shares[-1] - shares[0])

        nm = topic_name_map.get(int(tid), f"Topic {int(tid)}")
        nm_short = str(nm)
        if len(nm_short) > 42:
            nm_short = nm_short[:39] + "…"

        row = {
            "topic_id": int(tid),
            "name": nm_short,
            "delta_pp_last_first": delta_last_first,
        }
        for i in range(len(bins)):
            a, b = bins[i]
            row[f"share_{a}-{b}"] = float(shares[i])
        rows.append(row)

    all_df = pd.DataFrame(rows)
    if all_df.empty:
        print("[SKIP] 02_a를 만들 데이터가 없습니다.")
        return

    top_df = all_df.sort_values("delta_pp_last_first", ascending=False).head(int(top_n)).copy()

    x_labels = [f"{a}-{b}" for (a, b) in bins]

    topic_color_map = _topic_color_map_for_summary(topic_summary, papers_df)

    # --- Piecewise y-axis helpers for zoom view ---
    def _t_y(y: float) -> float:
        """Piecewise transform to expand 0–5 while keeping max at 40."""
        y = float(y)
        if y <= 5.0:
            return y * 3.0  # 0–5 -> 0–15
        # 5–40 -> 15–40
        return 15.0 + (y - 5.0) * (25.0 / 35.0)

    def _tick_map(vals: List[float]) -> Tuple[List[float], List[str]]:
        tv = [float(v) for v in vals]
        return [ _t_y(v) for v in tv ], [ f"{v:g}" for v in tv ]

    tick_vals_base = [0, 1, 2, 3, 4, 5, 10, 15, 20, 25, 30, 35, 40]
    tickvals_t, ticktext_t = _tick_map(tick_vals_base)

    def _legend_html(rows: List[Dict[str, Any]]) -> str:
        items = []
        for r in rows:
            tid = int(r["topic_id"])
            nm = str(r["name"])
            col = color_for_topic_id(tid, topic_color_map)
            items.append(
                f"<div class='leg-item'><span class='sw' style='background:{col}'></span><span class='lt'>{tid} {nm}</span></div>"
            )
        return "\n".join(items)

    def _make_fig(y_max: float | None, subtitle: str, piecewise: bool = False) -> go.Figure:
        fig = go.Figure()
        for idx, r in enumerate(top_df.to_dict("records")):
            tid = int(r["topic_id"])
            nm = str(r["name"])
            y_raw = [float(r[f"share_{lab}"]) for lab in x_labels]
            y = [(_t_y(v) if piecewise else v) for v in y_raw]
            fig.add_trace(go.Scatter(
                x=x_labels,
                y=y,
                mode="lines+markers",
                name=f"{tid}. {nm}",
                line=dict(width=2.6, color=color_for_topic_id(tid, topic_color_map)),
                marker=dict(size=7),
                hovertemplate=(
                    f"<b>Topic {tid}</b><br>{nm}<br>구간=%{{x}}<br>Share=%{{y:.2f}}%<extra></extra>"
                ),
                showlegend=False,
                connectgaps=True,
            ))

        # Add start-point labels (left) with collision avoidance (no arrows)
        first_x = x_labels[0]
        label_rows: List[Dict[str, Any]] = []
        for r in top_df.to_dict("records"):
            tid = int(r["topic_id"])
            nm = str(r["name"])
            nm2 = nm if len(nm) <= 18 else (nm[:17] + "…")
            y_first_raw = float(r[f"share_{first_x}"])
            y_point = _t_y(y_first_raw) if piecewise else y_first_raw
            label_rows.append({
                "tid": tid,
                "text": f"{tid} {nm2}",
                "y_point": float(y_point),
            })

        # sort by start y and spread to avoid overlap
        label_rows.sort(key=lambda d: d["y_point"])  # bottom->top
        y_min, y_max2 = 0.0, 40.0
        min_gap = 1.1
        y_adj: List[float] = []
        for i, d in enumerate(label_rows):
            y = float(d["y_point"])
            if i == 0:
                y_adj.append(max(y_min, min(y, y_max2)))
            else:
                y_adj.append(max(y, y_adj[-1] + min_gap))
        overflow = y_adj[-1] - y_max2 if y_adj else 0.0
        if overflow > 0:
            y_adj = [max(y_min, yy - overflow) for yy in y_adj]
            for i in range(len(y_adj) - 2, -1, -1):
                y_adj[i] = min(y_adj[i], y_adj[i + 1] - min_gap)
                y_adj[i] = max(y_min, y_adj[i])

        annotations = []
        for d, ylab in zip(label_rows, y_adj):
            tid = int(d["tid"])
            annotations.append(dict(
                x=first_x,
                y=float(ylab),
                xref="x",
                yref="y",
                text=d["text"],
                xanchor="right",
                yanchor="middle",
                showarrow=False,
                xshift=-8,
                font=dict(size=11, color="white"),
                bgcolor=color_for_topic_id(tid, topic_color_map),
                bordercolor="rgba(0,0,0,0)",
                borderwidth=0,
            ))
        fig.update_layout(annotations=annotations)

        fig.update_layout(
            title=f"구간별 토픽의 점유율 추세 — {subtitle}",
            xaxis_title="구간(권호)",
            yaxis_title="구간 내 점유율",
            height=680,
            margin=dict(l=220, r=40, t=80, b=90),
        )
        fig.update_xaxes(tickangle=0)
        fig.update_yaxes(rangemode="tozero")
        if piecewise:
            fig.update_yaxes(range=[0, 40], tickmode="array", tickvals=tickvals_t, ticktext=ticktext_t)
        elif y_max is not None and y_max > 0:
            fig.update_yaxes(range=[0, float(y_max)])
        return fig

    # Determine y-axis ranges
    y_vals: List[float] = []
    for _, rr in top_df.iterrows():
        for lab in x_labels:
            y_vals.append(float(rr[f"share_{lab}"]))

    y_max_full = (max(y_vals) * 1.12) if y_vals else None
    # zoom: use 90th percentile to avoid one dominant topic flattening others
    y_q90 = float(np.quantile(np.array(y_vals, dtype=float), 0.90)) if y_vals else None
    y_max_zoom = (y_q90 * 1.15) if (y_q90 is not None and y_q90 > 0) else y_max_full

    fig_full = _make_fig(y_max_full, "전체 스케일", piecewise=False)
    fig_zoom = _make_fig(40, "확대 스케일(0–5 확대)", piecewise=True)

    note = (
        "이 그래프는 권호 범위를 6구간으로 나눠 토픽의 구간 내 점유율 변화를 보여줍니다. "
        "각 선의 오른쪽 끝 라벨은 topic_id + 축약 이름입니다. "
        "모든 토픽에 대해 Δpp_last-first = (마지막 구간 점유율 − 첫 구간 점유율)를 계산하고, Δpp 내림차순으로 정렬하여 표시합니다. "
        "paper-normalized(weight) 입력이면 논문 길이/청크 수 편향을 제거한 점유율입니다. "
        "※ ‘확대 스케일’은 0–5% 구간을 확대 표시하며, y축은 0–40까지 보입니다."
    )

    # table
    keep_cols = ["topic_id", "name", "delta_pp_last_first"] + [f"share_{lab}" for lab in x_labels]
    tbl = top_df[keep_cols].copy()
    rename = {"topic_id": "Topic", "name": "Name", "delta_pp_last_first": "Δpp(last-first)"}
    for lab in x_labels:
        rename[f"share_{lab}"] = f"Share%_{lab}"
    tbl = tbl.rename(columns=rename)
    for c in tbl.columns:
        if isinstance(c, str) and c.startswith("Share%_"):
            tbl[c] = tbl[c].map(lambda v: f"{float(v):.2f}")
    tbl["Δpp(last-first)"] = tbl["Δpp(last-first)"].map(lambda v: f"{float(v):+.2f}")

    title = "구간별 토픽의 점유율 추세"

    legend_html = _legend_html(top_df.to_dict("records"))

    html = "\n".join([
        "<!doctype html>",
        "<html lang='ko'><head><meta charset='utf-8'>",
        f"<title>{title}</title>",
        "<style>",
        "body{font-family:Arial, sans-serif;}",
        ".note{color:#555;font-size:12px;margin:8px 0 12px 0;}",
        ".wrap{display:flex;gap:16px;align-items:flex-start;}",
        ".legend{width:260px;position:sticky;top:10px;}",
        ".leg-item{display:flex;gap:8px;align-items:center;margin:6px 0;}",
        ".sw{width:12px;height:12px;border-radius:2px;display:inline-block;}",
        ".lt{font-size:13px;}",
        ".content{flex:1;min-width:0;}",
        ".tblwrap{overflow-x:auto;}",
        "table{border-collapse:collapse;width:100%;}",
        "th,td{border:1px solid #ddd;padding:6px;font-size:12px;}",
        "th{background:#f3f3f3;position:sticky;top:0;}",
        "</style>",
        "</head><body>",
        f"<h2>{title}</h2>",
        f"<div class='note'>{note}</div>",
        "<div class='wrap'>",
        f"<div class='legend'>{legend_html}</div>",
        "<div class='content'>",
        "<h3>전체 스케일</h3>",
        fig_full.to_html(full_html=False, include_plotlyjs='cdn'),
        "<h3>확대 스케일(0–5 확대)</h3>",
        fig_zoom.to_html(full_html=False, include_plotlyjs='cdn'),
        "<h3>정렬/표시된 토픽 요약</h3>",
        "<div class='tblwrap'>",
        tbl.to_html(index=False, escape=False),
        "</div>",
        "</div>",
        "</div>",
        "</body></html>",
    ])

    out_path.write_text(html, encoding="utf-8")
    print(f"[OUTPUT] {out_path}")

    # Also export to Excel (same stem)
    try:
        xlsx_path = out_path.with_suffix(".xlsx")
        with pd.ExcelWriter(xlsx_path, engine="openpyxl") as xw:
            tbl.to_excel(xw, index=False, sheet_name="selected_topics")
            top_df.to_excel(xw, index=False, sheet_name="selected_topics_raw")
        print(f"[OUTPUT] {xlsx_path}")
    except Exception as e:
        print(f"[WARNING] Failed to write Excel for 02_a-2: {e}")

# ---- (NEW) 02_b-1: issue_role별(연도 3구간) 토픽 점유율 추세 ----
def create_section_topic_share_trends_b1(
    papers_df: pd.DataFrame,
    topic_summary: pd.DataFrame,
    out_path: Path,
    top_n: int = 15,
) -> None:
    """02_b-1: issue_role별(특집/동향/쟁점) 토픽 점유율 추세(연도 3구간)."""
    if papers_df is None or papers_df.empty:
        print("[SKIP] papers_df 비어있어 02_b-1을 생성하지 않습니다.")
        return
    if "issue_role" not in papers_df.columns or "topic_id" not in papers_df.columns:
        print("[SKIP] issue_role/topic_id 컬럼이 없어 02_b-1을 생성하지 않습니다.")
        return

    df0 = papers_df.copy()
    if "year" not in df0.columns or df0["year"].isna().all():
        print("[SKIP] year 컬럼이 없어 02_b-1을 생성하지 않습니다.")
        return

    df0["year"] = pd.to_numeric(df0["year"], errors="coerce")
    df0 = df0.dropna(subset=["year", "topic_id", "issue_role"]).copy()
    if df0.empty:
        print("[SKIP] 02_b-1에 필요한 데이터가 없습니다.")
        return

    df0["year"] = df0["year"].astype(int)
    df0["topic_id"] = pd.to_numeric(df0["topic_id"], errors="coerce").astype(int)
    df0 = df0[df0["topic_id"] >= 0].copy()

    has_weight = "weight" in df0.columns
    if has_weight:
        df0["weight"] = pd.to_numeric(df0["weight"], errors="coerce").fillna(0.0)

    bins = [(1996, 2005), (2006, 2015), (2016, 2025)]
    y_min = int(df0["year"].min())
    y_max = int(df0["year"].max())
    bins = [(a, b) for (a, b) in bins if not (b < y_min or a > y_max)]
    if len(bins) < 1:
        print("[SKIP] year 범위(1996–2025)에서 유효한 구간이 없어 02_b-1을 생략합니다.")
        return
    x_labels = [f"{a}-{b}" for (a, b) in bins]

    topic_name_map = _topic_name_map(topic_summary)
    topic_color_map = _topic_color_map_for_summary(topic_summary, papers_df)

    role_label = {
        "SPECIAL": "특집(SPECIAL)",
        "TREND": "동향(TREND)",
        "THEMATIC": "쟁점/기획(THEMATIC)",
    }
    roles = ["SPECIAL", "TREND", "THEMATIC"]

    def _build_top_df(df_role: pd.DataFrame) -> pd.DataFrame:
        totals: List[float] = []
        maps: List[Dict[int, float]] = []
        for (a, b) in bins:
            sub = df_role[(df_role["year"] >= int(a)) & (df_role["year"] <= int(b))].copy()
            n = float(sub["weight"].sum()) if has_weight else float(len(sub))
            totals.append(n)
            maps.append(_topic_mass_map(sub))
        if any(t <= 0 for t in totals):
            return pd.DataFrame()

        all_tids: set[int] = set()
        for m in maps:
            all_tids |= set(int(k) for k in m.keys())

        rows: List[Dict[str, Any]] = []
        for tid in sorted(all_tids):
            shares: List[float] = []
            for i in range(len(bins)):
                mass = float(maps[i].get(int(tid), 0.0))
                shares.append((mass / float(totals[i])) * 100.0)
            d = float(shares[-1] - shares[0])
            nm = topic_name_map.get(int(tid), f"Topic {int(tid)}")
            nm_short = nm if len(nm) <= 42 else (nm[:39] + "…")
            row = {"topic_id": int(tid), "name": nm_short, "delta": d}
            for i in range(len(bins)):
                row[f"share_{x_labels[i]}"] = float(shares[i])
            rows.append(row)

        out = pd.DataFrame(rows)
        if out.empty:
            return out
        return out.sort_values("delta", ascending=False).head(int(top_n)).copy()

    html_parts = [
        "<!doctype html>",
        "<html lang='ko'><head><meta charset='utf-8'>",
        "<title>02_b-1 꼭지별 토픽 점유율 추세(연도 3구간)</title>",
        "<style>body{font-family:Arial, sans-serif;} .note{color:#555;font-size:12px;margin:8px 0 12px 0;} table{border-collapse:collapse;width:100%;} th,td{border:1px solid #ddd;padding:6px;font-size:12px;} th{background:#f3f3f3;position:sticky;top:0;}</style>",
        "</head><body>",
        "<h2>02_b-1 꼭지별 토픽 점유율 추세(연도 3구간)</h2>",
        "<div class='note'>1996–2025를 3구간(1996–2005, 2006–2015, 2016–2025)으로 나눠 Δpp(last-first) 기준 정렬한 토픽의 점유율 추세를 표시합니다.</div>",
    ]

    excel_sheets: Dict[str, pd.DataFrame] = {}

    for role in roles:
        sub = df0[df0["issue_role"].astype(str).str.strip() == role].copy()
        html_parts.append(f"<h3>{role_label.get(role, role)}</h3>")
        if sub.empty:
            html_parts.append("<div class='note'>(no data)</div>")
            continue

        top_df_role = _build_top_df(sub)
        if top_df_role is None or top_df_role.empty:
            html_parts.append("<div class='note'>(no data for bins)</div>")
            continue

        fig = go.Figure()
        for r in top_df_role.to_dict("records"):
            tid = int(r["topic_id"])
            nm = str(r["name"])
            y = [float(r[f"share_{lab}"]) for lab in x_labels]
            fig.add_trace(go.Scatter(
                x=x_labels, y=y, mode="lines+markers",
                name=f"{tid}. {nm}",
                line=dict(width=2.4, color=color_for_topic_id(tid, topic_color_map)),
                marker=dict(size=6),
                showlegend=False, connectgaps=True
            ))
        fig.update_layout(
            title=f"{role_label.get(role, role)} — 연도 3구간 점유율 추세",
            xaxis_title="구간(연도)",
            yaxis_title="구간 내 점유율",
            height=520,
            margin=dict(l=60, r=40, t=70, b=70),
        )

        keep_cols = ["topic_id", "name", "delta"] + [f"share_{lab}" for lab in x_labels]
        tbl = top_df_role[keep_cols].copy()
        rename = {"topic_id": "Topic", "name": "Name", "delta": "Δpp(last-first)"}
        for lab in x_labels:
            rename[f"share_{lab}"] = f"Share%_{lab}"
        tbl = tbl.rename(columns=rename)

        html_parts.append(fig.to_html(full_html=False, include_plotlyjs='cdn'))
        html_parts.append("<h4>선정 토픽 요약</h4>")
        html_parts.append(tbl.to_html(index=False, escape=False))

        excel_sheets[f"{role}_selected"] = tbl.copy()
        excel_sheets[f"{role}_selected_raw"] = top_df_role.copy()

    html_parts.append("</body></html>")
    out_path.write_text("\n".join(html_parts), encoding="utf-8")
    print(f"[OUTPUT] {out_path}")

    # Excel
    try:
        xlsx_path = out_path.with_suffix(".xlsx")
        with pd.ExcelWriter(xlsx_path, engine="openpyxl") as xw:
            for name, df_sheet in excel_sheets.items():
                df_sheet.to_excel(xw, index=False, sheet_name=name[:31])
        print(f"[OUTPUT] {xlsx_path}")
    except Exception as e:
        print(f"[WARNING] Failed to write Excel for 02_b-1: {e}")

# ---- (NEW) 02_b-2: issue_role별(동향/특집/쟁점) 주제 점유율 추세 ----
def create_section_topic_share_trends_b2(
    papers_df: pd.DataFrame,
    topic_summary: pd.DataFrame,
    out_path: Path,
    top_n: int = 15,
    top_edges_note: str = "",
) -> None:
    """02_b-2: issue_role 3개 꼭지(SPECIAL/TREND/THEMATIC)별 토픽 점유율(Share%) 추세.

    - 02_a와 동일하게 권호를 6구간으로 나눔: [1-10, 11-20, 21-30, 31-40, 41-50, 51-최대]
    - 각 꼭지별로 모든 토픽에 대해 Δpp(last-first)를 계산하고 Δpp 내림차순으로 정렬하여 표시
    - 각 꼭지별로 (전체 스케일 / 확대 스케일) 2개 라인차트 제공
    """
    if papers_df is None or papers_df.empty:
        print("[SKIP] papers_df 비어있어 02_b를 생성하지 않습니다.")
        return
    if "issue_role" not in papers_df.columns:
        print("[SKIP] issue_role 컬럼이 없어 02_b를 생성하지 않습니다.")
        return
    if "topic_id" not in papers_df.columns:
        print("[SKIP] topic_id가 없어 02_b를 생성하지 않습니다.")
        return

    df0 = ensure_issue_no_num_strict(papers_df.copy())
    df0 = df0.dropna(subset=["issue_no_num", "topic_id", "issue_role"]).copy()
    if df0.empty:
        print("[SKIP] 02_b에 필요한 데이터가 없습니다.")
        return

    df0["issue_no_num"] = pd.to_numeric(df0["issue_no_num"], errors="coerce").astype(int)
    df0["topic_id"] = pd.to_numeric(df0["topic_id"], errors="coerce").astype(int)
    df0 = df0[df0["topic_id"] >= 0].copy()

    has_weight = "weight" in df0.columns
    if has_weight:
        df0["weight"] = pd.to_numeric(df0["weight"], errors="coerce").fillna(0.0)

    max_issue = int(df0["issue_no_num"].max())
    max_issue = max(1, max_issue)
    bins = [(1, 10), (11, 20), (21, 30), (31, 40), (41, 50), (51, max_issue)]
    bins = [(a, b) for (a, b) in bins if a <= max_issue and b >= a]
    if len(bins) < 3:
        print("[SKIP] 권호 범위를 6구간으로 나누기에 데이터가 충분하지 않아 02_b를 생략합니다.")
        return
    x_labels = [f"{a}-{b}" for (a, b) in bins]

    topic_name_map = _topic_name_map(topic_summary)
    topic_color_map = _topic_color_map_for_summary(topic_summary, papers_df)

    # --- Piecewise y-axis helpers for zoom view ---
    def _t_y(y: float) -> float:
        """Piecewise transform to expand 0–5 while keeping max at 40."""
        y = float(y)
        if y <= 5.0:
            return y * 3.0  # 0–5 -> 0–15
        # 5–40 -> 15–40
        return 15.0 + (y - 5.0) * (25.0 / 35.0)

    def _tick_map(vals: List[float]) -> Tuple[List[float], List[str]]:
        tv = [float(v) for v in vals]
        return [ _t_y(v) for v in tv ], [ f"{v:g}" for v in tv ]

    tick_vals_base = [0, 1, 2, 3, 4, 5, 10, 15, 20, 25, 30, 35, 40]
    tickvals_t, ticktext_t = _tick_map(tick_vals_base)

    def _legend_html(rows: List[Dict[str, Any]]) -> str:
        items = []
        for r in rows:
            tid = int(r["topic_id"])
            nm = str(r["name"])
            col = color_for_topic_id(tid, topic_color_map)
            items.append(
                f"<div class='leg-item'><span class='sw' style='background:{col}'></span><span class='lt'>{tid} {nm}</span></div>"
            )
        return "\n".join(items)

    role_label = {
        "SPECIAL": "특집(SPECIAL)",
        "TREND": "동향(TREND)",
        "THEMATIC": "쟁점/기획(THEMATIC)",
    }
    roles = ["SPECIAL", "TREND", "THEMATIC"]

    def _build_top_df(df_role: pd.DataFrame) -> pd.DataFrame:
        totals: List[float] = []
        maps: List[Dict[int, float]] = []
        for (a, b) in bins:
            sub = df_role[(df_role["issue_no_num"] >= int(a)) & (df_role["issue_no_num"] <= int(b))].copy()
            n = float(sub["weight"].sum()) if has_weight else float(len(sub))
            totals.append(n)
            maps.append(_topic_mass_map(sub))
        if any(t <= 0 for t in totals):
            return pd.DataFrame()

        all_tids: set[int] = set()
        for m in maps:
            all_tids |= set(int(k) for k in m.keys())

        rows: List[Dict[str, Any]] = []
        for tid in sorted(all_tids):
            shares: List[float] = []
            for i in range(len(bins)):
                mass = float(maps[i].get(int(tid), 0.0))
                shares.append((mass / float(totals[i])) * 100.0)
            d = float(shares[-1] - shares[0])
            nm = topic_name_map.get(int(tid), f"Topic {int(tid)}")
            nm_short = str(nm)
            if len(nm_short) > 42:
                nm_short = nm_short[:39] + "…"
            row = {"topic_id": int(tid), "name": nm_short, "delta": d}
            for i in range(len(bins)):
                row[f"share_{x_labels[i]}"] = float(shares[i])
            rows.append(row)

        out = pd.DataFrame(rows)
        if out.empty:
            return out
        return out.sort_values("delta", ascending=False).head(int(top_n)).copy()

    def _make_fig(df_top: pd.DataFrame, subtitle: str, y_max: float | None, piecewise: bool = False) -> go.Figure:
        fig = go.Figure()
        if df_top is None or df_top.empty:
            fig.update_layout(title=f"{subtitle} (no data)")
            return fig

        for idx, r in enumerate(df_top.to_dict("records")):
            tid = int(r["topic_id"])
            nm = str(r["name"])
            y_raw = [float(r[f"share_{lab}"]) for lab in x_labels]
            y = [(_t_y(v) if piecewise else v) for v in y_raw]
            fig.add_trace(go.Scatter(
                x=x_labels,
                y=y,
                mode="lines+markers",
                name=f"{tid}. {nm}",
                line=dict(width=2.6, color=color_for_topic_id(tid, topic_color_map)),
                marker=dict(size=7),
                hovertemplate=(
                    f"<b>Topic {tid}</b><br>{nm}<br>구간=%{{x}}<br>Share=%{{y:.2f}}%<extra></extra>"
                ),
                showlegend=False,
                connectgaps=True,
            ))

        # start labels (left) with collision avoidance (no arrows)
        first_x = x_labels[0]
        label_rows: List[Dict[str, Any]] = []
        for r in df_top.to_dict("records"):
            tid = int(r["topic_id"])
            nm = str(r["name"])
            nm2 = nm if len(nm) <= 18 else (nm[:17] + "…")
            y_first_raw = float(r[f"share_{first_x}"])
            y_point = _t_y(y_first_raw) if piecewise else y_first_raw
            label_rows.append({
                "tid": tid,
                "text": f"{tid} {nm2}",
                "y_point": float(y_point),
            })

        label_rows.sort(key=lambda d: d["y_point"])  # bottom->top
        y_min, y_max2 = 0.0, 40.0
        min_gap = 1.1
        y_adj: List[float] = []
        for i, d in enumerate(label_rows):
            y = float(d["y_point"])
            if i == 0:
                y_adj.append(max(y_min, min(y, y_max2)))
            else:
                y_adj.append(max(y, y_adj[-1] + min_gap))
        overflow = y_adj[-1] - y_max2 if y_adj else 0.0
        if overflow > 0:
            y_adj = [max(y_min, yy - overflow) for yy in y_adj]
            for i in range(len(y_adj) - 2, -1, -1):
                y_adj[i] = min(y_adj[i], y_adj[i + 1] - min_gap)
                y_adj[i] = max(y_min, y_adj[i])

        annotations = []
        for d, ylab in zip(label_rows, y_adj):
            tid = int(d["tid"])
            annotations.append(dict(
                x=first_x,
                y=float(ylab),
                xref="x",
                yref="y",
                text=d["text"],
                xanchor="right",
                yanchor="middle",
                showarrow=False,
                xshift=-8,
                font=dict(size=11, color="white"),
                bgcolor=color_for_topic_id(tid, topic_color_map),
                bordercolor="rgba(0,0,0,0)",
                borderwidth=0,
            ))
        fig.update_layout(annotations=annotations)

        fig.update_layout(
            title=subtitle,
            xaxis_title="구간(권호)",
            yaxis_title="구간 내 점유율",
            height=560,
            margin=dict(l=220, r=40, t=70, b=70),
        )
        fig.update_yaxes(rangemode="tozero")
        if piecewise:
            fig.update_yaxes(range=[0, 40], tickmode="array", tickvals=tickvals_t, ticktext=ticktext_t)
        elif y_max is not None and y_max > 0:
            fig.update_yaxes(range=[0, float(y_max)])
        return fig

    html_parts = [
        "<!doctype html>",
        "<html lang='ko'><head><meta charset='utf-8'>",
        "<title>02_b 꼭지별 토픽 점유율 추세</title>",
        "<style>",
        "body{font-family:Arial, sans-serif;}",
        ".note{color:#555;font-size:12px;margin:8px 0 12px 0;}",
        "h3{margin-top:26px;}",
        ".wrap{display:flex;gap:16px;align-items:flex-start;}",
        ".legend{width:260px;position:sticky;top:10px;}",
        ".leg-item{display:flex;gap:8px;align-items:center;margin:6px 0;}",
        ".sw{width:12px;height:12px;border-radius:2px;display:inline-block;}",
        ".lt{font-size:13px;}",
        ".content{flex:1;min-width:0;}",
        ".tblwrap{overflow-x:auto;}",
        ".grid{display:grid;grid-template-columns:1fr;gap:18px;}",
        "table{border-collapse:collapse;width:100%;}",
        "th,td{border:1px solid #ddd;padding:6px;font-size:12px;}",
        "th{background:#f3f3f3;position:sticky;top:0;}",
        "</style>",
        "</head><body>",
        "<h2>02_b 꼭지별(특집/동향/쟁점) 토픽 점유율 추세</h2>",
        "<div class='note'>각 꼭지(issue_role)별로 권호를 6구간으로 나눈 뒤, Δpp(last-first) 내림차순 정렬 토픽의 구간 내 점유율 추세를 시각화합니다.</div>",
        "<div class='note'>각 선의 오른쪽 끝 라벨은 <b>topic_id + 축약 이름</b>입니다. 라벨은 겹침을 줄이기 위해 상하로 교차 이동(stagger) 처리했습니다.</div>",
    ]

    for role in roles:
        sub = df0[df0["issue_role"].astype(str).str.strip() == role].copy()
        html_parts.append(f"<h3>{role_label.get(role, role)}</h3>")
        if sub.empty:
            html_parts.append("<div class='note'>(no data)</div>")
            continue

        top_df = _build_top_df(sub)
        if top_df is None or top_df.empty:
            html_parts.append("<div class='note'>(no data for bins)</div>")
            continue

        # y ranges
        y_vals = []
        for _, rr in top_df.iterrows():
            for lab in x_labels:
                y_vals.append(float(rr[f"share_{lab}"]))
        y_max_full = (max(y_vals) * 1.12) if y_vals else None
        y_q90 = float(np.quantile(np.array(y_vals, dtype=float), 0.90)) if y_vals else None
        y_max_zoom = (y_q90 * 1.15) if (y_q90 is not None and y_q90 > 0) else y_max_full

        legend_html = _legend_html(top_df.to_dict("records"))

        fig_full = _make_fig(top_df, f"{role_label.get(role, role)} — 전체 스케일", y_max_full, piecewise=False)
        fig_zoom = _make_fig(top_df, f"{role_label.get(role, role)} — 확대 스케일(0–5 확대)", 40, piecewise=True)

        html_parts.append("<div class='wrap'>")
        html_parts.append(f"<div class='legend'>{legend_html}</div>")
        html_parts.append("<div class='content'>")
        html_parts.append("<div class='grid'>")
        html_parts.append(fig_full.to_html(full_html=False, include_plotlyjs='cdn'))
        html_parts.append(fig_zoom.to_html(full_html=False, include_plotlyjs='cdn'))
        html_parts.append("</div>")

        # table
        keep_cols = ["topic_id", "name", "delta"] + [f"share_{lab}" for lab in x_labels]
        tbl = top_df[keep_cols].copy()
        rename = {"topic_id": "Topic", "name": "Name", "delta": "Δpp(last-first)"}
        for lab in x_labels:
            rename[f"share_{lab}"] = f"Share%_{lab}"
        tbl = tbl.rename(columns=rename)
        for c in tbl.columns:
            if isinstance(c, str) and c.startswith("Share%_"):
                tbl[c] = tbl[c].map(lambda v: f"{float(v):.2f}")
        tbl["Δpp(last-first)"] = tbl["Δpp(last-first)"].map(lambda v: f"{float(v):+.2f}")
        html_parts.append("<h4>선정 토픽 요약</h4>")
        html_parts.append("<div class='tblwrap'>")
        html_parts.append(tbl.to_html(index=False, escape=False))
        html_parts.append("</div>")
        html_parts.append("</div>")  # content
        html_parts.append("</div>")  # wrap

    html_parts.append("</body></html>")
    out_path.write_text("\n".join(html_parts), encoding="utf-8")
    print(f"[OUTPUT] {out_path}")

    # Also export to Excel (same stem)
    try:
        xlsx_path = out_path.with_suffix(".xlsx")
        roles_x = ["SPECIAL", "TREND", "THEMATIC"]
        with pd.ExcelWriter(xlsx_path, engine="openpyxl") as xw:
            for role in roles_x:
                sub = df0[df0["issue_role"].astype(str).str.strip() == role].copy()
                if sub.empty:
                    continue
                top_df_role = _build_top_df(sub)
                if top_df_role is None or top_df_role.empty:
                    continue
                keep_cols = ["topic_id", "name", "delta"] + [f"share_{lab}" for lab in x_labels]
                tbl = top_df_role[keep_cols].copy()
                rename = {"topic_id": "Topic", "name": "Name", "delta": "Δpp(last-first)"}
                for lab in x_labels:
                    rename[f"share_{lab}"] = f"Share%_{lab}"
                tbl = tbl.rename(columns=rename)
                tbl.to_excel(xw, index=False, sheet_name=role[:31])
        print(f"[OUTPUT] {xlsx_path}")
    except Exception as e:
        print(f"[WARNING] Failed to write Excel for 02_b-2: {e}")



def create_paper_diversity_trends(
    papers_df: pd.DataFrame,
    out_path: Path,
    time_col: str = "issue_no_num",
) -> None:
    """Paper-level topic diversity/concentration trends over time.

    Uses paper-normalized weights when available.
    Produces 3 line charts in one HTML:
      - normalized entropy (avg)
      - max_share (avg)
      - herfindahl (avg)
    """
    if papers_df is None or papers_df.empty:
        print("[SKIP] papers_df 비어있어 다양성/집중도 추세를 생략합니다.")
        return
    if "paper_id" not in papers_df.columns or "topic_id" not in papers_df.columns:
        print("[SKIP] paper_id/topic_id가 없어 다양성/집중도 추세를 생략합니다.")
        return

    df = papers_df.copy()
    df = ensure_issue_no_num_strict(df)
    if time_col not in df.columns or df[time_col].isna().all():
        print(f"[SKIP] {time_col} 정보가 없어 다양성/집중도 추세를 생략합니다.")
        return

    # Build per-paper distribution matrix
    mat = _paper_topic_matrix(df)
    metrics = _paper_diversity_metrics(mat)
    metrics = _attach_issue_year(metrics, df)
    metrics = metrics.dropna(subset=[time_col]).copy()
    metrics[time_col] = pd.to_numeric(metrics[time_col], errors="coerce").astype(int)

    g = metrics.groupby(time_col).agg(
        entropy_norm_mean=("entropy_norm", "mean"),
        max_share_mean=("max_share", "mean"),
        herfindahl_mean=("herfindahl", "mean"),
        eff_topics_mean=("eff_topics", "mean"),
        n_papers=("paper_id", "nunique"),
    ).reset_index().sort_values(time_col)

    # Plotly figure (three traces + optional eff_topics)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=g[time_col], y=g["entropy_norm_mean"], mode="lines+markers", name="Entropy(norm)"))
    fig.add_trace(go.Scatter(x=g[time_col], y=g["max_share_mean"], mode="lines+markers", name="Max share"))
    fig.add_trace(go.Scatter(x=g[time_col], y=g["herfindahl_mean"], mode="lines+markers", name="Herfindahl"))

    fig.update_layout(
        title="논문별 토픽 다양성(엔트로피) 및 집중도 추세",
        xaxis_title=time_col,
        yaxis_title="값(평균)",
        height=650,
        margin=dict(l=40, r=40, t=70, b=60),
        legend_title="지표",
    )

    note = (
        "Entropy(norm)=논문 내 토픽분포 Shannon entropy를 log(K)로 정규화(0~1). "
        "Max share=논문에서 가장 큰 토픽 비중. Herfindahl=Σ p_i^2 (클수록 집중). "
        "paper-normalized(weight)라면 논문 길이/청크 수 편향이 제거된 상태의 추세입니다."
    )

    html = "\n".join([
        "<!doctype html>",
        "<html lang='ko'><head><meta charset='utf-8'>",
        "<title>논문별 다양성/집중도 추세</title>",
        "<style>body{font-family:Arial, sans-serif;} .note{color:#555;font-size:12px;margin:8px 0 12px 0;} table{border-collapse:collapse;} th,td{border:1px solid #ddd;padding:6px;font-size:12px;}</style>",
        "</head><body>",
        "<h2>논문별 토픽 다양성(엔트로피) 및 집중도 추세</h2>",
        f"<div class='note'>{note}</div>",
        fig.to_html(full_html=False, include_plotlyjs='cdn'),
        "<h3>요약(호별 평균)</h3>",
        g.to_html(index=False, escape=False),
        "</body></html>",
    ])
    out_path.write_text(html, encoding="utf-8")
    print(f"[OUTPUT] {out_path}")

    # Also export to Excel (same stem)
    try:
        xlsx_path = out_path.with_suffix(".xlsx")
        with pd.ExcelWriter(xlsx_path, engine="openpyxl") as xw:
            g.to_excel(xw, index=False, sheet_name="issue_summary")
        print(f"[OUTPUT] {xlsx_path}")
    except Exception as e:
        print(f"[WARNING] Failed to write Excel for 05: {e}")

# ---- (NEW) Section topic distribution + per-bucket top-5 topic ranking ----
def _cooccurrence_matrix_from_papers(mat: pd.DataFrame, top_m: int = 3) -> pd.DataFrame:
    """Build topic co-occurrence matrix from paper×topic distribution.

    For each paper, take top_m topics by weight and add +1 to each pair.
    Returns symmetric matrix indexed by topic_id.
    """
    if mat is None or mat.empty:
        return pd.DataFrame()

    topics = list(mat.columns)
    idx = {t: i for i, t in enumerate(topics)}
    n = len(topics)
    M = np.zeros((n, n), dtype=float)

    for _, row in mat.iterrows():
        vals = row.to_numpy(dtype=float)
        if vals.sum() <= 0:
            continue
        # top_m indices
        k = min(int(top_m), len(vals))
        top_idx = np.argsort(vals)[::-1][:k]
        top_topics = [topics[i] for i in top_idx if vals[i] > 0]
        if len(top_topics) < 2:
            continue
        for i in range(len(top_topics)):
            for j in range(i + 1, len(top_topics)):
                a, b = top_topics[i], top_topics[j]
                ia, ib = idx[a], idx[b]
                M[ia, ib] += 1.0
                M[ib, ia] += 1.0

    out = pd.DataFrame(M, index=topics, columns=topics)
    return out


def create_topic_cooccurrence_change_heatmap(
    papers_df: pd.DataFrame,
    out_path: Path,
    ranges: List[Tuple[str, Tuple[int, int]]] | None = None,
    top_m: int = 3,
) -> None:
    """토픽 공존(co-occurrence) 구조의 변화(구간별) 시각화.

    - 구간별로 paper×topic 분포를 만든 뒤, 각 논문에서 상위 top_m 토픽을 선택
    - 토픽쌍 동시출현 횟수로 공존 행렬을 만든 다음
    - 구간별 heatmap을 HTML로 출력
    """
    if papers_df is None or papers_df.empty:
        print("[SKIP] papers_df 비어있어 공존 구조 변화를 생략합니다.")
        return
    df = ensure_issue_no_num_strict(papers_df.copy())
    if "issue_no_num" not in df.columns or df["issue_no_num"].isna().all():
        print("[SKIP] issue_no_num 정보가 없어 공존 구조 변화를 생략합니다.")
        return

    df["issue_no_num"] = pd.to_numeric(df["issue_no_num"], errors="coerce")
    df = df.dropna(subset=["issue_no_num", "paper_id", "topic_id"]).copy()
    df["issue_no_num"] = df["issue_no_num"].astype(int)

    if ranges is None:
        ranges = [
            ("early(1-20)", (1, 20)),
            ("mid(21-40)", (21, 40)),
            ("late(41-59)", (41, 59)),
        ]

    # First pass: compute co-occurrence matrices for each range and find global_max
    co_by_label: List[Tuple[str, pd.DataFrame]] = []
    global_max = 0.0
    for label, (a, b) in ranges:
        sub = df[(df["issue_no_num"] >= int(a)) & (df["issue_no_num"] <= int(b))].copy()
        if sub.empty:
            co_by_label.append((label, None))
            continue
        mat = _paper_topic_matrix(sub)
        co = _cooccurrence_matrix_from_papers(mat, top_m=top_m)
        if co.empty:
            co_by_label.append((label, None))
            continue
        global_max = max(global_max, float(co.to_numpy(dtype=float).max()))
        co_by_label.append((label, co))

    html_parts = [
        "<!doctype html>",
        "<html lang='ko'><head><meta charset='utf-8'>",
        "<title>토픽 공존 네트워크 변화</title>",
        "<style>body{font-family:Arial, sans-serif;} .note{color:#555;font-size:12px;margin:8px 0 12px 0;"
        " .grid{display:grid;grid-template-columns:repeat(3, 1fr);gap:14px;align-items:start;} "
        ".cell{border:1px solid #eee;padding:8px;border-radius:8px;} .cell h3{margin:6px 0 10px 0;font-size:16px;}</style>",
        "</head><body>",
        "<h2>토픽 공존(co-occurrence) 구조 변화</h2>",
        f"<div class='note'>각 논문에서 상위 {int(top_m)}개 토픽을 선택해 토픽쌍 동시출현 횟수로 공존 행렬을 만듭니다.</div>",
        "<div class='grid'>",
    ]

    for idx, (label, co) in enumerate(co_by_label):
        if co is None:
            html_parts.append(f"<div class='cell'><h3>{label}</h3><div class='note'>(no data)</div></div>")
            continue
        z = co.to_numpy(dtype=float)
        fig = go.Figure(data=go.Heatmap(
            z=z,
            x=[str(c) for c in co.columns],
            y=[str(i) for i in co.index],
            colorbar=dict(title="co-occur"),
            colorscale="Viridis",
            zmin=0,
            zmax=global_max,
        ))
        fig.update_layout(
            title=f"공존 행렬: {label}",
            xaxis_title="topic_id",
            yaxis_title="topic_id",
            height=700,
            margin=dict(l=60, r=40, t=70, b=60),
        )
        html_parts.append(f"<div class='cell'><h3>{label}</h3>")
        html_parts.append(fig.to_html(full_html=False, include_plotlyjs='cdn'))
        html_parts.append("</div>")

    html_parts.append("</div>")  # close grid
    html_parts.append("</body></html>")
    out_path.write_text("\n".join(html_parts), encoding="utf-8")
    print(f"[OUTPUT] {out_path}")

    # Also export to Excel (same stem)
    try:
        xlsx_path = out_path.with_suffix(".xlsx")
        with pd.ExcelWriter(xlsx_path, engine="openpyxl") as xw:
            for label, co in co_by_label:
                if co is None or co.empty:
                    continue
                sheet = re.sub(r"[^0-9A-Za-z가-힣_-]+", "_", str(label))[:31] or "sheet"
                co.to_excel(xw, sheet_name=sheet)
        print(f"[OUTPUT] {xlsx_path}")
    except Exception as e:
        print(f"[WARNING] Failed to write Excel for 06a: {e}")


# ---- (NEW) Network visualization for topic co-occurrence ----

def _circle_layout(nodes: List[int]) -> Dict[int, Tuple[float, float]]:
    """Simple deterministic circle layout for nodes."""
    n = max(1, len(nodes))
    pos: Dict[int, Tuple[float, float]] = {}
    for i, nid in enumerate(nodes):
        ang = 2.0 * math.pi * (i / n)
        pos[int(nid)] = (float(math.cos(ang)), float(math.sin(ang)))
    return pos


def _layout_positions(
    nodes: List[int],
    edges: List[Tuple[int, int, float]],
    layout_mode: str = "circle",
) -> Dict[int, Tuple[float, float]]:
    mode = (layout_mode or "circle").strip().lower()
    nodes_i = [int(n) for n in nodes]

    # ---------- SPRING (stable core, no artificial compression) ----------
    if mode == "spring" and nx is not None and len(nodes_i) >= 2:
        try:
            G = nx.Graph()
            G.add_nodes_from(nodes_i)

            max_w = max([float(w) for _, _, w in edges], default=1.0)
            if max_w <= 0:
                max_w = 1.0

            gamma = 1.6
            for a, b, w in edges:
                wn = (float(w) / max_w) ** gamma
                G.add_edge(int(a), int(b), weight=wn)

            k = 1.6 / math.sqrt(max(len(nodes_i), 2))

            pos_nx = nx.spring_layout(
                G,
                seed=42,
                weight="weight",
                k=k,
                iterations=700,
                threshold=1e-4,
                scale=1.0,
            )

            pos = {int(k0): np.array(v0, dtype=float) for k0, v0 in pos_nx.items()}

            # mild overlap prevention
            min_dist = 0.08
            for _ in range(40):
                moved = 0.0
                keys = list(pos.keys())
                for i in range(len(keys)):
                    for j in range(i + 1, len(keys)):
                        a = keys[i]
                        b = keys[j]
                        d = pos[b] - pos[a]
                        dist = float(np.linalg.norm(d))
                        if dist < 1e-9:
                            continue
                        if dist < min_dist:
                            push = (min_dist - dist) * 0.5
                            u = d / dist
                            pos[a] -= u * push
                            pos[b] += u * push
                            moved += push
                if moved < 1e-5:
                    break

            xs = np.array([v[0] for v in pos.values()])
            ys = np.array([v[1] for v in pos.values()])
            x_span = float(xs.max() - xs.min())
            y_span = float(ys.max() - ys.min())

            sx = 1.8 / max(x_span, 1e-6)
            sy = 1.8 / max(y_span, 1e-6)

            for n in pos:
                pos[n][0] *= sx
                pos[n][1] *= sy

            return {int(k0): (float(v0[0]), float(v0[1])) for k0, v0 in pos.items()}
        except Exception:
            pass

    # ---------- FORCEATLAS2-STYLE ----------
    if mode == "forceatlas2" and nx is not None and len(nodes_i) >= 2:
        try:
            G = nx.Graph()
            G.add_nodes_from(nodes_i)

            max_w = max([float(w) for _, _, w in edges], default=1.0)
            if max_w <= 0:
                max_w = 1.0

            for a, b, w in edges:
                G.add_edge(int(a), int(b), weight=float(w) / max_w)

            pos_nx = nx.spring_layout(
                G,
                seed=42,
                weight="weight",
                k=3.5 / math.sqrt(max(len(nodes_i), 2)),
                iterations=500,
                threshold=1e-4,
                scale=1.0,
            )

            pos = {int(k0): np.array(v0, dtype=float) for k0, v0 in pos_nx.items()}

            # --- Custom recentering and scaling for isolated/core nodes ---
            # Separate connected vs isolated nodes
            iso_nodes = [n for n in nodes_i if G.degree(n) == 0]
            conn_nodes = [n for n in nodes_i if G.degree(n) > 0]

            # Recenter using connected core only
            if conn_nodes:
                cx = float(np.mean([pos[int(n)][0] for n in conn_nodes]))
                cy = float(np.mean([pos[int(n)][1] for n in conn_nodes]))
                for n in pos:
                    pos[n][0] -= cx
                    pos[n][1] -= cy

            # Normalize connected core radius
            if conn_nodes:
                core_R = 1.4
                dmax = max(float(np.linalg.norm(pos[int(n)])) for n in conn_nodes)
                if dmax > 1e-6:
                    scale_core = core_R / dmax
                    for n in conn_nodes:
                        pos[int(n)] *= scale_core

            # Place isolated nodes slightly outside the core (not extreme)
            if iso_nodes:
                outer_R = 1.9
                iso_sorted = sorted(int(n) for n in iso_nodes)
                m = len(iso_sorted)
                for i, n in enumerate(iso_sorted):
                    ang = 2.0 * math.pi * (i / max(m, 1))
                    pos[int(n)] = np.array([
                        outer_R * math.cos(ang),
                        outer_R * math.sin(ang)
                    ], dtype=float)

            # mild overlap relaxation (less aggressive than spring)
            min_dist = 0.07
            for _ in range(30):
                moved = 0.0
                keys = list(pos.keys())
                for i in range(len(keys)):
                    for j in range(i + 1, len(keys)):
                        a = keys[i]
                        b = keys[j]
                        d = pos[b] - pos[a]
                        dist = float(np.linalg.norm(d))
                        if dist < 1e-9:
                            continue
                        if dist < min_dist:
                            push = (min_dist - dist) * 0.5
                            u = d / dist
                            pos[a] -= u * push
                            pos[b] += u * push
                            moved += push
                if moved < 1e-5:
                    break

            xs = np.array([v[0] for v in pos.values()])
            ys = np.array([v[1] for v in pos.values()])
            x_span = float(xs.max() - xs.min())
            y_span = float(ys.max() - ys.min())

            # slightly reduced global scaling to avoid extreme spreading
            sx = 1.7 / max(x_span, 1e-6)
            sy = 1.7 / max(y_span, 1e-6)

            for n in pos:
                pos[n][0] *= sx
                pos[n][1] *= sy

            return {int(k0): (float(v0[0]), float(v0[1])) for k0, v0 in pos.items()}
        except Exception:
            pass

    # ---------- CIRCLE ----------
    return _circle_layout(nodes_i)


def _topic_name_map(topic_summary: pd.DataFrame) -> Dict[int, str]:
    """Build robust topic_id -> name map from topic_summary (Topic key normalized to int)."""
    mp: Dict[int, str] = {}
    if topic_summary is None or topic_summary.empty:
        return mp

    topic_summary = apply_custom_topic_names(topic_summary)
    if "Topic" not in topic_summary.columns:
        return mp

    if (not RUNTIME_USE_CUSTOM_TOPIC_SETTINGS) and ("Name" in topic_summary.columns):
        name_col = "Name"
    elif "CustomName" in topic_summary.columns:
        name_col = "CustomName"
    elif "Name" in topic_summary.columns:
        name_col = "Name"
    else:
        name_col = "Topic"

    if name_col not in topic_summary.columns:
        return mp

    for _, row in topic_summary.iterrows():
        try:
            tid = int(row.get("Topic"))
        except Exception:
            continue
        nm = str(row.get(name_col, "") or "").strip()
        if nm:
            mp[tid] = nm

    # ---- conservative alias for legacy 0-based ids ----
    # Only map 0 -> 1 when topic 1 exists and topic 0 is absent.
    if (1 in mp) and (0 not in mp):
        mp[0] = mp[1]

    return mp


def _build_edge_list_from_co(co: pd.DataFrame, top_edges: int = 40) -> List[Tuple[int, int, float]]:
    """Return a list of (a,b,w) edges from a symmetric co-occurrence matrix."""
    if co is None or co.empty:
        return []
    topics = [int(t) for t in co.columns.tolist()]
    z = co.to_numpy(dtype=float)
    edges: List[Tuple[int, int, float]] = []
    n = len(topics)
    for i in range(n):
        for j in range(i + 1, n):
            w = float(z[i, j])
            if w <= 0:
                continue
            edges.append((topics[i], topics[j], w))
    edges.sort(key=lambda x: x[2], reverse=True)
    return edges[: int(top_edges)]


def _network_figure_from_edges(
    nodes: List[int],
    edges: List[Tuple[int, int, float]],
    topic_name_map: Dict[int, str],
    topic_color_map: Dict[int, str],
    title: str,
    layout_mode: str = "circle",
) -> go.Figure:
    """Create a Plotly network figure (circle layout) from edge list.

    Improvements:
      - per-edge traces so line width can encode weight
      - edge hover tooltips via invisible midpoint markers
      - node hover shows id + short name
    """
    nodes_sorted = [int(n) for n in nodes]
    pos = _layout_positions(nodes_sorted, edges, layout_mode=layout_mode)

    # Edge traces (one per edge to vary width/opacity)
    edge_traces: List[go.Scatter] = []
    mid_x: List[float] = []
    mid_y: List[float] = []
    mid_text: List[str] = []

    max_w = max([float(w) for _, _, w in edges], default=0.0)
    if max_w <= 0:
        max_w = 1.0

    for a, b, w in edges:
        a = int(a)
        b = int(b)
        xa, ya = pos[a]
        xb, yb = pos[b]
        ww = float(w)
        geom_len = float(math.hypot(xb - xa, yb - ya))

        # Stronger visual contrast for weight
        lw = 0.5 + 8.5 * ((ww / max_w) ** 1.6)
        op = 0.25 + 0.65 * ((ww / max_w) ** 1.4)

        edge_traces.append(
            go.Scatter(
                x=[xa, xb],
                y=[ya, yb],
                mode="lines",
                line=dict(width=lw, color=f"rgba(80,80,80,{op:.3f})"),
                hoverinfo="none",
                showlegend=False,
            )
        )

        mx = (xa + xb) / 2.0
        my = (ya + yb) / 2.0
        mid_x.append(mx)
        mid_y.append(my)
        mid_text.append(f"edge {a}–{b}: {ww:.0f} (co-occur)<br>length: {geom_len:.3f}")

    # Invisible midpoint markers to enable edge hover
    mid_trace = go.Scatter(
        x=mid_x,
        y=mid_y,
        mode="markers",
        marker=dict(size=10, opacity=0.0),
        hovertext=mid_text,
        hoverinfo="text",
        showlegend=False,
    )

    # Node trace
    node_x = [pos[int(n)][0] for n in nodes_sorted]
    node_y = [pos[int(n)][1] for n in nodes_sorted]

    node_hover = []
    for n in nodes_sorted:
        nm = topic_name_map.get(int(n), f"Topic {int(n)}")
        nm_short = str(nm)
        if len(nm_short) > 60:
            nm_short = nm_short[:57] + "…"
        node_hover.append(f"{int(n)}. {nm_short}")

    # Node size proportional to weighted degree (sum incident edge weights)
    deg_w: Dict[int, float] = {int(n): 0.0 for n in nodes_sorted}
    for a, b, w in edges:
        deg_w[int(a)] = deg_w.get(int(a), 0.0) + float(w)
        deg_w[int(b)] = deg_w.get(int(b), 0.0) + float(w)
    sizes = [max(10.0, min(34.0, 10.0 + math.sqrt(deg_w[int(n)]))) for n in nodes_sorted]

    node_trace = go.Scatter(
        x=node_x,
        y=node_y,
        mode="markers+text",
        text=[str(int(n)) for n in nodes_sorted],
        textposition="middle center",
        hovertext=node_hover,
        hoverinfo="text",
        marker=dict(
            size=sizes,
            color=[color_for_topic_id(int(n), topic_color_map) for n in nodes_sorted],
            line=dict(width=1),
            opacity=0.95,
        ),
        showlegend=False,
    )

    fig = go.Figure(data=[*edge_traces, mid_trace, node_trace])
    fig.update_layout(
        title=title,
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        height=650,
        margin=dict(l=20, r=20, t=60, b=20),
    )
    return fig


def create_topic_cooccurrence_change_network(
    papers_df: pd.DataFrame,
    topic_summary: pd.DataFrame,
    out_path: Path,
    ranges: List[Tuple[str, Tuple[int, int]]] | None = None,
    top_m: int = 3,
    top_edges: int = 40,
    layout_mode: str = "circle",
) -> None:
    """토픽 공존 구조 변화를 네트워크(그래프)로 시각화.

    - 구간별로 paper×topic 분포를 만든 뒤, 각 논문에서 상위 top_m 토픽을 선택
    - 토픽쌍 동시출현 횟수(co-occurrence)를 계산
    - 구간별로 상위 top_edges 개의 강한 연결만 보여주는 네트워크를 생성

    NOTE: layout_mode='circle' 또는 'spring' (networkx 있으면 spring 사용).
    """
    if papers_df is None or papers_df.empty:
        print("[SKIP] papers_df 비어있어 공존 네트워크(네트워크 뷰)를 생략합니다.")
        return

    df = ensure_issue_no_num_strict(papers_df.copy())
    if "issue_no_num" not in df.columns or df["issue_no_num"].isna().all():
        print("[SKIP] issue_no_num 정보가 없어 공존 네트워크(네트워크 뷰)를 생략합니다.")
        return

    df["issue_no_num"] = pd.to_numeric(df["issue_no_num"], errors="coerce")
    df = df.dropna(subset=["issue_no_num", "paper_id", "topic_id"]).copy()
    df["issue_no_num"] = df["issue_no_num"].astype(int)

    if ranges is None:
        ranges = [
            ("early(1-20)", (1, 20)),
            ("mid(21-40)", (21, 40)),
            ("late(41-59)", (41, 59)),
        ]

    tmap = _topic_name_map(topic_summary)
    topic_color_map = _topic_color_map_for_summary(topic_summary, df)

    # compute per-range co matrices
    co_by_label: List[Tuple[str, pd.DataFrame | None]] = []
    for label, (a, b) in ranges:
        sub = df[(df["issue_no_num"] >= int(a)) & (df["issue_no_num"] <= int(b))].copy()
        if sub.empty:
            co_by_label.append((label, None))
            continue
        mat = _paper_topic_matrix(sub)
        co = _cooccurrence_matrix_from_papers(mat, top_m=top_m)
        if co is None or co.empty:
            co_by_label.append((label, None))
            continue
        co_by_label.append((label, co))

    # Use a consistent node set across panels for comparability
    all_nodes_set: set[int] = set()
    for _, co in co_by_label:
        if co is None or co.empty:
            continue
        all_nodes_set.update([int(t) for t in co.columns.tolist()])
    all_nodes = sorted(all_nodes_set)
    if (layout_mode or "").strip().lower() == "spring" and nx is None:
        print("[INFO] networkx 미설치: spring 레이아웃 요청을 circle로 대체합니다.")

    # HTML grid (3 columns)
    html_parts = [
        "<!doctype html>",
        "<html lang='ko'><head><meta charset='utf-8'>",
        "<title>토픽 공존 네트워크 변화 (네트워크)</title>",
        "<style>"
        "body{font-family:Arial, sans-serif;}"
        ".note{color:#555;font-size:12px;margin:8px 0 12px 0;}"
        ".grid{display:grid;grid-template-columns:repeat(3, minmax(0, 1fr));gap:18px;align-items:start;width:100%;}"
        ".cell{border:1px solid #eee;padding:10px;border-radius:8px;min-width:0;}"
        ".cell h3{margin:6px 0 10px 0;font-size:16px;}"
        "</style>",
        "</head><body>",
        "<h2>토픽 공존(co-occurrence) 구조 변화 — 네트워크 뷰</h2>",
        f"<div class='note'>각 논문에서 상위 {int(top_m)}개 토픽을 선택해 토픽쌍 동시출현(co-occurrence) 횟수를 계산합니다. 이 네트워크는 구간별 상위 {int(top_edges)}개의 강한 연결만 표시하며, 노드 크기는 연결 가중치 합(가중차수)에 비례합니다. 선(엣지) 굵기/진하기는 동시출현 횟수에 비례하고, 선 위에 마우스를 올리면 연결 강도를 확인할 수 있습니다.</div>",
        f"<div class='note'>레이아웃 모드: {(layout_mode or 'circle').strip().lower()}</div>",
        "<div class='note'><b>해석 가이드(중요):</b> 엣지(선) 굵기/진하기는 동시출현(co-occur) 횟수에 비례합니다. <b>spring 레이아웃</b>에서는 강한 연결이 대체로 더 짧아지도록(가중치 대비를 강화) 설정했지만, 노드 간 거리는 전체 네트워크 균형의 결과이므로 <b>정확한 강도는 반드시 엣지 hover의 co-occur 숫자</b>로 확인하세요.</div>",
        "<div class='grid'>",
    ]

    for label, co in co_by_label:
        if co is None or co.empty:
            html_parts.append(f"<div class='cell'><h3>{label}</h3><div class='note'>(no data)</div></div>")
            continue

        edges = _build_edge_list_from_co(co, top_edges=top_edges)
        fig = _network_figure_from_edges(
            all_nodes,
            edges,
            tmap,
            topic_color_map,
            title=f"네트워크: {label}",
            layout_mode=layout_mode,
        )

        html_parts.append(f"<div class='cell'><h3>{label}</h3>")
        html_parts.append(fig.to_html(full_html=False, include_plotlyjs='cdn'))
        html_parts.append("</div>")

    html_parts.append("</div>")
    html_parts.append("</body></html>")
    out_path.write_text("\n".join(html_parts), encoding="utf-8")
    print(f"[OUTPUT] {out_path}")

    # Also export to Excel (same stem)
    try:
        xlsx_path = out_path.with_suffix(".xlsx")
        with pd.ExcelWriter(xlsx_path, engine="openpyxl") as xw:
            for label, co in co_by_label:
                if co is None or co.empty:
                    continue
                edges = _build_edge_list_from_co(co, top_edges=top_edges)
                edge_rows: List[Dict[str, Any]] = []
                for a, b, w in edges:
                    edge_rows.append(
                        {
                            "source_topic_id": int(a),
                            "source_name": str(tmap.get(int(a), f"Topic {int(a)}")),
                            "target_topic_id": int(b),
                            "target_name": str(tmap.get(int(b), f"Topic {int(b)}")),
                            "cooccur": float(w),
                        }
                    )
                if not edge_rows:
                    continue
                sheet = re.sub(r"[^0-9A-Za-z가-힣_-]+", "_", str(label))[:31] or "sheet"
                pd.DataFrame(edge_rows).to_excel(xw, index=False, sheet_name=sheet)
        print(f"[OUTPUT] {xlsx_path}")
    except Exception as e:
        print(f"[WARNING] Failed to write Excel for 06b: {e}")


def create_topic_trajectory_clustering(
    papers_df: pd.DataFrame,
    topic_summary: pd.DataFrame,
    out_path: Path,
    n_clusters: int = 4,
    time_col: str = "issue_no_num",
) -> None:
    """Cluster topics by their temporal trajectory over issues.

    Builds a time×topic share matrix and clusters topic trajectories.
    Uses KMeans if sklearn is available; otherwise prints skip.
    """
    if KMeans is None or StandardScaler is None:
        print("[SKIP] sklearn이 없어 토픽 이동 유형(클러스터링)을 생략합니다.")
        return
    if papers_df is None or papers_df.empty:
        print("[SKIP] papers_df 비어있어 토픽 이동 유형(클러스터링)을 생략합니다.")
        return

    df = papers_df.copy()
    df = ensure_issue_no_num_strict(df)
    if time_col not in df.columns or df[time_col].isna().all():
        print(f"[SKIP] {time_col} 정보가 없어 토픽 이동 유형(클러스터링)을 생략합니다.")
        return
    if "topic_id" not in df.columns:
        print("[SKIP] topic_id가 없어 토픽 이동 유형(클러스터링)을 생략합니다.")
        return

    df = df.dropna(subset=[time_col, "topic_id"]).copy()
    df[time_col] = pd.to_numeric(df[time_col], errors="coerce").astype(int)
    df["topic_id"] = pd.to_numeric(df["topic_id"], errors="coerce").astype(int)
    df = df[df["topic_id"] >= 0].copy()
    if df.empty:
        print("[SKIP] 유효한 데이터가 없어 토픽 이동 유형(클러스터링)을 생략합니다.")
        return

    has_weight = "weight" in df.columns
    if has_weight:
        df["weight"] = pd.to_numeric(df["weight"], errors="coerce").fillna(0.0)
        mat = df.pivot_table(index=time_col, columns="topic_id", values="weight", aggfunc="sum", fill_value=0.0).sort_index()
    else:
        mat = pd.crosstab(df[time_col], df["topic_id"]).sort_index().astype(float)

    # Convert to shares per time step
    rs = mat.sum(axis=1)
    rs[rs == 0] = 1.0
    share = mat.div(rs, axis=0)

    # topic trajectories: topic × time
    X = share.T.to_numpy(dtype=float)

    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)

    k = int(max(2, min(n_clusters, X.shape[0])))
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(Xs)

    topic_name_map = _topic_name_map(topic_summary)

    topics = share.columns.tolist()
    df_assign = pd.DataFrame({
        "topic_id": [int(t) for t in topics],
        "cluster": [int(c) for c in labels],
        "name": [topic_name_map.get(int(t), f"Topic {int(t)}") for t in topics],
        "avg_share": [float(share[int(t)].mean()) if int(t) in share.columns else float(share[t].mean()) for t in topics],
    }).sort_values(["cluster", "avg_share"], ascending=[True, False])

    # Plot cluster mean trajectories
    time_idx = share.index.tolist()
    fig = go.Figure()
    for c in sorted(df_assign["cluster"].unique().tolist()):
        topic_ids = df_assign[df_assign["cluster"] == c]["topic_id"].tolist()
        if not topic_ids:
            continue
        mean_traj = share[topic_ids].mean(axis=1)
        fig.add_trace(go.Scatter(x=time_idx, y=mean_traj, mode="lines+markers", name=f"cluster {c} (n={len(topic_ids)})"))

    fig.update_layout(
        title=f"토픽 이동 유형(클러스터링): {k} clusters (mean trajectories)",
        xaxis_title=time_col,
        yaxis_title="share (within time)",
        height=650,
        margin=dict(l=40, r=40, t=70, b=60),
    )

    note = (
        "토픽별 시간(호) 추세(share trajectory)를 표준화 후 KMeans로 군집화했습니다. "
        "share는 각 호 내에서 토픽이 차지하는 비중입니다. "
        "클러스터 평균 궤적과 토픽-클러스터 배정을 함께 제공합니다."
    )

    html = "\n".join([
        "<!doctype html>",
        "<html lang='ko'><head><meta charset='utf-8'>",
        "<title>토픽 이동 유형(클러스터링)</title>",
        "<style>body{font-family:Arial, sans-serif;} .note{color:#555;font-size:12px;margin:8px 0 12px 0;} table{border-collapse:collapse;width:100%;} th,td{border:1px solid #ddd;padding:6px;font-size:12px;}</style>",
        "</head><body>",
        f"<h2>토픽 이동 유형(클러스터링): {k} clusters</h2>",
        f"<div class='note'>{note}</div>",
        fig.to_html(full_html=False, include_plotlyjs='cdn'),
        "<h3>토픽별 클러스터 배정</h3>",
        df_assign.to_html(index=False, escape=False),
        "</body></html>",
    ])

    out_path.write_text(html, encoding="utf-8")
    print(f"[OUTPUT] {out_path}")

    # Also export to Excel (same stem)
    try:
        xlsx_path = out_path.with_suffix(".xlsx")
        with pd.ExcelWriter(xlsx_path, engine="openpyxl") as xw:
            df_assign.to_excel(xw, index=False, sheet_name="topic_cluster_assign")
            share.reset_index().to_excel(xw, index=False, sheet_name="topic_share_by_time")
        print(f"[OUTPUT] {xlsx_path}")
    except Exception as e:
        print(f"[WARNING] Failed to write Excel for 07: {e}")
def _detect_section_column(df: pd.DataFrame) -> str | None:
    """Try to detect a column representing section/corner(꼭지)."""
    candidates = [
        # 03/01_b outputs (preferred)
        "issue_role",
        "corner_tag_norm",
        "corner_tag",
        "corner",
        # generic fallbacks
        "section",
        "section_name",
        "corner_name",
        "rubric",
        "category",
        "category_name",
        "doc_type",
        "type",
        "kind",
        "꼭지",
        "꼭지명",
    ]
    for c in candidates:
        if c in df.columns:
            return c
    return None


def _classify_section_bucket(raw: str) -> str:
    """Map raw section string to one of 4 buckets: SPECIAL/THEMATIC/TREND/ARTICLE/OTHER."""
    s = (raw or "").strip()
    s_low = s.lower()

    # If already standardized by 01_b (issue_role), pass through
    if s in {"SPECIAL", "THEMATIC", "TREND", "ARTICLE"}:
        return s
    if s_low in {"special", "thematic", "trend", "article"}:
        return s_low.upper()

    # SPECIAL
    if "특집" in s or "special" in s_low:
        return "SPECIAL"

    # THEMATIC: 쟁점/기획/연작기획/특별기획 (also allow '+' variants)
    thematic_keys = ["연작기획", "쟁점", "기획", "특별기획", "thematic"]
    if any(k in s for k in thematic_keys) or "thematic" in s_low:
        return "THEMATIC"

    # TREND: 동향/해외동향
    trend_keys = ["해외동향", "동향", "trend"]
    if any(k in s for k in trend_keys) or "trend" in s_low:
        return "TREND"

    # ARTICLE: 논문
    if "논문" in s or "article" in s_low:
        return "ARTICLE"

    return "OTHER"


def create_section_topic_tables(
    papers_df: pd.DataFrame,
    topic_summary: pd.DataFrame,
    out_path: Path,
    top_k: int = 5,
) -> None:
    """꼭지(섹션)별 주제 분포/변화 비교 + 꼭지별 토픽 랭킹(Top-K) HTML 생성.

    - 네 꼭지 버킷: SPECIAL, THEMATIC, TREND, ARTICLE
    - 각 꼭지에서 토픽 점유율(%)을 계산하고 Top-K 토픽을 표로 출력
    - 꼭지별 '주제 생산' 비교를 위한 요약 테이블도 함께 출력

    NOTE: 점유율은 해당 꼭지 버킷 내 전체 문서 수 대비 토픽 문서 수 비율.
    """
    if papers_df is None or papers_df.empty:
        print("[SKIP] papers_df가 비어있어 꼭지별 토픽 표를 생성하지 않습니다.")
        return
    if "topic_id" not in papers_df.columns:
        print("[SKIP] topic_id가 없어 꼭지별 토픽 표를 생성하지 않습니다.")
        return

    sec_col = _detect_section_column(papers_df)
    if sec_col is None:
        print("[SKIP] 꼭지(섹션) 컬럼을 찾지 못했습니다. (예: section/corner/category/꼭지). 꼭지별 표 생략.")
        return

    use_direct_bucket = (sec_col == "issue_role")

    df = papers_df.copy()
    df = df.dropna(subset=[sec_col, "topic_id"]).copy()
    if df.empty:
        print("[SKIP] 꼭지/토픽 데이터가 비어 있어 꼭지별 표를 생략합니다.")
        return

    df["topic_id"] = pd.to_numeric(df["topic_id"], errors="coerce")
    df = df.dropna(subset=["topic_id"]).copy()
    df["topic_id"] = df["topic_id"].astype(int)
    df = df[df["topic_id"] >= 0].copy()  # outliers 제외
    if df.empty:
        print("[SKIP] 유효한 topic_id 데이터가 없어 꼭지별 표를 생략합니다.")
        return

    if use_direct_bucket:
        # issue_role is already standardized in 01_b (SPECIAL/THEMATIC/TREND/ARTICLE)
        df["_bucket"] = df[sec_col].astype(str).str.strip()
    else:
        df["_bucket"] = df[sec_col].astype(str).map(_classify_section_bucket)

    topic_name_map = _topic_name_map(topic_summary)

    has_weight = "weight" in df.columns
    if has_weight:
        df["weight"] = pd.to_numeric(df["weight"], errors="coerce").fillna(0.0)

    # Grand total mass across all sections (including OTHER rows that remain in df)
    grand_total_mass = float(df["weight"].sum()) if has_weight else float(len(df))
    if grand_total_mass <= 0:
        print("[SKIP] 전체 대비 비중(absolute share) 계산을 위한 총량이 0이라 꼭지별 표를 생략합니다.")
        return

    buckets = ["SPECIAL", "THEMATIC", "TREND", "ARTICLE"]

    # Build per-bucket top-k tables
    per_bucket_tables: Dict[str, pd.DataFrame] = {}
    summary_rows: List[Dict[str, Any]] = []

    for b in buckets:
        sub = df[df["_bucket"] == b].copy()
        total_mass = float(sub["weight"].sum()) if has_weight else float(len(sub))
        n_docs = int(sub["paper_id"].nunique()) if "paper_id" in sub.columns else int(len(sub))
        if total_mass <= 0:
            summary_rows.append({
                "Bucket": b,
                "Docs": 0,
                "Mass": 0.0,
                "Top topics": "(no data)",
                "Unique topics": 0,
            })
            per_bucket_tables[b] = pd.DataFrame(columns=["Rank", "Topic", "Name", "Count", "Share%", "Abs% (전체)"])
            continue

        if has_weight:
            vc = sub.groupby("topic_id")["weight"].sum().sort_values(ascending=False)
        else:
            vc = sub["topic_id"].value_counts()
        uniq_topics = int(vc.shape[0])
        top = vc.head(int(top_k))

        rows = []
        top_topics_str_parts = []
        for i, (tid, cnt) in enumerate(top.items(), start=1):
            cnt_val = float(cnt)
            share = (cnt_val / total_mass) * 100.0
            abs_share = (cnt_val / grand_total_mass) * 100.0
            nm = topic_name_map.get(int(tid), f"Topic {int(tid)}")
            rows.append({
                "Rank": i,
                "Topic": int(tid),
                "Name": str(nm),
                "Count": f"{cnt_val:.4f}" if has_weight else int(cnt_val),
                "Share%": f"{share:.2f}",
                "Abs% (전체)": f"{abs_share:.2f}",
            })
            top_topics_str_parts.append(f"{int(tid)}:{share:.1f}% (전체 {abs_share:.1f}%)")

        per_bucket_tables[b] = pd.DataFrame(rows)

        summary_rows.append({
            "Bucket": b,
            "Docs": n_docs,
            "Mass": round(total_mass, 4) if has_weight else n_docs,
            "Mass_note": "sum(weight)≈#papers" if has_weight else "count(rows)",
            "Abs% (전체)": round((total_mass / grand_total_mass) * 100.0, 2),
            "Unique topics": uniq_topics,
            "Top topics": ", ".join(top_topics_str_parts),
        })

    summary_df = pd.DataFrame(summary_rows)

    # Display labels
    bucket_label = {
        "SPECIAL": "특집(SPECIAL)",
        "THEMATIC": "연작기획+쟁점(THEMATIC: 쟁점/기획/연작기획/특별기획)",
        "TREND": "동향(TREND: 동향/해외동향)",
        "ARTICLE": "논문(ARTICLE)",
    }

    # Convert bucket codes to labels in summary table
    summary_df["꼭지"] = summary_df["Bucket"].map(lambda x: bucket_label.get(x, x))
    summary_df = summary_df[["꼭지", "Docs", "Mass", "Mass_note", "Abs% (전체)", "Unique topics", "Top topics"]]

    def _df_to_html(df_in: pd.DataFrame) -> str:
        return df_in.to_html(index=False, escape=False)

    title = "꼭지별 주제 분포와 비교 + 꼭지별 토픽 랭킹"

    html_parts: List[str] = []
    html_parts.append("<!doctype html>")
    html_parts.append("<html lang='ko'><head><meta charset='utf-8'>")
    html_parts.append(f"<title>{title}</title>")
    html_parts.append("<style>")
    html_parts.append("body{font-family:Arial, sans-serif;}")
    html_parts.append("table{border-collapse:collapse;width:100%;margin-bottom:18px;}")
    html_parts.append("th,td{border:1px solid #ddd;padding:6px;font-size:12px;}")
    html_parts.append("th{background:#f3f3f3;position:sticky;top:0;}")
    html_parts.append(".note{color:#555;font-size:12px;margin:6px 0 14px 0;}")
    html_parts.append(".grid{display:grid;grid-template-columns:1fr;gap:18px;}")
    html_parts.append("</style>")
    html_parts.append("</head><body>")

    html_parts.append(f"<h2>{title}</h2>")
    html_parts.append(
        "<div class='note'>네 꼭지(특집/연작기획+쟁점/동향/논문)를 중심으로 각 꼭지의 토픽 점유율을 비교합니다. Share%(꼭지내) = 해당 꼭지 내 총량 대비 토픽 비중, Abs%(전체) = 전체 데이터 총량 대비 토픽/꼭지 비중입니다.</div>"
    )
    html_parts.append(
        "<div class='note'>※ 기준 컬럼: <code>" + str(sec_col) + "</code>. issue_role인 경우 01_b 표준 라벨(SPECIAL/THEMATIC/TREND/ARTICLE)을 그대로 사용합니다. 그 외 컬럼은 키워드 규칙으로 4버킷에 매핑하며, 분류되지 않은 항목은 OTHER로 제외합니다.</div>"
    )

    html_parts.append("<h3>꼭지별 주제 생산 비교(요약)</h3>")
    html_parts.append(_df_to_html(summary_df))

    html_parts.append("<hr />")
    html_parts.append(f"<h3>꼭지별 토픽 랭킹 (점유율 상위 {int(top_k)}개)</h3>")
    html_parts.append("<div class='grid'>")

    for b in buckets:
        html_parts.append(f"<h4>{bucket_label.get(b, b)}</h4>")
        tbl = per_bucket_tables.get(b)
        if tbl is None or tbl.empty:
            html_parts.append("<div class='note'>(no data)</div>")
        else:
            html_parts.append(_df_to_html(tbl))

    html_parts.append("</div>")
    html_parts.append("</body></html>")

    out_path.write_text("\n".join(html_parts), encoding="utf-8")
    print(f"[OUTPUT] {out_path}")

    # Also export to Excel (same stem)
    try:
        xlsx_path = out_path.with_suffix(".xlsx")
        with pd.ExcelWriter(xlsx_path, engine="openpyxl") as xw:
            summary_df.to_excel(xw, index=False, sheet_name="summary")
            for b in buckets:
                tbl = per_bucket_tables.get(b)
                if tbl is None or tbl.empty:
                    continue
                sheet = str(b)[:31]
                tbl.to_excel(xw, index=False, sheet_name=sheet)
        print(f"[OUTPUT] {xlsx_path}")
    except Exception as e:
        print(f"[WARNING] Failed to write Excel for 03: {e}")


# ---- (NEW) Absolute contribution (Abs%) stacked bar for top topics across sections ----
def create_section_topic_abs_stacked_bar(
    papers_df: pd.DataFrame,
    topic_summary: pd.DataFrame,
    out_path: Path,
    top_topics: int | None = None,
) -> None:
    """전체 대비(Abs%) 기준으로 Top-N 토픽을 선정한 뒤, 꼭지별 Abs%를 스택 막대로 시각화.

    - Abs%(전체) = 전체 총량 대비 (꼭지,토픽) 총량의 비중
    - chunks→paper-normalized(weight) 입력이면 sum(weight) 기반으로 계산되어 논문 수 편향이 제거됨
    - top_topics=None이면 모든 토픽을 표시
    """
    if papers_df is None or papers_df.empty:
        print("[SKIP] papers_df가 비어있어 꼭지×토픽 Abs% 스택차트를 생성하지 않습니다.")
        return
    if "topic_id" not in papers_df.columns:
        print("[SKIP] topic_id가 없어 꼭지×토픽 Abs% 스택차트를 생성하지 않습니다.")
        return

    sec_col = _detect_section_column(papers_df)
    if sec_col is None:
        print("[SKIP] 꼭지(섹션) 컬럼을 찾지 못해 꼭지×토픽 Abs% 스택차트를 생략합니다.")
        return

    use_direct_bucket = (sec_col == "issue_role")

    df = papers_df.copy()
    df = df.dropna(subset=[sec_col, "topic_id"]).copy()
    if df.empty:
        print("[SKIP] 꼭지/토픽 데이터가 비어 있어 꼭지×토픽 Abs% 스택차트를 생략합니다.")
        return

    df["topic_id"] = pd.to_numeric(df["topic_id"], errors="coerce")
    df = df.dropna(subset=["topic_id"]).copy()
    df["topic_id"] = df["topic_id"].astype(int)
    df = df[df["topic_id"] >= 0].copy()
    if df.empty:
        print("[SKIP] 유효한 topic_id 데이터가 없어 꼭지×토픽 Abs% 스택차트를 생략합니다.")
        return

    # Abs%(전체) denominator is computed over ALL rows (all sections) in the input,
    # after excluding outlier topics (topic_id < 0).
    has_weight = "weight" in df.columns
    if has_weight:
        df["weight"] = pd.to_numeric(df["weight"], errors="coerce").fillna(0.0)
        grand_total = float(df["weight"].sum())
    else:
        grand_total = float(len(df))

    if grand_total <= 0:
        print("[SKIP] 전체 총량(grand_total)이 0이라 스택차트를 생략합니다.")
        return

    # Now compute bucket labels
    if use_direct_bucket:
        df["_bucket"] = df[sec_col].astype(str).str.strip()
    else:
        df["_bucket"] = df[sec_col].astype(str).map(_classify_section_bucket)

    buckets = ["SPECIAL", "THEMATIC", "TREND", "ARTICLE", "OTHER"]
    df["_bucket"] = df["_bucket"].fillna("OTHER")

    # Keep only known buckets; anything else is treated as OTHER
    df.loc[~df["_bucket"].isin(buckets), "_bucket"] = "OTHER"

    # Decide which topics to show.
    # If top_topics is None -> show ALL topics (sorted by overall absolute mass).
    if top_topics is None:
        if has_weight:
            order_ids = (
                df.groupby("topic_id")["weight"].sum()
                  .sort_values(ascending=False)
                  .index.tolist()
            )
        else:
            order_ids = df["topic_id"].value_counts().index.tolist()
        show_ids = order_ids
    else:
        if has_weight:
            show_ids = (
                df.groupby("topic_id")["weight"].sum()
                  .sort_values(ascending=False)
                  .head(int(top_topics)).index.tolist()
            )
        else:
            show_ids = df["topic_id"].value_counts().head(int(top_topics)).index.tolist()

    dff = df[df["topic_id"].isin(show_ids)].copy()

    # mass by (topic, bucket)
    if has_weight:
        gb = dff.groupby(["topic_id", "_bucket"])["weight"].sum().reset_index(name="mass")
    else:
        gb = dff.groupby(["topic_id", "_bucket"]).size().reset_index(name="mass")

    # pivot to topic rows
    pivot = gb.pivot_table(index="topic_id", columns="_bucket", values="mass", aggfunc="sum", fill_value=0.0)
    for b in buckets:
        if b not in pivot.columns:
            pivot[b] = 0.0
    pivot = pivot[buckets]

    # absolute percentages
    pivot_pct = (pivot / grand_total) * 100.0

    # enforce ordering
    pivot_pct = pivot_pct.loc[[tid for tid in show_ids if tid in pivot_pct.index]]

    topic_name_map = _topic_name_map(topic_summary)

    # label topics
    def _topic_label(tid: int) -> str:
        nm = topic_name_map.get(int(tid), f"Topic {int(tid)}")
        # keep it compact
        nm_short = str(nm)
        if len(nm_short) > 48:
            nm_short = nm_short[:45] + "…"
        return f"{int(tid)}. {nm_short}"

    x_labels = [_topic_label(int(tid)) for tid in pivot_pct.index.tolist()]

    # stacked bar chart
    fig = go.Figure()
    for b in buckets:
        fig.add_bar(name=b, x=x_labels, y=pivot_pct[b].tolist())

    fig.update_layout(
        barmode="stack",
        title=(
            f"모든 토픽의 꼭지별 전체 대비 비중(Abs%) 스택" if top_topics is None
            else f"Top {int(top_topics)} 토픽의 꼭지별 전체 대비 비중(Abs%) 스택"
        ),
        xaxis_title=("토픽(전체 질량 기준 내림차순)"),
        yaxis_title="Abs% (전체 대비)",
        legend_title="꼭지",
        height=600,
        margin=dict(l=40, r=40, t=70, b=160),
    )
    fig.update_xaxes(tickangle=45)

    note = (
        "Abs%(전체) 정의: Abs% = 100 × (mass(꼭지,토픽) / grand_total). "
        "여기서 mass는 weight가 있으면 sum(weight), 없으면 행 개수(count)이며, "
        "grand_total은 (outlier topic_id<0 제외 후) 전체 데이터의 mass 총합입니다. "
        "paper-normalized(weight) 입력이면 각 논문(paper_id)에서 토픽 weight 합이 1이 되도록 정규화되어, "
        "grand_total ≈ 논문 수가 됩니다(=논문 길이/청크 수 편향 제거)."
    )

    html = "\n".join([
        "<!doctype html>",
        "<html lang='ko'><head><meta charset='utf-8'>",
        f"<title>꼭지×토픽 Abs% 스택</title>",
        "<style>body{font-family:Arial, sans-serif;} .note{color:#555;font-size:12px;margin:8px 0 12px 0;}</style>",
        "</head><body>",
        ("<h2>모든 토픽의 꼭지별 전체 대비 비중(Abs%) 스택</h2>" if top_topics is None else f"<h2>Top {int(top_topics)} 토픽의 꼭지별 전체 대비 비중(Abs%) 스택</h2>"),
        f"<div class='note'>{note}</div>",
        fig.to_html(full_html=False, include_plotlyjs='cdn'),
        "</body></html>",
    ])

    out_path.write_text(html, encoding="utf-8")
    print(f"[OUTPUT] {out_path}")

    # Also export to Excel (same stem)
    try:
        xlsx_path = out_path.with_suffix(".xlsx")
        out_tbl = pivot_pct.reset_index().rename(columns={"topic_id": "Topic"})
        out_tbl.insert(1, "Label", [_topic_label(int(t)) for t in out_tbl["Topic"].tolist()])
        out_tbl.to_excel(xlsx_path, index=False, engine="openpyxl")
        print(f"[OUTPUT] {xlsx_path}")
    except Exception as e:
        print(f"[WARNING] Failed to write Excel for 04: {e}")


def main():
    global RUNTIME_USE_CUSTOM_TOPIC_SETTINGS
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", default="auto")
    ap.add_argument("--base_out_dir", default="data_processed")
    ap.add_argument("--out_dir", default="auto", help="auto면 run_dir/viz_custom 로 생성")
    ap.add_argument("--early", nargs=2, type=int, default=[1, 20])
    ap.add_argument("--late", nargs=2, type=int, default=[41, 59])
    ap.add_argument("--mid", nargs=2, type=int, default=[21, 40])
    ap.add_argument("--r3", nargs=2, type=int, default=[41, 59], help="alias of --late for clarity")
    ap.add_argument("--top_k", type=int, default=15)
    ap.add_argument("--aggregate_by_paper", action=argparse.BooleanOptionalAction, default=True,
                    help="(권장/기본) chunks 입력이면 paper_id 기준 논문 단위 정규화 집계 적용. --no-aggregate_by_paper 로 비활성화")
    ap.add_argument(
        "--use_custom_topic_settings",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="(기본 ON) custom name/color 및 raw->custom remap 적용. --no-use_custom_topic_settings 로 비활성화",
    )
    args = ap.parse_args()

    RUNTIME_USE_CUSTOM_TOPIC_SETTINGS = bool(args.use_custom_topic_settings)
    setattr(base_04b, "RUNTIME_USE_CUSTOM_TOPIC_SETTINGS", RUNTIME_USE_CUSTOM_TOPIC_SETTINGS)

    base_out = Path(args.base_out_dir)
    run_dir = base.resolve_run_dir(args.run_dir, base_out)

    topics_jsonl, summary_csv, mode = resolve_topics_inputs(run_dir)
    df = base.load_jsonl_df(topics_jsonl)
    # 04_b 단일 규칙 재사용: raw->custom id 추론 + top_topics/summary 동기화
    raw_to_custom_map = {}
    if RUNTIME_USE_CUSTOM_TOPIC_SETTINGS:
        raw_to_custom_map = base_04b.infer_topic_id_remap_from_docs(df)
        if raw_to_custom_map:
            changed = sum(1 for k, v in raw_to_custom_map.items() if int(k) != int(v))
            print(f"[INFO] Inferred raw->custom topic id map: {len(raw_to_custom_map)} pairs (changed={changed})")
        df = base_04b.remap_chunk_top_topics_ids(df, raw_to_custom_map)
    else:
        print("[INFO] Custom topic settings disabled: skip raw->custom remap and custom name/color overrides")

    # Use 04_b loader to keep label/custom-name behavior identical to 04_b
    topic_summary = base_04b.load_topic_summary(summary_csv)
    topic_summary = base_04b.remap_topic_summary_topic_ids(topic_summary, raw_to_custom_map)
    topic_summary = apply_custom_topic_names(topic_summary)
    papers_df = df

    if mode == "chunks" and args.aggregate_by_paper:
        before_n = len(df)
        papers_df = aggregate_chunks_to_papers_normalized(df)
        papers_df = restore_issue_no_num_from_chunks(papers_df, df)
        n_papers = papers_df["paper_id"].nunique() if (papers_df is not None and (not papers_df.empty) and "paper_id" in papers_df.columns) else 0
        print(f"[INFO] Aggregated chunks -> papers (normalized, default-on): {before_n} chunks -> {n_papers} papers")
        validate_paper_normalized_weights(papers_df)

    # final guard for issue_no_num restoration from any available fields
    papers_df = ensure_issue_no_num_strict(papers_df)
    print(f"[INFO] Input mode: {mode} ({topics_jsonl.name})")

    out_dir = Path(args.out_dir) if args.out_dir != "auto" else (run_dir / "viz_custom")
    out_dir.mkdir(parents=True, exist_ok=True)

    # ✅ 여기부터 “추가 시각화들”만 계속 늘리면 됩니다.
    p_rise_fall = out_dir / "viz_custom_01_topic_rise_fall_pp_issue_ranges.html"
    create_topic_rise_fall_table(
        papers_df,
        topic_summary,
        p_rise_fall,
        early_issue_range=(args.early[0], args.early[1]),
        late_issue_range=(args.late[0], args.late[1]),
        top_k=args.top_k,
    )

    # (NEW) 3-range pp stats table (1–20, 21–40, 41–59)
    p_rise_fall_3 = out_dir / "viz_custom_02_topic_rise_fall_pp_3ranges.html"
    create_topic_rise_fall_table_3ranges(
        papers_df,
        topic_summary,
        p_rise_fall_3,
        r1_issue_range=(args.early[0], args.early[1]),
        r2_issue_range=(args.mid[0], args.mid[1]),
        r3_issue_range=(args.late[0], args.late[1]),
        top_k=args.top_k,
    )

    # (NEW) 02_a-1: Rising topics line chart across YEAR 3-bins (1996–2005, 2006–2015, 2016–2025)
    p_rise_line_y = out_dir / "viz_custom_02_a-1_rising_topics_yearbins.html"
    create_rising_topics_linechart_a1(
        papers_df,
        topic_summary,
        p_rise_line_y,
        top_n=15,
    )

    # (NEW) 02_a-2: Rising topics line chart across issue 6-bins (top 15)
    p_rise_line = out_dir / "viz_custom_02_a-2_rising_topics_issuebins.html"
    create_rising_topics_linechart_a2(
        papers_df,
        topic_summary,
        p_rise_line,
        r1_issue_range=(args.early[0], args.early[1]),
        r2_issue_range=(args.mid[0], args.mid[1]),
        r3_issue_range=(args.late[0], args.late[1]),
        top_n=15,
    )

    # (NEW) 02_b-1: Section(issue_role)별 토픽 점유율 추세 (YEAR 3-bins)
    p_02b_y = out_dir / "viz_custom_02_b-1_role_trends_yearbins.html"
    create_section_topic_share_trends_b1(
        papers_df,
        topic_summary,
        p_02b_y,
        top_n=15,
    )

    # (NEW) 02_b-2: Section(issue_role)별(특집/동향/쟁점) 토픽 점유율 추세
    p_02b = out_dir / "viz_custom_02_b-2_role_trends_issuebins.html"
    create_section_topic_share_trends_b2(
        papers_df,
        topic_summary,
        p_02b,
        top_n=15,
    )

    # (NEW) Section(꼭지) topic distribution + Top-5 topic ranking per section bucket
    p_section_topics = out_dir / "viz_custom_03_section_topic_distribution_and_top5.html"
    create_section_topic_tables(
        papers_df,
        topic_summary,
        p_section_topics,
        top_k=5,
    )

    # (NEW) Absolute contribution (Abs%) stacked bar for top topics across sections
    p_section_abs_stack = out_dir / "viz_custom_04_section_topic_abs_stacked_bar.html"
    create_section_topic_abs_stacked_bar(
        papers_df,
        topic_summary,
        p_section_abs_stack,
        top_topics=None,
    )

    # (NEW) Paper-level diversity & concentration trends
    p_div = out_dir / "viz_custom_05_paper_diversity_concentration_trends.html"
    create_paper_diversity_trends(papers_df, p_div, time_col="issue_no_num")

    # (NEW) Topic co-occurrence structure change (early/mid/late)
    # 06a: heatmaps, 06b: network view
    p_co_a = out_dir / "viz_custom_06a_topic_cooccurrence_change_heatmap.html"
    create_topic_cooccurrence_change_heatmap(papers_df, p_co_a, top_m=3)

    p_co_b1 = out_dir / "viz_custom_06b_1_topic_cooccurrence_change_network_circle.html"
    create_topic_cooccurrence_change_network(
        papers_df,
        topic_summary,
        p_co_b1,
        top_m=3,
        top_edges=40,
        layout_mode="circle",
    )

    p_co_b2 = out_dir / "viz_custom_06b_2_topic_cooccurrence_change_network_spring.html"
    create_topic_cooccurrence_change_network(
        papers_df,
        topic_summary,
        p_co_b2,
        top_m=3,
        top_edges=40,
        layout_mode="spring",
    )

    p_co_b3 = out_dir / "viz_custom_06b_3_topic_cooccurrence_change_network_forceatlas2.html"
    create_topic_cooccurrence_change_network(
        papers_df,
        topic_summary,
        p_co_b3,
        top_m=3,
        top_edges=40,
        layout_mode="forceatlas2",
    )

    # (NEW) Topic trajectory clustering
    p_cl = out_dir / "viz_custom_07_topic_trajectory_clustering.html"
    create_topic_trajectory_clustering(papers_df, topic_summary, p_cl, n_clusters=4, time_col="issue_no_num")


if __name__ == "__main__":
    main()
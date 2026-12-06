#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
04_a_topic_lifecycle_issue.py

03_topic_modeling_bertopic.py 결과(run_dir)에서
issue(호) 기반 topic lifecycle.csv + prevalence.csv를 만들고,
Topic Lifecycle Timeline(스크린샷 스타일)을 시각화합니다.

입력:
- <run_dir>/papers_with_topics.jsonl
- <run_dir>/topic_summary.csv (토픽 이름용, 없어도 동작)

출력:
- <run_dir>/issue_topic_prevalence.csv
- <run_dir>/topic_lifecycle.csv
- <run_dir>/visualizations/viz_06_topic_lifecycle_timeline.html
"""

import json
from pathlib import Path
import argparse
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

import plotly.graph_objects as go

# -----------------------------------------------------------------------------
# Custom topic-name overrides (visualization-only)
# -----------------------------------------------------------------------------
# NOTE: 이 매핑은 데이터를 바꾸지 않고, 시각화에서만 토픽 이름을 덮어씁니다.
# key: topic id (int), value: 표시할 이름(str)
TOPIC_CUSTOM_NAME_OVERRIDES: Dict[int, str] = {
}

def _safe_int(x) -> Optional[int]:
    try:
        if x is None:
            return None
        s = str(x)
        # "22호" 같은 것도 처리
        s = "".join(ch for ch in s if ch.isdigit())
        return int(s) if s else None
    except Exception:
        return None

def load_jsonl(path: Path) -> pd.DataFrame:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return pd.DataFrame(rows)

def load_topic_name_map(topic_summary_csv: Path) -> Dict[int, str]:
    """topic_summary.csv에서 topic_id -> 표시명 맵을 만들되, 시각화용 오버라이드를 적용한다."""
    # overrides는 CSV가 없어도 적용
    mp: Dict[int, str] = dict(TOPIC_CUSTOM_NAME_OVERRIDES)

    if not topic_summary_csv.exists():
        return mp

    # utf-8-sig는 BOM 있어도 안전
    try:
        df = pd.read_csv(topic_summary_csv, encoding="utf-8-sig")
    except Exception:
        df = pd.read_csv(topic_summary_csv)

    name_col = "CustomName" if "CustomName" in df.columns else ("Name" if "Name" in df.columns else None)
    if name_col is None or "Topic" not in df.columns:
        # 그래도 overrides는 반환
        return mp

    for _, r in df.iterrows():
        try:
            tid = int(r["Topic"])
            nm = str(r[name_col])
            if nm and nm.strip():
                mp[tid] = nm.strip()
        except Exception:
            continue

    # 마지막으로 overrides가 항상 우선
    mp.update(TOPIC_CUSTOM_NAME_OVERRIDES)
    return mp


def resolve_run_dir(run_dir_arg: str) -> Path:
    """Resolve run_dir.

    - If run_dir_arg is 'auto' or 'latest', pick the newest data_processed/runs/papers_* folder by mtime.
    - If run_dir_arg points to a directory, use it.
    """
    if not run_dir_arg or run_dir_arg in {"auto", "latest"}:
        runs_root = Path("data_processed/runs")
        candidates = sorted(runs_root.glob("papers_*"), key=lambda p: p.stat().st_mtime, reverse=True)
        if not candidates:
            raise FileNotFoundError("No run folders found under data_processed/runs (expected papers_*).")
        return candidates[0]

    p = Path(run_dir_arg)
    if p.exists() and p.is_dir():
        return p

    # If user passed a path that doesn't exist but looks like .../latest, fallback to auto.
    if str(p).endswith("latest"):
        runs_root = Path("data_processed/runs")
        candidates = sorted(runs_root.glob("papers_*"), key=lambda p: p.stat().st_mtime, reverse=True)
        if not candidates:
            raise FileNotFoundError("No run folders found under data_processed/runs (expected papers_*).")
        return candidates[0]

    raise FileNotFoundError(f"run_dir not found: {p}")


def ensure_issue_no_num(df: pd.DataFrame) -> pd.DataFrame:
    if "issue_no_num" in df.columns:
        df["issue_no_num"] = pd.to_numeric(df["issue_no_num"], errors="coerce")
        return df

    nums = []
    for _, row in df.iterrows():
        n = None
        for k in ("issue_no_num", "issue_no", "issue", "issue_num"):
            if k in row:
                n = _safe_int(row.get(k))
                if n is not None:
                    break
        if n is None and isinstance(row.get("paper_info"), dict):
            info = row.get("paper_info") or {}
            for k in ("issue_no_num", "issue_no", "issue", "issue_num"):
                n = _safe_int(info.get(k))
                if n is not None:
                    break
        nums.append(n)
    df["issue_no_num"] = pd.to_numeric(pd.Series(nums), errors="coerce")
    return df


def build_issue_year_map(papers: pd.DataFrame) -> Dict[int, int]:
    """Best-effort mapping: issue_no_num -> year.

    Tries (in order): top-level 'year', then paper_info.year. For each issue, uses the median year.
    """
    df = papers.copy()
    df = ensure_issue_no_num(df)

    # extract year
    years = []
    for _, row in df.iterrows():
        y = row.get("year", None)
        if y is None and isinstance(row.get("paper_info"), dict):
            y = (row.get("paper_info") or {}).get("year", None)
        try:
            y = int(str(y).strip()) if y is not None and str(y).strip() else None
        except Exception:
            y = None
        years.append(y)

    df["year_num"] = pd.to_numeric(pd.Series(years), errors="coerce")
    df = df.dropna(subset=["issue_no_num", "year_num"]).copy()
    if df.empty:
        return {}

    # for each issue, choose a stable representative year (median)
    mp = df.groupby("issue_no_num")["year_num"].median().round().astype(int).to_dict()

    # keys must be int
    out: Dict[int, int] = {}
    for k, v in mp.items():
        try:
            out[int(k)] = int(v)
        except Exception:
            continue
    return out


def aggregate_chunks_to_papers_normalized(chunks_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate chunk assignments to paper-normalized long-form rows.

    Output rows: (paper_id, topic_id, weight, ...meta)
    where each paper has sum(weight)=1 over non-outlier topics.
    """
    if chunks_df is None or chunks_df.empty:
        return chunks_df

    if "topic_id" not in chunks_df.columns:
        raise ValueError("chunks_df에 topic_id 컬럼이 없습니다.")

    pid_col = None
    for c in ("paper_id", "doc_id", "id", "paperId", "paper"):
        if c in chunks_df.columns:
            pid_col = c
            break
    if pid_col is None:
        raise ValueError("chunks_df에 paper_id 계열 컬럼이 없습니다. paper 집계를 하려면 paper_id가 필요합니다.")

    df = chunks_df.copy()
    df[pid_col] = df[pid_col].astype(str)
    df["topic_id"] = pd.to_numeric(df["topic_id"], errors="coerce")
    df = df.dropna(subset=[pid_col, "topic_id"]).copy()
    df["topic_id"] = df["topic_id"].astype(int)

    # outlier 제거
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

    out = out.merge(meta, on="paper_id", how="left")
    return out

def build_issue_topic_prevalence(papers: pd.DataFrame, top_topics: int = 40) -> pd.DataFrame:
    df = papers.copy()
    df = ensure_issue_no_num(df)
    if "topic_id" not in df.columns:
        raise ValueError("papers_with_topics.jsonl에 topic_id가 없습니다.")
    df["topic_id"] = pd.to_numeric(df["topic_id"], errors="coerce")
    df = df.dropna(subset=["issue_no_num", "topic_id"]).copy()
    df["issue_no_num"] = df["issue_no_num"].astype(int)
    df["topic_id"] = df["topic_id"].astype(int)
    df = df[df["topic_id"] >= 0]
    if df.empty:
        return pd.DataFrame()

    has_weight = "weight" in df.columns
    if has_weight:
        df["weight"] = pd.to_numeric(df["weight"], errors="coerce").fillna(0.0)
        top_ids = df.groupby("topic_id")["weight"].sum().sort_values(ascending=False).head(int(top_topics)).index.tolist()
    else:
        top_ids = df["topic_id"].value_counts().head(int(top_topics)).index.tolist()
    df = df[df["topic_id"].isin(top_ids)]

    if has_weight:
        total = df.groupby("issue_no_num")["weight"].sum().reset_index(name="total_in_issue")
        cnt = df.groupby(["issue_no_num", "topic_id"])["weight"].sum().reset_index(name="count")
    else:
        total = df.groupby("issue_no_num").size().reset_index(name="total_in_issue")
        cnt = df.groupby(["issue_no_num", "topic_id"]).size().reset_index(name="count")
    out = cnt.merge(total, on="issue_no_num", how="left")
    out["prevalence"] = out["count"] / out["total_in_issue"].replace(0, 1)
    out = out.sort_values(["issue_no_num", "topic_id"]).reset_index(drop=True)
    return out

def build_topic_lifecycle(issue_prev: pd.DataFrame) -> pd.DataFrame:
    if issue_prev.empty:
        return pd.DataFrame()

    birth = issue_prev.groupby("topic_id")["issue_no_num"].min().rename("birth_issue_no").reset_index()
    death = issue_prev.groupby("topic_id")["issue_no_num"].max().rename("death_issue_no").reset_index()

    tmp = issue_prev.sort_values(["topic_id", "prevalence", "issue_no_num"], ascending=[True, False, True])
    peak = tmp.groupby("topic_id").head(1)[["topic_id", "issue_no_num", "prevalence"]].copy()
    peak = peak.rename(columns={"issue_no_num": "peak_issue_no", "prevalence": "max_prevalence"})

    lifespan = issue_prev.groupby("topic_id")["issue_no_num"].nunique().rename("lifespan_issues").reset_index()

    out = birth.merge(death, on="topic_id").merge(peak, on="topic_id").merge(lifespan, on="topic_id")
    latest_issue = int(issue_prev["issue_no_num"].max())
    out["status"] = out["death_issue_no"].apply(lambda x: "alive" if int(x) == latest_issue else "dead")
    out = out.sort_values(["lifespan_issues", "max_prevalence"], ascending=[True, False]).reset_index(drop=True)
    return out

def visualize_topic_lifecycle(issue_prev: pd.DataFrame,
                             lifecycle: pd.DataFrame,
                             topic_name_map: Dict[int, str],
                             out_html: Path,
                             top_topics: int = 30,
                             prevalence_threshold: float = 0.005,
                             issue_year_map: Optional[Dict[int, int]] = None):
    if issue_prev.empty or lifecycle.empty:
        raise ValueError("issue_prev 또는 lifecycle이 비어 있습니다.")

    issue_year_map = issue_year_map or {}

    def _x_year(issue_no: int) -> int:
        # fallback to issue number if year is missing
        try:
            return int(issue_year_map.get(int(issue_no), int(issue_no)))
        except Exception:
            return int(issue_no)

    # 상위 토픽 선택 (peak prevalence 우선)
    life = lifecycle.sort_values(["max_prevalence", "lifespan_issues"], ascending=[False, False]).head(int(top_topics)).copy()

    # topic name
    life["topic_name"] = life["topic_id"].map(lambda t: (topic_name_map.get(int(t), f"Topic {int(t)}") or f"Topic {int(t)}")[:30])

    # observed / peak
    obs = issue_prev[issue_prev["prevalence"] >= float(prevalence_threshold)].copy()
    obs = obs[obs["topic_id"].isin(life["topic_id"].astype(int).tolist())]
    peak_rows = issue_prev.sort_values(["topic_id", "prevalence", "issue_no_num"], ascending=[True, False, True]).groupby("topic_id").head(1)
    peak_rows = peak_rows[peak_rows["topic_id"].isin(life["topic_id"].astype(int).tolist())]

    tname = life.set_index("topic_id")["topic_name"].to_dict()

    # topic_id -> lifecycle metadata (hover용)
    birth_map = life.set_index("topic_id")["birth_issue_no"].to_dict()
    death_map = life.set_index("topic_id")["death_issue_no"].to_dict()
    peak_issue_map = life.set_index("topic_id")["peak_issue_no"].to_dict()
    lifespan_map = life.set_index("topic_id")["lifespan_issues"].to_dict()
    maxprev_map = life.set_index("topic_id")["max_prevalence"].to_dict()

    fig = go.Figure()

    # 범례(스크린샷 스타일)
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name="Observed",
                             marker=dict(size=6, color="#2c3e50", line=dict(width=0.5, color="white")),
                             showlegend=True))
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name="Peak",
                             marker=dict(size=10, color="#d35400", symbol="diamond", line=dict(width=1, color="white")),
                             showlegend=True))

    # --- Color scale for peak prevalence ---
    from plotly.colors import sample_colorscale

    # Use global prevalence scale (0 → max) for consistent gradient
    cmin = 0.0
    cmax = float(issue_prev["prevalence"].max())
    if cmax <= 0.0:
        cmax = 1.0

    def _norm(v: float) -> float:
        return float(v) / cmax

    # Invisible trace only to show the colorbar once
    fig.add_trace(go.Scatter(
        x=[None],
        y=[None],
        mode="markers",
        marker=dict(
            size=0.1,
            color=[cmin, cmax],
            colorscale="Plasma",
            reversescale=True,
            cmin=cmin,
            cmax=cmax,
            showscale=True,
            colorbar=dict(title="Prevalence"),
        ),
        showlegend=False,
        hoverinfo="skip",
    ))

    # Lifespan with per-issue gradient (color by prevalence over issues)
    # Build a lookup: (topic_id, issue_no_num) -> prevalence
    prev_lookup: Dict[tuple, float] = {}
    for _, rr in issue_prev.iterrows():
        try:
            tid = int(rr["topic_id"])
            iss = int(rr["issue_no_num"])
            prev_lookup[(tid, iss)] = float(rr["prevalence"])
        except Exception:
            continue

    for _, r in life.iterrows():
        tid = int(r["topic_id"])
        name = r["topic_name"]
        birth = int(r["birth_issue_no"])
        death = int(r["death_issue_no"])
        peak_issue = int(r["peak_issue_no"])
        lifespan = int(r["lifespan_issues"])
        mx = float(r["max_prevalence"])

        # build prevalence series across the full birth..death range (missing -> 0)
        issues = list(range(birth, death + 1))
        years = [_x_year(iss) for iss in issues]
        vals = [prev_lookup.get((tid, iss), 0.0) for iss in issues]

        # draw short segments between consecutive issues with color by avg prevalence
        for i in range(len(issues) - 1):
            iss0 = issues[i]
            iss1 = issues[i + 1]
            v0 = vals[i]
            v1 = vals[i + 1]
            v = 0.5 * (v0 + v1)
            col = sample_colorscale("Plasma", 1 - _norm(v))[0]

            fig.add_trace(go.Scatter(
                x=[years[i], years[i + 1]],
                y=[name, name],
                mode="lines",
                line=dict(width=12, color=col),
                showlegend=False,
                hovertemplate=(
                    f"<b>{name}</b><br>Year {years[i]}–{years[i + 1]}"
                    f"<br>Issue {iss0}–{iss1}호"
                    f"<br>Prevalence {v:.4f}"
                    f"<br>Birth {birth}호 | Peak {peak_issue}호 | Death {death}호"
                    f"<br>Lifespan {lifespan} issues | Max Prevalence {mx:.4f}<extra></extra>"
                ),
            ))

    # observed dots
    if not obs.empty:
        # add lifecycle metadata columns for hover
        obs2 = obs.copy()
        obs2["topic_name"] = obs2["topic_id"].map(lambda t: tname.get(int(t), f"Topic {int(t)}")[:30])
        obs2["birth"] = obs2["topic_id"].map(lambda t: birth_map.get(int(t), np.nan))
        obs2["death"] = obs2["topic_id"].map(lambda t: death_map.get(int(t), np.nan))
        obs2["peak_issue"] = obs2["topic_id"].map(lambda t: peak_issue_map.get(int(t), np.nan))
        obs2["lifespan"] = obs2["topic_id"].map(lambda t: lifespan_map.get(int(t), np.nan))
        obs2["maxprev"] = obs2["topic_id"].map(lambda t: maxprev_map.get(int(t), np.nan))
        obs2["prev_txt"] = obs2["prevalence"].round(4).astype(str)

        fig.add_trace(go.Scatter(
            x=obs2["issue_no_num"].map(lambda v: _x_year(int(v))),
            y=obs2["topic_name"],
            mode="markers",
            marker=dict(size=6, color="#2c3e50", line=dict(width=0.5, color="white")),
            name="Observed",
            showlegend=False,
            customdata=np.stack([
                obs2["birth"].fillna(-1).astype(int).values,
                obs2["death"].fillna(-1).astype(int).values,
                obs2["peak_issue"].fillna(-1).astype(int).values,
                obs2["lifespan"].fillna(-1).astype(int).values,
                obs2["maxprev"].fillna(0.0).astype(float).values,
                obs2["prev_txt"].values,
                obs2["issue_no_num"].fillna(-1).astype(int).values,
            ], axis=1),
            hovertemplate=(
                "Year %{x}<br>Topic %{y}<br>Prevalence %{customdata[5]}"
                "<br>Issue %{customdata[6]}호"
                "<br>Birth %{customdata[0]}호 | Death %{customdata[1]}호"
                "<br>Peak %{customdata[2]}호 | Lifespan %{customdata[3]} issues"
                "<br>Max Prevalence %{customdata[4]:.4f}<extra></extra>"
            ),
        ))

    # peak diamonds
    if not peak_rows.empty:
        fig.add_trace(go.Scatter(
            x=peak_rows["issue_no_num"].map(lambda v: _x_year(int(v))),
            y=peak_rows["topic_id"].map(lambda t: tname.get(int(t), f"Topic {int(t)}")[:30]),
            mode="markers",
            marker=dict(size=10, color="#d35400", symbol="diamond", line=dict(width=1, color="white")),
            name="Peak",
            showlegend=False,
            customdata=peak_rows["issue_no_num"].fillna(-1).astype(int).values,
            hovertemplate="Peak<br>Year %{x}<br>Issue %{customdata}호<br>Topic %{y}<extra></extra>",
        ))

    # x-axis years
    years_all = []
    try:
        years_all = [int(y) for y in issue_year_map.values() if y is not None]
    except Exception:
        years_all = []

    if years_all:
        y_min = int(min(years_all))
        y_max = int(max(years_all))
        preferred = [1996, 2000, 2005, 2010, 2015, 2020, 2025]
        tick_vals = [y for y in preferred if y_min <= y <= y_max]
        if not tick_vals:
            # fallback: 5-year step
            start = (y_min // 5) * 5
            tick_vals = list(range(start, y_max + 1, 5))
    else:
        # fallback: issue numbers (previous behavior)
        max_issue = int(issue_prev["issue_no_num"].max())
        tick_vals = [i for i in range(1, max_issue + 1) if i == 1 or i % 5 == 0]

    fig.update_layout(
        title="Topic Lifecycle Timeline",
        height=max(500, len(life) * 28),
        width=1350,
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    fig.update_yaxes(type="category", categoryorder="array", categoryarray=life["topic_name"].tolist())
    fig.update_xaxes(title_text="", tickmode="array", tickvals=tick_vals, ticktext=[str(i) for i in tick_vals])
    fig.update_yaxes(title_text="")

    out_html.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(out_html))


def visualize_topic_violin(issue_prev: pd.DataFrame,
                           lifecycle: pd.DataFrame,
                           topic_name_map: Dict[int, str],
                           out_html: Path,
                           top_topics: int = 30,
                           prevalence_threshold: float = 0.005,
                           issue_year_map: Optional[Dict[int, int]] = None,
                           min_band_width: float = 3.0,
                           max_band_width: float = 18.0):
    """(06_b) 06_a와 동일한 형태(타임라인)인데,
    prevalence를 색상 그라데이션이 아니라 '바이올린(리본) 두께'로 표현한다.

    - x축: Year
    - y축: Topic
    - 각 토픽의 lifespan 구간을 선분으로 그리고, 선분의 thickness(=line width)가 prevalence에 비례
    - 06_a의 observed/peak 마커 및 hover는 유지
    """
    if issue_prev.empty or lifecycle.empty:
        raise ValueError("issue_prev 또는 lifecycle이 비어 있습니다.")

    issue_year_map = issue_year_map or {}

    def _x_year(issue_no: int) -> int:
        # fallback to issue number if year is missing
        try:
            return int(issue_year_map.get(int(issue_no), int(issue_no)))
        except Exception:
            return int(issue_no)

    # 상위 토픽 선택 (06_a와 동일: peak prevalence 우선)
    life = lifecycle.sort_values(["max_prevalence", "lifespan_issues"], ascending=[False, False]).head(int(top_topics)).copy()

    # topic name
    life["topic_name"] = life["topic_id"].map(lambda t: (topic_name_map.get(int(t), f"Topic {int(t)}") or f"Topic {int(t)}")[:30])

    # observed / peak
    obs = issue_prev[issue_prev["prevalence"] >= float(prevalence_threshold)].copy()
    obs = obs[obs["topic_id"].isin(life["topic_id"].astype(int).tolist())]
    peak_rows = issue_prev.sort_values(["topic_id", "prevalence", "issue_no_num"], ascending=[True, False, True]).groupby("topic_id").head(1)
    peak_rows = peak_rows[peak_rows["topic_id"].isin(life["topic_id"].astype(int).tolist())]

    tname = life.set_index("topic_id")["topic_name"].to_dict()

    # topic_id -> lifecycle metadata (hover용)
    birth_map = life.set_index("topic_id")["birth_issue_no"].to_dict()
    death_map = life.set_index("topic_id")["death_issue_no"].to_dict()
    peak_issue_map = life.set_index("topic_id")["peak_issue_no"].to_dict()
    lifespan_map = life.set_index("topic_id")["lifespan_issues"].to_dict()
    maxprev_map = life.set_index("topic_id")["max_prevalence"].to_dict()

    fig = go.Figure()

    # 범례(06_a 스타일 유지)
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name="Observed",
                             marker=dict(size=6, color="#2c3e50", line=dict(width=0.5, color="white")),
                             showlegend=True))
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name="Peak",
                             marker=dict(size=10, color="#d35400", symbol="diamond", line=dict(width=1, color="white")),
                             showlegend=True))

    # prevalence 스케일(두께로 변환)
    cmax = float(issue_prev["prevalence"].max())
    if cmax <= 0.0:
        cmax = 1.0

    def _norm(v: float) -> float:
        try:
            x = float(v) / cmax
        except Exception:
            x = 0.0
        return max(0.0, min(1.0, x))

    def _width(v: float) -> float:
        # min..max 사이로 선형 변환
        a = float(min_band_width)
        b = float(max_band_width)
        return a + (b - a) * _norm(v)

    # (topic_id, issue_no_num) -> prevalence
    prev_lookup: Dict[tuple, float] = {}
    for _, rr in issue_prev.iterrows():
        try:
            tid = int(rr["topic_id"])
            iss = int(rr["issue_no_num"])
            prev_lookup[(tid, iss)] = float(rr["prevalence"])
        except Exception:
            continue

    # Lifespan ribbon (true violin-like band):
    # - y축을 내부적으로 numeric index로 두고(0..n-1), ticktext로 topic name을 표시
    # - 각 토픽에 대해 centerline 주변으로 prevalence에 비례하는 half-width를 만들어
    #   (x, y_upper) + reverse(x, y_lower) 폴리곤을 fill='toself'로 채운다.

    # topic -> numeric y position
    topic_order = life["topic_name"].tolist()
    topic_to_y = {nm: i for i, nm in enumerate(topic_order)}

    # prevalence -> band half width (axis units). 1 unit == 한 토픽 row 간격.
    # 너무 두꺼워서 겹치지 않도록 half width를 0.04~0.45 사이로 제한
    min_half = 0.04
    max_half = 0.45

    def _halfwidth(v: float) -> float:
        return min_half + (max_half - min_half) * _norm(v)

    band_color = "#6c7a89"  # soft neutral

    for _, r in life.iterrows():
        tid = int(r["topic_id"])
        name = r["topic_name"]
        birth = int(r["birth_issue_no"])
        death = int(r["death_issue_no"])
        peak_issue = int(r["peak_issue_no"])
        lifespan = int(r["lifespan_issues"])
        mx = float(r["max_prevalence"])

        issues = list(range(birth, death + 1))
        if len(issues) < 2:
            continue

        years = np.array([_x_year(iss) for iss in issues], dtype=float)
        vals = np.array([prev_lookup.get((tid, iss), 0.0) for iss in issues], dtype=float)

        # issues 축 기준으로 더 촘촘히 보간해서 경계가 부드럽게 보이도록
        t = np.arange(len(issues), dtype=float)
        t_dense = np.linspace(t.min(), t.max(), int(max(60, len(issues) * 6)))
        years_dense = np.interp(t_dense, t, years)
        vals_dense = np.interp(t_dense, t, vals)

        y0 = float(topic_to_y.get(name, 0))
        hw = np.array([_halfwidth(v) for v in vals_dense], dtype=float)
        y_upper = y0 + hw
        y_lower = y0 - hw

        # polygon path (upper then reversed lower)
        x_poly = np.concatenate([years_dense, years_dense[::-1]])
        y_poly = np.concatenate([y_upper, y_lower[::-1]])

        fig.add_trace(go.Scatter(
            x=x_poly,
            y=y_poly,
            mode="lines",
            line=dict(width=1, color=band_color),
            fill="toself",
            fillcolor="rgba(108,122,137,0.55)",
            showlegend=False,
            hovertemplate=(
                f"<b>{name}</b><br>Year %{ '{' }x:.1f{ '}' }"
                f"<br>Prevalence (band)"  # 상세 prevalence는 observed 점 hover에서 확인
                f"<br>Birth {birth}호 | Peak {peak_issue}호 | Death {death}호"
                f"<br>Lifespan {lifespan} issues | Max Prevalence {mx:.4f}<extra></extra>"
            ),
        ))

    # y축을 category처럼 보이게: numeric tick -> topic name
    fig.update_yaxes(
        tickmode="array",
        tickvals=list(range(len(topic_order))),
        ticktext=topic_order,
    )

    # observed dots (06_a와 동일)
    if not obs.empty:
        obs2 = obs.copy()
        obs2["topic_name"] = obs2["topic_id"].map(lambda t: tname.get(int(t), f"Topic {int(t)}")[:30])
        obs2["birth"] = obs2["topic_id"].map(lambda t: birth_map.get(int(t), np.nan))
        obs2["death"] = obs2["topic_id"].map(lambda t: death_map.get(int(t), np.nan))
        obs2["peak_issue"] = obs2["topic_id"].map(lambda t: peak_issue_map.get(int(t), np.nan))
        obs2["lifespan"] = obs2["topic_id"].map(lambda t: lifespan_map.get(int(t), np.nan))
        obs2["maxprev"] = obs2["topic_id"].map(lambda t: maxprev_map.get(int(t), np.nan))
        obs2["prev_txt"] = obs2["prevalence"].round(4).astype(str)

        fig.add_trace(go.Scatter(
            x=obs2["issue_no_num"].map(lambda v: _x_year(int(v))),
            y=obs2["topic_name"].map(lambda nm: float(topic_to_y.get(nm, 0))),
            mode="markers",
            marker=dict(size=6, color="#2c3e50", line=dict(width=0.5, color="white")),
            name="Observed",
            showlegend=False,
            customdata=np.stack([
                obs2["birth"].fillna(-1).astype(int).values,
                obs2["death"].fillna(-1).astype(int).values,
                obs2["peak_issue"].fillna(-1).astype(int).values,
                obs2["lifespan"].fillna(-1).astype(int).values,
                obs2["maxprev"].fillna(0.0).astype(float).values,
                obs2["prev_txt"].values,
                obs2["issue_no_num"].fillna(-1).astype(int).values,
            ], axis=1),
            hovertemplate=(
                "Year %{x}<br>Topic %{y}<br>Prevalence %{customdata[5]}"
                "<br>Issue %{customdata[6]}호"
                "<br>Birth %{customdata[0]}호 | Death %{customdata[1]}호"
                "<br>Peak %{customdata[2]}호 | Lifespan %{customdata[3]} issues"
                "<br>Max Prevalence %{customdata[4]:.4f}<extra></extra>"
            ),
        ))

    # peak diamonds (06_a와 동일)
    if not peak_rows.empty:
        fig.add_trace(go.Scatter(
            x=peak_rows["issue_no_num"].map(lambda v: _x_year(int(v))),
            y=peak_rows["topic_id"].map(lambda t: float(topic_to_y.get(tname.get(int(t), f"Topic {int(t)}")[:30], 0))),
            mode="markers",
            marker=dict(size=10, color="#d35400", symbol="diamond", line=dict(width=1, color="white")),
            name="Peak",
            showlegend=False,
            customdata=peak_rows["issue_no_num"].fillna(-1).astype(int).values,
            hovertemplate="Peak<br>Year %{x}<br>Issue %{customdata}호<br>Topic %{y}<extra></extra>",
        ))

    # x-axis ticks (06_a와 동일 로직)
    years_all = []
    try:
        years_all = [int(y) for y in issue_year_map.values() if y is not None]
    except Exception:
        years_all = []

    if years_all:
        y_min = int(min(years_all))
        y_max = int(max(years_all))
        preferred = [1996, 2000, 2005, 2010, 2015, 2020, 2025]
        tick_vals = [y for y in preferred if y_min <= y <= y_max]
        if not tick_vals:
            start = (y_min // 5) * 5
            tick_vals = list(range(start, y_max + 1, 5))
    else:
        max_issue = int(issue_prev["issue_no_num"].max())
        tick_vals = [i for i in range(1, max_issue + 1) if i == 1 or i % 5 == 0]

    fig.update_layout(
        title="Topic Lifecycle Timeline (Width=Prevalence)",
        height=max(500, len(life) * 28),
        width=1350,
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    # (Do not use category y-axis for 06_b; keep numeric tick mapping above)
    fig.update_xaxes(title_text="", tickmode="array", tickvals=tick_vals, ticktext=[str(i) for i in tick_vals])
    fig.update_yaxes(title_text="")

    out_html.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(out_html))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", type=str, default="auto", help="03 run folder (path) or 'auto'/'latest'")
    ap.add_argument("--mode", type=str, default="auto", choices=["auto", "papers", "chunks"],
                    help="입력 결과 타입: auto(자동), papers, chunks")
    ap.add_argument("--aggregate_by_paper", action=argparse.BooleanOptionalAction, default=True,
                    help="(권장/기본) chunks 입력이면 paper_id 기준 논문 단위 정규화 집계 적용. --no-aggregate_by_paper 로 비활성화")
    ap.add_argument("--top_topics", type=int, default=30)
    ap.add_argument("--prevalence_threshold", type=float, default=0.005)
    args = ap.parse_args()

    run_dir = resolve_run_dir(args.run_dir)
    print(f"[INFO] Using run_dir: {run_dir}")
    # Resolve topic file by mode
    topic_summary = run_dir / "topic_summary.csv"

    papers_file = run_dir / "papers_with_topics.jsonl"
    chunks_file = run_dir / "chunks_with_topics.jsonl"

    mode = (args.mode or "auto").strip().lower()
    if mode == "papers":
        if not papers_file.exists():
            raise FileNotFoundError(f"papers_with_topics.jsonl not found in run_dir: {run_dir}")
        papers_path = papers_file
        resolved_mode = "papers"
    elif mode == "chunks":
        if not chunks_file.exists():
            raise FileNotFoundError(f"chunks_with_topics.jsonl not found in run_dir: {run_dir}")
        papers_path = chunks_file
        resolved_mode = "chunks"
    else:
        if chunks_file.exists():
            papers_path = chunks_file
            resolved_mode = "chunks"
        elif papers_file.exists():
            papers_path = papers_file
            resolved_mode = "papers"
        else:
            candidates = sorted(run_dir.glob("*_with_topics.jsonl"))
            if not candidates:
                raise FileNotFoundError(f"No *_with_topics.jsonl found in run_dir: {run_dir}")
            papers_path = candidates[0]
            resolved_mode = "chunks" if "chunks" in papers_path.name else "papers"

    print(f"[INFO] mode: {resolved_mode}")
    print(f"[INFO] Using topics file: {papers_path.name}")

    papers = load_jsonl(papers_path)

    if resolved_mode == "chunks" and args.aggregate_by_paper:
        before_n = len(papers)
        papers = aggregate_chunks_to_papers_normalized(papers)
        n_papers = papers["paper_id"].nunique() if (not papers.empty and "paper_id" in papers.columns) else 0
        print(f"[INFO] Aggregated chunks -> papers (normalized, default-on): {before_n} chunks -> {n_papers} papers")

    issue_year_map = build_issue_year_map(papers)
    topic_name_map = load_topic_name_map(topic_summary)

    issue_prev = build_issue_topic_prevalence(papers, top_topics=max(args.top_topics, 10))
    if issue_prev.empty:
        raise ValueError("issue_topic_prevalence가 비었습니다. issue_no_num/topic_id를 확인하세요.")

    issue_prev.to_csv(run_dir / "issue_topic_prevalence.csv", index=False, encoding="utf-8-sig")

    lifecycle = build_topic_lifecycle(issue_prev)
    if lifecycle.empty:
        raise ValueError("topic_lifecycle가 비었습니다.")
    lifecycle.to_csv(run_dir / "topic_lifecycle.csv", index=False, encoding="utf-8-sig")

    out_html_a = run_dir / "visualizations" / "viz_06_a_topic_lifecycle_timeline.html"
    out_html_b = run_dir / "visualizations" / "viz_06_b_topic_lifecycle_violin.html"

    visualize_topic_lifecycle(
        issue_prev=issue_prev,
        lifecycle=lifecycle,
        topic_name_map=topic_name_map,
        out_html=out_html_a,
        top_topics=args.top_topics,
        prevalence_threshold=args.prevalence_threshold,
        issue_year_map=issue_year_map,
    )

    visualize_topic_violin(
        issue_prev=issue_prev,
        lifecycle=lifecycle,
        topic_name_map=topic_name_map,
        out_html=out_html_b,
        top_topics=args.top_topics,
        issue_year_map=issue_year_map,
    )
    print("[OUTPUT]", run_dir / "issue_topic_prevalence.csv")
    print("[OUTPUT]", run_dir / "topic_lifecycle.csv")
    print("[OUTPUT]", out_html_a)
    print("[OUTPUT]", out_html_b)

if __name__ == "__main__":
    main()
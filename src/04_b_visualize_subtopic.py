#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
04_visualize_bertopic_patched.py

03_topic_modeling_bertopic.py(=BERTopic 학습 스크립트)가 만든 결과물을
CSV/JSONL만으로 시각화합니다. (모델 파일 로드 불필요)

이 스크립트는 논문(papers) 및 청크(chunks) 출력 모두를 지원합니다.
- <run_dir>/*papers_with_topics.jsonl 또는 <run_dir>/*chunks_with_topics.jsonl
- <run_dir>/*topic_summary.csv

또한 문서(논문/청크) 레벨 2D 임베딩 맵도 함께 생성합니다.
- 시간이 걸릴 수 있습니다.

출력(모두 <out_dir>/viz_*.html 로 생성):
- viz_00_topic_table.html                  : 토픽 요약 테이블
- viz_01_keywords_barchart.html             : 토픽별 키워드 바차트
- viz_02_topic_size.html                    : 토픽 크기(문서 수)
- viz_02_a_topic_size_by_name.html          : 토픽별 논문 수 분포(토픽명 x축, 점유율 라벨)
- viz_02_b_topic_size_by_name_chunks.html   : 토픽별 청크 수 분포(청크 기준)
- viz_03_topics_over_time.html              : 연도별 토픽 변화(Top N)
- viz_04_topic_prevalence_heatmap.html      : Topic Prevalence Over Time (Top N, log1p)
- viz_06_corner_distribution.html           : 코너별 토픽 분포(있으면)
- viz_07_role_distribution.html             : issue_role별 토픽 분포(있으면)
- viz_08_topic_role_heatmap.html            : 토픽×issue_role 히트맵(있으면)
- viz_09_outlier_analysis.html              : outlier(-1) 분석
- viz_09_corner_topic_flow_sankey.html      : Corner → Topic Flow (Aggregated) Sankey
- viz_09_b_issue_role_topic_flow_sankey.html: IssueRole → Topic Flow (Aggregated) Sankey
- viz_10_corner_leadlag_between_corners.html: Topic Diffusion Lead–Lag Between Corners
- viz_11_documents_map_no_outliers.html     : 문서(논문/청크) 2D 맵 (outlier 제거)
- viz_12_documents_map.html                 : 문서(논문/청크) 2D 임베딩 맵

그리고 <out_dir>/index.html 에서 모든 viz_*.html 링크를 제공합니다.

실행 예:
    # sub_runs의 특정 run 폴더를 직접 지정 (권장)
    python src/04_b_visualize_subtopic.py --run_dir data_processed/sub_runs/papers_xxx_YYYYMMDD_HHMMSS
"""

from __future__ import annotations

import argparse
import json
import re
import hashlib
import importlib.util
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, List, Any, Tuple

import numpy as np
import pandas as pd

# Excel export (optional)
try:
    from openpyxl import Workbook
    from openpyxl.styles import PatternFill, Font, Alignment
    from openpyxl.utils import get_column_letter
    HAS_XLSX = True
except Exception:
    HAS_XLSX = False
from topic_visual_style import build_topic_color_map, color_for_topic_id

# Plotly is used for HTML visualizations
try:
    import plotly.express as px
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    HAS_PLOTLY = True
except Exception:
    HAS_PLOTLY = False

# Optional: document-level embedding map
try:
    from sentence_transformers import SentenceTransformer
    from umap import UMAP
    HAS_DOC_VIZ = True
except Exception:
    HAS_DOC_VIZ = False


# -----------------------------------------------------------------------------
# Run-dir discovery & IO
# -----------------------------------------------------------------------------
def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8").strip()


def _safe_int(x) -> Optional[int]:
    try:
        if x is None:
            return None
        if isinstance(x, bool):
            return None
        s = str(x).strip()
        if not s:
            return None
        # "1998.0" 같은 값도 처리
        if re.fullmatch(r"\d+(\.0+)?", s):
            return int(float(s))
        return int(s)
    except Exception:
        return None


def _model_slug(s: str) -> str:
    s = (s or "").strip().lower()
    s = re.sub(r"[^0-9a-z._-]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    return s or "model"


def resolve_run_dir(run_dir_arg: str, base_out_dir: Path) -> Path:
    # 최신 자동 탐지는 의미가 없으므로, run_dir는 항상 명시적으로 지정한다.
    if not run_dir_arg or (str(run_dir_arg).strip() in ("auto", "latest")):
        raise ValueError(
            "--run_dir로 시각화 대상 run 폴더를 직접 지정해주세요.\n"
            "예: data_processed/sub_runs/papers_xxx_YYYYMMDD_HHMMSS"
        )

    p = Path(run_dir_arg)
    # 파일 경로가 들어오면 부모 디렉토리를 run_dir로 사용
    if p.is_file():
        return p.parent
    return p
def _newest_matching(run_dir: Path, pattern: str) -> Optional[Path]:
    cands = list(run_dir.glob(pattern))
    if not cands:
        return None
    try:
        cands = sorted(cands, key=lambda p: p.stat().st_mtime, reverse=True)
    except Exception:
        cands = sorted(cands)
    return cands[0]


def resolve_run_inputs(run_dir: Path, mode: str = "auto", file_prefix: str = "") -> Tuple[Path, Path, str]:
    """Resolve (topics_jsonl, topic_summary_csv, resolved_mode) inside run_dir.

    - Supports prefixed filenames like `no_editorial_...`.
    - Supports both papers and chunks outputs.
    - mode: auto|papers|chunks
    """
    run_dir = Path(run_dir)
    prefix = (file_prefix or "").strip()

    # topic_summary
    pat_sum = f"{prefix}*topic_summary.csv" if prefix else "*topic_summary.csv"
    summary_path = _newest_matching(run_dir, pat_sum)
    if summary_path is None:
        raise FileNotFoundError(f"topic_summary.csv을 찾을 수 없습니다: {run_dir} (pattern={pat_sum})")

    # topics jsonl (papers/chunks)
    pat_papers = f"{prefix}*papers_with_topics.jsonl" if prefix else "*papers_with_topics.jsonl"
    pat_chunks = f"{prefix}*chunks_with_topics.jsonl" if prefix else "*chunks_with_topics.jsonl"

    papers_path = _newest_matching(run_dir, pat_papers)
    chunks_path = _newest_matching(run_dir, pat_chunks)

    resolved_mode = (mode or "auto").strip().lower()
    if resolved_mode not in ("auto", "papers", "chunks"):
        raise ValueError("mode must be one of: auto, papers, chunks")

    if resolved_mode == "auto":
        # Prefer chunks if present, otherwise papers
        if chunks_path is not None:
            return chunks_path, summary_path, "chunks"
        if papers_path is not None:
            return papers_path, summary_path, "papers"
        raise FileNotFoundError(f"run_dir에 papers/chunks 결과 jsonl이 없습니다: {run_dir}")

    if resolved_mode == "chunks":
        if chunks_path is None:
            raise FileNotFoundError(f"chunks_with_topics.jsonl을 찾을 수 없습니다: {run_dir} (pattern={pat_chunks})")
        return chunks_path, summary_path, "chunks"

    # papers
    if papers_path is None:
        raise FileNotFoundError(f"papers_with_topics.jsonl을 찾을 수 없습니다: {run_dir} (pattern={pat_papers})")
    return papers_path, summary_path, "papers"


def aggregate_chunks_to_papers(chunks_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate chunk-level assignments into paper-level (one row per paper).

    Strategy:
      - group by paper_id (or similar id)
      - choose dominant topic_id by frequency (tie -> smaller topic_id)
      - keep representative metadata (year/issue_no/corner/role/function/title)

    Note: Counts become paper counts (not chunk counts).
    """
    if chunks_df is None or chunks_df.empty:
        return chunks_df

    # Ensure required columns
    if "topic_id" not in chunks_df.columns:
        raise ValueError("chunks_df에 topic_id 컬럼이 없습니다.")

    # Resolve paper id column
    pid_col = None
    for c in ("paper_id", "doc_id", "id", "paperId", "paper"):
        if c in chunks_df.columns:
            pid_col = c
            break
    if pid_col is None:
        raise ValueError("chunks_df에 paper_id 계열 컬럼이 없습니다. paper 집계를 하려면 paper_id가 필요합니다.")

    df = chunks_df.copy()
    df["topic_id"] = pd.to_numeric(df["topic_id"], errors="coerce")
    df = df.dropna(subset=["topic_id", pid_col]).copy()
    df["topic_id"] = df["topic_id"].astype(int)
    df[pid_col] = df[pid_col].astype(str)

    # Helper: dominant topic
    def _dominant_topic(s: pd.Series) -> int:
        vc = s.value_counts()
        if vc.empty:
            return -1
        top = vc.max()
        ties = sorted([int(k) for k, v in vc.items() if v == top])
        return int(ties[0])

    dom = df.groupby(pid_col)["topic_id"].apply(_dominant_topic).rename("topic_id")

    # Representative metadata columns to keep (first non-null)
    keep_first = [
        "title",
        "paper_title",
        "paperTitle",
        "year",
        "issue_year",
        "issue_no_num",
        "issue_no",
        "corner_tag_norm",
        "issue_role",
        "function_label",
    ]
    cols_present = [c for c in keep_first if c in df.columns]

    meta = (
        df.sort_values([pid_col])
          .groupby(pid_col)[cols_present]
          .agg(lambda x: x.dropna().iloc[0] if len(x.dropna()) else (x.iloc[0] if len(x) else None))
    )

    out = meta.join(dom, how="inner").reset_index().rename(columns={pid_col: "paper_id"})

    # Normalize title column name for downstream
    if "title" not in out.columns:
        # try to derive
        for c in ("paper_title", "paperTitle"):
            if c in out.columns:
                out["title"] = out[c].fillna("").astype(str)
                break
        if "title" not in out.columns:
            out["title"] = out["paper_id"].astype(str)

    return out

# ---- (NEW) Paper-normalized aggregation for chunk-based outputs ----

def aggregate_chunks_to_papers_normalized(chunks_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate chunk-level topic assignments into paper-normalized long-form rows.

    Output:
      - One row per (paper_id, topic_id) with `weight`
      - Within each paper, sum(weight)=1.0
    Uses SOFT aggregation when `top_topics` exists (your jsonl has it).
    Excludes outliers (topic_id < 0).
    """
    if chunks_df is None or chunks_df.empty:
        return chunks_df

    if "topic_id" not in chunks_df.columns:
        raise ValueError("chunks_df에 topic_id 컬럼이 없습니다.")

    # uploaded chunks_with_topics.jsonl uses 'paper_id'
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

    # Guardrail: keep topic universe consistent with raw hard assignments.
    # (soft top_topics may include labels not present in `topic_id`, e.g. 0)
    valid_topic_ids = set(df["topic_id"].astype(int).unique().tolist())

    has_soft = "top_topics" in df.columns  # ✅ your file has this

    # 대표 메타데이터는 paper 내 첫 non-null
    keep_first = [
        "title", "paper_title", "paperTitle",
        "year", "issue_year",
        "issue_no_num", "issue_no",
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
        # SOFT(HYBRID): soft prob 평균 + hard 분포 backoff로 토픽 support 보존
        def _iter_top_topics(v):
            return v if isinstance(v, list) else []

        n_chunks_map = df.groupby(pid_col).size().to_dict()
        hard_backoff = 0.02  # small blend to guarantee hard-topic support in soft mode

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

            # 평균 확률
            for tid in list(acc.keys()):
                acc[tid] = acc[tid] / denom

            # Ensure hard topic support is preserved (e.g., avoid dropping raw topic 15)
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
        # HARD: chunk topic_id counts within paper → normalize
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

    # title normalize
    if "title" not in out.columns:
        for c in ("paper_title", "paperTitle"):
            if c in out.columns:
                out["title"] = out[c].fillna("").astype(str)
                break
        if "title" not in out.columns:
            out["title"] = out["paper_id"].astype(str)

    return out


def _has_weight(df: pd.DataFrame) -> bool:
    return df is not None and (not df.empty) and ("weight" in df.columns)


def _count_or_weight(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    """sum(weight) if present else count rows"""
    if df is None or df.empty:
        return pd.DataFrame(columns=group_cols + ["count"])
    if _has_weight(df):
        return df.groupby(group_cols)["weight"].sum().reset_index(name="count")
    return df.groupby(group_cols).size().reset_index(name="count")


def _top_values_by_count_or_weight(df: pd.DataFrame, key_col: str, top_n: int) -> list:
    """Return top keys by sum(weight) if present, else by row counts."""
    if df is None or df.empty or key_col not in df.columns:
        return []
    if _has_weight(df):
        s = df.groupby(key_col)["weight"].sum().sort_values(ascending=False)
    else:
        s = df[key_col].value_counts()
    return s.head(int(top_n)).index.tolist()

def load_jsonl_df(path: Path) -> pd.DataFrame:
    """JSONL 로드 -> DataFrame"""
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except Exception:
                continue
    return pd.DataFrame(rows)



# -----------------------------------------------------------------------------
# Custom topic-name overrides (visualization-only)
# -----------------------------------------------------------------------------
# NOTE: 이 매핑은 데이터를 바꾸지 않고, 시각화에서만 토픽 이름(CustomName/Name)을 덮어씁니다.
# key: topic id (int), value: 표시할 이름(str)
TOPIC_CUSTOM_NAME_OVERRIDES: Dict[int, str] = {
    1: "영문학·언어·교육",
    2: "페미니즘·젠더·사회",
    3: "맑스·근대성·자본",
    4: "영화·미디어·기억",
    5: "영미시·시학·낭만주의",
    6: "인종·정체성·세계화",
    7: "로맨스·가정·서사",
    8: "동물·자연·인공",
    9: "문화·역사·대중",
    10: "주체·정동·철학",
    11: "제국·무역·탈식민",
    12: "폭력·정치·국가",
    13: "대학·인문학·교육",
    14: "번역·출판·텍스트",
}

# custom name 바로 아래에서 함께 관리하는 컬러 팔레트
# -> 여기 색을 바꾸면 04_b/04_c 전체 시각화에 동일하게 반영됨
TOPIC_CUSTOM_PALETTE: List[str] = [
    "#1f77b4",  # 1  블루
    "#ff6361",  # 2  코랄
    "#ff7f0e",  # 3  오렌지
    "#58508d",  # 4  인디고 
    "#2ca02c",  # 5  그린
    "#bc5090",  # 6  마젠타 
    "#d62728",  # 7  레드
    "#003f5c",  # 8  딥 블루 
    "#bcbd22",  # 9  옐로우-그린
    "#9467bd",  # 10 퍼플
    "#17becf",  # 11 시안
    "#8c564b",  # 12 브라운
    "#ffa600",  # 13 앰버 
    "#7f7f7f",  # 14 그레이
]

# custom name 설정과 같은 topic_id를 같은 순서 팔레트에 고정 매핑
TOPIC_CUSTOM_COLOR_OVERRIDES: Dict[int, str] = {
    int(tid): TOPIC_CUSTOM_PALETTE[idx % len(TOPIC_CUSTOM_PALETTE)]
    for idx, tid in enumerate(sorted(TOPIC_CUSTOM_NAME_OVERRIDES.keys()))
}

# Runtime switch: disable all custom topic-name related behavior when False
RUNTIME_USE_CUSTOM_TOPIC_SETTINGS: bool = True


def _extract_topic_prefix_id(topic_name: Any) -> Optional[int]:
    try:
        s = str(topic_name or "").strip()
        if not s:
            return None
        m = re.match(r"^\s*(-?\d+)\s*[_:.-]", s)
        if not m:
            return None
        return int(m.group(1))
    except Exception:
        return None


def infer_topic_id_remap_from_docs(docs_df: pd.DataFrame, min_support: int = 5) -> Dict[int, int]:
    """Infer raw->custom topic id map from docs rows.

    Assumption:
      - docs `topic_id` is the effective/custom id used in assignments
      - docs `topic_name` prefix like `6_...` represents original(raw) topic id
    Returns mapping: {raw_id: custom_id}
    """
    if docs_df is None or docs_df.empty:
        return {}
    if "topic_id" not in docs_df.columns or "topic_name" not in docs_df.columns:
        return {}

    pair_counts: Counter[Tuple[int, int]] = Counter()
    for _, r in docs_df.iterrows():
        try:
            custom_id = int(r.get("topic_id"))
        except Exception:
            continue
        if custom_id < 0:
            continue
        raw_id = _extract_topic_prefix_id(r.get("topic_name"))
        if raw_id is None or raw_id < 0:
            continue
        pair_counts[(raw_id, custom_id)] += 1

    if not pair_counts:
        return {}

    raw_to_custom: Dict[int, int] = {}
    used_custom_ids: set[int] = set()
    for (raw_id, custom_id), cnt in pair_counts.most_common():
        if cnt < int(min_support):
            continue
        if raw_id in raw_to_custom:
            continue
        if custom_id in used_custom_ids:
            continue
        raw_to_custom[raw_id] = custom_id
        used_custom_ids.add(custom_id)

    return raw_to_custom


def _should_remap_top_topics(docs_df: pd.DataFrame) -> bool:
    """Detect whether top_topics ids are still raw ids.

    Heuristic:
      compare first top_topic id with topic_name prefix(raw) vs hard topic_id(custom).
    """
    if docs_df is None or docs_df.empty or "top_topics" not in docs_df.columns:
        return False
    if "topic_id" not in docs_df.columns or "topic_name" not in docs_df.columns:
        return False

    eq_prefix = 0
    eq_hard = 0
    seen = 0
    for _, r in docs_df.iterrows():
        tops = r.get("top_topics")
        if not isinstance(tops, list) or not tops:
            continue
        first = tops[0]
        if not isinstance(first, dict):
            continue
        try:
            t0 = int(first.get("topic_id"))
            hard = int(r.get("topic_id"))
        except Exception:
            continue
        raw = _extract_topic_prefix_id(r.get("topic_name"))
        if raw is None:
            continue
        seen += 1
        if t0 == raw:
            eq_prefix += 1
        if t0 == hard:
            eq_hard += 1
        if seen >= 5000:
            break

    if seen < 30:
        return False
    return (eq_prefix >= max(20, int(0.5 * seen))) and (eq_prefix > eq_hard)


def remap_chunk_top_topics_ids(docs_df: pd.DataFrame, raw_to_custom: Dict[int, int]) -> pd.DataFrame:
    """Remap top_topics[*].topic_id from raw ids to custom ids when needed."""
    if docs_df is None or docs_df.empty:
        return docs_df
    if "top_topics" not in docs_df.columns:
        return docs_df
    if not raw_to_custom:
        return docs_df
    if not _should_remap_top_topics(docs_df):
        return docs_df

    out = docs_df.copy()

    def _remap_list(v: Any) -> Any:
        if not isinstance(v, list):
            return v
        new_items = []
        for it in v:
            if not isinstance(it, dict):
                new_items.append(it)
                continue
            it2 = dict(it)
            try:
                rid = int(it2.get("topic_id"))
            except Exception:
                new_items.append(it2)
                continue
            if rid in raw_to_custom:
                it2["topic_id"] = int(raw_to_custom[rid])
            new_items.append(it2)
        return new_items

    out["top_topics"] = out["top_topics"].apply(_remap_list)
    print(f"[INFO] Remapped top_topics topic_id using raw->custom map ({len(raw_to_custom)} ids)")
    return out


def remap_topic_summary_topic_ids(topic_summary: pd.DataFrame, raw_to_custom: Dict[int, int]) -> pd.DataFrame:
    """Remap topic_summary.Topic from raw ids to custom ids and merge duplicates safely."""
    if topic_summary is None or topic_summary.empty:
        return topic_summary
    if "Topic" not in topic_summary.columns:
        return topic_summary
    if not raw_to_custom:
        return topic_summary

    df = topic_summary.copy()
    try:
        df["Topic"] = pd.to_numeric(df["Topic"], errors="coerce").astype("Int64")
    except Exception:
        return df

    before_ids = set(int(x) for x in df["Topic"].dropna().tolist())
    df_orig = df.copy()
    df["Topic"] = df["Topic"].apply(
        lambda x: raw_to_custom.get(int(x), int(x)) if pd.notna(x) else x
    )

    # if collisions happen, keep the first row per topic (should be rare in permutation maps)
    if df["Topic"].duplicated().any():
        df = df.sort_values("Topic").drop_duplicates(subset=["Topic"], keep="first").reset_index(drop=True)

    after_ids = set(int(x) for x in df["Topic"].dropna().tolist())
    if len(after_ids) < len(before_ids):
        print(
            "[INFO] Skip topic_summary id remap: unique topic ids would decrease "
            f"({len(before_ids)} -> {len(after_ids)})."
        )
        try:
            df_orig["Topic"] = df_orig["Topic"].astype(int)
        except Exception:
            pass
        return df_orig

    if before_ids != after_ids:
        print(f"[INFO] Remapped topic_summary Topic ids ({len(before_ids)} -> {len(after_ids)} unique ids)")

    try:
        df["Topic"] = df["Topic"].astype(int)
    except Exception:
        pass
    return df


def apply_custom_topic_names(topic_summary: pd.DataFrame) -> pd.DataFrame:
    """topic_summary의 토픽 이름 컬럼을 (CustomName 우선) 덮어쓴다.

    - 03 단계 산출물(topic_summary.csv)을 수정하지 않고
      04 시각화 단계에서만 표시명을 바꾸기 위한 유틸.
    - CustomName이 없으면 생성하며, Name도 함께 동기화한다.
    """
    if topic_summary is None or topic_summary.empty:
        return topic_summary
    if not RUNTIME_USE_CUSTOM_TOPIC_SETTINGS:
        return topic_summary

    df = topic_summary.copy()

    # Topic 컬럼이 없으면 아무 것도 하지 않음
    if "Topic" not in df.columns:
        return df

    # CustomName 컬럼 보장
    if "CustomName" not in df.columns:
        if "Name" in df.columns:
            df["CustomName"] = df["Name"].fillna("").astype(str)
        else:
            df["CustomName"] = ""

    # 덮어쓰기 적용
    def _override(row):
        try:
            tid = int(row["Topic"])
        except Exception:
            return row.get("CustomName", "")
        return TOPIC_CUSTOM_NAME_OVERRIDES.get(tid, row.get("CustomName", ""))

    df["CustomName"] = df.apply(_override, axis=1).fillna("").astype(str)

    # 호환성: Name도 같이 업데이트 (기존 코드들이 Name을 참조하는 경우 대비)
    if "Name" in df.columns:
        df["Name"] = df["CustomName"]

    return df


def load_topic_summary(path: Path) -> pd.DataFrame:
    """topic_summary.csv 로드 (BOM 대응) + (옵션) 시각화용 토픽명 덮어쓰기"""
    # utf-8-sig는 BOM 있어도 안전
    df = pd.read_csv(path, encoding="utf-8-sig")
    df = apply_custom_topic_names(df)
    return df


# -----------------------------------------------------------------------------
# Column helpers (year/title/id)
# -----------------------------------------------------------------------------
_YEAR_KEYS = ("year", "issue_year", "issueYear", "pub_year", "publication_year", "published_year")
_TITLE_KEYS = ("title", "paper_title", "paperTitle", "doc_title", "article_title")

# 코너명(corner_tag_norm) -> issue_role 카테고리 매핑 (시각화 보조)
ISSUE_ROLE_MAP: Dict[str, str] = {
    # 책머리에 + 창간사
    "책머리에": "EDITORIAL",
    "창간사": "EDITORIAL",

    # 특집
    "특집": "SPECIAL",

    # 연작기획 + 쟁점 + 특별기획 + 기획1 + 기획2 + 기획
    "연작기획": "THEMATIC",
    "쟁점": "THEMATIC",
    "특별기획": "THEMATIC",
    "기획1": "THEMATIC",
    "기획2": "THEMATIC",
    "기획": "THEMATIC",

    # 시평
    "시평": "CRITICAL_ESSAY",

    # 서평
    "서평": "REVIEW",

    # 동향 + 해외동향
    "동향": "TREND",
    "해외동향": "TREND",

    # 논문
    "논문": "ARTICLE",

    # 이론과쟁점 + 비평읽기 + 새로 읽는 비평, 새로읽는 비평 (+ 누락: 재론과 반론, 후속토론)
    "이론과 쟁점": "THEORY_CRITIQUE",
    "이론과쟁점": "THEORY_CRITIQUE",
    "비평읽기": "THEORY_CRITIQUE",
    "새로 읽는 비평": "THEORY_CRITIQUE",
    "새로읽는 비평": "THEORY_CRITIQUE",

    # 포커스 + 재조명 + 새로 읽는 고전, 새로읽는 고전
    "포커스": "FOCUS",
    "재조명": "FOCUS",
    "새로 읽는 고전": "FOCUS",
    "새로읽는 고전": "FOCUS",

    # 기념기고, 특별좌담, 특별기고
    "기념기고": "COMMEMORATIVE",
    "특별좌담": "COMMEMORATIVE",
    "특별기고": "COMMEMORATIVE",

    # 문화비평 + 문학과 영화 + 영화평 + 기록영화평
    "문화비평": "CULTURE_CRITIQUE",
    "문학과 영화": "CULTURE_CRITIQUE",
    "영화평": "CULTURE_CRITIQUE",
    "기록영화평": "CULTURE_CRITIQUE",

    # 번역점검 + 번역을 짚어본다
    "번역점검": "TRANSLATION_REVIEW",
    "번역을 짚어본다": "TRANSLATION_REVIEW",

    # 강의노트
    "강의노트": "LECTURE_NOTE",

    # 한국 영문학의 어제와 오늘 + 대담 + 특별대담 + 특별집담
    "한국 영문학의 어제와 오늘": "DIALOG",
    "대담": "DIALOG",
    "특별대담": "DIALOG",
    "특별집담": "DIALOG",

    # 기타(명시)
    "독자마당": "OTHER",
    "『안과밖』에 바란다": "OTHER",
    "재론과 반론": "OTHER",
    "후속토론": "OTHER",

    "대학원 통신": "OTHER",
    "참관기": "OTHER",
}


# --- Issue Roles → Corners panel helper ---
def _issue_roles_panel_html(max_per_role: int = 10) -> str:
    """Return HTML for an Issue Roles → Corners panel."""
    role_to_corners: Dict[str, List[str]] = {}
    for corner, role in ISSUE_ROLE_MAP.items():
        role_to_corners.setdefault(role, []).append(corner)

    lines: List[str] = []
    for role in sorted(role_to_corners.keys()):
        corners = sorted(role_to_corners[role])
        if len(corners) > max_per_role:
            corners_disp = ", ".join(corners[:max_per_role]) + f" …(+{len(corners)-max_per_role})"
        else:
            corners_disp = ", ".join(corners)
        lines.append(f"<b>{role}</b>: {corners_disp}")

    return "<br>".join(lines)


def ensure_year_column(df: pd.DataFrame) -> pd.DataFrame:
    """year 컬럼이 없으면 가능한 필드에서 추출해서 year를 만든다."""
    if "year" in df.columns:
        df["year"] = pd.to_numeric(df["year"], errors="coerce")
        return df

    years: List[Optional[int]] = []
    for _, row in df.iterrows():
        y = None
        # 1) top-level keys
        for k in _YEAR_KEYS:
            if k in row and row[k] is not None:
                y = _safe_int(row[k])
                if y:
                    break
        # 2) paper_info dict
        if not y and isinstance(row.get("paper_info"), dict):
            info = row.get("paper_info") or {}
            for k in _YEAR_KEYS:
                if k in info and info[k] is not None:
                    y = _safe_int(info[k])
                    if y:
                        break
        # 3) 마지막 fallback: 텍스트/제목에서 4자리 연도 탐색
        if not y:
            blob = ""
            for k in ("meta", "issue", "source", "title"):
                v = row.get(k)
                if isinstance(v, str):
                    blob += " " + v
            if isinstance(row.get("paper_info"), dict):
                v = row["paper_info"].get("issue") or row["paper_info"].get("source") or ""
                if isinstance(v, str):
                    blob += " " + v
            m = re.search(r"(19|20)\d{2}", blob)
            if m:
                y = _safe_int(m.group(0))
        years.append(y)

    df["year"] = pd.to_numeric(pd.Series(years), errors="coerce")
    return df


# --- Issue number extraction helper ---
def ensure_issue_no_num_column(df: pd.DataFrame) -> pd.DataFrame:
    """issue_no_num 컬럼이 없으면 가능한 필드에서 추출해서 만든다."""
    if "issue_no_num" in df.columns:
        df["issue_no_num"] = pd.to_numeric(df["issue_no_num"], errors="coerce")
        return df

    issue_nums: List[Optional[int]] = []
    for _, row in df.iterrows():
        n = None
        for k in ("issue_no_num", "issue_no", "issue", "issue_num"):
            if k in row and row[k] is not None:
                n = _safe_int(row[k])
                if n is not None:
                    break
        if n is None and isinstance(row.get("paper_info"), dict):
            info = row.get("paper_info") or {}
            for k in ("issue_no_num", "issue_no", "issue", "issue_num"):
                if k in info and info[k] is not None:
                    n = _safe_int(info[k])
                    if n is not None:
                        break
        issue_nums.append(n)

    df["issue_no_num"] = pd.to_numeric(pd.Series(issue_nums), errors="coerce")
    return df


def ensure_title_column(df: pd.DataFrame) -> pd.DataFrame:
    """title 컬럼이 없으면 paper_info 등에서 추출해서 title을 만든다."""
    if "title" in df.columns:
        df["title"] = df["title"].fillna("").astype(str)
        return df

    titles: List[str] = []
    for _, row in df.iterrows():
        t = ""
        for k in _TITLE_KEYS:
            if k in row and isinstance(row[k], str) and row[k].strip():
                t = row[k].strip()
                break
        if not t and isinstance(row.get("paper_info"), dict):
            info = row.get("paper_info") or {}
            for k in _TITLE_KEYS:
                v = info.get(k)
                if isinstance(v, str) and v.strip():
                    t = v.strip()
                    break
        titles.append(t)
    df["title"] = pd.Series(titles).fillna("").astype(str)
    return df


def pick_id_column(df: pd.DataFrame) -> str:
    for col in ("paper_id", "doc_id", "id", "paperId", "paper"):
        if col in df.columns:
            return col
    # 마지막 fallback: index 사용
    return "__rowid__"


def pick_text_column(df: pd.DataFrame) -> str:
    """문서 내용 컬럼 우선순위: text_clean > text > text_topic"""
    for col in ("text_clean", "text", "text_topic"):
        if col in df.columns:
            return col
    raise ValueError("문서 텍스트 컬럼이 없습니다. (text_clean/text/text_topic 중 하나 필요)")


def split_keywords(s: Any) -> List[str]:
    if s is None:
        return []
    if isinstance(s, float) and np.isnan(s):
        return []
    txt = str(s).strip()
    if not txt:
        return []
    # "a, b, c" / "a,b,c" 둘 다 대응
    parts = [p.strip() for p in re.split(r",\s*", txt) if p.strip()]
    return parts


def pick_rep_titles_col(topic_summary: pd.DataFrame) -> Optional[str]:
    for c in ("Representative_Titles_Snippet", "Representative_Docs_Snippet", "Representative_Docs"):
        if c in topic_summary.columns:
            return c
    return None



def pick_name_col(topic_summary: pd.DataFrame) -> str:
    # custom settings OFF일 때는 CustomName 컬럼을 우선 사용하지 않음
    if (not RUNTIME_USE_CUSTOM_TOPIC_SETTINGS) and ("Name" in topic_summary.columns):
        return "Name"
    # 03에서 Name/CustomName이 동일하게 들어오지만, 혹시 모를 경우를 대비
    if "CustomName" in topic_summary.columns:
        return "CustomName"
    if "Name" in topic_summary.columns:
        return "Name"
    return "Topic"


def _topic_name_map(topic_summary: pd.DataFrame) -> Dict[int, str]:
    mp: Dict[int, str] = {}
    if topic_summary is None or topic_summary.empty:
        return mp
    if "Topic" not in topic_summary.columns:
        return mp

    name_col = pick_name_col(topic_summary)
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

    # 시각화용 수동 오버라이드가 항상 최우선 (옵션 ON일 때만)
    if RUNTIME_USE_CUSTOM_TOPIC_SETTINGS:
        mp.update(TOPIC_CUSTOM_NAME_OVERRIDES)
    return mp


def _topic_color_map(topic_summary: pd.DataFrame, papers_df: Optional[pd.DataFrame] = None) -> Dict[int, str]:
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
    # 이름 오버라이드와 같은 topic_id는 항상 동일 색 사용
    if RUNTIME_USE_CUSTOM_TOPIC_SETTINGS:
        mp.update(TOPIC_CUSTOM_COLOR_OVERRIDES)
    return mp


# -----------------------------------------------------------------------------
# Export helpers
# -----------------------------------------------------------------------------

def export_paper_topic_assignments(
    papers_df: pd.DataFrame,
    topic_summary: pd.DataFrame,
    out_path: Path,
    source_jsonl_path: Optional[Path] = None,
) -> None:
    """Export full paper→topic assignment list as CSV.

    This is a simple audit/export table: one row per paper (document), with its
    topic_id and the topic display name (CustomName/Name from topic_summary).
    """
    if papers_df is None or papers_df.empty:
        print("[SKIP] papers_df가 비어있어 토픽 할당 리스트를 내보내지 않습니다.")
        return

    df = papers_df.copy()

    def _extract_author_from_record(rec: Dict[str, Any]) -> str:
        # Try common locations
        a = rec.get("author") or rec.get("authors")
        if a:
            return str(a).strip()

        pi = rec.get("paper_info")
        if isinstance(pi, dict):
            a = pi.get("author") or pi.get("authors")
            if a:
                return str(a).strip()

        meta = rec.get("meta")
        if isinstance(meta, dict):
            a = meta.get("author") or meta.get("authors")
            if a:
                return str(a).strip()

        return ""

    def _build_author_map_from_jsonl(path: Path) -> Dict[str, str]:
        mp: Dict[str, str] = {}
        if path is None or (not Path(path).exists()):
            return mp

        with Path(path).open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    continue

                pid = rec.get("paper_id") or rec.get("doc_id") or rec.get("id")
                if not pid:
                    pi = rec.get("paper_info")
                    if isinstance(pi, dict):
                        pid = pi.get("paper_id") or pi.get("doc_id") or pi.get("id")
                if not pid:
                    continue

                pid = str(pid)
                if pid in mp and mp[pid]:
                    continue

                a = _extract_author_from_record(rec)
                if a:
                    mp[pid] = a

        return mp

    # ID / title / year / issue_no helpers
    id_col = pick_id_column(df)
    if id_col == "__rowid__":
        df[id_col] = [f"row_{i}" for i in range(len(df))]
    else:
        df[id_col] = df[id_col].astype(str)

    df = ensure_title_column(df)
    df = ensure_year_column(df)
    df = ensure_issue_no_num_column(df)
    
    # Ensure author column
    df["author"] = df.get("author", pd.Series([""] * len(df))).fillna("").astype(str)

    # If author is mostly empty, try to recover from source jsonl (chunks/papers with topics)
    author_map: Dict[str, str] = {}

    if (df["author"].str.strip() == "").mean() > 0.8:
        if source_jsonl_path is not None and Path(source_jsonl_path).exists():
            author_map = _build_author_map_from_jsonl(Path(source_jsonl_path))
        else:
            # best-effort: infer run_dir from out_path and search for *_with_topics.jsonl
            try:
                run_dir_guess = out_path.parent.parent
                cands = sorted(list(Path(run_dir_guess).glob("*with_topics.jsonl")))
                if cands:
                    author_map = _build_author_map_from_jsonl(cands[-1])
            except Exception:
                pass

    if author_map:
        # Map by paper_id if available
        pid_series = None
        if "paper_id" in df.columns:
            pid_series = df["paper_id"].astype(str)
        else:
            for c in ("doc_id", "id"):
                if c in df.columns:
                    pid_series = df[c].astype(str)
                    break

        if pid_series is not None:
            recovered = pid_series.map(lambda x: author_map.get(str(x), ""))
            mask = (df["author"].str.strip() == "")
            df.loc[mask, "author"] = recovered[mask].fillna("")

    # Also try paper_info dict if present in dataframe rows
    if "paper_info" in df.columns:
        try:
            for i, r in df.iterrows():
                if str(df.at[i, "author"]).strip():
                    continue
                pi = r.get("paper_info")
                if isinstance(pi, dict):
                    a = pi.get("author") or pi.get("authors")
                    if a:
                        df.at[i, "author"] = str(a).strip()
        except Exception:
            pass

    # topic_id normalize
    if "topic_id" in df.columns:
        df["topic_id"] = pd.to_numeric(df["topic_id"], errors="coerce")
    else:
        raise ValueError("papers_df에 topic_id 컬럼이 없습니다.")

    # topic name map (visualization display name)
    topic_name_map = _topic_name_map(topic_summary)
    topic_color_map = _topic_color_map(topic_summary, df)

    def _topic_name(tid) -> str:
        try:
            t = int(tid)
        except Exception:
            return ""
        if t == -1:
            return "OUTLIER"
        return str(topic_name_map.get(t, f"Topic {t}"))

    df["topic_name"] = df["topic_id"].map(_topic_name)

    # Select columns (only if present)
    candidate_cols = [
        id_col,
        "title",
        "year",
        "issue_no_num",
        "corner_tag_norm",
        "issue_role",
        "function_label",
        "topic_id",
        "topic_name",
    ]
    cols = [c for c in candidate_cols if c in df.columns]

    out_df = df[cols].copy()

    # Stable sort: topic_id asc, then year asc, then id
    sort_cols = [c for c in ["topic_id", "year", id_col] if c in out_df.columns]
    if sort_cols:
        out_df = out_df.sort_values(sort_cols, ascending=True)

    # Excel(.xlsx) export with formatting (requested)
    if HAS_XLSX:
        try:
            xlsx_path = out_path.parent / "안과밖(1호~59호) 주제 분포.xlsx"

            # Build the requested table
            def _paper_info(row) -> str:
                """Return 'NN호(YYYY)' using issue_no_num/year, with fallback to Paper id like i1_n002."""
                ino = row.get("issue_no_num")
                yy = row.get("year")

                # Parse year
                try:
                    yy_i = int(float(yy)) if pd.notna(yy) else None
                except Exception:
                    yy_i = None

                # 1) Prefer explicit issue_no_num
                try:
                    ino_i = int(float(ino)) if pd.notna(ino) else None
                except Exception:
                    ino_i = None

                # 2) Fallback: infer from paper id (e.g., i1_n002 -> 1)
                if ino_i is None:
                    pid = str(row.get(id_col, "") or "")
                    m = re.match(r"^i(\d+)(?:\D|$)", pid)
                    if m:
                        try:
                            ino_i = int(m.group(1))
                        except Exception:
                            ino_i = None

                if ino_i is None and yy_i is None:
                    return ""
                
                if ino_i is None:
                    return f"({yy_i})" if yy_i is not None else ""
                if yy_i is None:
                    return f"{ino_i:02d}호"
                return f"{ino_i:02d}호({yy_i})"

            def _topic_text(tid) -> str:
                try:
                    t = int(tid)
                except Exception:
                    return ""
                # custom settings ON일 때만 수동 오버라이드 우선
                if RUNTIME_USE_CUSTOM_TOPIC_SETTINGS:
                    nm = TOPIC_CUSTOM_NAME_OVERRIDES.get(t)
                else:
                    nm = None
                if not nm:
                    nm = str(topic_name_map.get(t, f"Topic {t}"))
                return f"{t} {nm}".strip()

            xdf = pd.DataFrame({
                "Topic": [ _topic_text(t) for t in out_df["topic_id"].tolist() ],
                "Title": out_df.get("title", pd.Series([""] * len(out_df))).fillna("").astype(str).tolist(),
                "Author": out_df.get("author", pd.Series([""] * len(out_df))).fillna("").astype(str).tolist(),
                "Paper Info": [ _paper_info(r) for _, r in out_df.iterrows() ],
                "Paper id": out_df[id_col].astype(str).tolist(),
            })

            wb = Workbook()
            ws = wb.active
            ws.title = "Paper-Topic"

            headers = list(xdf.columns)
            ws.append(headers)

            header_font = Font(bold=True)
            for col_idx, h in enumerate(headers, start=1):
                cell = ws.cell(row=1, column=col_idx, value=h)
                cell.font = header_font
                cell.alignment = Alignment(horizontal="center", vertical="center")

            # Column widths
            widths = {
                "Topic": 28,
                "Title": 60,
                "Author": 24,
                "Paper Info": 18,
                "Paper id": 22,
            }
            for col_idx, h in enumerate(headers, start=1):
                ws.column_dimensions[get_column_letter(col_idx)].width = widths.get(h, 20)

            # Freeze header
            ws.freeze_panes = "A2"

            def _hex_to_argb(hex_color: str) -> str:
                s = (hex_color or "").strip()
                if not s:
                    return "FF999999"
                if s.startswith("#"):
                    s = s[1:]
                if len(s) == 6:
                    return "FF" + s.upper()
                if len(s) == 8:
                    return s.upper()
                return "FF999999"

            # Write rows with Topic color fill and formatting
            for i in range(len(xdf)):
                row_vals = xdf.iloc[i].tolist()
                ws.append(row_vals)
                excel_row = i + 2

                # Determine topic id for color
                try:
                    tid = int(out_df.iloc[i]["topic_id"])
                except Exception:
                    tid = -1

                col_hex = color_for_topic_id(tid, topic_color_map) if tid >= 0 else "#999999"
                fill = PatternFill(fill_type="solid", fgColor=_hex_to_argb(col_hex))

                # Apply fill and font to Topic column (column 1)
                topic_cell = ws.cell(row=excel_row, column=1)
                topic_cell.fill = fill
                topic_cell.font = Font(bold=True)

                # Choose font color based on brightness
                def _is_dark(hex_color: str) -> bool:
                    s = hex_color.lstrip('#')
                    if len(s) != 6:
                        return False
                    r = int(s[0:2], 16)
                    g = int(s[2:4], 16)
                    b = int(s[4:6], 16)
                    luminance = (0.299*r + 0.587*g + 0.114*b)
                    return luminance < 140

                if _is_dark(col_hex):
                    topic_cell.font = Font(bold=True, color="FFFFFF")
                else:
                    topic_cell.font = Font(bold=True, color="000000")

                # Align text for all columns
                for col_idx in range(1, len(headers) + 1):
                    ws.cell(row=excel_row, column=col_idx).alignment = Alignment(vertical="center")

            wb.save(xlsx_path)
            print(f"[OUTPUT] {xlsx_path}")
        except Exception as e:
            print(f"[WARNING] Excel export failed: {e}")

        # ---- Dominant topic per paper (paper-normalized) Excel export ----
        try:
            # Save normalized distribution Excel one level above visualizations
            xlsx_path2 = out_path.parent.parent / "안과밖(1~59호) 주제 정규화 분포.xlsx"

            # If weight exists, use highest weight per paper; otherwise fallback to topic_id
            df_dom = df.copy()
            if "weight" in df_dom.columns:
                df_dom["weight"] = pd.to_numeric(df_dom["weight"], errors="coerce").fillna(0.0)
                idx = df_dom.sort_values("weight", ascending=False).groupby(id_col).head(1).index
                df_dom = df_dom.loc[idx].copy()
            else:
                df_dom = df_dom.drop_duplicates(subset=[id_col]).copy()

            # Ensure author column preserved in df_dom (merge back if lost during grouping)
            if "author" not in df_dom.columns or df_dom["author"].isna().all():
                try:
                    df_auth = df[[id_col, "author"]].drop_duplicates(subset=[id_col]).copy()
                    df_auth[id_col] = df_auth[id_col].astype(str)
                    df_dom[id_col] = df_dom[id_col].astype(str)
                    df_dom = df_dom.merge(df_auth, on=id_col, how="left")
                except Exception:
                    pass

            df_dom = df_dom.sort_values(["issue_no_num", id_col], ascending=[True, True])

            # Build normalized dominant-topic table
            paper_infos = []
            top_weights = []
            paper_ids_fmt: List[str] = []
            for _, r in df_dom.iterrows():
                info_txt = _paper_info(r)
                paper_infos.append(info_txt)

                # Zero-pad issue part in Paper id (e.g., i1_n002 → i01_n002)
                pid_raw = str(r.get(id_col, "") or "")
                m = re.match(r"^i(\d+)(.*)$", pid_raw)
                if m:
                    issue_num = int(m.group(1))
                    rest = m.group(2) or ""
                    padded_pid = f"i{issue_num:02d}{rest}"
                else:
                    padded_pid = pid_raw

                paper_ids_fmt.append(padded_pid)

                # dominant weight
                if "weight" in df_dom.columns:
                    try:
                        w = float(r.get("weight", 0.0))
                    except Exception:
                        w = 0.0
                else:
                    w = 1.0
                pct = round(w * 100.0, 1)
                top_weights.append(f"토픽 {int(r['topic_id'])}({pct}%)")

            # 2nd Topic formatting: topic name + percent
            second_topic_texts = []
            if "weight" in df.columns:
                df_sorted = df.copy()
                df_sorted["weight"] = pd.to_numeric(df_sorted["weight"], errors="coerce").fillna(0.0)
                for pid in df_dom[id_col].tolist():
                    sub = df_sorted[df_sorted[id_col] == pid].sort_values("weight", ascending=False)
                    if len(sub) > 1:
                        row2 = sub.iloc[1]
                        tid2 = int(row2["topic_id"])
                        w2 = float(row2["weight"])
                        pct2 = round(w2 * 100.0, 1)
                        second_topic_texts.append(f"토픽 {tid2}({pct2}%)")
                    else:
                        second_topic_texts.append("")
            else:
                second_topic_texts = [""] * len(df_dom)

            # 3rd Topic formatting: topic id + percent
            third_topic_texts = []
            if "weight" in df.columns:
                df_sorted = df.copy()
                df_sorted["weight"] = pd.to_numeric(df_sorted["weight"], errors="coerce").fillna(0.0)
                for pid in df_dom[id_col].tolist():
                    sub = df_sorted[df_sorted[id_col] == pid].sort_values("weight", ascending=False)
                    if len(sub) > 2:
                        row3 = sub.iloc[2]
                        tid3 = int(row3["topic_id"])
                        w3 = float(row3["weight"])
                        pct3 = round(w3 * 100.0, 1)
                        third_topic_texts.append(f"토픽 {tid3}({pct3}%)")
                    else:
                        third_topic_texts.append("")
            else:
                third_topic_texts = [""] * len(df_dom)

            # DataFrame construction: new headers and structure
            xdf2 = pd.DataFrame({
                "토픽": [ _topic_text(t) for t in df_dom["topic_id"].tolist() ],
                "논문명": df_dom.get("title", pd.Series([""] * len(df_dom))).fillna("").astype(str).tolist(),
                "저자": df_dom.get("author", pd.Series([""] * len(df_dom))).fillna("").astype(str).tolist(),
                "1순위 토픽(비중)": top_weights,
                "2순위 토픽(비중)": second_topic_texts,
                "3순위 토픽(비중)": third_topic_texts,
                "권호(년도)": paper_infos,
                "Paper id": paper_ids_fmt,
            })

            wb2 = Workbook()
            ws2 = wb2.active
            ws2.title = "Dominant Topic"

            headers2 = list(xdf2.columns)
            ws2.append(headers2)

            header_font2 = Font(bold=True)
            for col_idx, h in enumerate(headers2, start=1):
                cell = ws2.cell(row=1, column=col_idx, value=h)
                cell.font = header_font2
                cell.alignment = Alignment(horizontal="center", vertical="center")

            # Column widths
            widths2 = {
                "토픽": 28,
                "논문명": 60,
                "저자": 24,
                "1순위 토픽(비중)": 22,
                "2순위 토픽(비중)": 22,
                "권호(년도)": 18,
                "Paper id": 16,
            }
            for col_idx, h in enumerate(headers2, start=1):
                ws2.column_dimensions[get_column_letter(col_idx)].width = widths2.get(h, 20)

            ws2.freeze_panes = "A2"

            for i in range(len(xdf2)):
                row_vals = xdf2.iloc[i].tolist()
                ws2.append(row_vals)
                excel_row = i + 2

                try:
                    tid = int(df_dom.iloc[i]["topic_id"])
                except Exception:
                    tid = -1

                col_hex = color_for_topic_id(tid, topic_color_map) if tid >= 0 else "#999999"
                fill = PatternFill(fill_type="solid", fgColor=_hex_to_argb(col_hex))

                topic_cell = ws2.cell(row=excel_row, column=1)
                topic_cell.fill = fill

                # Font color based on brightness
                s = col_hex.lstrip('#')
                if len(s) == 6:
                    r, g, b = int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)
                    luminance = (0.299*r + 0.587*g + 0.114*b)
                    font_color = "FFFFFF" if luminance < 140 else "000000"
                else:
                    font_color = "000000"

                topic_cell.font = Font(bold=True, color=font_color)

                for col_idx in range(1, len(headers2) + 1):
                    ws2.cell(row=excel_row, column=col_idx).alignment = Alignment(vertical="center")

            wb2.save(xlsx_path2)
            print(f"[OUTPUT] {xlsx_path2}")
            # ---- (NEW) Dominant-topic Excel v2: add Top-3 spectrum bar in one cell ----
            try:
                from openpyxl.drawing.image import Image as XLImage
                try:
                    from PIL import Image as PILImage, ImageDraw
                    has_pillow = True
                except Exception:
                    PILImage = None
                    ImageDraw = None
                    has_pillow = False
                if not has_pillow:
                    print("[WARNING] Pillow(PIL) is not available. Top3 Spectrum bars will be empty. Install with: pip install pillow")

                xlsx_path3 = out_path.parent.parent / "안과밖(1~59호) 주제 정규화 분포_v2.xlsx"

                # Build top1/2/3 topic ids and percents per paper (requires weight)
                top1_tid, top1_pct = [], []
                top2_tid, top2_pct = [], []
                top3_tid, top3_pct = [], []

                if "weight" in df.columns:
                    df_w = df.copy()
                    df_w["weight"] = pd.to_numeric(df_w["weight"], errors="coerce").fillna(0.0)
                    # df_dom already has one row per paper id (dominant) in the same order as xdf2
                    pid_list = df_dom[id_col].tolist()

                    for pid in pid_list:
                        sub = df_w[df_w[id_col] == pid].sort_values(["weight", "topic_id"], ascending=[False, True])
                        # get top 3
                        tids = sub["topic_id"].astype(int).tolist()[:3]
                        ws_ = sub["weight"].astype(float).tolist()[:3]
                        # normalize within paper
                        tot = float(sum(ws_)) if ws_ else 0.0
                        if tot <= 0:
                            tids = []
                            ws_ = []
                            tot = 1.0
                        pct = [round(float(w) / tot * 100.0, 1) for w in ws_]

                        def _get(i):
                            if i < len(tids):
                                return int(tids[i]), float(pct[i])
                            return None, 0.0

                        t1, p1 = _get(0)
                        t2, p2 = _get(1)
                        t3, p3 = _get(2)
                        top1_tid.append(t1)
                        top1_pct.append(p1)
                        top2_tid.append(t2)
                        top2_pct.append(p2)
                        top3_tid.append(t3)
                        top3_pct.append(p3)
                else:
                    # Fallback: only top1 exists
                    for _ in range(len(xdf2)):
                        top1_tid.append(None)
                        top1_pct.append(0.0)
                        top2_tid.append(None)
                        top2_pct.append(0.0)
                        top3_tid.append(None)
                        top3_pct.append(0.0)

                # Build v2 table with requested column order and names
                xdf3 = pd.DataFrame({
                    "토픽": xdf2["토픽"].tolist(),
                    "논문명": xdf2["논문명"].tolist(),
                    "저자": xdf2["저자"].tolist(),
                    "권호(년도)": xdf2["권호(년도)"].tolist(),
                    "1순위": xdf2["1순위 토픽(비중)"].tolist(),
                    "2순위": xdf2["2순위 토픽(비중)"].tolist(),
                    "3순위": xdf2["3순위 토픽(비중)"].tolist(),
                    "Top3 Spectrum": [""] * len(xdf2),
                    "Paper id": xdf2["Paper id"].tolist(),
                })

                wb3 = Workbook()
                ws3 = wb3.active
                ws3.title = "Dominant Topic v2"

                headers3 = list(xdf3.columns)
                ws3.append(headers3)

                header_font3 = Font(bold=True)
                for col_idx, h in enumerate(headers3, start=1):
                    cell = ws3.cell(row=1, column=col_idx, value=h)
                    cell.font = header_font3
                    cell.alignment = Alignment(horizontal="center", vertical="center")

                # Column widths (add spectrum column)
                widths3 = {
                    "토픽": 28,
                    "논문명": 60,
                    "저자": 24,
                    "권호(년도)": 18,
                    "1순위": 20,
                    "2순위": 20,
                    "3순위": 20,
                    "Top3 Spectrum": 28,
                    "Paper id": 16,
                }
                for col_idx, h in enumerate(headers3, start=1):
                    ws3.column_dimensions[get_column_letter(col_idx)].width = widths3.get(h, 20)

                ws3.freeze_panes = "A2"

                # helper to parse "토픽 6(93.0%)" like strings
                def _parse_tid_pct(s: str) -> Tuple[Optional[int], float]:
                    try:
                        m = re.search(r"토픽\s*(\d+)\s*\(([-+]?\d+(?:\.\d+)?)%\)", str(s))
                        if not m:
                            return None, 0.0
                        return int(m.group(1)), float(m.group(2))
                    except Exception:
                        return None, 0.0

                # write rows + apply fills for top1/2/3 cells
                for i in range(len(xdf3)):
                    row_vals = xdf3.iloc[i].tolist()
                    ws3.append(row_vals)
                    excel_row = i + 2

                    # Row height to fit the spectrum image
                    ws3.row_dimensions[excel_row].height = 18

                    # Determine topic ids/pcts for this row
                    t1 = top1_tid[i] if i < len(top1_tid) else None
                    p1 = top1_pct[i] if i < len(top1_pct) else 0.0
                    t2 = top2_tid[i] if i < len(top2_tid) else None
                    p2 = top2_pct[i] if i < len(top2_pct) else 0.0
                    t3 = top3_tid[i] if i < len(top3_tid) else None
                    p3 = top3_pct[i] if i < len(top3_pct) else 0.0

                    # Columns: find by header name
                    col_idx_map = {h: idx+1 for idx, h in enumerate(headers3)}
                    c_topic = col_idx_map.get("토픽")
                    c1 = col_idx_map.get("1순위")
                    c2 = col_idx_map.get("2순위")
                    c3 = col_idx_map.get("3순위")
                    cs = col_idx_map.get("Top3 Spectrum")

                    def _hex_to_argb_local(hex_color: str) -> str:
                        s = (hex_color or "").strip()
                        if not s:
                            return "FF999999"
                        if s.startswith("#"):
                            s = s[1:]
                        if len(s) == 6:
                            return "FF" + s.upper()
                        if len(s) == 8:
                            return s.upper()
                        return "FF999999"

                    def _fill_cell(col_i: Optional[int], tid: Optional[int]):
                        if not col_i or tid is None:
                            return
                        col_hex = color_for_topic_id(int(tid), topic_color_map)
                        ws3.cell(row=excel_row, column=col_i).fill = PatternFill(fill_type="solid", fgColor=_hex_to_argb_local(col_hex))
                        # font color by brightness
                        s = col_hex.lstrip('#')
                        if len(s) == 6:
                            r_, g_, b_ = int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)
                            luminance = (0.299*r_ + 0.587*g_ + 0.114*b_)
                            fc = "FFFFFF" if luminance < 140 else "000000"
                        else:
                            fc = "000000"
                        ws3.cell(row=excel_row, column=col_i).font = Font(bold=True, color=fc)

                    # Fill the "토픽" column with the dominant topic color (like v1)
                    if c_topic:
                        try:
                            tid_dom = int(df_dom.iloc[i]["topic_id"])
                        except Exception:
                            tid_dom = None
                        if tid_dom is not None and tid_dom >= 0:
                            col_hex_dom = color_for_topic_id(int(tid_dom), topic_color_map)
                            ws3.cell(row=excel_row, column=c_topic).fill = PatternFill(fill_type="solid", fgColor=_hex_to_argb_local(col_hex_dom))
                            # font color by brightness
                            sdom = col_hex_dom.lstrip('#')
                            if len(sdom) == 6:
                                r_, g_, b_ = int(sdom[0:2], 16), int(sdom[2:4], 16), int(sdom[4:6], 16)
                                luminance = (0.299*r_ + 0.587*g_ + 0.114*b_)
                                fc = "FFFFFF" if luminance < 140 else "000000"
                            else:
                                fc = "000000"
                            ws3.cell(row=excel_row, column=c_topic).font = Font(bold=True, color=fc)

                    _fill_cell(c1, t1)
                    _fill_cell(c2, t2)
                    _fill_cell(c3, t3)

                    # If Pillow is missing, write a visible placeholder so the empty cell is explained
                    if cs and (not has_pillow):
                        ws3.cell(row=excel_row, column=cs).value = "(install pillow)"
                        ws3.cell(row=excel_row, column=cs).alignment = Alignment(horizontal="center", vertical="center")

                    # Build a small stacked spectrum bar image for Top3 (Pillow available only)
                    if cs and has_pillow and (t1 is not None) and (p1 > 0):
                        # If percentages do not sum to 100 due to rounding, we normalize
                        weights = [(t1, p1), (t2, p2), (t3, p3)]
                        weights = [(tid, float(pp)) for tid, pp in weights if (tid is not None and pp > 0)]
                        ssum = sum(pp for _, pp in weights)
                        if ssum <= 0:
                            continue
                        weights = [(tid, pp/ssum) for tid, pp in weights]

                        # image file path
                        tmp_dir = out_path.parent.parent / ".tmp_topic_spectrum"
                        tmp_dir.mkdir(parents=True, exist_ok=True)
                        img_path = tmp_dir / f"spec_{i+1:06d}.png"

                        # Draw compact stacked bar via Pillow (no matplotlib dependency)
                        width_px, height_px = 280, 18
                        img_pil = PILImage.new("RGB", (width_px, height_px), "#FFFFFF")
                        draw = ImageDraw.Draw(img_pil)

                        left_px = 0
                        for idx_w, (tid, frac) in enumerate(weights):
                            col = color_for_topic_id(int(tid), topic_color_map)
                            # keep the last segment to the right edge to avoid rounding gaps
                            if idx_w == len(weights) - 1:
                                right_px = width_px
                            else:
                                right_px = left_px + int(round(width_px * float(frac)))
                            right_px = max(left_px, min(width_px, right_px))
                            if right_px > left_px:
                                draw.rectangle([left_px, 0, right_px - 1, height_px - 1], fill=col)
                            left_px = right_px

                        # thin border
                        draw.rectangle([0, 0, width_px - 1, height_px - 1], outline="#999999", width=1)
                        img_pil.save(img_path)

                        img = XLImage(str(img_path))
                        # anchor to spectrum column
                        cell_addr = ws3.cell(row=excel_row, column=cs).coordinate
                        img.anchor = cell_addr
                        ws3.add_image(img)

                wb3.save(xlsx_path3)
                print(f"[OUTPUT] {xlsx_path3}")

                # ---- (NEW) Dominant-topic Excel v3: compact columns, remove rank cols, topic name without number ----
                try:
                    xlsx_path4 = out_path.parent.parent / "안과밖(1~59호) 주제 정규화 분포_v3.xlsx"

                    def _strip_topic_number(topic_text: str) -> str:
                        s = str(topic_text or "").strip()
                        # patterns like "6 동물·인공지능·인류세" -> "동물·인공지능·인류세"
                        m = re.match(r"^\s*\d+\s+(.*)$", s)
                        if m:
                            return (m.group(1) or "").strip()
                        return s

                    def _swap_issue_year_format(s: str) -> str:
                        # convert "01호(1996)" -> "1996(01호)"
                        txt = str(s or "").strip()
                        m = re.match(r"^(\d{2})호\((\d{4})\)$", txt)
                        if m:
                            issue = m.group(1)
                            year = m.group(2)
                            return f"{year}({issue}호)"
                        return txt

                    xdf4 = pd.DataFrame({
                        "토픽": [ _strip_topic_number(x) for x in xdf3["토픽"].tolist() ],
                        "논문명": xdf3["논문명"].tolist(),
                        "저자": xdf3["저자"].tolist(),
                        "출판년도(권호)": [ _swap_issue_year_format(x) for x in xdf3["권호(년도)"].tolist() ],
                        "Top3 Spectrum": [""] * len(xdf3),
                        "Paper id": xdf3["Paper id"].tolist(),
                    })

                    wb4 = Workbook()
                    ws4 = wb4.active
                    ws4.title = "Dominant Topic v3"

                    headers4 = list(xdf4.columns)
                    ws4.append(headers4)

                    header_font4 = Font(bold=True)
                    for col_idx, h in enumerate(headers4, start=1):
                        cell = ws4.cell(row=1, column=col_idx, value=h)
                        cell.font = header_font4
                        cell.alignment = Alignment(horizontal="center", vertical="center")

                    widths4 = {
                        "토픽": 30,
                        "논문명": 70,
                        "저자": 24,
                        "출판년도(권호)": 18,
                        "Top3 Spectrum": 30,
                        "Paper id": 16,
                    }
                    for col_idx, h in enumerate(headers4, start=1):
                        ws4.column_dimensions[get_column_letter(col_idx)].width = widths4.get(h, 20)

                    ws4.freeze_panes = "A2"

                    # Write rows + apply dominant topic color on '토픽' + embed spectrum bar
                    col_idx_map4 = {h: idx+1 for idx, h in enumerate(headers4)}
                    c_topic4 = col_idx_map4.get("토픽")
                    cs4 = col_idx_map4.get("Top3 Spectrum")

                    for i in range(len(xdf4)):
                        ws4.append(xdf4.iloc[i].tolist())
                        excel_row = i + 2
                        ws4.row_dimensions[excel_row].height = 18

                        # dominant topic color fill on '토픽'
                        if c_topic4:
                            try:
                                tid_dom = int(df_dom.iloc[i]["topic_id"])
                            except Exception:
                                tid_dom = None
                            if tid_dom is not None and tid_dom >= 0:
                                col_hex_dom = color_for_topic_id(int(tid_dom), topic_color_map)
                                ws4.cell(row=excel_row, column=c_topic4).fill = PatternFill(fill_type="solid", fgColor=_hex_to_argb_local(col_hex_dom))
                                sdom = col_hex_dom.lstrip('#')
                                if len(sdom) == 6:
                                    r_, g_, b_ = int(sdom[0:2], 16), int(sdom[2:4], 16), int(sdom[4:6], 16)
                                    luminance = (0.299*r_ + 0.587*g_ + 0.114*b_)
                                    fc = "FFFFFF" if luminance < 140 else "000000"
                                else:
                                    fc = "000000"
                                ws4.cell(row=excel_row, column=c_topic4).font = Font(bold=True, color=fc)

                        # If Pillow missing, placeholder
                        if cs4 and (not has_pillow):
                            ws4.cell(row=excel_row, column=cs4).value = "(install pillow)"
                            ws4.cell(row=excel_row, column=cs4).alignment = Alignment(horizontal="center", vertical="center")

                        # Spectrum image
                        t1 = top1_tid[i] if i < len(top1_tid) else None
                        p1 = top1_pct[i] if i < len(top1_pct) else 0.0
                        t2 = top2_tid[i] if i < len(top2_tid) else None
                        p2 = top2_pct[i] if i < len(top2_pct) else 0.0
                        t3 = top3_tid[i] if i < len(top3_tid) else None
                        p3 = top3_pct[i] if i < len(top3_pct) else 0.0

                        if cs4 and has_pillow and (t1 is not None) and (p1 > 0):
                            weights = [(t1, p1), (t2, p2), (t3, p3)]
                            weights = [(tid, float(pp)) for tid, pp in weights if (tid is not None and pp > 0)]
                            ssum = sum(pp for _, pp in weights)
                            if ssum <= 0:
                                continue
                            weights = [(tid, pp/ssum) for tid, pp in weights]

                            tmp_dir = out_path.parent.parent / ".tmp_topic_spectrum"
                            tmp_dir.mkdir(parents=True, exist_ok=True)
                            img_path = tmp_dir / f"spec_v3_{i+1:06d}.png"

                            width_px, height_px = 280, 18
                            img_pil = PILImage.new("RGB", (width_px, height_px), "#FFFFFF")
                            draw = ImageDraw.Draw(img_pil)

                            left_px = 0
                            for idx_w, (tid, frac) in enumerate(weights):
                                col = color_for_topic_id(int(tid), topic_color_map)
                                if idx_w == len(weights) - 1:
                                    right_px = width_px
                                else:
                                    right_px = left_px + int(round(width_px * float(frac)))
                                right_px = max(left_px, min(width_px, right_px))
                                if right_px > left_px:
                                    draw.rectangle([left_px, 0, right_px - 1, height_px - 1], fill=col)
                                left_px = right_px

                            draw.rectangle([0, 0, width_px - 1, height_px - 1], outline="#999999", width=1)
                            img_pil.save(img_path)

                            img = XLImage(str(img_path))
                            cell_addr = ws4.cell(row=excel_row, column=cs4).coordinate
                            img.anchor = cell_addr
                            ws4.add_image(img)

                    wb4.save(xlsx_path4)
                    print(f"[OUTPUT] {xlsx_path4}")
                except Exception as e:
                    print(f"[WARNING] Dominant-topic Excel v3 export failed: {e}")
            except Exception as e:
                print(f"[WARNING] Dominant-topic Excel v2 export failed: {e}")
        except Exception as e:
            print(f"[WARNING] Dominant-topic Excel export failed: {e}")

    csv_path = out_path.parent / "paper_topic_assignment(chunk version).csv"
    out_df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"[OUTPUT] {csv_path}")


# -----------------------------------------------------------------------------
# Visualization builders (HTML)
# -----------------------------------------------------------------------------


# === Additional helpers for advanced visualizations ===

# -----------------------------------------------------------------------------
# Prevalence color scale tuning (for lifecycle spectrum)
# -----------------------------------------------------------------------------
# Values are often concentrated below ~0.3; cap upper bound to improve contrast.
PREVALENCE_COLOR_ZMIN: float = 0.0
PREVALENCE_COLOR_ZMAX: float = 0.4  # purple from ~0.4+
PREVALENCE_COLOR_ZMAX_QUANTILE: float = 0.0  # 0.0 disables quantile mode

def _prevalence_zmax_from_values(z_values: np.ndarray) -> float:
    z = np.asarray(z_values, dtype=float)
    z = z[np.isfinite(z)]
    if z.size == 0:
        return float(PREVALENCE_COLOR_ZMAX or 1.0)
    if PREVALENCE_COLOR_ZMAX_QUANTILE and PREVALENCE_COLOR_ZMAX_QUANTILE > 0:
        q = float(np.quantile(z, PREVALENCE_COLOR_ZMAX_QUANTILE))
        return max(0.05, q)
    if PREVALENCE_COLOR_ZMAX is None:
        return float(np.max(z))
    return float(PREVALENCE_COLOR_ZMAX)

def _topic_year_matrix_counts(papers_df: pd.DataFrame, top_topics: int = 30) -> Tuple[pd.DataFrame, List[int], List[int]]:
    """Return year x topic count matrix for top topics."""
    df = papers_df.copy()
    df = ensure_year_column(df)
    if df["year"].isna().all() or "topic_id" not in df.columns:
        return pd.DataFrame(), [], []

    df = df.dropna(subset=["year", "topic_id"]).copy()
    df["year"] = df["year"].astype(int)
    df["topic_id"] = pd.to_numeric(df["topic_id"], errors="coerce").astype(int)
    df = df[df["topic_id"] >= 0]
    if df.empty:
        return pd.DataFrame(), [], []

    # top topics by mass (weight-sum if exists)
    if _has_weight(df):
        top_ids = (
            df.groupby("topic_id")["weight"].sum()
              .sort_values(ascending=False)
              .head(int(top_topics)).index.tolist()
        )
    else:
        top_ids = df["topic_id"].value_counts().head(int(top_topics)).index.tolist()

    df = df[df["topic_id"].isin(top_ids)].copy()

    if _has_weight(df):
        mat = df.pivot_table(index="year", columns="topic_id", values="weight",
                             aggfunc="sum", fill_value=0.0).sort_index()
    else:
        mat = pd.crosstab(df["year"], df["topic_id"]).sort_index()

    for tid in top_ids:
        if tid not in mat.columns:
            mat[tid] = 0
    mat = mat[top_ids]

    years = [int(y) for y in mat.index.tolist()]
    topics = [int(t) for t in mat.columns.tolist()]
    return mat, years, topics


def _topic_name_labels(topics: List[int], topic_summary: pd.DataFrame, max_len: int = 26) -> List[str]:
    topic_name_map = _topic_name_map(topic_summary)

    labels = []
    for t in topics:
        nm = topic_name_map.get(int(t), "")
        nm = nm.strip() if isinstance(nm, str) else ""
        if nm and len(nm) > max_len:
            nm = nm[:max_len] + "…"
        labels.append(f"{int(t)}_{nm}" if nm else str(int(t)))
    return labels


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _js_divergence(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> float:
    """Jensen–Shannon divergence (base e). Smaller = more stable."""
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    p = p / (p.sum() + eps)
    q = q / (q.sum() + eps)
    p = np.clip(p, eps, 1.0)
    q = np.clip(q, eps, 1.0)
    m = 0.5 * (p + q)

    def _kl(x, y):
        return float(np.sum(x * np.log(x / y)))

    return 0.5 * _kl(p, m) + 0.5 * _kl(q, m)
def create_topic_table(topic_summary: pd.DataFrame, out_path: Path, top_n: int = 200) -> None:
    """토픽 요약 테이블(HTML)."""
    if topic_summary.empty:
        return
    df = topic_summary.copy()
    # Outlier(-1) 제외
    if "Topic" in df.columns:
        df = df[df["Topic"] >= 0].copy()
    if "Count" in df.columns:
        df = df.sort_values("Count", ascending=False)
    df = df.head(int(top_n))

    rep_col = pick_rep_titles_col(df)
    name_col = pick_name_col(df)

    cols = []
    for c in ("Topic", "Count", name_col, "Keywords", "Keywords_Raw"):
        if c in df.columns and c not in cols:
            cols.append(c)
    if rep_col and rep_col in df.columns:
        cols.append(rep_col)

    html = df[cols].to_html(index=False, escape=False)
    out_path.write_text(
        "\n".join([
            "<!doctype html>",
            "<html lang='ko'><head><meta charset='utf-8'>",
            "<title>Topic Table</title>",
            "<style>body{font-family:Arial, sans-serif;} table{border-collapse:collapse;width:100%;} th,td{border:1px solid #ddd;padding:6px;} th{background:#f3f3f3;position:sticky;top:0;}</style>",
            "</head><body>",
            "<h2>Topic Summary Table</h2>",
            html,
            "</body></html>",
        ]),
        encoding="utf-8",
    )
    print(f"[OUTPUT] {out_path}")


def create_keywords_barchart(topic_summary: pd.DataFrame, out_path: Path, top_n_topics: int = 20, top_k_keywords: int = 7) -> None:
    if not HAS_PLOTLY:
        print("[SKIP] plotly가 없어 시각화를 생성할 수 없습니다.")
        return
    if topic_summary.empty or "Topic" not in topic_summary.columns:
        print("[SKIP] topic_summary가 비어있거나 Topic 컬럼이 없습니다.")
        return

    df = topic_summary.copy()
    df = df[df["Topic"] >= 0].copy()
    if "Count" in df.columns:
        df = df.sort_values("Count", ascending=False)
    df = df.head(int(top_n_topics))

    if df.empty or "Keywords" not in df.columns:
        print("[SKIP] 표시할 토픽/키워드가 없습니다.")
        return

    name_col = pick_name_col(df)

    # Use consistent topic color palette
    topic_color_map = _topic_color_map(topic_summary)

    df["kw_list"] = df["Keywords"].apply(split_keywords)

    n_topics = len(df)
    n_cols = 4
    n_rows = (n_topics + n_cols - 1) // n_cols

    subplot_titles = []
    for _, row in df.iterrows():
        tid = row.get("Topic")
        nm = str(row.get(name_col, f"Topic {tid}") or f"Topic {tid}")
        nm_short = nm if len(nm) <= 38 else (nm[:38] + "…")
        subplot_titles.append(f"Topic {tid}: {nm_short}")

    fig = make_subplots(
        rows=n_rows,
        cols=n_cols,
        subplot_titles=subplot_titles,
        vertical_spacing=0.10,
        horizontal_spacing=0.06,
    )

    for i, (_, row) in enumerate(df.iterrows()):
        r = i // n_cols + 1
        c = i % n_cols + 1
        kws = row["kw_list"] if isinstance(row["kw_list"], list) else []
        kws = kws[:int(top_k_keywords)]
        if not kws:
            continue
        # 순위 기반 가중치(단순)
        vals = list(range(len(kws), 0, -1))

        tid = int(row.get("Topic"))
        bar_color = color_for_topic_id(tid, topic_color_map)

        fig.add_trace(
            go.Bar(
                y=list(reversed(kws)),
                x=list(reversed(vals)),
                orientation="h",
                marker=dict(color=bar_color),
                showlegend=False,
            ),
            row=r,
            col=c,
        )

    fig.update_layout(
        title="토픽별 대표 키워드",
        height=max(500, n_rows * 260),
        width=1400,
        font=dict(size=10),
    )
    fig.write_html(str(out_path))
    print(f"[OUTPUT] {out_path}")


def create_topic_size_chart(topic_summary: pd.DataFrame, out_path: Path, top_n: int = 30) -> None:
    if not HAS_PLOTLY:
        print("[SKIP] plotly가 없어 시각화를 생성할 수 없습니다.")
        return
    if topic_summary.empty or "Topic" not in topic_summary.columns or "Count" not in topic_summary.columns:
        print("[SKIP] topic_summary에 Topic/Count 컬럼이 없습니다.")
        return

    df = topic_summary.copy()
    df = df[df["Topic"] >= 0].copy()
    df = df.sort_values("Count", ascending=False).head(int(top_n))

    name_col = pick_name_col(df)
    rep_col = pick_rep_titles_col(df)

    hover = [name_col, "Keywords"]
    if rep_col:
        hover.append(rep_col)

    topic_color_map = _topic_color_map(topic_summary)
    df = df.copy()
    df["topic_label"] = df["Topic"].astype(int).map(lambda t: f"Topic {int(t)}")
    bar_color_map = {
        str(lbl): color_for_topic_id(int(tid), topic_color_map)
        for lbl, tid in zip(df["topic_label"].tolist(), df["Topic"].astype(int).tolist())
    }

    fig = px.bar(
        df,
        x="Topic",
        y="Count",
        color="topic_label",
        color_discrete_map=bar_color_map,
        hover_data=hover,
        title="토픽별 문서 수 분포",
    )
    fig.update_layout(height=520, width=1200, xaxis_title="토픽 ID", yaxis_title="문서 수")
    fig.write_html(str(out_path))
    print(f"[OUTPUT] {out_path}")


def create_topic_size_chart_02a(papers_df: pd.DataFrame, topic_summary: pd.DataFrame, out_path: Path, top_n: int = 30) -> None:
    """viz_02_a: 토픽별 논문 수 분포 (1순위 토픽 기준, bar top=정확한 논문 수)."""
    if not HAS_PLOTLY:
        print("[SKIP] plotly가 없어 시각화를 생성할 수 없습니다.")
        return
    if papers_df is None or papers_df.empty or "topic_id" not in papers_df.columns:
        print("[SKIP] papers_df가 비어있거나 topic_id가 없어 viz_02_a를 생성하지 않습니다.")
        return

    df_src = papers_df.copy()
    id_col = pick_id_column(df_src)
    if id_col == "__rowid__":
        df_src[id_col] = [f"row_{i}" for i in range(len(df_src))]

    df_src["topic_id"] = pd.to_numeric(df_src["topic_id"], errors="coerce")
    df_src = df_src.dropna(subset=[id_col, "topic_id"]).copy()
    df_src["topic_id"] = df_src["topic_id"].astype(int)
    df_src = df_src[df_src["topic_id"] >= 0].copy()
    if df_src.empty:
        print("[SKIP] 표시할 토픽이 없습니다.")
        return

    # 1순위 토픽 집계: weight가 있으면 paper별 최대 weight 토픽, 없으면 최초 topic_id
    if "weight" in df_src.columns:
        df_src["weight"] = pd.to_numeric(df_src["weight"], errors="coerce").fillna(0.0)
        df_rank1 = (
            df_src.sort_values([id_col, "weight", "topic_id"], ascending=[True, False, True])
                  .groupby(id_col, as_index=False)
                  .head(1)
        )
    else:
        df_rank1 = (
            df_src.sort_values([id_col, "topic_id"], ascending=[True, True])
                  .drop_duplicates(subset=[id_col], keep="first")
        )

    cnt = df_rank1["topic_id"].value_counts().rename_axis("Topic").reset_index(name="Count")
    cnt = cnt.sort_values("Count", ascending=False).head(int(top_n)).copy()
    cnt["Count"] = cnt["Count"].astype(int)
    if cnt.empty:
        print("[SKIP] 1순위 토픽 집계 결과가 없어 viz_02_a를 생성하지 않습니다.")
        return

    topic_name_map = _topic_name_map(topic_summary)
    topic_color_map = _topic_color_map(topic_summary)

    cnt["topic_name"] = cnt["Topic"].astype(int).map(
        lambda t: str(topic_name_map.get(int(t), f"Topic {int(t)}"))
    )

    ordered_names = cnt["topic_name"].tolist()  # Count desc (=분포율 순)
    color_map = {
        str(row["topic_name"]): color_for_topic_id(int(row["Topic"]), topic_color_map)
        for _, row in cnt.iterrows()
    }

    fig = px.bar(
        cnt,
        x="topic_name",
        y="Count",
        text="Count",
        color="topic_name",
        color_discrete_map=color_map,
        category_orders={"topic_name": ordered_names},
        title="토픽별 논문 수 분포",
    )
    fig.update_traces(
        texttemplate="%{y:,.0f}",
        textposition="outside",
        cliponaxis=False,
        hovertemplate="토픽=%{x}<br>논문 수=%{y}<extra></extra>",
    )
    fig.update_layout(
        height=620,
        width=1400,
        xaxis_title=None,
        yaxis_title="논문 수",
        legend_title="토픽(분포율 순)",
        legend=dict(traceorder="normal"),
    )
    fig.update_xaxes(tickangle=-28)
    fig.write_html(str(out_path))
    print(f"[OUTPUT] {out_path}")


def create_topic_size_chart_02b_chunks(docs_df: pd.DataFrame, topic_summary: pd.DataFrame, out_path: Path, top_n: int = 30) -> None:
    """viz_02_b: 토픽별 청크 수 분포 (청크 기준, bar top=정확한 청크 수)."""
    if not HAS_PLOTLY:
        print("[SKIP] plotly가 없어 시각화를 생성할 수 없습니다.")
        return
    if docs_df is None or docs_df.empty or "topic_id" not in docs_df.columns:
        print("[SKIP] docs_df가 비어있거나 topic_id가 없어 viz_02_b를 생성하지 않습니다.")
        return

    df = docs_df.copy()
    df["topic_id"] = pd.to_numeric(df["topic_id"], errors="coerce")
    df = df.dropna(subset=["topic_id"]).copy()
    df["topic_id"] = df["topic_id"].astype(int)
    df = df[df["topic_id"] >= 0].copy()
    if df.empty:
        print("[SKIP] 유효한 topic_id 데이터가 없어 viz_02_b를 생성하지 않습니다.")
        return

    cnt = df["topic_id"].value_counts().rename_axis("Topic").reset_index(name="Count")
    cnt = cnt.sort_values("Count", ascending=False).head(int(top_n)).copy()
    cnt["Count"] = cnt["Count"].astype(int)

    topic_name_map = _topic_name_map(topic_summary)
    topic_color_map = _topic_color_map(topic_summary, df)

    cnt["topic_name"] = cnt["Topic"].astype(int).map(
        lambda t: str(topic_name_map.get(int(t), f"Topic {int(t)}"))
    )

    ordered_names = cnt["topic_name"].tolist()  # Count desc
    color_map = {
        str(row["topic_name"]): color_for_topic_id(int(row["Topic"]), topic_color_map)
        for _, row in cnt.iterrows()
    }

    fig = px.bar(
        cnt,
        x="topic_name",
        y="Count",
        text="Count",
        color="topic_name",
        color_discrete_map=color_map,
        category_orders={"topic_name": ordered_names},
        title="토픽별 청크 수 분포",
    )
    fig.update_traces(
        texttemplate="%{y:,.0f}",
        textposition="outside",
        cliponaxis=False,
        hovertemplate="토픽=%{x}<br>청크 수=%{y}<extra></extra>",
    )
    fig.update_layout(
        height=620,
        width=1400,
        xaxis_title=None,
        yaxis_title="청크 수",
        legend_title="토픽(청크 수 순)",
        legend=dict(traceorder="normal"),
    )
    fig.update_xaxes(tickangle=-28)
    fig.write_html(str(out_path))
    print(f"[OUTPUT] {out_path}")


def create_topics_over_time(papers_df: pd.DataFrame, topic_summary: pd.DataFrame, out_path: Path, top_topics: int = 10) -> None:
    if not HAS_PLOTLY:
        return
    if papers_df.empty or "topic_id" not in papers_df.columns:
        return

    df = papers_df.copy()
    df = ensure_year_column(df)
    if df["year"].isna().all():
        print("[SKIP] year 정보를 찾지 못해 Topics over Time 시각화를 생략합니다.")
        return

    df = df.dropna(subset=["year", "topic_id"]).copy()
    df["year"] = df["year"].astype(int)
    df["topic_id"] = pd.to_numeric(df["topic_id"], errors="coerce").astype(int)
    df = df[df["topic_id"] >= 0]

    if df.empty:
        print("[SKIP] 유효한 (year, topic_id) 데이터가 없습니다.")
        return

    # Choose top topics by mass (weight-sum if available)
    if _has_weight(df):
        top_ids = (
            df.groupby("topic_id")["weight"].sum()
              .sort_values(ascending=False)
              .head(int(top_topics)).index.tolist()
        )
    else:
        top_ids = df["topic_id"].value_counts().head(int(top_topics)).index.tolist()

    dff = df[df["topic_id"].isin(top_ids)].copy()

    # year-topic aggregation: weight-sum if available
    time_topic = _count_or_weight(dff, ["year", "topic_id"])

    # label map
    topic_name_map = _topic_name_map(topic_summary)
    topic_color_map = _topic_color_map(topic_summary, papers_df)
    time_topic["topic_name"] = time_topic["topic_id"].map(lambda x: topic_name_map.get(x, f"Topic {x}"))

    line_color_map: Dict[str, str] = {}
    for tid in top_ids:
        nm = topic_name_map.get(int(tid), f"Topic {int(tid)}")
        line_color_map[str(nm)] = color_for_topic_id(int(tid), topic_color_map)

    fig = px.line(
        time_topic,
        x="year",
        y="count",
        color="topic_name",
        color_discrete_map=line_color_map,
        markers=True,
        title=f"연도별 토픽 분포 변화 (상위 {top_topics}개 토픽)",
    )
    fig.update_layout(height=620, width=1200, xaxis_title="연도", yaxis_title="논문 수", legend_title="토픽")
    fig.write_html(str(out_path))
    print(f"[OUTPUT] {out_path}")

    # CSV export
    csv_path = out_path.with_suffix(".csv")
    time_topic.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"[OUTPUT] {csv_path}")


# === Additional visualizations for screenshots ===

def create_topic_prevalence_heatmap_log1p(papers_df: pd.DataFrame, topic_summary: pd.DataFrame, out_path: Path, top_topics: int = 20) -> None:
    """(2) Topic Prevalence Over Time heatmap (Top N), color=log1p(prevalence).

    Screenshot style: Topic Prevalence Over Time (Top 30), colorbar=log1p(Prevalence)
    Here prevalence is the within-year proportion (0..1).
    """
    if not HAS_PLOTLY:
        return

    mat, years, topics = _topic_year_matrix_counts(papers_df, top_topics=top_topics)
    if mat.empty:
        print("[SKIP] year/topic 데이터가 없어 Topic Prevalence heatmap을 생략합니다.")
        return

    # Y축 토픽을 Count(전체 건수) 기준 내림차순으로 고정 정렬
    topic_totals = mat.sum(axis=0).sort_values(ascending=False)
    ordered_topics = [int(t) for t in topic_totals.index.tolist()]
    mat = mat[ordered_topics]
    topics = ordered_topics

    counts = mat.values.astype(float)
    year_totals = counts.sum(axis=1, keepdims=True)
    year_totals[year_totals == 0] = 1.0
    prevalence = counts / year_totals  # 0..1
    z = np.log1p(prevalence)

    y_labels = [str(int(y)) for y in years]
    x_labels = _topic_name_labels(topics, topic_summary, max_len=22)

    fig = go.Figure(data=go.Heatmap(
        z=z.T,
        x=[str(int(y)) for y in years],
        y=x_labels,
        colorscale="Viridis",
        colorbar=dict(title="log1p(Prevalence)"),
        hovertemplate="Topic=%{y}<br>Year=%{x}<br>log1p(prev)=%{z:.4f}<extra></extra>",
    ))
    fig.update_layout(
        title=f"Topic Prevalence Over Time (Top {int(top_topics)})",
        height=900,
        width=1400,
        xaxis_title="Year",
        yaxis_title="Topic",
    )
    fig.write_html(str(out_path))
    print(f"[OUTPUT] {out_path}")


def create_corner_to_topic_flow_sankey(papers_df: pd.DataFrame, topic_summary: pd.DataFrame, out_path: Path, top_topics: int = 30, top_corners: int = 25, min_edge: int = 2) -> None:
    """(6) Corner → Topic Flow (Aggregated) Sankey.

    Screenshot style: left=corner nodes, right=topic nodes, thickness=count.
    """
    if not HAS_PLOTLY:
        return
    if papers_df.empty or "topic_id" not in papers_df.columns:
        return
    if "corner_tag_norm" not in papers_df.columns:
        print("[SKIP] corner_tag_norm이 없어 Corner→Topic Flow를 생략합니다.")
        return

    df = papers_df.dropna(subset=["topic_id", "corner_tag_norm"]).copy()
    df["topic_id"] = pd.to_numeric(df["topic_id"], errors="coerce").astype(int)
    df = df[df["topic_id"] >= 0]
    if df.empty:
        print("[SKIP] Corner→Topic Flow 데이터가 없습니다.")
        return

    top_topic_ids = _top_values_by_count_or_weight(df, "topic_id", int(top_topics))
    top_corner_ids = _top_values_by_count_or_weight(df, "corner_tag_norm", int(top_corners))

    dff = df[df["topic_id"].isin(top_topic_ids) & df["corner_tag_norm"].isin(top_corner_ids)].copy()
    edge_df = _count_or_weight(dff, ["corner_tag_norm", "topic_id"])
    edge_df = edge_df[edge_df["count"] >= int(min_edge)].copy()
    if edge_df.empty:
        print("[SKIP] Corner→Topic Flow에서 min_edge 조건을 만족하는 엣지가 없습니다.")
        return

    # Node labels
    corner_labels = [str(c) for c in top_corner_ids]
    topic_labels = _topic_name_labels([int(t) for t in top_topic_ids], topic_summary, max_len=28)

    # Build index map
    node_labels = corner_labels + topic_labels
    idx_corner = {c: i for i, c in enumerate(corner_labels)}
    idx_topic = {int(t): len(corner_labels) + j for j, t in enumerate(top_topic_ids)}

    sources = []
    targets = []
    values = []
    for _, r in edge_df.iterrows():
        c = str(r["corner_tag_norm"])
        t = int(r["topic_id"])
        if c not in idx_corner or t not in idx_topic:
            continue
        sources.append(idx_corner[c])
        targets.append(idx_topic[t])
        values.append(float(r["count"]))

    topic_colors = _topic_color_map(topic_summary, papers_df)

    # Node colors: corners=orange, topics=topic palette
    corner_color = "#f39c12"  # orange

    node_colors = []
    for i in range(len(node_labels)):
        if i < len(corner_labels):
            node_colors.append(corner_color)
        else:
            topic_idx = i - len(corner_labels)
            topic_id = int(top_topic_ids[topic_idx])
            node_colors.append(color_for_topic_id(topic_id, topic_colors))

    fig = go.Figure(data=[go.Sankey(
        arrangement="snap",
        node=dict(
            pad=12,
            thickness=14,
            line=dict(color="rgba(0,0,0,0.25)", width=0.5),
            label=node_labels,
            color=node_colors,
        ),
        link=dict(
            source=sources,
            target=targets,
            value=values,
            color="rgba(120,120,120,0.35)",  # neutral gray links
        )
    )])

    fig.update_layout(
        title=f"Corner → Topic Flow (Aggregated)",
        height=900,
        width=1400,
        font=dict(size=11),
    )
    fig.write_html(str(out_path))
    print(f"[OUTPUT] {out_path}")


# (9_b) IssueRole → Topic Flow (Aggregated) Sankey
def create_role_to_topic_flow_sankey(papers_df: pd.DataFrame, topic_summary: pd.DataFrame, out_path: Path, top_topics: int = 30, top_roles: int = 12, min_edge: int = 2) -> None:
    """(9_b) IssueRole → Topic Flow (Aggregated) Sankey.

    Left nodes: issue_role (e.g., ARTICLE/TREND/REVIEW ...)
    Right nodes: topics
    Edge thickness: paper count
    """
    if not HAS_PLOTLY:
        return
    if papers_df.empty or "topic_id" not in papers_df.columns:
        return
    if "issue_role" not in papers_df.columns:
        print("[SKIP] issue_role이 없어 IssueRole→Topic Flow를 생략합니다.")
        return

    df = papers_df.dropna(subset=["topic_id", "issue_role"]).copy()
    df["topic_id"] = pd.to_numeric(df["topic_id"], errors="coerce").astype(int)
    df = df[df["topic_id"] >= 0]
    if df.empty:
        print("[SKIP] IssueRole→Topic Flow 데이터가 없습니다.")
        return

    top_topic_ids = _top_values_by_count_or_weight(df, "topic_id", int(top_topics))
    top_role_ids = _top_values_by_count_or_weight(df, "issue_role", int(top_roles))

    dff = df[df["topic_id"].isin(top_topic_ids) & df["issue_role"].isin(top_role_ids)].copy()
    edge_df = _count_or_weight(dff, ["issue_role", "topic_id"])
    edge_df = edge_df[edge_df["count"] >= int(min_edge)].copy()
    if edge_df.empty:
        print("[SKIP] IssueRole→Topic Flow에서 min_edge 조건을 만족하는 엣지가 없습니다.")
        return

    # Node labels
    role_labels = [str(r) for r in top_role_ids]
    topic_labels = _topic_name_labels([int(t) for t in top_topic_ids], topic_summary, max_len=28)

    node_labels = role_labels + topic_labels
    idx_role = {r: i for i, r in enumerate(role_labels)}
    idx_topic = {int(t): len(role_labels) + j for j, t in enumerate(top_topic_ids)}

    sources, targets, values = [], [], []
    for _, r in edge_df.iterrows():
        rr = str(r["issue_role"])
        tt = int(r["topic_id"])
        if rr not in idx_role or tt not in idx_topic:
            continue
        sources.append(idx_role[rr])
        targets.append(idx_topic[tt])
        values.append(float(r["count"]))

    topic_colors = _topic_color_map(topic_summary, papers_df)

    # Node colors: roles=orange, topics=topic palette
    role_color = "#f39c12"  # orange
    topic_node_colors = [color_for_topic_id(int(t), topic_colors) for t in top_topic_ids]
    node_colors = [role_color] * len(role_labels) + topic_node_colors

    fig = go.Figure(data=[go.Sankey(
        arrangement="snap",
        node=dict(
            pad=12,
            thickness=14,
            line=dict(color="rgba(0,0,0,0.25)", width=0.5),
            label=node_labels,
            color=node_colors,
        ),
        link=dict(
            source=sources,
            target=targets,
            value=values,
            color="rgba(120,120,120,0.35)",
        )
    )])

    fig.update_layout(
        title="IssueRole → Topic Flow (Aggregated)",
        height=900,
        width=1700,
        font=dict(size=11),
    )

    # 역할 별 코너 목록 패널 추가 (viz_05와 동일 스타일)
    role_panel = _issue_roles_panel_html(max_per_role=10)
    fig.add_annotation(
        xref="paper",
        yref="paper",
        x=1.62,
        y=1.0,
        xanchor="left",
        yanchor="top",
        align="left",
        showarrow=False,
        bordercolor="rgba(0,0,0,0.25)",
        borderwidth=1,
        bgcolor="rgba(255,255,255,0.85)",
        font=dict(size=11),
        text=f"<b>역할 별 코너 목록</b><br>{role_panel}",
    )

    # 오른쪽에 패널 공간 확보
    fig.update_layout(margin=dict(r=900))

    fig.write_html(str(out_path))
    print(f"[OUTPUT] {out_path}")


def create_topic_lifecycle_timeline(papers_df: pd.DataFrame, topic_summary: pd.DataFrame, out_path: Path, top_topics: int = 30, min_years_active: int = 1) -> None:
    """(3) Topic Lifecycle Timeline.

    For each topic: observed years (dots), lifespan (bar), peak year (diamond).
    """
    if not HAS_PLOTLY:
        return

    mat, years, topics = _topic_year_matrix_counts(papers_df, top_topics=top_topics)
    if mat.empty:
        print("[SKIP] year/topic 데이터가 없어 Topic Lifecycle를 생략합니다.")
        return

    # issue_no_num 기반 Birth/Peak(호) 계산 (hover 표시용)
    df_issue = papers_df.copy()
    df_issue = ensure_issue_no_num_column(df_issue)
    if "topic_id" in df_issue.columns:
        df_issue["topic_id"] = pd.to_numeric(df_issue["topic_id"], errors="coerce")
    df_issue = df_issue.dropna(subset=["topic_id", "issue_no_num"]).copy()
    df_issue["topic_id"] = df_issue["topic_id"].astype(int)
    df_issue["issue_no_num"] = df_issue["issue_no_num"].astype(int)
    df_issue = df_issue[df_issue["topic_id"] >= 0]

    birth_issue_map: Dict[int, int] = {}
    peak_issue_map: Dict[int, int] = {}
    if not df_issue.empty:
        birth_issue_map = df_issue.groupby("topic_id")["issue_no_num"].min().astype(int).to_dict()
        # peak issue = topic 내에서 가장 많이 등장한 호
        tmp = df_issue.groupby(["topic_id", "issue_no_num"]).size().reset_index(name="cnt")
        for tid, g in tmp.groupby("topic_id"):
            g2 = g.sort_values(["cnt", "issue_no_num"], ascending=[False, True]).head(1)
            if not g2.empty:
                peak_issue_map[int(tid)] = int(g2.iloc[0]["issue_no_num"])

    counts = mat.values.astype(float)
    year_totals = counts.sum(axis=1, keepdims=True)
    year_totals[year_totals == 0] = 1.0
    prev = counts / year_totals  # 0..1

    topic_name_map = _topic_name_map(topic_summary)

    rows = []
    for j, tid in enumerate(topics):
        series = prev[:, j]
        active = np.where(series > 0.0)[0]
        if len(active) < int(min_years_active):
            continue
        start_y = int(years[int(active[0])])
        end_y = int(years[int(active[-1])])
        peak_idx = int(np.argmax(series))
        peak_y = int(years[peak_idx])
        peak_v = float(series[peak_idx])
        nm = topic_name_map.get(int(tid), f"Topic {int(tid)}")
        label = f"{int(tid)}_{nm}" if nm else str(int(tid))
        if len(label) > 40:
            label = label[:40] + "…"
        rows.append({"topic": label, "topic_id": int(tid), "start": start_y, "end": end_y, "peak_year": peak_y, "peak": peak_v, "years": [int(years[i]) for i in active]})

    if not rows:
        print("[SKIP] Topic Lifecycle을 만들 토픽이 충분하지 않습니다.")
        return

    dff = pd.DataFrame(rows).sort_values(["start", "end"]).reset_index(drop=True)

    # --- Color by peak prevalence (screenshot-style) ---
    # Normalize peak values to [0,1] for colorscale sampling
    from plotly.colors import sample_colorscale

    peaks = dff["peak"].astype(float).tolist()
    cmin = float(min(peaks)) if peaks else 0.0
    cmax = float(max(peaks)) if peaks else 1.0
    if cmax <= cmin:
        cmax = cmin + 1e-9

    def _norm(v: float) -> float:
        return (float(v) - cmin) / (cmax - cmin)

    # Use a Viridis-like scale as in the screenshot
    scale_name = "Viridis"
    bar_colors = [sample_colorscale(scale_name, _norm(v))[0] for v in peaks]

    fig = go.Figure()

    # Legend markers (screenshot-style)
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name="Lifespan",
                             marker=dict(size=10, color="#2ca02c"), showlegend=True))
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name="Observed",
                             marker=dict(size=7, color="rgba(30,30,30,0.85)"), showlegend=True))
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name="Peak",
                             marker=dict(size=9, symbol="diamond", color="#d2691e"), showlegend=True))

    # Lifespan bars (colored by peak)
    for idx, r in dff.iterrows():
        fig.add_trace(go.Scatter(
            x=[r["start"], r["end"]],
            y=[r["topic"], r["topic"]],
            mode="lines",
            line=dict(width=10, color=bar_colors[int(idx)]),
            showlegend=False,
            hovertemplate=(
                f"%{{y}}<br>Birth: {birth_issue_map.get(int(r.get('topic_id', -999)), 'NA')}호"
                f"<br>Peak: {peak_issue_map.get(int(r.get('topic_id', -999)), 'NA')}호"
                f"<br>Lifespan: {r['end'] - r['start'] + 1} years"
                f"<br>Max Prevalence: {r['peak']:.4f}<extra></extra>"
            ),
        ))

    # Observed dots (dark, not colored)
    for idx, r in dff.iterrows():
        yrs = r.get("years", [])
        if not yrs:
            continue
        fig.add_trace(go.Scatter(
            x=yrs,
            y=[r["topic"]] * len(yrs),
            mode="markers",
            marker=dict(size=5, opacity=0.85, color="rgba(30,30,30,0.85)"),
            showlegend=False,
            hovertemplate="%{y}<br>Year=%{x}<extra></extra>",
        ))

    # Peak diamonds (single trace with colorbar)
    fig.add_trace(go.Scatter(
        x=dff["peak_year"].astype(int).tolist(),
        y=dff["topic"].tolist(),
        mode="markers",
        marker=dict(
            size=9,
            symbol="diamond",
            color=peaks,
            colorscale=scale_name,
            cmin=cmin,
            cmax=cmax,
            showscale=True,
            colorbar=dict(title="Peak Prevalence"),
        ),
        showlegend=False,
        hovertemplate="%{y}<br>Peak=%{x}<br>Peak Prevalence=%{marker.color:.4f}<extra></extra>",
    ))

    fig.update_layout(
        title="Topic Lifecycle Timeline (colored by peak prevalence)",
        height=max(800, 24 * len(dff)),
        width=1400,
        xaxis_title="Year",
        yaxis_title="Topic",
    )
    

    fig.write_html(str(out_path))
    print(f"[OUTPUT] {out_path}")


def create_corner_leadlag_heatmap(papers_df: pd.DataFrame, out_path: Path, top_corners: int = 18, top_topics: int = 40) -> None:
    """(7) Topic Diffusion Lead–Lag Between Corners.

    We approximate diffusion by comparing the FIRST YEAR each topic appears in each corner.
    For corner pair (A,B), avg_lag = mean(first_year_B - first_year_A) over topics that appear in both.
    Positive => A leads B (B appears later), Negative => A lags B.
    """
    if not HAS_PLOTLY:
        return
    if papers_df.empty or "topic_id" not in papers_df.columns:
        return
    if "corner_tag_norm" not in papers_df.columns:
        print("[SKIP] corner_tag_norm이 없어 Corner lead-lag을 생략합니다.")
        return

    df = papers_df.copy()
    df = ensure_year_column(df)
    if df["year"].isna().all():
        print("[SKIP] year 정보를 찾지 못해 Corner lead-lag을 생략합니다.")
        return

    df = df.dropna(subset=["year", "topic_id", "corner_tag_norm"]).copy()
    df["year"] = df["year"].astype(int)
    df["topic_id"] = pd.to_numeric(df["topic_id"], errors="coerce").astype(int)
    df = df[df["topic_id"] >= 0]
    if df.empty:
        return

    # limit corners/topics
    top_corner_ids = df["corner_tag_norm"].value_counts().head(int(top_corners)).index.tolist()
    top_topic_ids = df["topic_id"].value_counts().head(int(top_topics)).index.tolist()
    dff = df[df["corner_tag_norm"].isin(top_corner_ids) & df["topic_id"].isin(top_topic_ids)].copy()

    # first year per (corner, topic)
    first = dff.groupby(["corner_tag_norm", "topic_id"])["year"].min().reset_index()

    corners = [str(c) for c in top_corner_ids]
    mat = np.full((len(corners), len(corners)), np.nan, dtype=float)

    # build dict corner->topic->first_year
    corner_map: Dict[str, Dict[int, int]] = {}
    for _, r in first.iterrows():
        c = str(r["corner_tag_norm"])
        t = int(r["topic_id"])
        y = int(r["year"])
        corner_map.setdefault(c, {})[t] = y

    for i, a in enumerate(corners):
        for j, b in enumerate(corners):
            if i == j:
                mat[i, j] = 0.0
                continue
            da = corner_map.get(a, {})
            db = corner_map.get(b, {})
            common = set(da.keys()) & set(db.keys())
            if not common:
                continue
            lags = [db[t] - da[t] for t in common]
            mat[i, j] = float(np.mean(lags))

    # NaN 셀은 투명(흰색)으로 보이게: plotly는 None을 투명으로 렌더링
    z = mat.tolist()
    for ii in range(len(z)):
        for jj in range(len(z[ii])):
            try:
                if z[ii][jj] is not None and np.isnan(z[ii][jj]):
                    z[ii][jj] = None
            except Exception:
                pass

    fig = go.Figure(data=go.Heatmap(
        z=z,
        hoverongaps=False,
        x=corners,
        y=corners,
        colorscale="RdBu",
        reversescale=True,
        colorbar=dict(title="Avg Lag (years)"),
        hovertemplate="From=%{y}<br>To=%{x}<br>AvgLag=%{z:.2f} years<extra></extra>",
    ))
    fig.update_layout(
        title="Topic Diffusion Lead-Lag Between Corners",
        height=850,
        width=1200,
        xaxis_title="To Corner",
        yaxis_title="From Corner (Lead)",
    )
    fig.write_html(str(out_path))
    print(f"[OUTPUT] {out_path}")


def create_corner_distribution(papers_df: pd.DataFrame, topic_summary: pd.DataFrame, out_path: Path, top_topics: int = 15) -> None:
    """corner_tag_norm(코너)별 토픽 분포 (있으면)."""
    if not HAS_PLOTLY:
        return
    if papers_df.empty or "topic_id" not in papers_df.columns:
        return
    if "corner_tag_norm" not in papers_df.columns:
        print("[SKIP] corner_tag_norm 컬럼이 없어 코너별 분포 시각화를 생략합니다.")
        return

    df = papers_df.copy()
    df = df.dropna(subset=["topic_id", "corner_tag_norm"]).copy()
    df["topic_id"] = pd.to_numeric(df["topic_id"], errors="coerce").astype(int)
    df = df[df["topic_id"] >= 0]
    if df.empty:
        return

    top_ids = _top_values_by_count_or_weight(df, "topic_id", int(top_topics))
    dff = df[df["topic_id"].isin(top_ids)]

    corner_topic = _count_or_weight(dff, ["corner_tag_norm", "topic_id"])
    y_title = "정규화 가중치 합" if _has_weight(dff) else "논문 수"

    topic_name_map = _topic_name_map(topic_summary)

    corner_topic["topic_name"] = corner_topic["topic_id"].map(lambda x: topic_name_map.get(x, f"Topic {x}"))
    fig = px.bar(
        corner_topic,
        x="corner_tag_norm",
        y="count",
        color="topic_name",
        barmode="stack",
        title=f"코너별 토픽 분포 (상위 {top_topics}개 토픽)",
        color_discrete_sequence=px.colors.qualitative.Set2,
    )
    fig.update_traces(marker_line_width=0)
    fig.update_layout(height=650, width=1200, xaxis_title="코너", yaxis_title=y_title, legend_title="토픽")
    fig.write_html(str(out_path))
    print(f"[OUTPUT] {out_path}")




def create_role_distribution(papers_df: pd.DataFrame, topic_summary: pd.DataFrame, out_path: Path, top_topics: int = 15) -> None:
    """issue_role(역할)별 토픽 분포 (있으면)."""
    if not HAS_PLOTLY:
        return
    if papers_df.empty or "topic_id" not in papers_df.columns:
        return
    if "issue_role" not in papers_df.columns:
        print("[SKIP] issue_role 컬럼이 없어 역할별 분포 시각화를 생략합니다.")
        return

    df = papers_df.copy()
    df = df.dropna(subset=["topic_id", "issue_role"]).copy()
    df["topic_id"] = pd.to_numeric(df["topic_id"], errors="coerce").astype(int)
    df = df[df["topic_id"] >= 0]
    if df.empty:
        return

    top_ids = _top_values_by_count_or_weight(df, "topic_id", int(top_topics))
    dff = df[df["topic_id"].isin(top_ids)]

    role_topic = _count_or_weight(dff, ["issue_role", "topic_id"])
    y_title = "정규화 가중치 합" if _has_weight(dff) else "논문 수"

    topic_name_map = _topic_name_map(topic_summary)

    def _short_name(tid: int) -> str:
        nm = topic_name_map.get(int(tid), f"Topic {int(tid)}")
        return (nm[:25] + "…") if len(nm) > 25 else nm

    role_topic["topic_name"] = role_topic["topic_id"].map(_short_name)

    fig = px.bar(
        role_topic,
        x="issue_role",
        y="count",
        color="topic_name",
        barmode="stack",
        title=f"역할(issue_role)별 토픽 분포 (상위 {top_topics}개 토픽)",
        color_discrete_sequence=px.colors.qualitative.Set2,
    )
    fig.update_traces(marker_line_width=0)
    # Wider canvas for readability
    fig.update_layout(
        height=720,
        width=1700,
        xaxis_title="역할",
        yaxis_title=y_title,
        legend_title="토픽",
        bargap=0.25,
    )
    fig.update_xaxes(tickangle=-35)

    # Issue Roles → Corners 패널 추가
    role_panel = _issue_roles_panel_html(max_per_role=10)
    fig.add_annotation(
        xref="paper",
        yref="paper",
        # 토픽 범례(legend) 오른쪽 바깥에 패널을 두기 위해 더 오른쪽으로 이동
        x=1.78,
        y=1.0,
        xanchor="left",
        yanchor="top",
        align="left",
        showarrow=False,
        bordercolor="rgba(0,0,0,0.25)",
        borderwidth=1,
        bgcolor="rgba(255,255,255,0.85)",
        font=dict(size=11),
        text=f"<b>역할 별 코너 목록</b><br>{role_panel}",
    )

    # Reserve a large right margin: chart -> legend -> panel
    fig.update_layout(
        margin=dict(r=1250),
        legend=dict(
            x=1.02,
            y=0.98,
            xanchor="left",
            yanchor="top",
            bgcolor="rgba(255,255,255,0.75)",
            bordercolor="rgba(0,0,0,0.15)",
            borderwidth=1,
            itemsizing="constant",
        ),
    )

    fig.write_html(str(out_path))
    print(f"[OUTPUT] {out_path}")


def create_function_distribution(papers_df: pd.DataFrame, topic_summary: pd.DataFrame, out_path: Path, top_topics: int = 15) -> None:
    """function_label(기능 라벨)별 토픽 분포 (있으면)."""
    if not HAS_PLOTLY:
        return
    if papers_df.empty or "topic_id" not in papers_df.columns:
        return
    if "function_label" not in papers_df.columns:
        print("[SKIP] function_label 컬럼이 없어 기능 라벨 분포 시각화를 생략합니다.")
        return

    df = papers_df.copy()
    df = df.dropna(subset=["topic_id", "function_label"]).copy()
    df["topic_id"] = pd.to_numeric(df["topic_id"], errors="coerce").astype(int)
    df = df[df["topic_id"] >= 0]
    if df.empty:
        return

    top_ids = df["topic_id"].value_counts().head(int(top_topics)).index.tolist()
    dff = df[df["topic_id"].isin(top_ids)]

    func_topic = dff.groupby(["function_label", "topic_id"]).size().reset_index(name="count")

    topic_name_map = _topic_name_map(topic_summary)

    def _short_name(tid: int) -> str:
        nm = topic_name_map.get(int(tid), f"Topic {int(tid)}")
        return (nm[:25] + "…") if len(nm) > 25 else nm

    func_topic["topic_name"] = func_topic["topic_id"].map(_short_name)

    fig = px.bar(
        func_topic,
        x="function_label",
        y="count",
        color="topic_name",
        barmode="stack",
        title=f"기능 라벨(function_label)별 토픽 분포 (상위 {top_topics}개 토픽)",
    )
    fig.update_layout(height=650, width=1200, xaxis_title="기능 라벨", yaxis_title="논문 수", legend_title="토픽")
    fig.write_html(str(out_path))
    print(f"[OUTPUT] {out_path}")


def create_topic_role_heatmap(papers_df: pd.DataFrame, topic_summary: pd.DataFrame, out_path: Path, top_topics: int = 20) -> None:
    """토픽 x issue_role 히트맵 (있으면)."""
    if not HAS_PLOTLY:
        return
    if papers_df.empty or "topic_id" not in papers_df.columns:
        return
    if "issue_role" not in papers_df.columns:
        return

    df = papers_df.copy()
    df = df.dropna(subset=["topic_id", "issue_role"]).copy()
    df["topic_id"] = pd.to_numeric(df["topic_id"], errors="coerce").astype(int)
    df = df[df["topic_id"] >= 0]
    if df.empty:
        return

    top_ids = _top_values_by_count_or_weight(df, "topic_id", int(top_topics))
    dff = df[df["topic_id"].isin(top_ids)]

    if _has_weight(dff):
        pivot = dff.pivot_table(index="topic_id", columns="issue_role", values="weight", aggfunc="sum", fill_value=0.0)
    else:
        pivot = pd.crosstab(dff["topic_id"], dff["issue_role"])
    if pivot.empty:
        return

    metric_label = "Weight" if _has_weight(dff) else "Count"

    topic_name_map = _topic_name_map(topic_summary)

    y_labels = []
    for tid in pivot.index.tolist():
        nm = topic_name_map.get(int(tid), "")
        nm_short = (nm[:18] + "…") if len(nm) > 18 else nm
        y_labels.append(f"{int(tid)}:{nm_short}" if nm_short else str(int(tid)))

    fig = go.Figure(
        data=go.Heatmap(
            z=pivot.values,
            x=pivot.columns.tolist(),
            y=y_labels,
            colorscale="YlOrRd",
            hovertemplate=f"Role=%{{x}}<br>Topic=%{{y}}<br>{metric_label}=%{{z:.4f}}<extra></extra>",
        )
    )
    fig.update_layout(
        title=f"토픽 x issue_role 히트맵 (상위 {top_topics}개 토픽)",
        height=850,
        width=1200,
        xaxis_title="issue_role",
        yaxis_title="topic",
    )

    # Issue Roles → Corners 패널 추가
    role_panel = _issue_roles_panel_html(max_per_role=10)
    fig.add_annotation(
        xref="paper",
        yref="paper",
        x=1.28,
        y=1.0,
        xanchor="left",
        yanchor="top",
        align="left",
        showarrow=False,
        bordercolor="rgba(0,0,0,0.25)",
        borderwidth=1,
        bgcolor="rgba(255,255,255,0.85)",
        text=f"<b>역할 별 코너 목록</b><br>{role_panel}",
    )
    # 우측 패널 공간을 넉넉히 확보하고, 범례는 좌측에 두어 겹침 방지
    fig.update_layout(margin=dict(r=760))

    fig.write_html(str(out_path))
    print(f"[OUTPUT] {out_path}")


def create_outlier_analysis(papers_df: pd.DataFrame, out_path: Path) -> None:
    """Outlier(-1) 비율/추이"""
    if not HAS_PLOTLY:
        return
    if papers_df.empty or "topic_id" not in papers_df.columns:
        return

    df = papers_df.copy()
    df["topic_id"] = pd.to_numeric(df["topic_id"], errors="coerce")
    df_valid = df.dropna(subset=["topic_id"]).copy()
    if df_valid.empty:
        return

    df_valid["is_outlier"] = df_valid["topic_id"].astype(int) == -1

    # 전체 outlier 비율
    total = len(df_valid)
    outliers = int(df_valid["is_outlier"].sum())
    ratio = outliers / total * 100.0 if total else 0.0

    # year이 있으면 연도별도
    df_valid = ensure_year_column(df_valid)
    has_year = not df_valid["year"].isna().all()

    if has_year:
        d = df_valid.dropna(subset=["year"]).copy()
        d["year"] = d["year"].astype(int)
        year_stats = d.groupby("year").agg(total=("topic_id", "count"), outliers=("is_outlier", "sum")).reset_index()
        year_stats["outlier_ratio"] = year_stats["outliers"] / year_stats["total"] * 100.0

        fig = make_subplots(
            rows=2,
            cols=1,
            subplot_titles=(f"전체 Outlier: {outliers}/{total} ({ratio:.1f}%)", "연도별 Outlier 비율 (%)"),
            vertical_spacing=0.18,
        )
        fig.add_trace(go.Bar(x=year_stats["year"], y=year_stats["outliers"], name="Outliers"), row=1, col=1)
        fig.add_trace(go.Scatter(x=year_stats["year"], y=year_stats["outlier_ratio"], mode="lines+markers", name="Outlier Ratio"), row=2, col=1)
        fig.update_layout(height=720, width=1100, title="Outlier 분석")
        fig.write_html(str(out_path))
        print(f"[OUTPUT] {out_path}")

        csv_path = out_path.with_suffix(".csv")
        year_stats.to_csv(csv_path, index=False, encoding="utf-8-sig")
        print(f"[OUTPUT] {csv_path}")
    else:
        fig = px.pie(
            names=["Outlier(-1)", "Non-outlier"],
            values=[outliers, total - outliers],
            title=f"Outlier 비율: {outliers}/{total} ({ratio:.1f}%)",
        )
        fig.update_layout(height=520, width=900)
        fig.write_html(str(out_path))
        print(f"[OUTPUT] {out_path}")


def create_keyword_overlap_heatmap(topic_summary: pd.DataFrame, out_path: Path, top_n: int = 25) -> None:
    """토픽 간 키워드 겹침(Jaccard) 히트맵

    NOTE:
      - plotly.express.imshow는 plotly/numpy 버전 조합에 따라 np.bool 문제로 깨질 수 있어,
        go.Heatmap으로 구현합니다.
    """
    if not HAS_PLOTLY:
        return
    if topic_summary.empty or "Topic" not in topic_summary.columns or "Keywords" not in topic_summary.columns:
        return

    df = topic_summary.copy()
    df = df[df["Topic"] >= 0].copy()
    if "Count" in df.columns:
        df = df.sort_values("Count", ascending=False)
    df = df.head(int(top_n))

    name_col = pick_name_col(df)

    labels: List[str] = []
    kw_sets: List[set] = []
    for _, row in df.iterrows():
        tid = int(row["Topic"])
        nm = str(row.get(name_col, f"Topic {tid}") or f"Topic {tid}")
        nm_short = nm if len(nm) <= 18 else (nm[:18] + "…")
        labels.append(f"{tid}:{nm_short}")
        kw_sets.append(set(split_keywords(row.get("Keywords"))))

    n = len(labels)
    if n <= 1:
        print("[SKIP] 히트맵을 만들 토픽이 충분하지 않습니다.")
        return

    mat = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(n):
            a = kw_sets[i]
            b = kw_sets[j]
            if not a and not b:
                mat[i, j] = 0.0
            else:
                inter = len(a & b)
                uni = len(a | b)
                mat[i, j] = (inter / uni) if uni else 0.0

    fig = go.Figure(
        data=go.Heatmap(
            z=mat,
            x=labels,
            y=labels,
            colorscale="YlOrRd",
            zmin=0.0,
            zmax=1.0,
            hovertemplate="X=%{x}<br>Y=%{y}<br>Jaccard=%{z:.2f}<extra></extra>",
        )
    )
    fig.update_layout(
        title=f"토픽 키워드 겹침(Jaccard) 히트맵 (상위 {top_n}개 토픽)",
        height=900,
        width=1200,
        xaxis_title="Topic",
        yaxis_title="Topic",
    )
    fig.write_html(str(out_path))
    print(f"[OUTPUT] {out_path}")


# -----------------------------------------------------------------------------
# Document-level visualization (optional)
# -----------------------------------------------------------------------------
def _docviz_cache_key(model_name: str, ids: List[str], max_chars: int) -> str:
    h = hashlib.sha1()
    h.update((model_name or "").encode("utf-8"))
    h.update(str(max_chars).encode("utf-8"))
    h.update(b"\n")
    for i in ids:
        h.update(str(i).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def create_document_map(
    papers_df: pd.DataFrame,
    topic_summary: pd.DataFrame,
    out_dir: Path,
    embedding_model: str,
    max_papers: int = 800,
    doc_max_chars: int = 5000,
    umap_neighbors: int = 10,
    random_state: int = 42,
    hide_hover_text: bool = True,
) -> None:
    """논문(문서) 레벨 2D 맵 생성. (시간 걸릴 수 있음)"""
    if not HAS_PLOTLY:
        return
    if not HAS_DOC_VIZ:
        print("[SKIP] 문서 레벨 맵을 위해 sentence-transformers + umap-learn 설치가 필요합니다.")
        print("       pip install sentence-transformers umap-learn")
        return

    if papers_df.empty or "topic_id" not in papers_df.columns:
        return

    df = papers_df.copy()
    df = df.dropna(subset=["topic_id"]).copy()
    df["topic_id"] = pd.to_numeric(df["topic_id"], errors="coerce").astype(int)

    # 너무 많으면 상위 몇 개만
    if max_papers and len(df) > max_papers:
        df = df.sample(n=int(max_papers), random_state=random_state)

    id_col = pick_id_column(df)
    if id_col == "__rowid__":
        df[id_col] = [f"row_{i}" for i in range(len(df))]
    else:
        df[id_col] = df[id_col].astype(str)

    df = ensure_title_column(df)
    text_col = pick_text_column(df)

    # docs 만들기
    docs: List[str] = []
    ids: List[str] = []
    hover_titles: List[str] = []
    for _, row in df.iterrows():
        txt = str(row.get(text_col) or "").strip()
        if not txt:
            continue
        if doc_max_chars and len(txt) > doc_max_chars:
            txt = txt[:doc_max_chars]
        pid = str(row.get(id_col))
        title = (row.get("title") or "").strip()
        ids.append(pid)
        docs.append(txt)

        # hover 표시: title이 있으면 포함
        if title:
            disp = f"{pid} | {title}"
        else:
            disp = pid
        hover_titles.append(disp if len(disp) <= 120 else disp[:120] + "…")

    if not docs:
        print("[SKIP] 문서 맵을 만들 docs가 비어있습니다.")
        return

    # topic names
    topic_name_map = _topic_name_map(topic_summary)

    topic_ids = df.loc[df.index[:len(docs)], "topic_id"].tolist()
    topic_names = [topic_name_map.get(int(t), f"Topic {int(t)}") for t in topic_ids]

    # embeddings cache
    cache_dir = out_dir / "_docviz_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = _docviz_cache_key(embedding_model, ids, doc_max_chars)
    slug = _model_slug(embedding_model)
    emb_path = cache_dir / f"doc_embeddings_{slug}_{key}.npy"
    umap_path = cache_dir / f"doc_umap_{slug}_{key}.npy"

    if emb_path.exists() and umap_path.exists():
        try:
            embeddings = np.load(emb_path)
            coords = np.load(umap_path)
            print(f"[CACHE] Using cached docviz embeddings/umap: {cache_dir}")
        except Exception:
            embeddings = None
            coords = None
    else:
        embeddings = None
        coords = None

    if embeddings is None or coords is None:
        # encode
        print(f"[DOCVIZ] Encoding {len(docs)} docs with: {embedding_model}")
        model = SentenceTransformer(embedding_model)
        is_e5 = "e5" in (embedding_model or "").lower()
        if is_e5:
            input_docs = ["passage: " + d for d in docs]
            embeddings = model.encode(input_docs, show_progress_bar=True, normalize_embeddings=True)
        else:
            embeddings = model.encode(docs, show_progress_bar=True)

        embeddings = np.asarray(embeddings)

        # umap
        reducer = UMAP(
            n_neighbors=int(umap_neighbors),
            n_components=2,
            min_dist=0.0,
            metric="cosine",
            random_state=int(random_state),
        )
        coords = reducer.fit_transform(embeddings)

        try:
            np.save(emb_path, embeddings)
            np.save(umap_path, coords)
            print(f"[CACHE] Saved docviz cache: {cache_dir}")
        except Exception:
            pass

    xs = coords[:, 0]
    ys = coords[:, 1]

    hover = hover_titles if hide_hover_text else [f"{hover_titles[i]}<br><br>{docs[i][:800]}" for i in range(len(docs))]

    # --- Improved visual styling for topic map ---
    # Display labels: topic name only (no numeric ID)
    # But keep stable ordering/colors by sorting topic_id internally.

    # Build per-row topic name and a stable topic_id for ordering
    topic_id_arr = np.asarray([int(t) for t in topic_ids], dtype=int)
    topic_name_arr = np.asarray([str(n) for n in topic_names], dtype=object)

    # Unique topics in stable order by topic_id (excluding outlier last)
    unique_tids = sorted(set(topic_id_arr.tolist()))
    non_outlier_tids = [t for t in unique_tids if t != -1]

    # Map topic_id -> display name (name-only)
    tid_to_name: Dict[int, str] = {}
    for tid in non_outlier_tids:
        # pick first occurrence
        idx = int(np.where(topic_id_arr == tid)[0][0])
        tid_to_name[tid] = str(topic_name_arr[idx]).strip() or f"Topic {tid}"

    # Outlier label
    outlier_label = "기타" if (-1 in unique_tids) else None

    topic_colors = _topic_color_map(topic_summary, papers_df)

    # Build display categories (names) and color map
    ordered_names = [tid_to_name[tid] for tid in non_outlier_tids]
    if outlier_label:
        ordered_names_outlier_last = ordered_names + [outlier_label]
    else:
        ordered_names_outlier_last = ordered_names

    color_map: Dict[str, str] = {}

    for tid in non_outlier_tids:
        nm = tid_to_name.get(tid)
        if not nm:
            continue
        color_map[nm] = color_for_topic_id(int(tid), topic_colors)
    if outlier_label:
        color_map[outlier_label] = "#999999"

    # Per-point category label
    point_labels: List[str] = []
    for tid in topic_id_arr.tolist():
        if tid == -1 and outlier_label:
            point_labels.append(outlier_label)
        else:
            point_labels.append(tid_to_name.get(int(tid), f"Topic {int(tid)}"))

    # --- helpers: convex hull (monotonic chain) ---
    def _convex_hull(points: np.ndarray) -> np.ndarray:
        # points: (n,2)
        pts = np.asarray(points, dtype=float)
        if len(pts) < 3:
            return pts
        # sort by x then y
        pts = pts[np.lexsort((pts[:, 1], pts[:, 0]))]

        def cross(o, a, b):
            return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

        lower = []
        for p in pts:
            while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
                lower.pop()
            lower.append(tuple(p))
        upper = []
        for p in reversed(pts):
            while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
                upper.pop()
            upper.append(tuple(p))
        hull = lower[:-1] + upper[:-1]
        return np.asarray(hull, dtype=float)

    # Build a DataFrame for plotting
    map_df = pd.DataFrame({
        "x": xs,
        "y": ys,
        "topic": point_labels,
        "topic_id": topic_id_arr,
        "hover": hover,
    })

    # Hull 표시 대상: 클러스터 크기(문서 수) 기준 상위 3개 토픽만
    hull_top_tids = set(
        map_df.loc[map_df["topic_id"] != -1, "topic_id"]
        .value_counts()
        .head(3)
        .index.astype(int)
        .tolist()
    )

    # Main map (all points)
    fig = px.scatter(
        map_df,
        x="x",
        y="y",
        color="topic",
        hover_name="hover",
        title="논문(문서) 임베딩 2D 맵 (색=토픽)",
        labels={"x": "UMAP-1", "y": "UMAP-2", "topic": "토픽"},
        color_discrete_map=color_map,
        category_orders={"topic": ordered_names_outlier_last},
    )

    # Marker size 8
    fig.update_traces(
        marker=dict(size=8, opacity=0.82, line=dict(width=0.25, color="black"))
    )

    # Add hulls + centroids for non-outlier topics
    def _chaikin_smooth(poly: np.ndarray, n_iter: int = 2) -> np.ndarray:
        """Chaikin corner-cutting to smooth a closed polygon."""
        pts = np.asarray(poly, dtype=float)
        if len(pts) < 3:
            return pts
        # ensure closed
        if not (pts[0] == pts[-1]).all():
            pts = np.vstack([pts, pts[0]])
        for _ in range(int(n_iter)):
            new_pts = []
            for i in range(len(pts) - 1):
                p0 = pts[i]
                p1 = pts[i + 1]
                q = 0.75 * p0 + 0.25 * p1
                r = 0.25 * p0 + 0.75 * p1
                new_pts.append(q)
                new_pts.append(r)
            pts = np.vstack(new_pts)
            pts = np.vstack([pts, pts[0]])
        return pts

    for tid in non_outlier_tids:
        nm = tid_to_name.get(tid)
        if not nm:
            continue
        sub = map_df[map_df["topic_id"] == tid]
        if sub.empty:
            continue

        pts = sub[["x", "y"]].values

        # --- Centroid (always show for every topic) ---
        cx = float(np.mean(pts[:, 0]))
        cy = float(np.mean(pts[:, 1]))
        fig.add_trace(go.Scatter(
            x=[cx],
            y=[cy],
            mode="markers",
            marker=dict(size=14, symbol="diamond-tall", color=color_map.get(nm, "#333333"),
                        line=dict(width=2.5, color="black")),
            name=f"{nm} peak",
            showlegend=False,
            hovertemplate=f"{nm}<br>centroid<extra></extra>",
        ))

        # --- Hull only for top-3 largest clusters and sufficiently large clusters ---
        if int(tid) not in hull_top_tids:
            continue

        if len(sub) < 20:
            continue

        hull = _convex_hull(pts)
        if len(hull) < 6:
            continue
        # 면적 기반 필터: 너무 작은 군집은 hull 표시하지 않음
        def _polygon_area(poly: np.ndarray) -> float:
            x = poly[:, 0]
            y = poly[:, 1]
            return 0.5 * float(abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))))
        area = _polygon_area(hull)
        # 전체 좌표 범위 대비 최소 면적 비율 기준
        global_x_range = float(map_df["x"].max() - map_df["x"].min() + 1e-9)
        global_y_range = float(map_df["y"].max() - map_df["y"].min() + 1e-9)
        global_area = global_x_range * global_y_range
        if area / global_area < 0.002:  # 0.2% 미만은 제외
            continue
        # close + smooth polygon
        hull_closed = np.vstack([hull, hull[0]])
        smooth = _chaikin_smooth(hull_closed, n_iter=2)
        hx = smooth[:, 0].tolist()
        hy = smooth[:, 1].tolist()
        # Hull rendering: filled area only (soft, no border)
        base_col = color_map.get(nm, "#333333")
        fig.add_trace(go.Scatter(
            x=hx,
            y=hy,
            mode="lines",
            line=dict(width=0, color=base_col),
            fill="toself",
            fillcolor=base_col,
            opacity=0.12,
            name=f"{nm} hull",
            showlegend=False,
            hoverinfo="skip",
        ))

    fig.update_layout(
        height=900,
        width=1400,
        legend_title="토픽",
        legend=dict(itemsizing="constant"),
    )

    html_path_main = out_dir / "viz_12_documents_map.html"
    fig.write_html(str(html_path_main))
    print(f"[OUTPUT] {html_path_main}")


    # --- No-outliers map (viz_11) ---
    no_df = map_df[map_df["topic_id"] != -1].copy()
    if no_df.empty:
        print("[SKIP] viz_11: outlier 제거 후 표시할 문서가 없습니다.")
        return

    fig2 = px.scatter(
        no_df,
        x="x",
        y="y",
        color="topic",
        hover_name="hover",
        title="논문(문서) 임베딩 2D 맵 (outlier 제거)",
        labels={"x": "UMAP-1", "y": "UMAP-2", "topic": "토픽"},
        color_discrete_map=color_map,
        category_orders={"topic": ordered_names},
    )
    fig2.update_traces(
        marker=dict(size=8, opacity=0.82, line=dict(width=0.25, color="black"))
    )
    fig2.update_layout(
        height=900,
        width=1400,
        legend_title="토픽",
        legend=dict(itemsizing="constant"),
    )

    html_path_no = out_dir / "viz_11_documents_map_no_outliers.html"
    fig2.write_html(str(html_path_no))
    print(f"[OUTPUT] {html_path_no}")


def run_issue_lifecycle_from_04a(
    charts_df: pd.DataFrame,
    topic_summary: pd.DataFrame,
    summary_path: Path,
    run_dir: Path,
    out_dir: Path,
    top_topics: int = 30,
    prevalence_threshold: float = 0.005,
) -> None:
    """Run 04_a lifecycle outputs within 04_b single execution."""
    if charts_df is None or charts_df.empty:
        print("[SKIP] 04_a lifecycle: input dataframe is empty.")
        return

    mod_path = Path(__file__).with_name("04_a_topic_lifecycle_issue.py")
    if not mod_path.exists():
        print(f"[WARNING] 04_a lifecycle module not found: {mod_path}")
        return

    try:
        spec = importlib.util.spec_from_file_location("topic_lifecycle_04a", str(mod_path))
        if spec is None or spec.loader is None:
            raise RuntimeError("failed to load 04_a module spec")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        # Apply prevalence color scaling config to 04_a lifecycle module (if supported)
        try:
            setattr(mod, "PREVALENCE_COLOR_ZMIN", float(PREVALENCE_COLOR_ZMIN))
            setattr(mod, "PREVALENCE_COLOR_ZMAX", float(PREVALENCE_COLOR_ZMAX))
            setattr(mod, "PREVALENCE_COLOR_ZMAX_QUANTILE", float(PREVALENCE_COLOR_ZMAX_QUANTILE))
        except Exception:
            pass

        issue_year_map = mod.build_issue_year_map(charts_df)

        # Use 04_b-applied custom names (single source of truth)
        topic_name_map: Dict[int, str] = {}
        try:
            ts = topic_summary.copy() if topic_summary is not None else load_topic_summary(summary_path)
            ts = apply_custom_topic_names(ts)
            topic_name_map = _topic_name_map(ts)
        except Exception:
            topic_name_map = {}

        # Fallback to 04_a loader if needed
        if not topic_name_map:
            topic_name_map = mod.load_topic_name_map(summary_path)

        issue_prev = mod.build_issue_topic_prevalence(charts_df, top_topics=max(int(top_topics), 10))
        if issue_prev is None or issue_prev.empty:
            print("[SKIP] 04_a lifecycle: issue_topic_prevalence is empty.")
            return
        issue_prev_path = run_dir / "issue_topic_prevalence.csv"
        issue_prev.to_csv(issue_prev_path, index=False, encoding="utf-8-sig")

        lifecycle = mod.build_topic_lifecycle(issue_prev)
        if lifecycle is None or lifecycle.empty:
            print("[SKIP] 04_a lifecycle: topic_lifecycle is empty.")
            return
        lifecycle_path = run_dir / "topic_lifecycle.csv"
        lifecycle.to_csv(lifecycle_path, index=False, encoding="utf-8-sig")

        out_html_a = out_dir / "viz_06_a_topic_lifecycle_timeline.html"
        out_html_b = out_dir / "viz_06_b_topic_lifecycle_violin.html"

        mod.visualize_topic_lifecycle(
            issue_prev=issue_prev,
            lifecycle=lifecycle,
            topic_name_map=topic_name_map,
            out_html=out_html_a,
            top_topics=int(top_topics),
            prevalence_threshold=float(prevalence_threshold),
            issue_year_map=issue_year_map,
        )

        mod.visualize_topic_violin(
            issue_prev=issue_prev,
            lifecycle=lifecycle,
            topic_name_map=topic_name_map,
            out_html=out_html_b,
            top_topics=int(top_topics),
            prevalence_threshold=float(prevalence_threshold),
            issue_year_map=issue_year_map,
        )

        print(f"[OUTPUT] {issue_prev_path}")
        print(f"[OUTPUT] {lifecycle_path}")
        print(f"[OUTPUT] {out_html_a}")
        print(f"[OUTPUT] {out_html_b}")
    except Exception as e:
        print(f"[WARNING] 04_a lifecycle generation failed: {e}")


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main():
    global RUNTIME_USE_CUSTOM_TOPIC_SETTINGS
    parser = argparse.ArgumentParser(description="Visualize BERTopic Results (03 outputs, papers/chunks-based)")
    parser.add_argument("--run_dir", type=str, default="",
                        help="대상 run 폴더 경로를 직접 지정하세요. (sub_runs 하위 폴더 권장) 예: data_processed/sub_runs/papers_xxx_YYYYMMDD_HHMMSS")
    parser.add_argument("--base_out_dir", type=str, default="data_processed/sub_runs", help="기본 루트 폴더 (기본: data_processed/sub_runs)")
    parser.add_argument("--papers_file", type=str, default="auto", help="papers_with_topics.jsonl 경로 (auto면 run_dir에서 찾음)")
    parser.add_argument("--summary_file", type=str, default="auto", help="topic_summary.csv 경로 (auto면 run_dir에서 찾음)")
    parser.add_argument("--out_dir", type=str, default="auto", help="시각화 출력 디렉토리 (auto면 <run_dir>/visualizations)")

    # Chunks/papers/chunks aggregation options
    parser.add_argument("--mode", type=str, default="auto", choices=["auto", "papers", "chunks"],
                        help="입력 결과 타입: auto(자동), papers, chunks")
    parser.add_argument("--file_prefix", type=str, default="",
                        help="run_dir 안에 여러 결과가 있을 때 특정 prefix만 선택. 예: no_editorial_, thematic_only_")
    parser.add_argument("--aggregate_by_paper", action=argparse.BooleanOptionalAction, default=True,
                        help="(권장/기본) chunks 모드에서 paper_id 기준 논문 단위 정규화 집계(논문 내 토픽 weight 합=1). 기본값 True. --no-aggregate_by_paper 로 비활성화 가능")
    parser.add_argument("--doc_map_level", type=str, default="auto", choices=["auto", "papers", "chunks"],
                        help="문서 2D 맵 기준: auto(모드 따름), papers(논문), chunks(청크)")

    # Charts config
    parser.add_argument("--top_topics", type=int, default=20, help="키워드 바차트에 표시할 토픽 수")
    parser.add_argument("--top_k_keywords", type=int, default=7, help="토픽별 키워드 표시 개수")
    parser.add_argument("--topic_size_top_n", type=int, default=30, help="토픽 크기 차트 상위 N개")
    parser.add_argument("--over_time_top_n", type=int, default=10, help="연도별 변화 차트 상위 N개 토픽")
    parser.add_argument("--corner_top_n", type=int, default=15, help="코너 분포 차트 상위 N개 토픽")
    parser.add_argument("--role_top_n", type=int, default=15, help="역할 분포 차트 상위 N개 토픽")
    # parser.add_argument("--function_top_n", type=int, default=15, help="기능 분포 차트 상위 N개 토픽")
    parser.add_argument("--role_heatmap_top_n", type=int, default=20, help="토픽×역할 히트맵 상위 N개 토픽")
    parser.add_argument("--overlap_top_n", type=int, default=25, help="키워드 겹침 히트맵 상위 N개 토픽")
    parser.add_argument("--table_top_n", type=int, default=200, help="Topic Table에 포함할 토픽 수")
    # Advanced (screenshots)
    parser.add_argument("--prevalence_top_n", type=int, default=30, help="(2) Prevalence heatmap 상위 N개 토픽")
    parser.add_argument("--lifecycle_top_n", type=int, default=30, help="(3) Lifecycle timeline 상위 N개 토픽")
    parser.add_argument("--flow_top_topics", type=int, default=30, help="(6) Corner→Topic Flow 상위 토픽 수")
    parser.add_argument("--flow_top_corners", type=int, default=25, help="(6) Corner→Topic Flow 상위 코너 수")
    parser.add_argument("--flow_min_edge", type=int, default=2, help="(6) Corner→Topic Flow 최소 엣지 카운트")
    parser.add_argument("--corner_leadlag_top_corners", type=int, default=18, help="(7) Corner lead-lag 상위 코너 수")
    parser.add_argument("--corner_leadlag_top_topics", type=int, default=40, help="(7) Corner lead-lag 상위 토픽 수")
    parser.add_argument("--include_issue_lifecycle", action=argparse.BooleanOptionalAction, default=True,
                        help="(기본 ON) 04_a 라이프사이클(viz_06_a/06_b + CSV)도 함께 생성. --no-include_issue_lifecycle 로 비활성화")
    parser.add_argument("--lifecycle_prevalence_threshold", type=float, default=0.005,
                        help="04_a 라이프사이클 observed 점 표시 최소 prevalence")

    # Document-level
    # parser.add_argument("--doc_viz", action="store_true", help="문서(논문) 레벨 2D 맵 생성")
    parser.add_argument("--doc_embedding_model", type=str, default="dragonkue/multilingual-e5-small-ko", help="문서 레벨 임베딩 모델")
    parser.add_argument("--doc_max_papers", type=int, default=800, help="문서 맵에 사용할 최대 논문 수(랜덤 샘플)")
    parser.add_argument("--doc_max_chars", type=int, default=5000, help="문서 맵 임베딩 입력 최대 글자수")
    parser.add_argument("--doc_umap_neighbors", type=int, default=10, help="문서 맵 UMAP n_neighbors")
    parser.add_argument("--doc_show_text", action="store_true", help="hover에 문서 본문 일부를 포함(HTML 용량 증가)")
    parser.add_argument(
        "--use_custom_topic_settings",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="(기본 ON) custom name/color 및 raw->custom remap을 적용. --no-use_custom_topic_settings 로 비활성화",
    )

    args = parser.parse_args()
    RUNTIME_USE_CUSTOM_TOPIC_SETTINGS = bool(args.use_custom_topic_settings)

    if not HAS_PLOTLY:
        raise RuntimeError("plotly가 설치되어 있지 않습니다. pip install plotly")

    base_out_dir = Path(args.base_out_dir)
    run_dir = resolve_run_dir(args.run_dir, base_out_dir)

    # Resolve inputs (supports prefixed names + chunks)
    if args.papers_file != "auto":
        topics_path = Path(args.papers_file)
        resolved_mode = args.mode
    else:
        topics_path, summary_path, resolved_mode = resolve_run_inputs(run_dir, mode=args.mode, file_prefix=args.file_prefix)

    if args.summary_file != "auto":
        summary_path = Path(args.summary_file)

    if args.out_dir == "auto":
        out_dir = run_dir / "visualizations"
    else:
        out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not topics_path.exists():
        raise FileNotFoundError(f"topics(jsonl)이 없습니다: {topics_path}")
    if not summary_path.exists():
        raise FileNotFoundError(f"topic_summary.csv을 찾을 수 없습니다: {summary_path}")

    print(f"[INFO] run_dir:   {run_dir}")
    print(f"[INFO] mode:      {resolved_mode}")
    print(f"[INFO] topics:    {topics_path}")
    print(f"[INFO] summary:   {summary_path}")
    print(f"[INFO] out_dir:   {out_dir}")

    docs_df = load_jsonl_df(topics_path)
    if docs_df.empty:
        raise ValueError(f"{topics_path.name}이 비어있습니다.")
    # topic_id가 None이면 제외(= -2)
    if "topic_id" in docs_df.columns:
        docs_df = docs_df.dropna(subset=["topic_id"]).copy()
    else:
        raise ValueError(f"{topics_path.name}에 topic_id 컬럼이 없습니다.")

    # normalize
    docs_df["topic_id"] = pd.to_numeric(docs_df["topic_id"], errors="coerce")
    docs_df = docs_df.dropna(subset=["topic_id"]).copy()
    docs_df["topic_id"] = docs_df["topic_id"].astype(int)

    # ---- 2-step id reconciliation ----
    raw_to_custom_map: Dict[int, int] = {}
    if RUNTIME_USE_CUSTOM_TOPIC_SETTINGS:
        # step-1) infer raw->custom map from chunks/papers rows (topic_name prefix -> topic_id)
        raw_to_custom_map = infer_topic_id_remap_from_docs(docs_df)
        if raw_to_custom_map:
            changed = sum(1 for k, v in raw_to_custom_map.items() if int(k) != int(v))
            print(f"[INFO] Inferred raw->custom topic id map: {len(raw_to_custom_map)} pairs (changed={changed})")

        # step-2a) remap top_topics ids (important for 1순위/2순위 계산 일관성)
        docs_df = remap_chunk_top_topics_ids(docs_df, raw_to_custom_map)
    else:
        print("[INFO] Custom topic settings disabled: skip raw->custom remap and custom name/color overrides")

    # NOTE: For longitudinal trend analysis, chunks are normalized to papers by default.
    # For chunks mode, optionally aggregate to paper-normalized long-form rows for distribution/time/flow charts
    # (prevents papers with many chunks from dominating the counts)
    agg_df = None
    if resolved_mode == "chunks" and args.aggregate_by_paper:
        try:
            agg_df = aggregate_chunks_to_papers_normalized(docs_df)
            # agg_df rows are (paper_id, topic_id) with weights; number of unique papers is below
            n_papers = agg_df["paper_id"].nunique() if (agg_df is not None and (not agg_df.empty) and "paper_id" in agg_df.columns) else None
            if n_papers is not None:
                print(f"[INFO] Aggregated chunks -> papers (normalized, default-on): {len(docs_df)} chunks -> {n_papers} papers")
            else:
                print(f"[INFO] Aggregated chunks -> papers (normalized, default-on): {len(docs_df)} chunks -> {len(agg_df)} rows")
        except Exception as e:
            print(f"[WARNING] aggregate_by_paper(normalized) failed: {e}. Will proceed with chunk-level charts.")
            agg_df = None

    charts_df = agg_df if agg_df is not None else docs_df

    topic_summary = load_topic_summary(summary_path)
    # step-2b) remap topic_summary.Topic to custom ids, then apply custom names again
    topic_summary = remap_topic_summary_topic_ids(topic_summary, raw_to_custom_map)
    topic_summary = apply_custom_topic_names(topic_summary)

    # ---- export: full doc → topic assignment list ----
    export_paper_topic_assignments(
        papers_df=charts_df,
        topic_summary=topic_summary,
        out_path=out_dir / "paper_topic_assignments.csv",
        source_jsonl_path=topics_path,
    )

    # ---- visualizations ----
    create_topic_table(topic_summary, out_dir / "viz_00_topic_table.html", top_n=args.table_top_n)
    create_keywords_barchart(topic_summary, out_dir / "viz_01_keywords_barchart.html", top_n_topics=args.top_topics, top_k_keywords=args.top_k_keywords)
    create_topic_size_chart(topic_summary, out_dir / "viz_02_topic_size.html", top_n=args.topic_size_top_n)
    create_topic_size_chart_02a(charts_df, topic_summary, out_dir / "viz_02_a_topic_size_by_name.html", top_n=args.topic_size_top_n)
    create_topic_size_chart_02b_chunks(docs_df, topic_summary, out_dir / "viz_02_b_topic_size_by_name_chunks.html", top_n=args.topic_size_top_n)
    create_topics_over_time(charts_df, topic_summary, out_dir / "viz_03_topics_over_time.html", top_topics=args.over_time_top_n)
    # (2) Topic Prevalence Over Time (Heatmap)
    create_topic_prevalence_heatmap_log1p(
        charts_df, topic_summary,
        out_dir / "viz_04_topic_prevalence_heatmap.html",
        top_topics=20,
    )

    # (3) Topic Lifecycle Timeline - handled by separate script (removed from here)
    create_corner_distribution(charts_df, topic_summary, out_dir / "viz_04_corner_distribution.html", top_topics=args.corner_top_n)
    create_role_distribution(charts_df, topic_summary, out_dir / "viz_05_role_distribution.html", top_topics=args.role_top_n)
    # create_function_distribution(charts_df, topic_summary, out_dir / "viz_06_function_distribution.html", top_topics=args.function_top_n)
    create_topic_role_heatmap(charts_df, topic_summary, out_dir / "viz_07_topic_role_heatmap.html", top_topics=args.role_heatmap_top_n)
    create_outlier_analysis(charts_df, out_dir / "viz_08_outlier_analysis.html")

    # (6) Corner → Topic Flow (Aggregated) Sankey
    create_corner_to_topic_flow_sankey(
        charts_df, topic_summary,
        out_dir / "viz_09_corner_topic_flow_sankey.html",
        top_topics=args.flow_top_topics,
        top_corners=args.flow_top_corners,
        min_edge=args.flow_min_edge,
    )
    # (9_b) IssueRole → Topic Flow (Aggregated)
    create_role_to_topic_flow_sankey(
        charts_df, topic_summary,
        out_dir / "viz_09_b_issue_role_topic_flow_sankey.html",
        top_topics=args.flow_top_topics,
        top_roles=args.role_top_n,
        min_edge=args.flow_min_edge,
    )

    # (7) Topic Diffusion Lead-Lag Between Corners
    create_corner_leadlag_heatmap(
        charts_df,
        out_dir / "viz_10_corner_leadlag_between_corners.html",
        top_corners=args.corner_leadlag_top_corners,
        top_topics=args.corner_leadlag_top_topics,
    )

    # (6_a/6_b) Topic Lifecycle outputs from 04_a (single-run integration)
    if args.include_issue_lifecycle:
        run_issue_lifecycle_from_04a(
            charts_df=charts_df,
            topic_summary=topic_summary,
            summary_path=summary_path,
            run_dir=run_dir,
            out_dir=out_dir,
            top_topics=args.lifecycle_top_n,
            prevalence_threshold=args.lifecycle_prevalence_threshold,
        )

    # 문서(논문/청크) 레벨 2D 맵은 항상 생성
    map_level = (args.doc_map_level or "auto").strip().lower()
    if map_level == "auto":
        map_level = "chunks" if resolved_mode == "chunks" else "papers"

    map_df = docs_df
    if map_level == "papers" and resolved_mode == "chunks":
        map_df = agg_df if agg_df is not None else charts_df

    create_document_map(
        papers_df=map_df,
        topic_summary=topic_summary,
        out_dir=out_dir,
        embedding_model=args.doc_embedding_model,
        max_papers=args.doc_max_papers,
        doc_max_chars=args.doc_max_chars,
        umap_neighbors=args.doc_umap_neighbors,
        hide_hover_text=not args.doc_show_text,
    )

    # index.html
    html_files = sorted([p.name for p in out_dir.glob("viz_*.html")])
    idx = out_dir / "index.html"
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    links = "\n".join([f'<li><a href="{name}">{name}</a></li>' for name in html_files])
    idx.write_text(
        "\n".join([
            "<!doctype html>",
            "<html lang='ko'><head><meta charset='utf-8'><title>BERTopic Visualizations</title></head>",
            "<body>",
            "<h2>BERTopic Visualizations</h2>",
            f"<p>Generated: {now}</p>",
            "<ul>",
            links,
            "</ul>",
            "<p>가장 먼저 <b>viz_00_topic_table.html</b>과 <b>viz_02_topic_size.html</b>부터 확인하는 것을 추천합니다.</p>",
            "</body></html>",
        ]),
        encoding="utf-8",
    )
    print(f"[OUTPUT] {idx}")

    print("\n" + "=" * 60)
    print("시각화 완료")
    print("=" * 60)
    print(f"Output Directory: {out_dir}")


if __name__ == "__main__":
    main()

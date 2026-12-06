#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
04_f_topic_lifecycle_viz.py

04_a_topic_lifecycle_issue.py 의 Topic Lifecycle 시각화를 독립 스크립트로 분리.
세부 시각화 요소를 이 파일 상단 CONFIG 구역에서 한 번에 조정 가능.

출력:
- <run_dir>/visualizations/viz_06_a_topic_lifecycle_timeline.html
- <run_dir>/visualizations/viz_06_b_topic_lifecycle_violin.html
- <run_dir>/visualizations/viz_06_c_topic_lifecycle_bw.html
- <run_dir>/issue_topic_prevalence.csv
- <run_dir>/topic_lifecycle.csv

실행 예:
    python src/04_f_topic_lifecycle_viz.py \
        --run_dir data_processed/sub_runs/chunks_no_editorial_20260301_011310
"""

import json
import re
from pathlib import Path
import argparse
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.colors import sample_colorscale


# =============================================================================
# ██████╗  CONFIG — 시각화 요소를 여기서 조정하세요
# =============================================================================

# ── 데이터 필터 ──────────────────────────────────────────────────────────────
TOP_TOPICS: int = 30
PREVALENCE_THRESHOLD: float = 0.005   # observed dot 표시 최소 prevalence

# ── 컬러스케일 (06_a lifespan 그라데이션) ─────────────────────────────────────
# "Plasma", "Viridis", "Inferno", "Turbo", "Cividis" 등
COLORSCALE: str = "Plasma"
COLORSCALE_REVERSE: bool = True       # True → 낮은 값이 밝게

# ── 06_a 라이프스팬 바 두께 ───────────────────────────────────────────────────
LIFESPAN_BAR_WIDTH: int = 48

# ── Observed dot ─────────────────────────────────────────────────────────────
OBSERVED_DOT_SIZE: int = 6
OBSERVED_DOT_COLOR: str = "#2c3e50"

# ── Peak diamond ─────────────────────────────────────────────────────────────
PEAK_DIAMOND_SIZE: int = 10
PEAK_DIAMOND_COLOR: str = "#d35400"

# ── 06_b Violin band 두께 범위 (axis unit, 0~0.5 사이 권장) ──────────────────
VIOLIN_MIN_HALF: float = 0.04
VIOLIN_MAX_HALF: float = 0.45
VIOLIN_BAND_COLOR: str = "rgba(108,122,137,0.55)"
VIOLIN_BAND_LINE_COLOR: str = "#6c7a89"

# ── 06_c 인쇄 최적화 컬러 팔레트 ─────────────────────────────────────────────
# x축 = 호수(1~59). 컬러스케일은 colorblind-safe & 인쇄(CMYK)에서 가독성 좋은
# perceptually-uniform 팔레트를 권장.
# 후보: "Turbo", "Plasma", "Viridis", "Inferno", "RdYlBu", "Spectral"
BW_COLORSCALE: str = "Turbo"       # 0.1~0.2 구간에서 파랑→초록→노랑으로 색상 구별이 가장 뚜렷
BW_COLORSCALE_REVERSE: bool = False  # False → 낮은 prevalence = 파랑, 높은 = 빨강·노랑
BW_CMAX_CLIP: float = 0.22         # 정규화 상한 클리핑: 실제 max 대신 이 값을 cmax로 사용
                                   # 0.1~0.2 구간이 컬러스케일 중간 영역에 더 넓게 펼쳐짐
                                   # 이 값보다 높은 prevalence는 모두 최대 색상으로 표시
BW_GAMMA: float = 0.7              # 감마 보정 (클리핑과 병행하므로 0.7 권장)
                                   # 1.0 = 선형, <1 = 낮은값 구역 강조
BW_OBSERVED_DOT_COLOR: str = "#222222"
BW_PEAK_DIAMOND_COLOR: str = "#ffffff"   # 흰색 다이아몬드: Turbo 진한 배경에서 선명하게 표시
BW_X_TICK_STEP: int = 5            # 호수 눈금 간격 (1, 5, 10, … 55, 59)

# ── 06_d 컬러 버전 (호수 x축) ──────────────────────────────────────────────────
# viz_06_c(Turbo)와 동일한 x축(호수)을 사용하되, 선명한 컬러 팔레트로 표현
# 후보: "Plasma", "Inferno", "Magma", "RdYlBu", "Spectral"
COLOR_COLORSCALE: str = "Viridis"  # 빨강 없음: 진보라→파랑→녹색→노란
COLOR_COLORSCALE_REVERSE: bool = True   # True → 낮은 prevalence = 밝은 노란, 높은 = 진보라(진함)
COLOR_CMAX_CLIP: float = 0.3       # 0.0~0.3 구간 색상 구별력 강화용 상한 클리핑
COLOR_GAMMA: float = 0.5           # 감마 보정: 낮을수록 저값 구간 색상 분산 강화 (0.7→0.5)
COLOR_OBSERVED_DOT_COLOR: str = "#1a1a1a"
COLOR_PEAK_DIAMOND_COLOR: str = "#e74c3c"  # 붉은색: Viridis 배경에서 선명
COLOR_PEAK_DIAMOND_SIZE: int = 14          # 다이아몬드 크기 (전역 PEAK_DIAMOND_SIZE=10보다 크게)
COLOR_SEGMENT_STEP: int = 2               # 색상 변경 구간 (호수 단위): 2 = 2호마다 색 전환
COLOR_X_TICK_STEP: int = 5

# ── 레이아웃 ─────────────────────────────────────────────────────────────────
FIGURE_WIDTH: int = 1350
FIGURE_HEIGHT_PER_TOPIC: int = 56     # 토픽 1개당 높이 (px), 최소 500px

# ── 폰트 (04_e_visualization_figures.py와 동일 후보 순서) ─────────────────────
FONT_COLOR: str = "#1f1f1f"
FONT_FAMILY: str = "AppleGothic, NanumSquare Neo, NanumGothic, NanumBarunGothic, Malgun Gothic, Noto Sans CJK KR, Noto Sans CJK JP, sans-serif"
FONT_SIZE_TICK: float = 20  # 04_e fontsize=15 에 맞춤 (plotly px, scale=2 PNG 기준)

# ── x축 눈금 후보 연도 ────────────────────────────────────────────────────────
X_TICK_PREFERRED_YEARS: List[int] = [1996, 2000, 2005, 2010, 2015, 2020, 2025]

# ── 커스텀 토픽 이름 (topic_id → 표시명, 비워두면 CSV 이름 사용) ───────────────
TOPIC_CUSTOM_NAME_OVERRIDES: Dict[int, str] = {
    1:  "영문학·언어·교육",
    2:  "페미니즘·젠더·사회",
    3:  "맑스·근대성·자본",
    4:  "영화·미디어·기억",
    5:  "영미시·시학·낭만주의",
    6:  "인종·정체성·세계화",
    7:  "로맨스·가정·서사",
    8:  "동물·자연·인공",
    9:  "문화·역사·대중",
    10: "주체·정동·철학",
    11: "제국·무역·탈식민",
    12: "폭력·정치·국가",
    13: "대학·인문학·교육",
    14: "번역·출판·텍스트",
}

# =============================================================================
# 이하 코드는 직접 수정하지 않아도 됩니다
# =============================================================================


def _safe_int(x) -> Optional[int]:
    try:
        if x is None:
            return None
        s = "".join(ch for ch in str(x) if ch.isdigit())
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
    """topic_summary.csv → topic_id 표시명 맵. OVERRIDES가 항상 최우선."""
    mp: Dict[int, str] = dict(TOPIC_CUSTOM_NAME_OVERRIDES)
    if not topic_summary_csv.exists():
        return mp
    try:
        df = pd.read_csv(topic_summary_csv, encoding="utf-8-sig")
    except Exception:
        df = pd.read_csv(topic_summary_csv)
    name_col = "CustomName" if "CustomName" in df.columns else ("Name" if "Name" in df.columns else None)
    if name_col is None or "Topic" not in df.columns:
        return mp
    for _, r in df.iterrows():
        try:
            tid = int(r["Topic"])
            nm = str(r[name_col]).strip()
            if nm:
                mp.setdefault(tid, nm)
        except Exception:
            continue
    mp.update(TOPIC_CUSTOM_NAME_OVERRIDES)
    return mp


def resolve_run_dir(run_dir_arg: str) -> Path:
    if not run_dir_arg or run_dir_arg in {"auto", "latest"}:
        # 우선순위 1: sub_runs(04_e와 동일한 분석 결과 폴더) 중 chunks_with_topics.jsonl 보유 폴더
        sub_root = Path("data_processed/sub_runs")
        if sub_root.exists():
            sub_candidates = [
                d for d in sub_root.iterdir()
                if d.is_dir() and (d / "chunks_with_topics.jsonl").exists()
            ]
            if sub_candidates:
                return sorted(sub_candidates, key=lambda p: p.stat().st_mtime, reverse=True)[0]
        # 우선순위 2: 기존 runs/papers_* fallback
        runs_root = Path("data_processed/runs")
        candidates = sorted(runs_root.glob("papers_*"), key=lambda p: p.stat().st_mtime, reverse=True)
        if not candidates:
            raise FileNotFoundError(
                "No run folders found under data_processed/sub_runs or data_processed/runs."
            )
        return candidates[0]
    p = Path(run_dir_arg)
    if p.exists() and p.is_dir():
        return p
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
    """issue_no_num → year 매핑 (각 호의 중앙값 연도)."""
    df = papers.copy()
    df = ensure_issue_no_num(df)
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
    mp = df.groupby("issue_no_num")["year_num"].median().round().astype(int).to_dict()
    return {int(k): int(v) for k, v in mp.items()}


def aggregate_chunks_to_papers_normalized(chunks_df: pd.DataFrame) -> pd.DataFrame:
    """청크 단위 → 논문 단위 정규화 집계 (weight 합산 후 논문 내 비율 정규화)."""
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
        raise ValueError("chunks_df에 paper_id 계열 컬럼이 없습니다.")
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
        n_chunks_map = df.groupby(pid_col).size().to_dict()
        hard_backoff = 0.02
        for pid, sub in df.groupby(pid_col):
            acc: Dict[int, float] = {}
            hard_vc = sub["topic_id"].value_counts()
            hard_total = float(hard_vc.sum())
            hard_dist = {int(tid): float(cnt) / hard_total for tid, cnt in hard_vc.items()} if hard_total > 0 else {}
            for _, r in sub.iterrows():
                for item in (r.get("top_topics") if isinstance(r.get("top_topics"), list) else []):
                    try:
                        tid = int(item.get("topic_id"))
                        pr = float(item.get("prob"))
                    except Exception:
                        continue
                    if tid < 0 or tid not in valid_topic_ids:
                        continue
                    acc[tid] = acc.get(tid, 0.0) + pr
            denom = float(n_chunks_map.get(pid, len(sub)) or 1)
            for tid in list(acc.keys()):
                acc[tid] /= denom
            if hard_dist:
                for tid in hard_dist.keys():
                    acc.setdefault(tid, 0.0)
            soft_total = float(sum(acc.values()))
            if soft_total > 0 and hard_dist:
                for tid in list(acc.keys()):
                    acc[tid] = (1.0 - hard_backoff) * acc[tid] / soft_total + hard_backoff * hard_dist.get(tid, 0.0)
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


def build_issue_topic_prevalence(papers: pd.DataFrame, top_topics: int = 40) -> pd.DataFrame:
    df = papers.copy()
    df = ensure_issue_no_num(df)
    if "topic_id" not in df.columns:
        raise ValueError("topic_id 컬럼이 없습니다.")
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
    return out.sort_values(["issue_no_num", "topic_id"]).reset_index(drop=True)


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
    return out.sort_values(["lifespan_issues", "max_prevalence"], ascending=[True, False]).reset_index(drop=True)


def _x_tick_vals(issue_year_map: Dict[int, int], issue_prev: pd.DataFrame) -> List[int]:
    years_all = [int(y) for y in issue_year_map.values() if y is not None]
    if years_all:
        y_min, y_max = int(min(years_all)), int(max(years_all))
        tick_vals = [y for y in X_TICK_PREFERRED_YEARS if y_min <= y <= y_max]
        if not tick_vals:
            start = (y_min // 5) * 5
            tick_vals = list(range(start, y_max + 1, 5))
    else:
        max_issue = int(issue_prev["issue_no_num"].max())
        tick_vals = [i for i in range(1, max_issue + 1) if i == 1 or i % 5 == 0]
    return tick_vals


def visualize_topic_lifecycle(
    issue_prev: pd.DataFrame,
    lifecycle: pd.DataFrame,
    topic_name_map: Dict[int, str],
    out_html: Path,
    top_topics: int = TOP_TOPICS,
    prevalence_threshold: float = PREVALENCE_THRESHOLD,
    issue_year_map: Optional[Dict[int, int]] = None,
) -> None:
    """viz_06_a — lifespan 바를 prevalence 색상 그라데이션으로 표현."""
    if issue_prev.empty or lifecycle.empty:
        raise ValueError("issue_prev 또는 lifecycle이 비어 있습니다.")

    issue_year_map = issue_year_map or {}

    def _x(issue_no: int) -> int:
        try:
            return int(issue_year_map.get(int(issue_no), int(issue_no)))
        except Exception:
            return int(issue_no)

    life = lifecycle.sort_values(["max_prevalence", "lifespan_issues"], ascending=[False, False]).head(int(top_topics)).copy()
    life["topic_name"] = life["topic_id"].map(lambda t: (topic_name_map.get(int(t), f"Topic {int(t)}") or f"Topic {int(t)}")[:30])

    obs = issue_prev[issue_prev["prevalence"] >= float(prevalence_threshold)].copy()
    obs = obs[obs["topic_id"].isin(life["topic_id"].astype(int).tolist())]
    peak_rows = (
        issue_prev.sort_values(["topic_id", "prevalence", "issue_no_num"], ascending=[True, False, True])
        .groupby("topic_id").head(1)
    )
    peak_rows = peak_rows[peak_rows["topic_id"].isin(life["topic_id"].astype(int).tolist())]
    tname = life.set_index("topic_id")["topic_name"].to_dict()

    birth_map    = life.set_index("topic_id")["birth_issue_no"].to_dict()
    death_map    = life.set_index("topic_id")["death_issue_no"].to_dict()
    peak_iss_map = life.set_index("topic_id")["peak_issue_no"].to_dict()
    lifespan_map = life.set_index("topic_id")["lifespan_issues"].to_dict()
    maxprev_map  = life.set_index("topic_id")["max_prevalence"].to_dict()

    fig = go.Figure()

    # 범례 더미
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name="Observed",
                             marker=dict(size=OBSERVED_DOT_SIZE, color=OBSERVED_DOT_COLOR,
                                         line=dict(width=0.5, color="white")),
                             showlegend=True))
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name="Peak",
                             marker=dict(size=PEAK_DIAMOND_SIZE, color=PEAK_DIAMOND_COLOR,
                                         symbol="diamond", line=dict(width=1, color="white")),
                             showlegend=True))

    # 컬러바 전용 invisible trace
    cmin = 0.0
    cmax = float(issue_prev["prevalence"].max())
    if cmax <= 0.0:
        cmax = 1.0

    def _norm(v: float) -> float:
        return float(v) / cmax

    fig.add_trace(go.Scatter(
        x=[None], y=[None], mode="markers",
        marker=dict(size=0.1, color=[cmin, cmax], colorscale=COLORSCALE,
                    reversescale=COLORSCALE_REVERSE, cmin=cmin, cmax=cmax,
                    showscale=True, colorbar=dict(title="Prevalence")),
        showlegend=False, hoverinfo="skip",
    ))

    # (topic_id, issue_no_num) → prevalence
    prev_lookup: Dict[tuple, float] = {
        (int(r["topic_id"]), int(r["issue_no_num"])): float(r["prevalence"])
        for _, r in issue_prev.iterrows()
    }

    # Lifespan 바 (per-segment 색상)
    for _, r in life.iterrows():
        tid        = int(r["topic_id"])
        name       = r["topic_name"]
        birth      = int(r["birth_issue_no"])
        death      = int(r["death_issue_no"])
        peak_issue = int(r["peak_issue_no"])
        lifespan   = int(r["lifespan_issues"])
        mx         = float(r["max_prevalence"])

        issues = list(range(birth, death + 1))
        years  = [_x(iss) for iss in issues]
        vals   = [prev_lookup.get((tid, iss), 0.0) for iss in issues]

        for i in range(len(issues) - 1):
            v = 0.5 * (vals[i] + vals[i + 1])
            col = sample_colorscale(COLORSCALE, 1 - _norm(v) if COLORSCALE_REVERSE else _norm(v))[0]
            fig.add_trace(go.Scatter(
                x=[years[i], years[i + 1]],
                y=[name, name],
                mode="lines",
                line=dict(width=LIFESPAN_BAR_WIDTH, color=col),
                showlegend=False,
                hovertemplate=(
                    f"<b>{name}</b><br>Year {years[i]}–{years[i+1]}"
                    f"<br>Issue {issues[i]}–{issues[i+1]}호"
                    f"<br>Prevalence {v:.4f}"
                    f"<br>Birth {birth}호 | Peak {peak_issue}호 | Death {death}호"
                    f"<br>Lifespan {lifespan} issues | Max Prevalence {mx:.4f}<extra></extra>"
                ),
            ))

    # Observed dots
    if not obs.empty:
        obs2 = obs.copy()
        obs2["topic_name"] = obs2["topic_id"].map(lambda t: tname.get(int(t), f"Topic {int(t)}")[:30])
        obs2["birth"]      = obs2["topic_id"].map(lambda t: birth_map.get(int(t), np.nan))
        obs2["death"]      = obs2["topic_id"].map(lambda t: death_map.get(int(t), np.nan))
        obs2["peak_issue"] = obs2["topic_id"].map(lambda t: peak_iss_map.get(int(t), np.nan))
        obs2["lifespan"]   = obs2["topic_id"].map(lambda t: lifespan_map.get(int(t), np.nan))
        obs2["maxprev"]    = obs2["topic_id"].map(lambda t: maxprev_map.get(int(t), np.nan))
        obs2["prev_txt"]   = obs2["prevalence"].round(4).astype(str)
        fig.add_trace(go.Scatter(
            x=obs2["issue_no_num"].map(lambda v: _x(int(v))),
            y=obs2["topic_name"],
            mode="markers",
            marker=dict(size=OBSERVED_DOT_SIZE, color=OBSERVED_DOT_COLOR,
                        line=dict(width=0.5, color="white")),
            name="Observed", showlegend=False,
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

    # Peak diamonds
    if not peak_rows.empty:
        fig.add_trace(go.Scatter(
            x=peak_rows["issue_no_num"].map(lambda v: _x(int(v))),
            y=peak_rows["topic_id"].map(lambda t: tname.get(int(t), f"Topic {int(t)}")[:30]),
            mode="markers",
            marker=dict(size=PEAK_DIAMOND_SIZE, color=PEAK_DIAMOND_COLOR,
                        symbol="diamond", line=dict(width=1, color="white")),
            name="Peak", showlegend=False,
            customdata=peak_rows["issue_no_num"].fillna(-1).astype(int).values,
            hovertemplate="Peak<br>Year %{x}<br>Issue %{customdata}호<br>Topic %{y}<extra></extra>",
        ))

    tick_vals = _x_tick_vals(issue_year_map, issue_prev)
    fig.update_layout(
        title="Topic Lifecycle Timeline",
        height=max(500, FIGURE_HEIGHT_PER_TOPIC * len(life)),
        width=FIGURE_WIDTH,
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        font=dict(family=FONT_FAMILY, color=FONT_COLOR),
    )
    fig.update_yaxes(type="category", categoryorder="array",
                     categoryarray=life["topic_name"].tolist(), title_text="",
                     tickfont=dict(size=FONT_SIZE_TICK, color=FONT_COLOR, family=FONT_FAMILY))
    fig.update_xaxes(title_text="", tickmode="array",
                     tickvals=tick_vals, ticktext=[str(v) for v in tick_vals])
    out_html.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(out_html))

    # PNG: 한국어 라벨로 교체 후 저장
    for tr in fig.data:
        if tr.name == "Observed":
            tr.name = "관측점"
        elif tr.name == "Peak":
            tr.name = "최고점"
        try:
            if getattr(tr.marker, 'showscale', None) is True:
                tr.marker.colorbar.title = dict(text='점유율')
        except Exception:
            pass
    fig.update_layout(title="")
    out_png = out_html.with_suffix(".png")
    fig.write_image(str(out_png), scale=2)


def visualize_topic_violin(
    issue_prev: pd.DataFrame,
    lifecycle: pd.DataFrame,
    topic_name_map: Dict[int, str],
    out_html: Path,
    top_topics: int = TOP_TOPICS,
    prevalence_threshold: float = PREVALENCE_THRESHOLD,
    issue_year_map: Optional[Dict[int, int]] = None,
) -> None:
    """viz_06_b — lifespan 바의 두께(ribbon)로 prevalence를 표현."""
    if issue_prev.empty or lifecycle.empty:
        raise ValueError("issue_prev 또는 lifecycle이 비어 있습니다.")

    issue_year_map = issue_year_map or {}

    def _x(issue_no: int) -> int:
        try:
            return int(issue_year_map.get(int(issue_no), int(issue_no)))
        except Exception:
            return int(issue_no)

    life = lifecycle.sort_values(["max_prevalence", "lifespan_issues"], ascending=[False, False]).head(int(top_topics)).copy()
    life["topic_name"] = life["topic_id"].map(lambda t: (topic_name_map.get(int(t), f"Topic {int(t)}") or f"Topic {int(t)}")[:30])

    obs = issue_prev[issue_prev["prevalence"] >= float(prevalence_threshold)].copy()
    obs = obs[obs["topic_id"].isin(life["topic_id"].astype(int).tolist())]
    peak_rows = (
        issue_prev.sort_values(["topic_id", "prevalence", "issue_no_num"], ascending=[True, False, True])
        .groupby("topic_id").head(1)
    )
    peak_rows = peak_rows[peak_rows["topic_id"].isin(life["topic_id"].astype(int).tolist())]
    tname = life.set_index("topic_id")["topic_name"].to_dict()

    birth_map    = life.set_index("topic_id")["birth_issue_no"].to_dict()
    death_map    = life.set_index("topic_id")["death_issue_no"].to_dict()
    peak_iss_map = life.set_index("topic_id")["peak_issue_no"].to_dict()
    lifespan_map = life.set_index("topic_id")["lifespan_issues"].to_dict()
    maxprev_map  = life.set_index("topic_id")["max_prevalence"].to_dict()

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name="Observed",
                             marker=dict(size=OBSERVED_DOT_SIZE, color=OBSERVED_DOT_COLOR,
                                         line=dict(width=0.5, color="white")),
                             showlegend=True))
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name="Peak",
                             marker=dict(size=PEAK_DIAMOND_SIZE, color=PEAK_DIAMOND_COLOR,
                                         symbol="diamond", line=dict(width=1, color="white")),
                             showlegend=True))

    cmax = float(issue_prev["prevalence"].max())
    if cmax <= 0.0:
        cmax = 1.0

    def _norm(v: float) -> float:
        return max(0.0, min(1.0, float(v) / cmax))

    def _halfwidth(v: float) -> float:
        return VIOLIN_MIN_HALF + (VIOLIN_MAX_HALF - VIOLIN_MIN_HALF) * _norm(v)

    prev_lookup: Dict[tuple, float] = {
        (int(r["topic_id"]), int(r["issue_no_num"])): float(r["prevalence"])
        for _, r in issue_prev.iterrows()
    }

    topic_order = life["topic_name"].tolist()
    topic_to_y = {nm: i for i, nm in enumerate(topic_order)}

    for _, r in life.iterrows():
        tid        = int(r["topic_id"])
        name       = r["topic_name"]
        birth      = int(r["birth_issue_no"])
        death      = int(r["death_issue_no"])
        peak_issue = int(r["peak_issue_no"])
        lifespan   = int(r["lifespan_issues"])
        mx         = float(r["max_prevalence"])

        issues = list(range(birth, death + 1))
        if len(issues) < 2:
            continue
        years = np.array([_x(iss) for iss in issues], dtype=float)
        vals  = np.array([prev_lookup.get((tid, iss), 0.0) for iss in issues], dtype=float)

        t = np.arange(len(issues), dtype=float)
        t_dense = np.linspace(t.min(), t.max(), int(max(60, len(issues) * 6)))
        years_dense = np.interp(t_dense, t, years)
        vals_dense  = np.interp(t_dense, t, vals)

        y0 = float(topic_to_y.get(name, 0))
        hw = np.array([_halfwidth(v) for v in vals_dense], dtype=float)
        x_poly = np.concatenate([years_dense, years_dense[::-1]])
        y_poly = np.concatenate([y0 + hw, (y0 - hw)[::-1]])

        fig.add_trace(go.Scatter(
            x=x_poly, y=y_poly, mode="lines",
            line=dict(width=1, color=VIOLIN_BAND_LINE_COLOR),
            fill="toself", fillcolor=VIOLIN_BAND_COLOR,
            showlegend=False,
            hovertemplate=(
                f"<b>{name}</b>"
                f"<br>Birth {birth}호 | Peak {peak_issue}호 | Death {death}호"
                f"<br>Lifespan {lifespan} issues | Max Prevalence {mx:.4f}<extra></extra>"
            ),
        ))

    fig.update_yaxes(tickmode="array",
                     tickvals=list(range(len(topic_order))),
                     ticktext=topic_order,
                     tickfont=dict(size=FONT_SIZE_TICK, color=FONT_COLOR, family=FONT_FAMILY))

    # Observed dots
    if not obs.empty:
        obs2 = obs.copy()
        obs2["topic_name"] = obs2["topic_id"].map(lambda t: tname.get(int(t), f"Topic {int(t)}")[:30])
        obs2["birth"]      = obs2["topic_id"].map(lambda t: birth_map.get(int(t), np.nan))
        obs2["death"]      = obs2["topic_id"].map(lambda t: death_map.get(int(t), np.nan))
        obs2["peak_issue"] = obs2["topic_id"].map(lambda t: peak_iss_map.get(int(t), np.nan))
        obs2["lifespan"]   = obs2["topic_id"].map(lambda t: lifespan_map.get(int(t), np.nan))
        obs2["maxprev"]    = obs2["topic_id"].map(lambda t: maxprev_map.get(int(t), np.nan))
        obs2["prev_txt"]   = obs2["prevalence"].round(4).astype(str)
        fig.add_trace(go.Scatter(
            x=obs2["issue_no_num"].map(lambda v: _x(int(v))),
            y=obs2["topic_name"].map(lambda nm: float(topic_to_y.get(nm, 0))),
            mode="markers",
            marker=dict(size=OBSERVED_DOT_SIZE, color=OBSERVED_DOT_COLOR,
                        line=dict(width=0.5, color="white")),
            name="Observed", showlegend=False,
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

    # Peak diamonds
    if not peak_rows.empty:
        fig.add_trace(go.Scatter(
            x=peak_rows["issue_no_num"].map(lambda v: _x(int(v))),
            y=peak_rows["topic_id"].map(
                lambda t: float(topic_to_y.get(tname.get(int(t), f"Topic {int(t)}")[:30], 0))),
            mode="markers",
            marker=dict(size=PEAK_DIAMOND_SIZE, color=PEAK_DIAMOND_COLOR,
                        symbol="diamond", line=dict(width=1, color="white")),
            name="Peak", showlegend=False,
            customdata=peak_rows["issue_no_num"].fillna(-1).astype(int).values,
            hovertemplate="Peak<br>Year %{x}<br>Issue %{customdata}호<br>Topic %{y}<extra></extra>",
        ))

    tick_vals = _x_tick_vals(issue_year_map, issue_prev)
    fig.update_layout(
        title="Topic Lifecycle Timeline (Width=Prevalence)",
        height=max(500, FIGURE_HEIGHT_PER_TOPIC * len(life)),
        width=FIGURE_WIDTH,
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        font=dict(family=FONT_FAMILY, color=FONT_COLOR),
    )
    fig.update_xaxes(title_text="", tickmode="array",
                     tickvals=tick_vals, ticktext=[str(v) for v in tick_vals])
    fig.update_yaxes(title_text="")
    out_html.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(out_html))

    # PNG: 한국어 라벨로 교체 후 저장
    for tr in fig.data:
        if tr.name == "Observed":
            tr.name = "관측점"
        elif tr.name == "Peak":
            tr.name = "최고점"
        try:
            if getattr(tr.marker, 'showscale', None) is True:
                tr.marker.colorbar.title = dict(text='점유율')
        except Exception:
            pass
    fig.update_layout(title="")
    out_png = out_html.with_suffix(".png")
    fig.write_image(str(out_png), scale=2)


def visualize_topic_lifecycle_bw(
    issue_prev: pd.DataFrame,
    lifecycle: pd.DataFrame,
    topic_name_map: Dict[int, str],
    out_html: Path,
    top_topics: int = TOP_TOPICS,
    prevalence_threshold: float = PREVALENCE_THRESHOLD,
) -> None:
    """viz_06_c — x축 호수(1~59), 인쇄 최적화 컬러 팔레트(perceptually uniform)."""
    if issue_prev.empty or lifecycle.empty:
        raise ValueError("issue_prev 또는 lifecycle이 비어 있습니다.")

    life = lifecycle.sort_values(["max_prevalence", "lifespan_issues"], ascending=[False, False]).head(int(top_topics)).copy()
    life["topic_name"] = life["topic_id"].map(lambda t: (topic_name_map.get(int(t), f"Topic {int(t)}") or f"Topic {int(t)}")[:30])

    obs = issue_prev[issue_prev["prevalence"] >= float(prevalence_threshold)].copy()
    obs = obs[obs["topic_id"].isin(life["topic_id"].astype(int).tolist())]
    peak_rows = (
        issue_prev.sort_values(["topic_id", "prevalence", "issue_no_num"], ascending=[True, False, True])
        .groupby("topic_id").head(1)
    )
    peak_rows = peak_rows[peak_rows["topic_id"].isin(life["topic_id"].astype(int).tolist())]
    tname = life.set_index("topic_id")["topic_name"].to_dict()

    birth_map    = life.set_index("topic_id")["birth_issue_no"].to_dict()
    death_map    = life.set_index("topic_id")["death_issue_no"].to_dict()
    peak_iss_map = life.set_index("topic_id")["peak_issue_no"].to_dict()
    lifespan_map = life.set_index("topic_id")["lifespan_issues"].to_dict()
    maxprev_map  = life.set_index("topic_id")["max_prevalence"].to_dict()

    fig = go.Figure()

    # 범례 더미
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name="Observed",
                             marker=dict(size=OBSERVED_DOT_SIZE, color=BW_OBSERVED_DOT_COLOR,
                                         line=dict(width=0.5, color="white")),
                             showlegend=True))
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name="Peak",
                             marker=dict(size=PEAK_DIAMOND_SIZE, color=BW_PEAK_DIAMOND_COLOR,
                                         symbol="diamond", line=dict(width=1, color="white")),
                             showlegend=True))

    # 컬러바 전용 invisible trace
    cmin = 0.0
    cmax_real = float(issue_prev["prevalence"].max())
    if cmax_real <= 0.0:
        cmax_real = 1.0
    # BW_CMAX_CLIP: 0.1~0.2 구간이 컬러스케일 중간 영역에 더 넓게 펼쳐지도록 상한 클리핑
    cmax = min(cmax_real, BW_CMAX_CLIP) if BW_CMAX_CLIP > 0.0 else cmax_real

    def _norm(v: float) -> float:
        # 상한 클리핑 후 감마 보정: 0.1~0.2 구간 색상 구별력 강화
        raw = max(0.0, min(1.0, float(v) / cmax))
        return raw ** BW_GAMMA

    fig.add_trace(go.Scatter(
        x=[None], y=[None], mode="markers",
        marker=dict(size=0.1, color=[cmin, cmax], colorscale=BW_COLORSCALE,
                    reversescale=BW_COLORSCALE_REVERSE, cmin=cmin, cmax=cmax,
                    showscale=True, colorbar=dict(title="Prevalence")),
        showlegend=False, hoverinfo="skip",
    ))

    # (topic_id, issue_no_num) → prevalence
    prev_lookup: Dict[tuple, float] = {
        (int(r["topic_id"]), int(r["issue_no_num"])): float(r["prevalence"])
        for _, r in issue_prev.iterrows()
    }

    # Lifespan 바 — x축은 issue_no_num 그대로 사용
    for _, r in life.iterrows():
        tid        = int(r["topic_id"])
        name       = r["topic_name"]
        birth      = int(r["birth_issue_no"])
        death      = int(r["death_issue_no"])
        peak_issue = int(r["peak_issue_no"])
        lifespan   = int(r["lifespan_issues"])
        mx         = float(r["max_prevalence"])

        issues = list(range(birth, death + 1))
        vals   = [prev_lookup.get((tid, iss), 0.0) for iss in issues]

        for i in range(len(issues) - 1):
            v = 0.5 * (vals[i] + vals[i + 1])
            col = sample_colorscale(BW_COLORSCALE, 1 - _norm(v) if BW_COLORSCALE_REVERSE else _norm(v))[0]
            fig.add_trace(go.Scatter(
                x=[issues[i], issues[i + 1]],
                y=[name, name],
                mode="lines",
                line=dict(width=LIFESPAN_BAR_WIDTH, color=col),
                showlegend=False,
                hovertemplate=(
                    f"<b>{name}</b><br>Issue {issues[i]}–{issues[i+1]}호"
                    f"<br>Prevalence {v:.4f}"
                    f"<br>Birth {birth}호 | Peak {peak_issue}호 | Death {death}호"
                    f"<br>Lifespan {lifespan} issues | Max Prevalence {mx:.4f}<extra></extra>"
                ),
            ))

    # Observed dots
    if not obs.empty:
        obs2 = obs.copy()
        obs2["topic_name"] = obs2["topic_id"].map(lambda t: tname.get(int(t), f"Topic {int(t)}")[:30])
        obs2["birth"]      = obs2["topic_id"].map(lambda t: birth_map.get(int(t), np.nan))
        obs2["death"]      = obs2["topic_id"].map(lambda t: death_map.get(int(t), np.nan))
        obs2["peak_issue"] = obs2["topic_id"].map(lambda t: peak_iss_map.get(int(t), np.nan))
        obs2["lifespan"]   = obs2["topic_id"].map(lambda t: lifespan_map.get(int(t), np.nan))
        obs2["maxprev"]    = obs2["topic_id"].map(lambda t: maxprev_map.get(int(t), np.nan))
        obs2["prev_txt"]   = obs2["prevalence"].round(4).astype(str)
        fig.add_trace(go.Scatter(
            x=obs2["issue_no_num"].astype(int),
            y=obs2["topic_name"],
            mode="markers",
            marker=dict(size=OBSERVED_DOT_SIZE, color=BW_OBSERVED_DOT_COLOR,
                        line=dict(width=0.5, color="white")),
            name="Observed", showlegend=False,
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
                "Issue %{x}호<br>Topic %{y}<br>Prevalence %{customdata[5]}"
                "<br>Birth %{customdata[0]}호 | Death %{customdata[1]}호"
                "<br>Peak %{customdata[2]}호 | Lifespan %{customdata[3]} issues"
                "<br>Max Prevalence %{customdata[4]:.4f}<extra></extra>"
            ),
        ))

    # Peak diamonds
    if not peak_rows.empty:
        fig.add_trace(go.Scatter(
            x=peak_rows["issue_no_num"].astype(int),
            y=peak_rows["topic_id"].map(lambda t: tname.get(int(t), f"Topic {int(t)}")[:30]),
            mode="markers",
            marker=dict(size=PEAK_DIAMOND_SIZE, color=BW_PEAK_DIAMOND_COLOR,
                        symbol="diamond", line=dict(width=1, color="white")),
            name="Peak", showlegend=False,
            customdata=peak_rows["issue_no_num"].fillna(-1).astype(int).values,
            hovertemplate="Peak<br>Issue %{customdata}호<br>Topic %{y}<extra></extra>",
        ))

    # x축 눈금: 1, 5, 10, … , 55, 59
    max_issue = int(issue_prev["issue_no_num"].max())
    tick_vals = [1] + list(range(BW_X_TICK_STEP, max_issue, BW_X_TICK_STEP))
    if max_issue not in tick_vals:
        tick_vals.append(max_issue)

    fig.update_layout(
        title="Topic Lifecycle Timeline (Issue No., Print)",
        height=max(500, FIGURE_HEIGHT_PER_TOPIC * len(life)),
        width=FIGURE_WIDTH,
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(family=FONT_FAMILY, color=FONT_COLOR),
    )
    fig.update_yaxes(type="category", categoryorder="array",
                     categoryarray=life["topic_name"].tolist(), title_text="",
                     tickfont=dict(size=FONT_SIZE_TICK, color=FONT_COLOR, family=FONT_FAMILY))
    fig.update_xaxes(title_text="호수", tickmode="array",
                     tickvals=tick_vals, ticktext=[str(v) for v in tick_vals])
    out_html.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(out_html))

    # PNG: 한국어 라벨로 교체 후 저장
    for tr in fig.data:
        if tr.name == "Observed":
            tr.name = "관측점"
        elif tr.name == "Peak":
            tr.name = "최고점"
        try:
            if getattr(tr.marker, 'showscale', None) is True:
                tr.marker.colorbar.title = dict(text='점유율')
        except Exception:
            pass
    fig.update_layout(title="")
    out_png = out_html.with_suffix(".png")
    fig.write_image(str(out_png), scale=2)


def visualize_topic_lifecycle_color(
    issue_prev: pd.DataFrame,
    lifecycle: pd.DataFrame,
    topic_name_map: Dict[int, str],
    out_html: Path,
    top_topics: int = TOP_TOPICS,
    prevalence_threshold: float = PREVALENCE_THRESHOLD,
) -> None:
    """viz_06_d — x축 호수(1~59), 선명한 컬러 팔레트(Plasma 계열)."""
    if issue_prev.empty or lifecycle.empty:
        raise ValueError("issue_prev 또는 lifecycle이 비어 있습니다.")

    life = lifecycle.sort_values(["max_prevalence", "lifespan_issues"], ascending=[False, False]).head(int(top_topics)).copy()
    life["topic_name"] = life["topic_id"].map(lambda t: (topic_name_map.get(int(t), f"Topic {int(t)}") or f"Topic {int(t)}")[:30])

    obs = issue_prev[issue_prev["prevalence"] >= float(prevalence_threshold)].copy()
    obs = obs[obs["topic_id"].isin(life["topic_id"].astype(int).tolist())]
    peak_rows = (
        issue_prev.sort_values(["topic_id", "prevalence", "issue_no_num"], ascending=[True, False, True])
        .groupby("topic_id").head(1)
    )
    peak_rows = peak_rows[peak_rows["topic_id"].isin(life["topic_id"].astype(int).tolist())]
    tname = life.set_index("topic_id")["topic_name"].to_dict()

    birth_map    = life.set_index("topic_id")["birth_issue_no"].to_dict()
    death_map    = life.set_index("topic_id")["death_issue_no"].to_dict()
    peak_iss_map = life.set_index("topic_id")["peak_issue_no"].to_dict()
    lifespan_map = life.set_index("topic_id")["lifespan_issues"].to_dict()
    maxprev_map  = life.set_index("topic_id")["max_prevalence"].to_dict()

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name="Observed",
                             marker=dict(size=OBSERVED_DOT_SIZE, color=COLOR_OBSERVED_DOT_COLOR,
                                         line=dict(width=0.5, color="white")),
                             showlegend=True))
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name="Peak",
                             marker=dict(size=COLOR_PEAK_DIAMOND_SIZE, color=COLOR_PEAK_DIAMOND_COLOR,
                                         symbol="diamond", line=dict(width=1, color="white")),
                             showlegend=True))

    cmin = 0.0
    cmax_real = float(issue_prev["prevalence"].max())
    if cmax_real <= 0.0:
        cmax_real = 1.0
    cmax = min(cmax_real, COLOR_CMAX_CLIP) if COLOR_CMAX_CLIP > 0.0 else cmax_real

    def _norm(v: float) -> float:
        raw = max(0.0, min(1.0, float(v) / cmax))
        return raw ** COLOR_GAMMA

    fig.add_trace(go.Scatter(
        x=[None], y=[None], mode="markers",
        marker=dict(size=0.1, color=[cmin, cmax_real], colorscale=COLOR_COLORSCALE,
                    reversescale=COLOR_COLORSCALE_REVERSE, cmin=cmin, cmax=cmax_real,
                    showscale=True, colorbar=dict(title="Prevalence")),
        showlegend=False, hoverinfo="skip",
    ))

    prev_lookup: Dict[tuple, float] = {
        (int(r["topic_id"]), int(r["issue_no_num"])): float(r["prevalence"])
        for _, r in issue_prev.iterrows()
    }

    for _, r in life.iterrows():
        tid        = int(r["topic_id"])
        name       = r["topic_name"]
        birth      = int(r["birth_issue_no"])
        death      = int(r["death_issue_no"])
        peak_issue = int(r["peak_issue_no"])
        lifespan   = int(r["lifespan_issues"])
        mx         = float(r["max_prevalence"])

        issues = list(range(birth, death + 1))
        vals   = [prev_lookup.get((tid, iss), 0.0) for iss in issues]

        step = COLOR_SEGMENT_STEP
        for i in range(0, len(issues) - 1, step):
            end = min(i + step, len(issues) - 1)
            v = sum(vals[i:end + 1]) / (end - i + 1)
            col = sample_colorscale(COLOR_COLORSCALE, 1 - _norm(v) if COLOR_COLORSCALE_REVERSE else _norm(v))[0]
            fig.add_trace(go.Scatter(
                x=[issues[i], issues[end]],
                y=[name, name],
                mode="lines",
                line=dict(width=LIFESPAN_BAR_WIDTH, color=col),
                showlegend=False,
                hovertemplate=(
                    f"<b>{name}</b><br>Issue {issues[i]}\u2013{issues[end]}\ud638"
                    f"<br>Prevalence {v:.4f}"
                    f"<br>Birth {birth}\ud638 | Peak {peak_issue}\ud638 | Death {death}\ud638"
                    f"<br>Lifespan {lifespan} issues | Max Prevalence {mx:.4f}<extra></extra>"
                ),
            ))

    if not obs.empty:
        obs2 = obs.copy()
        obs2["topic_name"] = obs2["topic_id"].map(lambda t: tname.get(int(t), f"Topic {int(t)}")[:30])
        obs2["birth"]      = obs2["topic_id"].map(lambda t: birth_map.get(int(t), np.nan))
        obs2["death"]      = obs2["topic_id"].map(lambda t: death_map.get(int(t), np.nan))
        obs2["peak_issue"] = obs2["topic_id"].map(lambda t: peak_iss_map.get(int(t), np.nan))
        obs2["lifespan"]   = obs2["topic_id"].map(lambda t: lifespan_map.get(int(t), np.nan))
        obs2["maxprev"]    = obs2["topic_id"].map(lambda t: maxprev_map.get(int(t), np.nan))
        obs2["prev_txt"]   = obs2["prevalence"].round(4).astype(str)
        fig.add_trace(go.Scatter(
            x=obs2["issue_no_num"].astype(int),
            y=obs2["topic_name"],
            mode="markers",
            marker=dict(size=OBSERVED_DOT_SIZE, color=COLOR_OBSERVED_DOT_COLOR,
                        line=dict(width=0.5, color="white")),
            name="Observed", showlegend=False,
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
                "Issue %{x}\ud638<br>Topic %{y}<br>Prevalence %{customdata[5]}"
                "<br>Birth %{customdata[0]}\ud638 | Death %{customdata[1]}\ud638"
                "<br>Peak %{customdata[2]}\ud638 | Lifespan %{customdata[3]} issues"
                "<br>Max Prevalence %{customdata[4]:.4f}<extra></extra>"
            ),
        ))

    if not peak_rows.empty:
        fig.add_trace(go.Scatter(
            x=peak_rows["issue_no_num"].astype(int),
            y=peak_rows["topic_id"].map(lambda t: tname.get(int(t), f"Topic {int(t)}")[:30]),
            mode="markers",
            marker=dict(size=COLOR_PEAK_DIAMOND_SIZE, color=COLOR_PEAK_DIAMOND_COLOR,
                        symbol="diamond", line=dict(width=1.5, color="#000000")),
            name="Peak", showlegend=False,
            customdata=peak_rows["issue_no_num"].fillna(-1).astype(int).values,
            hovertemplate="Peak<br>Issue %{customdata}\ud638<br>Topic %{y}<extra></extra>",
        ))

    max_issue = int(issue_prev["issue_no_num"].max())
    tick_vals = [1] + list(range(COLOR_X_TICK_STEP, max_issue, COLOR_X_TICK_STEP))
    if max_issue not in tick_vals:
        tick_vals.append(max_issue)

    fig.update_layout(
        title="Topic Lifecycle Timeline (Issue No., Color)",
        height=max(500, FIGURE_HEIGHT_PER_TOPIC * len(life)),
        width=FIGURE_WIDTH,
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        paper_bgcolor="white",
        plot_bgcolor="white",
        font=dict(family=FONT_FAMILY, color=FONT_COLOR),
    )
    fig.update_yaxes(type="category", categoryorder="array",
                     categoryarray=life["topic_name"].tolist(), title_text="",
                     tickfont=dict(size=FONT_SIZE_TICK, color=FONT_COLOR, family=FONT_FAMILY))
    fig.update_xaxes(title_text="\ud638\uc218", tickmode="array",
                     tickvals=tick_vals, ticktext=[str(v) for v in tick_vals])
    out_html.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(out_html))

    # PNG: 한국어 라벨로 교체 후 저장
    for tr in fig.data:
        if tr.name == "Observed":
            tr.name = "관측점"
        elif tr.name == "Peak":
            tr.name = "최고점"
        try:
            if getattr(tr.marker, 'showscale', None) is True:
                tr.marker.colorbar.title = dict(text='점유율')
        except Exception:
            pass
    fig.update_layout(title="")
    out_png = out_html.with_suffix(".png")
    fig.write_image(str(out_png), scale=2)


def main():
    ap = argparse.ArgumentParser(description="Topic Lifecycle Timeline 시각화 (viz_06_a / viz_06_b / viz_06_c)")
    ap.add_argument("--run_dir", type=str, default="auto",
                    help="BERTopic 결과 run 폴더 또는 'auto'/'latest'")
    ap.add_argument("--mode", type=str, default="auto", choices=["auto", "papers", "chunks"])
    ap.add_argument("--aggregate_by_paper", action=argparse.BooleanOptionalAction, default=True,
                    help="chunks 입력이면 paper_id 기준 논문 단위 정규화 집계. --no-aggregate_by_paper 로 비활성화")
    ap.add_argument("--top_topics", type=int, default=TOP_TOPICS)
    ap.add_argument("--prevalence_threshold", type=float, default=PREVALENCE_THRESHOLD)
    args = ap.parse_args()

    run_dir = resolve_run_dir(args.run_dir)
    print(f"[INFO] run_dir: {run_dir}")

    topic_summary_csv = run_dir / "topic_summary.csv"
    papers_file = run_dir / "papers_with_topics.jsonl"
    chunks_file = run_dir / "chunks_with_topics.jsonl"

    mode = (args.mode or "auto").strip().lower()
    if mode == "papers":
        papers_path, resolved_mode = papers_file, "papers"
    elif mode == "chunks":
        papers_path, resolved_mode = chunks_file, "chunks"
    else:
        if chunks_file.exists():
            papers_path, resolved_mode = chunks_file, "chunks"
        elif papers_file.exists():
            papers_path, resolved_mode = papers_file, "papers"
        else:
            candidates = sorted(run_dir.glob("*_with_topics.jsonl"))
            if not candidates:
                raise FileNotFoundError(f"*_with_topics.jsonl 파일을 찾지 못했습니다: {run_dir}")
            papers_path = candidates[0]
            resolved_mode = "chunks" if "chunks" in papers_path.name else "papers"

    if not papers_path.exists():
        raise FileNotFoundError(f"입력 파일 없음: {papers_path}")

    print(f"[INFO] mode: {resolved_mode}  /  입력: {papers_path.name}")

    papers = load_jsonl(papers_path)

    if resolved_mode == "chunks" and args.aggregate_by_paper:
        before_n = len(papers)
        papers = aggregate_chunks_to_papers_normalized(papers)
        n_papers = papers["paper_id"].nunique() if (not papers.empty and "paper_id" in papers.columns) else 0
        print(f"[INFO] chunks 집계: {before_n} chunks → {n_papers} papers")

    issue_year_map = build_issue_year_map(papers)
    topic_name_map = load_topic_name_map(topic_summary_csv)

    issue_prev = build_issue_topic_prevalence(papers, top_topics=max(args.top_topics, 10))
    if issue_prev.empty:
        raise ValueError("issue_topic_prevalence가 비었습니다.")
    issue_prev.to_csv(run_dir / "issue_topic_prevalence.csv", index=False, encoding="utf-8-sig")

    lifecycle = build_topic_lifecycle(issue_prev)
    if lifecycle.empty:
        raise ValueError("topic_lifecycle가 비었습니다.")
    lifecycle.to_csv(run_dir / "topic_lifecycle.csv", index=False, encoding="utf-8-sig")

    out_html_a = run_dir / "visualizations" / "viz_06_a_topic_lifecycle_timeline.html"
    out_html_b = run_dir / "visualizations" / "viz_06_b_topic_lifecycle_violin.html"
    out_html_c = run_dir / "visualizations" / "viz_06_c_topic_lifecycle_bw.html"
    out_html_d = run_dir / "visualizations" / "viz_06_d_topic_lifecycle_color.html"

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
        prevalence_threshold=args.prevalence_threshold,
        issue_year_map=issue_year_map,
    )

    visualize_topic_lifecycle_bw(
        issue_prev=issue_prev,
        lifecycle=lifecycle,
        topic_name_map=topic_name_map,
        out_html=out_html_c,
        top_topics=args.top_topics,
        prevalence_threshold=args.prevalence_threshold,
    )

    visualize_topic_lifecycle_color(
        issue_prev=issue_prev,
        lifecycle=lifecycle,
        topic_name_map=topic_name_map,
        out_html=out_html_d,
        top_topics=args.top_topics,
        prevalence_threshold=args.prevalence_threshold,
    )

    print("[OUTPUT]", run_dir / "issue_topic_prevalence.csv")
    print("[OUTPUT]", run_dir / "topic_lifecycle.csv")
    print("[OUTPUT]", out_html_a)
    print("[OUTPUT]", out_html_b)
    print("[OUTPUT]", out_html_c)
    print("[OUTPUT]", out_html_d)
    print("[OUTPUT]", out_html_d.with_suffix(".png"))


if __name__ == "__main__":
    main()

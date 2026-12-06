#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
『안과밖』 1~59호 토픽 분포 및 청크 토픽 정보를 바탕으로
연구동향 통계표를 자동 생성하여 Excel(.xlsx)로 저장하는 스크립트.

입력 파일
1) 논문 단위 토픽 분포 엑셀
2) 청크 단위 토픽 jsonl

출력 파일
- 여러 통계표가 들어 있는 Excel workbook

사용 예시
python analyze_angwabak_topics.py \
  --paper-xlsx "/mnt/data/안과밖(1~59호) 주제 정규화 분포_v2.xlsx" \
  --chunk-jsonl "/mnt/data/chunks_with_topics.jsonl" \
  --out "/mnt/data/안과밖_통계분석_결과.xlsx"
"""

from __future__ import annotations

import argparse
import json
import re
from itertools import combinations
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter


# --- Domain constants -------------------------------------------------------
FOCUS_ROLES = ["SPECIAL", "THEMATIC", "TREND", "REVIEW"]
ROLE_KO = {
    "SPECIAL": "특집",
    "THEMATIC": "기획·쟁점",
    "TREND": "동향",
    "REVIEW": "서평",
    "ARTICLE": "논문",
    "FOCUS": "포커스",
    "CRITICAL_ESSAY": "시평",
    "CULTURE_CRITIQUE": "문화비평",
    "THEORY_CRITIQUE": "이론비평",
    "TRANSLATION_REVIEW": "번역점검",
    "LECTURE_NOTE": "강의노트",
    "OTHER": "기타",
    "COMMEMORATIVE": "기념기고",
    "DIALOG": "대담",
}
PERIOD_ORDER = ["1996-2005", "2006-2015", "2016-2025"]

PAPER_REQUIRED_COLUMNS = [
    "토픽",
    "논문명",
    "저자",
    "권호(년도)",
    "1순위",
    "2순위",
    "3순위",
    "Paper id",
]
CHUNK_REQUIRED_COLUMNS = [
    "paper_id",
    "chunk_id",
    "year",
    "issue_no",
    "issue_role",
    "corner_tag_norm",
    "title",
    "topic_id",
]

PERCENT_KEYWORDS = ("share", "prob", "ratio", "gap", "entropy", "js_divergence")
INTEGER_HEADERS = {
    "top1_count",
    "top2_count",
    "top3_count",
    "top23_count",
    "top123_count",
    "paper_count",
    "count",
    "active_years",
    "n_papers",
    "n_chunks",
}
DECIMAL_HEADERS = {
    "avg_chunks",
    "mean_top1_prob",
    "median_top1_prob",
    "mean_top1_top2_gap",
    "mean_top3_entropy",
}
PAPER_MASTER_COLUMNS = [
    "paper_id_norm",
    "논문명",
    "저자",
    "권호(년도)",
    "year",
    "period",
    "issue_no",
    "issue_role",
    "issue_role_ko",
    "corner_tag_norm",
    "dominant_topic_label",
    "top1_label",
    "top1_prob",
    "top2_label",
    "top2_prob",
    "top3_label",
    "top3_prob",
    "top3_entropy",
    "top1_top2_gap",
    "n_chunks",
    "is_focus_role",
]

# --- Small helpers ----------------------------------------------------------
def mode_or_first(values: pd.Series) -> Any:
    mode = values.mode()
    if not mode.empty:
        return mode.iat[0]
    return values.iloc[0] if len(values) else None


def safe_group_share(df: pd.DataFrame, group_cols: List[str], count_col: str) -> pd.Series:
    totals = df.groupby(group_cols, observed=False)[count_col].transform("sum")
    return np.where(totals > 0, df[count_col] / totals, 0)


def filter_focus_roles(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["issue_role"].isin(FOCUS_ROLES)].copy()


def add_role_labels(df: pd.DataFrame, role_col: str = "issue_role", fill_all: bool = False) -> pd.DataFrame:
    out = df.copy()
    out["issue_role_ko"] = out[role_col].map(ROLE_KO)
    if fill_all:
        out["issue_role_ko"] = out["issue_role_ko"].fillna("전체")
    return out


def compute_top3_entropy_frame(df: pd.DataFrame) -> pd.Series:
    probs = df[["top1_prob", "top2_prob", "top3_prob"]].fillna(0.0).to_numpy(dtype=float)
    entropy_vals = []
    for row in probs:
        total = row.sum()
        if total <= 0:
            entropy_vals.append(np.nan)
            continue
        p = row / total
        p = p[p > 0]
        entropy_vals.append(float((-(p * np.log2(p)).sum()) / np.log2(3)))
    return pd.Series(entropy_vals, index=df.index)


def normalize_paper_id(pid: object) -> Optional[str]:
    """i01_n002 -> i1_n002, i09_n001_dup01 -> i9_n001_dup01"""
    if pd.isna(pid):
        return None
    s = str(pid).strip()
    m = re.match(r"^i0*(\d+)_n0*(\d+)(.*)$", s)
    if m:
        suffix = m.group(3) or ""
        return f"i{int(m.group(1))}_n{int(m.group(2)):03d}{suffix}"
    return s


def parse_topic_label(cell: object) -> Tuple[Optional[int], Optional[str]]:
    if pd.isna(cell):
        return None, None
    m = re.match(r"^\s*(\d+)\s+(.+?)\s*$", str(cell))
    if not m:
        return None, str(cell)
    return int(m.group(1)), m.group(2)


def parse_rank_cell(cell: object) -> Tuple[Optional[int], Optional[float]]:
    if pd.isna(cell):
        return None, None
    s = str(cell)
    # Accept minor format variants, e.g. "토픽1 (82.5 %)"
    m = re.search(r"토픽\s*(\d+)\s*\(\s*([\d.]+)\s*%\s*\)", s)
    if not m:
        return None, None
    return int(m.group(1)), float(m.group(2)) / 100.0


def norm_entropy(values: Sequence[float]) -> float:
    vals = np.asarray(values, dtype=float)
    total = vals.sum()
    if total <= 0:
        return np.nan
    p = vals / total
    p = p[p > 0]
    if len(p) == 0:
        return np.nan
    return float((-(p * np.log2(p)).sum()) / np.log2(len(values)))


def js_divergence(p: Sequence[float], q: Sequence[float]) -> float:
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    p = p / p.sum() if p.sum() > 0 else np.zeros_like(p, dtype=float)
    q = q / q.sum() if q.sum() > 0 else np.zeros_like(q, dtype=float)
    m = 0.5 * (p + q)

    def kl(a: np.ndarray, b: np.ndarray) -> float:
        mask = (a > 0) & (b > 0)
        return float(np.sum(a[mask] * np.log2(a[mask] / b[mask])))

    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def ordered_unique_nonnull(values: Iterable[Optional[str]]) -> List[str]:
    seen = set()
    out = []
    for v in values:
        if v is None or pd.isna(v):
            continue
        if v not in seen:
            seen.add(v)
            out.append(str(v))
    return out


def build_period(year: int) -> Optional[str]:
    if 1996 <= year <= 2005:
        return "1996-2005"
    if 2006 <= year <= 2015:
        return "2006-2015"
    if 2016 <= year <= 2025:
        return "2016-2025"
    return None


# --- Loading and normalization ---------------------------------------------
def load_paper_table(paper_xlsx: Path) -> Tuple[pd.DataFrame, Dict[int, str], List[str]]:
    df = pd.read_excel(paper_xlsx)
    missing = [c for c in PAPER_REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"엑셀에 필요한 열이 없습니다: {missing}")

    df = df.copy()
    df["year"] = df["권호(년도)"].astype(str).str.extract(r"(\d{4})").astype(int)
    df["period"] = df["year"].map(build_period)
    df["paper_id_norm"] = df["Paper id"].map(normalize_paper_id)

    dom = df["토픽"].map(parse_topic_label)
    df["dominant_topic_id"] = dom.map(lambda x: x[0])
    df["dominant_topic_label"] = dom.map(lambda x: x[1])

    topic_map = (
        df[["dominant_topic_id", "dominant_topic_label"]]
        .dropna()
        .drop_duplicates()
        .sort_values("dominant_topic_id")
    )
    topic_id_to_label = dict(zip(topic_map["dominant_topic_id"], topic_map["dominant_topic_label"]))
    # 토픽 라벨 표준화 (어순 변경 등 사후 보정)
    TOPIC_LABEL_REMAP = {
        "낭만주의·영미시·시학": "영미시·시학·낭만주의",
    }
    topic_id_to_label = {k: TOPIC_LABEL_REMAP.get(v, v) for k, v in topic_id_to_label.items()}
    df["dominant_topic_label"] = df["dominant_topic_label"].map(lambda v: TOPIC_LABEL_REMAP.get(v, v))
    topic_order = [topic_id_to_label[k] for k in sorted(topic_id_to_label)]

    for rank in [1, 2, 3]:
        parsed = df[f"{rank}순위"].map(parse_rank_cell)
        df[f"top{rank}_id"] = parsed.map(lambda x: x[0])
        df[f"top{rank}_prob"] = parsed.map(lambda x: x[1])
        df[f"top{rank}_label"] = df[f"top{rank}_id"].map(topic_id_to_label)

    # dominant_topic_label과 top1_label이 다를 경우를 대비해 top1을 신뢰
    df["dominant_topic_id"] = df["top1_id"].fillna(df["dominant_topic_id"])
    df["dominant_topic_label"] = df["top1_label"].fillna(df["dominant_topic_label"])

    df["top3_entropy"] = compute_top3_entropy_frame(df)
    df["top1_top2_gap"] = df["top1_prob"].fillna(0) - df["top2_prob"].fillna(0)

    return df, topic_id_to_label, topic_order


def load_chunk_table(chunk_jsonl: Path, topic_id_to_label: Dict[int, str]) -> pd.DataFrame:
    records: List[dict] = []
    with open(chunk_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            records.append(json.loads(line))

    cj = pd.DataFrame(records)
    missing = [c for c in CHUNK_REQUIRED_COLUMNS if c not in cj.columns]
    if missing:
        raise ValueError(f"JSONL에 필요한 필드가 없습니다: {missing}")

    cj = cj.copy()
    cj["paper_id_norm"] = cj["paper_id"].map(normalize_paper_id)
    cj["chunk_num"] = cj["chunk_id"].astype(str).str.extract(r"(\d+)").astype(int)
    cj["topic_label"] = cj["topic_id"].map(topic_id_to_label)

    paper_chunk_counts = cj.groupby("paper_id_norm", as_index=False)["chunk_num"].max().rename(columns={"chunk_num": "n_chunks"})
    cj = cj.merge(paper_chunk_counts, on="paper_id_norm", how="left")
    # 섞두/중간/결미를 문서 길이 기준 10% 구간으로 정규화 (최소 1개 청크)
    head_n = np.maximum(1, np.ceil(cj["n_chunks"].astype(float) * 0.1).astype(int))
    cj["head_n"] = head_n
    cj["is_first"] = cj["chunk_num"] <= cj["head_n"]
    cj["is_last"] = cj["chunk_num"] > (cj["n_chunks"] - cj["head_n"])
    mid_start = ((cj["n_chunks"] - cj["head_n"]) // 2) + 1
    cj["is_middle"] = (cj["chunk_num"] >= mid_start) & (cj["chunk_num"] <= mid_start + cj["head_n"] - 1)
    cj["period"] = cj["year"].map(build_period)
    return cj


def build_paper_master(papers: pd.DataFrame, chunks: pd.DataFrame) -> pd.DataFrame:
    paper_roles = (
        chunks.groupby("paper_id_norm", as_index=False)
        .agg(
            issue_role=("issue_role", mode_or_first),
            corner_tag_norm=("corner_tag_norm", mode_or_first),
            issue_no=("issue_no", "first"),
            title_json=("title", "first"),
            n_chunks=("chunk_num", "max"),
        )
    )

    merged = papers.merge(paper_roles, on="paper_id_norm", how="left")
    merged = add_role_labels(merged)
    merged["is_focus_role"] = merged["issue_role"].isin(FOCUS_ROLES)
    return merged


 # --- Analysis tables --------------------------------------------------------
def compute_overall_topic_stats(master: pd.DataFrame, topic_order: List[str]) -> pd.DataFrame:
    rows = []
    for topic in topic_order:
        top1_mask = master["top1_label"] == topic
        top2_mask = master["top2_label"] == topic
        top3_mask = master["top3_label"] == topic
        rows.append(
            {
                "topic": topic,
                "top1_count": int(top1_mask.sum()),
                "top2_count": int(top2_mask.sum()),
                "top3_count": int(top3_mask.sum()),
                "top23_count": int((top2_mask | top3_mask).sum()),
                "top123_count": int((top1_mask | top2_mask | top3_mask).sum()),
                "broker_ratio": float(((top2_mask.sum() + top3_mask.sum()) / top1_mask.sum()) if top1_mask.sum() else np.nan),
                "mean_top1_prob": float(master.loc[top1_mask, "top1_prob"].mean()) if top1_mask.sum() else np.nan,
                "median_top1_prob": float(master.loc[top1_mask, "top1_prob"].median()) if top1_mask.sum() else np.nan,
                "mean_top1_top2_gap": float(master.loc[top1_mask, "top1_top2_gap"].mean()) if top1_mask.sum() else np.nan,
                "mean_top3_entropy": float(master.loc[top1_mask, "top3_entropy"].mean()) if top1_mask.sum() else np.nan,
                "active_years": int(master.loc[top1_mask, "year"].nunique()) if top1_mask.sum() else 0,
            }
        )
    out = pd.DataFrame(rows)
    out["top1_share"] = out["top1_count"] / len(master)
    out["top123_share"] = out["top123_count"] / len(master)
    return out.sort_values("top1_count", ascending=False)


def compute_focus_role_counts(master: pd.DataFrame) -> pd.DataFrame:
    focus = filter_focus_roles(master)
    counts = (
        focus.groupby(["period", "issue_role"], observed=False)
        .size()
        .rename("paper_count")
        .reset_index()
    )
    counts = add_role_labels(counts)
    counts = counts.rename(columns={"issue_role_ko": "role_ko"})
    counts["share_within_period"] = safe_group_share(counts, ["period"], "paper_count")
    return counts


def compute_role_topic_share(master: pd.DataFrame, topic_order: List[str]) -> pd.DataFrame:
    focus = filter_focus_roles(master)
    counts = (
        focus.groupby(["period", "issue_role", "top1_label"], observed=False)
        .size()
        .rename("paper_count")
        .reset_index()
    )
    idx = pd.MultiIndex.from_product(
        [PERIOD_ORDER, FOCUS_ROLES, topic_order],
        names=["period", "issue_role", "topic"],
    )
    counts = counts.rename(columns={"top1_label": "topic"}).set_index(["period", "issue_role", "topic"]).reindex(idx, fill_value=0).reset_index()
    counts = add_role_labels(counts)
    counts = counts.rename(columns={"issue_role_ko": "role_ko"})
    counts["share_within_role_period"] = safe_group_share(counts, ["period", "issue_role"], "paper_count")
    return counts


def compute_role_pair_jsd(role_topic_share: pd.DataFrame, topic_order: List[str]) -> pd.DataFrame:
    pivot = role_topic_share.pivot_table(
        index=["period", "issue_role"], columns="topic", values="paper_count", aggfunc="sum", fill_value=0, observed=False
    ).reindex(columns=topic_order, fill_value=0)
    rows = []
    for period in PERIOD_ORDER:
        period_mat = pivot.loc[period]
        for a, b in combinations(FOCUS_ROLES, 2):
            if a in period_mat.index and b in period_mat.index:
                jsd = js_divergence(period_mat.loc[a].values, period_mat.loc[b].values)
                rows.append(
                    {
                        "period": period,
                        "role_a": a,
                        "role_a_ko": ROLE_KO.get(a, a),
                        "role_b": b,
                        "role_b_ko": ROLE_KO.get(b, b),
                        "js_divergence": jsd,
                    }
                )
    return pd.DataFrame(rows).sort_values(["period", "js_divergence"], ascending=[True, False])


def compute_common_topics(role_topic_share: pd.DataFrame, topic_order: List[str]) -> pd.DataFrame:
    pivot = role_topic_share.pivot_table(
        index=["period", "topic"], columns="issue_role", values="share_within_role_period", fill_value=0, observed=False
    )
    idx = pd.MultiIndex.from_product([PERIOD_ORDER, topic_order], names=["period", "topic"])
    pivot = pivot.reindex(idx, fill_value=0)
    for role in FOCUS_ROLES:
        if role not in pivot.columns:
            pivot[role] = 0.0
    pivot = pivot[FOCUS_ROLES].copy()
    pivot["mean_share"] = pivot.mean(axis=1)
    pivot["min_share"] = pivot.min(axis=1)
    pivot["max_share"] = pivot.max(axis=1)
    pivot["sd_share"] = pivot.std(axis=1)
    pivot["cv_share"] = pivot["sd_share"] / pivot["mean_share"].replace(0, np.nan)
    pivot["role_entropy"] = pivot[FOCUS_ROLES].apply(norm_entropy, axis=1)
    pivot["balance_strength"] = pivot["mean_share"] * pivot["role_entropy"]

    common = pivot.reset_index()
    common["lead_role"] = common[FOCUS_ROLES].idxmax(axis=1)
    common["lead_role_ko"] = common["lead_role"].map(ROLE_KO)
    common["lead_share"] = common[FOCUS_ROLES].max(axis=1)

    second_roles = []
    second_shares = []
    lead_gaps = []
    for _, row in common.iterrows():
        s = row[FOCUS_ROLES].sort_values(ascending=False)
        second_roles.append(s.index[1])
        second_shares.append(float(s.iloc[1]))
        lead_gaps.append(float(s.iloc[0] - s.iloc[1]))
    common["second_role"] = second_roles
    common["second_role_ko"] = common["second_role"].map(ROLE_KO)
    common["second_share"] = second_shares
    common["lead_gap"] = lead_gaps

    common["conference_editor_gap"] = common["SPECIAL"] - common["THEMATIC"]
    common["peripheral_core_gap"] = ((common["TREND"] + common["REVIEW"]) / 2) - ((common["SPECIAL"] + common["THEMATIC"]) / 2)
    common["trend_review_gap"] = common["TREND"] - common["REVIEW"]
    common["roles_with_nonzero_share"] = (common[FOCUS_ROLES] > 0).sum(axis=1)
    return common.sort_values(["period", "balance_strength"], ascending=[True, False])


def compute_edges(master: pd.DataFrame) -> pd.DataFrame:
    base = master.dropna(subset=["top2_label"]).copy()
    rows = []
    # ALL roles
    all_edges = (
        base.groupby(["period", "top1_label", "top2_label"], observed=False)
        .size()
        .rename("count")
        .reset_index()
    )
    all_edges["issue_role"] = "ALL"
    rows.append(all_edges)

    focus = filter_focus_roles(base)
    role_edges = (
        focus.groupby(["period", "issue_role", "top1_label", "top2_label"], observed=False)
        .size()
        .rename("count")
        .reset_index()
    )
    rows.append(role_edges)
    edges = pd.concat(rows, ignore_index=True)
    edges["share_within_period_role_edges"] = safe_group_share(edges, ["period", "issue_role"], "count")
    edges = add_role_labels(edges, fill_all=True)
    return edges.sort_values(["period", "issue_role", "count"], ascending=[True, True, False])


def compute_motifs(master: pd.DataFrame) -> pd.DataFrame:
    data = master.copy()

    def make_ordered(row: pd.Series) -> str:
        labels = ordered_unique_nonnull([row["top1_label"], row["top2_label"], row["top3_label"]])
        return " + ".join(labels)

    def make_sorted(row: pd.Series) -> str:
        labels = ordered_unique_nonnull([row["top1_label"], row["top2_label"], row["top3_label"]])
        return " + ".join(sorted(labels))

    data["motif_ordered"] = data.apply(make_ordered, axis=1)
    data["motif_sorted"] = data.apply(make_sorted, axis=1)
    data["n_topics_in_motif"] = data[["top1_label", "top2_label", "top3_label"]].notna().sum(axis=1)
    data = data[data["n_topics_in_motif"] >= 2].copy()

    all_motifs = (
        data.groupby(["period", "motif_sorted", "motif_ordered"], observed=False)
        .size()
        .rename("count")
        .reset_index()
    )
    all_motifs["issue_role"] = "ALL"

    focus = filter_focus_roles(data)
    role_motifs = (
        focus.groupby(["period", "issue_role", "motif_sorted", "motif_ordered"], observed=False)
        .size()
        .rename("count")
        .reset_index()
    )
    motifs = pd.concat([all_motifs, role_motifs], ignore_index=True)
    motifs["share_within_period_role"] = safe_group_share(motifs, ["period", "issue_role"], "count")
    motifs = add_role_labels(motifs, fill_all=True)
    return motifs.sort_values(["period", "issue_role", "count"], ascending=[True, True, False])


def compute_agenda_memory_gap(common_topics: pd.DataFrame) -> pd.DataFrame:
    out = common_topics[[
        "period", "topic", "SPECIAL", "THEMATIC", "TREND", "REVIEW",
        "conference_editor_gap", "peripheral_core_gap", "trend_review_gap",
        "balance_strength", "lead_role", "lead_role_ko", "lead_gap"
    ]].copy()
    out["agenda_mean_share"] = (out["SPECIAL"] + out["THEMATIC"]) / 2
    out["peripheral_mean_share"] = (out["TREND"] + out["REVIEW"]) / 2
    return out.sort_values(["period", "peripheral_core_gap"], ascending=[True, False])


def compute_period_topic_role_pivot(role_topic_share: pd.DataFrame) -> pd.DataFrame:
    pivot = role_topic_share.pivot_table(
        index=["period", "topic"], columns="issue_role", values="share_within_role_period", fill_value=0, observed=False
    ).reset_index()
    # 열 순서 고정
    cols = ["period", "topic"] + [r for r in FOCUS_ROLES if r in pivot.columns]
    return pivot[cols]


def compute_year_topic_series(master: pd.DataFrame, topic_order: List[str]) -> pd.DataFrame:
    all_counts = (
        master.groupby(["year", "top1_label"], observed=False)
        .size()
        .rename("paper_count")
        .reset_index()
    )
    all_counts["issue_role"] = "ALL"

    focus = filter_focus_roles(master)
    role_counts = (
        focus.groupby(["year", "issue_role", "top1_label"], observed=False)
        .size()
        .rename("paper_count")
        .reset_index()
    )
    year_topic = pd.concat([all_counts, role_counts], ignore_index=True)
    year_topic = year_topic.rename(columns={"top1_label": "topic"})
    year_topic["share_within_year_role"] = safe_group_share(year_topic, ["year", "issue_role"], "paper_count")
    year_topic = add_role_labels(year_topic, fill_all=True)
    return year_topic.sort_values(["year", "issue_role", "paper_count"], ascending=[True, True, False])


def compute_chunk_shape(master: pd.DataFrame, chunks: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    paper_meta = master[["paper_id_norm", "dominant_topic_label", "issue_role", "period", "year"]].copy()
    cj = chunks.merge(paper_meta, on=["paper_id_norm", "year"], how="left", suffixes=("", "_paper"))

    rows = []
    for pid, g in cj.groupby("paper_id_norm"):
        topic = g["dominant_topic_label"].iloc[0]
        role = g["issue_role"].iloc[0]
        period = g["period"].iloc[0]
        if pd.isna(topic):
            continue
        own = g["topic_label"] == topic
        first_same = int((g.loc[g["is_first"], "topic_label"] == topic).any())
        middle_same = int((g.loc[g["is_middle"], "topic_label"] == topic).any())
        last_same = int((g.loc[g["is_last"], "topic_label"] == topic).any())
        rows.append(
            {
                "paper_id_norm": pid,
                "issue_role": role,
                "period": period,
                "topic": topic,
                "n_chunks": int(len(g)),
                "mean_own_chunk_share": float(own.mean()),
                "first_same": first_same,
                "middle_same": middle_same,
                "last_same": last_same,
                "first_last_same": int(first_same and last_same),
            }
        )
    paper_shape = pd.DataFrame(rows)

    overall = (
        paper_shape.groupby("topic", observed=False)
        .agg(
            n_papers=("paper_id_norm", "count"),
            avg_chunks=("n_chunks", "mean"),
            mean_own_chunk_share=("mean_own_chunk_share", "mean"),
            first_same_rate=("first_same", "mean"),
            middle_same_rate=("middle_same", "mean"),
            last_same_rate=("last_same", "mean"),
            first_last_same_rate=("first_last_same", "mean"),
        )
        .reset_index()
        .sort_values("mean_own_chunk_share", ascending=False)
    )

    by_role = (
        filter_focus_roles(paper_shape)
        .groupby(["issue_role", "topic"], observed=False)
        .agg(
            n_papers=("paper_id_norm", "count"),
            avg_chunks=("n_chunks", "mean"),
            mean_own_chunk_share=("mean_own_chunk_share", "mean"),
            first_same_rate=("first_same", "mean"),
            middle_same_rate=("middle_same", "mean"),
            last_same_rate=("last_same", "mean"),
            first_last_same_rate=("first_last_same", "mean"),
        )
        .reset_index()
        .sort_values(["issue_role", "mean_own_chunk_share"], ascending=[True, False])
    )
    by_role = add_role_labels(by_role)
    return overall, by_role


 # --- Output assembly --------------------------------------------------------
def build_readme_sheet(master: pd.DataFrame) -> pd.DataFrame:
    total_papers = int(len(master))
    focus_papers = int(master["is_focus_role"].fillna(False).sum()) if "is_focus_role" in master.columns else 0
    lines = [
        ("파일", "논문 단위 엑셀 + 청크 단위 JSONL 사용"),
        ("분석 단위", f"논문 {total_papers}편 / 그중 특집·기획·쟁점·동향·서평 {focus_papers}편"),
        ("FOCUS_ROLES", "SPECIAL=특집, THEMATIC=기획·쟁점, TREND=동향, REVIEW=서평"),
        ("period", "1996-2005 / 2006-2015 / 2016-2025"),
        ("top1_count", "해당 토픽이 1순위(지배 토픽)인 논문 수"),
        ("top123_count", "해당 토픽이 Top1~Top3 어디에서든 등장한 논문 수"),
        ("broker_ratio", "(Top2 출현 + Top3 출현) / Top1 출현"),
        ("js_divergence", "두 역할(예: 특집 vs 기획·쟁점)의 토픽 분포 차이. 0에 가까울수록 유사"),
        ("role_entropy", "한 토픽이 4개 역할에 얼마나 고르게 퍼져 있는지 보여주는 정규화 엔트로피"),
        ("balance_strength", "평균 점유율 × role_entropy. 넓게 공유되면서도 비중이 있는 공통분모를 찾기 위한 지표"),
        ("conference_editor_gap", "SPECIAL share - THEMATIC share. 양수면 특집 쪽이 강함"),
        ("peripheral_core_gap", "(TREND+REVIEW)/2 - (SPECIAL+THEMATIC)/2. 양수면 동향/서평 쪽 저장성이 강함"),
        ("lead_gap", "한 period에서 어떤 역할이 그 토픽을 가장 강하게 점유하는지의 격차"),
        ("mean_own_chunk_share", "해당 토픽이 1순위인 논문 내부 청크에서 자기 토픽이 차지하는 평균 비율"),
        ("first_same_rate", "해당 토픽 논문에서 첫 청크의 지배 토픽도 같은 토픽인 비율"),
        ("motif_sorted", "Top1~Top3 토픽의 순서를 지운 조합"),
        ("motif_ordered", "Top1→Top2→Top3 순서를 유지한 조합"),
    ]
    return pd.DataFrame(lines, columns=["항목", "설명"])


 # --- Workbook formatting ----------------------------------------------------
def format_workbook(xlsx_path: Path) -> None:
    wb = load_workbook(xlsx_path)
    header_fill = PatternFill("solid", fgColor="1F4E78")
    header_font = Font(color="FFFFFF", bold=True)
    alt_fill = PatternFill("solid", fgColor="D9EAF7")
    for ws in wb.worksheets:
        ws.freeze_panes = "A2"
        ws.auto_filter.ref = ws.dimensions
        # header style
        for cell in ws[1]:
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal="center", vertical="center")
        # widths + number formats
        for col_idx, col_cells in enumerate(ws.columns, start=1):
            max_len = 0
            header = ws.cell(row=1, column=col_idx).value
            for cell in col_cells:
                val = cell.value
                if val is None:
                    continue
                max_len = max(max_len, len(str(val)))
            ws.column_dimensions[get_column_letter(col_idx)].width = min(max(max_len + 2, 10), 32)
            header_text = str(header) if header is not None else ""
            if any(k in header_text for k in PERCENT_KEYWORDS):
                for r in range(2, ws.max_row + 1):
                    ws.cell(r, col_idx).number_format = "0.0%"
            elif header_text in DECIMAL_HEADERS:
                for r in range(2, ws.max_row + 1):
                    ws.cell(r, col_idx).number_format = "0.000"
            elif header_text in INTEGER_HEADERS:
                for r in range(2, ws.max_row + 1):
                    ws.cell(r, col_idx).number_format = "0"
        # alternate fill for README only
        if ws.title == "00_README":
            for row in range(2, ws.max_row + 1, 2):
                for col in range(1, ws.max_column + 1):
                    ws.cell(row, col).fill = alt_fill
    wb.save(xlsx_path)



# --- CLI and orchestration --------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--paper-xlsx", required=True, help="논문 단위 토픽 분포 엑셀 경로")
    parser.add_argument("--chunk-jsonl", required=True, help="청크 단위 토픽 jsonl 경로")
    parser.add_argument("--out", required=True, help="출력 xlsx 경로")
    return parser.parse_args()


def build_output_sheets(master: pd.DataFrame, chunks: pd.DataFrame, topic_order: List[str]) -> Dict[str, pd.DataFrame]:
    sheets = {
        "00_README": build_readme_sheet(master),
        "01_Paper_Master": master[PAPER_MASTER_COLUMNS].rename(
            columns={"논문명": "title", "저자": "authors", "권호(년도)": "issue_year"}
        ),
        "02_Overall_Topic": compute_overall_topic_stats(master, topic_order),
        "03_FocusRole_Count": compute_focus_role_counts(master),
    }

    role_topic_share = compute_role_topic_share(master, topic_order)
    common_topics = compute_common_topics(role_topic_share, topic_order)

    sheets["04_RoleTopicShare"] = role_topic_share
    sheets["05_RolePair_JSD"] = compute_role_pair_jsd(role_topic_share, topic_order)
    sheets["06_CommonTopics"] = common_topics
    sheets["07_Top1Top2_Edges"] = compute_edges(master)
    sheets["08_Motifs"] = compute_motifs(master)
    sheets["09_AgendaMemoryGap"] = compute_agenda_memory_gap(common_topics)
    sheets["10_PeriodRolePivot"] = compute_period_topic_role_pivot(role_topic_share)
    sheets["11_YearTopicSeries"] = compute_year_topic_series(master, topic_order)
    chunk_shape_all, chunk_shape_role = compute_chunk_shape(master, chunks)
    sheets["12_ChunkShape"] = chunk_shape_all
    sheets["13_ChunkShapeRole"] = chunk_shape_role
    return sheets


def write_output_workbook(out_xlsx: Path, sheets: Dict[str, pd.DataFrame]) -> None:
    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as writer:
        for sheet_name, df in sheets.items():
            df.to_excel(writer, sheet_name=sheet_name, index=False)
    format_workbook(out_xlsx)


def main() -> None:
    args = parse_args()

    paper_xlsx = Path(args.paper_xlsx)
    chunk_jsonl = Path(args.chunk_jsonl)
    out_xlsx = Path(args.out)
    out_xlsx.parent.mkdir(parents=True, exist_ok=True)

    papers, topic_id_to_label, topic_order = load_paper_table(paper_xlsx)
    chunks = load_chunk_table(chunk_jsonl, topic_id_to_label)
    master = build_paper_master(papers, chunks)

    sheets = build_output_sheets(master, chunks, topic_order)
    write_output_workbook(out_xlsx, sheets)
    print(f"Saved: {out_xlsx}")


if __name__ == "__main__":
    main()

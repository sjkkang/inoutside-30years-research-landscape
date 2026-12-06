
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
topic_hierarchy_dendrogram.py

『안과밖』 프로젝트의 chunks_with_topics.jsonl / topic_summary.csv에서
토픽 위계 덴드로그램(전체 944편 + 10년 단위 3시기)을 생성한다.

핵심 방법
---------
1) chunks_with_topics.jsonl -> paper-level topic share로 집계
   - soft assignment(top_topics)을 우선 사용
   - hard topic_id 분포를 0.02 비율로 backoff 하여 support 보존
2) 같은 paper-level topic share에서 토픽-토픽 공출현 강도 C를 계산
   - C_ij = sum_p (share_{p,i} * share_{p,j})
   - 대각선(C_ii)은 0으로 두어 "다른 토픽과의 결합 프로파일"만 비교
3) 각 토픽의 공출현 프로파일(row of C)에 대해 cosine distance 계산
4) average linkage로 hierarchical clustering 수행
5) 전체 30년(944편)과 10년 단위 3시기(1996-2005 / 2006-2015 / 2016-2025) 덴드로그램 저장

출력
----
- hierarchy_overall_944papers.png/.svg/.pdf
- hierarchy_1996-2005.png/.svg/.pdf
- hierarchy_2006-2015.png/.svg/.pdf
- hierarchy_2016-2025.png/.svg/.pdf
- hierarchy_4panels.png/.svg/.pdf
- similarity_overall_944papers.csv
- similarity_1996-2005.csv
- similarity_2006-2015.csv
- similarity_2016-2025.csv
- leaf_order_overall_944papers.csv
- leaf_order_1996-2005.csv
- leaf_order_2006-2015.csv
- leaf_order_2016-2025.csv

실행 예
-------
python topic_hierarchy_dendrogram.py \
    --chunks /mnt/data/chunks_with_topics.jsonl \
    --topic_summary /mnt/data/topic_summary.csv \
    --out_dir /mnt/data/topic_hierarchy_outputs
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage, fcluster
from scipy.spatial.distance import pdist, squareform


# ── hierarchy 클러스터별 색상 팔레트 (학술지 인쇄용 색맹-안전) ──────────
# 04_e_visualization_figures.py 의 CLUSTER_COLORS_COLOR 와 동일 순서로 매핑되어
# figure 2(topic function map) / figure 3(network) 노드 색과 일치한다.
CLUSTER_COLORS_COLOR: List[str] = [
    "#0072B2",  # cluster 1 — blue
    "#D55E00",  # cluster 2 — vermillion
    "#009E73",  # cluster 3 — bluish green
    "#CC79A7",  # cluster 4 — reddish purple
    "#E69F00",  # spare — orange
    "#56B4E9",  # spare — sky blue
]
DEFAULT_CLUSTER_NUM = 4


# ── 거시 패러다임(Meta-Group) 고정 색상 매핑 ─────────────────────────
# 시대별 패러다임 교체를 한눈에 보여주기 위해 14개 토픽 전체를 3대 그룹 색상으로 고정한다.

META_GROUP_COLORS: Dict[str, str] = {
    # 1) 정전 텍스트와 제도적 분과학문 (파랑) — 1기 주도
    "영문학·언어·교육":     "#0072B2",
    "영미시·시학·낭만주의": "#0072B2",
    "로맨스·가정·서사":     "#0072B2",
    "번역·출판·텍스트":     "#0072B2",
    "대학·인문학·교육":     "#0072B2",

    # 2) 거시-유물론적 구조 비판 (주황) — 2기 주도
    "맑스·근대성·자본":     "#D55E00",
    "문화·역사·대중":       "#D55E00",
    "인종·정체성·세계화":   "#D55E00",
    "폭력·정치·국가":       "#D55E00",

    # 3) 존재론적 전회와 미시 권력 (초록) — 3기 주도
    "동물·자연·인공":       "#009E73",
    "주체·정동·철학":       "#009E73",
    "페미니즘·젠더·사회":   "#009E73",
    "영화·미디어·기억":     "#009E73",
    "제국·무역·탈식민":     "#009E73",
}
META_CROSS_COLOR = "#888888"  # 서로 다른 패러다임 간의 교차 결합


TOPIC_NAME_FALLBACK: Dict[int, str] = {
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

DECADES: List[Tuple[str, int, int]] = [
    ("1996-2005", 1996, 2005),
    ("2006-2015", 2006, 2015),
    ("2016-2025", 2016, 2025),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="토픽 위계 덴드로그램(전체 + 10년 단위) 생성")
    parser.add_argument("--chunks", type=Path, required=True, help="chunks_with_topics.jsonl 경로")
    parser.add_argument("--topic_summary", type=Path, default=None, help="topic_summary.csv 경로(선택)")
    parser.add_argument("--out_dir", type=Path, required=True, help="출력 폴더")
    parser.add_argument(
        "--decades",
        type=str,
        nargs="*",
        default=[
            "1996-2005:1996:2005",
            "2006-2015:2006:2015",
            "2016-2025:2016:2025",
        ],
        help='시기 정의. 예: "1996-2005:1996:2005"',
    )
    parser.add_argument(
        "--mode",
        choices=["year", "issue"],
        default="year",
        help="시기 분할 단위. 'year'(기본) 또는 'issue'(1~20호/21~40호/41~59호)",
    )
    parser.add_argument(
        "--issue_buckets",
        type=str,
        nargs="*",
        default=[
            "1~20호:1:20",
            "21~40호:21:40",
            "41~59호:41:59",
        ],
        help='호수 버킷 정의. 예: "1~20호:1:20"',
    )
    parser.add_argument("--fig_width", type=float, default=13.0)
    parser.add_argument("--fig_height", type=float, default=6.0)
    parser.add_argument("--font_size", type=float, default=13.0)
    parser.add_argument("--combined_fig_width", type=float, default=22.0)
    parser.add_argument("--combined_fig_height", type=float, default=14.0)
    parser.add_argument(
        "--cluster_num",
        type=int,
        default=DEFAULT_CLUSTER_NUM,
        help="컬러 덴드로그램에서 군집 개수 k (figure 2/3 색상과 매핑)",
    )
    return parser.parse_args()


def configure_fonts() -> None:
    candidates = ["AppleGothic", "NanumGothic", "Noto Sans CJK KR", "Malgun Gothic"]
    installed = {f.name for f in font_manager.fontManager.ttflist}
    for name in candidates:
        if name in installed:
            plt.rcParams["font.family"] = name
            break
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 150
    plt.rcParams["savefig.dpi"] = 300


def read_jsonl(path: Path) -> pd.DataFrame:
    rows: List[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rows.append(json.loads(line))
    if not rows:
        raise ValueError(f"빈 JSONL입니다: {path}")
    return pd.DataFrame(rows)


def _safe_int(x) -> Optional[int]:
    try:
        if x is None:
            return None
        if isinstance(x, bool):
            return None
        s = str(x).strip()
        if not s:
            return None
        if re.fullmatch(r"\d+(\.0+)?", s):
            return int(float(s))
        digits = "".join(ch for ch in s if ch.isdigit())
        return int(digits) if digits else None
    except Exception:
        return None


def ensure_issue_no_num(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "issue_no_num" in out.columns:
        out["issue_no_num"] = pd.to_numeric(out["issue_no_num"], errors="coerce")
    else:
        out["issue_no_num"] = np.nan

    miss = out["issue_no_num"].isna()
    if not miss.any():
        return out

    fill_vals = []
    for _, row in out.loc[miss].iterrows():
        n = None
        for key in ("issue_no_num", "issue_no", "issue", "issue_num"):
            if key in out.columns:
                n = _safe_int(row.get(key))
                if n is not None:
                    break
        if n is None and isinstance(row.get("paper_info"), dict):
            info = row.get("paper_info") or {}
            for key in ("issue_no_num", "issue_no", "issue", "issue_num"):
                n = _safe_int(info.get(key))
                if n is not None:
                    break
        fill_vals.append(n)

    out.loc[miss, "issue_no_num"] = pd.to_numeric(pd.Series(fill_vals, index=out.loc[miss].index), errors="coerce")
    return out


def ensure_year(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "year" in out.columns:
        out["year"] = pd.to_numeric(out["year"], errors="coerce")
        return out

    years = []
    for _, row in out.iterrows():
        y = row.get("year")
        if y is None and isinstance(row.get("paper_info"), dict):
            y = (row.get("paper_info") or {}).get("year")
        years.append(_safe_int(y))
    out["year"] = pd.to_numeric(pd.Series(years), errors="coerce")
    return out


def load_topic_name_map(topic_summary_path: Optional[Path], raw_df: pd.DataFrame) -> Dict[int, str]:
    name_map = dict(TOPIC_NAME_FALLBACK)

    if topic_summary_path is not None and topic_summary_path.exists():
        try:
            ts = pd.read_csv(topic_summary_path, encoding="utf-8-sig")
        except Exception:
            ts = pd.read_csv(topic_summary_path)

        if "Topic" in ts.columns:
            # 주제명은 기본적으로 수동 해석명(TOPIC_NAME_FALLBACK)을 유지한다.
            # topic_summary.csv의 CustomName/Name은 키워드형 이름일 수 있으므로,
            # fallback에 없는 토픽만 보조적으로 채운다.
            name_col = None
            for col in ("CustomName", "Name", "name"):
                if col in ts.columns and ts[col].astype(str).str.strip().any():
                    name_col = col
                    break
            if name_col is not None:
                tmp = ts[["Topic", name_col]].copy()
                tmp["Topic"] = pd.to_numeric(tmp["Topic"], errors="coerce")
                tmp = tmp.dropna(subset=["Topic"])
                for row in tmp.itertuples(index=False):
                    tid = int(row[0])
                    nm = str(row[1]).strip()
                    if nm and tid not in name_map:
                        name_map[tid] = nm

    if "topic_id" in raw_df.columns:
        tids = pd.to_numeric(raw_df["topic_id"], errors="coerce").dropna().astype(int).unique().tolist()
        for tid in tids:
            if tid >= 0:
                name_map.setdefault(int(tid), f"Topic {int(tid)}")

    return name_map


def aggregate_chunks_to_papers_normalized(chunks_df: pd.DataFrame) -> pd.DataFrame:
    """
    04_d_visualization.py와 같은 원리:
    - soft top_topics 평균을 우선 사용
    - hard topic_id 분포를 0.02 비율로 섞어서 support 보존
    - 논문별 weight 합 = 1
    """
    if chunks_df is None or chunks_df.empty:
        return pd.DataFrame(columns=["paper_id", "topic_id", "weight"])

    if "paper_id" not in chunks_df.columns:
        raise ValueError("chunks_with_topics.jsonl에 paper_id 컬럼이 필요합니다.")
    if "topic_id" not in chunks_df.columns:
        raise ValueError("chunks_with_topics.jsonl에 topic_id 컬럼이 필요합니다.")

    df = chunks_df.copy()
    df["paper_id"] = df["paper_id"].astype(str)
    df["topic_id"] = pd.to_numeric(df["topic_id"], errors="coerce")
    df = df.dropna(subset=["paper_id", "topic_id"]).copy()
    df["topic_id"] = df["topic_id"].astype(int)
    df = df[df["topic_id"] >= 0].copy()

    if df.empty:
        return pd.DataFrame(columns=["paper_id", "topic_id", "weight"])

    df = ensure_year(df)
    df = ensure_issue_no_num(df)

    keep_first = [c for c in ["title", "year", "issue_no", "issue_no_num", "issue_role", "corner_tag_norm", "authors"] if c in df.columns]
    meta = (
        df.sort_values(["paper_id"])
          .groupby("paper_id")[keep_first]
          .agg(lambda x: x.dropna().iloc[0] if len(x.dropna()) else (x.iloc[0] if len(x) else None))
          .reset_index()
    )

    valid_topic_ids = set(df["topic_id"].astype(int).unique().tolist())
    has_soft = "top_topics" in df.columns
    rows: List[Dict[str, object]] = []

    if has_soft:
        n_chunks_map = df.groupby("paper_id").size().to_dict()
        hard_backoff = 0.02

        def _iter_top_topics(v):
            return v if isinstance(v, list) else []

        for pid, sub in df.groupby("paper_id"):
            acc: Dict[int, float] = {}
            hard_vc = sub["topic_id"].value_counts()
            hard_total = float(hard_vc.sum())
            hard_dist: Dict[int, float] = {}
            if hard_total > 0:
                hard_dist = {int(tid): float(cnt) / hard_total for tid, cnt in hard_vc.items()}

            for _, row in sub.iterrows():
                for item in _iter_top_topics(row.get("top_topics")):
                    try:
                        tid = int(item.get("topic_id"))
                        prob = float(item.get("prob"))
                    except Exception:
                        continue
                    if tid < 0 or tid not in valid_topic_ids:
                        continue
                    acc[tid] = acc.get(tid, 0.0) + prob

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
        for pid, sub in df.groupby("paper_id"):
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


def parse_decade_specs(specs: Sequence[str]) -> List[Tuple[str, int, int]]:
    out: List[Tuple[str, int, int]] = []
    for spec in specs:
        parts = str(spec).split(":")
        if len(parts) != 3:
            raise ValueError(f"시기 정의 형식이 잘못되었습니다: {spec}")
        label, start, end = parts[0].strip(), int(parts[1]), int(parts[2])
        out.append((label, start, end))
    return out


def build_paper_topic_matrix(paper_topic_df: pd.DataFrame) -> pd.DataFrame:
    if paper_topic_df.empty:
        return pd.DataFrame()
    mat = paper_topic_df.pivot_table(
        index="paper_id",
        columns="topic_id",
        values="weight",
        aggfunc="sum",
        fill_value=0.0,
    ).sort_index(axis=0).sort_index(axis=1)
    # 행 합 1 보정
    row_sums = mat.sum(axis=1)
    row_sums[row_sums == 0] = 1.0
    mat = mat.div(row_sums, axis=0)
    return mat


def build_topic_profile_similarity(
    paper_topic_df: pd.DataFrame,
    topic_name_map: Dict[int, str],
) -> Tuple[pd.DataFrame, np.ndarray, List[int], List[str], np.ndarray]:
    """
    paper-level topic share -> topic-topic co-occurrence matrix C -> row-profile cosine distance.
    """
    mat = build_paper_topic_matrix(paper_topic_df)
    if mat.empty:
        raise ValueError("paper-topic matrix가 비어 있습니다.")

    topic_ids = [int(c) for c in mat.columns.tolist()]
    # C = P^T P  (paper-level co-occurrence intensity)
    P = mat.to_numpy(dtype=float)
    C = P.T @ P
    np.fill_diagonal(C, 0.0)  # "다른 토픽과의 결합 프로파일"에만 초점

    # zero profile topics 제거
    row_norm = np.linalg.norm(C, axis=1)
    keep_mask = row_norm > 0
    kept_ids = [tid for tid, keep in zip(topic_ids, keep_mask) if keep]
    C_kept = C[keep_mask][:, keep_mask]

    if C_kept.shape[0] < 2:
        raise ValueError("유효 토픽이 2개 미만이라 덴드로그램을 만들 수 없습니다.")

    labels = [topic_name_map.get(int(tid), f"Topic {int(tid)}") for tid in kept_ids]
    # cosine distance
    dist_condensed = pdist(C_kept, metric="cosine")
    dist_condensed = np.nan_to_num(dist_condensed, nan=1.0, posinf=1.0, neginf=1.0)
    sim_square = 1.0 - squareform(dist_condensed)
    np.fill_diagonal(sim_square, 1.0)

    sim_df = pd.DataFrame(sim_square, index=kept_ids, columns=kept_ids)
    return sim_df, dist_condensed, kept_ids, labels, C_kept


def save_similarity_csv(sim_df: pd.DataFrame, topic_name_map: Dict[int, str], out_csv: Path) -> None:
    out = sim_df.copy()
    out.index.name = "topic_id"
    out.to_csv(out_csv, encoding="utf-8-sig")

    label_csv = out_csv.with_name(out_csv.stem.replace("similarity_", "similarity_labels_") + ".csv")
    label_df = pd.DataFrame({
        "topic_id": out.index.tolist(),
        "topic_name": [topic_name_map.get(int(t), f"Topic {int(t)}") for t in out.index.tolist()],
    })
    label_df.to_csv(label_csv, index=False, encoding="utf-8-sig")


def save_leaf_order(order_ids: List[int], topic_name_map: Dict[int, str], out_csv: Path) -> None:
    pd.DataFrame({
        "leaf_order": list(range(1, len(order_ids) + 1)),
        "topic_id": order_ids,
        "topic_name": [topic_name_map.get(int(t), f"Topic {int(t)}") for t in order_ids],
    }).to_csv(out_csv, index=False, encoding="utf-8-sig")


def draw_dendrogram(
    dist_condensed: np.ndarray,
    labels: List[str],
    kept_ids: List[int],
    title: str,
    out_base: Path,
    fig_width: float,
    fig_height: float,
    font_size: float,
    cluster_num: int = DEFAULT_CLUSTER_NUM,
) -> List[int]:
    Z = linkage(dist_condensed, method="average")
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    d = dendrogram(
        Z,
        labels=labels,
        orientation="right",
        leaf_font_size=font_size,
        link_color_func=lambda k: "black",
        ax=ax,
    )
    ax.set_title("")
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_xlim(0.0, 1.0)  # 잎(x=0) → 왼쪽, 라벨 왼쪽, 루트 오른쪽
    ax.set_xticks([i / 10 for i in range(11)])
    ax.grid(axis="x", linestyle="--", linewidth=0.6, alpha=0.4)
    plt.tight_layout()
    for ext in (".png", ".svg", ".pdf"):
        fig.savefig(out_base.with_suffix(ext), bbox_inches="tight")
    plt.close(fig)

    leaf_indices = d.get("leaves", [])
    ordered_ids = [kept_ids[i] for i in leaf_indices]

    # ── 컬러 버전(_color) 추가 출력: 군집별 색상으로 가지+잎 라벨 채색 ─────
    _draw_dendrogram_color(
        Z=Z,
        labels=labels,
        kept_ids=kept_ids,
        title=title,
        out_base=Path(str(out_base) + "_color"),
        fig_width=fig_width,
        fig_height=fig_height,
        font_size=font_size,
        cluster_num=cluster_num,
    )
    return ordered_ids


def _build_semantic_link_color_map(Z: np.ndarray, labels: List[str]) -> Dict[int, str]:
    """3대 거시 패러다임(META_GROUP_COLORS)을 기준으로
    linkage Z의 각 internal node가 단일 패러다임의 부분트리이면 그 패러다임 색,
    다른 패러다임 간의 교차 결합이면 회색을 반환하는 매핑을 만든다."""
    n_leaves = len(labels)
    leaf_colors = {i: META_GROUP_COLORS.get(label, META_CROSS_COLOR) for i, label in enumerate(labels)}
    subtree: Dict[int, set] = {i: {i} for i in range(n_leaves)}
    color: Dict[int, str] = {}
    for i, row in enumerate(Z):
        a, b = int(row[0]), int(row[1])
        node_id = n_leaves + i
        leaves = subtree[a] | subtree[b]
        subtree[node_id] = leaves
        cluster_colors = {leaf_colors[l] for l in leaves}
        if len(cluster_colors) == 1:
            color[node_id] = next(iter(cluster_colors))
        else:
            color[node_id] = META_CROSS_COLOR
    return color


def _build_link_color_map(Z: np.ndarray, leaf_clusters: np.ndarray, palette: List[str]) -> Dict[int, str]:
    """linkage Z의 각 internal node가 단일 군집의 부분트리이면 그 군집 색,
    그렇지 않으면 회색을 반환하는 매핑을 만든다."""
    n_leaves = leaf_clusters.shape[0]
    subtree: Dict[int, set] = {i: {i} for i in range(n_leaves)}
    color: Dict[int, str] = {}
    for i, row in enumerate(Z):
        a, b = int(row[0]), int(row[1])
        node_id = n_leaves + i
        leaves = subtree[a] | subtree[b]
        subtree[node_id] = leaves
        cids = {int(leaf_clusters[l]) for l in leaves}
        if len(cids) == 1:
            c = next(iter(cids))
            color[node_id] = palette[(c - 1) % len(palette)]
        else:
            color[node_id] = "#888888"
    return color


def _draw_dendrogram_color(
    Z: np.ndarray,
    labels: List[str],
    kept_ids: List[int],
    title: str,
    out_base: Path,
    fig_width: float,
    fig_height: float,
    font_size: float,
    cluster_num: int,
) -> None:
    n_leaves = len(labels)
    if n_leaves < 2:
        return
    k_eff = max(2, min(int(cluster_num), n_leaves))
    leaf_clusters = fcluster(Z, t=k_eff, criterion="maxclust")
    link_colors = _build_link_color_map(Z, leaf_clusters, CLUSTER_COLORS_COLOR)

    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    d = dendrogram(
        Z,
        labels=labels,
        orientation="right",
        leaf_font_size=font_size,
        link_color_func=lambda k: link_colors.get(int(k), "#888888"),
        ax=ax,
    )
    ax.set_title("")
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_xlim(0.0, 1.0)
    ax.set_xticks([i / 10 for i in range(11)])
    ax.grid(axis="x", linestyle="--", linewidth=0.6, alpha=0.4)

    # 잎 라벨(폰트)은 검정 유지—가지(선) 색상만 군집을 나타낸다.
    for tick_label in ax.get_ymajorticklabels():
        tick_label.set_color("black")

    plt.tight_layout()
    for ext in (".png", ".svg", ".pdf"):
        fig.savefig(out_base.with_suffix(ext), bbox_inches="tight")
    plt.close(fig)


def draw_combined_dendrograms(
    results: List[Tuple[str, np.ndarray, List[str]]],
    out_base: Path,
    fig_width: float,
    fig_height: float,
    font_size: float,
    cluster_num: int = DEFAULT_CLUSTER_NUM,
) -> None:
    n = len(results)
    ncols = 2
    nrows = int(math.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(fig_width, fig_height))
    axes_arr = np.atleast_1d(axes).reshape(nrows, ncols)

    for ax in axes_arr.flat:
        ax.axis("off")

    for ax, (title, dist_condensed, labels) in zip(axes_arr.flat, results):
        ax.axis("on")
        if len(labels) < 2:
            ax.text(0.5, 0.5, "Not enough topics", ha="center", va="center")
            continue
        Z = linkage(dist_condensed, method="average")
        dendrogram(
            Z,
            labels=labels,
            orientation="right",
            leaf_font_size=max(font_size - 1.0, 8.0),
            link_color_func=lambda k: "black",
            ax=ax,
        )
        ax.set_title(title, fontsize=font_size + 1)
        ax.set_xlabel("")
        ax.set_xlim(0.0, 1.0)
        ax.set_xticks([i / 10 for i in range(11)])
        ax.grid(axis="x", linestyle="--", linewidth=0.5, alpha=0.35)

    plt.tight_layout()
    for ext in (".png", ".svg", ".pdf"):
        fig.savefig(out_base.with_suffix(ext), bbox_inches="tight")
    plt.close(fig)

    # ── 컬러 버전(_color) 추가 출력 ─────────────────────────────────
    fig_c, axes_c = plt.subplots(nrows, ncols, figsize=(fig_width, fig_height))
    axes_c_arr = np.atleast_1d(axes_c).reshape(nrows, ncols)
    for ax in axes_c_arr.flat:
        ax.axis("off")

    for ax, (title, dist_condensed, labels) in zip(axes_c_arr.flat, results):
        ax.axis("on")
        if len(labels) < 2:
            ax.text(0.5, 0.5, "Not enough topics", ha="center", va="center")
            continue
        Z = linkage(dist_condensed, method="average")
        n_leaves = len(labels)
        k_eff = max(2, min(int(cluster_num), n_leaves))
        leaf_clusters = fcluster(Z, t=k_eff, criterion="maxclust")
        link_colors = _build_link_color_map(Z, leaf_clusters, CLUSTER_COLORS_COLOR)
        d = dendrogram(
            Z,
            labels=labels,
            orientation="right",
            leaf_font_size=max(font_size - 1.0, 8.0),
            link_color_func=lambda k, _lc=link_colors: _lc.get(int(k), "#888888"),
            ax=ax,
        )
        ax.set_title(title, fontsize=font_size + 1)
        ax.set_xlabel("")
        ax.set_xlim(0.0, 1.0)
        ax.set_xticks([i / 10 for i in range(11)])
        ax.grid(axis="x", linestyle="--", linewidth=0.5, alpha=0.35)
        for tick_label in ax.get_ymajorticklabels():
            tick_label.set_color("black")

    plt.tight_layout()
    color_base = Path(str(out_base) + "_color")
    for ext in (".png", ".svg", ".pdf"):
        fig_c.savefig(color_base.with_suffix(ext), bbox_inches="tight")
    plt.close(fig_c)


def _draw_combined_legacy_marker_only_keep_above_intact(*_args, **_kwargs) -> None:
    """no-op placeholder to keep diff minimal"""
    return


def subset_by_year(df: pd.DataFrame, start_year: int, end_year: int) -> pd.DataFrame:
    out = df.copy()
    out["year"] = pd.to_numeric(out["year"], errors="coerce")
    return out[(out["year"] >= int(start_year)) & (out["year"] <= int(end_year))].copy()
    out = df.copy()
    out["year"] = pd.to_numeric(out["year"], errors="coerce")
    return out[(out["year"] >= int(start_year)) & (out["year"] <= int(end_year))].copy()


def subset_by_issue_no(df: pd.DataFrame, start_no: int, end_no: int) -> pd.DataFrame:
    out = df.copy()
    out["issue_no_num"] = pd.to_numeric(out["issue_no_num"], errors="coerce")
    return out[(out["issue_no_num"] >= int(start_no)) & (out["issue_no_num"] <= int(end_no))].copy()


def main() -> None:
    args = parse_args()
    configure_fonts()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    raw_df = read_jsonl(args.chunks)
    raw_df = ensure_year(raw_df)
    raw_df = ensure_issue_no_num(raw_df)
    topic_name_map = load_topic_name_map(args.topic_summary, raw_df)

    paper_topic = aggregate_chunks_to_papers_normalized(raw_df)
    if paper_topic.empty:
        raise ValueError("paper-level topic share 집계 결과가 비었습니다.")

    # 전체 944편
    sim_df, dist_condensed, kept_ids, labels, _ = build_topic_profile_similarity(paper_topic, topic_name_map)
    overall_base = args.out_dir / "hierarchy_overall_944papers"
    ordered_ids = draw_dendrogram(
        dist_condensed=dist_condensed,
        labels=labels,
        kept_ids=kept_ids,
        title=f"토픽 위계 군집: 전체 30년 (n={paper_topic['paper_id'].nunique()} papers)",
        out_base=overall_base,
        fig_width=args.fig_width,
        fig_height=args.fig_height,
        font_size=args.font_size,
    )
    save_similarity_csv(sim_df, topic_name_map, args.out_dir / "similarity_overall_944papers.csv")
    save_leaf_order(ordered_ids, topic_name_map, args.out_dir / "leaf_order_overall_944papers.csv")

    results_for_panel: List[Tuple[str, np.ndarray, List[str]]] = [
        (f"전체 30년 (n={paper_topic['paper_id'].nunique()})", dist_condensed, labels)
    ]

    # 10년 단위 또는 호수 버킷
    if getattr(args, "mode", "year") == "issue":
        decade_specs = parse_decade_specs(args.issue_buckets)
        subset_fn = subset_by_issue_no
        unit_label = "호"
    else:
        decade_specs = parse_decade_specs(args.decades)
        subset_fn = subset_by_year
        unit_label = "년"
    for label, start, end in decade_specs:
        sub = subset_fn(paper_topic, start, end)
        if sub.empty or sub["paper_id"].nunique() < 2:
            print(f"[SKIP] {label}: 논문 수가 너무 적습니다.")
            continue

        try:
            sim_df_sub, dist_sub, kept_ids_sub, labels_sub, _ = build_topic_profile_similarity(sub, topic_name_map)
        except Exception as e:
            print(f"[SKIP] {label}: {e}")
            continue

        out_base = args.out_dir / f"hierarchy_{label}"
        ordered_ids_sub = draw_dendrogram(
            dist_condensed=dist_sub,
            labels=labels_sub,
            kept_ids=kept_ids_sub,
            title=f"토픽 위계 군집: {label} (n={sub['paper_id'].nunique()} papers)",
            out_base=out_base,
            fig_width=args.fig_width,
            fig_height=args.fig_height,
            font_size=args.font_size,
        )
        save_similarity_csv(sim_df_sub, topic_name_map, args.out_dir / f"similarity_{label}.csv")
        save_leaf_order(ordered_ids_sub, topic_name_map, args.out_dir / f"leaf_order_{label}.csv")
        results_for_panel.append((f"{label} (n={sub['paper_id'].nunique()})", dist_sub, labels_sub))

    draw_combined_dendrograms(
        results=results_for_panel,
        out_base=args.out_dir / "hierarchy_4panels",
        fig_width=args.combined_fig_width,
        fig_height=args.combined_fig_height,
        font_size=max(args.font_size - 1.0, 9.0),
    )

    # paper-level table for audit
    audit_path = args.out_dir / "paper_topic_share_audit.csv"
    audit = paper_topic.copy()
    audit["topic_name"] = audit["topic_id"].apply(lambda t: topic_name_map.get(int(t), f"Topic {int(t)}"))
    audit = audit.sort_values(["year", "issue_no_num", "paper_id", "topic_id"])
    audit.to_csv(audit_path, index=False, encoding="utf-8-sig")
    print(f"[OUTPUT] {audit_path}")
    print(f"[DONE] {args.out_dir}")


if __name__ == "__main__":
    main()

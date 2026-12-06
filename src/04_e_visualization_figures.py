from __future__ import annotations

import argparse
import math
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from matplotlib import font_manager
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import networkx as nx
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform


PERIOD_ORDER = ["1996-2005", "2006-2015", "2016-2025"]
ROLE_ORDER = ["SPECIAL", "THEMATIC", "TREND", "REVIEW"]
HEATMAP_ROLE_ORDER = ["SPECIAL", "THEMATIC", "TREND"]
ROLE_KO = {
    "SPECIAL": "특집",
    "THEMATIC": "기획·쟁점",
    "TREND": "동향",
    "REVIEW": "서평",
    "OTHER": "기타",
}

SELECTED_TOPICS = [
    "영문학·언어·교육",
    "문화·역사·대중",
    "맑스·근대성·자본",
    "인종·정체성·세계화",
    "영화·미디어·기억",
    "동물·자연·인공",
    "대학·인문학·교육",
]

# 그림 1의 단순화된 핵심 문제축 조합
FIG1_COMPOSITES = {
    "영문학·언어·교육": ["영문학·언어·교육"],
    "문화·역사·대중 + 맑스·근대성·자본": ["문화·역사·대중", "맑스·근대성·자본"],
    "영화·미디어·기억 + 동물·자연·인공": ["영화·미디어·기억", "동물·자연·인공"],
    "대학·인문학·교육": ["대학·인문학·교육"],
}

BREAK_BANDS = [
    (2003, 2004, "2003~2004"),
    (2016, 2017, "2016~2017"),
]


TOP_K_PERIOD_TOPICS = 5


BUMP_TOPIC_GROUPS = {
    "하락": ["영문학·언어·교육", "문화·역사·대중", "로맨스·가정·서사"],
    "상승": ["영화·미디어·기억", "동물·자연·인공", "페미니즘·젠더·사회", "주체·정동·철학"],
}


DEFAULT_WORKBOOK_RELATIVE = Path(
    "data_processed/sub_runs/chunks_no_editorial_20260301_011310/안과밖_통계분석_결과_05_b.xlsx"
)

MOTIFS = [
    "맑스·근대성·자본 + 문화·역사·대중 + 영문학·언어·교육",
    "로맨스·가정·서사 + 인종·정체성·세계화 + 페미니즘·젠더·사회",
    "대학·인문학·교육 + 문화·역사·대중 + 영문학·언어·교육",
    "동물·자연·인공 + 맑스·근대성·자본 + 폭력·정치·국가",
    "영화·미디어·기억 + 인종·정체성·세계화 + 페미니즘·젠더·사회",
]

MOTIF_LABELS = {
    "맑스·근대성·자본 + 문화·역사·대중 + 영문학·언어·교육": "맑스·근대성·자본 · 문화·역사·대중 · 영문학·언어·교육",
    "로맨스·가정·서사 + 인종·정체성·세계화 + 페미니즘·젠더·사회": "로맨스·가정·서사 · 인종·정체성·세계화 · 페미니즘·젠더·사회",
    "대학·인문학·교육 + 문화·역사·대중 + 영문학·언어·교육": "대학·인문학·교육 · 문화·역사·대중 · 영문학·언어·교육",
    "동물·자연·인공 + 맑스·근대성·자본 + 폭력·정치·국가": "동물·자연·인공 · 맑스·근대성·자본 · 폭력·정치·국가",
    "영화·미디어·기억 + 인종·정체성·세계화 + 페미니즘·젠더·사회": "영화·미디어·기억 · 페미니즘·젠더·사회 · 인종·정체성·세계화",
}

TOPIC_GROUPS = {
    "영문학·언어·교육": "중심 토픽",
    "번역·출판·텍스트": "중심 토픽",
    "대학·인문학·교육": "중심 토픽",
    "동물·자연·인공": "중심 토픽",
    "문화·역사·대중": "매개 토픽",
    "맑스·근대성·자본": "매개 토픽",
    "로맨스·가정·서사": "장면 토픽",
    "영화·미디어·기억": "중간 위치",
    "페미니즘·젠더·사회": "기타",
    "영미시·시학·낭만주의": "기타",
    "인종·정체성·세계화": "기타",
    "주체·정동·철학": "기타",
    "제국·무역·탈식민": "기타",
    "폭력·정치·국가": "기타",
}


JOURNAL_COLORS = {
    "ink": "#1f1f1f",
    "dark": "#4a4a4a",
    "mid": "#7a7a7a",
    "light": "#b8b8b8",
    "band": "#efefef",
    "grid": "#d9d9d9",
}

BUMP_COLORS = {
    "하락": JOURNAL_COLORS["dark"],
    "상승": JOURNAL_COLORS["ink"],
    "기타": "#d0d0d0",
}

BUMP_LINESTYLES = {
    "하락": "-",
    "상승": "--",
    "기타": "-",
}

BUMP_LINEWIDTHS = {
    "하락": 1.25,
    "상승": 1.25,
    "기타": 1.25,
}

GROUP_COLORS = {
    "중심 토픽": JOURNAL_COLORS["dark"],
    "매개 토픽": JOURNAL_COLORS["mid"],
    "장면 토픽": JOURNAL_COLORS["light"],
    "중간 위치": "white",
    "기타": "#d0d0d0",
}

# ── hierarchy 클러스터별 색상 팔레트 ─────────────
# 1) 흑백 인쇄용 그레이스케일 (기본)
CLUSTER_COLORS_GRAY = [
    "#111111",  # cluster 1 — near black
    "#5a5a5a",  # cluster 2 — dark gray
    "#a0a0a0",  # cluster 3 — mid-light gray
    "#ffffff",  # cluster 4 — white (with edge)
    "#3d3d3d",  # spare
    "#7d7d7d",
]
# 2) 컬러 인쇄용 색맹-안전 팔레트(Okabe-Ito 기반, 학술지 인쇄 최적)
#    같은 cluster_id → 04_f 덴드로그램과 동일 색상으로 매핑된다.
CLUSTER_COLORS_COLOR = [
    "#0072B2",  # cluster 1 — blue
    "#D55E00",  # cluster 2 — vermillion
    "#009E73",  # cluster 3 — bluish green
    "#CC79A7",  # cluster 4 — reddish purple
    "#E69F00",  # spare — orange
    "#56B4E9",  # spare — sky blue
]
# 활성 팔레트 (set_color_mode 로 전환)
CLUSTER_COLORS = list(CLUSTER_COLORS_GRAY)
COLOR_MODE = False
CLUSTER_NUM = 4


def set_color_mode(on: bool) -> None:
    """컬러/그레이 모드 전환. on=True 일 때 색맹-안전 팔레트와 _color 접미사 사용."""
    global COLOR_MODE, CLUSTER_COLORS
    COLOR_MODE = bool(on)
    CLUSTER_COLORS = list(CLUSTER_COLORS_COLOR if COLOR_MODE else CLUSTER_COLORS_GRAY)
# main()에서 채워진다. {topic_name: cluster_id (1..k)}
OVERALL_CLUSTERS: dict[str, int] = {}
PERIOD_CLUSTERS: dict[str, dict[str, int]] = {}


def _clusters_from_similarity(sim_csv: Path, labels_csv: Path, k: int = CLUSTER_NUM) -> dict[str, int]:
    """similarity matrix(CSV) + labels(CSV) → {topic_name: cluster_id (1..k)}.
    동일 hierarchy 코드와 같은 average linkage, cosine distance 기준."""
    if not sim_csv.exists() or not labels_csv.exists():
        return {}
    sim = pd.read_csv(sim_csv, encoding="utf-8-sig", index_col=0)
    labels = pd.read_csv(labels_csv, encoding="utf-8-sig")
    sim.index = sim.index.astype(str)
    sim.columns = sim.columns.astype(str)
    label_map = {str(int(r["topic_id"])): str(r["topic_name"]) for _, r in labels.iterrows()}
    topic_ids = list(sim.index)
    sim_arr = sim.values.astype(float)
    dist = 1.0 - sim_arr
    np.fill_diagonal(dist, 0.0)
    dist = np.clip(dist, 0.0, None)
    if dist.shape[0] < 2:
        return {}
    cond = squareform(dist, checks=False)
    Z = linkage(cond, method="average")
    k_eff = min(k, dist.shape[0])
    cl = fcluster(Z, t=k_eff, criterion="maxclust")
    return {label_map.get(tid, tid): int(c) for tid, c in zip(topic_ids, cl)}


def load_hierarchy_clusters(hierarchy_dir: Path) -> None:
    """topic_hierarchy/ 폴더에서 전체 + 기간별 클러스터를 읽어 글로벌에 저장."""
    global OVERALL_CLUSTERS, PERIOD_CLUSTERS
    overall_sim = hierarchy_dir / "similarity_overall_944papers.csv"
    overall_labels = hierarchy_dir / "similarity_labels_overall_944papers.csv"
    OVERALL_CLUSTERS = _clusters_from_similarity(overall_sim, overall_labels)
    PERIOD_CLUSTERS = {}
    for period in PERIOD_ORDER:
        sim_csv = hierarchy_dir / f"similarity_{period}.csv"
        lbl_csv = hierarchy_dir / f"similarity_labels_{period}.csv"
        clusters = _clusters_from_similarity(sim_csv, lbl_csv)
        if clusters:
            PERIOD_CLUSTERS[period] = clusters
    if OVERALL_CLUSTERS:
        print(f"[INFO] hierarchy clusters loaded: overall={len(OVERALL_CLUSTERS)} topics, "
              f"periods={list(PERIOD_CLUSTERS.keys())}")
    else:
        print(f"[WARN] hierarchy clusters not found at {hierarchy_dir}")


def cluster_color_for(topic_name: str, cluster_map: dict[str, int]) -> str | None:
    cid = cluster_map.get(topic_name)
    if cid is None:
        return None
    return CLUSTER_COLORS[(cid - 1) % len(CLUSTER_COLORS)]

GROUP_MARKERS = {
    "중심 토픽": "o",
    "매개 토픽": "o",
    "장면 토픽": "o",
    "중간 위치": "o",
    "기타": "o",
}

ROLE_COLORS = {
    "SPECIAL": "#3f3f3f",
    "THEMATIC": "#707070",
    "TREND": "#a0a0a0",
    "REVIEW": "#d0d0d0",
    "OTHER": "#e3e3e3",
}

ROLE_HATCHES = {
    "SPECIAL": "",
    "THEMATIC": "",
    "TREND": "",
    "REVIEW": "",
    "OTHER": "",
}

LINE_STYLES = {
    "맑스·근대성·자본 + 문화·역사·대중 + 영문학·언어·교육": "-",
    "로맨스·가정·서사 + 인종·정체성·세계화 + 페미니즘·젠더·사회": "-",
    "대학·인문학·교육 + 문화·역사·대중 + 영문학·언어·교육": "-",
    "동물·자연·인공 + 맑스·근대성·자본 + 폭력·정치·국가": "-",
    "영화·미디어·기억 + 페미니즘·젠더·사회 + 인종·정체성·세계화": "-",
}

LINE_MARKERS = {
    "맑스·근대성·자본 + 문화·역사·대중 + 영문학·언어·교육": "o",
    "로맨스·가정·서사 + 인종·정체성·세계화 + 페미니즘·젠더·사회": "s",
    "대학·인문학·교육 + 문화·역사·대중 + 영문학·언어·교육": "^",
    "동물·자연·인공 + 맑스·근대성·자본 + 폭력·정치·국가": "o",
    "영화·미디어·기억 + 인종·정체성·세계화 + 페미니즘·젠더·사회": "s",
}

LABEL_OFFSETS = {
    "영문학·언어·교육": (34, 10),
    "번역·출판·텍스트": (0, -14),
    "문화·역사·대중": (0, 12),
    "맑스·근대성·자본": (0, -14),
    "인종·정체성·세계화": (34, 8),
    "페미니즘·젠더·사회": (0, -14),
    "동물·자연·인공": (34, 10),
    "대학·인문학·교육": (0, -14),
    "영화·미디어·기억": (0, -18),
    "주체·정동·철학": (0, -14),
    "폭력·정치·국가": (0, 12),
    "제국·무역·탈식민": (26, 16),
    "영미시·시학·낭만주의": (28, 10),
    "로맨스·가정·서사": (0, -14),
}


def set_korean_font() -> None:
    candidates = [
        "AppleGothic",
        "NanumSquare Neo",
        "NanumGothic",
        "NanumBarunGothic",
        "Malgun Gothic",
        "Noto Sans CJK KR",
        "Noto Sans CJK JP",
    ]
    available = {font.name for font in font_manager.fontManager.ttflist}
    for name in candidates:
        if name in available:
            plt.rcParams["font.family"] = name
            break

    plt.rcParams.update(
        {
            "axes.unicode_minus": False,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": JOURNAL_COLORS["ink"],
            "axes.linewidth": 0.8,
            "axes.labelsize": 19.8,
            "axes.titlesize": 25.2,
            "axes.titleweight": 900,
            "font.weight": 900,
            "font.sans-serif": candidates,
            "axes.labelweight": 900,
            "xtick.labelsize": 18.0,
            "ytick.labelsize": 18.0,
            "legend.frameon": False,
            "legend.fontsize": 16.2,
            "grid.color": JOURNAL_COLORS["grid"],
            "grid.linewidth": 0.6,
            "grid.alpha": 0.7,
            "lines.linewidth": 1.8,
            "lines.markersize": 4.5,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )



def find_default_workbook(search_dir: Path) -> Path:
    for path in sorted(search_dir.glob("*.xlsx")):
        try:
            xls = pd.ExcelFile(path)
        except Exception:
            continue
        required = {
            "02_Overall_Topic",
            "03_FocusRole_Count",
            "04_RoleTopicShare",
            "08_Motifs",
            "11_YearTopicSeries",
            "12_ChunkShape",
        }
        if required.issubset(set(xls.sheet_names)):
            return path
    raise FileNotFoundError("필수 시트가 있는 통계 workbook을 찾지 못했습니다. --input으로 파일 경로를 지정해 주세요.")



def load_sheets(xlsx_path: Path) -> dict[str, pd.DataFrame]:
    return {
        "paper_master": pd.read_excel(xlsx_path, sheet_name="01_Paper_Master"),
        "overall": pd.read_excel(xlsx_path, sheet_name="02_Overall_Topic"),
        "focus_role": pd.read_excel(xlsx_path, sheet_name="03_FocusRole_Count"),
        "role_topic": pd.read_excel(xlsx_path, sheet_name="04_RoleTopicShare"),
        "edges": pd.read_excel(xlsx_path, sheet_name="07_Top1Top2_Edges"),
        "motifs": pd.read_excel(xlsx_path, sheet_name="08_Motifs"),
        "year_topic": pd.read_excel(xlsx_path, sheet_name="11_YearTopicSeries"),
        "chunk_shape": pd.read_excel(xlsx_path, sheet_name="12_ChunkShape"),
    }


# ── 호수(issue_no) 기반 버킷 재집계 ────────────────────────────────────
ISSUE_BUCKETS: list[tuple[str, int, int]] = [
    ("1~20호", 1, 20),
    ("21~40호", 21, 40),
    ("41~59호", 41, 59),
]
ISSUE_BUCKET_ORDER = [b[0] for b in ISSUE_BUCKETS]


def _issue_no_to_int(series: pd.Series) -> pd.Series:
    return pd.to_numeric(
        series.astype(str).str.extract(r"(\d+)", expand=False), errors="coerce"
    )


def _bucket_of(n: float) -> str | None:
    if pd.isna(n):
        return None
    n = int(n)
    for label, lo, hi in ISSUE_BUCKETS:
        if lo <= n <= hi:
            return label
    return None


def rebuild_sheets_by_issue_bucket(sheets: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """paper_master.issue_no 기반 1~20/21~40/41~59 버킷으로 모든 파생 시트를 재집계.

    반환되는 dict는 원본과 동일한 키 구조를 가지며, 'period' 컬럼이 호수 버킷 라벨로 채워진다.
    이후 기존 시각화 함수들이 그대로 동작한다 (PERIOD_ORDER 만 교체하면 됨).
    """
    pm = sheets["paper_master"].copy()
    pm["issue_num"] = _issue_no_to_int(pm["issue_no"])
    pm["bucket"] = pm["issue_num"].apply(_bucket_of)
    pm = pm[pm["bucket"].notna()].copy()
    pm["period"] = pm["bucket"]  # 모든 시트 공통 키

    # ── 04_RoleTopicShare 재구성: (period=bucket, issue_role, topic) → paper_count + share_within_role_period
    rt_src = pm[pm["top1_label"].notna() & pm["issue_role"].notna()].copy()
    rt = (
        rt_src.groupby(["period", "issue_role", "top1_label"], as_index=False)
        .size()
        .rename(columns={"top1_label": "topic", "size": "paper_count"})
    )
    role_period_total = rt.groupby(["period", "issue_role"])["paper_count"].transform("sum")
    rt["share_within_role_period"] = rt["paper_count"] / role_period_total.replace(0, np.nan)
    rt["share_within_role_period"] = rt["share_within_role_period"].fillna(0.0)
    rt["role_ko"] = rt["issue_role"].map(ROLE_KO).fillna(rt["issue_role"])

    # ── 03_FocusRole_Count 재구성 (4개 focus role만 + share_within_period)
    focus_roles = ["SPECIAL", "THEMATIC", "TREND", "REVIEW"]
    fr_src = pm[pm["issue_role"].isin(focus_roles)].copy()
    fr = (
        fr_src.groupby(["period", "issue_role"], as_index=False)
        .size()
        .rename(columns={"size": "paper_count"})
    )
    period_total_pm = pm.groupby("period").size()
    fr["share_within_period"] = fr.apply(
        lambda r: r["paper_count"] / period_total_pm.get(r["period"], np.nan), axis=1
    ).fillna(0.0)
    fr["role_ko"] = fr["issue_role"].map(ROLE_KO).fillna(fr["issue_role"])

    # ── 07_Top1Top2_Edges 재구성: (period=bucket, top1_label, top2_label) per (ALL + role)
    edges_rows = []
    pair_src = pm[pm["top1_label"].notna() & pm["top2_label"].notna()].copy()
    # ALL
    all_e = (
        pair_src.groupby(["period", "top1_label", "top2_label"], as_index=False)
        .size()
        .rename(columns={"size": "count"})
    )
    all_e["issue_role"] = "ALL"
    all_e["issue_role_ko"] = "전체"
    edges_rows.append(all_e)
    # per role (focus 4개만, plot에서 필요한 만큼)
    for role in focus_roles:
        sub = pair_src[pair_src["issue_role"] == role]
        if sub.empty:
            continue
        e = (
            sub.groupby(["period", "top1_label", "top2_label"], as_index=False)
            .size()
            .rename(columns={"size": "count"})
        )
        e["issue_role"] = role
        e["issue_role_ko"] = ROLE_KO.get(role, role)
        edges_rows.append(e)
    edges = pd.concat(edges_rows, ignore_index=True)
    period_role_total = edges.groupby(["period", "issue_role"])["count"].transform("sum")
    edges["share_within_period_role_edges"] = (
        edges["count"] / period_role_total.replace(0, np.nan)
    ).fillna(0.0)

    # ── 11_YearTopicSeries 호수 버전 (year 자리에 bucket 라벨이 들어가지만, plot_period_top_topics는
    #     버킷 모드에서 별도 경로를 타므로 형태만 맞춰 둠)
    yt_src = pm[pm["top1_label"].notna()].copy()
    yt_all = (
        yt_src.groupby(["period", "top1_label"], as_index=False)
        .size()
        .rename(columns={"top1_label": "topic", "size": "paper_count"})
    )
    period_total_yt = yt_all.groupby("period")["paper_count"].transform("sum")
    yt_all["share_within_year_role"] = yt_all["paper_count"] / period_total_yt.replace(0, np.nan)
    yt_all["issue_role"] = "ALL"
    yt_all["issue_role_ko"] = "전체"
    yt_all["year"] = yt_all["period"]  # plot_period_top_topics는 호수 모드에서 사용 안 함

    out = dict(sheets)
    out["paper_master"] = pm
    out["role_topic"] = rt
    out["focus_role"] = fr
    out["edges"] = edges
    out["year_topic"] = yt_all
    # ── 08_Motifs 재구성: top1+top2+top3을 정렬한 3-튜플 단위 카운트 (ALL only)
    motif_src = pm[
        pm["top1_label"].notna() & pm["top2_label"].notna() & pm["top3_label"].notna()
    ].copy()
    if not motif_src.empty:
        sorted_motif = motif_src[["top1_label", "top2_label", "top3_label"]].apply(
            lambda r: " + ".join(sorted([r["top1_label"], r["top2_label"], r["top3_label"]])),
            axis=1,
        )
        ordered_motif = motif_src[["top1_label", "top2_label", "top3_label"]].apply(
            lambda r: " + ".join([r["top1_label"], r["top2_label"], r["top3_label"]]),
            axis=1,
        )
        mo = pd.DataFrame({
            "period": motif_src["period"].values,
            "motif_sorted": sorted_motif.values,
            "motif_ordered": ordered_motif.values,
        })
        mo_all = (
            mo.groupby(["period", "motif_sorted", "motif_ordered"], as_index=False)
            .size()
            .rename(columns={"size": "count"})
        )
        mo_all["issue_role"] = "ALL"
        mo_all["issue_role_ko"] = "전체"
        period_total_mo = mo_all.groupby("period")["count"].transform("sum")
        mo_all["share_within_period_role"] = (
            mo_all["count"] / period_total_mo.replace(0, np.nan)
        ).fillna(0.0)
        out["motifs"] = mo_all
    # overall, chunk_shape는 토픽-레벨 글로벌 통계라 그대로 유지
    return out


def compute_issue_bucket_top_topics(
    df_paper_master: pd.DataFrame, top_k: int = TOP_K_PERIOD_TOPICS
) -> pd.DataFrame:
    """호수 버킷별 평균 점유율(top1_label 기반) Top-K 토픽 테이블."""
    pm = df_paper_master.copy()
    if "issue_num" not in pm.columns:
        pm["issue_num"] = _issue_no_to_int(pm["issue_no"])
    if "bucket" not in pm.columns:
        pm["bucket"] = pm["issue_num"].apply(_bucket_of)
    pm = pm[pm["bucket"].notna() & pm["top1_label"].notna()].copy()
    counts = (
        pm.groupby(["bucket", "top1_label"], as_index=False)
        .size()
        .rename(columns={"top1_label": "topic", "size": "paper_count"})
    )
    bucket_total = counts.groupby("bucket")["paper_count"].transform("sum")
    counts["share_pct"] = counts["paper_count"] / bucket_total * 100.0
    counts["bucket"] = pd.Categorical(counts["bucket"], categories=ISSUE_BUCKET_ORDER, ordered=True)
    counts = counts.sort_values(["bucket", "share_pct", "topic"], ascending=[True, False, True])
    counts["rank"] = counts.groupby("bucket").cumcount() + 1
    return counts[counts["rank"] <= int(top_k)].copy()


def plot_paper_diversity_trends(df_paper: pd.DataFrame, outdir: Path) -> None:
    df = df_paper.copy()
    if "year" not in df.columns or "top1_prob" not in df.columns or "top3_entropy" not in df.columns:
        return

    yearly = (
        df.groupby("year", as_index=False)
        .agg(
            mean_top1_prob=("top1_prob", "mean"),
            median_top1_prob=("top1_prob", "median"),
            mean_entropy=("top3_entropy", "mean"),
            median_entropy=("top3_entropy", "median"),
            paper_count=("paper_id_norm", "count"),
        )
        .sort_values("year")
    )

    # 3년 중심 이동평균으로 장기 추세를 읽기 쉽게 만든다.
    for col in ["mean_top1_prob", "median_top1_prob", "mean_entropy", "median_entropy"]:
        yearly[f"{col}_ma3"] = yearly[col].rolling(window=3, center=True, min_periods=1).mean()

    fig, (ax1, ax2) = plt.subplots(
        nrows=2,
        figsize=(10.8, 7.2),
        sharex=True,
        gridspec_kw={"height_ratios": [1.0, 1.0], "hspace": 0.10},
    )

    add_break_bands(ax1, show_labels=True)
    add_break_bands(ax2, show_labels=False)

    # (A) 상위 1개 토픽 집중도
    ax1.plot(
        yearly["year"],
        yearly["mean_top1_prob_ma3"],
        color=JOURNAL_COLORS["ink"],
        linewidth=2.0,
        label="평균 top1 비중 (3년 이동평균)",
    )
    ax1.scatter(
        yearly["year"],
        yearly["mean_top1_prob"],
        color=JOURNAL_COLORS["mid"],
        s=14,
        alpha=0.65,
        zorder=3,
    )
    ax1.set_ylabel("상위 1개 토픽 비중")
    ax1.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
    ax1.set_title("그림 0. 논문별 토픽 집중도와 다양성의 장기 추세", loc="left")
    ax1.grid(axis="y")
    ax1.text(0.01, 0.90, "(A)", transform=ax1.transAxes, fontsize=19.8, fontweight=900, color=JOURNAL_COLORS["ink"])

    # (B) 상위 3개 토픽 엔트로피
    ax2.plot(
        yearly["year"],
        yearly["mean_entropy_ma3"],
        color=JOURNAL_COLORS["dark"],
        linewidth=2.0,
        label="평균 top3 엔트로피 (3년 이동평균)",
    )
    ax2.scatter(
        yearly["year"],
        yearly["mean_entropy"],
        color=JOURNAL_COLORS["light"],
        s=14,
        alpha=0.70,
        zorder=3,
    )
    ax2.set_ylabel("상위 3개 토픽 엔트로피")
    ax2.set_xlabel("연도")
    ax2.grid(axis="y")
    ax2.text(0.01, 0.90, "(B)", transform=ax2.transAxes, fontsize=19.8, fontweight=900, color=JOURNAL_COLORS["ink"])

    years = yearly["year"].tolist()
    step = 2 if len(years) > 20 else 1
    ax2.set_xticks(years[::step])
    ax2.set_xlim(min(years) - 0.5, max(years) + 0.5)

    handles = [
        Line2D([0], [0], color=JOURNAL_COLORS["ink"], linewidth=2.0, label="상위 1개 토픽 집중도"),
        Line2D([0], [0], color=JOURNAL_COLORS["dark"], linewidth=2.0, label="상위 3개 토픽 다양성"),
    ]
    ax2.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, columnspacing=1.6, handlelength=2.8)

    save_figure(fig, outdir, "figure0_paper_diversity_trends")


# --- Additional introductory figure: Decade/period top-topic bar chart ---
# --- Additional introductory figure: Decade/period top-topic bar chart ---
def plot_period_top_topics(df_year_topic: pd.DataFrame, outdir: Path, top_k: int = TOP_K_PERIOD_TOPICS) -> None:
    df = df_year_topic[df_year_topic["issue_role"] == "ALL"].copy()
    if "year" not in df.columns or "topic" not in df.columns or "share_within_year_role" not in df.columns:
        return

    def map_period(year: int) -> str:
        year = int(year)
        if 1996 <= year <= 2005:
            return "1996-2005"
        if 2006 <= year <= 2015:
            return "2006-2015"
        return "2016-2025"

    df["period"] = df["year"].apply(map_period)
    period_share = (
        df.groupby(["period", "topic"], as_index=False)["share_within_year_role"]
        .mean()
        .rename(columns={"share_within_year_role": "mean_share"})
    )
    period_share["share_pct"] = period_share["mean_share"] * 100
    period_share["period"] = pd.Categorical(period_share["period"], categories=PERIOD_ORDER, ordered=True)
    period_share = period_share.sort_values(["period", "share_pct", "topic"], ascending=[True, False, True])
    period_share["rank"] = period_share.groupby("period").cumcount() + 1
    top_df = period_share[period_share["rank"] <= int(top_k)].copy()

    fig, axes = plt.subplots(1, len(PERIOD_ORDER), figsize=(15.2, 5.4), sharex=False)
    if len(PERIOD_ORDER) == 1:
        axes = [axes]

    # 기간 레이블 매핑: 년도 → 호수
    PERIOD_LABELS = {"1996-2005": "1~20호", "2006-2015": "21~40호", "2016-2025": "41~59호"}

    gray_palette = [JOURNAL_COLORS["ink"], JOURNAL_COLORS["dark"], JOURNAL_COLORS["mid"], "#9c9c9c", "#c0c0c0"]

    for ax, period in zip(axes, PERIOD_ORDER):
        sub = top_df[top_df["period"] == period].sort_values("share_pct", ascending=True)
        if sub.empty:
            ax.axis("off")
            continue

        y = np.arange(len(sub))
        colors = gray_palette[: len(sub)]
        ax.barh(y, sub["share_pct"], color=colors, edgecolor=JOURNAL_COLORS["ink"], linewidth=0.4)
        ax.set_yticks(y)
        ax.set_yticklabels(sub["topic"], fontsize=15)
        ax.set_title(PERIOD_LABELS.get(period, period), fontsize=20.4, fontweight=900)
        ax.set_xlabel("평균 점유율(%)", fontsize=16.8)
        ax.grid(axis="x")
        ax.set_axisbelow(True)

        xmax = max(float(sub["share_pct"].max()) * 1.18, 5)
        ax.set_xlim(0, xmax)
        for yi, (_, row) in enumerate(sub.iterrows()):
            ax.text(
                float(row["share_pct"]) + xmax * 0.015,
                yi,
                f"{row['share_pct']:.1f}%",
                va="center",
                ha="left",
                fontsize=13.2,
                color=JOURNAL_COLORS["dark"],
            )

    plt.tight_layout()
    save_figure(fig, outdir, "figureA_top_topics_by_period")


def plot_issue_bucket_top_topics(
    df_paper_master: pd.DataFrame, outdir: Path, top_k: int = TOP_K_PERIOD_TOPICS
) -> None:
    """호수 버킷(1~20호 / 21~40호 / 41~59호) 기준 Top-K 토픽 평균 점유율 figure A."""
    top_df = compute_issue_bucket_top_topics(df_paper_master, top_k=top_k)
    if top_df.empty:
        return

    fig, axes = plt.subplots(1, len(ISSUE_BUCKET_ORDER), figsize=(15.2, 5.4), sharex=False)
    if len(ISSUE_BUCKET_ORDER) == 1:
        axes = [axes]

    gray_palette = [JOURNAL_COLORS["ink"], JOURNAL_COLORS["dark"], JOURNAL_COLORS["mid"], "#9c9c9c", "#c0c0c0"]

    for ax, bucket in zip(axes, ISSUE_BUCKET_ORDER):
        sub = top_df[top_df["bucket"] == bucket].sort_values("share_pct", ascending=True)
        if sub.empty:
            ax.axis("off")
            continue

        y = np.arange(len(sub))
        colors = gray_palette[: len(sub)]
        ax.barh(y, sub["share_pct"], color=colors, edgecolor=JOURNAL_COLORS["ink"], linewidth=0.4)
        ax.set_yticks(y)
        ax.set_yticklabels(sub["topic"], fontsize=15)
        ax.set_title(str(bucket), fontsize=20.4, fontweight=900)
        ax.set_xlabel("평균 점유율(%)", fontsize=16.8)
        ax.grid(axis="x")
        ax.set_axisbelow(True)

        xmax = max(float(sub["share_pct"].max()) * 1.18, 5)
        ax.set_xlim(0, xmax)
        for yi, (_, row) in enumerate(sub.iterrows()):
            ax.text(
                float(row["share_pct"]) + xmax * 0.015,
                yi,
                f"{row['share_pct']:.1f}%",
                va="center",
                ha="left",
                fontsize=13.2,
                color=JOURNAL_COLORS["dark"],
            )

    plt.tight_layout()
    save_figure(fig, outdir, "figureA_top_topics_by_issue_bucket")


# --- Issue block bump chart for falling, rising, persistent topics ---
def plot_period_bump_chart(df_year_topic: pd.DataFrame, outdir: Path) -> None:
    df = df_year_topic[df_year_topic["issue_role"] == "ALL"].copy()
    required = {"year", "topic", "share_within_year_role"}
    if not required.issubset(df.columns):
        return

    def map_period(year: int) -> str:
        year = int(year)
        if 1996 <= year <= 2005:
            return "1996-2005"
        if 2006 <= year <= 2015:
            return "2006-2015"
        return "2016-2025"

    df["period"] = df["year"].apply(map_period)
    summary = (
        df.groupby(["period", "topic"], as_index=False)["share_within_year_role"]
        .mean()
        .rename(columns={"share_within_year_role": "mean_share"})
    )

    # 각 시기마다 전체 토픽 집합을 모두 포함시켜 순위를 계산한다.
    all_topics = sorted(df["topic"].dropna().unique().tolist())
    full_index = pd.MultiIndex.from_product([PERIOD_ORDER, all_topics], names=["period", "topic"])
    summary = (
        summary.set_index(["period", "topic"])
        .reindex(full_index, fill_value=0)
        .reset_index()
    )
    summary["period"] = pd.Categorical(summary["period"], categories=PERIOD_ORDER, ordered=True)
    summary = summary.sort_values(["period", "mean_share", "topic"], ascending=[True, False, True])
    summary["rank"] = summary.groupby("period").cumcount() + 1

    def get_group(topic: str) -> str:
        for group, topics in BUMP_TOPIC_GROUPS.items():
            if topic in topics:
                return group
        return "기타"

    topics = all_topics
    rank_wide = (
        summary.pivot(index="topic", columns="period", values="rank")
        .reindex(index=topics, columns=PERIOD_ORDER)
    )

    x = np.arange(len(PERIOD_ORDER))
    fig, ax = plt.subplots(figsize=(10.6, 6.8))

    for topic in topics:
        y = rank_wide.loc[topic].values.astype(float)
        if np.isnan(y).all():
            continue
        group = get_group(topic)
        color = BUMP_COLORS[group]
        linestyle = BUMP_LINESTYLES[group]
        linewidth = BUMP_LINEWIDTHS[group]
        alpha = 0.95 if group != "기타" else 0.45
        zorder = 4 if group != "기타" else 2

        ax.plot(
            x,
            y,
            color=color,
            linestyle=linestyle,
            linewidth=linewidth,
            alpha=alpha,
            zorder=zorder,
        )
        ax.scatter(
            x,
            y,
            color=color,
            s=16,
            alpha=alpha,
            zorder=zorder + 0.2,
        )

    # 각 시기별 최상위 4개, 최하위 2개 토픽을 점 오른쪽에 표기
    period_to_x = {period: xi for xi, period in enumerate(PERIOD_ORDER)}
    for period in PERIOD_ORDER:
        period_ranks = summary[summary["period"] == period].copy()
        if period_ranks.empty:
            continue

        top_topics = period_ranks.nsmallest(4, "rank")
        bottom_topics = period_ranks.nlargest(2, "rank")
        label_df = pd.concat([top_topics, bottom_topics], axis=0).drop_duplicates(subset=["topic"])

        for _, row in label_df.iterrows():
            topic = row["topic"]
            rank_value = float(row["rank"])
            share_value = float(row["mean_share"]) * 100
            ax.text(
                period_to_x[period] + 0.06,
                rank_value,
                f"{topic} ({share_value:.1f}%)",
                ha="left",
                va="center",
                fontsize=15.8,
                color=JOURNAL_COLORS["ink"],
                fontweight=900,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(PERIOD_ORDER)
    max_rank = int(np.nanmax(rank_wide.values))
    ax.set_yticks(np.arange(1, max_rank + 1))
    ax.set_ylim(max_rank + 0.5, 0.5)
    ax.set_ylabel("순위")
    ax.set_xlabel("시기")
    ax.grid(axis="y")
    ax.margins(x=0.26)

    # Legend removed as per instructions.

    save_figure(fig, outdir, "figureA1_period_bump_chart")


def plot_yearly_topic_rank_flows(
    df_year_topic: pd.DataFrame,
    df_overall: pd.DataFrame,
    outdir: Path,
    top_n: int = 8,
) -> None:
    required_year = {"year", "topic", "share_within_year_role", "issue_role"}
    required_overall = {"topic", "top123_count"}
    if not required_year.issubset(df_year_topic.columns) or not required_overall.issubset(df_overall.columns):
        return

    df = df_year_topic[df_year_topic["issue_role"] == "ALL"].copy()
    if df.empty:
        return

    yearly = (
        df.pivot_table(
            index="year",
            columns="topic",
            values="share_within_year_role",
            aggfunc="sum",
            fill_value=0,
        )
        .sort_index()
    )
    if yearly.empty:
        return

    overall_order = (
        df_overall[["topic", "top123_count"]]
        .dropna(subset=["topic"])
        .sort_values(["top123_count", "topic"], ascending=[False, True])
    )
    ranked_topics = [topic for topic in overall_order["topic"].tolist() if topic in yearly.columns]

    selected = [topic for topic in SELECTED_TOPICS if topic in yearly.columns]
    if len(selected) < top_n:
        for topic in ranked_topics:
            if topic not in selected:
                selected.append(topic)
            if len(selected) >= top_n:
                break
    else:
        selected = selected[:top_n]

    if not selected:
        return

    # 원시 연도별 순위는 낙폭이 너무 심하므로 3년 중심 이동평균을 먼저 적용한 뒤 순위를 계산한다.
    yearly_smooth = yearly.rolling(window=3, center=True, min_periods=1).mean()
    rank_df = yearly_smooth.rank(axis=1, ascending=False, method="min")
    rank_df = rank_df[selected].copy()

    color_cycle = [
        "#111111",
        "#2a2a2a",
        "#444444",
        "#5e5e5e",
        "#787878",
        "#929292",
        "#acacac",
        "#c6c6c6",
    ]
    start_marker_cycle = ["o", "s", "D", "^", "P", "X", "v", "<"]
    end_marker_cycle = ["o", "s", "D", "^", "P", "X", "v", ">"]

    fig, ax = plt.subplots(figsize=(12.0, 7.0))
    add_break_bands(ax, show_labels=True)

    years = rank_df.index.to_numpy(dtype=float)
    line_handles = []

    for idx, topic in enumerate(selected):
        color = color_cycle[idx % len(color_cycle)]
        start_marker = start_marker_cycle[idx % len(start_marker_cycle)]
        end_marker = end_marker_cycle[idx % len(end_marker_cycle)]
        ranks = rank_df[topic].to_numpy(dtype=float)
        topic_share = yearly[topic].to_numpy(dtype=float)

        # 실제 첫 출현 시점과 마지막 출현 시점을 표시한다.
        active_idx = np.where(topic_share > 0)[0]
        if len(active_idx) == 0:
            continue
        first_idx = int(active_idx[0])
        last_idx = int(active_idx[-1])

        # 토픽이 실제로 등장한 구간만 그리고, 비등장 구간은 연결하지 않는다.
        masked_ranks = np.where(topic_share > 0, ranks, np.nan)
        line, = ax.plot(
            years,
            masked_ranks,
            color=color,
            linestyle="-",
            linewidth=2.4,
            alpha=0.98,
            label=topic,
            zorder=3,
        )
        ax.scatter(
            [years[first_idx]],
            [ranks[first_idx]],
            marker=start_marker,
            s=52,
            facecolor=color,
            edgecolor=color,
            linewidth=0.9,
            zorder=4,
        )
        ax.scatter(
            [years[last_idx]],
            [ranks[last_idx]],
            marker=end_marker,
            s=62,
            facecolor="white",
            edgecolor=color,
            linewidth=1.5,
            zorder=4,
        )
        line_handles.append(line)

    # 우측 라벨도 '마지막 출현 시점' 기준으로 붙인다.
    end_points = []
    for idx, topic in enumerate(selected):
        topic_share = yearly[topic].to_numpy(dtype=float)
        active_idx = np.where(topic_share > 0)[0]
        if len(active_idx) == 0:
            continue
        last_idx = int(active_idx[-1])
        end_points.append(
            {
                "topic": topic,
                "rank": float(rank_df[topic].iloc[last_idx]),
                "year": float(years[last_idx]),
                "color": color_cycle[idx % len(color_cycle)],
            }
        )
    end_points = sorted(end_points, key=lambda x: (x["year"], x["rank"]))

    label_y = []
    min_gap = 0.42
    for item in end_points:
        y = item["rank"]
        if label_y and y - label_y[-1] < min_gap:
            y = label_y[-1] + min_gap
        label_y.append(y)

    max_year = float(years[-1])
    for item, y in zip(end_points, label_y):
        x_text = item["year"] + 0.35
        if x_text > max_year + 1.9:
            x_text = max_year + 1.9
        ax.text(
            x_text,
            y,
            item["topic"],
            ha="left",
            va="center",
            fontsize=16.2,
            fontweight=900,
            color=item["color"],
            bbox=dict(boxstyle="round,pad=0.10", facecolor="white", edgecolor="none", alpha=0.74),
            zorder=4,
            clip_on=False,
        )

    max_rank = int(np.nanmax(rank_df.to_numpy(dtype=float)))
    ax.set_xlim(float(years.min()) - 0.5, float(years.max()) + 2.3)
    ax.set_ylim(max_rank + 0.5, 0.5)
    ax.set_xlabel("연도")
    ax.set_ylabel("연도별 토픽 순위 (3년 평활화)")
    ax.grid(axis="y")

    yticks = np.arange(1, max_rank + 1)
    ax.set_yticks(yticks)

    xticks = list(range(int(years.min()), int(years.max()) + 1, 2))
    if int(years.max()) not in xticks:
        xticks.append(int(years.max()))
    ax.set_xticks(sorted(set(xticks)))

    ax.legend(
        handles=line_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.14),
        ncol=4,
        columnspacing=1.4,
        handlelength=2.8,
    )

    ax.text(
        0.01,
        -0.16,
        "시작점=첫 출현(채운 기호), 끝점=마지막 출현(빈 기호)",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=15.8,
        color=JOURNAL_COLORS["dark"],
    )

    save_figure(fig, outdir, "figureA1_yearly_topic_rank_flows")


# --- Δpp diverging bar chart ---
def plot_delta_pp_diverging_bars(df_year_topic: pd.DataFrame, outdir: Path) -> None:
    df = df_year_topic[df_year_topic["issue_role"] == "ALL"].copy()
    required = {"year", "topic", "share_within_year_role"}
    if not required.issubset(df.columns):
        return

    def map_period(year: int) -> str:
        year = int(year)
        if 1996 <= year <= 2005:
            return "1996-2005"
        if 2006 <= year <= 2015:
            return "2006-2015"
        return "2016-2025"

    df["period"] = df["year"].apply(map_period)
    summary = (
        df.groupby(["period", "topic"], as_index=False)["share_within_year_role"]
        .mean()
        .rename(columns={"share_within_year_role": "mean_share"})
    )

    # A1과 동일하게 전체 토픽 집합을 period마다 모두 포함시켜 계산한다.
    all_topics = sorted(df["topic"].dropna().unique().tolist())
    full_index = pd.MultiIndex.from_product([PERIOD_ORDER, all_topics], names=["period", "topic"])
    summary = (
        summary.set_index(["period", "topic"])
        .reindex(full_index, fill_value=0)
        .reset_index()
    )
    summary["period"] = pd.Categorical(summary["period"], categories=PERIOD_ORDER, ordered=True)

    wide = (
        summary.pivot(index="topic", columns="period", values="mean_share")
        .reindex(index=all_topics, columns=PERIOD_ORDER, fill_value=0)
    )
    wide["delta_pp"] = (wide[PERIOD_ORDER[-1]] - wide[PERIOD_ORDER[0]]) * 100
    wide = wide.sort_values(["delta_pp", PERIOD_ORDER[-1], "topic"], ascending=[True, True, True]).reset_index()

    def get_group(topic: str) -> str:
        for group, topics in BUMP_TOPIC_GROUPS.items():
            if topic in topics:
                return group
        return "기타"

    wide["group"] = wide["topic"].apply(get_group)
    wide["color"] = wide["group"].map(BUMP_COLORS).fillna("#d0d0d0")

    fig, ax = plt.subplots(figsize=(9.8, 7.6))
    y = np.arange(len(wide))
    ax.barh(y, wide["delta_pp"], color=wide["color"], edgecolor=JOURNAL_COLORS["ink"], linewidth=0.4)
    ax.axvline(0, color=JOURNAL_COLORS["ink"], linewidth=1.0)

    ax.set_yticks(y)
    ax.set_yticklabels(wide["topic"], fontsize=16.2)
    ax.set_xlabel("Δpp (2016-2025 − 1996-2005)")
    ax.set_ylabel("토픽")
    ax.grid(axis="x")
    ax.set_axisbelow(True)

    xmax = max(abs(float(wide["delta_pp"].min())), abs(float(wide["delta_pp"].max())))
    xmax = max(xmax * 1.18, 5)
    ax.set_xlim(-xmax, xmax)

    for yi, (_, row) in enumerate(wide.iterrows()):
        value = float(row["delta_pp"])
        ha = "left" if value >= 0 else "right"
        xtext = value + (xmax * 0.02 if value >= 0 else -xmax * 0.02)
        ax.text(
            xtext,
            yi,
            f"{value:+.2f}",
            va="center",
            ha=ha,
            fontsize=15.3,
            color=JOURNAL_COLORS["dark"],
        )

    legend_handles = [
        Patch(facecolor=BUMP_COLORS["상승"], edgecolor=JOURNAL_COLORS["ink"], label="상승 토픽"),
        Patch(facecolor=BUMP_COLORS["하락"], edgecolor=JOURNAL_COLORS["ink"], label="하락 토픽"),
        Patch(facecolor=BUMP_COLORS["기타"], edgecolor=JOURNAL_COLORS["ink"], label="기타 토픽"),
    ]
    ax.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=3)

    save_figure(fig, outdir, "figureA2_delta_pp_diverging_bars")


# --- Combined Figure B: Stacked HHI, top-1 share, top-3 entropy ---
def plot_combined_structure_trends(df_paper: pd.DataFrame, df_year_topic: pd.DataFrame, outdir: Path) -> None:
    paper = df_paper.copy()
    year_topic = df_year_topic[df_year_topic["issue_role"] == "ALL"].copy()

    required_paper = {"year", "top1_prob", "top3_entropy", "paper_id_norm"}
    required_year = {"year", "topic", "share_within_year_role"}
    if not required_paper.issubset(paper.columns) or not required_year.issubset(year_topic.columns):
        return

    yearly_paper = (
        paper.groupby("year", as_index=False)
        .agg(
            mean_top1_prob=("top1_prob", "mean"),
            mean_entropy=("top3_entropy", "mean"),
            paper_count=("paper_id_norm", "count"),
        )
        .sort_values("year")
    )
    for col in ["mean_top1_prob", "mean_entropy"]:
        yearly_paper[f"{col}_ma3"] = yearly_paper[col].rolling(window=3, center=True, min_periods=1).mean()

    yearly_topic = (
        year_topic.pivot_table(
            index="year",
            columns="topic",
            values="share_within_year_role",
            aggfunc="sum",
            fill_value=0,
        )
        .sort_index()
    )
    hhi = yearly_topic.pow(2).sum(axis=1)

    fig, (ax1, ax2) = plt.subplots(
        nrows=2,
        figsize=(10.8, 7.4),
        sharex=True,
        gridspec_kw={"height_ratios": [1.0, 1.15], "hspace": 0.10},
    )

    add_break_bands(ax1, show_labels=True)
    add_break_bands(ax2, show_labels=False)

    # (A) 연도별 HHI
    ax1.plot(
        hhi.index,
        hhi.values,
        color=JOURNAL_COLORS["ink"],
        linewidth=2.0,
    )
    ax1.scatter(
        hhi.index,
        hhi.values,
        color=JOURNAL_COLORS["mid"],
        s=14,
        alpha=0.75,
        zorder=3,
    )
    ax1.set_ylabel("")
    ax1.grid(axis="y")
    ax1.yaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=1))
    ax1.text(0.01, 0.90, "(A)", transform=ax1.transAxes, fontsize=19.8, fontweight=900, color=JOURNAL_COLORS["ink"])

    # (B) 상위 1개 토픽 집중도(실선) + 상위 3개 토픽 다양성(점선)
    line_top1, = ax2.plot(
        yearly_paper["year"],
        yearly_paper["mean_top1_prob_ma3"],
        color=JOURNAL_COLORS["dark"],
        linewidth=2.0,
        linestyle="-",
        label="상위 1개 토픽 집중도",
    )
    # Removed ax2.scatter for mean_top1_prob as per instructions.

    ax2b = ax2.twinx()
    line_entropy, = ax2b.plot(
        yearly_paper["year"],
        yearly_paper["mean_entropy_ma3"],
        color=JOURNAL_COLORS["dark"],
        linewidth=2.0,
        linestyle="--",
        label="상위 3개 토픽 다양성(엔트로피)",
    )
    # Removed ax2b.scatter for mean_entropy as per instructions.

    ax2.set_ylabel("")
    ax2.yaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=1))
    ax2b.set_ylabel("")
    ax2b.set_yticks([])
    ax2.set_xlabel("연도")
    ax2.grid(axis="y")
    ax2.text(0.01, 0.90, "(B)", transform=ax2.transAxes, fontsize=19.8, fontweight=900, color=JOURNAL_COLORS["ink"])

    years = sorted(set(hhi.index.tolist()) | set(yearly_paper["year"].tolist()) | {2025})
    if years:
        step = 2 if len(years) > 20 else 1
        xticks = years[::step]
        if 2025 not in xticks:
            xticks.append(2025)
        xticks = sorted(set(xticks))
        ax2.set_xticks(xticks)
        ax2.set_xlim(min(years) - 0.5, 2025 + 0.5)

    legend_handles = [
        Line2D([0], [0], color=JOURNAL_COLORS["dark"], linewidth=2.0, linestyle="-", label="(A) 연도별 토픽 집중도"),
        Line2D([0], [0], color=JOURNAL_COLORS["dark"], linewidth=2.0, linestyle="-", label="(B) 상위 1개 토픽 집중도"),
        Line2D([0], [0], color=JOURNAL_COLORS["dark"], linewidth=2.0, linestyle="--", label="상위 3개 토픽 다양성"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", bbox_to_anchor=(0.5, 0.01), ncol=3, columnspacing=1.8, handlelength=3.0)

    save_figure(fig, outdir, "figureB_combined_structure_trends")


# --- Figure B2: figureB와 동일, x축=호수(1~59), 호수 단위 집계 ---
def plot_combined_structure_trends_b2(df_paper: pd.DataFrame, df_year_topic: pd.DataFrame, outdir: Path) -> None:
    """figureB와 동일 내용, x축을 호수(1~59)로 표시. (연도 단위 집계, 호수 좌표 매핑)

    선 모양은 figureB(연도 집계)와 동일하게 유지하되, x축 라벨을 호수로 표기한다.
    같은 그림을 paper_figures / paper_figures_by_issue 두 폴더에 모두 저장한다.
    """
    paper = df_paper.copy()
    year_topic = df_year_topic[df_year_topic["issue_role"] == "ALL"].copy()

    required_paper = {"year", "top1_prob", "top3_entropy", "paper_id_norm"}
    required_year = {"year", "topic", "share_within_year_role"}
    if not required_paper.issubset(paper.columns) or not required_year.issubset(year_topic.columns):
        return

    def y2i(yr) -> float:
        """연도 → 호수 중앙값 (1996년=1~2호 기준, 연 2호 발행)"""
        return float((int(yr) - 1996) * 2 + 1.5)

    # ── 연도 단위 paper-level 집계 (figureB와 동일) ──────────────
    issue_paper = (
        paper.groupby("year", as_index=False)
        .agg(
            mean_top1_prob=("top1_prob", "mean"),
            mean_entropy=("top3_entropy", "mean"),
            paper_count=("paper_id_norm", "count"),
        )
        .sort_values("year")
    )
    for col in ["mean_top1_prob", "mean_entropy"]:
        issue_paper[f"{col}_ma3"] = (
            issue_paper[col].rolling(window=3, center=True, min_periods=1).mean()
        )

    # ── 연도 단위 토픽 점유율 → HHI ────────────────────────────
    yearly_topic = (
        year_topic.pivot_table(
            index="year",
            columns="topic",
            values="share_within_year_role",
            aggfunc="sum",
            fill_value=0,
        ).sort_index()
    )
    hhi = yearly_topic.pow(2).sum(axis=1)

    hhi_x = [y2i(y) for y in hhi.index]
    paper_x = [y2i(y) for y in issue_paper["year"]]

    # break band 위치 (호수 좌표)
    BREAK_BANDS_ISSUE = [
        (14.5, 18.5, "15~18호"),
        (40.5, 44.5, "41~44호"),
    ]

    fig, (ax1, ax2) = plt.subplots(
        nrows=2,
        figsize=(10.8, 7.4),
        sharex=True,
        gridspec_kw={"height_ratios": [1.0, 1.15], "hspace": 0.10},
    )

    for ax in (ax1, ax2):
        for xstart, xend, _ in BREAK_BANDS_ISSUE:
            ax.axvspan(xstart, xend, color=JOURNAL_COLORS["band"], alpha=1.0, zorder=0)
    for xstart, xend, label in BREAK_BANDS_ISSUE:
        ax1.text(
            (xstart + xend) / 2 + 0.8,
            0.96,
            label,
            transform=ax1.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=14.8,
            fontweight=900,
            color=JOURNAL_COLORS["dark"],
        )

    # (A) HHI
    ax1.plot(hhi_x, hhi.values, color=JOURNAL_COLORS["ink"], linewidth=2.0)
    ax1.scatter(hhi_x, hhi.values, color=JOURNAL_COLORS["mid"], s=14, alpha=0.75, zorder=3)
    ax1.set_ylabel("")
    ax1.grid(axis="y")
    ax1.yaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=1))
    ax1.text(0.01, 0.90, "(A)", transform=ax1.transAxes, fontsize=14.8, fontweight=900, color=JOURNAL_COLORS["ink"])
    ax1.tick_params(axis="y", labelsize=12)

    # (B) 상위 1개 토픽 집중도(실선) + 상위 3개 다양성(점선)
    ax2.plot(
        paper_x,
        issue_paper["mean_top1_prob_ma3"],
        color=JOURNAL_COLORS["dark"],
        linewidth=2.0,
        linestyle="-",
        label="상위 1개 토픽 집중도",
    )
    ax2b = ax2.twinx()
    ax2b.plot(
        paper_x,
        issue_paper["mean_entropy_ma3"],
        color=JOURNAL_COLORS["dark"],
        linewidth=2.0,
        linestyle="--",
        label="상위 3개 토픽 다양성(엔트로피)",
    )
    ax2.set_ylabel("")
    ax2.yaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=1))
    ax2b.set_ylabel("")
    ax2b.set_yticks([])
    ax2.set_xlabel("")  # 연도 라벨 제거
    ax2.grid(axis="y")
    ax2.text(0.01, 0.90, "(B)", transform=ax2.transAxes, fontsize=14.8, fontweight=900, color=JOURNAL_COLORS["ink"])
    ax2.tick_params(axis="y", labelsize=12)

    # x축: 호수 눈금 1, 5, 10, 15, 20, ..., 55, 59
    all_issues = sorted(set(hhi_x) | set(paper_x))
    if not all_issues:
        return
    lo_i, hi_i = min(all_issues), max(all_issues)
    hi_int = int(round(hi_i))
    xticks = [1] + list(range(5, hi_int + 1, 5))
    if hi_int not in xticks:
        xticks.append(hi_int)
    xticks = sorted(set(xticks))
    ax2.set_xticks(xticks)
    ax2.set_xticklabels([str(t) for t in xticks], fontsize=14)
    ax2.set_xlim(lo_i - 1.0, hi_i + 1.0)

    # 레전드: (A)/(B) 라벨이 선 왼쪽에 오도록 [텍스트, 핸들] 쌍으로 한 줄 배치
    a_line = Line2D([0], [0], color=JOURNAL_COLORS["dark"], linewidth=2.0, linestyle="-")
    b1_line = Line2D([0], [0], color=JOURNAL_COLORS["dark"], linewidth=2.0, linestyle="-")
    b2_line = Line2D([0], [0], color=JOURNAL_COLORS["dark"], linewidth=2.0, linestyle="--")
    blank = Line2D([0], [0], color="none")  # 라벨만 표시 (선 없음)

    legend_handles = [blank, a_line, blank, b1_line, blank, b2_line]
    legend_labels = ["(A)", "호수별 토픽 집중도",
                     "(B)", "상위 1개 토픽 집중도",
                     "", "상위 3개 토픽 다양성"]
    fig.legend(
        legend_handles,
        legend_labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.04),
        ncol=6,
        columnspacing=0.6,
        handlelength=2.4,
        handletextpad=0.4,
        fontsize=12.2,
        frameon=False,
    )
    fig.subplots_adjust(bottom=0.13)

    # 두 폴더에 모두 저장: 기본 outdir + paper_figures_by_issue
    save_figure(fig, outdir, "figureB2_combined_structure_trends_issue")
    issue_outdir = outdir.parent / "paper_figures_by_issue"
    save_figure(fig, issue_outdir, "figureB2_combined_structure_trends_issue")


def save_figure(fig: plt.Figure, outdir: Path, stem: str) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    suffix = "_color" if COLOR_MODE else ""
    fig.savefig(outdir / f"{stem}{suffix}.png", bbox_inches="tight", pad_inches=0.20)
    fig.savefig(outdir / f"{stem}{suffix}.pdf", bbox_inches="tight", pad_inches=0.20)
    plt.close(fig)



def add_break_bands(ax: plt.Axes, show_labels: bool = False) -> None:
    for start, end, label in BREAK_BANDS:
        ax.axvspan(start - 0.5, end + 0.5, color=JOURNAL_COLORS["band"], alpha=1.0, zorder=0)
        if show_labels:
            ax.text(
                (start + end) / 2,
                0.96,
                label,
                transform=ax.get_xaxis_transform(),
                ha="center",
                va="top",
                fontsize=15.3,
                color=JOURNAL_COLORS["dark"],
            )



def plot_yearly_discontinuity(df_year_topic: pd.DataFrame, outdir: Path) -> None:
    df = df_year_topic[df_year_topic["issue_role"] == "ALL"].copy()
    yearly = (
        df.pivot_table(
            index="year",
            columns="topic",
            values="share_within_year_role",
            aggfunc="sum",
            fill_value=0,
        )
        .sort_index()
    )
    hhi = yearly.pow(2).sum(axis=1)

    # 그림 1에서는 기능 범주가 아니라, 본문에서 곧바로 읽을 수 있는 핵심 문제축만 제시한다.
    composite_yearly = pd.DataFrame(index=yearly.index)
    for label, topics in FIG1_COMPOSITES.items():
        existing = [topic for topic in topics if topic in yearly.columns]
        composite_yearly[label] = yearly[existing].sum(axis=1) if existing else 0.0

    fig, (ax1, ax2) = plt.subplots(
        nrows=2,
        figsize=(10.8, 7.2),
        sharex=True,
        gridspec_kw={"height_ratios": [1.0, 1.9], "hspace": 0.10},
    )

    add_break_bands(ax1, show_labels=True)
    add_break_bands(ax2, show_labels=False)

    ax1.plot(hhi.index, hhi.values, color=JOURNAL_COLORS["ink"], marker="o", linewidth=1.8)
    ax1.set_ylabel("HHI")
    ax1.set_title("그림 1. 연도별 집중도와 핵심 문제축의 변화", loc="left")
    ax1.grid(axis="y")
    ax1.text(0.01, 0.90, "(A)", transform=ax1.transAxes, fontsize=19.8, fontweight=900, color=JOURNAL_COLORS["ink"])

    composite_styles = {
        "영문학·언어·교육": {"color": JOURNAL_COLORS["ink"], "linestyle": "-", "marker": "o"},
        "문화·역사·대중 + 맑스·근대성·자본": {"color": JOURNAL_COLORS["dark"], "linestyle": "--", "marker": "s"},
        "영화·미디어·기억 + 동물·자연·인공": {"color": JOURNAL_COLORS["mid"], "linestyle": "-.", "marker": "D"},
        "대학·인문학·교육": {"color": JOURNAL_COLORS["light"], "linestyle": ":", "marker": "^"},
    }

    for label in FIG1_COMPOSITES.keys():
        style = composite_styles[label]
        ax2.plot(
            composite_yearly.index,
            composite_yearly[label],
            color=style["color"],
            linestyle=style["linestyle"],
            marker=style["marker"],
            linewidth=1.9,
            markersize=4.6,
            label=label,
        )

    ax2.set_ylabel("연도별 비중")
    ax2.set_xlabel("연도")
    ax2.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
    ax2.grid(axis="y")
    ax2.text(0.01, 0.92, "(B)", transform=ax2.transAxes, fontsize=19.8, fontweight=900, color=JOURNAL_COLORS["ink"])

    years = yearly.index.to_list()
    step = 2 if len(years) > 20 else 1
    ax2.set_xticks(years[::step])
    ax2.set_xlim(min(years) - 0.5, max(years) + 0.5)

    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, columnspacing=1.4, handlelength=2.8)

    save_figure(fig, outdir, "figure1_yearly_discontinuity")



def plot_topic_function_map(df_overall: pd.DataFrame, df_chunk_shape: pd.DataFrame, outdir: Path) -> None:
    df = df_overall.merge(
        df_chunk_shape[["topic", "mean_own_chunk_share", "first_last_same_rate"]],
        on="topic",
        how="left",
    ).copy()

    df["group"] = df["topic"].map(TOPIC_GROUPS).fillna("기타")
    df["size"] = np.interp(df["top123_count"], [df["top123_count"].min(), df["top123_count"].max()], [250, 2200])

    x_median = df["broker_ratio"].median()
    y_median = df["first_last_same_rate"].median()

    fig, ax = plt.subplots(figsize=(10.8, 7.4))

    # hierarchy 클러스터 색을 우선 적용 (없으면 기존 GROUP_COLORS 폴백)
    # 단, 그레이 모드에서는 모든 원을 동일한 옅은 회색으로 통일
    use_cluster = bool(OVERALL_CLUSTERS) and COLOR_MODE
    if not COLOR_MODE:
        ax.scatter(
            df["broker_ratio"],
            df["first_last_same_rate"],
            s=df["size"],
            alpha=0.92,
            edgecolor=JOURNAL_COLORS["ink"],
            linewidth=0.8,
            color="#d6d6d6",
            marker="o",
            zorder=3,
        )
    elif use_cluster:
        df["face_color"] = df["topic"].map(
            lambda t: cluster_color_for(t, OVERALL_CLUSTERS) or GROUP_COLORS.get(
                df.loc[df["topic"] == t, "group"].iloc[0], "#d0d0d0"
            )
        )
        ax.scatter(
            df["broker_ratio"],
            df["first_last_same_rate"],
            s=df["size"],
            alpha=0.92,
            edgecolor=JOURNAL_COLORS["ink"],
            linewidth=0.8,
            color=df["face_color"].tolist(),
            marker="o",
            zorder=3,
        )
        # 클러스터 범례
        cluster_ids_present = sorted(set(OVERALL_CLUSTERS.values()))
        legend_handles = [
            Line2D([0], [0], marker="o", color="w",
                   markerfacecolor=CLUSTER_COLORS[(cid - 1) % len(CLUSTER_COLORS)],
                   markeredgecolor=JOURNAL_COLORS["ink"], markersize=11,
                   label=f"군집 {cid}")
            for cid in cluster_ids_present
        ]
        ax.legend(handles=legend_handles, loc="upper left",
                  bbox_to_anchor=(1.02, 1.0), frameon=True, fontsize=12,
                  borderaxespad=0.0)
    else:
        for group, sub in df.groupby("group", sort=False):
            ax.scatter(
                sub["broker_ratio"],
                sub["first_last_same_rate"],
                s=sub["size"],
                alpha=0.92,
                edgecolor=JOURNAL_COLORS["ink"],
                linewidth=0.8,
                color=GROUP_COLORS.get(group, "#d0d0d0"),
                marker=GROUP_MARKERS.get(group, "o"),
                label=group,
                zorder=3,
            )


    # ── 라벨 배치: 원에 바짝 붙여 방향별 수동 지정, 선 연결 없음 ────────────
    x_vals_arr = df["broker_ratio"].astype(float).values
    y_vals_arr = df["first_last_same_rate"].astype(float).values
    xd_range = float(x_vals_arr.max()) - float(x_vals_arr.min()) + 1e-9
    yd_range = float(y_vals_arr.max()) - float(y_vals_arr.min()) + 1e-9

    cx_data = {row["topic"]: float(row["broker_ratio"]) for _, row in df.iterrows()}
    cy_data = {row["topic"]: float(row["first_last_same_rate"]) for _, row in df.iterrows()}
    sizes_f2 = {row["topic"]: float(row["size"]) for _, row in df.iterrows()}
    size_min_f2 = float(df["size"].min())
    size_max_f2 = float(df["size"].max())

    # 오프셋 단위 (data 좌표 기준, 원에 바짝 붙도록 작게)
    SX = xd_range * 0.065   # 좌/우
    SY = yd_range * 0.048   # 위/아래

    # (dx, dy, ha, va)  — MANUAL 지정 없는 토픽은 원 바로 위 기본 배치
    MANUAL: dict[str, tuple[float, float, str, str]] = {
        # "대학·인문학·교육" → MANUAL 제거 → 기본(위) 배치로 전환
        "동물·자연·인공":       ( 0.0,          -SY,         "center", "top"),    # 교환: 아래
        "영미시·시학·낭만주의": ( SX,             0.0,         "left",   "center"),
        "영화·미디어·기억":     ( 0.0,          -SY,         "center", "top"),
        "페미니즘·젠더·사회":   ( 0.0,            SY,          "center", "bottom"),  # 교환: 위
        "로맨스·가정·서사":     (-SX * 0.3,      0.0,         "right",  "center"),
        "주체·정동·철학":       (-SX * 0.5,      SY,          "center", "bottom"),
        "맑스·근대성·자본":     ( 0.0,          -SY * 1.5,   "center", "top"),
        "영문학·언어·교육":     ( SX,             0.0,         "left",   "center"),
        "제국·무역·탈식민":     ( 0.0,          -SY,         "center", "top"),    # 아래로
        "인종·정체성·세계화":   ( 0.0,          -SY,         "center", "top"),    # 교환: 아래
        "문화·역사·대중":       ( 0.0,          -SY,         "center", "top"),    # 아래로
    }

    # 14개 토픽 전체 회색 선 연결
    ARROW_STYLE = dict(arrowstyle="-", color="#999999", lw=0.7, shrinkA=2, shrinkB=5)

    for _, row in df.iterrows():
        t = row["topic"]
        xp = cx_data[t]
        yp = cy_data[t]
        size_norm = (sizes_f2[t] - size_min_f2) / (size_max_f2 - size_min_f2 + 1e-9)
        above_off = yd_range * (0.038 + 0.014 * size_norm)

        if t in MANUAL:
            dx, dy, ha, va = MANUAL[t]
            lx, ly = xp + dx, yp + dy
        else:
            lx, ly = xp, yp + above_off
            ha, va = "center", "bottom"

        label_text = f"{t} ({yp*100:.1f}%)"
        ax.annotate(
            label_text,
            (xp, yp),
            xytext=(lx, ly),
            textcoords="data",
            ha=ha,
            va=va,
            fontsize=14.5,
            fontweight=900,
            linespacing=1.00,
            arrowprops=ARROW_STYLE,
            bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.82),
            zorder=4,
        )


    ax.set_xlabel("매개성", fontsize=15)
    ax.set_ylabel("주도성", fontsize=15)
    ax.tick_params(axis="both", labelsize=9.0)
    ax.grid(zorder=0)
    ax.margins(x=0.08, y=0.10)

    save_figure(fig, outdir, "figure2_topic_function_map")


# --- Period topic co-occurrence network (3-panel) ---
def plot_period_cooccurrence_network(
    df_edges: pd.DataFrame,
    df_overall: pd.DataFrame,
    df_chunk_shape: pd.DataFrame,
    outdir: Path,
) -> None:
    required_edges = {"period", "top1_label", "top2_label", "count", "issue_role"}
    required_overall = {"topic", "top123_count", "broker_ratio"}
    required_shape = {"topic", "first_last_same_rate"}
    if not required_edges.issubset(df_edges.columns):
        return
    if not required_overall.issubset(df_overall.columns) or not required_shape.issubset(df_chunk_shape.columns):
        return

    edges = df_edges[df_edges["issue_role"] == "ALL"].copy()
    if edges.empty:
        return

    node_df = df_overall[["topic", "top123_count", "broker_ratio"]].merge(
        df_chunk_shape[["topic", "first_last_same_rate"]],
        on="topic",
        how="left",
    )
    node_df["group"] = node_df["topic"].map(TOPIC_GROUPS).fillna("기타")
    node_df["size"] = np.interp(
        node_df["top123_count"],
        [node_df["top123_count"].min(), node_df["top123_count"].max()],
        [180, 1200],
    )

    # figure 2의 기능 지도 좌표를 네트워크 배치에 그대로 활용해 비교 가능성을 높인다.
    x_vals = node_df["broker_ratio"].astype(float)
    y_vals = node_df["first_last_same_rate"].astype(float)
    x_min, x_max = float(x_vals.min()), float(x_vals.max())
    y_min, y_max = float(y_vals.min()), float(y_vals.max())
    node_df["x"] = 0.08 + 0.84 * ((x_vals - x_min) / (x_max - x_min + 1e-9))
    node_df["y"] = 0.08 + 0.84 * ((y_vals - y_min) / (y_max - y_min + 1e-9))
    pos = {row["topic"]: (float(row["x"]), float(row["y"])) for _, row in node_df.iterrows()}
    node_lookup = node_df.set_index("topic")

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.8), sharex=True, sharey=True)
    if not isinstance(axes, np.ndarray):
        axes = np.array([axes])

    for ax, period in zip(axes, PERIOD_ORDER):
        sub = edges[edges["period"] == period].copy()
        if sub.empty:
            ax.axis("off")
            continue

        # 방향성을 제거해 공존 구조를 undirected pair로 집계한다.
        sub["pair"] = sub.apply(lambda r: tuple(sorted([r["top1_label"], r["top2_label"]])), axis=1)
        pair_df = sub.groupby("pair", as_index=False)["count"].sum()
        pair_df[["source", "target"]] = pd.DataFrame(pair_df["pair"].tolist(), index=pair_df.index)
        pair_df = pair_df.drop(columns=["pair"]).sort_values("count", ascending=False)
        pair_df = pair_df[pair_df["count"] >= max(3, pair_df["count"].quantile(0.45))].copy()
        if pair_df.empty:
            pair_df = sub.groupby(["top1_label", "top2_label"], as_index=False)["count"].sum().sort_values("count", ascending=False).head(12)
            pair_df = pair_df.rename(columns={"top1_label": "source", "top2_label": "target"})

        max_count = float(pair_df["count"].max()) if not pair_df.empty else 1.0
        for _, row in pair_df.iterrows():
            s = row["source"]
            t = row["target"]
            if s not in pos or t not in pos:
                continue
            xs, ys = pos[s]
            xt, yt = pos[t]
            width = 0.6 + 3.4 * (float(row["count"]) / (max_count + 1e-9))
            ax.plot(
                [xs, xt],
                [ys, yt],
                color=JOURNAL_COLORS["mid"],
                linewidth=width,
                alpha=0.38,
                solid_capstyle="round",
                zorder=1,
            )

        _node_sizes_map = {row["topic"]: float(row["size"]) for _, row in node_df.iterrows()}
        _label_start = {t: (float(x), float(y) + 0.040) for t, (x, y) in pos.items()}
        _label_layout = _resolve_label_positions(
            _label_start, _node_sizes_map, fontsize=12.0, iterations=500
        )

        for _, row in node_df.iterrows():
            topic = row["topic"]
            x, y = pos[topic]
            group = row["group"]
            face = GROUP_COLORS.get(group, "#d0d0d0")
            ax.scatter(
                [x],
                [y],
                s=float(row["size"]),
                color=face,
                edgecolor=JOURNAL_COLORS["ink"],
                linewidth=0.8,
                alpha=0.96,
                zorder=3,
            )
            lx, ly, ha = _label_layout.get(topic, (x, y + 0.040, "center"))
            ax.text(
                lx,
                ly,
                topic,
                ha=ha,
                va="bottom",
                fontsize=14.8,
                color=JOURNAL_COLORS["ink"],
                fontweight=900,
                bbox=dict(boxstyle="round,pad=0.10", facecolor="white", edgecolor="none", alpha=0.72),
                zorder=4,
            )

        ax.set_title(period, fontsize=21.6, fontweight=900)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)

    fig.subplots_adjust(wspace=0.06)
    save_figure(fig, outdir, "figure5_period_topic_cooccurrence_network")


def plot_yearly_topic_stack_area(df_year_topic: pd.DataFrame, df_overall: pd.DataFrame, outdir: Path) -> None:
    required_year = {"year", "topic", "share_within_year_role", "issue_role"}
    required_overall = {"topic", "top123_count"}
    if not required_year.issubset(df_year_topic.columns) or not required_overall.issubset(df_overall.columns):
        return

    df = df_year_topic[df_year_topic["issue_role"] == "ALL"].copy()
    if df.empty:
        return

    order_df = df_overall[["topic", "top123_count"]].sort_values("top123_count", ascending=False)
    topic_order = order_df["topic"].tolist()
    yearly = (
        df.pivot_table(
            index="year",
            columns="topic",
            values="share_within_year_role",
            aggfunc="sum",
            fill_value=0,
        )
        .reindex(columns=topic_order, fill_value=0)
        .sort_index()
    )

    years = yearly.index.to_numpy(dtype=float)
    values = [yearly[col].to_numpy(dtype=float) for col in topic_order]

    color_map = {
        "영문학·언어·교육": "#222222",
        "문화·역사·대중": "#4f4f4f",
        "맑스·근대성·자본": "#6b6b6b",
        "영화·미디어·기억": "#888888",
        "동물·자연·인공": "#a2a2a2",
        "인종·정체성·세계화": "#b5b5b5",
        "페미니즘·젠더·사회": "#c6c6c6",
        "주체·정동·철학": "#d3d3d3",
        "대학·인문학·교육": "#9a9a9a",
    }
    fallback_palette = [
        "#222222", "#3a3a3a", "#525252", "#6a6a6a", "#828282", "#9a9a9a", "#b2b2b2",
        "#cacaca", "#dedede", "#6f6f6f", "#8f8f8f", "#afafaf", "#cfcfcf", "#e6e6e6",
    ]
    colors = []
    for idx, topic in enumerate(topic_order):
        colors.append(color_map.get(topic, fallback_palette[idx % len(fallback_palette)]))

    fig, ax = plt.subplots(figsize=(12.4, 6.8))
    polys = ax.stackplot(years, values, colors=colors, alpha=0.96, linewidth=0.25)
    for poly in polys:
        poly.set_edgecolor("white")
        poly.set_linewidth(0.25)

    for year, label in [(2003.5, "2003 분기"), (2016.5, "2017 전환")]:
        ax.axvline(year, color=JOURNAL_COLORS["ink"], linewidth=1.0, linestyle="--", alpha=0.9)
        ax.text(
            year + 0.08,
            0.985,
            label,
            transform=ax.get_xaxis_transform(),
            ha="left",
            va="top",
            fontsize=15.8,
            color=JOURNAL_COLORS["ink"],
            fontweight=900,
        )

    ax.set_xlim(years.min(), max(years.max(), 2025))
    xticks = list(range(int(years.min()), int(max(years.max(), 2025)) + 1, 2))
    if 2025 not in xticks:
        xticks.append(2025)
    ax.set_xticks(sorted(set(xticks)))
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("연도")
    ax.set_ylabel("연도별 토픽 점유율")
    ax.grid(axis="y")

    legend_handles = [
        Patch(facecolor=colors[i], edgecolor="none", label=topic_order[i])
        for i in range(len(topic_order))
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.02),
        ncol=4,
        fontsize=15.5,
        columnspacing=1.2,
        handlelength=1.8,
    )

    save_figure(fig, outdir, "figure6_yearly_topic_stack_area")


# --- Supporting Figure: Within-paper topic placement profile ---
def plot_chunk_position_profile(df_chunk_shape: pd.DataFrame, outdir: Path) -> None:
    df = df_chunk_shape.copy()
    required = {
        "topic",
        "n_papers",
        "mean_own_chunk_share",
        "first_same_rate",
        "middle_same_rate",
        "last_same_rate",
        "first_last_same_rate",
    }
    if not required.issubset(df.columns):
        return

    cols = ["first_same_rate", "middle_same_rate", "last_same_rate", "first_last_same_rate", "mean_own_chunk_share"]
    label_map = {
        "first_same_rate": "서두",
        "middle_same_rate": "중간",
        "last_same_rate": "결미",
        "first_last_same_rate": "서두·결미 동시",
        "mean_own_chunk_share": "내부 점유",
    }

    df = df.sort_values(["first_last_same_rate", "mean_own_chunk_share"], ascending=[False, False]).reset_index(drop=True)
    matrix = df[cols].copy()
    matrix.columns = [label_map[c] for c in cols]

    fig, ax = plt.subplots(figsize=(9.6, 7.8))
    im = ax.imshow(matrix.values, aspect="auto", cmap="Greys", vmin=0, vmax=1)

    ax.set_yticks(np.arange(len(df)))
    ax.set_yticklabels(df["topic"], fontsize=16.2)
    ax.set_xticks(np.arange(len(matrix.columns)))
    ax.set_xticklabels(matrix.columns, fontsize=18)

    ax.set_xticks(np.arange(-0.5, len(matrix.columns), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(df), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.0)
    ax.tick_params(which="minor", bottom=False, left=False)

    for i in range(len(df)):
        for j in range(len(matrix.columns)):
            value = float(matrix.iloc[i, j])
            ax.text(
                j,
                i,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=14.4,
                color="white" if value >= 0.58 else JOURNAL_COLORS["ink"],
            )

    # 표본 수를 오른쪽에 보조 정보로 추가
    for i, n in enumerate(df["n_papers"]):
        ax.text(
            len(matrix.columns) - 0.05,
            i,
            f"  n={int(n)}",
            ha="left",
            va="center",
            fontsize=14.4,
            color=JOURNAL_COLORS["dark"],
            clip_on=False,
        )

    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.03)
    cbar.ax.set_ylabel("비율", rotation=90, fontsize=18)
    cbar.ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))

    ax.set_title("그림 2a. 토픽별 논문 내부 배치 프로파일", loc="left")
    ax.set_xlabel("논문 내부 위치 및 점유 지표")
    ax.set_ylabel("토픽")

    save_figure(fig, outdir, "figure2a_chunk_position_profile")



def plot_period_role_heatmap(
    df_role_topic: pd.DataFrame,
    df_focus_role: pd.DataFrame,
    topic_order: list[str],
    outdir: Path,
) -> None:
    role_df = df_role_topic.copy()

    # 히트맵용 역할은 특집/기획·쟁점/동향/기타로 재구성한다.
    main_df = role_df[role_df["issue_role"].isin(HEATMAP_ROLE_ORDER)].copy()
    other_df = role_df[~role_df["issue_role"].isin(HEATMAP_ROLE_ORDER)].copy()
    if not other_df.empty:
        other_df = (
            other_df.groupby(["period", "topic"], as_index=False)["share_within_role_period"]
            .sum()
            .assign(issue_role="OTHER")
        )
    else:
        other_df = pd.DataFrame(columns=["period", "topic", "share_within_role_period", "issue_role"])

    role_df = pd.concat([main_df, other_df], ignore_index=True)
    heatmap_roles = ["SPECIAL", "THEMATIC", "TREND", "OTHER"]
    vmax = float(role_df["share_within_role_period"].max()) if not role_df.empty else 0.0

    fig = plt.figure(figsize=(15.6, 10.8))
    fig.subplots_adjust(left=0.24, right=0.92, bottom=0.08, top=0.92)
    gs = GridSpec(2, 3, height_ratios=[1.0, 9.0], hspace=0.10, wspace=0.14, figure=fig)

    heat_axes = []
    last_im = None

    for i, period in enumerate(PERIOD_ORDER):
        ax_bar = fig.add_subplot(gs[0, i])
        ax_heat = fig.add_subplot(gs[1, i])
        heat_axes.append(ax_heat)

        # 보조 그래프: period 내 꼭지 구성비 (특집/기획·쟁점/동향/기타)
        role_sub = df_focus_role[df_focus_role["period"] == period].set_index("issue_role")
        shares = {
            role: float(role_sub.loc[role, "share_within_period"]) if role in role_sub.index else 0.0
            for role in ROLE_ORDER
        }
        comp = {
            "SPECIAL": shares["SPECIAL"],
            "THEMATIC": shares["THEMATIC"],
            "TREND": shares["TREND"],
            "OTHER": max(0.0, 1.0 - shares["SPECIAL"] - shares["THEMATIC"] - shares["TREND"]),
        }

        left = 0.0
        for role in ["SPECIAL", "THEMATIC", "TREND", "OTHER"]:
            share = comp[role]
            ax_bar.barh(
                [0],
                [share],
                left=left,
                color=ROLE_COLORS[role],
                edgecolor=JOURNAL_COLORS["ink"],
                linewidth=0.5,
                height=0.70,
            )
            ax_bar.text(
                left + share / 2 if share > 0 else left + 0.005,
                0,
                f"{ROLE_KO[role]}\n{share*100:.1f}%",
                ha="center" if share > 0.04 else "left",
                va="center",
                fontsize=14.9,
                color="white" if role in {"SPECIAL", "THEMATIC"} and share > 0.04 else JOURNAL_COLORS["ink"],
                fontweight=900,
            )
            left += share

        ax_bar.set_xlim(0, 1)
        ax_bar.set_xticks([])
        ax_bar.set_yticks([])
        ax_bar.set_title(period, fontsize=23.4, fontweight=900)
        for spine in ax_bar.spines.values():
            spine.set_visible(False)
        if i == 0:
            ax_bar.set_ylabel("꼭지 구성", rotation=0, labelpad=30, va="center")

        # 본 그림: period x role heatmap (특집/기획·쟁점/동향/기타)
        sub = role_df[role_df["period"] == period]
        matrix = sub.pivot_table(
            index="topic",
            columns="issue_role",
            values="share_within_role_period",
            aggfunc="sum",
            fill_value=0,
        )
        matrix = matrix.reindex(index=topic_order, columns=heatmap_roles, fill_value=0)

        last_im = ax_heat.imshow(matrix.values, aspect="auto", cmap="Greys", vmin=0, vmax=vmax)
        ax_heat.set_xticks(np.arange(len(heatmap_roles)))
        ax_heat.set_xticklabels([ROLE_KO[r] for r in heatmap_roles], fontsize=18)
        ax_heat.set_yticks(np.arange(len(topic_order)))
        if i == 0:
            ax_heat.set_yticklabels(topic_order, fontsize=16.2)
            ax_heat.tick_params(axis="y", labelleft=True)
            ax_heat.set_ylabel("토픽")
        else:
            ax_heat.set_yticklabels([])
            ax_heat.tick_params(axis="y", labelleft=False)

        ax_heat.set_xticks(np.arange(-0.5, len(heatmap_roles), 1), minor=True)
        ax_heat.set_yticks(np.arange(-0.5, len(topic_order), 1), minor=True)
        ax_heat.grid(which="minor", color="white", linewidth=1.1)
        ax_heat.tick_params(which="minor", bottom=False, left=False)

        # 모든 셀에 수치 표기
        for r in range(matrix.shape[0]):
            for c in range(matrix.shape[1]):
                value = float(matrix.iloc[r, c])
                ax_heat.text(
                    c,
                    r,
                    f"{value*100:.1f}%",
                    ha="center",
                    va="center",
                    fontsize=13.1,
                    color="white" if value >= max(vmax * 0.55, 0.10) else JOURNAL_COLORS["ink"],
                    fontweight=900,
                )

    cbar = fig.colorbar(last_im, ax=heat_axes, fraction=0.018, pad=0.02)
    cbar.ax.set_ylabel("꼭지 내부 토픽 비중", rotation=90, fontsize=18)
    cbar.ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0, decimals=1))

    patches = [
        Patch(facecolor=ROLE_COLORS[r], edgecolor=JOURNAL_COLORS["ink"], label=ROLE_KO[r])
        for r in ["SPECIAL", "THEMATIC", "TREND", "OTHER"]
    ]
    fig.legend(handles=patches, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.02))

    save_figure(fig, outdir, "figure3_period_role_heatmap")


# --- Period heatmap + network pairs (NEW) ---
def _build_period_network_graph(
    period_edges: pd.DataFrame,
    node_df: pd.DataFrame,
    min_quantile: float = 0.45,
    min_count_floor: int = 3,
    fallback_top_n: int = 12,
) -> nx.Graph:
    graph = nx.Graph()

    for _, row in node_df.iterrows():
        graph.add_node(
            row["topic"],
            size=float(row["size"]),
            chunk_count=float(row.get("period_chunk_count", np.nan)),
            group=row["group"],
            broker_ratio=float(row["broker_ratio"]),
            first_last_same_rate=float(row["first_last_same_rate"]),
        )

    if period_edges.empty:
        return graph

    edge_df = period_edges.copy()
    edge_df["pair"] = edge_df.apply(lambda r: tuple(sorted([r["top1_label"], r["top2_label"]])), axis=1)
    edge_df = edge_df.groupby("pair", as_index=False)["count"].sum()
    edge_df[["source", "target"]] = pd.DataFrame(edge_df["pair"].tolist(), index=edge_df.index)
    edge_df = edge_df.drop(columns=["pair"]).sort_values("count", ascending=False)

    threshold = max(min_count_floor, float(edge_df["count"].quantile(min_quantile))) if not edge_df.empty else min_count_floor
    filtered = edge_df[edge_df["count"] >= threshold].copy()
    if filtered.empty:
        filtered = edge_df.head(fallback_top_n).copy()

    for _, row in filtered.iterrows():
        source = row["source"]
        target = row["target"]
        if source not in graph.nodes or target not in graph.nodes or source == target:
            continue
        graph.add_edge(source, target, weight=float(row["count"]))

    return graph


# --- Helper: spread connected positions for network layout ---
def _spread_connected_positions(
    graph: nx.Graph,
    base_pos: dict[str, np.ndarray],
    node_sizes: dict[str, float],
    min_gap: float = 0.110,
    anchor_strength: float = 0.010,
    iterations: int = 320,
) -> dict[str, tuple[float, float]]:
    if graph.number_of_nodes() == 0:
        return {}

    pos = {
        n: np.array(base_pos[n], dtype=float).copy()
        for n in graph.nodes()
        if n in base_pos
    }
    if not pos:
        return {}

    nodes = list(pos.keys())
    weighted_degree = {
        n: float(sum(float(graph[n][nbr].get("weight", 1.0)) for nbr in graph.neighbors(n)))
        for n in nodes
    }
    degree_vals = np.array(list(weighted_degree.values()), dtype=float)
    d_min = float(degree_vals.min()) if len(degree_vals) else 0.0
    d_max = float(degree_vals.max()) if len(degree_vals) else 1.0

    center = np.array([0.50, 0.52], dtype=float)
    target_radius = {}
    for n in nodes:
        centrality_norm = (weighted_degree[n] - d_min) / (d_max - d_min + 1e-9)
        # ForceAtlas류처럼 중심성이 높은 노드는 중앙, 낮은 노드는 바깥으로 보낸다.
        target_radius[n] = 0.08 + 0.36 * (1.0 - centrality_norm)

    for _ in range(iterations):
        disp = {n: np.zeros(2, dtype=float) for n in nodes}

        for i, ni in enumerate(nodes):
            for nj in nodes[i + 1 :]:
                delta = pos[ni] - pos[nj]
                dist = float(np.hypot(delta[0], delta[1])) + 1e-9
                size_i = float(node_sizes.get(ni, 300.0))
                size_j = float(node_sizes.get(nj, 300.0))
                radius_scale = 0.000016
                target = (min_gap + 0.010) + radius_scale * (np.sqrt(size_i) + np.sqrt(size_j))
                direction = delta / dist if dist > 1e-8 else np.array([1.0, 0.0])

                if dist < target:
                    force = (target - dist) * 0.68
                else:
                    force = 0.0014 / (dist * dist)
                disp[ni] += direction * force
                disp[nj] -= direction * force

        for u, v in graph.edges():
            if u not in pos or v not in pos:
                continue
            delta = pos[v] - pos[u]
            dist = float(np.hypot(delta[0], delta[1])) + 1e-9
            direction = delta / dist
            weight = float(graph[u][v].get("weight", 1.0))
            weight_norm = weight / (weight + 3.0)
            desired = 0.11 + 0.18 * (1.0 - weight_norm)
            spring_force = (dist - desired) * (0.018 + 0.050 * weight_norm)
            disp[u] += direction * spring_force
            disp[v] -= direction * spring_force

        for n in nodes:
            vec = pos[n] - center
            dist = float(np.hypot(vec[0], vec[1])) + 1e-9
            direction = vec / dist if dist > 1e-8 else np.array([1.0, 0.0])
            radial_error = target_radius[n] - dist
            disp[n] += direction * radial_error * 0.24

            anchor = np.array(base_pos[n], dtype=float)
            disp[n] += (anchor - pos[n]) * anchor_strength

        for n in nodes:
            pos[n] = np.clip(pos[n] + disp[n], [0.09, 0.09], [0.91, 0.91])

    return {n: (float(xy[0]), float(xy[1])) for n, xy in pos.items()}


def _infer_period_topic_chunk_counts(
    period_edges: pd.DataFrame,
    period_role: pd.DataFrame,
    period: str,
) -> pd.DataFrame:
    rows: list[dict[str, float | str]] = []

    # 1순위: 시기-토픽별 chunk/논문 수 계열 컬럼이 있으면 그것을 직접 사용한다.
    direct_count_candidates = [
        "chunk_count",
        "n_chunks",
        "count",
        "paper_count",
        "n_papers",
        "top123_count",
    ]
    direct_topic_keys = ["topic", "top1_label", "label"]
    if not period_role.empty:
        topic_key = next((c for c in direct_topic_keys if c in period_role.columns), None)
        count_key = next((c for c in direct_count_candidates if c in period_role.columns), None)
        if topic_key is not None and count_key is not None:
            direct = (
                period_role[[topic_key, count_key]]
                .dropna(subset=[topic_key])
                .groupby(topic_key, as_index=False)[count_key]
                .sum()
                .rename(columns={topic_key: "topic", count_key: "period_chunk_count"})
            )
            if not direct.empty:
                return direct

    # 2순위: edge 데이터에서 top1/top2에 등장한 횟수를 가중합으로 근사한다.
    if period_edges.empty:
        return pd.DataFrame(columns=["topic", "period_chunk_count"])

    top1 = (
        period_edges.groupby("top1_label", as_index=False)["count"]
        .sum()
        .rename(columns={"top1_label": "topic", "count": "top1_count"})
    )
    top2 = (
        period_edges.groupby("top2_label", as_index=False)["count"]
        .sum()
        .rename(columns={"top2_label": "topic", "count": "top2_count"})
    )
    merged = top1.merge(top2, on="topic", how="outer").fillna(0)

    # top1 출현을 더 강하게, top2 출현을 보조적으로 반영한다.
    merged["period_chunk_count"] = merged["top1_count"] + 0.55 * merged["top2_count"]
    merged = merged[["topic", "period_chunk_count"]].sort_values("period_chunk_count", ascending=False)
    return merged


def _resolve_label_positions(
    pos: dict[str, tuple[float, float]],
    node_sizes: dict[str, float],
    fig_width_in: float = 14.8,
    fig_height_in: float = 8.8,
    fontsize: float = 13.0,
    iterations: int = 420,
) -> dict[str, tuple[float, float, str]]:
    """라벨을 노드 바로 위(또는 아래)로 약간 띄운 뒤,
    라벨끼리, 그리고 다른 노드와도 겹치지 않도록 반복적으로 분리한다.
    글자 길이를 고려한 가변 폭과 노드 반지름 기반 회피력을 함께 사용한다."""
    if not pos:
        return {}

    nodes = list(pos.keys())

    # 노드 반지름(데이터 좌표) 추정: matplotlib s(area) → diameter in points → axes-fraction
    # 네트워크 ax는 폭/높이 비율이 다르므로 x/y 각각 따로 환산한다.
    # (ax_net 영역의 폭/높이를 fig 비율로 추정한 근사값)
    ax_w_in = fig_width_in * 0.55  # ax_net 비율(GridSpec width_ratios)에 맞춘 근사
    ax_h_in = fig_height_in * 0.93
    px_per_in = 72.0

    def _node_radius_xy(s: float) -> tuple[float, float]:
        # s = pi * r^2 (in points^2). 0~1 axes 좌표로 환산.
        diameter_pt = 2.0 * math.sqrt(max(float(s), 1.0) / math.pi)
        rx = (diameter_pt / 2.0) / (ax_w_in * px_per_in)
        ry = (diameter_pt / 2.0) / (ax_h_in * px_per_in)
        return rx, ry

    # 글자 폭/높이 추정 (axes 좌표). 한글 한 글자 ≈ fontsize pt.
    char_w_pt = fontsize * 1.02
    line_h_pt = fontsize * 1.20

    def _label_size(name: str) -> tuple[float, float]:
        n_chars = max(1, len(str(name)))
        w = (n_chars * char_w_pt) / (ax_w_in * px_per_in)
        h = line_h_pt / (ax_h_in * px_per_in)
        return w, h

    label_w = {n: _label_size(n)[0] for n in nodes}
    label_h = {n: _label_size(n)[1] for n in nodes}
    node_rxy = {n: _node_radius_xy(node_sizes.get(n, 320.0)) for n in nodes}

    # 초기 위치: 노드 바로 위(노드 반지름만큼 띄우고, 라벨 절반 높이만큼 더 띄움)
    label_xy: dict[str, np.ndarray] = {}
    for n, (x, y) in pos.items():
        rx, ry = node_rxy[n]
        offset = ry + label_h[n] * 0.6 + 0.006
        label_xy[n] = np.array([float(x), float(y) + offset], dtype=float)

    # 안전 여백
    pad_x = 0.006
    pad_y = 0.004

    for _ in range(iterations):
        disp = {n: np.zeros(2, dtype=float) for n in nodes}

        # 라벨 ↔ 라벨 회피 (가변 폭)
        for i, ni in enumerate(nodes):
            for nj in nodes[i + 1:]:
                dx = float(label_xy[ni][0] - label_xy[nj][0])
                dy = float(label_xy[ni][1] - label_xy[nj][1])
                min_dx = (label_w[ni] + label_w[nj]) * 0.5 + pad_x
                min_dy = (label_h[ni] + label_h[nj]) * 0.5 + pad_y
                ox = min_dx - abs(dx)
                oy = min_dy - abs(dy)
                if ox > 0 and oy > 0:
                    # 작은 축 우선으로 분리 (라벨은 가로가 길어 보통 y로 분리하는 게 효율적)
                    if ox < oy:
                        sign_x = 1.0 if dx >= 0 else -1.0
                        disp[ni][0] += sign_x * ox * 0.55
                        disp[nj][0] -= sign_x * ox * 0.55
                    else:
                        sign_y = 1.0 if dy >= 0 else -1.0
                        disp[ni][1] += sign_y * oy * 0.55
                        disp[nj][1] -= sign_y * oy * 0.55

        # 라벨 ↔ 다른 노드(원) 회피
        for ni in nodes:
            for nj in nodes:
                if ni == nj:
                    continue
                nx_, ny_ = pos[nj]
                rx, ry = node_rxy[nj]
                dx = float(label_xy[ni][0] - nx_)
                dy = float(label_xy[ni][1] - ny_)
                min_dx = rx + label_w[ni] * 0.5 + pad_x
                min_dy = ry + label_h[ni] * 0.5 + pad_y
                ox = min_dx - abs(dx)
                oy = min_dy - abs(dy)
                if ox > 0 and oy > 0:
                    if ox < oy:
                        sign_x = 1.0 if dx >= 0 else -1.0
                        disp[ni][0] += sign_x * ox * 0.7
                    else:
                        sign_y = 1.0 if dy >= 0 else -1.0
                        disp[ni][1] += sign_y * oy * 0.7

        # 자기 노드로의 약한 앵커: 노드 위쪽 위치에 머무르도록
        for n in nodes:
            cx, cy = pos[n]
            rx, ry = node_rxy[n]
            anchor = np.array([cx, cy + ry + label_h[n] * 0.6 + 0.006], dtype=float)
            disp[n] += (anchor - label_xy[n]) * 0.012

        for n in nodes:
            label_xy[n] = label_xy[n] + disp[n]
            label_xy[n][0] = float(np.clip(label_xy[n][0], 0.04 + label_w[n] * 0.5, 0.96 - label_w[n] * 0.5))
            label_xy[n][1] = float(np.clip(label_xy[n][1], 0.04 + label_h[n] * 0.5, 1.00 - label_h[n] * 0.5))

    return {n: (float(label_xy[n][0]), float(label_xy[n][1]), "center") for n in nodes}

    return {n: (float(label_xy[n][0]), float(label_xy[n][1]), "center") for n in nodes}


def plot_period_heatmap_network_pairs(
    df_role_topic: pd.DataFrame,
    df_focus_role: pd.DataFrame,
    df_edges: pd.DataFrame,
    df_overall: pd.DataFrame,
    df_chunk_shape: pd.DataFrame,
    topic_order: list[str],
    outdir: Path,
    value_mode: str = "share",
    stem_prefix: str = "figure3_period_heatmap_network",
    df_paper_master: pd.DataFrame | None = None,
) -> None:
    """value_mode='share': 기존 비율(%) 기반, 'count': 논문 수(명) 기반."""
    is_count = (value_mode == "count")
    value_col = "paper_count" if is_count else "share_within_role_period"
    focus_col = "paper_count" if is_count else "share_within_period"
    required_edges = {"period", "top1_label", "top2_label", "count", "issue_role"}
    required_overall = {"topic", "top123_count", "broker_ratio"}
    required_shape = {"topic", "first_last_same_rate"}
    required_role = {"period", "topic", "issue_role", value_col}
    required_focus = {"period", "issue_role", focus_col}

    if not required_edges.issubset(df_edges.columns):
        return
    if not required_overall.issubset(df_overall.columns) or not required_shape.issubset(df_chunk_shape.columns):
        return
    if not required_role.issubset(df_role_topic.columns) or not required_focus.issubset(df_focus_role.columns):
        return

    role_df = df_role_topic.copy()
    # count 모드: role_topic 시트에 SPECIAL/THEMATIC/TREND/REVIEW만 있으므로
    # paper_master에서 top1_label 기준으로 나머지 role(OTHER)을 직접 집계해 주입한다.
    if is_count and df_paper_master is not None and "top1_label" in df_paper_master.columns:
        pm = df_paper_master.copy()
        pm = pm[pm["period"].notna() & pm["top1_label"].notna()]
        existing_roles = set(role_df["issue_role"].unique())
        other_pm = pm[~pm["issue_role"].isin(existing_roles)]
        if not other_pm.empty:
            other_inject = (
                other_pm.groupby(["period", "top1_label"], as_index=False)
                .size()
                .rename(columns={"top1_label": "topic", "size": "paper_count"})
                .assign(issue_role="OTHER_PM")
            )
            role_df = pd.concat([role_df, other_inject], ignore_index=True)

    main_df = role_df[role_df["issue_role"].isin(HEATMAP_ROLE_ORDER)].copy()
    other_df = role_df[~role_df["issue_role"].isin(HEATMAP_ROLE_ORDER)].copy()
    if not other_df.empty:
        other_df = (
            other_df.groupby(["period", "topic"], as_index=False)[value_col]
            .sum()
            .assign(issue_role="OTHER")
        )
    else:
        other_df = pd.DataFrame(columns=["period", "topic", value_col, "issue_role"])

    role_df = pd.concat([main_df, other_df], ignore_index=True)
    heatmap_roles = ["SPECIAL", "THEMATIC", "TREND", "OTHER"]
    vmax = float(role_df[value_col].max()) if not role_df.empty else 0.0

    node_df = df_overall[["topic", "top123_count", "broker_ratio"]].merge(
        df_chunk_shape[["topic", "first_last_same_rate"]],
        on="topic",
        how="left",
    )
    node_df["group"] = node_df["topic"].map(TOPIC_GROUPS).fillna("기타")

    # 네트워크는 spring layout 대신 figure 2의 기능 지도 좌표를 직접 써서 뭉침을 근본적으로 줄인다.
    x_vals = node_df["broker_ratio"].astype(float)
    y_vals = node_df["first_last_same_rate"].astype(float)
    x_min, x_max = float(x_vals.min()), float(x_vals.max())
    y_min, y_max = float(y_vals.min()), float(y_vals.max())

    x_norm = (x_vals - x_min) / (x_max - x_min + 1e-9)
    y_norm = (y_vals - y_min) / (y_max - y_min + 1e-9)

    # 가장자리 여백을 확보하고, 중앙부는 약간 더 벌어지도록 선형 확장한다.
    node_df["x0"] = 0.08 + 0.84 * x_norm
    node_df["y0"] = 0.10 + 0.80 * y_norm

    x_center = float(node_df["x0"].mean())
    y_center = float(node_df["y0"].mean())
    node_df["x_plot"] = np.clip(x_center + 1.22 * (node_df["x0"] - x_center), 0.04, 0.96)
    node_df["y_plot"] = np.clip(y_center + 1.18 * (node_df["y0"] - y_center), 0.05, 0.95)

    fixed_pos = {
        row["topic"]: np.array([float(row["x_plot"]), float(row["y_plot"])])
        for _, row in node_df.iterrows()
    }

    base_edges = df_edges[df_edges["issue_role"] == "ALL"].copy()
    if base_edges.empty:
        return

    for period_idx, period in enumerate(PERIOD_ORDER):
        period_role = role_df[role_df["period"] == period].copy()
        period_edges = base_edges[base_edges["period"] == period].copy()
        if period_role.empty and period_edges.empty:
            continue

        matrix = period_role.pivot_table(
            index="topic",
            columns="issue_role",
            values=value_col,
            aggfunc="sum",
            fill_value=0,
        )
        matrix = matrix.reindex(index=topic_order, columns=heatmap_roles, fill_value=0)

        period_topics = sorted(
            set(period_edges["top1_label"].dropna().tolist()) | set(period_edges["top2_label"].dropna().tolist())
        )
        period_node_df = node_df[node_df["topic"].isin(period_topics)].copy()
        if period_node_df.empty:
            continue

        period_chunk_df = _infer_period_topic_chunk_counts(period_edges, period_role, period)
        period_node_df = period_node_df.merge(period_chunk_df, on="topic", how="left")
        period_node_df["period_chunk_count"] = period_node_df["period_chunk_count"].fillna(0.0)

        # 시기 내부에서의 상대적 점유율을 기준으로 노드 크기를 더 강하게 차등화한다.
        total_chunk_count = float(period_node_df["period_chunk_count"].sum())
        if total_chunk_count <= 0:
            period_node_df["period_chunk_share"] = 0.0
            period_node_df["size"] = 900.0
        else:
            period_node_df["period_chunk_share"] = period_node_df["period_chunk_count"] / total_chunk_count
            max_share = float(period_node_df["period_chunk_share"].max())
            if max_share <= 0:
                period_node_df["size"] = 900.0
            else:
                # 막대그래프의 시기별 점유율 차이가 네트워크에서도 더 또렷하게 보이도록
                # 최대 점유율 대비 상대 비중에 비선형 스케일을 적용한다.
                relative_share = period_node_df["period_chunk_share"] / max_share
                size_score = np.power(relative_share.astype(float), 1.35)
                period_node_df["size"] = 140 + 3400 * size_score

        graph = _build_period_network_graph(period_edges, period_node_df)
        connected_nodes = [n for n, d in graph.degree() if d > 0]
        graph = graph.subgraph(connected_nodes).copy()
        period_size_map = {row["topic"]: float(row["size"]) for _, row in period_node_df.iterrows()}
        period_chunk_map = {row["topic"]: float(row["period_chunk_count"]) for _, row in period_node_df.iterrows()}
        period_share_map = {row["topic"]: float(row.get("period_chunk_share", 0.0)) for _, row in period_node_df.iterrows()}
        pos = _spread_connected_positions(
            graph,
            fixed_pos,
            period_size_map,
            min_gap=0.110,
            anchor_strength=0.010,
            iterations=320,
        )

        fig = plt.figure(figsize=(14.8, 8.8))
        gs = GridSpec(
            2,
            2,
            width_ratios=[1.00, 1.40],
            height_ratios=[3.2, 12.0],
            wspace=0.12,
            hspace=0.06,
            figure=fig,
        )

        ax_bar = fig.add_subplot(gs[0, 0])
        ax_heat = fig.add_subplot(gs[1, 0])
        ax_net = fig.add_subplot(gs[:, 1])

        role_sub = df_focus_role[df_focus_role["period"] == period].set_index("issue_role")
        if is_count:
            counts = {
                role: float(role_sub.loc[role, "paper_count"]) if role in role_sub.index else 0.0
                for role in ["SPECIAL", "THEMATIC", "TREND"]
            }
            # OTHER = paper_master 기준 전체 논문 수 - SPECIAL/THEMATIC/TREND 합
            if df_paper_master is not None:
                period_total = float((df_paper_master["period"] == period).sum())
            else:
                period_total = sum(
                    float(role_sub.loc[r, "paper_count"]) for r in role_sub.index
                )
            other_count = max(0.0, period_total - counts["SPECIAL"] - counts["THEMATIC"] - counts["TREND"])
            comp = {
                "SPECIAL": counts["SPECIAL"],
                "THEMATIC": counts["THEMATIC"],
                "TREND": counts["TREND"],
                "OTHER": other_count,
            }
        else:
            shares = {
                role: float(role_sub.loc[role, "share_within_period"]) if role in role_sub.index else 0.0
                for role in ROLE_ORDER
            }
            comp = {
                "SPECIAL": shares["SPECIAL"],
                "THEMATIC": shares["THEMATIC"],
                "TREND": shares["TREND"],
                "OTHER": max(0.0, 1.0 - shares["SPECIAL"] - shares["THEMATIC"] - shares["TREND"]),
            }

        # 최솟값(MIN_BAR) 강제: 모든 섹션이 라벨을 담을 수 있도록 비율 조정
        BAR_ROLES = ["SPECIAL", "THEMATIC", "TREND", "OTHER"]
        MIN_BAR = 0.18 if is_count else 0.14  # count 모드는 라벨이 더 크므로 조금 더 넓게
        comp_total = sum(comp.values()) if sum(comp.values()) > 0 else 1.0
        # 원본 비율로부터 display 비율 산출
        norm_share = {r: comp[r] / comp_total for r in BAR_ROLES}
        raw = norm_share  # MIN_BAR 조정 로직이 share 입력을 기대
        adjusted: dict[str, float] = {}
        deficit = 0.0
        for r in BAR_ROLES:
            if raw[r] < MIN_BAR:
                deficit += MIN_BAR - raw[r]
                adjusted[r] = MIN_BAR
            else:
                adjusted[r] = raw[r]
        big_roles = [r for r in BAR_ROLES if raw[r] >= MIN_BAR]
        big_total = sum(adjusted[r] for r in big_roles)
        for r in big_roles:
            adjusted[r] = max(MIN_BAR, adjusted[r] - deficit * (adjusted[r] / big_total))
        total_adj = sum(adjusted.values())
        display_share = {r: adjusted[r] / total_adj for r in BAR_ROLES}

        left = 0.0
        for role in BAR_ROLES:
            d_share = display_share[role]
            ax_bar.barh(
                [0],
                [d_share],
                left=left,
                color=ROLE_COLORS[role],
                edgecolor=JOURNAL_COLORS["ink"],
                linewidth=0.5,
                height=0.72,
            )
            cx = left + d_share / 2
            if is_count:
                label_text = f"{ROLE_KO[role]}\n{int(round(comp[role]))}편"
            else:
                label_text = f"{ROLE_KO[role]}\n{raw[role]*100:.1f}%"
            fg = "white" if role in {"SPECIAL", "THEMATIC"} else JOURNAL_COLORS["ink"]
            ax_bar.text(
                cx, 0, label_text,
                ha="center", va="center",
                fontsize=14.0, color=fg, fontweight=900,
                clip_on=True,
            )
            left += d_share

        ax_bar.set_xlim(0, 1)
        ax_bar.set_ylim(-0.6, 0.8)
        ax_bar.set_xticks([])
        ax_bar.set_yticks([])
        ax_bar.set_title("", fontsize=23.4, fontweight=900, loc="left")
        for spine in ax_bar.spines.values():
            spine.set_visible(False)

        # 히트맵 컬러맵: count 모드는 대수적 느낌의 PowerNorm(gamma=0.55)로 작은 값도 끝을 떨 수 있도록 하고,
        # 그레이에서 조금 더 짙은 명도록 조정된 cubehelix 계열을 씁다.
        if is_count:
            from matplotlib.colors import PowerNorm
            norm = PowerNorm(gamma=0.55, vmin=0, vmax=max(vmax, 1.0))
            im = ax_heat.imshow(matrix.values, aspect="auto", cmap="Greys", norm=norm)
        else:
            im = ax_heat.imshow(matrix.values, aspect="auto", cmap="Greys", vmin=0, vmax=vmax)
        ax_heat.set_xticks(np.arange(len(heatmap_roles)))
        ax_heat.set_xticklabels([ROLE_KO[r] for r in heatmap_roles], fontsize=18)
        ax_heat.set_yticks(np.arange(len(topic_order)))
        ax_heat.set_yticklabels(topic_order, fontsize=16.2)
        ax_heat.set_ylabel("")
        ax_heat.set_xlabel("")
        ax_heat.set_xticks(np.arange(-0.5, len(heatmap_roles), 1), minor=True)
        ax_heat.set_yticks(np.arange(-0.5, len(topic_order), 1), minor=True)
        ax_heat.grid(which="minor", color="white", linewidth=1.1)
        ax_heat.tick_params(which="minor", bottom=False, left=False)

        for r in range(matrix.shape[0]):
            for c in range(matrix.shape[1]):
                value = float(matrix.iloc[r, c])
                if is_count:
                    cell_text = "" if value <= 0 else f"{int(round(value))}"
                    # PowerNorm 결과 기준 (0~1) — 0.55 이상이면 흰 글씨
                    norm_v = (value / max(vmax, 1.0)) ** 0.55 if vmax > 0 else 0.0
                    text_color = "white" if norm_v >= 0.55 else JOURNAL_COLORS["ink"]
                else:
                    cell_text = f"{value*100:.1f}%"
                    text_color = "white" if value >= max(vmax * 0.55, vmax * 0.10) else JOURNAL_COLORS["ink"]
                ax_heat.text(
                    c,
                    r,
                    cell_text,
                    ha="center",
                    va="center",
                    fontsize=13.1,
                    color=text_color,
                    fontweight=900,
                )

        edge_weights = [float(graph[u][v].get("weight", 1.0)) for u, v in graph.edges()]
        if edge_weights:
            max_w = max(edge_weights)
            min_w = min(edge_weights)
            edge_rows = []
            for u, v in graph.edges():
                w = float(graph[u][v].get("weight", 1.0))
                if u not in pos or v not in pos:
                    continue
                xs, ys = pos[u]
                xt, yt = pos[v]
                edge_rows.append((u, v, w, xs, ys, xt, yt))

            edge_rows = sorted(edge_rows, key=lambda x: x[2])
            for _, _, w, xs, ys, xt, yt in edge_rows:
                w_norm = (w - min_w) / (max_w - min_w + 1e-9)
                width = 0.9 + 6.8 * w_norm
                alpha = 0.18 + 0.62 * w_norm
                ax_net.plot(
                    [xs, xt],
                    [ys, yt],
                    color=JOURNAL_COLORS["dark"],
                    linewidth=width,
                    alpha=alpha,
                    solid_capstyle="round",
                    zorder=1,
                )

        node_order = sorted(
            graph.nodes(),
            key=lambda n: (
                period_size_map.get(n, float(graph.nodes[n].get("size", 320.0))),
                period_share_map.get(n, 0.0),
                period_chunk_map.get(n, 0.0),
            ),
        )
        period_cluster_map = PERIOD_CLUSTERS.get(period, {})
        node_colors = [
            cluster_color_for(n, period_cluster_map)
            or GROUP_COLORS.get(graph.nodes[n].get("group", "기타"), "#d0d0d0")
            for n in node_order
        ]
        node_sizes = [period_size_map.get(n, float(graph.nodes[n].get("size", 320.0))) for n in node_order]
        nx.draw_networkx_nodes(
            graph,
            pos,
            nodelist=node_order,
            ax=ax_net,
            node_color=node_colors,
            node_size=node_sizes,
            edgecolors=JOURNAL_COLORS["ink"],
            linewidths=0.90,
            alpha=0.98,
        )

        current_font = plt.rcParams.get("font.family", ["sans-serif"])
        if isinstance(current_font, (list, tuple)):
            current_font = current_font[0]

        label_layout = _resolve_label_positions(
            pos,
            period_size_map,
            fig_width_in=14.8,
            fig_height_in=8.8,
            fontsize=13.0,
        )
        for n, (lx, ly, ha) in label_layout.items():
            ax_net.text(
                lx,
                ly,
                n,
                ha=ha,
                va="center",
                fontsize=13.0,
                fontweight=900,
                fontfamily=current_font,
                color=JOURNAL_COLORS["ink"],
                bbox=dict(boxstyle="round,pad=0.08", facecolor="white", edgecolor="none", alpha=0.72),
                zorder=5,
                clip_on=False,
            )

        ax_net.set_xlim(0.0, 1.0)
        ax_net.set_ylim(0.0, 1.03)
        ax_net.set_aspect("equal")
        ax_net.margins(x=0.02, y=0.02)
        ax_net.set_xticks([])
        ax_net.set_yticks([])
        ax_net.set_axis_off()

        # colorbar removed by request
        # legend removed by request

        save_figure(fig, outdir, f"{stem_prefix}_{period}")



RIGHT_LABEL_OFFSETS = {
    "맑스·근대성·자본 + 문화·역사·대중 + 영문학·언어·교육": (12, -8),
    "로맨스·가정·서사 + 인종·정체성·세계화 + 페미니즘·젠더·사회": (12, 10),
    "대학·인문학·교육 + 문화·역사·대중 + 영문학·언어·교육": (12, 30),
    "동물·자연·인공 + 맑스·근대성·자본 + 폭력·정치·국가": (12, 48),
    "영화·미디어·기억 + 페미니즘·젠더·사회 + 인종·정체성·세계화": (12, -46),
}


def plot_motif_trajectories(df_motifs: pd.DataFrame, outdir: Path) -> None:
    df = df_motifs[df_motifs["issue_role"] == "ALL"].copy()
    df = df[df["motif_sorted"].isin(MOTIFS)].copy()
    summary = df.groupby(["period", "motif_sorted"], as_index=False)["count"].sum()
    summary["period"] = pd.Categorical(summary["period"], categories=PERIOD_ORDER, ordered=True)
    summary = summary.sort_values(["motif_sorted", "period"])

    fig, ax = plt.subplots(figsize=(10.8, 6.2))
    x = np.arange(len(PERIOD_ORDER))

    # 색상 모드에 따라 팔레트 선택 — Okabe-Ito 인쇄용 새경-안전 5색
    MOTIF_COLORS_COLOR = {
        MOTIFS[0]: "#004F8C",  # 더 진한 청남색
        MOTIFS[1]: "#A83800",  # 더 진한 주황
        MOTIFS[2]: "#006B4E",  # 더 진한 녹색
        MOTIFS[3]: "#B07A00",  # 더 진한 황금색
        MOTIFS[4]: "#9A4A80",  # 더 진한 볼라/자주
    }
    MOTIF_COLORS_GRAY = {
        MOTIFS[0]: "#111111",
        MOTIFS[1]: "#4a4a4a",
        MOTIFS[2]: "#7a7a7a",
        MOTIFS[3]: "#2f2f2f",
        MOTIFS[4]: "#9a9a9a",
    }
    motif_colors = MOTIF_COLORS_COLOR if COLOR_MODE else MOTIF_COLORS_GRAY

    # 라벨은 점 왼쪽에 배치하므로 수직 초기 오프셋 불필요


    # ── 1단계: 선·마커 그리기 + 라벨 데이터 수집 ─────────────────────────
    all_num_labels: list[dict] = []
    for motif in MOTIFS:
        y = []
        for period in PERIOD_ORDER:
            match = summary.loc[(summary["period"] == period) & (summary["motif_sorted"] == motif), "count"]
            y.append(int(match.iloc[0]) if not match.empty else 0)

        marker_symbol = LINE_MARKERS[motif]
        # alternate filled vs hollow markers for clarity
        if motif in [MOTIFS[0], MOTIFS[2], MOTIFS[4]]:
            marker_face = motif_colors[motif]
        else:
            marker_face = "white"

        # draw line first
        ax.plot(
            x,
            y,
            color=motif_colors[motif],
            linestyle="-",
            linewidth=1.6,
            zorder=2,
        )
        # draw markers on top so line does not pass through the marker shape
        ax.plot(
            x,
            y,
            linestyle="None",
            marker=marker_symbol,
            markerfacecolor=marker_face,
            markeredgecolor=motif_colors[motif],
            markeredgewidth=1.3,
            markersize=7.0,
            zorder=3,
            label=MOTIF_LABELS[motif],
        )
        for idx, (xi, yi) in enumerate(zip(x, y)):
            all_num_labels.append({
                "col": idx,
                "yi": float(yi),
                "xi": float(xi),        # 점의 x 위치
                "y_text": float(yi),    # 초기값은 점과 동일한 y
                "label": "0" if yi == 0 else str(yi),
                "color": motif_colors[motif],
            })

    # ── 2단계: 같은 period 열 안에서 수직 간격 보정 (양방향 반복) ──────────
    MIN_YGAP = 9.0
    MAX_ITER = 300
    for col_idx in range(len(PERIOD_ORDER)):
        col_items = [lb for lb in all_num_labels if lb["col"] == col_idx]
        if len(col_items) < 2:
            continue
        for _ in range(MAX_ITER):
            col_items.sort(key=lambda d: d["y_text"])
            moved = False
            for i in range(1, len(col_items)):
                gap = col_items[i]["y_text"] - col_items[i - 1]["y_text"]
                if gap < MIN_YGAP:
                    push = (MIN_YGAP - gap) / 2.0
                    col_items[i]["y_text"] += push
                    col_items[i - 1]["y_text"] -= push
                    moved = True
            if not moved:
                break

    # ── 3단계: 라벨 그리기 (점 왼쪽, 리더라인 포함) ──────────────────────
    X_LABEL_OFFSET = 0.105  # 점으로부터 왼쪽 거리 (0.15 × 0.7)
    for lb in all_num_labels:
        y_label = lb["y_text"]
        y_data  = lb["yi"]
        x_label = lb["xi"] - X_LABEL_OFFSET
        num_color = lb["color"] if COLOR_MODE else JOURNAL_COLORS["ink"]
        leader_color = lb["color"] if COLOR_MODE else "#aaaaaa"
        # 수직으로 크게 밀렸을 때 리더라인
        if abs(y_label - y_data) > 3.5:
            ax.plot(
                [lb["xi"] - 0.04, x_label + 0.02],
                [y_data, y_label],
                color=leader_color,
                linewidth=0.7,
                linestyle=":",
                zorder=3,
                alpha=0.7,
            )
        ax.text(
            x_label,
            y_label,
            lb["label"],
            ha="right",
            va="center",
            fontsize=13.5,
            color=num_color,
            fontweight=900,
            bbox=dict(boxstyle="round,pad=0.10", facecolor="white", edgecolor="none", alpha=0.82),
            zorder=4,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(["1~20호", "21~40호", "41~59호"], fontsize=10.1)
    ax.tick_params(axis="y", labelsize=12.6)
    ax.grid(axis="y")
    ax.set_xlim(-0.75, len(PERIOD_ORDER) - 1 + 0.95)
    y_max = max(summary["count"].max() if not summary.empty else 0, 85)
    # 양방향 밀리기로 이동한 라벨이 프레임 밖으로 진입하지 않도록 여유공간 확보
    all_y_texts = [lb["y_text"] for lb in all_num_labels]
    y_pad_top = max(15.0, (max(all_y_texts) if all_y_texts else 0) - y_max + 12)
    y_pad_bot = max(10.0, -(min(all_y_texts) if all_y_texts else 0) + 6)
    ax.set_ylim(-y_pad_bot, y_max + y_pad_top)

    legend_handles = []
    for motif in MOTIFS:
        marker_symbol = LINE_MARKERS[motif]
        if motif in [MOTIFS[0], MOTIFS[2], MOTIFS[4]]:
            marker_face = motif_colors[motif]
        else:
            marker_face = "white"

        legend_handles.append(
            Line2D(
                [0], [0],
                color=motif_colors[motif],
                linestyle="-",
                linewidth=1.6,
                marker=marker_symbol,
                markerfacecolor=marker_face,
                markeredgecolor=motif_colors[motif],
                markeredgewidth=1.2,
                markersize=7.0,
                label=MOTIF_LABELS[motif],
            )
        )
    ax.legend(
        handles=legend_handles,
        loc="upper right",
        bbox_to_anchor=(0.995, 0.995),
        fontsize=11,
        frameon=False,
        handlelength=2.4,
        borderaxespad=0.3,
        labelspacing=0.8,
    )

    save_figure(fig, outdir, "figure4_motif_trajectories")



def main() -> None:
    parser = argparse.ArgumentParser(description="논문용 4개 시각화를 생성합니다.")
    parser.add_argument("--input", type=str, default=None, help="통계 분석 workbook 경로 (.xlsx)")
    parser.add_argument("--outdir", type=str, default=None, help="그림 저장 폴더")
    parser.add_argument("--hierarchy-dir", type=str, default=None,
                        help="topic_hierarchy 결과 폴더 (기본: --input 부모 폴더 하위 'topic_hierarchy')")
    parser.add_argument(
        "--mode",
        choices=["year", "issue"],
        default="year",
        help="집계 단위. 'year'=10년 시기(기본), 'issue'=호수 버킷(1~20호/21~40호/41~59호)",
    )
    args = parser.parse_args()

    set_korean_font()

    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent
    default_workbook = project_root / DEFAULT_WORKBOOK_RELATIVE

    if args.input:
        xlsx_path = Path(args.input).expanduser()
    else:
        prompt = (
            "통계 분석 workbook 경로를 입력하세요 (.xlsx)\n"
            f"[기본값: {default_workbook}]\n> "
        )
        entered = input(prompt).strip()
        xlsx_path = Path(entered).expanduser() if entered else default_workbook

    if not xlsx_path.is_absolute():
        xlsx_path = (project_root / xlsx_path).resolve()

    if not xlsx_path.exists():
        raise FileNotFoundError(
            f"입력 파일을 찾을 수 없습니다: {xlsx_path}\n"
            "--input으로 올바른 경로를 지정하거나 실행 시 경로를 입력해 주세요."
        )

    outdir = Path(args.outdir) if args.outdir else script_dir / "paper_figures"

    # ── hierarchy 클러스터 로드 ───────────────────────────────────────
    if args.hierarchy_dir:
        hierarchy_dir = Path(args.hierarchy_dir).expanduser()
    else:
        hierarchy_dir = xlsx_path.parent / "topic_hierarchy"

    sheets = load_sheets(xlsx_path)

    issue_mode = (args.mode == "issue")
    if issue_mode:
        sheets = rebuild_sheets_by_issue_bucket(sheets)
        global PERIOD_ORDER
        PERIOD_ORDER = list(ISSUE_BUCKET_ORDER)

    # PERIOD_ORDER가 교체된 뒤에 hierarchy 클러스터를 로드해야
    # 호수 라벨(예: similarity_1~20호.csv)을 정확히 찾아 PERIOD_CLUSTERS에 매칭된다.
    load_hierarchy_clusters(hierarchy_dir)

    topic_order = sheets["overall"]["topic"].tolist()

    # Journal-style figures
    plot_paper_diversity_trends(sheets["paper_master"], outdir)
    if issue_mode:
        plot_issue_bucket_top_topics(sheets["paper_master"], outdir)
    else:
        plot_period_top_topics(sheets["year_topic"], outdir)
    if not issue_mode:
        plot_period_bump_chart(sheets["year_topic"], outdir)
        plot_yearly_topic_rank_flows(sheets["year_topic"], sheets["overall"], outdir)
        plot_delta_pp_diverging_bars(sheets["year_topic"], outdir)
        plot_combined_structure_trends(sheets["paper_master"], sheets["year_topic"], outdir)
        plot_combined_structure_trends_b2(sheets["paper_master"], sheets["year_topic"], outdir)
        plot_yearly_discontinuity(sheets["year_topic"], outdir)
        plot_yearly_topic_stack_area(sheets["year_topic"], sheets["overall"], outdir)
    plot_topic_function_map(sheets["overall"], sheets["chunk_shape"], outdir)
    plot_period_cooccurrence_network(sheets["edges"], sheets["overall"], sheets["chunk_shape"], outdir)
    plot_chunk_position_profile(sheets["chunk_shape"], outdir)
    plot_period_role_heatmap(sheets["role_topic"], sheets["focus_role"], topic_order, outdir)
    plot_period_heatmap_network_pairs(
        sheets["role_topic"],
        sheets["focus_role"],
        sheets["edges"],
        sheets["overall"],
        sheets["chunk_shape"],
        topic_order,
        outdir,
    )
    plot_period_heatmap_network_pairs(
        sheets["role_topic"],
        sheets["focus_role"],
        sheets["edges"],
        sheets["overall"],
        sheets["chunk_shape"],
        topic_order,
        outdir,
        value_mode="count",
        stem_prefix="figure3_period_heatmap_network_numbers",
        df_paper_master=sheets["paper_master"],
    )
    plot_motif_trajectories(sheets["motifs"], outdir)

    # ── 컬러(인쇄용 색맹-안전 팔레트) 버전 추가 출력 ─────────────────────
    # 덴드로그램(04_f) 컬러 버전과 동일 cluster_id → 동일 색상으로 매핑된다.
    # 그레이 버전은 그대로 두고 _color 접미사로 별도 저장.
    set_color_mode(True)
    try:
        plot_topic_function_map(sheets["overall"], sheets["chunk_shape"], outdir)
        plot_period_heatmap_network_pairs(
            sheets["role_topic"],
            sheets["focus_role"],
            sheets["edges"],
            sheets["overall"],
            sheets["chunk_shape"],
            topic_order,
            outdir,
        )
        plot_period_heatmap_network_pairs(
            sheets["role_topic"],
            sheets["focus_role"],
            sheets["edges"],
            sheets["overall"],
            sheets["chunk_shape"],
            topic_order,
            outdir,
            value_mode="count",
            stem_prefix="figure3_period_heatmap_network_numbers",
            df_paper_master=sheets["paper_master"],
        )
        plot_motif_trajectories(sheets["motifs"], outdir)
    finally:
        set_color_mode(False)

    print(f"입력 파일: {xlsx_path}")
    print(f"출력 폴더: {outdir}")
    for file in sorted(outdir.iterdir()):
        print(file.name)


if __name__ == "__main__":
    main()

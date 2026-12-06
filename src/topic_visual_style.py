from __future__ import annotations

from typing import Dict, Iterable, List


# 04_c의 02_a에서 사용하던 팔레트(원본 순서 유지)
TOPIC_BASE_PALETTE: List[str] = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
    "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf",
    "#003f5c", "#58508d", "#bc5090", "#ff6361", "#ffa600",
]

TOPIC_OUTLIER_COLOR = "#999999"


def _normalize_topic_ids(topic_ids: Iterable[int]) -> List[int]:
    out: List[int] = []
    for tid in topic_ids:
        try:
            t = int(tid)
        except Exception:
            continue
        if t < 0:
            continue
        out.append(t)
    return sorted(set(out))


def build_topic_color_map(topic_ids: Iterable[int]) -> Dict[int, str]:
    """Build stable topic_id -> color map.

    Colors are assigned in ascending topic_id order with TOPIC_BASE_PALETTE cycling.
    """
    ordered = _normalize_topic_ids(topic_ids)
    mp: Dict[int, str] = {}
    if not ordered:
        return mp
    for idx, tid in enumerate(ordered):
        mp[int(tid)] = TOPIC_BASE_PALETTE[idx % len(TOPIC_BASE_PALETTE)]
    return mp


def color_for_topic_id(topic_id: int, topic_color_map: Dict[int, str]) -> str:
    try:
        tid = int(topic_id)
    except Exception:
        return TOPIC_OUTLIER_COLOR
    if tid < 0:
        return TOPIC_OUTLIER_COLOR
    return topic_color_map.get(tid, TOPIC_BASE_PALETTE[tid % len(TOPIC_BASE_PALETTE)])

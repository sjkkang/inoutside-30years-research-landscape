#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""Corner tag normalization utilities."""

from __future__ import annotations

import re
import unicodedata
from typing import Dict, Optional


# -----------------------------
# 설정: issue_role 표준화 매핑
# -----------------------------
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

# 정규화용 별칭 → 표준 코너명
CANONICAL_CORNER_MAP: Dict[str, str] = {
    "이론과쟁점": "이론과 쟁점",
    "새로읽는 비평": "새로 읽는 비평",
    "새로읽는 고전": "새로 읽는 고전",
    "기획1": "기획",
    "기획2": "기획",
}

# 구분 값 정규화(공백/기호/숫자)용: "기획1"→"기획", "... 9"→"..."
_ROLE_TOKEN_CLEAN_RE = re.compile(r"[\s\-_:·•/\\]+")
_ROLE_TRAILING_NUMBER_RE = re.compile(r"\s*\d+\s*$")


def _normalize_issue_role_raw(raw: Optional[str]) -> str:
    """구분 문자열 정규화: NFKC + 공백/기호 통일 + 말미 숫자 제거."""
    raw = "" if raw is None else str(raw)
    raw = unicodedata.normalize("NFKC", raw)
    raw = raw.strip()
    if not raw:
        return ""

    # 공백/구분자 통일
    s = _ROLE_TOKEN_CLEAN_RE.sub(" ", raw)
    s = re.sub(r"\s+", " ", s).strip()

    # 말미 숫자 제거: "기획 1" / "... 9" 등
    s = _ROLE_TRAILING_NUMBER_RE.sub("", s).strip()

    return s


def standardize_issue_role(raw: Optional[str]) -> str:
    """구분(issue_role)을 표준 라벨로 매핑. (정규화 → 매핑 → 기본 OTHER)"""
    s = _normalize_issue_role_raw(raw)
    if not s:
        return "OTHER"

    # 1) 완전일치 우선
    if s in ISSUE_ROLE_MAP:
        return ISSUE_ROLE_MAP[s]

    # 2) 공백 제거한 키로도 완전일치(예: "이론과쟁점")
    s_nospace = s.replace(" ", "")
    if s_nospace in ISSUE_ROLE_MAP:
        return ISSUE_ROLE_MAP[s_nospace]

    # 3) 코너 정규화 후 재시도
    s_norm = normalize_corner_tag(s)
    if s_norm in ISSUE_ROLE_MAP:
        return ISSUE_ROLE_MAP[s_norm]
    s_norm_nospace = s_norm.replace(" ", "")
    if s_norm_nospace in ISSUE_ROLE_MAP:
        return ISSUE_ROLE_MAP[s_norm_nospace]

    return "OTHER"


def normalize_corner_tag(tag: Optional[str]) -> str:
    """Normalize corner_tag for consistent analysis."""
    if not tag:
        return ""

    t = unicodedata.normalize("NFKC", str(tag)).strip()
    if not t:
        return ""

    # Normalize whitespace
    t = re.sub(r"\s+", " ", t)

    # 말미 숫자 제거 (예: "한국 영문학의 어제와 오늘 9")
    t = re.sub(r"\s*\d+\s*$", "", t).strip()

    # 기획1/기획 2 -> 기획
    if re.match(r"^기획\s*\d+", t):
        t = "기획"

    # 별칭 처리
    t = CANONICAL_CORNER_MAP.get(t, t)

    # 공백 제거 버전도 매칭
    t_nospace = t.replace(" ", "")
    if t in ISSUE_ROLE_MAP:
        return t
    if t_nospace in ISSUE_ROLE_MAP:
        return t_nospace

    # 한국 영문학의 어제와 오늘 + trailing numbers
    if t.startswith("한국 영문학의 어제와 오늘"):
        return "한국 영문학의 어제와 오늘"

    return t

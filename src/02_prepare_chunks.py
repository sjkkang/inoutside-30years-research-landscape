#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
02_prepare_chunks.py

papers.jsonl → chunks.jsonl 통합 전처리

파이프라인:
  1. papers.jsonl 로드
  2. 텍스트 정제 (OCR 교정, 표기 통일, 랩핑 줄바꿈 제거)
  3. 참고문헌 분리 (본문에서 배제)
  4. 본문 → 문단 병합 청킹
  5. chunks.jsonl 출력

특징:
  - 섹션 분류는 참고문헌만 식별 (나머지 헤딩 분류 없음)
  - 참고문헌은 청크에서 배제
  - 문단(빈줄) 기반 청킹으로 의미 경계 보존

사용법:
  python src/02_prepare_chunks.py
  python src/02_prepare_chunks.py --max-tokens 280 --target-tokens 200
  python src/02_prepare_chunks.py --in-jsonl data_interim/papers.jsonl --out-jsonl data_interim/chunks.jsonl

출력:
  - data_interim/chunks.jsonl
  - data_interim/preprocess_report.csv
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Iterable

import pandas as pd

try:
    from transformers import AutoTokenizer
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False

# 로컬 모듈 로더 (01_build_jsonl.py와 동일)
def _load_local_module(module_filename: str, module_name: str):
    module_path = Path(__file__).with_name(module_filename)
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"모듈 로드 실패: {module_filename}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_ocr_mod = _load_local_module("01__a_ocr_correction.py", "ocr_correction")
correct_ocr_errors = _ocr_mod.correct_ocr_errors

_corner_mod = _load_local_module("01__b_corner_normalize.py", "corner_normalize")
normalize_corner_tag = _corner_mod.normalize_corner_tag
ISSUE_ROLE_MAP = _corner_mod.ISSUE_ROLE_MAP


# =============================================================================
# 설정
# =============================================================================
MIN_DOC_CHARS = 500  # 이보다 짧으면 청킹 없이 1청크


# =============================================================================
# 1. 텍스트 정규화/정제
# =============================================================================
def nfkc(s: str) -> str:
    return unicodedata.normalize("NFKC", s)


def clean_text_basic(text: str) -> str:
    """과도한 정제는 피하고, 줄/공백만 안정화."""
    if text is None:
        return ""
    t = nfkc(str(text))
    t = t.replace("\r\n", "\n").replace("\r", "\n")
    t = re.sub(r"[ \t]+\n", "\n", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


# 표기/철자 통일(안전)
SPELLING_NORMALIZATION_MAP: Dict[str, str] = {
    "르네쌍스": "르네상스", "르네썅스": "르네상스",
    "라깡": "라캉", "라껑": "라캉",
    "푸꼬": "푸코",
    "데리따": "데리다",
    "들러즈": "들뢰즈",
    "보드리아르": "보드리야르",
    "아캉벤": "아감벤",
    "포스트 모더니즘": "포스트모더니즘", "포스트-모더니즘": "포스트모더니즘",
    "훼미니즘": "페미니즘",
    "쏘네트": "소네트",
    "쉐익스피어": "셰익스피어",
}

# 개념적 동의어 통일(위험, 기본 OFF)
TERM_EQUIV_MAP: Dict[str, str] = {
    "포스트식민주의": "탈식민주의",
    "포스트-식민주의": "탈식민주의",
}


def apply_normalization(
    text: str,
    normalize_spelling: bool = True,
    normalize_terms: bool = False,
    skip_ocr: bool = False,
) -> str:
    """OCR 교정 + 표기 통일(안전) + 개념적 동의어 통일(선택)

    Args:
        skip_ocr: True이면 correct_ocr_errors를 건너뜀.
                  01_build_jsonl에서 이미 text_clean에 교정 적용된 경우 사용.
    """
    if not text:
        return ""
    t = text if skip_ocr else correct_ocr_errors(text)
    if normalize_spelling:
        for old, new in SPELLING_NORMALIZATION_MAP.items():
            t = t.replace(old, new)
    if normalize_terms:
        for old, new in TERM_EQUIV_MAP.items():
            t = t.replace(old, new)
    return t


def unwrap_lines(text: str) -> str:
    """
    PDF 랩핑 줄바꿈을 제거하여 문장 흐름 복원.
    - 빈줄(문단 경계)은 유지
    - '문단 시작'으로 보이는 라인(번호/불릿/라벨/섹션헤더)은 경계로 보존
    - 나머지 줄바꿈은 공백으로 합침

    NOTE: PDF/지면 추출 텍스트는 문단 경계가 빈줄 없이 표기되는 경우가 많아서,
          soft boundary를 보존해야 청킹 품질(토픽 신호)이 좋아집니다.
    """
    t = clean_text_basic(text)
    if not t:
        return ""

    # soft paragraph boundary patterns
    bullet_re = re.compile(r"^\s*[-•·‣▪▶▷●○]\s+\S+")
    numbered_re = re.compile(r"^\s*(?:\d{1,3}|[IVXⅠⅡⅢⅣⅤⅥⅦⅧⅨⅩ]{1,6})[\.)]\s+\S+")
    hangul_num_re = re.compile(r"^\s*[가-힣]\s*[\.)]\s+\S+")
    label_colon_re = re.compile(r"^\s*[가-힣A-Za-z][가-힣A-Za-z\s]{1,20}\s*[:：]\s*\S+")
    sectionish_re = re.compile(r"^\s*(제\s*\d+\s*(?:장|절)|\d+\s*절|\d+\s*장|서론|결론|요약|초록|ABSTRACT|서지|참고문헌|인용문헌)\b")
    table_fig_re = re.compile(r"^\s*(표\s*\d+|그림\s*\d+|Table\s*\d+|Figure\s*\d+)\b", re.IGNORECASE)

    def is_soft_boundary(line: str) -> bool:
        s = line.strip()
        if not s:
            return True
        # Short, title-like lines are often headings
        if len(s) <= 40 and sectionish_re.search(s):
            return True
        if bullet_re.search(s) or numbered_re.search(s) or hangul_num_re.search(s):
            return True
        if label_colon_re.search(s):
            return True
        if table_fig_re.search(s):
            return True
        return False

    lines = t.split("\n")
    out: List[str] = []
    buf: List[str] = []

    def flush_buf() -> None:
        nonlocal buf
        if buf:
            out.append(" ".join(buf).strip())
            buf = []

    for ln in lines:
        s = ln.strip()
        if not s:
            flush_buf()
            out.append("")
            continue

        # Preserve soft boundaries as paragraph breaks.
        # If a boundary line appears, flush current buffer and keep the line as its own paragraph.
        if is_soft_boundary(s) and buf:
            flush_buf()
            out.append(s)
            out.append("")
            continue

        # If line itself is a boundary and buffer is empty, keep it as its own paragraph.
        if is_soft_boundary(s) and not buf:
            out.append(s)
            out.append("")
            continue

        buf.append(s)

    flush_buf()

    result = "\n".join(out)
    result = re.sub(r"\n{3,}", "\n\n", result).strip()
    return result


def preprocess_text(text: str, skip_ocr: bool = False) -> str:
    """통합 텍스트 전처리

    Args:
        skip_ocr: True이면 OCR 교정을 건너뜀 (이미 교정된 text_clean 사용 시).
    """
    if not text:
        return ""
    t = clean_text_basic(text)
    t = apply_normalization(t, normalize_spelling=True, normalize_terms=False, skip_ocr=skip_ocr)
    t = unwrap_lines(t)
    return t


# =============================================================================
# 2. 참고문헌 분리
# =============================================================================
BIB_TITLES = {
    "참고문헌", "참고 문헌", "인용문헌", "인용 문헌", "참고자료", "참고 자료",
    "문헌", "서지", "references", "bibliography", "works cited",
    "인용서지", "참고 서직", "참고서직"  # 추가
}

# 참고문헌 표지 패턴 (개선: 한국어 학술지 스타일 추가)
_REF_CUE_RE_LIST = [
    re.compile(r"\b(19|20)\d{2}[a-z]?\b"),
    re.compile(r"\bdoi\b\s*[:：]?\s*\S+", re.IGNORECASE),
    re.compile(r"https?://\S+", re.IGNORECASE),
    re.compile(r"\bpp?\.\s*\d+(-\d+)?\b", re.IGNORECASE),
    re.compile(r"\bvol\.?\s*\d+\b", re.IGNORECASE),
    re.compile(r"\bno\.?\s*\d+\b", re.IGNORECASE),
    re.compile(r"\([^)]*(19|20)\d{2}[^)]*\)"),
    # 한국어 학술지 스타일 추가
    re.compile(r"『[^』]+』"),  # 『안과밖』 같은 서명
    re.compile(r"「[^」]+」"),  # 「논문제목」
    re.compile(r"\d+권\s*\d*호?"),  # 15권 2호
    re.compile(r"\d+\s*[-~]\s*\d+(?:쪽|쨽)"),  # 123-456쪽/쨽
]

# 참고문헌 헤딩 패턴 (개선: 다양한 표기 인식)
_BIB_HEADING_RE = re.compile(
    r"^\s*("
    r"참고\s*문헌|인용\s*문헌|참고\s*자료|문헌|서지|인용\s*서지|"
    r"references?|bibliography|works\s*cited|cited\s*works|literature\s*cited"
    r")\s*[:：]?\s*$",
    re.IGNORECASE
)


def reference_score(text: str, max_lines: int = 120) -> float:
    """텍스트가 참고문헌일 가능성을 0~1로 추정."""
    if not text:
        return 0.0
    t = nfkc(text)
    lines = [ln.strip() for ln in t.split("\n") if ln.strip()]
    if not lines:
        return 0.0
    lines = lines[:max_lines]

    cue_hits = sum(1 for ln in lines if any(rx.search(ln) for rx in _REF_CUE_RE_LIST))
    cue_ratio = cue_hits / max(1, len(lines))
    return min(1.0, cue_ratio * 1.5)  # 보정


def split_references(text: str) -> Tuple[str, Optional[str], Dict[str, Any]]:
    """
    본문에서 참고문헌을 분리.
    Returns: (body_text, references_text or None, stats)
    """
    if not text:
        return "", None, {
            "ref_reason": "empty",
            "ref_start_idx": None,
            "n_lines": 0,
            "tail_score": None,
            "head_score": None,
            "consec": None,
            "tail_ratio": None,
            "tail_preview": "",
        }

    lines = text.split("\n")
    n = len(lines)
    stats = {
        "ref_reason": "none",
        "ref_start_idx": None,
        "n_lines": n,
        "tail_score": None,
        "head_score": None,
        "consec": None,
        "tail_ratio": None,
        "tail_preview": "",
    }

    # 1. 명시적 참고문헌 헤딩 찾기
    ref_start_idx = None
    for i, ln in enumerate(lines):
        if _BIB_HEADING_RE.match(ln.strip()):
            ref_start_idx = i
            break

    if ref_start_idx is not None:
        body = "\n".join(lines[:ref_start_idx]).strip()
        refs = "\n".join(lines[ref_start_idx:]).strip()
        stats["ref_reason"] = "heading"
        stats["ref_start_idx"] = ref_start_idx
        return body, refs, stats

    # 2. 헤딩 없으면 말미 25%가 참고문헌인지 보수적으로 확인 (과분리 방지)
    if n >= 60:
        tail_start = int(n * 0.75)
        tail_lines = [ln for ln in lines[tail_start:] if ln.strip()]
        head_lines = [ln for ln in lines[:tail_start] if ln.strip()]

        tail = "\n".join(tail_lines).strip()
        head = "\n".join(head_lines).strip()

        tail_score = reference_score(tail)
        head_score = reference_score(head)

        # 연속 cue hit(예: 연도/doi/url/pp./vol/no 등)이 충분히 많을 때만 split
        def max_consecutive_cues(ls: List[str]) -> int:
            mx = 0
            cur = 0
            for ln in ls:
                hit = any(rx.search(ln) for rx in _REF_CUE_RE_LIST)
                if hit:
                    cur += 1
                    mx = max(mx, cur)
                else:
                    cur = 0
            return mx

        consec = max_consecutive_cues(tail_lines[:120])

        # tail이 전체에서 너무 큰 비중이면(부록/주석 등) split하지 않음
        tail_ratio = len(tail) / max(1, len(head) + len(tail))

        stats["tail_score"] = tail_score
        stats["head_score"] = head_score
        stats["consec"] = consec
        stats["tail_ratio"] = tail_ratio
        stats["tail_preview"] = "\n".join(tail_lines[-8:])

        if (
            tail_score >= 0.45
            and head_score <= 0.18
            and consec >= 5
            and tail_ratio <= 0.40
            and len(head) >= 800
        ):
            stats["ref_reason"] = "tail_heuristic"
            return head, tail, stats

    return text, None, stats


# =============================================================================
# 3. 문단 병합 청킹
# =============================================================================
def paragraph_merge_chunking(
    text: str,
    tokenizer,
    target_tokens: int = 240,
    max_tokens: int = 320,
    min_tokens: int = 80,
    overlap_paras: int = 1,
) -> List[Dict[str, Any]]:
    """
    문단(빈줄) 기반으로 청크 생성.
    """
    if not text:
        return []

    # 문단 분리
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    if not paras:
        return []
    DROP_BELOW_TOKENS = 60  # 이보다 짧은 청크는 토픽 신호가 약해 드랍/병합 권장

    def tok_len(s: str) -> int:
        return len(tokenizer.encode(s, add_special_tokens=False))

    _SENT_BOUNDARY_RE = re.compile(
        r"(?<=[\.\!\?])\s+(?=[\"”’\)\]\}]*[A-Za-z가-힣0-9])"
    )

    def split_sentences(text: str) -> List[str]:
        t = re.sub(r"\s+", " ", text).strip()
        if not t:
            return []
        sents = _SENT_BOUNDARY_RE.split(t)
        return [s.strip() for s in sents if s.strip()]

    def split_by_tokens(p: str) -> List[str]:
        ids = tokenizer.encode(p, add_special_tokens=False)
        parts: List[str] = []
        for start in range(0, len(ids), max_tokens):
            chunk_ids = ids[start:start + max_tokens]
            chunk_text = tokenizer.decode(chunk_ids, skip_special_tokens=True).strip()
            if chunk_text:
                parts.append(chunk_text)
        return parts

    def split_long_paragraph(p: str) -> List[str]:
        """단일 문단이 max_tokens를 초과할 때 문장 기반으로 분할."""
        if tok_len(p) <= max_tokens:
            return [p]

        sents = split_sentences(p)
        if len(sents) <= 1:
            return split_by_tokens(p)

        parts: List[str] = []
        buf: List[str] = []

        for s in sents:
            if tok_len(s) > max_tokens:
                if buf:
                    parts.append(" ".join(buf).strip())
                    buf = []
                parts.extend(split_by_tokens(s))
                continue

            cand = (" ".join(buf + [s])).strip()
            if tok_len(cand) <= max_tokens:
                buf.append(s)
                if tok_len(cand) >= target_tokens:
                    parts.append(" ".join(buf).strip())
                    buf = []
            else:
                if buf:
                    parts.append(" ".join(buf).strip())
                buf = [s]

        if buf:
            parts.append(" ".join(buf).strip())

        return parts

    chunks: List[Dict[str, Any]] = []
    i = 0
    n = len(paras)

    while i < n:
        acc: List[str] = []
        j = i

        while j < n:
            cand = "\n\n".join(acc + [paras[j]]) if acc else paras[j]
            if not acc and tok_len(paras[j]) > max_tokens:
                # 단일 문단이 너무 길면 토큰 기준으로 분할
                for part in split_long_paragraph(paras[j]):
                    tl_part = tok_len(part)
                    if tl_part >= min_tokens or not chunks:
                        chunks.append({"text": part, "token_len": tl_part})
                j += 1
                acc = []
                break
            if tok_len(cand) <= max_tokens:
                acc.append(paras[j])
                if tok_len(cand) >= target_tokens:
                    j += 1
                    break
                j += 1
            else:
                break

        if acc:
            chunk_text = "\n\n".join(acc).strip()
            tl = tok_len(chunk_text)
            if tl >= min_tokens:
                chunks.append({"text": chunk_text, "token_len": tl})
            else:
                # 너무 짧으면 다음 문단을 붙이거나(가능하면) 이전 청크에 병합하고,
                # 매우 짧은 청크는 드랍하여 토픽 품질(잡음)을 줄인다.
                if tl < DROP_BELOW_TOKENS:
                    # 1) 다음 문단과 병합 시도
                    if j < n:
                        merged = (chunk_text + "\n\n" + paras[j]).strip()
                        ml = tok_len(merged)
                        if ml <= max_tokens and ml >= min_tokens:
                            chunks.append({"text": merged, "token_len": ml})
                            j += 1
                            # 병합 성공
                        else:
                            # 2) 이전 청크에 병합 시도
                            if chunks:
                                prev = chunks[-1]["text"]
                                merged2 = (prev + "\n\n" + chunk_text).strip()
                                ml2 = tok_len(merged2)
                                if ml2 <= max_tokens:
                                    chunks[-1] = {"text": merged2, "token_len": ml2}
                            # 3) 그래도 안되면 드랍
                    else:
                        # 마지막 조각이 너무 짧으면 이전 청크에 병합 시도 후 드랍
                        if chunks:
                            prev = chunks[-1]["text"]
                            merged2 = (prev + "\n\n" + chunk_text).strip()
                            ml2 = tok_len(merged2)
                            if ml2 <= max_tokens:
                                chunks[-1] = {"text": merged2, "token_len": ml2}
                    # DROP
                else:
                    # DROP_BELOW_TOKENS 이상이면(짧지만) 남길 수 있으나, 가능하면 병합 우선
                    if j < n:
                        merged = (chunk_text + "\n\n" + paras[j]).strip()
                        ml = tok_len(merged)
                        if ml <= max_tokens and ml >= min_tokens:
                            chunks.append({"text": merged, "token_len": ml})
                            j += 1
                        else:
                            chunks.append({"text": chunk_text, "token_len": tl})
                    else:
                        chunks.append({"text": chunk_text, "token_len": tl})

        if j <= i:
            i += 1
        else:
            i = max(i + 1, j - overlap_paras)

    return chunks


# =============================================================================
# 4. Paper 데이터 클래스
# =============================================================================
@dataclass
class Paper:
    paper_id: str
    year: Optional[int] = None
    issue_no: Optional[int] = None
    issue_role: Optional[str] = None
    corner_tag: Optional[str] = None
    corner_tag_norm: Optional[str] = None
    title: Optional[str] = None
    authors: Optional[str] = None
    text: str = ""
    text_clean: Optional[str] = None


def load_papers(path: Path) -> List[Paper]:
    papers = []
    with path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f, start=1):
            if not line.strip():
                continue
            d = json.loads(line)
            pid = str(d.get("paper_id") or "").strip()
            if not pid:
                pid = f"paper_{idx:04d}"
            papers.append(Paper(
                paper_id=pid,
                year=d.get("year"),
                issue_no=d.get("issue_no"),
                issue_role=d.get("issue_role"),
                corner_tag=d.get("corner_tag"),
                corner_tag_norm=d.get("corner_tag_norm"),
                title=d.get("title"),
                authors=d.get("authors"),
                text=d.get("text", ""),
                text_clean=d.get("text_clean"),
            ))
    return papers


# =============================================================================
# 5. 메인 처리
# =============================================================================
def process_paper(
    paper: Paper,
    tokenizer,
    target_tokens: int,
    max_tokens: int,
    min_tokens: int,
    overlap_paras: int,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    단일 논문 처리: 정제 → 참고문헌 분리 → 청킹
    Returns: (chunks_list, report_row)
    """
    # 텍스트 선택 (text_clean 우선)
    # text_clean은 01_build_jsonl에서 이미 OCR 교정 적용됨 → 이중 교정 방지
    use_clean = bool(paper.text_clean)
    raw_text = paper.text_clean or paper.text or ""

    if not raw_text.strip():
        return [], {
            "paper_id": paper.paper_id,
            "year": paper.year,
            "issue_role": paper.issue_role,
            "title": paper.title,
            "text_len": 0,
            "body_len": 0,
            "refs_len": 0,
            "n_chunks": 0,
            "status": "empty_text",
            "ref_reason": "empty",
            "ref_start_idx": None,
            "n_lines": 0,
            "tail_score": None,
            "head_score": None,
            "consec": None,
            "tail_ratio": None,
            "tail_preview": "",
        }

    # 1. 전처리 (text_clean이면 OCR 교정 건너뜀)
    cleaned = preprocess_text(raw_text, skip_ocr=use_clean)

    # 2. 참고문헌 분리
    body, refs, ref_stats = split_references(cleaned)

    body_len = len(body) if body else 0
    refs_len = len(refs) if refs else 0

    if not body or body_len < 100:
        return [], {
            "paper_id": paper.paper_id,
            "year": paper.year,
            "issue_role": paper.issue_role,
            "title": paper.title,
            "text_len": len(raw_text),
            "body_len": body_len,
            "refs_len": refs_len,
            "n_chunks": 0,
            "status": "body_too_short",
            **ref_stats,
        }

    # (Fast-path) 본문이 max_tokens 이하이면 그대로 1청크로 처리 (토픽 신호 보존)
    body_toks = len(tokenizer.encode(body, add_special_tokens=False))
    if body_toks <= max_tokens:
        chunk_rows = [{
            "paper_id": paper.paper_id,
            "chunk_id": "c01",
            "year": paper.year,
            "issue_no": paper.issue_no,
            "issue_role": paper.issue_role,
            "corner_tag_norm": paper.corner_tag_norm or normalize_corner_tag(paper.corner_tag or ""),
            "title": paper.title,
            "authors": paper.authors,
            "text": body,
            "token_len": body_toks,
        }]

        report = {
            "paper_id": paper.paper_id,
            "year": paper.year,
            "issue_role": paper.issue_role,
            "title": paper.title,
            "text_len": len(raw_text),
            "body_len": body_len,
            "refs_len": refs_len,
            "n_chunks": 1,
            "status": "ok",
            **ref_stats,
        }
        return chunk_rows, report

    # 3. 청킹
    chunks = paragraph_merge_chunking(
        text=body,
        tokenizer=tokenizer,
        target_tokens=target_tokens,
        max_tokens=max_tokens,
        min_tokens=min_tokens,
        overlap_paras=overlap_paras,
    )

    # 짧은 본문은 1개 청크로, 너무 길면 토큰 기준 분할
    if not chunks and body_len >= 50:
        ids = tokenizer.encode(body, add_special_tokens=False)
        if len(ids) <= max_tokens:
            chunks = [{"text": body, "token_len": len(ids)}]
        else:
            parts = []
            for start in range(0, len(ids), max_tokens):
                chunk_ids = ids[start:start + max_tokens]
                chunk_text = tokenizer.decode(chunk_ids, skip_special_tokens=True).strip()
                if chunk_text:
                    parts.append({"text": chunk_text, "token_len": len(chunk_ids)})
            chunks = parts

    # 청크 메타데이터 추가
    chunk_rows = []
    for c_idx, c in enumerate(chunks, start=1):
        chunk_rows.append({
            "paper_id": paper.paper_id,
            "chunk_id": f"c{c_idx:02d}",
            "year": paper.year,
            "issue_no": paper.issue_no,
            "issue_role": paper.issue_role,
            "corner_tag_norm": paper.corner_tag_norm or normalize_corner_tag(paper.corner_tag or ""),
            "title": paper.title,
            "authors": paper.authors,
            "text": c["text"],
            "token_len": c["token_len"],
        })

    report = {
        "paper_id": paper.paper_id,
        "year": paper.year,
        "issue_role": paper.issue_role,
        "title": paper.title,
        "text_len": len(raw_text),
        "body_len": body_len,
        "refs_len": refs_len,
        "n_chunks": len(chunk_rows),
        "status": "ok",
        **ref_stats,
    }

    return chunk_rows, report


def main():
    parser = argparse.ArgumentParser(
        description="papers.jsonl → chunks.jsonl 통합 전처리 (참고문헌 배제)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # 입출력
    parser.add_argument("--in-jsonl", type=str, default="data_interim/papers.jsonl",
                        help="입력 papers.jsonl 경로")
    parser.add_argument("--out-jsonl", type=str, default="data_interim/chunks.jsonl",
                        help="출력 chunks.jsonl 경로")
    parser.add_argument("--report-csv", type=str, default="data_interim/preprocess_report.csv",
                        help="처리 리포트 CSV 경로")
    parser.add_argument("--role-corner-report", type=str, default="data_interim/role_corner_report.csv",
                        help="코너/role 요약 리포트 CSV 경로")
    parser.add_argument("--references-report", type=str, default="data_interim/references_report.csv",
                        help="참고문헌 분리 진단 리포트 CSV 경로")
    parser.add_argument("--references-samples", type=str, default="data_interim/references_samples.jsonl",
                        help="참고문헌 과/미분리 샘플 JSONL 경로")
    parser.add_argument("--top-n", type=int, default=30,
                        help="코너/role 상위 N개 출력")

    # 토크나이저
    parser.add_argument("--model", type=str, default="dragonkue/multilingual-e5-small-ko",
                        help="토크나이저 모델 (임베딩 모델과 일치시킬 것)")

    # 청킹 설정
    parser.add_argument("--max-tokens", type=int, default=512,
                        help="청크 최대 토큰 수 (BERTopic 권장: 384~512)")
    parser.add_argument("--target-tokens", type=int, default=420,
                        help="청크 목표 토큰 수")
    parser.add_argument("--min-tokens", type=int, default=80,
                        help="청크 최소 토큰 수")
    parser.add_argument("--overlap-paras", type=int, default=1,
                        help="문단 오버랩 수")

    args = parser.parse_args()

    if not HAS_TRANSFORMERS:
        raise RuntimeError("transformers가 필요합니다: pip install transformers")

    # BERTopic 모델 입력 길이 안전장치
    if args.max_tokens > 512:
        print(f"[WARNING] max_tokens({args.max_tokens})가 512를 초과하여 512로 조정됩니다.")
        args.max_tokens = 512
    if args.target_tokens >= args.max_tokens:
        args.target_tokens = max(80, int(args.max_tokens * 0.7))
        print(f"[WARNING] target_tokens가 max_tokens 이상이라 {args.target_tokens}로 조정됩니다.")

    # 토크나이저 로드
    print(f"[INFO] 토크나이저 로딩: {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)

    # 입출력 경로
    in_path = Path(args.in_jsonl)
    out_path = Path(args.out_jsonl)
    report_path = Path(args.report_csv)
    role_corner_report_path = Path(args.role_corner_report)
    references_report_path = Path(args.references_report)
    references_samples_path = Path(args.references_samples)

    out_path.parent.mkdir(parents=True, exist_ok=True)

    if not in_path.exists():
        print(f"[ERROR] 입력 파일이 없습니다: {in_path}")
        print("  먼저 python src/01_build_jsonl.py를 실행하세요.")
        return

    # 데이터 로드
    print(f"[INFO] papers.jsonl 로딩: {in_path}")
    papers = load_papers(in_path)
    print(f"[INFO] 총 {len(papers)}개 논문 로드됨")

    # 처리
    all_chunks: List[Dict[str, Any]] = []
    reports: List[Dict[str, Any]] = []

    for paper in papers:
        chunks, report = process_paper(
            paper=paper,
            tokenizer=tokenizer,
            target_tokens=args.target_tokens,
            max_tokens=args.max_tokens,
            min_tokens=args.min_tokens,
            overlap_paras=args.overlap_paras,
        )
        all_chunks.extend(chunks)
        reports.append(report)

    # 출력
    with out_path.open("w", encoding="utf-8") as f:
        for chunk in all_chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    pd.DataFrame(reports).to_csv(report_path, index=False, encoding="utf-8-sig")

    # role/corner 리포트
    role_counter = Counter()
    corner_raw_counter = Counter()
    corner_norm_counter = Counter()
    corner_unknown_counter = Counter()

    for p in papers:
        role = (p.issue_role or "").strip() or "(empty)"
        role_counter[role] += 1

        raw = (p.corner_tag or "").strip() or "(empty)"
        corner_raw_counter[raw] += 1

        norm = (p.corner_tag_norm or "").strip()
        if not norm and p.corner_tag:
            norm = normalize_corner_tag(p.corner_tag)
        norm = norm or "(empty)"
        corner_norm_counter[norm] += 1

        if norm not in ISSUE_ROLE_MAP:
            corner_unknown_counter[norm] += 1

    role_corner_rows = []
    for label, counter, top_n in (
        ("issue_role", role_counter, args.top_n),
        ("corner_raw", corner_raw_counter, args.top_n),
        ("corner_norm", corner_norm_counter, args.top_n),
    ):
        for value, cnt in counter.most_common(top_n):
            role_corner_rows.append({"type": label, "value": value, "count": cnt})

    for value, cnt in corner_unknown_counter.most_common():
        role_corner_rows.append({"type": "corner_unknown", "value": value, "count": cnt})

    role_corner_report_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(role_corner_rows).to_csv(role_corner_report_path, index=False, encoding="utf-8-sig")

    # 참고문헌 분리 진단 리포트
    refs_df = pd.DataFrame(reports)
    ref_cols = [
        "paper_id", "title", "issue_role",
        "body_len", "refs_len", "ref_reason",
        "tail_score", "head_score", "consec", "tail_ratio",
        "tail_preview",
    ]
    refs_df = refs_df[[c for c in ref_cols if c in refs_df.columns]]
    references_report_path.parent.mkdir(parents=True, exist_ok=True)
    refs_df.to_csv(references_report_path, index=False, encoding="utf-8-sig")

    # 과분리/미분리 샘플 자동 추출
    over_samples = []
    under_samples = []
    for r in reports:
        refs_len = r.get("refs_len", 0) or 0
        tail_score = r.get("tail_score")
        head_score = r.get("head_score")
        consec = r.get("consec")
        tail_ratio = r.get("tail_ratio")
        reason = r.get("ref_reason")

        if refs_len > 0 and reason == "tail_heuristic":
            if (tail_score is not None and tail_score < 0.45) or (consec is not None and consec < 5) or (tail_ratio is not None and tail_ratio > 0.40):
                over_samples.append(r)

        if refs_len == 0 and tail_score is not None and consec is not None and tail_ratio is not None:
            if tail_score >= 0.45 and consec >= 5 and tail_ratio <= 0.50:
                under_samples.append(r)

    references_samples_path.parent.mkdir(parents=True, exist_ok=True)
    with references_samples_path.open("w", encoding="utf-8") as f:
        for r in over_samples[:50]:
            f.write(json.dumps({"type": "over_split", **r}, ensure_ascii=False) + "\n")
        for r in under_samples[:50]:
            f.write(json.dumps({"type": "under_split", **r}, ensure_ascii=False) + "\n")

    # 요약
    df = pd.DataFrame(reports)
    total_papers = len(papers)
    total_chunks = len(all_chunks)
    ok_papers = len(df[df["status"] == "ok"])
    empty_papers = len(df[df["status"] == "empty_text"])
    short_papers = len(df[df["status"] == "body_too_short"])
    avg_chunks = df[df["n_chunks"] > 0]["n_chunks"].mean() if len(df[df["n_chunks"] > 0]) else 0

    # 참고문헌 분리 통계
    refs_found = len(df[df["refs_len"] > 0])
    avg_refs_len = df[df["refs_len"] > 0]["refs_len"].mean() if refs_found else 0
    
    # 청크 토큰 길이 통계
    chunk_token_lens = [c["token_len"] for c in all_chunks]
    avg_token_len = sum(chunk_token_lens) / len(chunk_token_lens) if chunk_token_lens else 0
    min_token_len = min(chunk_token_lens) if chunk_token_lens else 0
    max_token_len = max(chunk_token_lens) if chunk_token_lens else 0
    short_chunks = sum(1 for t in chunk_token_lens if t < args.min_tokens)

    print("\n" + "="*60)
    print("         02_prepare_chunks.py 실행 완료")
    print("="*60)
    print(f"\n[출력 파일]")
    print(f"  chunks.jsonl:          {out_path}")
    print(f"  preprocess_report.csv: {report_path}")
    print(f"  role_corner_report.csv: {role_corner_report_path}")
    print(f"  references_report.csv:  {references_report_path}")
    print(f"  references_samples.jsonl: {references_samples_path}")

    print(f"\n[논문 처리 결과]")
    print(f"  총 논문 수:        {total_papers}")
    print(f"  처리 성공:         {ok_papers} ({ok_papers/total_papers*100:.1f}%)")
    print(f"  빈 텍스트:         {empty_papers}")
    print(f"  본문 너무 짧음:    {short_papers}")

    print(f"\n[청크 생성 결과]")
    print(f"  총 청크 수:        {total_chunks}")
    print(f"  논문당 평균 청크:  {avg_chunks:.1f}")
    print(f"  평균 토큰 길이:    {avg_token_len:.0f}")
    print(f"  토큰 길이 범위:    {min_token_len} ~ {max_token_len}")
    print(f"  짧은 청크(<{args.min_tokens}): {short_chunks}")

    print(f"\n[참고문헌 분리]")
    print(f"  참고문헌 발견:     {refs_found}개 논문 ({refs_found/total_papers*100:.1f}%)")
    print(f"  평균 참고문헌 길이: {avg_refs_len:.0f}자")

    print(f"\n[청킹 설정]")
    print(f"  토크나이저:    {args.model}")
    print(f"  max_tokens:    {args.max_tokens}")
    print(f"  target_tokens: {args.target_tokens}")
    print(f"  min_tokens:    {args.min_tokens}")
    print(f"  overlap_paras: {args.overlap_paras}")
    
    # 품질 검증 및 경고
    warnings = []
    if empty_papers + short_papers > total_papers * 0.10:
        warnings.append(f"처리 실패 비율 {(empty_papers+short_papers)/total_papers*100:.1f}% - 원본 텍스트 품질 확인 필요")
    if avg_chunks < 2:
        warnings.append(f"평균 청크 수 {avg_chunks:.1f}개로 너무 적음 - 청킹 파라미터 조정 필요")
    if short_chunks > total_chunks * 0.15:
        warnings.append(f"짧은 청크 {short_chunks/total_chunks*100:.1f}% - 토픽 신호 약화 우려")
    if refs_found < total_papers * 0.30:
        warnings.append(f"참고문헌 인식률 {refs_found/total_papers*100:.1f}% - 참고문헌이 본문에 포함될 수 있음")
    
    if warnings:
        print(f"\n[⚠️  품질 경고]")
        for w in warnings:
            print(f"  - {w}")
    else:
        print(f"\n[✓ 품질 양호]")

    print(f"\n[다음 단계]")
    print("  python src/03_topic_modeling_bertopic.py --use_chunks")
    print("="*60)


if __name__ == "__main__":
    main()

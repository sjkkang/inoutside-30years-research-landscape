#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ocr_correction.py

PDF/OCR 텍스트 품질을 "논문 내용은 건드리지 않고" (형식/기호/오류만) 개선하기 위한
규칙 기반 교정 모듈입니다.

✅ 이 버전에서 강화한 포인트(실제 papers.jsonl에서 자주 발견되는 패턴 중심):
1) Unicode 정규화(NFKC): 한글 자모(쓴트) → 완성형(쓴트), 전각 공백/기호 → 표준화
2) Soft hyphen(U+00AD), Zero-width, 제어문자(BEL 등) 제거
3) PDF 추출 과정에서 생기는 Private Use Area(PUA) 문자 치환
   - U+F000(): 제목/도서명 표시용 따옴표로 쓰이는 경우가 많음 → 『...』 (짝이 맞을 때)
   - U+F0854(󰡔), U+F0855(󰡕): 일본어 『...』 괄호로 쓰임 → 『...』
   - U+F85E(): '·' 중점(정치·미학·문화)
   - U+F53A(): '한' (한글 프로그램)
   - U+F537(): '하' (사용하던/사용하며/…하야)
   - U+EA0B: '꿈' (정오표 표기에서 확인된 경우)
4) (옵션) 페이지 번호/중복 헤더 라인 제거(strip_page_artifacts)

사용법(모듈):
    from ocr_correction import correct_ocr_errors
    cleaned = correct_ocr_errors(raw_text)

사용법(CLI):
    # 기존 jsonl의 text 필드를 교정해서 새 파일로 저장
    python src/ocr_correction.py --input data_interim/papers.jsonl --output data_interim/papers_corrected.jsonl

    # 의심 문자(특수/PUA/제어문자) 빈도 리포트 생성
    python src/ocr_correction.py --scan data_interim/papers.jsonl --field text --scan_out data_interim/ocr_char_report.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import unicodedata
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union

# =============================================================================
# 1) 확정적 교체 사전 (OCR 오류 → 올바른 표현)
#    - "의미를 바꾸지 않는" 수준의 안전한 치환만 여기에 둡니다.
# =============================================================================
OCR_REPLACEMENT_MAP: Dict[str, str] = {
    # ㄱ/ㄲ/ㅋ 혼동
    "꼬육": "교육",
    "괴육": "교육",
    "거획": "기획",
    "기픽": "기획",
    "거회": "기회",

    # ㄷ/ㄸ/ㅌ 혼동
    "이테옴로기": "이데올로기",
    "이떼올로기": "이데올로기",
    "이데옳로기": "이데올로기",
    "이떼오로기": "이데올로기",

    # ㅎ/ㄱ 혼동
    "문헉": "문학",
    "운학": "문학",
    "의미흔": "의미론",

    # ㅂ/ㅍ 혼동
    "비펑": "비평",
    "비영": "비평",

    # 기타 OCR 오류
    "분썩": "분석",
    "언구": "연구",
    "논뮨": "논문",
    "특칩": "특집",
    "서펑": "서평",
    "쟁첨": "쟁점",

    # 코너/헤더 자주 발생 오류
    "기톡영화평": "기록영화평",
    "기폭영화평": "기록영화평",
    "기륙영화평": "기록영화평",
    "기록염상뮬": "기록영상물",
    "기록영상움": "기록영상물",
    "기록염상물": "기록영상물",
    "기록영상뮬": "기록영상물",

    # 영문 고유명 오류(확인 사례)
    "Bliethedale": "Blithedale",

    # 영문 OCR 오류 (숫자/문자 혼동)
    "1iterature": "literature",
    "0f": "of",
    "1anguage": "language",
}

# =============================================================================
# 2) 정규식 패턴 기반 교정 (반복 패턴)
# =============================================================================
OCR_REGEX_PATTERNS: List[Tuple[re.Pattern, str]] = [
    # 숫자 1과 소문자 l 혼동 (영문 맥락)
    (re.compile(r"\b1iterary\b"), "literary"),
    (re.compile(r"\b1anguage\b"), "language"),
    (re.compile(r"\b1inguistic\b"), "linguistic"),

    # 숫자 0과 소문자 o 혼동
    (re.compile(r"\b0f\b"), "of"),
    (re.compile(r"\b0n\b"), "on"),

    # 한글 반복 패턴
    (re.compile(r"이데을로기"), "이데올로기"),
    (re.compile(r"이데오로기"), "이데올로기"),

    # OCR 잡음: 라틴 단어 내부/말미의 ]/} 제거 (Fo], Way} 등)
    (re.compile(r"([A-Za-z])[\]\}]+(?=[A-Za-z])"), r"\1"),
    (re.compile(r"([A-Za-z])[\]\}]+\b"), r"\1"),
]

# =============================================================================
# 3) PDF 텍스트 추출(특히 KCI/스캔 PDF)에서 등장하는 PUA 문자 처리
# =============================================================================
PUA_QUOTE = "\uf000"          #  : 책/논문 제목 표시로 쓰이는 경우가 많음
PUA_JP_OPEN = "\U000f0854"    # 󰡔 : 일본어 『 (open)
PUA_JP_CLOSE = "\U000f0855"   # 󰡕 : 일본어 』 (close)

# 단일 문자 치환(의미 보존 수준에서 "확정"할 수 있는 것만)
PUA_SIMPLE_MAP: Dict[str, str] = {
    "\uf85e": "·",   #  : 중점(정치·미학·문화)
    "\uf53a": "한",  #  : '한' (한글)
    "\uf537": "하",  #  : '하' (사용하던/사용하며)
    "\uea0b": "꿈",  # 정오표에서 '꿈'으로 지시된 경우
    "ㆍ": "·",
    "∙": "·",
    "・": "·",
}

# 나머지 PUA는 "공백"으로 치환(의미 있는 글자가 아닌 경우가 대다수)
PUA_ANY_RE = re.compile(
    r"[\uE000-\uF8FF]"
    r"|[\U000F0000-\U000FFFFD]"
    r"|[\U00100000-\U0010FFFD]"
)

# =============================================================================
# 4) 텍스트 정규화/노이즈 제거용 정규식
# =============================================================================
CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff]")
SOFT_HYPHEN = "\u00ad"  # U+00AD

# "단독 자모" (ㄱ-ㅎ, ㅏ-ㅣ) 제거: 완성형으로 합쳐지지 못한 쓰레기 토큰 방지
SINGLE_JAMO_TOKEN_RE = re.compile(r"(?<=\s)[ㄱ-ㅎㅏ-ㅣ](?=\s)")
# =============================================================================
# 4-1) PDF 파싱/줄바꿈 분절 복원 (단어가 줄바꿈으로 잘리는 문제)
# =============================================================================
# (안전) 하이픈 + 줄바꿈으로 잘린 단어: trans-\nlation -> translation
HYPHEN_LINEBREAK_RE = re.compile(r"([0-9A-Za-z가-힣])\-\n\s*([0-9A-Za-z가-힣])")

# (보수) 한글 고유명사/용어가 줄바꿈으로 분절된 케이스: 윌리\n엄스 -> 윌리엄스
# - 앞 2~4글자 + 뒤 1~4글자
KOREAN_SPLIT_LINEBREAK_RE = re.compile(r"([가-힣]{2,4})\n([가-힣]{1,4})")

# (보수) 영문 단어가 줄바꿈으로 분절된 케이스(하이픈 없이): trans\nlation -> translation
# - 오른쪽이 소문자로 시작하는 경우만(헤더/문장 시작 오결합 방지)
LATIN_SPLIT_LINEBREAK_RE = re.compile(r"([A-Za-z]{2,})\n([a-z]{2,})")

# 붙이면 위험한 조사/어미(왼쪽 끝) / 오른쪽 시작(조사) 후보
_KO_BAD_LEFT_END = {
    "은", "는", "이", "가", "을", "를", "에", "의", "와", "과", "도", "만", "로", "으로", "에서", "까지", "부터", "처럼", "보다", "등"
}
_KO_BAD_RIGHT_START = {
    "은", "는", "이", "가", "을", "를", "에", "의", "와", "과", "도", "만", "로", "으로", "에서", "까지", "부터"
}
# =============================================================================
# 5) (옵션) 페이지 번호/중복 헤더 제거
# =============================================================================
PAGE_NUMBER_ONLY_RE = re.compile(r"^\s*\d{1,4}\s*$")
# 예: "4  책머리에" 같은 페이지 헤더(숫자+짧은 코너명)
PAGE_NUM_PLUS_WORD_RE = re.compile(r"^\s*(\d{1,4})\s+([가-힣]{1,20})\s*$")
PAGE_NUM_PLUS_HEADER_RE = re.compile(r"^\s*(\d{1,4})\s+(.{1,60})\s*$")
HEADER_COLON_RE = re.compile(
    r"^(특집|논문|서평|시평|대담|기획|연작기획|쟁점|동향|해외동향|번역점검|강의노트|포커스|재조명|문학과 영화|문화비평|비평읽기|기록영화평|이론과쟁점|새로 읽는 고전|새로 읽는 비평)\s*[:：].{0,30}$"
)

LIKELY_HEADER_WORDS = {
    "책머리에",
    "특집",
    "논문",
    "서평",
    "시평",
    "기획",
    "연작기획",
    "쟁점",
    "동향",
    "해외동향",
    "번역점검",
    "번역을 짚어본다",
    "강의노트",
    "포커스",
    "재조명",
    "대담",
    "좌담",
    "특별대담",
    "특별좌담",
    "특별기고",
    "특별집담",
    "특별기획",
    "기념기고",
    "독자마당",
    "문학과 영화",
    "문화비평",
    "비평읽기",
    "기록영화평",
    "이론과쟁점",
    "새로 읽는 고전",
    "새로 읽는 비평",
}

# =============================================================================
# 유틸
# =============================================================================
def _unicode_name_safe(ch: str) -> str:
    try:
        return unicodedata.name(ch)
    except ValueError:
        return "UNNAMED"

def normalize_unicode(text: str) -> str:
    """Unicode 정규화 + 제어문자/ZW/soft-hyphen 제거."""
    if not text:
        return text

    # line ending 통일
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # 제거: soft hyphen / zero-width / control chars
    if SOFT_HYPHEN in text:
        text = text.replace(SOFT_HYPHEN, "")
    text = ZERO_WIDTH_RE.sub("", text)
    text = CONTROL_CHARS_RE.sub("", text)

    # 공백류 정규화(NBSP 포함)
    text = text.replace("\u00a0", " ")

    # NFKC로 전각/자모/특수기호 표준화 (한글 자모 → 완성형 포함)
    text = unicodedata.normalize("NFKC", text)
    return text

def _replace_pua_pairs(text: str) -> str:
    """
    PUA로 들어간 따옴표/괄호를 짝이 맞을 때 『...』로 복원.
    """
    if not text:
        return text

    # 1) 일본어 괄호: open/close가 구분되어 있는 케이스
    if (PUA_JP_OPEN in text) or (PUA_JP_CLOSE in text):
        pattern = re.escape(PUA_JP_OPEN) + r"(.*?)" + re.escape(PUA_JP_CLOSE)
        text = re.sub(pattern, r"『\1』", text, flags=re.DOTALL)
        text = text.replace(PUA_JP_OPEN, "『").replace(PUA_JP_CLOSE, "』")

    # 2) 동일 문자로 open/close가 모두 표시되는 케이스(U+F000)
    if PUA_QUOTE in text:
        pattern = re.escape(PUA_QUOTE) + r"(.*?)" + re.escape(PUA_QUOTE)
        text = re.sub(pattern, r"『\1』", text, flags=re.DOTALL)
        # 남은 단독 표식은 제거(의미 없는 경우가 대부분)
        text = text.replace(PUA_QUOTE, "")

    return text

def strip_page_artifacts(text: str) -> str:
    """
    페이지 번호/중복 헤더 등 "논문 본문이 아닌" 라인을 제거.
    - 안전하게: (1) 숫자만 있는 라인, (2) 숫자+짧은 코너명 라인, (3) 연속 중복 라인
    """
    if not text:
        return text

    out_lines: List[str] = []
    prev_line_stripped: Optional[str] = None

    for line in text.splitlines():
        raw = line
        s = line.strip()

        # 빈 줄은 유지 (문단 경계로 활용)
        if not s:
            out_lines.append("")
            prev_line_stripped = None
            continue

        # (1) 페이지 번호만 있는 라인 제거 (예: "256")
        if PAGE_NUMBER_ONLY_RE.match(s):
            continue

        # (2) "4  책머리에" 같은 헤더 제거
        m = PAGE_NUM_PLUS_WORD_RE.match(s)
        if m:
            word = m.group(2)
            if word in LIKELY_HEADER_WORDS:
                continue

        # (2-2) "12  특집: ..." 같이 번호+코너+제목 형태 제거
        m2 = PAGE_NUM_PLUS_HEADER_RE.match(s)
        if m2:
            header_text = m2.group(2)
            if any(k in header_text for k in LIKELY_HEADER_WORDS):
                continue

        # (2-3) "특집: ..." 같은 짧은 헤더 라인 제거(보수적)
        if HEADER_COLON_RE.match(s):
            if all(x not in s for x in ("(", ")", "「", "」", "『", "』")):
                continue

        # (3) 연속 중복 라인 제거 (짧은 라인만)
        if prev_line_stripped is not None and s == prev_line_stripped and len(s) <= 80:
            continue

        out_lines.append(raw)
        prev_line_stripped = s

    cleaned = "\n".join(out_lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned


# =============================================================================
# 하이픈+줄바꿈/단어 분절 복원 유틸
# =============================================================================

def fix_hyphenated_linebreaks(text: str) -> str:
    """하이픈+줄바꿈으로 잘린 단어를 복원.

    예: trans-\nlation -> translation, 윌리-\n엄스 -> 윌리엄스
    """
    if not text:
        return text
    return HYPHEN_LINEBREAK_RE.sub(r"\1\2", text)


def heal_split_words_conservative(text: str) -> str:
    """줄바꿈으로 분절된 단어를 '보수적으로' 이어붙인다.

    목표: PDF 파싱에서 '윌리\n엄스'처럼 단어가 찢어져 '윌리 엄스'로 토큰화되는 문제를 완화.

    안전장치:
      - 빈 줄(문단 경계)은 건드리지 않음
      - 한글은 2~4 + 1~4 조각만 후보
      - 왼쪽 끝/오른쪽 시작이 조사/어미처럼 보이면 결합하지 않음
      - 영문은 오른쪽이 소문자로 시작하는 경우만 결합(헤더/문장 시작 오결합 방지)
    """
    if not text:
        return text

    # 1) 빈 줄(문단 경계)을 보호하기 위해 임시 토큰으로 치환
    sentinel = "\n<PARA_BREAK>\n"
    t = re.sub(r"\n\s*\n", sentinel, text)

    # 2) 영문 분절(하이픈 없이) 복원: trans\nlation -> translation
    t = LATIN_SPLIT_LINEBREAK_RE.sub(r"\1\2", t)

    # 3) 한글 분절 복원(보수 규칙)
    def _ko_join(m: re.Match) -> str:
        left = m.group(1)
        right = m.group(2)
        # 조사/어미로 끝나거나 조사로 시작하면 결합하지 않음
        if left[-1] in _KO_BAD_LEFT_END:
            return left + "\n" + right
        if right[0] in _KO_BAD_RIGHT_START:
            return left + "\n" + right
        return left + right

    t = KOREAN_SPLIT_LINEBREAK_RE.sub(_ko_join, t)

    # 4) 문단 경계 복원
    t = t.replace(sentinel, "\n\n")
    return t

# =============================================================================
# 편집거리 기반 퍼지 매칭(선택적) - 오교정 위험이 있어 기본 OFF
# =============================================================================
HIGH_FREQ_WORDS = {
    "교육", "이데올로기", "기획", "문학", "비평", "연구", "분석", "이론",
    "특집", "논문", "서평", "쟁점", "토론", "번역", "비판", "해석",
    "텍스트", "담론", "주체", "역사", "사회", "문화", "정치", "경제",
    "페미니즘", "포스트모더니즘", "탈식민주의", "마르크스주의",
}

def levenshtein_distance(s1: str, s2: str) -> int:
    """두 문자열 간 편집거리 계산 (DP)."""
    if len(s1) < len(s2):
        return levenshtein_distance(s2, s1)
    if len(s2) == 0:
        return len(s1)

    prev_row = list(range(len(s2) + 1))
    for i, c1 in enumerate(s1):
        curr_row = [i + 1]
        for j, c2 in enumerate(s2):
            insertions = prev_row[j + 1] + 1
            deletions = curr_row[j] + 1
            substitutions = prev_row[j] + (c1 != c2)
            curr_row.append(min(insertions, deletions, substitutions))
        prev_row = curr_row
    return prev_row[-1]

def find_similar_word(word: str, threshold: int = 1) -> str:
    """편집거리 기반으로 유사 고빈도 단어 찾기 (threshold=1 권장)."""
    if word in HIGH_FREQ_WORDS:
        return word

    best_match = None
    best_distance = threshold + 1

    for correct_word in HIGH_FREQ_WORDS:
        if abs(len(word) - len(correct_word)) > threshold:
            continue
        dist = levenshtein_distance(word, correct_word)
        if dist <= threshold and dist < best_distance:
            best_distance = dist
            best_match = correct_word

    return best_match if best_match else word

# =============================================================================
# 메인 교정 함수
# =============================================================================
def correct_ocr_errors(
    text: str,
    use_fuzzy: bool = False,
    strip_headers: bool = True,
    remove_single_jamo_tokens: bool = True,
    repair_linebreak_splits: bool = True,
) -> str:
    """
    OCR 오류 교정(규칙 기반)

    Args:
        text: 원본 텍스트
        use_fuzzy: 편집거리 기반 퍼지 매칭 사용 여부 (기본 False 권장)
        strip_headers: 페이지 번호/중복 헤더 제거 여부 (기본 True)
        remove_single_jamo_tokens: 단독 자모(ㄱ-ㅎ/ㅏ-ㅣ) 제거 여부 (기본 True)
        repair_linebreak_splits: 줄바꿈 분절(하이픈/단어 분절) 복원 여부 (기본 True)

    Returns:
        교정된 텍스트
    """
    if not text:
        return text

    # 0) 유니코드 정규화/노이즈 제거
    result = normalize_unicode(text)

    # 1) PUA 따옴표/괄호 복원 + 단일 PUA 치환
    result = _replace_pua_pairs(result)

    for wrong, correct in PUA_SIMPLE_MAP.items():
        if wrong in result:
            result = result.replace(wrong, correct)

    # 2) 확정적 사전 교체
    for wrong, correct in OCR_REPLACEMENT_MAP.items():
        if wrong in result:
            result = result.replace(wrong, correct)

    # 3) 정규식 패턴 교체
    for pattern, replacement in OCR_REGEX_PATTERNS:
        result = pattern.sub(replacement, result)

    # 4) 남은 PUA 문자 제거(공백으로)
    if PUA_ANY_RE.search(result):
        result = PUA_ANY_RE.sub(" ", result)

    # 5) 단독 자모 제거(옵션)
    if remove_single_jamo_tokens:
        result = SINGLE_JAMO_TOKEN_RE.sub(" ", result)

    # 6) (옵션) 페이지 번호/중복 헤더 제거
    if strip_headers:
        result = strip_page_artifacts(result)

    # 6-1) (옵션) 줄바꿈 분절 복원 (하이픈/분절 단어)
    if repair_linebreak_splits:
        result = fix_hyphenated_linebreaks(result)
        result = heal_split_words_conservative(result)

    # 7) 공백 정리
    result = re.sub(r"[ \t]+\n", "\n", result)      # 줄 끝 공백 제거
    result = re.sub(r"[ \t]{2,}", " ", result)      # 연속 공백 축약
    result = re.sub(r"\n{3,}", "\n\n", result).strip()

    # 8) (선택) 퍼지 매칭 - 매우 조심
    if use_fuzzy:
        words = re.findall(r"[가-힣]{2,6}", result)
        for word in set(words):
            corrected = find_similar_word(word, threshold=1)
            if corrected != word:
                result = result.replace(word, corrected)

    return result

# =============================================================================
# JSONL 유틸: 전체 파일 교정 / 스캔 리포트
# =============================================================================
def correct_jsonl_file(
    input_path: Union[str, Path],
    output_path: Union[str, Path],
    text_field: str = "text",
    use_fuzzy: bool = False,
    strip_headers: bool = True,
    repair_linebreak_splits: bool = True,
) -> None:
    """
    JSONL 파일 전체의 특정 텍스트 필드에 대해 OCR 교정을 수행.
    """
    input_path = Path(input_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    corrected_count = 0
    total_count = 0

    with input_path.open("r", encoding="utf-8") as fin, output_path.open("w", encoding="utf-8") as fout:
        for line in fin:
            if not line.strip():
                continue
            total_count += 1
            data = json.loads(line)

            original_text = data.get(text_field, "") or ""
            corrected_text = correct_ocr_errors(
                original_text,
                use_fuzzy=use_fuzzy,
                strip_headers=strip_headers,
                repair_linebreak_splits=repair_linebreak_splits,
            )

            if original_text != corrected_text:
                corrected_count += 1
                data[text_field] = corrected_text
                data["_ocr_corrected"] = True

            fout.write(json.dumps(data, ensure_ascii=False) + "\n")

    print(f"[DONE] 총 {total_count}개 문서 중 {corrected_count}개 교정됨")
    print(f"[OUT]  {output_path}")

def scan_suspicious_chars_jsonl(
    input_path: Union[str, Path],
    text_field: str = "text",
    out_csv: Optional[Union[str, Path]] = None,
) -> Dict[str, int]:
    """
    JSONL에서 "의심 문자" 빈도 스캔:
      - PUA
      - soft hyphen
      - zero-width
      - control chars
      - 한글 자모(호환 자모)
    """
    input_path = Path(input_path)
    counter: Dict[str, int] = {}

    def _add(ch: str, n: int = 1):
        counter[ch] = counter.get(ch, 0) + n

    with input_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            text = rec.get(text_field, "") or ""

            for ch in text:
                code = ord(ch)
                # PUA
                if (0xE000 <= code <= 0xF8FF) or (0xF0000 <= code <= 0xFFFFD) or (0x100000 <= code <= 0x10FFFD):
                    _add(ch)
                    continue
                # soft hyphen / zero width
                if ch == SOFT_HYPHEN:
                    _add(ch)
                    continue
                if ch in ("\u200b", "\u200c", "\u200d", "\ufeff"):
                    _add(ch)
                    continue
                # control chars (tab/newline 제외)
                if ("\x00" <= ch <= "\x1f" or ch == "\x7f") and ch not in ("\n", "\t"):
                    _add(ch)
                    continue
                # compatibility jamo
                if 0x3130 <= code <= 0x318F:
                    _add(ch)
                    continue

    if out_csv:
        out_csv = Path(out_csv)
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        rows = []
        for ch, cnt in sorted(counter.items(), key=lambda x: x[1], reverse=True):
            rows.append({
                "char": ch,
                "codepoint": f"U+{ord(ch):04X}",
                "count": cnt,
                "unicode_name": _unicode_name_safe(ch),
            })
        with out_csv.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["char", "codepoint", "count", "unicode_name"])
            w.writeheader()
            w.writerows(rows)
        print(f"[SCAN] wrote: {out_csv} (rows={len(rows)})")

    return counter

# =============================================================================
# CLI
# =============================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="OCR 오류 교정 + 의심 문자 스캔")
    parser.add_argument("--input", "-i", type=str, help="입력 JSONL 파일")
    parser.add_argument("--output", "-o", type=str, help="출력 JSONL 파일")
    parser.add_argument("--field", "-f", type=str, default="text", help="교정할 텍스트 필드명")
    parser.add_argument("--fuzzy", action="store_true", help="퍼지 매칭 사용(주의)")
    parser.add_argument("--no_strip_headers", action="store_true", help="페이지/헤더 제거를 하지 않음")
    parser.add_argument("--no_repair_linebreak_splits", action="store_true",
                        help="줄바꿈 분절(하이픈/단어 분절) 복원을 하지 않음")
    parser.add_argument("--scan", type=str, default="", help="의심 문자 스캔할 JSONL 경로")
    parser.add_argument("--scan_out", type=str, default="", help="스캔 결과 CSV 출력 경로")

    args = parser.parse_args()

    if args.scan:
        scan_suspicious_chars_jsonl(
            input_path=args.scan,
            text_field=args.field,
            out_csv=args.scan_out or None,
        )

    if args.input and args.output:
        correct_jsonl_file(
            input_path=args.input,
            output_path=args.output,
            text_field=args.field,
            use_fuzzy=args.fuzzy,
            strip_headers=not args.no_strip_headers,
            repair_linebreak_splits=not args.no_repair_linebreak_splits,
        )
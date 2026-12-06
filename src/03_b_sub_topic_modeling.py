#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
03_topic_modeling_bertopic.py

BERTopic을 사용하여 청크(chunks.jsonl) 또는 논문(papers.jsonl) 단위 토픽 모델링을 수행합니다.
02_prepare_chunks.py(청킹/전처리) 결과 또는 papers.jsonl을 입력으로 받아,
multilingual-e5-small-ko(E5) 임베딩을 주입(embeddings=...)하여 재현성 있게 반복 실행할 수 있도록 설계되었습니다.

입력:
    - data_interim/papers.jsonl (기본)
    - data_interim/chunks.jsonl

출력(런 디렉토리):
    - papers_with_topics.jsonl 또는 chunks_with_topics.jsonl 또는 sections_with_topics.jsonl
    - topic_summary.csv
    - topic_role_profile.csv
    - (옵션) bertopic_model/

실행 예:
    python src/03_topic_modeling_bertopic.py --use_papers --embedding_model dragonkue/multilingual-e5-small-ko --nr_topics none
"""

import argparse
import json
import re
import sys
import random
import os
import hashlib
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional

# ============================================================================
# 의존성 체크 (스크립트 실행 전 필수 패키지 확인)
# ============================================================================
def _check_dependencies():
    """필수 패키지 설치 여부 확인"""
    missing = []

    required_packages = [
        ("kiwipiepy", "kiwipiepy"),
        ("bertopic", "bertopic"),
        ("sentence_transformers", "sentence-transformers"),
        ("pandas", "pandas"),
        ("numpy", "numpy"),
        ("hdbscan", "hdbscan"),
        ("umap", "umap-learn"),
        ("sklearn", "scikit-learn"),
        ("tqdm", "tqdm"),
    ]

    for import_name, pkg_name in required_packages:
        try:
            __import__(import_name)
        except ImportError:
            missing.append(pkg_name)

    if missing:
        print("\n" + "=" * 60)
        print("필수 패키지가 설치되지 않았습니다!")
        print("=" * 60)
        print("\n누락된 패키지:")
        for pkg in missing:
            print(f"  - {pkg}")
        print("\n해결 방법:")
        print("  1. 가상환경 활성화: source .venv/bin/activate")
        print("  2. 의존성 설치:     pip install -r requirements.txt")
        print("  또는 개별 설치:")
        print(f"     pip install {' '.join(missing)}")
        print("=" * 60 + "\n")
        sys.exit(1)

# 스크립트를 "직접 실행"할 때만 의존성 체크 (import 시 sys.exit 방지)
if __name__ == "__main__":
    _check_dependencies()

import pandas as pd
import numpy as np

# BERTopic & related libraries (의존성 체크 완료)
from bertopic import BERTopic
from bertopic.vectorizers import ClassTfidfTransformer
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS
from umap import UMAP
from hdbscan import HDBSCAN
from tqdm import tqdm

def seed_everything(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.backends.cudnn.deterministic = True
    except ImportError:
        pass

# ----------------------------------------------------------------------------
# Korean Morphological Analyzer (Kiwipiepy)
# ----------------------------------------------------------------------------
from kiwipiepy import Kiwi
HAS_KIWI = True

# ----------------------------------------------------------------------------
# Stopwords & Preprocessing
# ----------------------------------------------------------------------------
# 코너별로 문서 내에서 제거할 단어 목록 (코너명 반복으로 인한 과적합 방지)
CORNER_STOPWORDS_MAP = {
    "번역점검": ["번역", "translation", "translator", "역자", "옮김"],
    "기획": ["기획"],
    "특집": ["특집"],
    "시평": ["시평"],
    "논문": ["논문"],
    "서평": ["서평"]
}

# 토픽 키워드에서 제거할 금지어(코너명/메타정보)
FORBIDDEN_KEYWORDS = {
    "특집", "쟁점", "번역", "번역점검", "참조", "서평", "시평", "기획", "논문", "동향",
    "연구동향", "해외동향", "책머리", "책머리에", "권두언", "창간사", "대담", "좌담",
    "포커스", "기록", "참관기", "재론", "반론", "재조명", "목차", "편집", "편집후기"
}

# 금지어 부분일치(복합어 제거용)
FORBIDDEN_KEYWORD_SUBSTRINGS = {
    "번역", "특집", "쟁점", "서평", "시평", "기획", "좌담", "대담", "점검", "연구회"
}

# 형용사화 접미사로 인해 '유토피아적' 같은 토큰이 키워드로 뜨는 것을 방지
DROP_XSN_SUFFIXES = {"적"}

# 고유명사+일반어(원작/작품/연구...) 형태의 2-gram은 고유명사 단독으로 축약
GENERIC_TAIL_WORDS = {
    "원작", "작품", "연구", "분석", "비평", "해석", "수용", "번역",
    "텍스트", "담론", "이론", "서사", "주제", "형상", "이미지",
}

# 표기 흔들림을 한 형태로 통일하고 싶을 때 여기에 추가
KEYWORD_ALIAS_MAP = {
    # 예) "윌리엄즈": "윌리엄스",
}

# Topic summary: number of raw keywords to export per topic
TOP_N_KEYWORDS_RAW = 50

def load_all_stopwords(stopwords_dir: str = "stopwords") -> set:
    """모든 불용어 파일을 읽어서 통합된 불용어 집합 반환"""
    stopwords_path = Path(stopwords_dir)
    if not stopwords_path.exists():
        # fallback: repo root의 stopwords/ 사용
        alt_path = Path(__file__).resolve().parent.parent / "stopwords"
        if alt_path.exists():
            stopwords_path = alt_path
    all_stopwords = set()

    # 기본 불용어 파일들
    stopword_files = [
        "core_korean_stopwords.txt",
        "academic_stopwords.txt",
        "noun_stopwords.txt",
        "domain_specific.txt"
    ]

    for filename in stopword_files:
        file_path = stopwords_path / filename
        if file_path.exists():
            file_stopwords = load_stopwords_file(file_path)
            all_stopwords.update(file_stopwords)
            print(f"[INFO] Loaded {len(file_stopwords)} stopwords from {filename}")
        else:
            print(f"[WARNING] Stopwords file not found: {file_path}")

    return all_stopwords

# 코너별 특화 불용어 (해당 코너의 텍스트에서만 제거할 단어)
# 예: '번역점검' 코너의 글들은 '번역'이라는 단어가 과다하게 등장하여 토픽을 왜곡하므로, 해당 코너 글에서만 '번역'을 제거.
CORNER_SPECIFIC_STOPWORDS = {
    "번역점검": ["번역"],
    # "기획": ["기획"], # 필요시 추가
}


def parse_csv_list(value: str) -> List[str]:
    if not value:
        return []
    parts = [p.strip() for p in value.split(",")]
    return [p for p in parts if p]

def preprocess_text(text: str, keep_english: bool = False) -> str:
    """각주, 참조마커, 페이지 번호 등 노이즈 제거"""
    if not text:
        return ""

    # 1. 각주 번호 패턴 제거: [1], [12], (1), (12), 1), 12) 등
    text = re.sub(r'\[\d+\]', ' ', text)
    text = re.sub(r'\(\d+\)', ' ', text)
    text = re.sub(r'\d+\)', ' ', text)

    # 2. 페이지 번호 패턴 (예: "p.123", "pp.45-67", "123쪽")
    text = re.sub(r'pp?\.\s*\d+[-–]?\d*', ' ', text)
    text = re.sub(r'\d+쪽', ' ', text)

    # 3. 인용 출처 패턴 (예: "(Smith, 2020)", "(김영희 2019)")
    text = re.sub(r'\([A-Za-z가-힣]+,?\s*\d{4}\)', ' ', text)

    # 4. URL 제거
    text = re.sub(r'https?://\S+', ' ', text)

    # 5. 특수문자 정리
    text = re.sub(r'[^\w\s가-힣a-zA-Z0-9]', ' ', text)

    # 5-1. 영어 토큰 제거(기본): 'the', 'of' 같은 불용어가 키워드로 남는 것을 원천 차단
    if not keep_english:
        text = re.sub(r'[A-Za-z]{2,}', ' ', text)

    # 6. 연속 공백 정리
    text = re.sub(r'\s+', ' ', text).strip()

    return text


def strip_korean_particles(text: str) -> str:
    """
    조사/어미 제거하며 어간만 남긴다.
    예: 백인의 -> 백인, 여성을 -> 여성, 학생들의 -> 학생
    """
    if not text:
        return ""
    words = text.split()
    cleaned_words = []

    # 조사/어미 패턴 (긴 것부터)
    particles = [
        '에서는', '로부터', '으로써', '에게서', '한테서', '이라는', '라는', '에서의', '으로의', '에게의',
        '로서의', '이라고', '라고', '이고', '이며', '은', '는', '이', '가', '을', '를', '에', '에서',
        '으로', '와', '과', '도', '만', '부터', '까지', '조차', '마저', '만큼', '뿐', '대로'
    ]
    suffixes = ['들']  # 접미사

    for word in words:
        if not re.match(r'^[가-힣]+$', word):
            cleaned_words.append(word)
            continue
        changed = True
        while changed:
            changed = False
            for p in sorted(particles, key=len, reverse=True):
                if word.endswith(p) and len(word) > len(p)+1:
                    word = word[:-len(p)]
                    changed = True
                    break
        for suf in suffixes:
            if word.endswith(suf) and len(word) > len(suf)+1:
                word = word[:-len(suf)]
        if len(word) >= 2:
            cleaned_words.append(word)
    return ' '.join(cleaned_words)


# Global Kiwi instance for normalization (lazy initialization)
_GLOBAL_KIWI = None

def get_global_kiwi():
    """Global Kiwi 인스턴스 반환 (싱글톤 패턴)"""
    global _GLOBAL_KIWI
    if _GLOBAL_KIWI is None and HAS_KIWI:
        _GLOBAL_KIWI = Kiwi()
    return _GLOBAL_KIWI


def normalize_noun(word: str, kiwi=None) -> Optional[str]:
    """
    조사가 붙은 단어에서 명사 원형을 추출합니다.
    NNG/NNP(명사) + XSN(접미사)를 결합하여 완전한 명사를 추출
    예: '남성성의' -> '남성성', '다양성을' -> '다양성', '여성을' -> '여성'

    비명사(동사, 부사, 대명사 등)는 None을 반환하여 필터링됩니다.
    예: '먹는' -> None, '혹은' -> None, '그가' -> None

    Args:
        word: 정규화할 단어
        kiwi: Kiwi 인스턴스 (없으면 global 사용)

    Returns:
        명사 원형 또는 None (명사가 아닌 경우)
    """
    if not word or len(word) < 2:
        return None

    kiwi = kiwi or get_global_kiwi()
    if not kiwi:
        # Kiwi 없으면 규칙 기반 fallback (명사 여부 판단 불가, 원본 반환)
        return _rule_based_normalize(word)

    try:
        tokens = kiwi.tokenize(word)

        # 첫 번째 토큰이 명사 관련 태그인지 확인
        # NNG: 일반명사, NNP: 고유명사
        # NNB(의존명사), NP(대명사)는 제외
        if not tokens or tokens[0].tag not in ('NNG', 'NNP'):
            return None  # 명사로 시작하지 않으면 제외

        # 명사 관련 태그들을 연속으로 결합
        # NNG: 일반명사, NNP: 고유명사, XSN: 접미사(파생접미사)
        # 예: '남성성' = '남성(NNG)' + '성(XSN)'
        noun_parts = []
        for token in tokens:
            if token.tag in ('NNG', 'NNP'):
                noun_parts.append(token.form)
                continue
            if token.tag == 'XSN':
                # '적'은 형용사화 접미사 → 키워드에서 제외 (유토피아적 → 유토피아)
                if token.form in DROP_XSN_SUFFIXES:
                    break
                noun_parts.append(token.form)
                continue
            # 조사(JKG, JKO 등)나 다른 태그를 만나면 종료
            break

        if noun_parts:
            result = ''.join(noun_parts)
            # 복수 접미사 '들' 정규화 (여성들 -> 여성)
            if result.endswith("들") and len(result) >= 3:
                result = result[:-1]
            return result if len(result) >= 2 else None

        return None
    except Exception:
        return None


def _rule_based_normalize(word: str) -> str:
    """Kiwi 없을 때 규칙 기반 조사 제거"""
    if not re.match(r'^[가-힣]+$', word):
        return word

    # 조사 패턴 (긴 것부터)
    particles = [
        '에서는', '로부터', '으로써', '에게서', '한테서', '이라는', '라는', '에서의', '으로의',
        '에게의', '로서의', '이라고', '라고', '이고', '이며', '들의', '들을', '들이', '들은',
        '은', '는', '이', '가', '을', '를', '에', '에서', '으로', '와', '과', '도',
        '만', '부터', '까지', '조차', '마저', '만큼', '뿐', '대로', '들'
    ]

    changed = True
    while changed:
        changed = False
        for p in sorted(particles, key=len, reverse=True):
            if word.endswith(p) and len(word) > len(p) + 1:
                word = word[:-len(p)]
                changed = True
                break

    return word if len(word) >= 2 else word


def normalize_keywords(keywords: List[str], kiwi=None, stopwords: Optional[set] = None) -> List[str]:
    """
    키워드 리스트를 '한글 명사/명사구'로 정규화 + 불용어/금지어 필터.
    - 2-gram(명사구) 허용
    - (고유명사+고유명사) 2-gram은 풀네임 유지
    - (고유명사+메타단어) 2-gram은 고유명사 단독으로 축약
    - 부분 고유명사(도스/패쏘스 등)는 풀네임 유지 시 제거
    """
    if not keywords:
        return []

    kiwi = kiwi or get_global_kiwi()
    stopwords = stopwords or set()

    normalized: List[str] = []
    seen: set = set()
    suppress_unigrams: set = set()

    def is_proper(word: str) -> bool:
        if not kiwi or not word:
            return False
        try:
            toks = kiwi.tokenize(word)
            return bool(toks) and toks[0].tag == 'NNP'
        except Exception:
            return False

    for kw in keywords:
        if not kw:
            continue

        kw_str = KEYWORD_ALIAS_MAP.get(str(kw).strip(), str(kw).strip())
        if not kw_str:
            continue

        norm_kw = None

        # 2-gram 처리
        if " " in kw_str:
            parts = [p for p in kw_str.split() if p]
            noun_parts = []
            proper_flags = []
            ok = True
            for p in parts:
                p = KEYWORD_ALIAS_MAP.get(p, p)
                n = normalize_noun(p, kiwi)
                if n is None:
                    ok = False
                    break
                noun_parts.append(n)
                proper_flags.append(is_proper(n))

            if not ok or not noun_parts:
                continue

            # 고유명사 + 고유명사 → 풀네임 유지
            if len(noun_parts) >= 2 and all(proper_flags):
                norm_kw = " ".join(noun_parts)
                suppress_unigrams.update(noun_parts)
            # 고유명사 + 일반 메타어 → 고유명사 단독
            elif proper_flags and proper_flags[0] and noun_parts[-1] in GENERIC_TAIL_WORDS:
                norm_kw = noun_parts[0]
            else:
                norm_kw = " ".join(noun_parts)
        else:
            norm_kw = normalize_noun(kw_str, kiwi)

        if not norm_kw:
            continue

        # 한글 명사/명사구만 허용
        if not re.fullmatch(r"[가-힣]+( [가-힣]+)*", norm_kw):
            continue

        if norm_kw in FORBIDDEN_KEYWORDS:
            continue
        if norm_kw in stopwords:
            continue
        if any(sub in norm_kw for sub in FORBIDDEN_KEYWORD_SUBSTRINGS):
            continue

        if norm_kw not in seen:
            # [규칙] '주의' 단독 키워드 억제:
            # (1) '생태 주의', '탈식민 주의' 등 '~ 주의' 2-gram/명사구가 존재하면
            # (2) '생태주의', '탈식민주의' 등 단일 토큰 '~주의'가 존재하면
            # '주의' 단독은 지나치게 일반적이므로 대표 키워드에서 제외한다.
            if " " in norm_kw:
                parts = norm_kw.split()
                if parts and parts[-1] == "주의":
                    suppress_unigrams.add("주의")
            else:
                # 단일 토큰이면서 '~주의' 형태(주의 단독 제외)
                if norm_kw != "주의" and len(norm_kw) >= 3 and norm_kw.endswith("주의"):
                    suppress_unigrams.add("주의")

            normalized.append(norm_kw)
            seen.add(norm_kw)

    # 풀네임 유지 시 부분 단어 제거
    if suppress_unigrams:
        normalized = [k for k in normalized if not (" " not in k and k in suppress_unigrams)]

    # [추가 안전장치] '~주의' 형태가 발견되어 suppress_unigrams에 '주의'가 들어간 경우
    # '주의' 단독이 어떤 이유로든 남아있으면 최종적으로 제거한다.
    if "주의" in suppress_unigrams:
        normalized = [k for k in normalized if k != "주의"]

    return normalized


class KiwiNounTokenizer:
    """Kiwipiepy 기반 명사 추출 토크나이저"""

    def __init__(self, stopwords: set = None, allow_english: bool = False):
        self.kiwi = get_global_kiwi()  # Global 인스턴스 공유
        # 기본값으로 빈 set을 사용하고, 외부에서 불용어를 전달받음
        self.stopwords = stopwords or set()
        self.name = "Kiwi" if self.kiwi else "None"
        self.allow_english = allow_english

        # 진행률 표시
        self._progress_enabled = False
        self._progress_total = 0
        self._progress_count = 0
        self._progress_every = 20
        self._progress_label = "TF-IDF"

        # 명사 태그: NNG(일반명사), NNP(고유명사)
        # NNB(의존명사), NP(대명사)는 제외
        self.noun_tags = {'NNG', 'NNP'}

    def enable_progress(self, total: int, label: str = "TF-IDF", every: int = 20):
        self._progress_enabled = True
        self._progress_total = max(0, int(total or 0))
        self._progress_count = 0
        self._progress_every = max(1, int(every or 20))
        self._progress_label = label or "TF-IDF"

    def disable_progress(self):
        self._progress_enabled = False
        self._progress_total = 0
        self._progress_count = 0

    def _tick_progress(self):
        # 100%를 초과하지 않도록 clamp
        if not self._progress_enabled or self._progress_total <= 0:
            return
        self._progress_count += 1

        # 너무 자주 출력하지 않음
        if (self._progress_count % self._progress_every) != 0 and self._progress_count != self._progress_total:
            return

        # CountVectorizer가 내부적으로 여러 번 호출할 수 있으므로, total을 넘지 않게 제한
        display_count = min(self._progress_count, self._progress_total)
        pct = (display_count / self._progress_total) * 100.0

        msg = f"[{self._progress_label}] {display_count}/{self._progress_total} ({pct:5.1f}%)"
        sys.stderr.write("\r" + msg)
        if display_count == self._progress_total:
            sys.stderr.write("\n")
        sys.stderr.flush()

    def __call__(self, text: str) -> List[str]:
        if not self.kiwi:
            # Fallback (Kiwi 미설치)
            tokens = [w for w in text.split() if len(w) >= 2 and w not in self.stopwords]
            self._tick_progress()
            return tokens

        try:
            # Kiwi 형태소 분석 + 명사 결합 로직 적용
            # normalize_noun과 유사하게 NNG/NNP + XSN(접미사)을 결합하여 복원
            result = self.kiwi.tokenize(text)
            tokens = []

            i = 0
            n = len(result)
            while i < n:
                token = result[i]
                tag = token.tag
                form = token.form

                # 1. 영문 처리
                if tag == 'SL':
                    if self.allow_english:
                        if len(form) >= 2 and form.lower() not in self.stopwords:
                            tokens.append(form.lower())
                    i += 1
                    continue

                # 2. 명사 처리 (NNG, NNP)
                if tag in ('NNG', 'NNP'):
                    # 접미사(XSN) 확인 및 결합
                    # 예: 남성(NNG) + 성(XSN) -> 남성성
                    combined_word = form
                    j = i + 1
                    while j < n:
                        next_token = result[j]
                        if next_token.tag == 'XSN':
                            combined_word += next_token.form
                            j += 1
                        else:
                            break

                    # 결합된 단어 (또는 단일 명사) 처리
                    # 복수 접미사 '들' 정규화 (여성들 -> 여성)
                    if combined_word.endswith("들") and len(combined_word) >= 3:
                        combined_word = combined_word[:-1]

                    if len(combined_word) >= 2 and combined_word not in self.stopwords:
                        # 숫자만 있는 경우 제외
                        if not combined_word.isdigit():
                            tokens.append(combined_word)

                    # 인덱스 이동
                    i = j
                    continue

                # 그 외 (동사, 형용사, 조사 등)은 스킵
                i += 1

            self._tick_progress()
            return tokens

        except Exception:
            # 에러 시 Fallback
            words = text.split()
            tokens = []
            for w in words:
                w_clean = re.sub(r'[^\w]', '', w)
                if len(w_clean) >= 2 and w_clean not in self.stopwords:
                    tokens.append(w_clean)
            self._tick_progress()
            return tokens


class ProgressRegexTokenizer:
    """정규식 기반 토크나이저(한글 2글자 이상) + 진행률 표시"""

    def __init__(self, stopwords: set = None):
        self.stopwords = stopwords or set()
        self.name = "Regex"
        self._progress_enabled = False
        self._progress_total = 0
        self._progress_count = 0
        self._progress_every = 50
        self._progress_label = "TF-IDF"

    def enable_progress(self, total: int, label: str = "TF-IDF", every: int = 50):
        self._progress_enabled = True
        self._progress_total = max(0, int(total or 0))
        self._progress_count = 0
        self._progress_every = max(1, int(every or 50))
        self._progress_label = label or "TF-IDF"

    def _tick(self):
        if not self._progress_enabled or self._progress_total <= 0:
            return
        self._progress_count += 1
        if (self._progress_count % self._progress_every) != 0 and self._progress_count != self._progress_total:
            return
        pct = min(100.0, (self._progress_count / self._progress_total) * 100.0)
        msg = f"[{self._progress_label}] {self._progress_count}/{self._progress_total} ({pct:5.1f}%)"
        sys.stderr.write("\r" + msg)
        if self._progress_count == self._progress_total:
            sys.stderr.write("\n")
        sys.stderr.flush()

    def __call__(self, text: str) -> List[str]:
        # 한글 2글자 이상만 추출
        tokens = re.findall(r"[가-힣]{2,}", text or "")
        if self.stopwords:
            tokens = [t for t in tokens if t not in self.stopwords]
        self._tick()
        return tokens


def load_stopwords_file(path: Path) -> set:
    if not path.exists():
        return set()
    words = set()
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            w = line.strip()
            if w and not w.startswith("#"):
                words.add(w)
    return words


def select_stopwords(stopwords: set, ratio: float, seed: int = 42) -> set:
    if ratio >= 1.0:
        return set(stopwords)
    if ratio <= 0.0:
        return set()
    items = sorted(stopwords)
    k = max(1, int(len(items) * ratio))
    rnd = random.Random(seed)
    sampled = rnd.sample(items, k)
    return set(sampled)


# ----------------------------------------------------------------------------
# Utils
# ----------------------------------------------------------------------------
def load_sections(jsonl_path: Path) -> List[Dict[str, Any]]:
    if not jsonl_path.exists():
        raise FileNotFoundError(f"{jsonl_path} 파일을 찾을 수 없습니다.")

    sections = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            sections.append(json.loads(line))
    return sections


def load_chunks(jsonl_path: Path) -> List[Dict[str, Any]]:
    if not jsonl_path.exists():
        raise FileNotFoundError(f"{jsonl_path} 파일을 찾을 수 없습니다.")
    chunks = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            chunks.append(json.loads(line))
    return chunks


def load_papers(jsonl_path: Path) -> List[Dict[str, Any]]:
    if not jsonl_path.exists():
        raise FileNotFoundError(f"{jsonl_path} 파일을 찾을 수 없습니다.")
    papers = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            papers.append(json.loads(line))
    return papers


def is_chunks_jsonl(jsonl_path: Path) -> bool:
    """입력 파일이 chunks.jsonl인지 간단히 판별"""
    if "chunk" in jsonl_path.name.lower():
        return True
    if not jsonl_path.exists():
        return False
    try:
        with jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                return "chunk_id" in rec or "token_len" in rec
    except Exception:
        return False
    return False


def is_papers_jsonl(jsonl_path: Path) -> bool:
    """입력 파일이 papers.jsonl인지 간단히 판별"""
    if "paper" in jsonl_path.name.lower():
        return True
    if not jsonl_path.exists():
        return False
    try:
        with jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                return "paper_id" in rec or "paper_info" in rec
    except Exception:
        return False
    return False


def save_jsonl(data: List[Dict], path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def _safe_write_text(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _slugify(s: str) -> str:
    s = (s or "").strip()
    s = re.sub(r"[^0-9A-Za-z._-]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    return s or "model"


def _compute_embedding_cache_key(
    embedding_model_name: str,
    train_ids: List[str],
    train_docs: List[str],
    extra: str = "",
    sample_chars: int = 200,
) -> str:
    """임베딩 캐시 키.

    전체 본문 해시는 비용이 커서, id + 길이 + 앞부분 샘플로 안정적으로 만든다.
    """
    h = hashlib.sha1()
    h.update((embedding_model_name or "").encode("utf-8"))
    h.update(b"\n")
    h.update((extra or "").encode("utf-8"))
    h.update(b"\n")
    for doc_id, doc in zip(train_ids, train_docs):
        h.update(str(doc_id).encode("utf-8"))
        h.update(b"\0")
        h.update(str(len(doc or "")).encode("utf-8"))
        h.update(b"\0")
        if doc:
            h.update((doc[:sample_chars]).encode("utf-8", errors="ignore"))
        h.update(b"\n")
    return h.hexdigest()


def _load_or_compute_embeddings(
    sentence_model: SentenceTransformer,
    embedding_model_name: str,
    train_ids: List[str],
    train_docs: List[str],
    cache_dir: Path,
    cache_extra: str,
    use_cache: bool,
    verbose: bool,
    batch_size: int,
    max_seq_length: int,
) -> np.ndarray:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_key = _compute_embedding_cache_key(
        embedding_model_name=embedding_model_name,
        train_ids=train_ids,
        train_docs=train_docs,
        extra=cache_extra,
    )
    model_slug = _slugify(embedding_model_name)
    npy_path = cache_dir / f"embeddings_{model_slug}_{cache_key}.npy"
    meta_path = cache_dir / f"embeddings_{model_slug}_{cache_key}.json"

    if use_cache and npy_path.exists() and meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if int(meta.get("count", -1)) == len(train_docs) and meta.get("model") == embedding_model_name:
                if verbose:
                    print(f"[CACHE] Using cached embeddings: {npy_path}")
                return np.load(npy_path)
        except Exception:
            pass

    if verbose:
        if use_cache:
            print(f"[CACHE] Computing embeddings (will be cached) in: {cache_dir}")
        else:
            print("[CACHE] Computing embeddings (cache disabled)")

    # SentenceTransformer는 truncation을 지원하지만, E5 계열은 normalize_embeddings가 중요
    normalize_embeddings = "e5" in (embedding_model_name or "").lower()
    if max_seq_length and hasattr(sentence_model, "max_seq_length"):
        sentence_model.max_seq_length = int(max_seq_length)

    embeddings = sentence_model.encode(
        train_docs,
        batch_size=int(batch_size) if batch_size else None,
        show_progress_bar=True,
        normalize_embeddings=normalize_embeddings,
    )
    embeddings = np.asarray(embeddings)

    if use_cache:
        try:
            np.save(npy_path, embeddings)
            meta = {
                "created_at": datetime.now().isoformat(timespec="seconds"),
                "model": embedding_model_name,
                "count": len(train_docs),
                "cache_extra": cache_extra,
            }
            meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
            if verbose:
                print(f"[CACHE] Saved embeddings: {npy_path}")
        except Exception as e:
            if verbose:
                print(f"[WARNING] Failed to save embeddings cache: {e}")

    return embeddings


# =======================
# Token cache helpers
# =======================

def _compute_token_cache_key(
    tokenizer_name: str,
    allow_english_tokens: bool,
    stopwords: set,
    train_ids: List[str],
    train_docs: List[str],
    extra: str = "",
    sample_chars: int = 200,
) -> str:
    """토큰(전처리) 캐시 키.

    문서당 1회 토큰화 결과
    id + 길이 + 앞부분 샘플 + 설정(불용어/영문허용 등).
    """
    h = hashlib.sha1()
    h.update((tokenizer_name or "").encode("utf-8"))
    h.update(b"\n")
    h.update(("allow_english=" + str(bool(allow_english_tokens))).encode("utf-8"))
    h.update(b"\n")
    # stopwords는 정렬 후 일부를 해시(전체 문자열 연결 비용 방지)
    sw_sorted = sorted(stopwords or set())
    h.update(("sw_n=" + str(len(sw_sorted))).encode("utf-8"))
    h.update(b"\n")
    # 불용어 전체를 넣으면 무거울 수 있어, 샘플링된 요약 해시를 추가
    for w in sw_sorted[:2000]:
        h.update(w.encode("utf-8", errors="ignore"))
        h.update(b"\0")
    h.update(b"\n")
    h.update((extra or "").encode("utf-8"))
    h.update(b"\n")

    for doc_id, doc in zip(train_ids, train_docs):
        h.update(str(doc_id).encode("utf-8"))
        h.update(b"\0")
        h.update(str(len(doc or "")).encode("utf-8"))
        h.update(b"\0")
        if doc:
            h.update((doc[:sample_chars]).encode("utf-8", errors="ignore"))
        h.update(b"\n")

    return h.hexdigest()


def _load_or_compute_token_strings(
    tokenizer_obj,
    tokenizer_name: str,
    allow_english_tokens: bool,
    stopwords: set,
    train_ids: List[str],
    train_docs: List[str],
    cache_dir: Path,
    cache_extra: str,
    use_cache: bool,
    verbose: bool,
    show_progress: bool,
) -> List[str]:
    """문서별 토큰 문자열(" ".join(tokens))을 캐시하거나 계산한다."""
    cache_dir.mkdir(parents=True, exist_ok=True)

    cache_key = _compute_token_cache_key(
        tokenizer_name=tokenizer_name,
        allow_english_tokens=allow_english_tokens,
        stopwords=stopwords or set(),
        train_ids=train_ids,
        train_docs=train_docs,
        extra=cache_extra,
    )

    tok_slug = _slugify(tokenizer_name)
    txt_path = cache_dir / f"tokens_{tok_slug}_{cache_key}.txt"
    meta_path = cache_dir / f"tokens_{tok_slug}_{cache_key}.json"

    if use_cache and txt_path.exists() and meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if int(meta.get("count", -1)) == len(train_docs) and meta.get("tokenizer") == tokenizer_name:
                if verbose:
                    print(f"[CACHE] Using cached token strings: {txt_path}")
                lines = txt_path.read_text(encoding="utf-8").splitlines()
                # 라인 수가 맞지 않으면 캐시 무효
                if len(lines) == len(train_docs):
                    return [ln.strip() for ln in lines]
        except Exception:
            pass

    if verbose:
        if use_cache:
            print(f"[CACHE] Computing token strings (will be cached) in: {cache_dir}")
        else:
            print("[CACHE] Computing token strings (cache disabled)")

    if show_progress and hasattr(tokenizer_obj, "enable_progress"):
        try:
            tokenizer_obj.enable_progress(total=len(train_docs), label="Kiwi pre-tokenize", every=20)
        except Exception:
            pass

    token_strings: List[str] = []
    for d in train_docs:
        toks = tokenizer_obj(d or "")
        # CountVectorizer가 공백 split으로 인식할 수 있도록 단일 문자열로 합친다.
        token_strings.append(" ".join(toks) if toks else "")

    if hasattr(tokenizer_obj, "disable_progress"):
        try:
            tokenizer_obj.disable_progress()
        except Exception:
            pass

    if use_cache:
        try:
            txt_path.write_text("\n".join(token_strings), encoding="utf-8")
            meta = {
                "created_at": datetime.now().isoformat(timespec="seconds"),
                "tokenizer": tokenizer_name,
                "count": len(train_docs),
                "allow_english": bool(allow_english_tokens),
                "cache_extra": cache_extra,
            }
            meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
            if verbose:
                print(f"[CACHE] Saved token strings: {txt_path}")
        except Exception as e:
            if verbose:
                print(f"[WARNING] Failed to save token cache: {e}")

    return token_strings


def topk_topics(prob_row: Optional[np.ndarray], top_k: int = 3, min_p: float = 0.0) -> List[Dict[str, float]]:
    """BERTopic probability row -> [{id: int, p: float}, ...] sorted desc."""
    if prob_row is None:
        return []
    arr = np.asarray(prob_row)
    if arr.size == 0:
        return []
    idxs = arr.argsort()[::-1]
    out: List[Dict[str, float]] = []
    for j in idxs[:top_k * 2]:
        p = float(arr[j])
        if p <= min_p:
            continue
        out.append({"id": int(j), "p": p})
        if len(out) >= top_k:
            break
    return out


def select_sample_indices(
    sections: List[Dict[str, Any]],
    valid_indices: List[int],
    per_group: int,
    max_sample_size: int,
    seed: int = 42,
) -> List[int]:
    """role x year 그룹에서 샘플링할 섹션 인덱스를 선택"""
    if per_group <= 0:
        return list(valid_indices)

    rng = random.Random(seed)
    grouped: Dict[Tuple[str, str], List[int]] = {}
    for sec_idx in valid_indices:
        s = sections[sec_idx]
        key = (str(s.get("issue_role", "")), str(s.get("year", "")))
        grouped.setdefault(key, []).append(sec_idx)

    sampled: List[int] = []
    for items in grouped.values():
        if len(items) <= per_group:
            sampled.extend(items)
        else:
            sampled.extend(rng.sample(items, per_group))

    if max_sample_size > 0 and len(sampled) > max_sample_size:
        sampled = rng.sample(sampled, max_sample_size)

    sampled.sort()
    return sampled


# ----------------------------------------------------------------------------
# Heartbeat logger: 주기적으로 진행 중임을 알리는 메시지
# ----------------------------------------------------------------------------
class Heartbeat:
    def __init__(self, label: str = "working", interval_sec: int = 60):
        self.label = label
        self.interval_sec = max(5, int(interval_sec))
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._start_ts = None

    def _run(self):
        self._start_ts = time.time()
        while not self._stop.wait(self.interval_sec):
            elapsed_min = (time.time() - self._start_ts) / 60.0
            print(f"[HEARTBEAT] {self.label} ... elapsed {elapsed_min:4.1f} min")

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        self._stop.set()
        self._thread.join(timeout=2)
        return False


# ----------------------------------------------------------------------------
# Main Modeling Logic
# ----------------------------------------------------------------------------
def run_topic_modeling(
    sections: List[Dict],
    embedding_model_name: str = "dragonkue/multilingual-e5-small-ko",  # 권장: E5 임베딩
    min_topic_size: int = 5,  # 더 세분화된 토픽을 위해 감소
    hdbscan_min_samples: Optional[int] = None,
    hdbscan_cluster_selection_method: str = "leaf",
    nr_topics: str = "auto",
    n_neighbors: int = 5,  # 더 세밀한 군집을 위해 감소
    n_components: int = 5,  # 차원 증가로 정보 보존
    min_dist: float = 0.0,
    min_df: int = 5,
    max_df: float = 0.40,
    max_features: int = 4000,
    allow_english_tokens: bool = False,
    stopwords: Optional[set] = None,
    calculate_probabilities: bool = True,  # 기본값 True로 변경 (soft assignment 활성화)
    reduce_outliers: bool = False,
    reduce_outliers_strategy: str = "embeddings",
    reduce_outliers_threshold: float = 0.1,
    verbose: bool = True,
    embedding_cache_dir: Optional[Path] = None,
    use_embedding_cache: bool = True,
    embedding_cache_extra: str = "",
    show_tfidf_progress: bool = False,
    simple_tokenizer: bool = False,
    batch_size: int = 64,
    max_seq_length: int = 512,
    fp16: bool = True,
    n_jobs: int = 4,
    umap_random_state: Optional[int] = 42,
    fit_on_sample: bool = False,
    sample_per_group: int = 200,
    max_sample_size: int = 15000,
    sample_seed: int = 42,
    pretokenize_kiwi: bool = True,
    token_cache_dir: Optional[Path] = None,
    use_token_cache: bool = True,
    embedding_view: str = "auto",
) -> Tuple[BERTopic, List[int], Any, List[int]]:

    # 1. 데이터 준비 및 전처리
    # 01b/02b에서 전처리된 text_clean 또는 chunk text 우선 사용
    ids = [
        s.get("chunk_id") or s.get("paper_id") or s.get("doc_id") or f"row_{i}"
        for i, s in enumerate(sections)
    ]

    # [개선] 01b에서 전처리된 텍스트를 papers 전용으로만 사용
    docs = []
    for s in sections:
        corner = s.get("corner_tag_norm", "")
        # papers 전용(요청): text_clean → text(fallback)
        if 'text_clean' in s and (s.get('text_clean') or '').strip():
            d = str(s.get('text_clean') or '').strip()
        else:
            d = s.get("text", "")
        if corner in CORNER_SPECIFIC_STOPWORDS:
            for bad_word in CORNER_SPECIFIC_STOPWORDS[corner]:
                d = d.replace(bad_word, " ")
            d = re.sub(r"\s+", " ", d).strip()
        docs.append(d)

    # 빈 텍스트 필터링
    valid_indices = [i for i, d in enumerate(docs) if d and len(d.strip()) > 50]
    train_docs = [docs[i] for i in valid_indices]
    train_ids = [ids[i] for i in valid_indices]

    if not train_docs:
        raise ValueError("모델링할 유효한 텍스트 데이터가 없습니다.")

    if any(isinstance(s.get("token_len", None), (int, float)) for s in sections):
        record_label = "chunks"
    elif any(s.get("paper_id") for s in sections):
        record_label = "papers"
    else:
        record_label = "sections"

    if verbose:
        print(f"[INFO] 총 {record_label}: {len(sections)}, 유효 텍스트: {len(train_docs)}")
        print(f"[INFO] Embedding Model: {embedding_model_name}")
        print(f"[INFO] Preprocessing: chunk text/text_clean 우선 사용, fallback으로 여기서 전처리")

    # 2. 컴포넌트 설정
    # 2-1. Embedding model 로드
    try:
        sentence_model = SentenceTransformer(embedding_model_name)
        fp16_applied = False
        if fp16:
            try:
                import torch
                if torch.cuda.is_available():
                    sentence_model = sentence_model.to(torch.float16)
                    fp16_applied = True
            except Exception:
                pass
        print(f"[INFO] Loaded SentenceTransformer model: {embedding_model_name} (fp16={'on' if fp16_applied else 'off'})")
    except Exception as e:
        print(f"[WARNING] {embedding_model_name} 로드 실패, fallback 사용: {e}")
        sentence_model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

    # 2-1b. Embeddings (캐시 지원)
    # 임베딩(군집)에는 head+tail 뷰를 사용해 논문 앞/뒤 핵심을 함께 반영하되,
    # tail이 참고문헌/References로 오염되는 것을 방지한다.
    # 키워드(c-TF-IDF)는 train_docs(=text_clean 전체)로 풍부하게 유지.

    def _embed_view(text: str,
                    head_fallback_chars: int = 5000,
                    abstract_chars: int = 1800,
                    intro_chars: int = 2200,
                    concl_chars: int = 1800) -> str:
        """임베딩용 텍스트 뷰: 섹션 기반(초록/서론/결론) + fallback head.

        목적:
          - head-only가 '초록/서론'에 과도하게 치우치는 것을 완화
          - 결론(요약/논의/결론) 힌트를 함께 반영
          - 참고문헌/References/Bibliography 및 주/각주 섹션은 제외

        동작:
          1) 참고문헌/각주 섹션이 있으면 그 이전까지만 본문으로 간주
          2) 본문에서 (초록/요약/Abstract), (서론/Introduction), (결론/Conclusion) 섹션을 탐지해 일부를 추출
          3) 추출이 너무 짧으면 본문 head를 보충
        """
        t = (text or "").strip()
        if not t:
            return ""

        # 1) 참고문헌/References/Bibliography 섹션이 있으면 그 이전까지만 사용
        ref_header = r"(?:^|\n)\s*(?:참\s*고\s*문\s*헌|참고문헌|references|bibliography)\s*[:：]?\s*(?:\n|$)"
        m = re.search(ref_header, t, flags=re.IGNORECASE)
        if m and m.start() > 0:
            t = t[:m.start()].strip()

        # 2) (추가) 주/미주/각주 섹션이 뒤쪽에 붙는 경우가 있어 오염 방지
        note_header = r"(?:^|\n)\s*(?:주|미주|각주)\s*[:：]?\s*(?:\n|$)"
        m2 = re.search(note_header, t)
        if m2 and m2.start() > len(t) * 0.5:
            t = t[:m2.start()].strip()

        if not t:
            return ""

        # 섹션 헤더 후보 (KOR/ENG)
        abstract_hdr = r"(?:^|\n)\s*(?:초록|요약|abstract)\s*[:：]?\s*(?:\n|$)"
        intro_hdr = r"(?:^|\n)\s*(?:서론|introduction)\s*[:：]?\s*(?:\n|$)"
        concl_hdr = r"(?:^|\n)\s*(?:결론|맺음말|결어|conclusion)\s*[:：]?\s*(?:\n|$)"

        # 본문에서 섹션 시작 위치 탐지
        abs_m = re.search(abstract_hdr, t, flags=re.IGNORECASE)
        int_m = re.search(intro_hdr, t, flags=re.IGNORECASE)
        con_m = re.search(concl_hdr, t, flags=re.IGNORECASE)

        # 섹션 경계 계산을 위해 후보 start 목록 구성
        starts = []
        if abs_m:
            starts.append(("abs", abs_m.start(), abs_m.end()))
        if int_m:
            starts.append(("intro", int_m.start(), int_m.end()))
        if con_m:
            starts.append(("concl", con_m.start(), con_m.end()))
        starts.sort(key=lambda x: x[1])

        def _slice_from(end_pos: int, limit: int, next_start: Optional[int]) -> str:
            if end_pos <= 0 or end_pos >= len(t):
                return ""
            s = t[end_pos:]
            if next_start is not None and next_start > end_pos:
                s = t[end_pos:next_start]
            s = s.strip()
            if not s:
                return ""
            return s[:limit].strip()

        # 섹션별 텍스트 추출
        abs_txt = ""
        intro_txt = ""
        concl_txt = ""

        # 다음 섹션 시작점 helper
        def _next_start(curr_label: str) -> Optional[int]:
            for lbl, st, _en in starts:
                if lbl == curr_label:
                    # 현재 다음 인덱스의 start 반환
                    idx = [x[0] for x in starts].index(lbl)
                    if idx + 1 < len(starts):
                        return starts[idx + 1][1]
                    return None
            return None

        if abs_m:
            abs_txt = _slice_from(abs_m.end(), abstract_chars, _next_start("abs"))
        if int_m:
            intro_txt = _slice_from(int_m.end(), intro_chars, _next_start("intro"))
        if con_m:
            # 결론은 문서 후반에서 발견되는 경우가 많아, 다음 섹션이 없으면 끝까지 사용
            concl_txt = _slice_from(con_m.end(), concl_chars, None)

        # 섹션 기반 조합
        parts = [p for p in [abs_txt, intro_txt, concl_txt] if p]
        view = "\n".join(parts).strip()

        # 3) 섹션 탐지 실패/너무 짧은 경우: head로 보충
        if len(view) < 1200:
            head = t[:head_fallback_chars].strip()
            if view:
                view = (view + "\n" + head)[:head_fallback_chars].strip()
            else:
                view = head

        return view

   # ------------------------------------------------------------
    # Embedding view selection
    #   - full: use full text as-is
    #   - head_tail: use section-based view (abstract/intro/conclusion) + head fallback
    #   - auto: chunks -> full, papers -> head_tail
    # ------------------------------------------------------------
    _embedding_view = (embedding_view or "auto").strip().lower()
    if _embedding_view not in ("auto", "full", "head_tail"):
        if verbose:
            print(f"[WARNING] Unknown embedding_view={embedding_view!r}; falling back to 'auto'.")
        _embedding_view = "auto"

    if _embedding_view == "auto":
        _embedding_view = "head_tail" if record_label == "papers" else "full"

    if _embedding_view == "full":
        embed_docs = train_docs
    else:
        embed_docs = [_embed_view(d, head_fallback_chars=5000) for d in train_docs]

    if verbose:
        print(f"[INFO] Embedding view for clustering: {_embedding_view}")

    # E5 계열은 prefix("passage: ") + L2 normalize가 검색/클러스터 안정성에 유리
    is_e5 = "e5" in (embedding_model_name or "").lower()
    if is_e5:
        train_docs_for_embed = ["passage: " + d for d in embed_docs]
    else:
        train_docs_for_embed = embed_docs
    if embedding_cache_dir is None:
        embedding_cache_dir = Path("data_processed/embedding_cache")
    embeddings = _load_or_compute_embeddings(
        sentence_model=sentence_model,
        embedding_model_name=embedding_model_name,
        train_ids=train_ids,
        train_docs=train_docs_for_embed,
        cache_dir=embedding_cache_dir,
        cache_extra=embedding_cache_extra,
        use_cache=use_embedding_cache,
        verbose=verbose,
        batch_size=batch_size,
        max_seq_length=max_seq_length,
    )

    sample_docs = None
    sample_embeddings = None
    if fit_on_sample:
        sample_indices = select_sample_indices(
            sections=sections,
            valid_indices=valid_indices,
            per_group=sample_per_group,
            max_sample_size=max_sample_size,
            seed=sample_seed,
        )
        pos_by_section = {sec_idx: pos for pos, sec_idx in enumerate(valid_indices)}
        sample_positions = [pos_by_section[i] for i in sample_indices if i in pos_by_section]
        sample_docs = [train_docs[pos] for pos in sample_positions]
        sample_embeddings = embeddings[sample_positions]
        if verbose:
            print(f"[INFO] Fit-on-sample enabled: sample={len(sample_docs)} / total={len(train_docs)}")

    # 2-2. UMAP (Dimensionality Reduction) - 의미 군집 분리 강화
    if umap_random_state is not None and umap_random_state < 0:
        umap_random_state = None
    if umap_random_state is not None and n_jobs and verbose:
        print("[INFO] UMAP random_state set; n_jobs parallelism may be limited for reproducibility")

    umap_model = UMAP(
        n_neighbors=n_neighbors,  # 작은 값 -> 세밀한 군집
        n_components=n_components,  # 차원 증가 -> 정보 보존
        min_dist=min_dist,  # 0으로 설정 -> 군집 더 촘촘하게
        metric='cosine',  # 임베딩에 적합
        low_memory=True,
        n_jobs=int(n_jobs) if n_jobs else None,
        random_state=umap_random_state
    )

    # 2-3. HDBSCAN (Clustering)
    if hdbscan_min_samples is None:
        hdbscan_min_samples = max(2, min_topic_size // 3)  # 기존 휴리스틱

    # NOTE: UMAP은 cosine distance를 사용하지만, HDBSCAN은 그 결과(projection) 상에서
    # Euclidean distance로 군집화하는 것이 일반적임.
    hdbscan_model = HDBSCAN(
        min_cluster_size=min_topic_size,
        min_samples=int(hdbscan_min_samples),
        metric='euclidean',
        cluster_selection_method=hdbscan_cluster_selection_method,  # 'leaf' -> 더 많은 세부 토픽
        core_dist_n_jobs=int(n_jobs) if n_jobs else None,
        prediction_data=True
    )

    # 2-4. Vectorizer
    stopwords = stopwords or set()
    # nr_topics 값 정규화 (벡터라이저 안전성에 사용)
    nr_topics_value = nr_topics
    if isinstance(nr_topics_value, str) and nr_topics_value.strip().lower() in ("none", "null", "no"):
        nr_topics_value = None
    elif isinstance(nr_topics_value, str) and nr_topics_value.isdigit():
        nr_topics_value = int(nr_topics_value)

    # [안전장치] CountVectorizer 파라미터 충돌 방지
    # BERTopic은 c-TF-IDF 계산 시 'topic별 문서' 리스트(documents_per_topic)에 대해
    # vectorizer_model.fit_transform(...)을 한 번 더 호출한다.
    # 이때 문서 수는 train_docs가 아니라 (대략) 생성된 토픽 수 수준으로 작아질 수 있어,
    # max_df(비율)와 min_df(정수)가 충돌하면 sklearn이 아래 에러를 발생시킨다:
    #   ValueError: max_df corresponds to < documents than min_df
    # 따라서 float max_df를 사용할 때는 min_df를 1로 낮추고 max_df는 0.95로 상향해
    # 어떤 문서 수에서도 충돌이 나지 않도록 한다.

    min_df_local = int(min_df) if min_df else 1
    max_df_local = max_df

    if isinstance(max_df_local, float):
        # 문서 수가 작아져도 min_df와 충돌하지 않도록 보수적으로 조정
        if min_df_local > 1:
            if verbose:
                print(f"[INFO] Adjusting min_df for BERTopic c-TF-IDF safety: {min_df_local} -> 1")
            min_df_local = 1
        # 너무 낮은 max_df는 소수 문서에서 충돌 위험이 있으므로 상향
        if max_df_local < 0.95:
            if verbose:
                print(f"[INFO] Adjusting max_df for BERTopic c-TF-IDF safety: {max_df_local} -> 0.95")
            max_df_local = 0.95

    # 추가 보호: max_df가 int인 경우에도 최소 1 이상 유지
    if isinstance(max_df_local, int) and max_df_local < 1:
        max_df_local = 1

    if simple_tokenizer:
        tokenizer = ProgressRegexTokenizer(stopwords=stopwords)
        if show_tfidf_progress:
            tokenizer.enable_progress(total=len(train_docs), label="TF-IDF tokenize", every=50)
        print("[INFO] Tokenizer: Regex (fast mode)")
        stopword_list = list(stopwords)
        vectorizer_model = CountVectorizer(
            tokenizer=tokenizer,
            ngram_range=(1, 2),
            min_df=min_df_local,
            max_df=max_df_local,
            max_features=max_features,
        )
        tfidf_docs = train_docs
    else:
        tokenizer = KiwiNounTokenizer(stopwords=stopwords, allow_english=allow_english_tokens)
        print(f"[INFO] Tokenizer: {tokenizer.name}")

        # 불용어 리스트를 CountVectorizer에도 전달 (이중 필터링용) - pre-tokenize에서는 보통 필요 없지만 안전망으로 유지 가능
        stopword_list = list(stopwords)

        # ✅ Kiwi 품질을 유지하면서 TF-IDF 시간을 줄이기:
        # Kiwi 토큰화는 문서당 1회만 수행하고("pre-tokenize"), 결과를 " ".join(tokens) 형태로 캐시한다.
        # 이후 CountVectorizer는 공백 split 기반으로만 동작하므로, Kiwi가 반복 호출되지 않는다.
        use_pretok = bool(pretokenize_kiwi) and tokenizer.name != "None"

        if use_pretok:
            if token_cache_dir is None:
                token_cache_dir = Path("data_processed/token_cache")

            tok_extra = f"{record_label}|in_docs={len(train_docs)}|ngram=1-2|min_df={min_df_local}|max_df={max_df_local}|max_features={max_features}"
            token_strings = _load_or_compute_token_strings(
                tokenizer_obj=tokenizer,
                tokenizer_name=tokenizer.name,
                allow_english_tokens=allow_english_tokens,
                stopwords=stopwords,
                train_ids=train_ids,
                train_docs=train_docs,
                cache_dir=token_cache_dir,
                cache_extra=tok_extra,
                use_cache=use_token_cache,
                verbose=verbose,
                show_progress=show_tfidf_progress,
            )

            # pre-tokenized 문자열을 TF-IDF 입력으로 사용
            tfidf_docs = token_strings

            # CountVectorizer는 공백 기반 토큰화를 사용 (token_pattern이 공백으로 구분된 토큰을 잡도록 설정)
            vectorizer_model = CountVectorizer(
                token_pattern=r"(?u)\b\w+\b",
                stop_words=None,  # 토큰 단계에서 이미 stopwords 처리됨
                ngram_range=(1, 2),
                min_df=min_df_local,
                max_df=max_df_local,
                max_features=max_features,
            )

            if verbose:
                print("[INFO] Kiwi pre-tokenize enabled: TF-IDF will reuse cached token strings (quality 유지 + 속도 개선)")
        else:
            # pre-tokenize를 끄거나 Kiwi가 없으면 기존 방식(직접 tokenizer 전달)
            if show_tfidf_progress:
                tokenizer.enable_progress(total=len(train_docs), label="TF-IDF tokenize", every=20)

            if tokenizer.name != "None":
                vectorizer_model = CountVectorizer(
                    tokenizer=tokenizer,
                    ngram_range=(1, 2),
                    min_df=min_df_local,
                    max_df=max_df_local,
                    max_features=max_features
                )
            else:
                # 토크나이저 없을 때: 정규식 기반 한글 단어만 추출 + 불용어 필터링
                print("[INFO] Tokenizer unavailable. Using regex-based Korean word extraction with stopwords.")
                vectorizer_model = CountVectorizer(
                    # 한글 2글자 이상 단어만 추출하는 패턴
                    token_pattern=r'(?u)\b[가-힣]{2,}\b',
                    stop_words=stopword_list,
                    ngram_range=(1, 2),
                    min_df=min_df_local,
                    max_df=max_df_local,
                    max_features=max_features
                )

            tfidf_docs = train_docs

    # 3. 모델 초기화 및 학습
    # nr_topics: 'auto'는 topic reduction(추가 단계)을 수행할 수 있어 오래 걸릴 수 있음.
    # 'none' 또는 None이면 topic reduction을 건너뜀.

    ctfidf_model = ClassTfidfTransformer(
        bm25_weighting=True,          # 선택(종종 키워드 품질↑)
        reduce_frequent_words=True    # 강추(일반어 억제)
    )

    topic_model = BERTopic(
        embedding_model=sentence_model,
        umap_model=umap_model,
        hdbscan_model=hdbscan_model,
        vectorizer_model=vectorizer_model,
        ctfidf_model=ctfidf_model,
        nr_topics=nr_topics_value,
        calculate_probabilities=calculate_probabilities,
        top_n_words=300,  
        language="korean",  # 한국어 설정
        verbose=verbose
    )

    if verbose:
        print("[INFO] 모델 학습 시작...")

    # embeddings를 직접 넘기면 sentence_model.encode 재계산을 피할 수 있음
    if fit_on_sample and sample_docs:
        # TF-IDF 입력은 pre-tokenize 여부에 따라 달라질 수 있음
        sample_tfidf_docs = None
        if 'tfidf_docs' in locals() and tfidf_docs is not None:
            sample_tfidf_docs = [tfidf_docs[pos] for pos in sample_positions]
        with Heartbeat(label="BERTopic fit (sample)", interval_sec=60):
            topic_model.fit(sample_tfidf_docs or sample_docs, embeddings=sample_embeddings)
        with Heartbeat(label="BERTopic transform (all)", interval_sec=60):
            topics, probs = topic_model.transform(tfidf_docs, embeddings=embeddings)
    else:
        with Heartbeat(label="BERTopic fit_transform", interval_sec=60):
            topics, probs = topic_model.fit_transform(tfidf_docs, embeddings=embeddings)

    # 3-1. Outlier(-1) 재할당 (선택)
    # NOTE: calculate_probabilities가 False여도 reduce_outliers는 동작할 수 있음.
    if reduce_outliers:
        try:
            if verbose:
                print(f"[INFO] Reducing outliers with strategy={reduce_outliers_strategy}, threshold={reduce_outliers_threshold}...")

            kwargs = {}
            # ✅ embeddings 전략이면, 우리가 계산한 embeddings를 그대로 재사용
            if reduce_outliers_strategy == "embeddings":
                kwargs["embeddings"] = embeddings
            # ✅ distributions 전략이면 probabilities가 필요
            if reduce_outliers_strategy == "distributions" and probs is not None:
                kwargs["probabilities"] = probs

            with Heartbeat(label="Reduce outliers", interval_sec=45):
                topics = topic_model.reduce_outliers(
                    tfidf_docs,
                    topics,
                    strategy=reduce_outliers_strategy,
                    threshold=reduce_outliers_threshold,
                    **kwargs,
                )
                topic_model.update_topics(tfidf_docs, topics=topics)

            if verbose:
                print("[INFO] Outlier reduction completed.")
        except Exception as e:
            print(f"[WARNING] Outlier reduction failed: {e}")

    if verbose:
        print("[INFO] 모델 학습 완료.")

    # 4. 결과 매핑
    # 원본 섹션 리스트 크기에 맞는 result 배열 생성 (-2: not processed)
    full_topics = [-2] * len(sections)
    # probs는 calculate_probabilities=False면 None일 수 있음

    for idx, topic_id in zip(valid_indices, topics):
        full_topics[idx] = int(topic_id)

    return topic_model, full_topics, probs, valid_indices

# ----------------------------------------------------------------------------
# Reporting & Main
# ----------------------------------------------------------------------------


# Helper: Extract issue_no_num for paper_topic_assignments.csv
def _extract_issue_no_num(rec: Dict[str, Any]) -> Optional[int]:
    """Best-effort issue number extraction for *topic_assignments.csv.

    Works for both paper-level records and chunk-level records where metadata may be
    nested under rec['paper_info'].
    """

    def _get(key: str):
        if rec.get(key) is not None:
            return rec.get(key)
        pi = rec.get("paper_info")
        if isinstance(pi, dict) and pi.get(key) is not None:
            return pi.get(key)
        return None

    candidates = [
        _get("issue_no"),
        _get("issue_no_num"),
        _get("issue_number"),
        _get("issue"),
        _get("issue_num"),
        _get("no"),
    ]
    for v in candidates:
        if v is None:
            continue
        s = str(v).strip()
        if not s:
            continue
        # already numeric
        if re.fullmatch(r"\d+", s):
            try:
                return int(s)
            except Exception:
                pass
        # patterns like '59호'
        m = re.search(r"(\d+)", s)
        if m:
            try:
                return int(m.group(1))
            except Exception:
                pass
    return None


def save_paper_topic_assignments_csv(processed_sections: List[Dict[str, Any]], out_dir: Path) -> Path:
    """Save a paper-level topic assignment CSV aligned with the sample schema."""
    rows: List[Dict[str, Any]] = []
    for rec in processed_sections or []:
        paper_id = rec.get("paper_id")
        if not paper_id:
            # paper-level export only
            continue
        tid = rec.get("topic_id")
        # keep None as-is; usually should be int
        try:
            tid_int = int(tid) if tid is not None else None
        except Exception:
            tid_int = None

        rows.append({
            "paper_id": paper_id,
            "title": (rec.get("title") or "").strip(),
            "year": rec.get("year"),
            "issue_no_num": _extract_issue_no_num(rec),
            "corner_tag_norm": (rec.get("corner_tag_norm") or "").strip(),
            "issue_role": (rec.get("issue_role") or "").strip(),
            "topic_id": tid_int,
            "topic_name": (rec.get("topic_name") or "").strip(),
        })

    df_out = pd.DataFrame(rows, columns=[
        "paper_id",
        "title",
        "year",
        "issue_no_num",
        "corner_tag_norm",
        "issue_role",
        "topic_id",
        "topic_name",
    ])

    out_path = out_dir / "paper_topic_assignments.csv"
    df_out.to_csv(out_path, index=False, encoding="utf-8")
    return out_path

def _extract_chunk_no(rec: Dict[str, Any]) -> Optional[int]:
    """Best-effort chunk number extraction for chunk_topic_assignments.csv."""
    candidates = [
        rec.get("chunk_no"),
        rec.get("chunk_index"),
        rec.get("chunk_idx"),
        rec.get("chunk_num"),
    ]
    for v in candidates:
        if v is None:
            continue
        try:
            return int(v)
        except Exception:
            pass

    cid = rec.get("chunk_id")
    if cid is None:
        return None
    s = str(cid).strip()
    if not s:
        return None

    # patterns like '..._12' or 'chunk_12'
    m = re.search(r"(?:chunk[_-]?)?(\d+)$", s)
    if m:
        try:
            return int(m.group(1))
        except Exception:
            return None

    # any number in id (fallback)
    m2 = re.search(r"(\d+)", s)
    if m2:
        try:
            return int(m2.group(1))
        except Exception:
            return None

    return None


def _get_from_rec_or_paper_info(rec: Dict[str, Any], key: str, default=None):
    """Read key from top-level rec, else from rec['paper_info'] if dict."""
    if key in rec and rec.get(key) is not None:
        return rec.get(key)
    pi = rec.get("paper_info")
    if isinstance(pi, dict):
        return pi.get(key, default)
    return default


def save_chunk_topic_assignments_csv(processed_sections: List[Dict[str, Any]], out_dir: Path) -> Path:
    """Save a chunk-level topic assignment CSV aligned with sample schema (+chunk_no).

    Columns (order):
      chunk_no, paper_id, title, year, issue_no_num, corner_tag_norm, issue_role, topic_id, topic_name
    """
    rows: List[Dict[str, Any]] = []
    # fallback chunk_no counter per paper_id (more meaningful than global index)
    per_paper_counter: Dict[str, int] = {}

    for rec in (processed_sections or []):
        # Only chunk-level rows
        if not rec.get("chunk_id"):
            continue

        paper_id = rec.get("paper_id") or _get_from_rec_or_paper_info(rec, "paper_id")
        title = _get_from_rec_or_paper_info(rec, "title", "")
        year = _get_from_rec_or_paper_info(rec, "year")
        corner_tag_norm = rec.get("corner_tag_norm") or _get_from_rec_or_paper_info(rec, "corner_tag_norm", "")
        issue_role = rec.get("issue_role") or _get_from_rec_or_paper_info(rec, "issue_role", "")

        tid = rec.get("topic_id")
        try:
            tid_int = int(tid) if tid is not None else None
        except Exception:
            tid_int = None

        extracted = _extract_chunk_no(rec)
        if extracted is None:
            pid_key = str(paper_id)
            per_paper_counter[pid_key] = per_paper_counter.get(pid_key, 0) + 1
            chunk_no_final = per_paper_counter[pid_key]
        else:
            chunk_no_final = extracted

        rows.append({
            "chunk_no": chunk_no_final,
            "paper_id": paper_id,
            "title": (str(title) if title is not None else "").strip(),
            "year": year,
            "issue_no_num": _extract_issue_no_num(rec),
            "corner_tag_norm": (str(corner_tag_norm) if corner_tag_norm is not None else "").strip(),
            "issue_role": (str(issue_role) if issue_role is not None else "").strip(),
            "topic_id": tid_int,
            "topic_name": (rec.get("topic_name") or "").strip(),
        })

    # Guard for empty rows, then build DataFrame and write CSV after loop
    if not rows:
        out_path = out_dir / "chunk_topic_assignments.csv"
        pd.DataFrame(columns=[
            "chunk_no",
            "paper_id",
            "title",
            "year",
            "issue_no_num",
            "corner_tag_norm",
            "issue_role",
            "topic_id",
            "topic_name",
        ]).to_csv(out_path, index=False, encoding="utf-8")
        return out_path

    df_out = pd.DataFrame(rows, columns=[
        "chunk_no",
        "paper_id",
        "title",
        "year",
        "issue_no_num",
        "corner_tag_norm",
        "issue_role",
        "topic_id",
        "topic_name",
    ])

    out_path = out_dir / "chunk_topic_assignments.csv"
    df_out.to_csv(out_path, index=False, encoding="utf-8")
    return out_path

def save_paper_topic_assignments_from_chunks(processed_sections: List[Dict[str, Any]], out_dir: Path) -> Path:
    """Aggregate chunk-level assignments into a paper-level paper_topic_assignments.csv.

    For each paper_id:
      - topic_id: majority vote of chunk topic_id (excluding -2 and None; includes -1 if present)
      - topic_name: most common topic_name among chunks with the chosen topic_id
      - title/year/issue_no_num/corner_tag_norm/issue_role: first non-empty value found (from rec or rec['paper_info'])
    """
    from collections import Counter

    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for rec in processed_sections or []:
        if not rec.get("chunk_id"):
            continue
        pid = rec.get("paper_id") or _get_from_rec_or_paper_info(rec, "paper_id")
        if not pid:
            continue
        grouped.setdefault(str(pid), []).append(rec)

    def _first_non_empty(recs: List[Dict[str, Any]], key: str, default=None):
        for r in recs:
            v = r.get(key)
            if v is None or (isinstance(v, str) and not v.strip()):
                v = _get_from_rec_or_paper_info(r, key)
            if v is None:
                continue
            if isinstance(v, str) and not v.strip():
                continue
            return v
        return default

    rows: List[Dict[str, Any]] = []
    for pid, recs in grouped.items():
        # weighted vote topic_id (preferred): sum of probabilities across chunks
        # If top_topics is missing/empty, fall back to hard assignment with weight=1.0
        weight_by_tid: Dict[int, float] = {}

        for r in recs:
            # soft assignment list: [{topic_id, prob}, ...]
            tlist = r.get("top_topics") or []

            if tlist:
                for tp in tlist:
                    try:
                        tid_i = int(tp.get("topic_id"))
                    except Exception:
                        continue
                    if tid_i is None or tid_i == -2:
                        continue
                    # exclude outlier -1 from winning by default (still can appear if everything is -1)
                    if tid_i == -1:
                        continue
                    try:
                        p = float(tp.get("prob", 0.0))
                    except Exception:
                        p = 0.0
                    if p <= 0:
                        continue
                    weight_by_tid[tid_i] = weight_by_tid.get(tid_i, 0.0) + p
            else:
                # hard assignment fallback
                tid = r.get("topic_id")
                try:
                    tid_int = int(tid) if tid is not None else None
                except Exception:
                    tid_int = None
                if tid_int is None or tid_int == -2:
                    continue
                if tid_int == -1:
                    continue
                weight_by_tid[tid_int] = weight_by_tid.get(tid_int, 0.0) + 1.0

        chosen_tid = max(weight_by_tid.items(), key=lambda kv: kv[1])[0] if weight_by_tid else None

        # topic_name for chosen topic
        tnames = []
        if chosen_tid is not None:
            for r in recs:
                try:
                    tid_int = int(r.get("topic_id")) if r.get("topic_id") is not None else None
                except Exception:
                    tid_int = None
                if tid_int == chosen_tid:
                    nm = (r.get("topic_name") or "").strip()
                    if nm:
                        tnames.append(nm)
        chosen_name = Counter(tnames).most_common(1)[0][0] if tnames else ""

        title = _first_non_empty(recs, "title", "")
        year = _first_non_empty(recs, "year")
        corner_tag_norm = _first_non_empty(recs, "corner_tag_norm", "")
        issue_role = _first_non_empty(recs, "issue_role", "")

        issue_no_num = None
        for r in recs:
            issue_no_num = _extract_issue_no_num(r)
            if issue_no_num is not None:
                break

        # Compute topic_weight and topic_weight_share
        total_w = float(sum(weight_by_tid.values())) if weight_by_tid else 0.0
        chosen_w = float(weight_by_tid.get(int(chosen_tid), 0.0)) if (weight_by_tid and chosen_tid is not None) else 0.0
        chosen_share = (chosen_w / total_w) if total_w > 0 else 0.0

        rows.append({
            "paper_id": pid,
            "title": (str(title) if title is not None else "").strip(),
            "year": year,
            "issue_no_num": issue_no_num,
            "corner_tag_norm": (str(corner_tag_norm) if corner_tag_norm is not None else "").strip(),
            "issue_role": (str(issue_role) if issue_role is not None else "").strip(),
            "topic_id": int(chosen_tid) if chosen_tid is not None else None,
            "topic_name": (str(chosen_name) if chosen_name is not None else "").strip(),
            "topic_weight": round(chosen_w, 6),
            "topic_weight_share": round(chosen_share, 6),
        })

    df_out = pd.DataFrame(rows, columns=[
        "paper_id",
        "title",
        "year",
        "issue_no_num",
        "corner_tag_norm",
        "issue_role",
        "topic_id",
        "topic_name",
        "topic_weight",
        "topic_weight_share",
    ])

    out_path = out_dir / "paper_topic_assignments.csv"
    df_out.to_csv(out_path, index=False, encoding="utf-8")
    return out_path

def main():
    parser = argparse.ArgumentParser(description="Topic Modeling with BERTopic (Korean Optimized)")
    parser.add_argument("--in_file", type=str, default="data_interim/papers.jsonl")
    parser.add_argument("--chunks_file", type=str, default="data_interim/chunks.jsonl")
    parser.add_argument("--papers_file", type=str, default="data_interim/papers.jsonl")
    parser.add_argument("--use_chunks", action="store_true", help="chunks.jsonl을 입력으로 사용")
    parser.add_argument("--use_papers", action="store_true", help="papers.jsonl을 입력으로 사용")
    parser.add_argument("--embedding_model", type=str, default="dragonkue/multilingual-e5-small-ko",
                        help="SentenceTransformer 임베딩 모델 (권장: dragonkue/multilingual-e5-small-ko)")
    parser.add_argument("--out_dir", type=str, default="data_processed", help="베이스 출력 디렉토리")
    parser.add_argument("--run_name", type=str, default="",
                        help="런 이름(비우면 sections/chunks + timestamp 자동). 예: sections_v1")
    parser.add_argument("--run_root", type=str, default="sub_runs",
                        help="out_dir 하위 실행 결과 폴더명 (기본=sub_runs). 예: sub_runs")
    parser.add_argument("--exclude_issue_roles", type=str, default="",
                        help="제외할 issue_role(쉼표구분). 예: EDITORIAL")
    parser.add_argument("--include_issue_roles", "--include_issue_role", dest="include_issue_roles",
                        type=str, default="",
                        help="포함할 issue_role(쉼표구분). 예: THEMATIC (비우면 전체)")
    parser.add_argument("--no_run_subdir", action="store_true",
                        help="베이스(out_dir) 바로 아래에 저장(기존 동작). 충돌 위험 있음")
    parser.add_argument("--write_latest_pointer", action="store_true",
                        help="latest run 경로를 out_dir/latest_*_run.txt로 기록")
    parser.add_argument("--exclude_corner_tags", type=str, default="",
                        help="제외할 corner_tag_norm(쉼표구분). 예: 번역점검,기획")

    # Hyperparameters (토픽 품질 향상 - 토픽 수 감소, 코너명 제거)
    parser.add_argument("--min_topic_size", type=int, default=20, help="HDBSCAN min_cluster_size")
    parser.add_argument("--hdbscan_min_samples", type=int, default=5,
                        help="HDBSCAN min_samples")
    parser.add_argument("--hdbscan_cluster_selection_method", type=str, default="eom",
                        choices=["leaf", "eom"],
                        help="HDBSCAN cluster_selection_method")
    parser.add_argument("--nr_topics", type=str, default="20", help="Target topic count (예: 20 / auto / none)")
    parser.add_argument("--n_neighbors", type=int, default=15, help="UMAP n_neighbors")
    parser.add_argument("--n_components", type=int, default=5, help="UMAP n_components")
    parser.add_argument("--min_dist", type=float, default=0.0, help="UMAP min_dist")
    parser.add_argument("--embedding_view", type=str, default="auto",
                    choices=["auto", "full", "head_tail"],
                    help="Embedding view for clustering: auto(chunks=full, papers=head_tail), full(use full text), head_tail(use abstract/intro/conclusion + head fallback)")
    parser.add_argument("--min_df", type=int, default=10, help="CountVectorizer min_df")
    parser.add_argument("--max_df", type=float, default=0.40, help="CountVectorizer max_df")
    parser.add_argument("--max_features", type=int, default=3000, help="CountVectorizer max_features")
    parser.add_argument("--allow_english_tokens", action="store_true",
                        help="영문 토큰(SL) 허용")

    # Hierarchy / Category (topic -> category) export
    parser.add_argument("--hierarchy_n_categories", type=int, default=20,
                        help="토픽을 상위 카테고리로 묶을 개수 (Agglomerative clustering, export-only)")
    parser.add_argument("--hierarchy_linkage", type=str, default="average",
                        choices=["average", "complete", "single", "ward"],
                        help="Agglomerative linkage (ward는 metric=euclidean만 지원)")
    parser.add_argument("--hierarchy_export", action="store_true",
                        help="토픽 임베딩 기반으로 상위 카테고리 클러스터링을 수행하고 매핑 CSV를 저장")
    # Added options for recommendations
    parser.add_argument("--save_model", action="store_true", help="Save BERTopic model to file")
    parser.add_argument("--no_calc_probs", action="store_true", help="Disable probability calculation")
    parser.add_argument("--top_n_topics", type=int, default=5, help="Number of top topics to save per doc")
    parser.add_argument("--min_topic_prob", type=float, default=0.01, help="Min probability threshold for top topics")
    parser.add_argument("--stopwords_file", type=str, default="stopwords/noun_stopwords.txt",
                        help="불용어 파일(토픽 모델링용)")
    parser.add_argument("--stopwords_ratio", type=float, default=1.0,
                        help="불용어 적용 비율(1.0=전체적용)")
    parser.add_argument("--reduce_outliers", action=argparse.BooleanOptionalAction, default=True,
                        help="BERTopic reduce_outliers로 -1(outlier)를 재할당 (기본값 True)")
    parser.add_argument("--reduce_outliers_strategy", type=str, default="embeddings",
                        choices=["embeddings", "c-tf-idf", "distributions"],
                        help="reduce_outliers strategy (embeddings 권장)")
    parser.add_argument("--reduce_outliers_threshold", type=float, default=0.15,
                        help="reduce_outliers threshold")
    parser.add_argument("--recluster_topic0", action="store_true",
                        help="Topic 0 재모델링 수행")
    parser.add_argument("--recluster_out_dir", type=str, default="data_processed/topic0_submodel",
                        help="Topic 0 재모델링 결과 디렉토리")
    parser.add_argument("--recluster_n_neighbors", type=int, default=5,
                        help="Topic 0 재모델링 UMAP n_neighbors")
    parser.add_argument("--recluster_n_components", type=int, default=5,
                        help="Topic 0 재모델링 UMAP n_components")
    parser.add_argument("--recluster_min_topic_size", type=int, default=5,
                        help="Topic 0 재모델링 min_topic_size")

    # Speed-ups
    parser.add_argument("--fast", action="store_true",
                        help="속도 우선 프리셋")
    parser.add_argument("--embedding_cache_dir", type=str, default="data_processed/embedding_cache",
                        help="임베딩 캐시 디렉토리")
    parser.add_argument("--no_embedding_cache", action="store_true",
                        help="임베딩 캐시를 사용하지 않음")

    # Progress UI
    parser.add_argument("--tfidf_progress", action="store_true",
                        help="CountVectorizer/TF-IDF 토큰화 진행률(퍼센트)를 터미널에 표시")

    parser.add_argument("--simple_tokenizer", action="store_true",
                        help="(빠름) Kiwi 대신 정규식 토크나이저 사용")
    parser.add_argument("--pretokenize_kiwi", action=argparse.BooleanOptionalAction, default=True,
                        help="(권장) Kiwi 토큰화를 문서당 1회만 수행하고 TF-IDF 입력을 pre-tokenized 형태로 사용 (속도↑ 품질유지)")
    parser.add_argument("--token_cache_dir", type=str, default="data_processed/token_cache",
                        help="토큰(pre-tokenize) 캐시 디렉토리")
    parser.add_argument("--no_token_cache", action="store_true",
                        help="토큰(pre-tokenize) 캐시를 사용하지 않음")

    # Embedding/parallelism controls
    parser.add_argument("--batch_size", type=int, default=64, help="Embedding batch size")
    parser.add_argument("--max_seq_length", type=int, default=512, help="Embedding max sequence length")
    parser.add_argument("--fp16", action=argparse.BooleanOptionalAction, default=True,
                        help="Use fp16 for embeddings when CUDA is available")
    parser.add_argument("--n_jobs", type=int, default=4, help="Parallel jobs for UMAP/HDBSCAN")
    parser.add_argument("--umap_random_state", type=int, default=42,
                        help="UMAP random_state (-1 for None)")

    # Fit on sample, then transform all
    parser.add_argument("--fit_on_sample", action="store_true",
                        help="role×year 샘플로 fit 후 전체 문서 transform")
    parser.add_argument("--sample_per_group", type=int, default=200,
                        help="role×year 그룹별 샘플 수 (0=전체)")
    parser.add_argument("--fit_sample_per_group", type=int, default=200,
                        help="role×year 그룹별 샘플 수 (alias)")
    parser.add_argument("--max_sample_size", type=int, default=15000,
                        help="샘플 최대 크기 (0=제한 없음)")
    parser.add_argument("--sample_seed", type=int, default=42,
                        help="샘플링 시드")

    args = parser.parse_args()

    # 0. Global Seed (재현성)
    seed_everything(42)

    # -----------------------------
    # Resolve input mode & path
    # -----------------------------
    use_chunks = bool(args.use_chunks)
    use_papers = bool(args.use_papers)

    # If neither flag is provided, infer from args.in_file (backward compatible)
    if not use_chunks and not use_papers:
        in_file_path = Path(args.in_file) if (args.in_file or "").strip() else Path(args.papers_file)
        if is_chunks_jsonl(in_file_path):
            use_chunks = True
        elif is_papers_jsonl(in_file_path):
            use_papers = True
        else:
            # default to papers if ambiguous
            use_papers = True

    if use_chunks and use_papers:
        raise ValueError("둘 중 하나만 선택하세요: --use_chunks 또는 --use_papers")

    in_path = Path(args.chunks_file if use_chunks else args.papers_file if use_papers else args.in_file)

    # [Info] 입력 파일 상태 확인 (사용자 검증용)
    if in_path.exists():
        stat = in_path.stat()
        mod_time = datetime.fromtimestamp(stat.st_mtime).strftime('%Y-%m-%d %H:%M:%S')
        file_size_mb = stat.st_size / (1024 * 1024)
        print(f"[INFO] Input File: {in_path} (Modified: {mod_time}, Size: {file_size_mb:.2f} MB)")
        # 경고: 파일이 너무 오래된 경우 (예: 24시간 이상)
        if (datetime.now().timestamp() - stat.st_mtime) > 86400:
            print(f"[WARNING] 입력 파일이 24시간 이상 경과했습니다. 최신 데이터를 사용하려면 전처리(02_prepare_chunks 등)를 재실행하세요.")
    else:
        # If the chosen file does not exist, try sensible fallbacks
        fallback_candidates = []
        if use_chunks:
            fallback_candidates = [Path(args.papers_file)]
        elif use_papers:
            fallback_candidates = [Path(args.chunks_file)]
        else:
            fallback_candidates = [Path(args.papers_file), Path(args.chunks_file)]

        for fallback in fallback_candidates:
            if fallback.exists():
                in_path = fallback
                use_papers = is_papers_jsonl(fallback)
                use_chunks = is_chunks_jsonl(fallback)
                stat = in_path.stat()
                mod_time = datetime.fromtimestamp(stat.st_mtime).strftime('%Y-%m-%d %H:%M:%S')
                file_size_mb = stat.st_size / (1024 * 1024)
                print(f"[WARNING] Input file not found. Fallback to: {in_path} (Modified: {mod_time}, Size: {file_size_mb:.2f} MB)")
                break
        else:
            raise FileNotFoundError(f"Input file not found: {in_path}")

    base_out_dir = Path(args.out_dir)
    base_out_dir.mkdir(parents=True, exist_ok=True)

    if use_papers:
        record_label = "papers"
    elif use_chunks:
        record_label = "chunks"
    else:
        record_label = "sections"
    if args.no_run_subdir:
        out_dir = base_out_dir
    else:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")

        # 자동 run_name 생성 시 issue_role 조건 반영
        if (args.run_name or "").strip():
            run_name = args.run_name.strip()
        else:
            excluded_roles = set(parse_csv_list(args.exclude_issue_roles))
            included_roles = set(parse_csv_list(getattr(args, "include_issue_roles", "")))

            if "EDITORIAL" in excluded_roles:
                prefix = f"{record_label}_no_editorial"
            elif included_roles and len(included_roles) == 1:
                role = list(included_roles)[0].lower()
                prefix = f"{record_label}_{role}"
            elif included_roles:
                prefix = f"{record_label}_subset"
            else:
                prefix = record_label

            run_name = f"{prefix}_{ts}"
        out_dir = base_out_dir / "sub_runs" / run_name
        out_dir.mkdir(parents=True, exist_ok=True)

    if args.write_latest_pointer:
        try:
            pointer = base_out_dir / f"latest_{record_label}_run.txt"
            _safe_write_text(pointer, str(out_dir.resolve()))
            print(f"[INFO] Wrote latest pointer: {pointer}")
        except Exception as e:
            print(f"[WARNING] Failed to write latest pointer: {e}")

    print(f"Loading data from {in_path}...")
    if use_papers:
        sections = load_papers(in_path)
    elif use_chunks:
        sections = load_chunks(in_path)
    else:
        sections = load_sections(in_path)
    if use_papers:
        record_label = "papers"
    elif use_chunks:
        record_label = "chunks"
    else:
        record_label = "sections"

    # Fast preset
    if args.fast:
        args.no_calc_probs = True
        # topic reduction이 매우 오래 걸릴 수 있어 fast에서는 기본적으로 건너뜀
        args.nr_topics = "none"
        if args.max_features > 3000:
            args.max_features = 3000
        if args.n_components > 5:
            args.n_components = 5
        if args.min_df < 5:
            args.min_df = 5
        print("[INFO] FAST preset enabled: nr_topics=none, no_calc_probs=True, n_components<=5")
        print("[INFO] (품질 유지를 위해 Kiwi 형태소 분석기는 유지합니다)")

    # Optional: exclude specific corner tags (e.g., 번역점검)
    excluded_corners = set(parse_csv_list(args.exclude_corner_tags))
    if excluded_corners:
        before = len(sections)
        sections = [s for s in sections if (s.get("corner_tag_norm") or "") not in excluded_corners]
        after = len(sections)
        print(f"[INFO] Excluded corners={sorted(excluded_corners)}: {before} -> {after} sections")
    excluded_roles = set(parse_csv_list(args.exclude_issue_roles))
    if excluded_roles:
        before = len(sections)
        sections = [s for s in sections if (s.get("issue_role") or "") not in excluded_roles]
        after = len(sections)
        print(f"[INFO] Excluded issue_roles={sorted(excluded_roles)}: {before} -> {after} sections")

    included_roles = set(parse_csv_list(getattr(args, "include_issue_roles", "")))
    if included_roles:
        before = len(sections)
        sections = [s for s in sections if (s.get("issue_role") or "") in included_roles]
        after = len(sections)
        print(f"[INFO] Included issue_roles={sorted(included_roles)}: {before} -> {after} sections")

    # Stopwords & Preprocessing
    core_stopwords = load_all_stopwords("stopwords")

    # 기존 파일 기반 불용어도 추가 (호환성)
    stopwords_file = Path(args.stopwords_file)
    extra_stopwords = load_stopwords_file(stopwords_file)
    sampled_extra = select_stopwords(set(extra_stopwords), ratio=args.stopwords_ratio)

    # [강화] 통합된 불용어 집합 구성
    # (기본) core + extra(파일) + 영어 불용어
    stopwords = core_stopwords | set(sampled_extra) | {w.lower() for w in ENGLISH_STOP_WORDS}

    # [HARD STOPWORDS] 대표 키워드로 절대 올라오면 안 되는 토큰들 (확장형)
    HARD_STOPWORDS = {
        # 서술/기능어 성격 (대표 키워드 금지)
        "있다", "있는", "있었", "있으며", "있어", "있어서",
        "하다", "하는", "하며", "하였다", "해서",
        "대한", "대해", "위한", "관련", "통해",
        "것", "것이다", "것은", "것을", "것이", "것들", "것도", "것으로",
        "수", "등", "및", "때문", "경우",
        "자신", "우리", "그것", "같은", "이번",

        # 프로젝트/코너 고유명
        "안과밖", "영미연", "책머리", "책머리에", "권두언", "창간사",

        # 조사/접속 등이 단독 토큰으로 남는 경우 방지
        "과", "와",

        # 번역/메타
        "번역", "번역점검",

        # 매우 짧은 형태소가 토큰으로 남는 경우 방지
        "안", "밖", "안과", "밖에", "안에",
    }

    stopwords = stopwords | HARD_STOPWORDS

    print(
        f"[INFO] Stopwords: core={len(core_stopwords)}, english={len(ENGLISH_STOP_WORDS)}, "
        f"extra_total={len(extra_stopwords)}, extra_used={len(sampled_extra)} (ratio={args.stopwords_ratio})"
    )

    calc_probs = not args.no_calc_probs  # 기본 True, --no_calc_probs 시 False

    embedding_cache_dir = Path(args.embedding_cache_dir)
    use_embedding_cache = not args.no_embedding_cache
    cache_extra = f"{record_label}|in={in_path.resolve()}|text_priority=text_clean_or_text|embed_view=sections_abs_intro_concl_head5000_no_refs"

    effective_sample_per_group = args.fit_sample_per_group if args.fit_sample_per_group is not None else args.sample_per_group

    topic_model, full_topics, probs, valid_indices = run_topic_modeling(
        sections,
        embedding_model_name=args.embedding_model,
        embedding_view=args.embedding_view,
        min_topic_size=args.min_topic_size,
        hdbscan_min_samples=args.hdbscan_min_samples,
        hdbscan_cluster_selection_method=args.hdbscan_cluster_selection_method,
        nr_topics=args.nr_topics,
        n_neighbors=args.n_neighbors,
        n_components=args.n_components,
        min_dist=args.min_dist,
        min_df=args.min_df,
        max_df=args.max_df,
        max_features=args.max_features,
        allow_english_tokens=args.allow_english_tokens,
        stopwords=stopwords,
        calculate_probabilities=calc_probs,
        reduce_outliers=args.reduce_outliers,
        reduce_outliers_strategy=args.reduce_outliers_strategy,
        reduce_outliers_threshold=args.reduce_outliers_threshold,
        embedding_cache_dir=embedding_cache_dir,
        use_embedding_cache=use_embedding_cache,
        embedding_cache_extra=cache_extra,
        show_tfidf_progress=args.tfidf_progress,
        simple_tokenizer=args.simple_tokenizer,
        batch_size=args.batch_size,
        max_seq_length=args.max_seq_length,
        fp16=args.fp16,
        n_jobs=args.n_jobs,
        umap_random_state=args.umap_random_state,
        fit_on_sample=args.fit_on_sample,
        sample_per_group=effective_sample_per_group,
        max_sample_size=args.max_sample_size,
        sample_seed=args.sample_seed,
        pretokenize_kiwi=args.pretokenize_kiwi,
        token_cache_dir=Path(args.token_cache_dir),
        use_token_cache=not args.no_token_cache,
    )

    # Save Model - safetensors 형식으로 저장
    if args.save_model:
        model_path = out_dir / "bertopic_model"
        print(f"[INFO] Saving model to {model_path}...")
        try:
            topic_model.save(str(model_path), serialization="safetensors", save_embedding_model=args.embedding_model)
        except Exception as e:
            print(f"[WARNING] safetensors 저장 실패, pickle로 시도: {e}")
            try:
                topic_model.save(str(model_path), serialization="pickle")
            except Exception as e2:
                print(f"[ERROR] 모델 저장 실패: {e2}")

    # Info Extraction
    topic_info = topic_model.get_topic_info()
    
    # ------------------------------------------------------------
    # Re-index topics (export-only): 1부터 시작, Count 내림차순 기준으로 재번호 부여
    # IMPORTANT: 모델/키워드/Name 생성 단계에서는 "원래 Topic ID"를 유지해야 한다.
    # ------------------------------------------------------------
    topic_info["Topic_Orig"] = topic_info["Topic"].astype(int)

    topic_info_non_outlier = topic_info[topic_info["Topic_Orig"] >= 0].copy()
    topic_info_non_outlier = topic_info_non_outlier.sort_values(
        by="Count", ascending=False
    ).reset_index(drop=True)

    # old_topic_id -> new_topic_id (1부터)
    topic_id_map_new = {int(old_tid): i + 1 for i, old_tid in enumerate(topic_info_non_outlier["Topic_Orig"].tolist())}

    # NEW id -> OLD id (for model lookups)
    topic_id_map_inv = {v: k for k, v in topic_id_map_new.items()}

    def _map_topic_export(tid):
        tid = int(tid)
        if tid >= 0:
            return int(topic_id_map_new.get(tid, tid))
        return tid  # -1 등은 그대로

    # 새 번호는 별도 컬럼에만 보관 (아직 Topic / full_topics를 덮어쓰지 않음!)
    topic_info["Topic_New"] = topic_info["Topic_Orig"].apply(_map_topic_export)

    # Apply remap to assignments early so downstream exports use NEW ids
    full_topics = [
        int(topic_id_map_new.get(int(t), int(t))) if (t is not None and int(t) >= 0) else t
        for t in full_topics
    ]

    # [NEW] 토픽별 문서 텍스트 모아두기 (키워드가 '몇 편'에 걸쳐 등장하는지 빠르게 체크)
    # - 이 시점의 sections에는 아직 topic_id가 없을 수 있으므로(full_topics 기준으로 안전하게 매핑)
    # - substring 포함 여부로만 체크하므로 매우 빠름
    topic_doc_map: Dict[int, List[str]] = {}
    for i, sec in enumerate(sections):
        tid_i = full_topics[i]
        if tid_i is None:
            continue
        try:
            tid_i = int(tid_i)
        except Exception:
            continue
        if tid_i < 0:
            continue
        txt = (sec.get("text_clean") or sec.get("text") or "").strip()
        if not txt:
            continue
        topic_doc_map.setdefault(tid_i, []).append(txt)

    # 키워드를 명사 원형으로 정규화
    kiwi = get_global_kiwi()
    topic_details_cache = {}

    # [설정] 키워드 풀/최종 개수 (요청: raw 키워드 30개 저장, 최종 대표 키워드 5개 사용)
    RAW_KEYWORD_POOL = 500
    TOP_N_KEYWORDS_RAW = 50
    TARGET_KEYWORD_COUNT = 10
    global_seen_keywords = set()  # 토픽 간 중복 억제용

    for _, row in topic_info.iterrows():
        tid_old = int(row["Topic_Orig"])         # 모델 접근용(원래 id)
        tid_new = int(row["Topic_New"])          # export용(1부터, 내림차순)
        if tid_old < 0:
            continue

        # 모델 접근은 반드시 old id
        topic_words = topic_model.get_topic(tid_old) or []
        # Unfiltered raw keywords for export
        raw_keywords = [w for (w, _s) in topic_words[:TOP_N_KEYWORDS_RAW]]
        # Candidate pool for cleaned keywords (allow larger pool than 50)
        raw_keywords_pool = [w for (w, _s) in topic_words[:RAW_KEYWORD_POOL]]

        # [정제] Raw 키워드도 사람이 보는 용도이므로, 대표 키워드로 나오면 안 되는 토큰은 제거
        # NOTE: Keywords_Raw는 토픽 요약용으로 "최대 50개"를 안정적으로 채우는 것이 목적.
        #       너무 엄격한 필터링으로 개수가 부족해지면, 단계적으로 조건을 완화하여 TOP_N_KEYWORDS_RAW까지 채운다.

        def _is_forbidden(token: str) -> bool:
            if token in stopwords or token in HARD_STOPWORDS or token in FORBIDDEN_KEYWORDS:
                return True
            if any(sub in token for sub in FORBIDDEN_KEYWORD_SUBSTRINGS):
                return True
            return False

        def _push(out: List[str], seen: set, token: str) -> bool:
            t = (token or "").strip()
            if not t:
                return False
            if t in seen:
                return False
            out.append(t)
            seen.add(t)
            return True

        raw_keywords_filtered: List[str] = []
        seen_raw = set()

        # Tier 1) 가장 엄격: 한글 명사/명사구만 + 금지어 제거
        for w in raw_keywords_pool:
            ww = (w or "").strip()
            if not ww:
                continue
            if _is_forbidden(ww):
                continue
            if not re.fullmatch(r"[가-힣]+( [가-힣]+)*", ww):
                continue
            _push(raw_keywords_filtered, seen_raw, ww)
            if len(raw_keywords_filtered) >= TOP_N_KEYWORDS_RAW:
                break

        # Tier 2) 완화: 금지어만 제거 + 문자 범위는 완화(영문/숫자 포함 가능), 너무 짧은 토큰은 제외
        if len(raw_keywords_filtered) < TOP_N_KEYWORDS_RAW:
            for w in raw_keywords_pool:
                ww = (w or "").strip()
                if not ww:
                    continue
                if _is_forbidden(ww):
                    continue
                # 너무 짧은 토큰은 제외
                if len(ww) < 2:
                    continue
                _push(raw_keywords_filtered, seen_raw, ww)
                if len(raw_keywords_filtered) >= TOP_N_KEYWORDS_RAW:
                    break

        # Tier 3) 최후: 어떤 이유로든 부족하면 원본에서 그대로 채움(중복/공백만 방지)
        if len(raw_keywords_filtered) < TOP_N_KEYWORDS_RAW:
            for w in raw_keywords_pool:
                ww = (w or "").strip()
                if not ww:
                    continue
                if len(ww) < 2:
                    continue
                _push(raw_keywords_filtered, seen_raw, ww)
                if len(raw_keywords_filtered) >= TOP_N_KEYWORDS_RAW:
                    break

        # 최종: TOP_N_KEYWORDS_RAW개로 고정(더 많아지는 경우 방지)
        raw_keywords_filtered = raw_keywords_filtered[:TOP_N_KEYWORDS_RAW]

        # 키워드 정규화 (조사 제거, 명사 원형 추출)
        normalized_keywords = normalize_keywords(raw_keywords_pool, kiwi, stopwords=stopwords)

        # [NEW] 대표 키워드가 '토픽 내 여러 논문'에 걸쳐 등장하는지 확인 (희귀 1회성 고유명사 제거)
        docs_in_topic = topic_doc_map.get(int(tid_new), [])
        if docs_in_topic and normalized_keywords:
            topic_size = len(docs_in_topic)
            support_min = max(2, int(round(topic_size * 0.05)))  # 최소 2편 또는 토픽의 8%
            support_cache: Dict[str, int] = {}
            for kw in normalized_keywords:
                if kw in support_cache:
                    continue
                support_cache[kw] = sum(1 for d in docs_in_topic if kw in d)

            supported = [kw for kw in normalized_keywords if support_cache.get(kw, 0) >= support_min]

            # 너무 공격적이면 되돌림(키워드 부족 방지)
            if len(supported) >= min(3, TARGET_KEYWORD_COUNT):
                normalized_keywords = supported

        # 중복 제거 후 상위 N개 선택 (1차: 전역 중복 피하기, 2차: 부족하면 허용하지 않음)
        keywords = []
        local_seen = set()
        # 1차: 전역 중복 회피
        for kw in normalized_keywords:
            if kw in local_seen or kw in global_seen_keywords:
                continue
            keywords.append(kw)
            local_seen.add(kw)
            if len(keywords) >= TARGET_KEYWORD_COUNT:
                break
        # 2차: 그래도 부족하면 전역 중복을 일부 허용하여 5개를 채움
        # (Name/CustomName은 상위 3개만 쓰므로, 4~5번째는 중복 허용해도 영향이 적음)
        if len(keywords) < TARGET_KEYWORD_COUNT:
            for kw in normalized_keywords:
                if kw in local_seen:
                    continue
                # 금지어/불용어는 normalize_keywords에서 이미 제거됨
                keywords.append(kw)
                local_seen.add(kw)
                if len(keywords) >= TARGET_KEYWORD_COUNT:
                    break

        global_seen_keywords.update(keywords)

        t_name = (str(row.get('Name') or '').strip()) or f"Topic {tid_new}"

        topic_details_cache[tid_new] = {
            "name": t_name,
            "keywords": raw_keywords_filtered,  # 사람이 보는(정제+완화 채움) 키워드 리스트
            "raw_keywords": raw_keywords,        # 모델이 준 raw 후보(무필터)
        }

    # -----------------------------------------------------------------
    # (Optional) Topic -> Category (Hierarchy) mapping (export-only)
    # - 토픽(=chunk subtopic)을 상위 카테고리로 묶어, 계층적 정리용 매핑을 제공한다.
    # - 모델 자체를 변형(reduce_topics)하지 않고, 후처리로만 clustering 한다.
    # -----------------------------------------------------------------
    topic_to_category = {}  # NEW(export topic id) -> category_id (1..K)
    category_names = {}     # category_id -> name

    if args.hierarchy_export:
        try:
            from sklearn.cluster import AgglomerativeClustering

            # 1) topic_embeddings_는 "원래 topic id"(Topic_Orig) 순서와 반드시 일치하지 않을 수 있으므로
            #    get_topic_info()의 Topic 컬럼 순서로 정렬해 매핑을 만든다.
            ti_model = topic_model.get_topic_info()
            topic_ids_model_order = [int(t) for t in ti_model["Topic"].tolist() if int(t) >= 0]

            emb = getattr(topic_model, "topic_embeddings_", None)
            if emb is None or len(topic_ids_model_order) == 0:
                print("[WARNING] hierarchy_export: topic_embeddings_ not available. Skip hierarchy export.")
            else:
                # embeddings 행 수가 topic 수와 다를 수 있으므로 안전하게 자른다
                n_use = min(len(topic_ids_model_order), int(getattr(emb, "shape", [0])[0]))
                topic_ids_model_order = topic_ids_model_order[:n_use]
                emb_mat = np.asarray(emb)[:n_use]

                # 2) cosine 유사도 기반 clustering을 위해 L2 normalize 후 euclidean을 사용 (안정적/버전호환)
                norms = np.linalg.norm(emb_mat, axis=1, keepdims=True)
                norms[norms == 0] = 1.0
                emb_unit = emb_mat / norms

                # 3) 클러스터 개수 결정 (토픽 수보다 클 수 없음)
                k = int(args.hierarchy_n_categories)
                if k < 2:
                    k = 2
                if k > len(topic_ids_model_order):
                    k = len(topic_ids_model_order)

                linkage = str(args.hierarchy_linkage)
                if linkage == "ward":
                    # ward는 euclidean만 지원하므로 unit vector에 그대로 사용
                    model_cat = AgglomerativeClustering(n_clusters=k, linkage="ward")
                else:
                    # sklearn 버전 차이를 흡수: metric 파라미터가 없을 수 있어 euclidean로 통일
                    model_cat = AgglomerativeClustering(n_clusters=k, linkage=linkage)

                labels = model_cat.fit_predict(emb_unit)

                # 4) old_topic_id -> category_id (1..K)
                old_to_cat = {int(tid_old): int(lbl) + 1 for tid_old, lbl in zip(topic_ids_model_order, labels)}

                # 5) NEW(export) topic id 기준으로 매핑 구성
                #    - export Topic_New는 이미 topic_id_map_new로 계산되어 있음
                for old_tid, new_tid in topic_id_map_new.items():
                    if int(old_tid) in old_to_cat:
                        topic_to_category[int(new_tid)] = int(old_to_cat[int(old_tid)])

                # 6) 카테고리 이름 생성: 소속 토픽들의 대표 키워드 상위 3개 결합
                #    topic_details_cache는 NEW topic id 기준으로 키워드(정제)를 가지고 있음
                cat_kw = {}  # cat_id -> list of keywords
                for t_new, cat_id in topic_to_category.items():
                    kws = topic_details_cache.get(int(t_new), {}).get("keywords", [])
                    if kws:
                        cat_kw.setdefault(int(cat_id), []).extend([k for k in kws if k])

                from collections import Counter
                for cat_id, kws in cat_kw.items():
                    top3 = [w for (w, _c) in Counter(kws).most_common(3)]
                    category_names[int(cat_id)] = " · ".join(top3) if top3 else f"Category {cat_id}"

                # 7) 매핑 CSV 저장 (topic_summary에 join해서 쓰기 편하게)
                rows = []
                for t_new in sorted(topic_to_category.keys()):
                    cat_id = int(topic_to_category[t_new])
                    rows.append({
                        "category_id": cat_id,
                        "category_name": category_names.get(cat_id, f"Category {cat_id}"),
                        "topic_id": int(t_new),
                        "topic_name": (topic_details_cache.get(int(t_new), {}).get("name", "") or f"Topic {t_new}").strip(),
                    })

                out_cat = out_dir / "topic_category_map.csv"
                pd.DataFrame(rows, columns=["category_id", "category_name", "topic_id", "topic_name"]).to_csv(
                    out_cat, index=False, encoding="utf-8-sig"
                )
                print(f"[OUTPUT] {out_cat}")

        except Exception as e:
            print(f"[WARNING] hierarchy_export failed: {e}")

    def _make_clean_topic_name(kws: List[str], fallback: str) -> str:
        # 상위 3개 키워드로 토픽명 생성 (항상 3개를 목표로)
        kws = [k for k in (kws or []) if k]
        if not kws:
            return fallback
        return " · ".join(kws[:3])

   # [정제] BERTopic이 자동 생성한 Name은 내부 c-TF-IDF 상위어를 그대로 쓰므로
    # stopwords/금지어가 섞일 수 있다. 우리가 정제한 keywords로 Name/CustomName을 덮어쓴다.
    if "Name" in topic_info.columns:
        topic_info["CustomName"] = topic_info["Topic_New"].apply(
            lambda tid: _make_clean_topic_name(
                topic_details_cache.get(int(tid), {}).get("keywords", []),
                f"Topic {int(tid)}"
            )
        )
        topic_info["Name"] = topic_info["CustomName"]

    # 1. Update Sections with Topics
    processed_sections = []

    # Pre-process top topics if probs exist (soft assignment)
    top_topics_map = {}  # idx -> list of {topic_id, prob}
    if calc_probs and probs is not None:
        has_full_probs = (len(probs.shape) == 2) if hasattr(probs, 'shape') else False
        if has_full_probs:
            topic_id_map = list(range(int(probs.shape[1])))
            try:
                prob_topic_info = topic_model.get_topic_info()
                topic_ids = prob_topic_info["Topic"].tolist()
                topic_ids_no_outlier = [t for t in topic_ids if t != -1]
                if len(topic_ids_no_outlier) == probs.shape[1]:
                    topic_id_map = topic_ids_no_outlier
                elif len(topic_ids) == probs.shape[1]:
                    topic_id_map = topic_ids
                else:
                    print("[WARNING] Prob/topic mapping mismatch. Using column indices as topic_id.")
                if topic_id_map != sorted(topic_id_map):
                    print("[INFO] Prob/topic mapping uses model topic order (non-sorted).")
            except Exception:
                print("[WARNING] Failed to read topic_info. Using column indices as topic_id.")

            print(f"[INFO] Extracting Top-{args.top_n_topics} topics with min_p={args.min_topic_prob}...")
            for i, doc_probs in enumerate(probs):
                top_indices = np.argsort(doc_probs)[::-1][:args.top_n_topics]
                selected = []
                for t_idx in top_indices:
                    p_val = float(doc_probs[t_idx])
                    if p_val >= args.min_topic_prob:
                        topic_id_old = int(topic_id_map[t_idx]) if t_idx < len(topic_id_map) else int(t_idx)

                        # Remap to NEW(export) topic ids so downstream ranking/visualization is consistent
                        if topic_id_old >= 0 and topic_id_old in topic_id_map_new:
                            topic_id_final = int(topic_id_map_new[topic_id_old])
                        else:
                            topic_id_final = int(topic_id_old)

                        selected.append({"topic_id": topic_id_final, "prob": round(p_val, 4)})

                valid_doc_idx = valid_indices[i]
                top_topics_map[valid_doc_idx] = selected

    for i, section in enumerate(sections):
        tid = full_topics[i]

        # Topic Metadata
        if tid != -2:
            cache = topic_details_cache.get(int(tid)) if tid is not None else None
            if cache:
                keywords = cache['keywords']
                t_name = cache['name']
            else:
                # Fallback
                tid_old_fb = int(topic_id_map_inv.get(int(tid), int(tid)))
                t_info = topic_model.get_topic(tid_old_fb)
                keywords = [w[0] for w in t_info[:5]] if t_info else []
                t_name = f"Topic {tid}"

            section["topic_id"] = int(tid)
            section["topic_name"] = t_name
            section["topic_keywords"] = keywords

            # Top-N topics (soft assignment)
            if i in top_topics_map:
                section["top_topics"] = top_topics_map[i]
            else:
                section["top_topics"] = []
        else:
            section["topic_id"] = None
            section["topic_name"] = None
            section["topic_keywords"] = []
            section["top_topics"] = []

        processed_sections.append(section)

    # Save records with topics
    out_jsonl = out_dir / f"{record_label}_with_topics.jsonl"
    save_jsonl(processed_sections, out_jsonl)

    # (NEW) Save a paper-level topic assignment CSV for downstream analysis/visualization
    if use_papers:
        try:
            csv_path = save_paper_topic_assignments_csv(processed_sections, out_dir)
            print(f"[OUTPUT] {csv_path}")
        except Exception as e:
            print(f"[WARNING] Failed to write paper_topic_assignments.csv: {e}")
    
    # (NEW) Save a chunk-level topic assignment CSV when running in chunks mode
    if use_chunks:
        try:
            csv_path = save_chunk_topic_assignments_csv(processed_sections, out_dir)
            print(f"[OUTPUT] {csv_path}")
        except Exception as e:
            print(f"[WARNING] Failed to write chunk_topic_assignments.csv: {e}")
        # (NEW) Also write aggregated paper_topic_assignments.csv for chunks runs
    if use_chunks:
        try:
            csv_path = save_paper_topic_assignments_from_chunks(processed_sections, out_dir)
            print(f"[OUTPUT] {csv_path}")
        except Exception as e:
            print(f"[WARNING] Failed to write aggregated paper_topic_assignments.csv from chunks: {e}")

    # 각 토픽에서 "앞쪽" 대신, 해당 토픽에 대한 대표성(peak)이 높은 문서/청크를 최대 5개까지 수집
    # - 확률(probs/top_topics)이 있으면 해당 토픽의 prob가 큰 순으로 선정
    # - 확률이 없으면(또는 매핑 실패 시) 등장 순서 대신 topic_id 기준으로 1.0 점수로 처리

    from collections import defaultdict

    # tid -> dict of paper_id -> (score, formatted_snippet)
    rep_items_map: Dict[int, Dict[str, Tuple[float, str]]] = defaultdict(dict)

    def _best_prob_for_assigned_topic(doc_idx: int, assigned_tid: int) -> float:
        """Return probability for the assigned topic from top_topics_map if available."""
        try:
            tlist = top_topics_map.get(doc_idx, [])
            # 1) Direct match with NEW(export) topic_id
            for tp in tlist:
                if int(tp.get("topic_id")) == int(assigned_tid):
                    return float(tp.get("prob", 0.0))

            # 2) Fallback: NEW -> OLD and try again (legacy mixed runs)
            assigned_old = topic_id_map_inv.get(int(assigned_tid))
            if assigned_old is not None:
                assigned_old = int(assigned_old)
                for tp in tlist:
                    if int(tp.get("topic_id")) == assigned_old:
                        return float(tp.get("prob", 0.0))
        except Exception:
            pass
        return 0.0

    def _paper_title_and_issue(s: Dict[str, Any]) -> Tuple[str, str]:
        """Return (title, issue_str) using both top-level and paper_info when present."""
        pi = s.get("paper_info") if isinstance(s.get("paper_info"), dict) else {}
        title = (s.get("title") or pi.get("title") or "").strip()
        issue = (
            s.get("issue_no")
            or s.get("issue_number")
            or s.get("issue")
            or s.get("issue_num")
            or s.get("no")
            or pi.get("issue_no")
            or pi.get("issue_number")
            or pi.get("issue")
            or pi.get("issue_num")
            or pi.get("no")
            or ""
        )
        issue = str(issue).strip()
        return title, issue

    def _format_paper_title_with_issue(s: Dict[str, Any]) -> str:
        title, issue = _paper_title_and_issue(s)
        if not title:
            return ""
        if not issue:
            return title
        if issue.endswith("호"):
            return f"{title}({issue})"
        return f"{title}({issue}호)"

    def _format_chunk_snippet(s: Dict[str, Any]) -> str:
        """Chunk run: compact snippet for topic_summary.

        Format: <title>(<issue_no>호 <chunk_id>)
        Example: 나비 이야기: 인류세 시학 시론(59호 c03)
        """
        title = (_get_from_rec_or_paper_info(s, "title", "") or "").strip()
        if not title:
            title = "(no_title)"

        issue_no_num = _extract_issue_no_num(s)
        chunk_id = (s.get("chunk_id") or "").strip()

        if issue_no_num is not None and chunk_id:
            return f"{title}({int(issue_no_num)}호 {chunk_id})"
        if issue_no_num is not None:
            return f"{title}({int(issue_no_num)}호)"
        if chunk_id:
            return f"{title}({chunk_id})"
        return title

    for idx, s in enumerate(processed_sections):
        tid = s.get("topic_id")
        if tid is None or tid == -1 or tid == -2:
            continue
        try:
            tid_int = int(tid)
        except Exception:
            continue
        if tid_int < 0:
            continue

        is_chunk = bool(s.get("chunk_id"))
        if is_chunk:
            snippet = _format_chunk_snippet(s)
        else:
            snippet = _format_paper_title_with_issue(s)

        if not snippet:
            continue

        score = _best_prob_for_assigned_topic(idx, tid_int)

        # Deduplicate by paper_id: keep only the highest-scoring chunk per paper
        pid = str(s.get("paper_id") or _get_from_rec_or_paper_info(s, "paper_id") or "").strip()
        if not pid:
            pid = f"__no_paper__{idx}"

        prev = rep_items_map[tid_int].get(pid)
        if (prev is None) or (float(score) > float(prev[0])):
            rep_items_map[tid_int][pid] = (float(score), snippet)

    def _titles_snippet(tid: int) -> str:
        d = rep_items_map.get(int(tid), {})
        if not d:
            return ""

        # peak 대표성 높은 순(확률 높은 순)으로 상위 10개
        items_sorted = sorted(d.values(), key=lambda x: x[0], reverse=True)

        top: List[str] = []
        seen = set()
        for score, snip in items_sorted:
            if not snip:
                continue
            if snip in seen:
                continue
            seen.add(snip)
            top.append(snip)
            if len(top) >= 10:
                break

        return " || ".join(top)
    
    def _ctfidf_raw_keywords(topic_id: int, top_n: int = 50) -> List[str]:
        """Extract top-N keywords directly from BERTopic's c-TF-IDF matrix.

        - Input `topic_id` is the NEW(export) id.
        - Map NEW -> ORIGINAL id for c_tf_idf_ row lookup.
        - Use BERTopic's internal get_topic_info() ordering to align rows.
        """
        try:
            tid_new = int(topic_id)
        except Exception:
            return []
        if tid_new < 0:
            return []

        # NEW -> ORIGINAL
        tid_old = int(topic_id_map_inv.get(tid_new, tid_new))

        # Feature names
        try:
            feats = topic_model.vectorizer_model.get_feature_names_out()
        except Exception:
            try:
                feats = topic_model.vectorizer_model.get_feature_names()
            except Exception:
                return []

        ctf = getattr(topic_model, "c_tf_idf_", None)
        if ctf is None:
            return []

        # Build topic order aligned with c_tf_idf_ rows
        try:
            _ti = topic_model.get_topic_info()
            topics_all = [int(x) for x in _ti["Topic"].tolist()]
        except Exception:
            topics_all = []

        if not topics_all:
            return []

        # ✅ topics_list 항상 정의되도록 보장
        if ctf.shape[0] == len(topics_all):
            topics_list = topics_all
        else:
            # Common case: c_tf_idf_ excludes -1 row
            topics_list = [t for t in topics_all if t != -1]

        topic_to_row = {t: i for i, t in enumerate(topics_list)}
        if tid_old not in topic_to_row:
            return []

        row_idx = topic_to_row[tid_old]

        # Extract row (sparse -> dense)
        try:
            row = ctf[row_idx]
            if hasattr(row, "toarray"):
                row = row.toarray().ravel()
            else:
                row = np.asarray(row).ravel()
        except Exception:
            return []

        if getattr(row, "size", 0) == 0:
            return []

        k = int(top_n) if top_n else 0
        if k <= 0:
            return []
        k = min(k, int(row.size))

        # Top-k indices by score
        try:
            idx = np.argpartition(row, -k)[-k:]
            idx = idx[np.argsort(row[idx])[::-1]]
        except Exception:
            idx = np.argsort(row)[::-1][:k]

        out: List[str] = []
        for j in idx:
            try:
                term = feats[int(j)]
            except Exception:
                continue
            term = (str(term) if term is not None else "").strip()
            if not term:
                continue
            out.append(term)
            if len(out) >= k:
                break
        return out

    # Apply NEW topic ids for summary/export tables
    topic_info["Topic"] = topic_info["Topic_New"].astype(int)
    topic_info = topic_info.sort_values(by="Topic", ascending=True).reset_index(drop=True)


    # 2. Topic Summary CSV
    # 키워드 컬럼 저장
    if True:
        # 사람이 보는 정제 키워드
        topic_info['Keywords'] = topic_info['Topic'].apply(
            lambda tid: ", ".join(topic_details_cache.get(int(tid), {}).get('keywords', []))
        )

    # Keywords_Raw: c-TF-IDF에서 직접 top-N 추출 
    topic_info['Keywords_Raw'] = topic_info['Topic'].apply(
        lambda tid: ", ".join(_ctfidf_raw_keywords(int(tid), top_n=TOP_N_KEYWORDS_RAW))
    )

    # 대표 논문 제목 스니펫 (topic_info에 Representative_Docs가 있더라도 제목을 우선 제공)
    topic_info['Representative_Titles_Snippet'] = topic_info['Topic'].apply(lambda tid: _titles_snippet(int(tid)))

    summary_cols = ['Topic', 'Count', 'Name', 'Keywords', 'Keywords_Raw', 'Representative_Titles_Snippet']
    if 'CustomName' in topic_info.columns:
        summary_cols.insert(3, 'CustomName')

    # (Optional) add category columns to topic_summary.csv (join-friendly)
    if args.hierarchy_export and topic_to_category:
        final_summary_df = topic_info[[c for c in summary_cols if c in topic_info.columns]].copy()
        final_summary_df["category_id"] = final_summary_df["Topic"].apply(lambda t: int(topic_to_category.get(int(t), -1)))
        final_summary_df["category_name"] = final_summary_df["category_id"].apply(lambda cid: category_names.get(int(cid), "") if int(cid) > 0 else "")
        out_summary = out_dir / "topic_summary.csv"
        final_summary_df.to_csv(out_summary, index=False, encoding="utf-8-sig")
    else:
        final_summary_df = topic_info[[c for c in summary_cols if c in topic_info.columns]]
        out_summary = out_dir / "topic_summary.csv"
        final_summary_df.to_csv(out_summary, index=False, encoding="utf-8-sig")

    # 3. Role/Function Distribution Profile
    df = pd.DataFrame(processed_sections)
    df_valid = df[df['topic_id'].notna()]

    profile_df = None
    if 'issue_role' in df_valid.columns:
        role_pivot = pd.crosstab(df_valid['topic_id'], df_valid['issue_role'])
        role_pivot = role_pivot.join(topic_info.set_index('Topic')[['Name']])
        profile_df = role_pivot

    if 'function_label' in df_valid.columns:
        func_pivot = pd.crosstab(df_valid['topic_id'], df_valid['function_label'])
        if profile_df is not None:
            profile_df = pd.concat([profile_df, func_pivot], axis=1)
        else:
            profile_df = func_pivot

    out_profile = out_dir / "topic_role_profile.csv"
    if profile_df is not None:
        profile_df.to_csv(out_profile, encoding="utf-8-sig")
    else:
        topic_info.to_csv(out_profile, index=False, encoding="utf-8-sig")

    # 3b. Weighted Profile (soft assignment 기반)
    weighted = {}
    for s in processed_sections:
        tlist = s.get("top_topics", [])
        if not tlist:
            continue
        issue_role = s.get("issue_role", "")
        for tp in tlist:
            tid = int(tp.get("topic_id"))
            p = float(tp.get("prob", 0.0))
            key = (tid, issue_role)
            weighted[key] = weighted.get(key, 0.0) + p

    rows = []
    for (tid, issue_role), w in weighted.items():
        rows.append({"topic_id": tid, "issue_role": issue_role, "weight": w})
    wdf = pd.DataFrame(rows)

    if not wdf.empty:
        w_role = wdf.groupby(["topic_id", "issue_role"])["weight"].sum().reset_index()
        w_role_pivot = w_role.pivot_table(index="topic_id", columns="issue_role", values="weight", fill_value=0.0)
        w_profile = w_role_pivot.join(topic_info.set_index("Topic")["Name"], how="left")
        out_weighted = out_dir / "topic_role_profile_weighted.csv"
        w_profile.to_csv(out_weighted, encoding="utf-8-sig")
        print(f"[OUTPUT] {out_weighted}")

    # Gate Check / Metrics
    total_docs = len(valid_indices)
    outlier_count = sum(1 for t in full_topics if t == -1)
    outlier_ratio = (outlier_count / total_docs * 100) if total_docs else 0.0

    n_topics = len(topic_info[topic_info['Topic'] != -1])

    topic_counts = topic_info[topic_info['Topic'] >= 0]['Count'].tolist()
    avg_topic_size = sum(topic_counts) / len(topic_counts) if topic_counts else 0
    min_topic_size_actual = min(topic_counts) if topic_counts else 0
    max_topic_size_actual = max(topic_counts) if topic_counts else 0

    top3_coverage = sum(sorted(topic_counts, reverse=True)[:3]) / total_docs * 100 if topic_counts and total_docs else 0

    print("\n" + "=" * 60)
    print("         03_topic_modeling_bertopic.py 실행 완료")
    print("=" * 60)

    print(f"\n[모델링 결과]")
    print(f"  총 처리 문서:      {total_docs}")
    print(f"  생성된 토픽 수:    {n_topics}")
    print(f"  Outlier(-1):       {outlier_count} ({outlier_ratio:.1f}%)")

    print(f"\n[토픽 분포]")
    print(f"  평균 토픽 크기:    {avg_topic_size:.1f}")
    print(f"  토픽 크기 범위:    {min_topic_size_actual} ~ {max_topic_size_actual}")
    print(f"  상위 3 토픽 비중:  {top3_coverage:.1f}%")

    print(f"\n[상위 5개 토픽 미리보기]")
    preview_cols = ['Topic', 'Count', 'Keywords']
    if 'Keywords' in final_summary_df.columns:
        print(final_summary_df.head(6).to_string(index=False, columns=[c for c in preview_cols if c in final_summary_df.columns]))
    else:
        print(final_summary_df.head(6).to_string(index=False))

    print(f"\n[출력 파일]")
    print(f"  {out_jsonl}")
    print(f"  {out_summary}")
    print(f"  {out_profile}")

    warnings = []
    recommendations = []

    if outlier_ratio > 30:
        warnings.append(f"Outlier 비율 {outlier_ratio:.1f}%로 높음")
        recommendations.append("--min_topic_size 값을 낮추거나 --hdbscan_min_samples 값을 줄여보세요")
    elif outlier_ratio > 20:
        warnings.append(f"Outlier 비율 {outlier_ratio:.1f}%로 다소 높음")
        recommendations.append("--reduce_outliers_threshold 0.2로 높여보세요")

    if n_topics < 5:
        warnings.append(f"토픽 수 {n_topics}개로 너무 적음")
        recommendations.append("--min_topic_size 값을 낮춰보세요")
    elif n_topics > 50:
        warnings.append(f"토픽 수 {n_topics}개로 너무 많음")
        recommendations.append("--min_topic_size 값을 높이거나 --nr_topics auto를 사용하세요")

    if top3_coverage > 60:
        warnings.append(f"상위 3개 토픽이 전체의 {top3_coverage:.1f}% 차지 (불균형)")
        recommendations.append("토픽 분포가 한쪽으로 쏠려 있습니다. 데이터 특성을 확인하세요")

    if min_topic_size_actual < 5:
        warnings.append(f"가장 작은 토픽 크기 {min_topic_size_actual}개")

    if warnings:
        print(f"\n[⚠️  품질 경고]")
        for w in warnings:
            print(f"  - {w}")
        print(f"\n[💡 권장사항]")
        for r in recommendations:
            print(f"  - {r}")
    else:
        print(f"\n[✓ 품질 양호] 토픽 모델링 결과가 양호합니다.")

    print("\n" + "=" * 60)


if __name__ == "__main__":
    main()
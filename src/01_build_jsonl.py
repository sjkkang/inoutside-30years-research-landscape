#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
01_build_jsonl.py

메타데이터 엑셀(1003행) + txt(1003개)를 매칭해서 papers.jsonl을 생성합니다.
- 기본 입력:
    - data_raw/metadata.xlsx
    - data_raw/texts/*.txt
- 출력:
  - data_interim/papers.jsonl
  - data_interim/match_report.csv
  - data_interim/unmatched_metadata.csv
  - data_interim/unmatched_texts.csv

실행 예:
  python src/01_build_jsonl.py
  python src/01_build_jsonl.py --metadata data_raw/metadata.xlsx --texts_dir data_raw/texts
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import unicodedata
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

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
standardize_issue_role = _corner_mod.standardize_issue_role

# 매칭에 쓸 컬럼 후보 (엑셀 컬럼명이 조금 달라도 자동 탐색)
# (metadata.xlsx 실측 컬럼: 전체 정보, 호수, 구분, 제목, 저자, 호별수록번호, 출판년도)
COLUMN_CANDIDATES = {
    "year": ["출판년도", "발행연도", "연도", "년도", "Year", "year"],
    "issue_no": ["호수", "권호", "호", "issue", "Issue", "issue_no"],
    "issue_role": ["구분", "구성/꼭지", "구성", "꼭지", "섹션", "분류", "코너", "카테고리", "issue_role"],
    "title": ["제목", "논문명", "서명", "Title", "title"],
    "authors": ["저자", "저자명", "필자", "Authors", "authors", "author"],
    # 이 엑셀에는 페이지/저널 컬럼이 없을 수 있음 → 있으면 읽고, 없으면 빈값 처리
    "pages": ["페이지", "쪽", "Page", "pages", "pp"],
    "journal": ["학술지", "저널", "Journal", "journal"],
    # (선택) 안정적 ID 생성/정렬에 활용 가능
    "issue_item_no": ["호별수록번호", "수록번호", "번호", "item_no"],
    # (선택) 파일명 매칭 보조용(호/구분/제목/저자가 섞인 문자열)
    "full_info": ["전체 정보", "전체정보", "info", "full_info"],
}

DEFAULT_ENCODING_CANDIDATES = ["utf-8", "utf-8-sig", "cp949", "euc-kr"]

# -----------------------------
# 유틸
# -----------------------------

_FULL_INFO_TAG_RE = re.compile(r"\[([^\[\]]+)\]")
_ISSUE_NO_NUM_RE = re.compile(r"(\d+)")


def parse_issue_no_num(issue_no: str) -> Optional[int]:
    """'59호'/'59'/'제59호' 등에서 숫자만 추출해 int로 반환."""
    if not issue_no:
        return None
    m = _ISSUE_NO_NUM_RE.search(str(issue_no))
    if not m:
        return None
    try:
        return int(m.group(1))
    except Exception:
        return None


def parse_full_info(full_info: str) -> Dict[str, object]:
    """full_info에서 대괄호 태그([59호], [연작기획] 등)를 구조화.

    Returns keys:
      - tags: List[str]
      - issue_tag: Optional[str]  # 예: '59호'
      - corner_tag: Optional[str] # 예: '연작기획', '특집', '시평', ...
      - rest: str                 # 태그 제거 후 남은 본문(제목/저자 포함 문자열)
    """
    s = "" if full_info is None else str(full_info).strip()
    tags = [t.strip() for t in _FULL_INFO_TAG_RE.findall(s) if t.strip()]

    issue_tag = None
    corner_tag = None

    # 관행적으로 첫 태그가 호수인 경우가 많음: [59호]
    if tags:
        if any(ch.isdigit() for ch in tags[0]):
            issue_tag = tags[0]

    # 두 번째 태그(또는 첫 태그)가 '연작기획/특집/서평...' 같은 코너명일 가능성
    for t in tags:
        if t.endswith("호") and any(ch.isdigit() for ch in t):
            continue
        corner_tag = t
        break

    rest = _FULL_INFO_TAG_RE.sub(" ", s)
    rest = re.sub(r"\s+", " ", rest).strip()

    return {
        "tags": tags,
        "issue_tag": issue_tag,
        "corner_tag": corner_tag,
        "corner_tag_norm": normalize_corner_tag(corner_tag),
        "rest": rest,
    }
def normalize_text(s: str) -> str:
    """한국어/혼합 문자열 정규화: 공백/기호 제거 + NFKC."""
    if s is None:
        return ""
    s = str(s)
    s = unicodedata.normalize("NFKC", s)
    s = s.strip().lower()
    # 괄호/특수문자/연속 공백 정리
    s = s.replace("_", " ")  # 파일명 등에서 언더바를 공백으로 처리하여 매칭률 향상
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"[\"'“”‘’·•■◆◦▪▲▶]", " ", s)
    s = re.sub(r"[\(\)\[\]\{\}]", " ", s)
    s = re.sub(r"[^\w\s가-힣]", " ", s)  # 한글/영문/숫자/언더바 제외 제거
    s = re.sub(r"\s+", " ", s).strip()
    return s


def similarity(a: str, b: str) -> float:
    """0~1 유사도(SequenceMatcher)."""
    a_n = normalize_text(a)
    b_n = normalize_text(b)
    if not a_n or not b_n:
        return 0.0
    return SequenceMatcher(None, a_n, b_n).ratio()


def read_text_file(path: Path) -> str:
    """인코딩 후보를 돌며 텍스트를 읽음."""
    for enc in DEFAULT_ENCODING_CANDIDATES:
        try:
            return path.read_text(encoding=enc)
        except UnicodeDecodeError:
            continue
        except Exception:
            continue
    # 마지막: 바이너리로 읽고 대충 디코드
    data = path.read_bytes()
    return data.decode("utf-8", errors="replace")


# -----------------------------
# 텍스트 클린/토픽용 함수
# -----------------------------
import re

def clean_text_for_topic(text: str, corner_tag_norm: str = "") -> str:
    """토픽 모델링용 입력 텍스트 정제.

    목적:
      - 코너명/저널 메타(안과밖/책머리 등) 제거
      - 호수/섹션 라벨 제거
      - 참고문헌 이후 제거
      - URL/페이지 표기 제거
    """
    if not text:
        return ""
    t = text.replace("\r\n", "\n").replace("\r", "\n")

    # 1) 저널/코너/메타: 전체에서 제거 (임베딩 앞부분 오염 방지)
    noise_phrases = ["안과밖", "책머리", "책머리에", "권두언", "창간사", "영미연"]
    # corner_tag_norm이 있으면 추가로 제거(예: '연작기획', '특집' 등)
    if corner_tag_norm:
        noise_phrases.append(str(corner_tag_norm))

    for p in noise_phrases:
        if p:
            t = t.replace(p, " ")

    # 2) 호수/코너 라벨(예: "10호 논문", "29호 특집") 패턴 완화 제거
    t = re.sub(r"\b\d+\s*호\b", " ", t)
    t = re.sub(r"\b(특집|논문|서평|시평|기획|번역점검|연작기획|대담|좌담)\b", " ", t)

    # 3) 참고문헌/References 이후는 잘라내기 (키워드 오염 방지)
    t = re.split(r"\n?\s*(참고문헌|References)\s*\n?", t, maxsplit=1, flags=re.IGNORECASE)[0]

    # 4) URL, 페이지표기 등
    t = re.sub(r"https?://\S+", " ", t)
    t = re.sub(r"pp?\.\s*\d+([–-]\d+)?", " ", t)
    t = re.sub(r"\d+\s*쪽", " ", t)

    # 5) 공백 정리
    t = re.sub(r"\s+", " ", t).strip()
    return t


def make_topic_excerpt(text_clean: str, max_chars: int = 8000) -> str:
    """paper 1편이 너무 길어 한 문서가 복합 주제가 되는 문제를 완화하기 위해
    토픽 모델링에 넣는 텍스트 길이를 제한한다."""
    t = text_clean or ""
    if len(t) <= max_chars:
        return t
    return t[:max_chars]


def _normalize_issue_role_raw(raw: str) -> str:
    """(deprecated) corner_normalize로 위임됨. 기존 호출 호환용."""
    return str(raw) if raw is not None else ""


def pick_column(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    cols = list(df.columns)
    # 1) 완전일치
    for c in candidates:
        if c in cols:
            return c
    # 2) 공백 제거 후 유사도
    norm_map = {normalize_text(col): col for col in cols}
    for c in candidates:
        key = normalize_text(c)
        if key in norm_map:
            return norm_map[key]
    return None


@dataclass
class MetaRow:
    idx: int
    year: Optional[int]
    issue_no: Optional[str]
    issue_no_num: Optional[int]
    issue_role: str
    issue_role_raw: str
    title: str
    authors: str
    pages: str
    journal: str
    issue_item_no: Optional[int]
    full_info: str
    paper_info: Dict[str, object]
    source_meta: Dict


@dataclass
class TextFile:
    path: Path
    filename: str
    norm_filename: str


def infer_schema(df: pd.DataFrame) -> Dict[str, str]:
    schema = {}
    for key, cands in COLUMN_CANDIDATES.items():
        col = pick_column(df, cands)
        if col:
            schema[key] = col
    # 필수(title, year) 체크
    if "title" not in schema:
        raise ValueError(f"엑셀에서 제목 컬럼을 찾지 못했습니다. 현재 컬럼들: {list(df.columns)}")
    if "year" not in schema:
        raise ValueError(f"엑셀에서 연도 컬럼을 찾지 못했습니다. 현재 컬럼들: {list(df.columns)}")
    # 나머지는 없으면 빈값으로 처리
    return schema


def load_metadata(metadata_path: Path, sheet: Optional[str] = None) -> Tuple[pd.DataFrame, Dict[str, str]]:
    if sheet:
        df = pd.read_excel(metadata_path, sheet_name=sheet)
    else:
        df = pd.read_excel(metadata_path)
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    schema = infer_schema(df)
    return df, schema


def build_meta_rows(df: pd.DataFrame, schema: Dict[str, str]) -> List[MetaRow]:
    rows: List[MetaRow] = []
    for i, r in df.iterrows():
        year_val = r.get(schema["year"], None)
        year = None
        if not pd.isna(year_val):
            try:
                year = int(str(year_val).strip())
            except Exception:
                year = None

        issue_no = ""
        if "issue_no" in schema:
            issue_no_val = r.get(schema["issue_no"], "")
            issue_no = "" if pd.isna(issue_no_val) else str(issue_no_val).strip()
        issue_no_num = parse_issue_no_num(issue_no)

        issue_role_raw = ""
        if "issue_role" in schema:
            v = r.get(schema["issue_role"], "")
            issue_role_raw = "" if pd.isna(v) else str(v).strip()
        issue_role = standardize_issue_role(issue_role_raw)

        title = str(r.get(schema["title"], "")).strip() if not pd.isna(r.get(schema["title"], "")) else ""
        authors = ""
        if "authors" in schema:
            authors_val = r.get(schema["authors"], "")
            authors = "" if pd.isna(authors_val) else str(authors_val).strip()

        pages = ""
        if "pages" in schema:
            pages_val = r.get(schema["pages"], "")
            pages = "" if pd.isna(pages_val) else str(pages_val).strip()

        journal = ""
        if "journal" in schema:
            journal_val = r.get(schema["journal"], "")
            journal = "" if pd.isna(journal_val) else str(journal_val).strip()

        issue_item_no: Optional[int] = None
        if "issue_item_no" in schema:
            v = r.get(schema["issue_item_no"], None)
            if not pd.isna(v):
                try:
                    # 엑셀에서 숫자/문자 혼합 가능
                    issue_item_no = int(str(v).strip())
                except Exception:
                    issue_item_no = None

        full_info = ""
        if "full_info" in schema:
            v = r.get(schema["full_info"], "")
            full_info = "" if pd.isna(v) else str(v).strip()

        paper_info = parse_full_info(full_info)
        # issue_no가 비어있거나 '호수' 컬럼이 불안정한 경우를 대비해 full_info의 issue_tag 보강
        if not issue_no and paper_info.get("issue_tag"):
            issue_no = str(paper_info.get("issue_tag"))
            issue_no_num = parse_issue_no_num(issue_no)

        source_meta = {k: (None if pd.isna(v) else v) for k, v in r.to_dict().items()}

        rows.append(
            MetaRow(
                idx=int(i),
                year=year,
                issue_no=issue_no,
                issue_no_num=issue_no_num,
                issue_role=issue_role,
                issue_role_raw=issue_role_raw,
                title=title,
                authors=authors,
                pages=pages,
                journal=journal,
                issue_item_no=issue_item_no,
                full_info=full_info,
                paper_info=paper_info,
                source_meta=source_meta,
            )
        )
    return rows


def list_texts(texts_dir: Path) -> List[TextFile]:
    files = sorted([p for p in texts_dir.glob("**/*") if p.is_file() and p.suffix.lower() in [".txt"]])
    out: List[TextFile] = []
    for p in files:
        fname = p.name
        out.append(TextFile(path=p, filename=fname, norm_filename=normalize_text(fname)))
    return out


def score_match(meta: MetaRow, tf: TextFile) -> Tuple[float, Dict[str, float]]:
    """
    매칭 우선순위(파일명 관행 반영):
    1) (issue_no + title) vs filename
    2) (title + authors) vs filename
    3) (full_info) vs filename  # 엑셀 '전체 정보'가 있으면 강력한 보조 신호
    4) title vs filename
    """
    title = meta.title
    authors = meta.authors
    issue_no = meta.issue_no or ""
    full_info = meta.full_info or ""

    cand1 = f"{issue_no} {title}".strip()
    cand2 = f"{title} {authors}".strip()
    cand3 = f"{full_info}".strip()
    cand4 = f"{title}".strip()

    s1 = similarity(cand1, tf.filename) if cand1 else 0.0
    s2 = similarity(cand2, tf.filename) if cand2 else 0.0
    s3 = similarity(cand3, tf.filename) if cand3 else 0.0
    s4 = similarity(cand4, tf.filename) if cand4 else 0.0

    # 가중: 1순위가 조금 더 우대, full_info는 보조 신호로 중간 가중
    best = max(s1 * 1.05, s2 * 1.00, s3 * 1.02, s4 * 0.95)
    detail = {"issue_title": s1, "title_authors": s2, "full_info": s3, "title": s4}
    return float(best), detail


def match_all(meta_rows: List[MetaRow], text_files: List[TextFile], threshold: float = 0.60) -> Tuple[Dict[int, Optional[int]], pd.DataFrame]:
    """
    returns:
      - assignment: meta_idx -> text_index (or None)
      - report_df: match_report
    """
    # 모든 조합 점수 계산(1003x1003 ≈ 1e6, 충분히 가능)
    # 최적 매칭(1:1)을 위해 greedy 방식 적용(실무에서 안정적)
    scored: List[Tuple[float, int, int, Dict[str, float]]] = []
    for mi, m in enumerate(meta_rows):
        for ti, tf in enumerate(text_files):
            s, detail = score_match(m, tf)
            if s >= threshold:
                scored.append((s, mi, ti, detail))

    scored.sort(key=lambda x: x[0], reverse=True)

    assigned_meta = set()
    assigned_text = set()
    assignment: Dict[int, Optional[int]] = {i: None for i in range(len(meta_rows))}
    rows = []

    for s, mi, ti, detail in scored:
        if mi in assigned_meta or ti in assigned_text:
            continue
        assignment[mi] = ti
        assigned_meta.add(mi)
        assigned_text.add(ti)
        rows.append(
            {
                "meta_row": meta_rows[mi].idx,
                "meta_title": meta_rows[mi].title,
                "meta_year": meta_rows[mi].year,
                "meta_issue_no": meta_rows[mi].issue_no,
                "meta_issue_role": meta_rows[mi].issue_role,
                "meta_authors": meta_rows[mi].authors,
                "text_file": str(text_files[ti].path),
                "score": s,
                "score_issue_title": detail["issue_title"],
                "score_title_authors": detail["title_authors"],
                "score_full_info": detail.get("full_info", 0.0),
                "score_title": detail["title"],
                "status": "matched",
            }
        )

    # unmatched meta
    for mi, m in enumerate(meta_rows):
        if assignment[mi] is None:
            rows.append(
                {
                    "meta_row": m.idx,
                    "meta_title": m.title,
                    "meta_year": m.year,
                    "meta_issue_no": m.issue_no,
                    "meta_issue_role": m.issue_role,
                    "meta_authors": m.authors,
                    "text_file": "",
                    "score": 0.0,
                    "score_issue_title": 0.0,
                    "score_title_authors": 0.0,
                    "score_full_info": 0.0,
                    "score_title": 0.0,
                    "status": "missing_text",
                }
            )

    report_df = pd.DataFrame(rows).sort_values(["status", "score"], ascending=[True, False])
    return assignment, report_df


def build_papers_jsonl(
    meta_rows: List[MetaRow],
    assignment: Dict[int, Optional[int]],
    text_files: List[TextFile],
    report_df: pd.DataFrame,
    out_jsonl: Path,
    apply_ocr_correction: bool = False,
    use_fuzzy: bool = False,
    repair_linebreak_splits: bool = True,
) -> None:
    # report_df에서 meta_row -> score 가져오기
    score_map = {}
    for _, r in report_df.iterrows():
        if r["status"] == "matched":
            score_map[int(r["meta_row"])] = float(r["score"])

    used_ids: Dict[str, int] = {}

    with out_jsonl.open("w", encoding="utf-8") as f:
        for i, m in enumerate(meta_rows):
            # 안정적 ID: 호수 + 호별수록번호가 있으면 이를 우선 사용
            if m.issue_no and (m.issue_item_no is not None):
                # 호수에서 숫자만 추출 (예: "59호" -> "59")
                clean_issue_no = "".join(filter(str.isdigit, str(m.issue_no)))
                if not clean_issue_no:
                    # 숫자가 전혀 없으면 원본 사용
                    clean_issue_no = str(m.issue_no).strip()
                paper_id_base = f"i{clean_issue_no}_n{int(m.issue_item_no):03d}"
            else:
                paper_id_base = f"paper_{i+1:04d}"

            # 유니크 보장: 중복 시 _dup01, _dup02 ...
            if paper_id_base not in used_ids:
                used_ids[paper_id_base] = 0
                paper_id = paper_id_base
            else:
                used_ids[paper_id_base] += 1
                paper_id = f"{paper_id_base}_dup{used_ids[paper_id_base]:02d}"
            ti = assignment[i]
            text_path = str(text_files[ti].path) if ti is not None else ""
            text = read_text_file(text_files[ti].path) if ti is not None else ""
            if apply_ocr_correction and text:
                text = correct_ocr_errors(
                    text,
                    use_fuzzy=use_fuzzy,
                    repair_linebreak_splits=repair_linebreak_splits,
                )
            # 토픽 모델링용 정제 텍스트 생성
            corner_norm = (m.paper_info or {}).get("corner_tag_norm") or ""
            text_clean = clean_text_for_topic(text, corner_tag_norm=corner_norm)
            text_topic = make_topic_excerpt(text_clean, max_chars=8000)
            status = "matched" if ti is not None else "missing_text"
            match_score = float(score_map.get(m.idx, 0.0)) if ti is not None else 0.0

            rec = {
                "paper_id": paper_id,
                "paper_id_base": paper_id_base,
                "meta_row": m.idx,
                "year": m.year,
                "issue_no": m.issue_no,
                "issue_no_num": m.issue_no_num,
                "issue_item_no": m.issue_item_no,
                "full_info": m.full_info,
                "paper_info": m.paper_info,
                "corner_tag": (m.paper_info or {}).get("corner_tag"),
                "corner_tag_norm": (m.paper_info or {}).get("corner_tag_norm"),
                "issue_role": m.issue_role,
                "issue_role_raw": m.issue_role_raw,
                "title": m.title,
                "authors": m.authors,
                "pages": m.pages,
                "journal": m.journal,
                "text_path": text_path,
                "text": text,
                "text_clean": text_clean,
                "text_topic": text_topic,
                "match_status": status,
                "match_score": match_score,
                "source_meta": m.source_meta,  # 원본 보존
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metadata", type=str, default="data_raw/metadata.xlsx")
    ap.add_argument("--sheet", type=str, default=None)
    ap.add_argument("--texts_dir", type=str, default="data_raw/texts")
    ap.add_argument("--out_dir", type=str, default="data_interim")
    ap.add_argument("--threshold", type=float, default=0.60)
    ap.add_argument("--ocr_correction", action="store_true",
                    help="OCR 오류 교정 적용(확정 사전)")
    ap.add_argument("--ocr_fuzzy", action="store_true",
                    help="OCR 퍼지 교정 사용(주의: 오교정 위험)")
    ap.add_argument("--no_repair_linebreak_splits", action="store_true",
                    help="줄바꿈 분절(하이픈/단어 분절) 복원을 하지 않음")
    ap.add_argument("--allow_missing_text", action="store_true",
                    help="매칭 실패(missing_text)가 있어도 중단하지 않음")
    args = ap.parse_args()

    metadata_path = Path(args.metadata)
    texts_dir = Path(args.texts_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df, schema = load_metadata(metadata_path, sheet=args.sheet)
    meta_rows = build_meta_rows(df, schema)

    text_files = list_texts(texts_dir)
    if len(text_files) == 0:
        raise FileNotFoundError(f"txt 파일을 찾지 못했습니다: {texts_dir}")

    assignment, report_df = match_all(meta_rows, text_files, threshold=args.threshold)

    # 매칭 실패가 있으면 기본적으로 중단 (전체 텍스트 확보 요구)
    missing_count = int((report_df["status"] == "missing_text").sum())
    if missing_count > 0 and not args.allow_missing_text:
        raise RuntimeError(
            f"missing_text가 {missing_count}건 발생했습니다. "
            f"모든 텍스트가 필요하면 문제를 해결하거나 --allow_missing_text를 사용하세요."
        )

    # 저장
    report_path = out_dir / "match_report.csv"
    report_df.to_csv(report_path, index=False, encoding="utf-8-sig")

    # unmatched 요약
    unmatched_meta = report_df[report_df["status"] == "missing_text"].copy()
    (out_dir / "unmatched_metadata.csv").write_text(unmatched_meta.to_csv(index=False), encoding="utf-8-sig")

    matched_text_paths = set(report_df.loc[report_df["status"] == "matched", "text_file"].tolist())
    all_text_paths = set(str(tf.path) for tf in text_files)
    only_texts = sorted(list(all_text_paths - matched_text_paths))
    pd.DataFrame({"text_file": only_texts}).to_csv(out_dir / "unmatched_texts.csv", index=False, encoding="utf-8-sig")

    out_jsonl = out_dir / "papers.jsonl"
    build_papers_jsonl(
        meta_rows,
        assignment,
        text_files,
        report_df,
        out_jsonl,
        apply_ocr_correction=args.ocr_correction,
        use_fuzzy=args.ocr_fuzzy,
        repair_linebreak_splits=not args.no_repair_linebreak_splits,
    )

    # 콘솔 요약 및 품질 검증
    matched = int((report_df["status"] == "matched").sum())
    missing = int((report_df["status"] == "missing_text").sum())
    
    # 매칭 점수 통계
    matched_df = report_df[report_df["status"] == "matched"]
    avg_score = matched_df["score"].mean() if len(matched_df) else 0
    min_score = matched_df["score"].min() if len(matched_df) else 0
    low_score_count = len(matched_df[matched_df["score"] < 0.70])
    
    # 텍스트 길이 통계 (papers.jsonl에서)
    text_lens = []
    with out_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            text_lens.append(len(rec.get("text", "")))
    
    avg_text_len = sum(text_lens) / len(text_lens) if text_lens else 0
    short_texts = sum(1 for l in text_lens if l < 500)
    empty_texts = sum(1 for l in text_lens if l == 0)
    
    print("\n" + "="*60)
    print("         01_build_jsonl.py 실행 완료")
    print("="*60)
    print(f"\n[출력 파일]")
    print(f"  papers.jsonl:       {out_jsonl}")
    print(f"  match_report.csv:   {report_path}")
    
    print(f"\n[매칭 결과]")
    print(f"  총 메타데이터:      {len(meta_rows)}")
    print(f"  총 텍스트 파일:     {len(text_files)}")
    print(f"  매칭 성공:          {matched} ({matched/len(meta_rows)*100:.1f}%)")
    print(f"  매칭 실패:          {missing}")
    
    print(f"\n[매칭 품질]")
    print(f"  평균 매칭 점수:     {avg_score:.3f}")
    print(f"  최저 매칭 점수:     {min_score:.3f}")
    print(f"  낮은 점수(<0.70):   {low_score_count}건")
    
    print(f"\n[텍스트 품질]")
    print(f"  평균 텍스트 길이:   {avg_text_len:,.0f}자")
    print(f"  빈 텍스트:          {empty_texts}건")
    print(f"  짧은 텍스트(<500자):{short_texts}건")
    
    # 품질 경고
    warnings = []
    if missing > len(meta_rows) * 0.05:
        warnings.append(f"매칭 실패율 {missing/len(meta_rows)*100:.1f}%로 높음")
    if avg_score < 0.75:
        warnings.append(f"평균 매칭 점수 {avg_score:.2f}로 낮음 - 오매칭 위험")
    if short_texts > len(meta_rows) * 0.10:
        warnings.append(f"짧은 텍스트 {short_texts/len(meta_rows)*100:.1f}% - 청킹 품질 저하 우려")
    
    if warnings:
        print(f"\n[⚠️  품질 경고]")
        for w in warnings:
            print(f"  - {w}")
        print(f"\n[TIP] 매칭이 부족하면 --threshold 0.55로 낮춰보세요. (오매칭 위험↑)")
    else:
        print(f"\n[✓ 품질 양호]")
    
    print(f"\n[다음 단계]")
    print(f"  python src/02_prepare_chunks.py")
    print("="*60)


if __name__ == "__main__":
    main()
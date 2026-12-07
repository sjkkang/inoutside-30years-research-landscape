# 『안과밖: 영미문학연구』의 30년 연구 지형과 동향 — 연구 자료

문단 단위 BERTopic 토픽 모델링을 통한 학술지 연구 지형 분석: 분석 코드, 파생 데이터, 그림

사이트: https://sjkkang.github.io/inoutside-30years-research-landscape/

이 저장소는 다음 논문의 분석 코드, 파생 데이터, 그림을 보존하고 공개한다.

> 윤수진·강수진, 「『안과밖: 영미문학연구』의 30년 연구 지형과 동향」, 『안과밖: 영미문학연구』 60호(2026), 43–94면.

토픽 모델 설계, 분석 방법론 수립, 코드 구현 및 시각화는 강수진이 수행하였다.

## 1. 연구 개요

본 연구는 『안과밖: 영미문학연구』 창간호부터 59호(1996–2025)까지 수록된 논문 944편의 본문 전체를 서론부터 결론까지 23,520개 문단으로 분절하고, BERTopic 기반 토픽 모델링을 적용하여 학술지의 연구 지형과 그 통시적 변화를 분석하였다.

- **본문 전체를 분석 단위로 설정.** 제목·주제어·초록이 아닌 본문 전체를 분석 대상으로 삼아, 한 편의 논문이 단일 주제로 환원된다는 전제를 배제하였다.
- **논문 내부의 토픽 전개 추적.** 문단의 순서를 보존함으로써 어떤 토픽이 서두를 이끌고, 어느 지점에서 다른 토픽과 교차하며, 어떠한 방식으로 결론에 이르는지를 추적할 수 있다.
- **토픽 기능의 계량적 구분.** 논의 전체를 견인하는 주도성과 서로 다른 논의를 연결하는 매개성을 구분하여, 빈번히 출현하는 배경적 토픽과 실질적인 중심 논제를 변별하였다.
- **학술지 지형·동향 연구로의 적용.** 국내 영문학 학술지 연구에서 본격적으로 시도되지 않았던 토픽 모델링 방법을 적용하여, 30년에 걸친 『안과밖』의 주제 지형과 토픽 결합 양상의 변화를 재구성하였다.

## 2. 데이터와 분석 방법

| 단계 | 내용 |
|---|---|
| 분석 대상 | 1–59호 논문 944편 (「창간사」, 「책머리에」 등 편집 글 제외) |
| 문단 분절 | 23,520개 문단 (`src/02_prepare_chunks.py`) |
| 문장 임베딩 | Sentence-BERT 계열 다국어 임베딩 모델 `dragonkue/multilingual-e5-small-ko` (384차원; `src/03_b_sub_topic_modeling.py`) |
| 차원 축소 | UMAP, 코사인 거리, 5차원, `random_state=42` |
| 군집화 | HDBSCAN (밀도 기반 군집화) |
| 토픽 표현 | c-TF-IDF, Kiwi 명사 추출, 불용어 사전(`stopwords/`) |
| 토픽 | 14개, 대표 키워드 검토 후 명명 |
| 분석 지표 | 주도성·매개성·HHI·토픽 공출현·위계 군집 (`src/05_b_analyze_topics_statistics.py`) |

최종 분석 결과셋의 실행 식별자는 `chunks_no_editorial_20260301_011310`이다.

## 3. 저장소 구성

```
src/                 분석 파이프라인 (01 전처리 → 02 문단 분절 → 03 토픽 모델링 → 04 시각화 → 05 통계)
utils/               의존성 점검 모듈
stopwords/           불용어 사전
data/metadata/       서지 메타데이터 (권호, 꼭지, 제목, 저자, 출판년도)
data/derived/        파생 데이터 (원문 미포함, data/README.md 참조)
figures/paper/       논문 수록 그림 (그림 3–13)
figures/interactive/ 인터랙티브 시각화 (HTML, 논문 미수록 포함)
docs/                연구 사이트 (GitHub Pages)
```

## 4. 재현 범위

저작권 보호 대상인 논문 원문과 문단 텍스트는 공개하지 않는다. 이에 따라 재현 가능 범위는 다음과 같다.

- **공개 데이터만으로 재현 가능.** 문단별 토픽 배정 결과(`data/derived/chunks_topics_notext.jsonl.gz`)와 논문별 토픽 분포(`data/derived/paper_topic_distribution_v2.xlsx`)로부터 통계 분석 workbook(`data/derived/statistics_05_b.xlsx`)을 재생성할 수 있다. 이 workbook의 13개 시트는 원 분석 결과와 값이 일치함을 확인하였다(동률 순위의 정렬 순서만 다를 수 있다).

  ```bash
  pip install -r requirements.txt
  gunzip -k data/derived/chunks_topics_notext.jsonl.gz
  python src/05_b_analyze_topics_statistics.py \
    --paper-xlsx data/derived/paper_topic_distribution_v2.xlsx \
    --chunk-jsonl data/derived/chunks_topics_notext.jsonl \
    --out statistics_05_b.xlsx
  python src/04_e_visualization_figures.py --input statistics_05_b.xlsx --outdir figures_out
  ```

- **원문 접근이 필요한 단계.** 문단 분절, 임베딩, 토픽 모델 학습(`src/01_*`–`src/03_*`)은 원문 PDF/텍스트를 입력으로 하므로, 원문에 접근할 수 있는 경우에만 재실행할 수 있다.

## 5. 라이선스

- 코드(`src/`, `utils/`): MIT License (`LICENSE`)
- 파생 데이터, 그림, 사이트(`data/`, `figures/`, `docs/`, `stopwords/`): CC BY 4.0 (`LICENSE-DATA.md`)
- 논문 본문과 문단 텍스트는 이 저장소에 포함되지 않으며, 저작권은 원 저작권자에게 있다.

## 6. 인용

연구 내용을 인용할 때에는 논문을, 코드와 데이터를 사용할 때에는 논문과 함께 이 저장소를 인용한다. `CITATION.cff`를 참조한다.

```
윤수진·강수진. 「『안과밖: 영미문학연구』의 30년 연구 지형과 동향」. 『안과밖: 영미문학연구』 60 (2026): 43–94.
강수진. inoutside-30years-research-landscape (v1.0.0) [Software and data]. GitHub, 2026. https://github.com/sjkkang/inoutside-30years-research-landscape
```

---

## English summary

**Research compendium for 「『안과밖: 영미문학연구』의 30년 연구 지형과 동향」** <!-- TODO: official English article and journal titles -->

This repository archives the code, derived data, and figures for the article by Sujin Yun and Sujin Kang published in 『안과밖: 영미문학연구』 (no. 60, 2026, pp. 43–94). The full texts of 944 articles published in issues 1–59 (1996–2025) were segmented into 23,520 paragraphs from introduction to conclusion and modelled with BERTopic (Korean sentence embeddings, UMAP, HDBSCAN, c-TF-IDF with Kiwi noun extraction), yielding 14 topics. The analysis traces how topics unfold within each article, distinguishes topics that lead an argument (leadership) from those that connect discussions (brokerage), and reconstructs the journal's topical landscape and topic co-occurrence over three periods.

Topic model design, methodology, code, and visualisation: Sujin Kang.

Copyrighted article texts and paragraph texts are not included. The released paragraph-level topic assignments (text removed) and paper-level topic distributions are sufficient to regenerate the statistical workbook and the figures derived from it. Code is released under the MIT License; data, figures, and the website under CC BY 4.0.

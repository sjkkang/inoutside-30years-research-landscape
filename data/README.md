# 데이터 설명

모든 파일은 최종 분석 결과셋(`chunks_no_editorial_20260301_011310`, 논문 944편, 문단 23,520개, 토픽 14개)에서 산출하였다. 논문 원문과 문단 텍스트는 포함하지 않는다.

## `metadata/`

| 파일 | 내용 |
|---|---|
| `metadata.xlsx` | 1–59호 수록 글 1,003건의 서지 정보(호수, 구분, 제목, 저자, 호별 수록 번호, 출판년도). 편집 글을 포함하며, 분석에서는 편집 글을 제외한 944편을 사용하였다. |

## `derived/`

| 파일 | 단위 | 내용 |
|---|---|---|
| `chunks_topics_notext.jsonl.gz` | 문단 (23,520) | 문단별 토픽 배정 결과. 원 산출물 `chunks_with_topics.jsonl`에서 문단 텍스트(`text`) 필드만 제거하였다. 필드: `paper_id`, `chunk_id`, `year`, `issue_no`, `issue_role`, `corner_tag_norm`, `title`, `authors`, `token_len`, `topic_id`, `topic_name`, `topic_keywords`, `top_topics`(문단별 상위 토픽 확률). |
| `chunk_topic_assignments.csv` | 문단 | 문단 번호와 배정 토픽(위 파일의 표 형식 요약). |
| `paper_topic_assignments.csv` | 논문 (944) | 논문별 대표 토픽과 토픽 가중치. |
| `paper_topic_distribution_v2.xlsx` | 논문 | 논문별 1–3순위 토픽 분포. `src/05_b_analyze_topics_statistics.py`의 `--paper-xlsx` 입력. |
| `statistics_05_b.xlsx` | 시트별 | 통계 분석 workbook(13개 시트): 논문 마스터, 토픽별 1–3순위 빈도와 매개성, 꼭지별 토픽 점유, 토픽 쌍·모티프, 연도별 계열, 논문 내부 위치(서두·중간·결미) 지표 등. `src/04_e_visualization_figures.py`가 논문 그림을 그릴 때 읽는 입력 자료. |
| `topic_summary.csv` | 토픽 (14) | 토픽 번호, 문단 수, 명칭, 대표 키워드(c-TF-IDF), 대표 논문 제목. |
| `topic_centrality_dispersion_table.csv` | 토픽 | 논문 표 5의 원자료: 문단 수와 비율, 중심 주제 논문 수, 확산 출현 논문 수. |
| `issue_topic_prevalence.csv` | 권호 × 토픽 | 권호별 토픽 가중치 합과 점유율(prevalence). 논문 그림 4의 원자료. |
| `topic_lifecycle.csv` | 토픽 | 토픽별 출현·정점·소멸 권호와 최대 점유율. |
| `topic_role_profile.csv`, `topic_role_profile_weighted.csv` | 토픽 × 꼭지 | 꼭지(issue_role)별 문단 수와 가중 분포. |
| `topic_hierarchy/` | 토픽 × 토픽 | 전체 기간 토픽 유사도 행렬과 덴드로그램 잎 순서. |

## 주요 용어

- **문단(청크)**: 논문 본문을 분절한 분석 단위. `chunk_id`는 논문 안에서의 순서이다.
- **1순위 토픽(중심 주제)**: 논문에서 가중치가 가장 높은 토픽.
- **주도성**: 해당 토픽이 1순위인 논문 가운데 서두(앞 10%)와 결미(뒤 10%)를 모두 그 토픽이 차지하는 논문의 비율.
- **매개성**: 해당 토픽의 2·3순위 출현 횟수를 1순위 출현 횟수로 나눈 값.
- **시기 구분**: 초기 1–20호, 중기 21–40호, 후기 41–59호.

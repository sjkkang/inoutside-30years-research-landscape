# 그림

## `paper/` — 논문 수록 그림

| 파일 | 논문 |
|---|---|
| `fig03_top_topics_by_period.png` | 그림 3. 시기별 상위 토픽의 변화 |
| `fig04_topic_lifecycle.png` | 그림 4. 토픽 생애주기 |
| `fig05_concentration_trends.png` | 그림 5. 시기별 토픽 집중도와 논문 내부 구성의 변화 |
| `fig06_topic_function_map.png` | 그림 6. 토픽 기능 지도 |
| `fig07_early_corner_topic_network.jpg` | 그림 7. 초기(1–20호) 꼭지별 1순위 토픽 분포와 토픽 결합 네트워크 |
| `fig08_early_dendrogram.png` | 그림 8. 초기(1–20호) 토픽 위계 덴드로그램 |
| `fig09_middle_corner_topic_network.jpg` | 그림 9. 중기(21–40호) 꼭지별 1순위 토픽 분포와 토픽 결합 네트워크 |
| `fig10_middle_dendrogram.png` | 그림 10. 중기(21–40호) 토픽 위계 덴드로그램 |
| `fig11_topic_pair_change.png` | 그림 11. 주요 토픽 조합의 시기별 결합 빈도 변화 |
| `fig12_late_corner_topic_network.jpg` | 그림 12. 후기(41–59호) 꼭지별 1순위 토픽 분포와 토픽 결합 네트워크 |
| `fig13_late_dendrogram.png` | 그림 13. 후기(41–59호) 토픽 위계 덴드로그램 |
| `extra_dendrogram_overall.png` | (논문 미수록) 전체 기간 토픽 위계 덴드로그램 |

논문 인쇄본은 흑백이며, 이 폴더의 그림은 같은 자료로 그린 컬러판이다.

## `interactive/` — 인터랙티브 시각화 (HTML)

분석 과정에서 Plotly로 제작한 시각화이다. 파일 크기를 줄이기 위해 내장 plotly.js를 CDN 참조(plotly.js 3.3.1)로 바꾸었으므로, 열람에는 인터넷 연결이 필요하다. 주요 파일은 다음과 같다.

- `viz_11_documents_map_no_outliers.html`, `viz_12_documents_map.html`: 논문 944편의 문서 임베딩 지도(UMAP 2차원)
- `viz_06_d_topic_lifecycle_color.html`: 토픽 생애주기(그림 4의 인터랙티브판)
- `viz_custom_06b_*`: 시기별 토픽 공존 네트워크
- `viz_custom_07_topic_trajectory_clustering.html`: 토픽 이동 유형 군집화

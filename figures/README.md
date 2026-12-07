# Figures

## `paper/` – figures from the article

| File | Caption in the article |
|---|---|
| `fig03_top_topics_by_period.png` | [그림 3] 시기별 상위 토픽의 변화 |
| `fig04_topic_lifecycle.png` | [그림 4] 토픽 생애주기 |
| `fig05_concentration_trends.png` | [그림 5] 시기별 토픽 집중도와 논문 내부 구성의 변화 |
| `fig06_topic_function_map.png` | [그림 6] 토픽 기능 지도 |
| `fig07_early_corner_topic_network.jpg` | [그림 7] 초기(1~20호) 꼭지별 1순위 토픽 분포와 토픽 결합 네트워크 |
| `fig08_early_dendrogram.png` | [그림 8] 초기(1~20호) 토픽 위계 덴드로그램 |
| `fig09_middle_corner_topic_network.jpg` | [그림 9] 중기(21~40호) 꼭지별 1순위 토픽 분포와 토픽 결합 네트워크 |
| `fig10_middle_dendrogram.png` | [그림 10] 중기(21~40호) 토픽 위계 덴드로그램 |
| `fig11_topic_pair_change.png` | [그림 11] 주요 토픽 조합의 시기별 결합 빈도 변화 |
| `fig12_late_corner_topic_network.jpg` | [그림 12] 후기(41~59호) 꼭지별 1순위 토픽 분포와 토픽 결합 네트워크 |
| `fig13_late_dendrogram.png` | [그림 13] 후기(41~59호) 토픽 위계 덴드로그램 |
| `extra_dendrogram_overall.png` | Not in the article: 전체 기간 토픽 위계 덴드로그램 |

The printed article is in black and white; these are colour versions drawn from the same data.

## `site/` – website views

Static images of interactive views on the project website: the document map, the topic lifecycle heatmap, the paragraph-by-paragraph topic sequence of one contribution, and topic position within articles.

## `interactive/` – interactive figures (HTML)

Plotly figures produced during the analysis. To reduce file size, the embedded plotly.js was replaced with a CDN reference (plotly.js 3.3.1), so an internet connection is needed to view them. Main files:

- `viz_11_documents_map_no_outliers.html`, `viz_12_documents_map.html`: document map of the 944 contributions (2-D UMAP)
- `viz_06_d_topic_lifecycle_color.html`: topic lifecycles (interactive version of Figure 4)
- `viz_custom_06b_*`: topic co-occurrence networks by period
- `viz_custom_07_topic_trajectory_clustering.html`: clustering of topic trajectories

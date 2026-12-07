# Figures

## `paper/` – figures from the article

| File | Article |
|---|---|
| `fig03_top_topics_by_period.png` | Figure 3. Leading topics by period |
| `fig04_topic_lifecycle.png` | Figure 4. Topic lifecycles |
| `fig05_concentration_trends.png` | Figure 5. Topic concentration by period and changes in within-article composition |
| `fig06_topic_function_map.png` | Figure 6. Topic function map (leadership and brokerage) |
| `fig07_early_corner_topic_network.jpg` | Figure 7. Early period (issues 1–20): primary topics by section and topic co-occurrence network |
| `fig08_early_dendrogram.png` | Figure 8. Early period (issues 1–20): topic hierarchy dendrogram |
| `fig09_middle_corner_topic_network.jpg` | Figure 9. Middle period (issues 21–40): primary topics by section and topic co-occurrence network |
| `fig10_middle_dendrogram.png` | Figure 10. Middle period (issues 21–40): topic hierarchy dendrogram |
| `fig11_topic_pair_change.png` | Figure 11. Change in co-occurrence frequency of major topic pairs by period |
| `fig12_late_corner_topic_network.jpg` | Figure 12. Late period (issues 41–59): primary topics by section and topic co-occurrence network |
| `fig13_late_dendrogram.png` | Figure 13. Late period (issues 41–59): topic hierarchy dendrogram |
| `extra_dendrogram_overall.png` | Not in the article: topic hierarchy dendrogram for the whole period |

The printed article is in black and white; these are colour versions drawn from the same data. Figure captions above are English renderings of the Korean captions in the article.

## `site/` – website views

Static images of interactive views on the project website: the document map, the topic lifecycle heatmap, the paragraph-by-paragraph topic sequence of one contribution, and topic position within articles.

## `interactive/` – interactive figures (HTML)

Plotly figures produced during the analysis. To reduce file size, the embedded plotly.js was replaced with a CDN reference (plotly.js 3.3.1), so an internet connection is needed to view them. Main files:

- `viz_11_documents_map_no_outliers.html`, `viz_12_documents_map.html`: document map of the 944 contributions (2-D UMAP)
- `viz_06_d_topic_lifecycle_color.html`: topic lifecycles (interactive version of Figure 4)
- `viz_custom_06b_*`: topic co-occurrence networks by period
- `viz_custom_07_topic_trajectory_clustering.html`: clustering of topic trajectories

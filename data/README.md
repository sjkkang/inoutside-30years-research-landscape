# Data

All files derive from the final model run (`chunks_no_editorial_20260301_011310`: 944 contributions, 23,520 paragraph chunks, 14 topics). Article texts and paragraph texts are not included.

## `metadata/`

| File | Contents |
|---|---|
| `metadata.xlsx` | Bibliographic records for all 1,003 pieces in issues 1–59 (issue, section, title, author, position in issue, year). Editorials are included here but excluded from the analysis, which uses 944 contributions. |

## `derived/`

| File | Unit | Contents |
|---|---|---|
| `chunks_topics_notext.jsonl.gz` | Chunk (23,520) | Topic assignment for every paragraph chunk: the original `chunks_with_topics.jsonl` with only the `text` field removed. Fields: `paper_id`, `chunk_id`, `year`, `issue_no`, `issue_role`, `corner_tag_norm`, `title`, `authors`, `token_len`, `topic_id`, `topic_name`, `topic_keywords`, `top_topics` (top topic probabilities per chunk). |
| `chunk_topic_assignments.csv` | Chunk | Chunk number and assigned topic (tabular summary of the file above). |
| `paper_topic_assignments.csv` | Contribution (944) | Primary topic and topic weights per contribution. |
| `paper_topic_distribution_v2.xlsx` | Contribution | First- to third-ranked topics per contribution; the `--paper-xlsx` input to `src/05_b_analyze_topics_statistics.py`. |
| `statistics_05_b.xlsx` | Per sheet | Statistics workbook (13 sheets): contribution master table, first- to third-rank frequencies and brokerage by topic, topic share by section, topic pairs and motifs, yearly series, and position measures (opening, middle, closing). Read by `src/04_e_visualization_figures.py` to draw the article's figures. |
| `topic_summary.csv` | Topic (14) | Topic number, chunk count, label, c-TF-IDF keywords, titles of representative contributions. |
| `topic_centrality_dispersion_table.csv` | Topic | Source data for Table 5 of the article: chunk count and share, number of contributions with the topic as primary topic, and the count reported in Table 5 as major-topic contributions. |
| `issue_topic_prevalence.csv` | Issue × topic | Summed topic weights and topic share (prevalence) per issue; source data for Figure 4. |
| `topic_lifecycle.csv` | Topic | First, peak, and last issue, and maximum share, per topic. |
| `topic_role_profile.csv`, `topic_role_profile_weighted.csv` | Topic × section | Chunk counts and weighted distribution by section (`issue_role`). |
| `topic_hierarchy/` | Topic × topic | Topic similarity matrix and dendrogram leaf order for the whole period. |

## Terms

- **Chunk**: the paragraph-level unit of analysis. `chunk_id` gives its order within the contribution.
- **Primary topic**: the topic with the highest weight in a contribution.
- **Leadership (주도성)**: among contributions whose primary topic is a given topic, the share whose opening (first 10% of chunks) and closing (last 10%) both belong to that topic.
- **Brokerage (매개성)**: the number of times a topic ranks second or third in a contribution, divided by the number of times it ranks first.
- **Periods**: early (issues 1–20), middle (21–40), late (41–59).

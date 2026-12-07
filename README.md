# Mapping Thirty Years of *In/Outside*: Topic-Model Analysis

Code, derived data, and figures for the BERTopic text analysis in

> Sujin Yun and Sujin Kang, "Mapping Thirty Years of *In/Outside*: Editorial Practices and Research Trajectories, 1996–2025," *In/Outside: English Studies in Korea* 60 (2026): 43–94.
> (윤수진·강수진, 「『안과밖: 영미문학연구』의 30년 연구 지형과 동향」, 『안과밖: 영미문학연구』 60호)

**Website:** <https://sjkkang.github.io/inoutside-30years-research-landscape/>

The article traces the thirty-year trajectory of *In/Outside: English Studies in Korea* by combining publication data, editorial history, and BERTopic-based text analysis. This repository documents the text-analysis component: a paragraph-level corpus of 944 full-text contributions from issues 1–59 (1996–2025), modelled to show which topics the journal has sustained, how they combine within individual articles, and how their configuration has shifted across the journal's sections and periods.

## Corpus and method

| Step | Details |
|---|---|
| Corpus | 1,003 published pieces in issues 1–59; 944 contributions analysed after excluding editorials (inaugural statement, editors' prefaces) |
| Segmentation | 23,520 paragraph-level chunks, kept in reading order from introduction to conclusion (`src/02_prepare_chunks.py`) |
| Embedding | Sentence-BERT-type multilingual model `dragonkue/multilingual-e5-small-ko`, 384 dimensions (`src/03_b_sub_topic_modeling.py`) |
| Dimensionality reduction | UMAP, cosine distance, 5 components, `random_state=42` |
| Clustering | HDBSCAN |
| Topic representation | c-TF-IDF over Kiwi-extracted Korean nouns with a curated stopword list (`stopwords/`) |
| Topics | 14, named by the authors after reviewing their keywords |
| Measures | Leadership, brokerage, HHI concentration, topic co-occurrence, hierarchical clustering (`src/05_b_analyze_topics_statistics.py`) |

Leadership is the share of a topic's primary-topic articles whose opening and closing segments (the first and last 10% of paragraphs) both belong to that topic. Brokerage is the number of times a topic appears as an article's second or third topic, divided by the number of times it appears as the primary topic.

### The 14 topics

Labels are those used in the article; the English glosses are for orientation only.

| Topic | Gloss | Chunks | Cluster |
|---|---|---:|:---:|
| 영문학·언어·교육 | English studies, language, education | 4,676 | 4 |
| 페미니즘·젠더·사회 | Feminism, gender, society | 1,998 | 3 |
| 맑스·근대성·자본 | Marx, modernity, capital | 1,945 | 4 |
| 영화·미디어·기억 | Film, media, memory | 1,797 | 3 |
| 영미시·시학·낭만주의 | Anglo-American poetry, poetics, Romanticism | 1,785 | 4 |
| 인종·정체성·세계화 | Race, identity, globalisation | 1,759 | 3 |
| 로맨스·가정·서사 | Romance, domesticity, narrative | 1,657 | 3 |
| 동물·자연·인공 | Animals, nature, the artificial | 1,543 | 2 |
| 문화·역사·대중 | Culture, history, the popular | 1,456 | 1 |
| 주체·정동·철학 | Subject, affect, philosophy | 1,160 | 2 |
| 제국·무역·탈식민 | Empire, trade, the postcolonial | 1,084 | 3 |
| 폭력·정치·국가 | Violence, politics, the state | 1,065 | 2 |
| 대학·인문학·교육 | The university, humanities, education | 1,005 | 1 |
| 번역·출판·텍스트 | Translation, publishing, text | 590 | 1 |

## Website

The [project website](https://sjkkang.github.io/inoutside-30years-research-landscape/) (Korean) presents the study's aims, corpus and method, and results in one page. Alongside the article's figures, it adds interactive views built from the released data:

- **Document map** – the 944 contributions placed in a two-dimensional UMAP projection of their embeddings and coloured by topic.
- **Topic flow within an article** – search any contribution by title or author to see the topic assigned to each paragraph, from introduction to conclusion. Article texts are not shown.
- **Topic position within articles** – each article divided into ten equal segments, showing where in an article each topic tends to appear relative to its overall share.
- **Topic lifecycle** – an interactive version of Figure 4, with each topic's share by issue, the issues in which it is observed, and its peak.
- **Appendix** – fifteen further interactive figures produced during the analysis, including section-level topic flows and co-occurrence networks by period.

<table>
<tr>
<td width="50%"><img src="figures/site/site_documents_map.png" alt="Document map of 944 contributions"><br><sub>Document map (UMAP projection of contribution embeddings)</sub></td>
<td width="50%"><img src="figures/site/site_topic_lifecycle.png" alt="Topic lifecycle heatmap"><br><sub>Topic share by issue, with observed issues and peaks (cf. Figure 4)</sub></td>
</tr>
<tr>
<td><img src="figures/site/site_paper_explorer.png" alt="Paragraph-by-paragraph topic sequence of one article"><br><sub>Topic sequence of a single article (issue 1, 1996)</sub></td>
<td><img src="figures/site/site_topic_position.png" alt="Topic position heatmap"><br><sub>Topic position within articles: share in each tenth of an article relative to the topic's overall share (red: above, blue: below)</sub></td>
</tr>
</table>

## Repository structure

```
src/                 Analysis pipeline (01 preprocessing → 02 segmentation → 03 topic modelling → 04 visualisation → 05 statistics)
utils/               Dependency checks
stopwords/           Stopword list
data/metadata/       Bibliographic metadata (issue, section, title, author, year)
data/derived/        Derived data; no article text (see data/README.md)
figures/paper/       Figures 3–13 of the article, in colour
figures/site/        Static images of the website's interactive views
figures/interactive/ Interactive Plotly figures (HTML), including views not printed in the article
docs/                Website (GitHub Pages)
```

The final model run is identified as `chunks_no_editorial_20260301_011310`.

## Reproducibility

Article texts are protected by copyright and are not included, nor are paragraph texts.

- **From the released data.** The paragraph-level topic assignments (`data/derived/chunks_topics_notext.jsonl.gz`, text field removed) and the article-level topic distributions (`data/derived/paper_topic_distribution_v2.xlsx`) regenerate the statistics workbook (`data/derived/statistics_05_b.xlsx`). All 13 sheets have been checked against the original output; only the ordering of tied ranks may differ.

  ```bash
  pip install -r requirements.txt
  gunzip -k data/derived/chunks_topics_notext.jsonl.gz
  python src/05_b_analyze_topics_statistics.py \
    --paper-xlsx data/derived/paper_topic_distribution_v2.xlsx \
    --chunk-jsonl data/derived/chunks_topics_notext.jsonl \
    --out statistics_05_b.xlsx
  python src/04_e_visualization_figures.py --input statistics_05_b.xlsx --outdir figures_out
  ```

- **Steps that need the article texts.** Segmentation, embedding, and model fitting (`src/01_*`–`src/03_*`) take the full texts as input and can be rerun only with access to them.

## License

- Code (`src/`, `utils/`): MIT License (`LICENSE`)
- Derived data, figures, and website (`data/`, `figures/`, `docs/`, `stopwords/`): CC BY 4.0 (`LICENSE-DATA.md`)
- Article texts are not included; copyright remains with the rights holders.

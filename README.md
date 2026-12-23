# COVID-19 Sentiment and Emotion Analysis on Reddit

An end-to-end NLP project I led with USC DataSC in Fall 2026. Our team studied how sentiment and emotion in COVID-19 discussions on Reddit changed over time, turning collected posts into monthly summaries and an interactive dashboard.

[Explore the live dashboard](https://usc-data-science-club.github.io/covid-sentiment-analysis-dashboard/)
[Dashboard source code](https://github.com/USC-Data-Science-Club/covid-sentiment-analysis-dashboard)
![Screenshot of the COVID-19 sentiment dashboard](docs/dashboard-ss.png)

## Stage 1 — Baseline Sentiment Analysis

We scored a sample of about 9,000 Reddit posts with VADER, then ran RoBERTa on the same sample to see whether the two approaches showed a similar overall pattern. They gave a broadly similar picture of positive and negative sentiment in the sample.
The notebooks show how we generated the scores. The Stage 1 workbook contains the sample results and spreadsheet analysis used for the comparison.

## Stage 2 — Multi-Label Emotion Analysis

We expanded the analysis to more than 100,000 posts and used a RoBERTa model trained on GoEmotions to examine specific emotions such as curiosity, disappointment, and sadness. A post could receive multiple labels when more than one emotion score met the threshold. We summarized emotion trends by month and looked at general COVID-19 discussion alongside healthcare, lockdown, and service industry discussions.
The Stage 2 CSV demonstrates the model output on 130 posts collected under the `anti vax` keyword from December 2019 through December 2020. It includes per-emotion scores, the highest-scoring label, and the labels assigned at a threshold of 0.5. The live dashboard shows the broader analysis.

## Pipeline and repository guide

| Step | File | What it does |
| --- | --- | --- |
| 1. Collect | [`scraping_pullpush_keywords_10y_current.ipynb`](notebooks/scraping_pullpush_keywords_10y_current.ipynb) | Collects Reddit posts using keyword searches through PullPush. |
| 2. Clean | [`clean_pushpull.py`](notebooks/clean_pushpull.py) | Prepares collected posts for analysis. |
| 3. Compare sentiment | [`Stage1_VADER.ipynb`](notebooks/Stage1_VADER.ipynb) and [`Stage1_RoBERTa.ipynb`](notebooks/Stage1_RoBERTa.ipynb) | Scores the same sample with VADER and RoBERTa. |
| 4. Classify emotions | [`Stage2_RoBERTa_Complex_Emotions.ipynb`](notebooks/Stage2_RoBERTa_Complex_Emotions.ipynb) | Generates multi-label GoEmotions predictions. |

Open the notebooks in Jupyter or Google Colab. Check the input paths and setup cells before running them. To regenerate model scores, start with the cleaned text produced in Step 2. To review the existing outputs directly, open the [Stage 1 workbook and Stage 2 sample CSV](aggregated-data/). The [presentation and dashboard screenshot](docs/) are also included.

## Team Members

Project Lead: Aaron Lo
Project Members: Amirkhan Serikbay · Andy Liang · Marius Yen · Mason Liu · Zeinab Drameh

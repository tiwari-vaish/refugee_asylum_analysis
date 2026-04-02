# Refugee Asylum Data Analysis

## Overview
A machine learning study analyzing UNHCR refugee asylum patterns across 212 origin countries and 185 asylum countries. The project addresses two core questions: can we predict whether a country is under high asylum pressure, and can we group countries into meaningful clusters based on refugee trends? Findings are translated into concrete policy recommendations for humanitarian planning.

## Problem Statement
Global displacement has reached unprecedented levels, yet humanitarian resource allocation often relies on raw asylum counts rather than relative strain. A country receiving 10,000 asylum-seekers with a host community of 50,000 faces far greater pressure than one receiving the same number with a population of 50 million. This project captures that nuance through feature engineering and applies machine learning to identify the countries most in need of international support.

## Dataset
- **Source:** UNHCR (United Nations High Commissioner for Refugees)
- **Size:** 34,600 records of country-to-country asylum cases
- **Coverage:** 2019-2020, 212 origin countries, 185 asylum countries
- **Key Variables:** Asylum-seekers, refugees under UNHCR mandate, IDPs, returned refugees, stateless persons, host community size

> The dataset is publicly available from [UNHCR's data portal](https://www.unhcr.org/refugee-statistics/download/).

## Feature Engineering
Two engineered features drove model performance:

| Feature | Definition | Purpose |
|---|---|---|
| `Total_Displaced` | Sum of all displacement categories (refugees, IDPs, stateless, returned) | Captures full burden a country is managing |
| `Asylum_Pressure` | Asylum-seekers / Host Community size | Captures relative strain — distinguishes high-volume from high-pressure countries |

**Target Variable:** `High_Pressure = 1` for countries in the top 25% of Asylum Pressure values, 0 otherwise.

## Methodology

### Classification
Five models trained to predict high asylum pressure:

| Model | Notes |
|---|---|
| Logistic Regression | Baseline — struggled with class imbalance |
| Decision Tree | Better recall on minority class, interpretable |
| Random Forest | Best overall — highest F1 and recall for High_Pressure class |
| Gradient Boosting | Strong performance, slower to train |
| Voting Ensemble (DT + RF + GB) | Most balanced results across classes |

**Enhancements:** 5-fold cross-validation, GridSearchCV hyperparameter tuning (max_depth, n_estimators), feature importance ranking

**Best Model:** Random Forest — F1 > 0.80 on the High_Pressure minority class, very few false positives

### Clustering
Three algorithms applied to group countries by similarity in displacement patterns:
- **KMeans** — Silhouette score confirmed k=3 as optimal
- **Hierarchical (Ward linkage)** — Dendrogram confirmed geographic groupings
- **DBSCAN** — Detected dense clusters of high asylum activity (e.g. Turkey, Germany)

**Identified Clusters:**
- **Cluster 0:** High capacity, high volume (USA, Germany) — large infrastructure, manageable relative pressure
- **Cluster 1:** Low capacity, high pressure (Lebanon, Uganda, Jordan) — urgent support needed
- **Cluster 2:** Transitional hubs (Latin America) — moderate displacement, moderate capacity

## Key Findings
- **Lebanon, Jordan, and Uganda** are the most pressure-strained countries despite not having the highest raw asylum numbers
- **Venezuela, Syria, and Afghanistan** are the top origin countries by asylum-seeker count
- The **USA** received the highest total asylum-seekers (10M+) but ranks low on relative pressure
- `Asylum-seekers` and `Total_Displaced` were the most influential features in Random Forest

## Policy Recommendations
- Prioritize financial aid to Cluster 1 nations (Lebanon, Uganda, Jordan)
- Scale infrastructure in high-volume host countries (USA, Germany)
- Implement regional coordination frameworks for countries in similar clusters
- Build early warning systems using predictive modeling to anticipate migration spikes

## Tools and Technologies
- **Language:** Python
- **Libraries:** Pandas, NumPy, Scikit-Learn, Matplotlib, Seaborn
- **Environment:** Jupyter Notebook

## Repository Structure
```
refugee-asylum-analysis/
├── refugee_asylum_analysis.ipynb     # Full analysis notebook
├── refugee_asylum_analysis.pdf       # Project report
└── README.md
```

## Author
**Vaishnavi Tiwari**  
M.S. Data Science, DePaul University  
[LinkedIn](https://www.linkedin.com/in/vaishnavi-tiwari-1a18971ab) · [GitHub](https://github.com/tiwari-vaish)

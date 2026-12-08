# %% md
# Lesson 20: Capstone Project Presentations

**Today's plan (about 2 hours)**

| Time | Content |
|---|---|
| 0:00–0:10 | Opening: rubric and Q&A rules |
| 0:10–1:40 | Student presentations (8 min talk + 2 min Q&A per group, about 9 groups) |
| 1:40–1:55 | Peer review; vote for "Best Insight" and "Best Chart" |
| 1:55–2:00 | Course wrap-up and next-step learning roadmap |

> This notebook is the **capstone project template**: each student makes a copy and completes their project following the structure below. The teacher edition includes a complete demo project.

# %% md
## 1. Project requirements

Use **real public data** to walk through the full data science workflow and answer 1–2 questions you genuinely care about.

**Must include**

1. A clear, answerable research question;
2. Data source (link) and data description (what one row is, what the key columns mean);
3. Data cleaning: handle at least 3 kinds of issues (missing, duplicates, types, outliers, formats…), with a reason for each step;
4. Analysis: use at least two of `groupby` / `pivot_table` / `merge`;
5. Visualization: at least 5 charts and at least 3 chart types, all with takeaway titles, axis labels and units;
6. Conclusions: 3–5 key points, each backed by numbers, plus a discussion of limitations;
7. (Bonus) A machine learning model, compared against a baseline, with the results explained.

**Submit**: the `.ipynb` file (runs without errors after "Restart and run all") + a 5–8 slide presentation (you can reuse the charts from the notebook).

## 2. Rubric (100 points)

| Dimension | Points | What excellent (full marks) looks like |
|---|---|---|
| Question & data | 10 | Specific, meaningful question; reliable data source, clearly described |
| Data cleaning | 20 | Systematic health check; sensible, justified fixes; reproducible cleaning (written as a function) |
| Depth of analysis | 20 | Correct methods; considers groups, comparisons and confounders; goes beyond description |
| Visualization | 20 | Suitable chart types; takeaway titles; consistent colors that highlight the point; nothing misleading |
| Conclusions & delivery | 20 | Conclusions answer the question; backed by numbers; limitations noted; clear, on-time presentation |
| Code quality | 10 | Clear structure, appropriate comments, runs from scratch; no copy-paste repetition |
| Bonus: modeling | +10 | Proper data split, comparison with a baseline, sensible interpretation |

## 3. Recommended data sources

| Source | URL | Notes |
|---|---|---|
| Our World in Data | https://ourworldindata.org | Global development, health, energy, environment; every chart can be downloaded as CSV |
| Kaggle Datasets | https://www.kaggle.com/datasets | All kinds of topics; quality varies, read the descriptions |
| Open Government Canada | https://open.canada.ca | Government statistics, transportation, environment |
| Toronto Open Data | https://open.toronto.ca | City data: bike share, 311 requests, housing |
| NYC Open Data | https://opendata.cityofnewyork.us | Taxis, restaurant inspections, air quality |
| National Bureau of Statistics of China | https://data.stats.gov.cn | Chinese macroeconomic and social statistics |
| UCI Machine Learning Repository | https://archive.ics.uci.edu | Classic modeling datasets |
| Seaborn / Vega sample data | used in class | Good for practice, but please pick new data for the capstone |

## 4. FAQ

- **Data too big?** Use the techniques from Lesson 13: `usecols`, `dtype`, `chunksize`, sampling.
- **Can't find an interesting question?** Start from your work, field of study or hobbies; or do EDA first (`pairplot`, group statistics) and let the data "tell" you the question.
- **Results not significant / nothing found?** "No difference found" is also a conclusion. Write it up honestly and discuss possible reasons.

---

# Project template (students start here)

# %% md
## 0. Project info

- **Project title**:
- **Team members**:
- **One-sentence summary** (fill in after finishing the project):

## 1. Research question

1.
2.

**Why does this question matter? Who would care about the answer?**

# %%
import numpy as np
import pandas as pd
#@include cjk_font
import seaborn as sns
sns.set_theme(style="whitegrid", font=CN_FONT, rc={"axes.unicode_minus": False})

# %% md
## 2. Data

- Source:
- Date retrieved:
- Each row represents:
- Key columns:

| Column | Meaning | Unit / values |
|---|---|---|
| | | |

# %%
# TODO: load the data
# df = pd.read_csv("...")

# %% md
## 3. Data health check

# %%
# TODO: shape / info / describe / isna / duplicated / value_counts

# %% md
**Issues found in the health check:**

| # | Issue | Rows affected | How handled | Reason |
|---|---|---|---|---|
| 1 | | | | |
| 2 | | | | |
| 3 | | | | |

## 4. Data cleaning

# %%
def clean(raw):
    """Write the cleaning steps as a function so they are reproducible."""
    df = raw.copy()
    # TODO
    return df

# %% md
## 5. Exploratory analysis and visualization

Before each chart, write one sentence on "what question this chart answers"; after it, one sentence on "what I see".

### 5.1

# %%
# TODO

# %% md
### 5.2

# %%
# TODO

# %% md
## 6. (Optional) Modeling

# %%
# TODO

# %% md
## 7. Conclusions

1.
2.
3.

**Limitations:**

**With more time / data, I would:**

# %% md teacher
---
# Teacher edition: demo project

## Demo project: economic development, emissions and health: "Do richer countries emit more? Does spending more on health care buy longer lives?"

Below is a condensed but complete demo showing the structure and depth of a solid project. Data comes from Our World in Data (GDP per capita, life expectancy, population, CO₂ emissions). When reviewing in class, you can check it section by section against the rubric.

# %% teacher
# BEGIN SOLUTION
URL = "https://raw.githubusercontent.com/owid/co2-data/master/owid-co2-data.csv"
raw = pd.read_csv(URL, usecols=["country", "year", "iso_code", "population", "gdp", "co2_per_capita"])
health = sns.load_dataset("healthexp")

def clean(raw):
    df = raw[raw["iso_code"].notna() & ~raw["iso_code"].str.startswith("OWID", na=False)].copy()
    df = df[df["year"].between(1970, 2022)]
    df["gdp_pc"] = df["gdp"] / df["population"]
    return df.dropna(subset=["gdp_pc", "co2_per_capita"])

df = clean(raw)
print(df.shape, df["country"].nunique(), "countries")

# Analysis 1: per-capita emissions by income group
latest = df[df["year"] == df.groupby("country")["year"].transform("max")]
latest = latest.assign(income_group=pd.qcut(latest["gdp_pc"], 4, labels=["Low", "Lower-middle", "Upper-middle", "High"]))
print(latest.groupby("income_group", observed=True)["co2_per_capita"].median().round(2))

fig, axes = plt.subplots(1, 2, figsize=(15, 5))
sns.scatterplot(data=latest, x="gdp_pc", y="co2_per_capita", hue="income_group", size="population",
                sizes=(10, 600), alpha=0.6, ax=axes[0])
axes[0].set(xscale="log", yscale="log", xlabel="GDP per capita (log)", ylabel="CO₂ per capita (tonnes, log)",
            title="Richer countries emit more per person, but at the same income levels differ up to 10×")
axes[0].legend(bbox_to_anchor=(1, 1), fontsize=8)

sel = df[df["country"].isin(["United States", "United Kingdom", "Germany", "China", "India"])]
sns.lineplot(data=sel, x="year", y="co2_per_capita", hue="country", ax=axes[1])
axes[1].set(title="US, UK and Germany are down from their peaks; China and India are still rising", ylabel="CO₂ per capita (tonnes)")
plt.tight_layout(); plt.show()

# Analysis 2: health spending and life expectancy (OECD data)
g = sns.relplot(data=health, x="Spending_USD", y="Life_Expectancy", hue="Country", kind="line",
                sort=False, height=4.5, aspect=1.5)
g.figure.suptitle("Life expectancy rises with health spending, but the US spends the most and lives the shortest", y=1.03)
plt.show()
# Example conclusions:
# 1. Median per-capita emissions in the high-income group (about 7.5 t) are more than 20× the low-income group (about 0.3 t);
# 2. UK per-capita emissions have fallen by more than half from their peak, so "rich" does not have to mean "high-emitting";
# 3. Limitations: GDP is a constant-price estimate; country-level correlation does not imply individual-level causation.
# END SOLUTION

# %% md
---
## Course summary: what did we learn?

| Stage | Tools | What you can do now |
|---|---|---|
| Numerical computing | NumPy | Vectorized computation, broadcasting, random simulation, least squares |
| Engineering toolbox | datetime, csv, json, re, logging, ipytest | Handle time zones, parse logs, write tests |
| Tabular analysis | pandas | Read, filter, group, pivot, merge |
| Data cleaning | pandas | Missing values, duplicates, outliers, big files, time series gap filling |
| Visualization | Matplotlib, Seaborn | Pick the right chart and make report-quality figures |
| Machine learning | scikit-learn | Regression, classification, evaluation, tuning, clustering |

## Next-step learning roadmap

- **Deeper statistics**: hypothesis testing, confidence intervals, regression diagnostics (try `statsmodels`, `scipy.stats`)
- **More machine learning**: gradient boosting (XGBoost / LightGBM), feature engineering, model interpretation (SHAP)
- **Deep learning & AI**: PyTorch, Hugging Face, and calling large language model APIs for text analysis
- **Data engineering**: SQL, DuckDB, Polars, Airflow
- **Interactive presentation**: Plotly, Streamlit (turn your analysis into a web app)

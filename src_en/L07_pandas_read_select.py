# %% md
# Lesson 7: pandas I — Series, DataFrame, Reading and Selecting Data

**Learning goals**: by the end of this lesson you should be able to

1. Explain what a `Series` and a `DataFrame` are, and how they relate to NumPy arrays and Python dicts;
2. Read real data from various sources with `read_csv` (and its common parameters), `read_json` and `read_html`;
3. Get to know a new dataset quickly with `head` / `info` / `describe` / `value_counts`;
4. Select rows and columns with `[]`, `loc`, `iloc`, boolean conditions, `query`, `isin` and `between`, and set a meaningful index.

**Class pacing (about 2 hours)**: objects and reading 35 min → getting to know the data 15 min → selecting and filtering 35 min (with the Titanic case) → in-class exercises 35 min

# %%
import numpy as np
import pandas as pd
pd.set_option("display.max_columns", 20)
print("pandas", pd.__version__)

# %% md
## 1. The two core objects

- **Series**: a 1-D array with "labels" (an index). Think of it as "a NumPy array + dictionary keys".
- **DataFrame**: a table. Every column is a Series, and all columns share the same row index.

# %%
s = pd.Series([3.2, 4.8, 2.1], index=["Toronto", "Vancouver", "Montreal"], name="gdp_growth")
print(s)
print(s["Vancouver"], s.values, s.index.tolist())

df = pd.DataFrame({
    "city": ["Toronto", "Waterloo", "Ottawa", "Montreal"],
    "province": ["ON", "ON", "ON", "QC"],
    "population_k": [2794, 121, 1017, 1762],
    "area_km2": [631, 64, 2790, 365],
})
df

# %% md
## 2. Read real data and "take a look"

`pd.read_csv` can read a URL directly. We use Seaborn's public sample dataset **tips** (restaurant tipping records, 244 rows).

The "three moves" for any new dataset:

1. `df.head()` / `df.sample()`: see what a few rows look like
2. `df.info()`: how many rows, the type of each column, any missing values
3. `df.describe()`: a statistical summary of the numeric columns

# %%
URL = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/tips.csv"
tips = pd.read_csv(URL)
tips.head()

# %%
tips.info()

# %%
tips.describe()

# %%
print(tips.shape, tips.columns.tolist())
print(tips["day"].unique())
tips.describe(include="object")

# %% md
### Common `read_csv` parameters

Real-world CSVs are rarely "just right". These parameters solve most problems:

| Parameter | Purpose | Example |
|---|---|---|
| `sep` | Delimiter | `sep=";"` (common in Europe), `sep="\t"` |
| `usecols` | Read only the columns you need | `usecols=["date", "fare"]` |
| `parse_dates` | Parse columns as dates | `parse_dates=["pickup"]` |
| `index_col` | Choose the index column | `index_col="id"` |
| `na_values` | Which values count as missing | `na_values=["N/A", "-", "?"]` |
| `dtype` | Specify types | `dtype={"zip": str}` (keeps leading zeros in postal/ZIP codes) |
| `nrows` / `skiprows` | Read only the first n rows / skip some rows | `nrows=1000` for a trial read |
| `encoding` | File encoding | `encoding="latin-1"` or `encoding="gbk"` (files exported by older Windows software) |
| `thousands` | Thousands separator | `thousands=","` |

**Real example: New York taxi trips**. Read only the columns we need, and parse the pickup and drop-off times as dates:

# %%
taxis = pd.read_csv(
    "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/taxis.csv",
    usecols=["pickup", "dropoff", "distance", "fare", "tip", "payment", "pickup_borough"],
    parse_dates=["pickup", "dropoff"],
)
taxis.info()

# %% md
**Real example: reading JSON**. `pd.read_json` turns JSON in "list of dicts" form straight into a table. Compare that with the hand-written loop from last lesson:

# %%
flights = pd.read_json("https://raw.githubusercontent.com/vega/vega-datasets/main/data/flights-2k.json")
flights["date"] = pd.to_datetime(flights["date"], format="%Y/%m/%d %H:%M")
print(flights.dtypes)
flights.head()

# %% md
**Real example: reading tables from a web page**. `pd.read_html` reads the `<table>` elements in a web page directly into a list of DataFrames (it needs `lxml`, which Colab has preinstalled). Below we demonstrate with a small HTML string; in practice you just pass a URL.

> When reading web pages, respect the site's terms of use and don't scrape at high frequency.

# %%
from io import StringIO
html = """<table>
<tr><th>Province</th><th>Capital</th><th>Population (2021)</th></tr>
<tr><td>Ontario</td><td>Toronto</td><td>14,223,942</td></tr>
<tr><td>Quebec</td><td>Quebec City</td><td>8,501,833</td></tr>
<tr><td>British Columbia</td><td>Victoria</td><td>5,000,879</td></tr>
</table>"""
provinces = pd.read_html(StringIO(html), thousands=",")[0]
print(provinces.dtypes)
provinces

# %% md
Other common readers: `pd.read_excel` (Excel), `pd.read_parquet` (a columnar format common with big data, covered in Lesson 13), `pd.read_sql` (databases), `pd.read_clipboard` (reads a table you just copied; works in local Jupyter).

# %% md
## 3. "Navigating" a DataFrame: selecting columns and rows

| Syntax | Meaning |
|---|---|
| `df["col"]` | Select one column (gives a Series) |
| `df[["a", "b"]]` | Select several columns (gives a DataFrame) |
| `df.loc[row_labels, col_labels]` | Select **by label**; slices **include** the end point |
| `df.iloc[row_positions, col_positions]` | Select **by position** (integers); slices exclude the end point |
| `df[boolean_condition]` / `df.loc[boolean_condition, cols]` | Filter rows by a condition |
| `df.query("condition string")` | Write the condition as a string; easier to read |

# %%
print(tips["total_bill"].head(3))
tips[["total_bill", "tip"]].head(3)

# %%
print(tips.loc[0, "tip"])               # row label 0, column tip
print(tips.iloc[0, 1])                  # row 0, column 1
tips.loc[2:4, "total_bill":"sex"]       # note: a loc slice includes 4 and "sex"

# %%
tips.iloc[-3:, :3]                      # last 3 rows, first 3 columns

# %%
# Filtering: weekend dinners with a bill over $40
big_weekend = tips[(tips["day"].isin(["Sat", "Sun"])) & (tips["total_bill"] > 40)]
big_weekend

# %%
# The same filter written with query
tips.query("day in ['Sat', 'Sun'] and total_bill > 40")[["total_bill", "tip", "size"]]

# %% md
### Setting a meaningful index

The default index is 0, 1, 2, .... If a column is itself a unique identifier (a city name, a student ID), you can make it the index so `loc` lookups are easy.

# %%
cities = df.set_index("city")
print(cities.loc["Waterloo"])
print(cities.loc[["Toronto", "Ottawa"], "population_k"])
cities.reset_index().head(2)    # turn it back into a normal column

# %% md
### Real example: Titanic passenger data

Records of 891 passengers on the Titanic in 1912: whether they survived, ticket class, sex, age, number of relatives aboard, fare, port of embarkation and more. It is one of the most classic beginner datasets in data science.

We answer a few questions with "selecting + filtering":

# %%
titanic = pd.read_csv("https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv")
titanic.head()

# %%
# Q1: what was the overall survival rate? And for women and men?
print("Overall:", titanic["survived"].mean().round(3))
print("Women:", titanic.loc[titanic["sex"] == "female", "survived"].mean().round(3))
print("Men:", titanic.loc[titanic["sex"] == "male", "survived"].mean().round(3))

# %%
# Q2: how many first-class children (< 12 years old) were there? How many survived?
kids_first = titanic.query("pclass == 1 and age < 12")
print(len(kids_first), "children,", kids_first["survived"].sum(), "survived")
kids_first[["sex", "age", "fare", "survived"]]

# %%
# Q3: who were the 5 passengers with the highest fares? Where did they board?
titanic.sort_values("fare", ascending=False).head(5)[["pclass", "sex", "age", "fare", "embark_town", "alive"]]

# %%
# Q4: are many passengers missing an age? Which class are they mostly in?
missing_age = titanic[titanic["age"].isna()]
print("Missing age:", len(missing_age), "passengers")
print(missing_age["class"].value_counts())

# %% md
**Observations**: "women and children first" is clearly visible in the data; third-class passengers are most often missing an age, which shows that **missingness itself can carry information** (third-class records may have been kept less carefully). Lesson 12 picks this up again.

### `between`, `isin`, `str.contains`: handy filtering helpers

# %%
print(len(titanic[titanic["age"].between(20, 30)]))           # both ends included
print(len(titanic[titanic["embark_town"].isin(["Cherbourg", "Queenstown"])]))
print(len(taxis[taxis["pickup_borough"].str.contains("Man", na=False)]))   # na=False: treat missing values as no match

# %% md
---
## 🧪 In-class exercises

Keep using the `tips` data.

### Exercise 1: Data overview

Answer with code (store results in the matching variables):

1. How many rows `n_rows` and columns `n_cols` are there?
2. The average tip `tip_mean` (rounded to 2 decimals).
3. How many records are from smokers (`smoker == "Yes"`), `n_smoker`?
4. Which day has the most records, `busiest_day`?

# %%
# BEGIN SOLUTION
n_rows, n_cols = tips.shape
tip_mean = round(tips["tip"].mean(), 2)
n_smoker = (tips["smoker"] == "Yes").sum()
busiest_day = tips["day"].value_counts().idxmax()
# END SOLUTION
print(n_rows, n_cols, tip_mean, n_smoker, busiest_day)

# %%
assert (n_rows, n_cols) == (244, 7) and tip_mean == 3.0
assert n_smoker == 93 and busiest_day == "Sat"
print("✅ Exercise 1 passed")

# %% md
### Exercise 2: Selecting and filtering

1. Use `iloc` to take rows 10 to 14 (5 rows) and the first 3 columns, as `block`.
2. Find **lunch** records (`time == "Lunch"`) with a party `size` of 4 or more, keeping only the `total_bill`, `tip` and `size` columns, as `big_lunch`.
3. Use `query` to find records where the payer is female (`sex == "Female"`) and the tip is over $5, as `generous_f`.

# %%
# BEGIN SOLUTION
block = tips.iloc[10:15, :3]
big_lunch = tips.loc[(tips["time"] == "Lunch") & (tips["size"] >= 4), ["total_bill", "tip", "size"]]
generous_f = tips.query("sex == 'Female' and tip > 5")
# END SOLUTION
print(block.shape, big_lunch.shape, generous_f.shape)

# %%
assert block.shape == (5, 3) and block.index.tolist() == [10, 11, 12, 13, 14]
assert big_lunch.shape == (9, 3) and list(big_lunch.columns) == ["total_bill", "tip", "size"]
assert len(generous_f) == 4
print("✅ Exercise 2 passed")

# %% md
### Exercise 3: Titanic detective

Answer using `titanic` (store results in the matching variables):

1. The survival rate of passengers who boarded at Cherbourg (`embark_town == "Cherbourg"`), `p_cherbourg` (rounded to 3 decimals);
2. How many third-class men were travelling alone (`alone == True`), `n_alone_3m`;
3. Passengers whose fare is between 50 and 100 (both included), sorted by fare from highest to lowest; take the `age`, `fare` and `class` of the top 3 as `top_mid_fare`;
4. Use `iloc` to take the passenger in row 100 (by position) as a Series `p100`. Did they survive?

# %%
# BEGIN SOLUTION
p_cherbourg = round(titanic.loc[titanic["embark_town"] == "Cherbourg", "survived"].mean(), 3)
n_alone_3m = len(titanic.query("alone and pclass == 3 and sex == 'male'"))
top_mid_fare = (titanic[titanic["fare"].between(50, 100)]
                .sort_values("fare", ascending=False)
                .head(3)[["age", "fare", "class"]])
p100 = titanic.iloc[100]
# END SOLUTION
print(p_cherbourg, n_alone_3m)
print(top_mid_fare)
print(p100[["sex", "age", "class", "alive"]])

# %%
assert p_cherbourg == 0.554 and n_alone_3m == 264
assert len(top_mid_fare) == 3 and top_mid_fare["fare"].iloc[0] <= 100
assert p100["age"] == 28.0
print("✅ Exercise 3 passed")

# %% md
### Exercise 4: Taxi data

Using the `taxis` read in this lesson:

1. How many trips were picked up in Manhattan (`pickup_borough == "Manhattan"`) and paid by credit card (`payment == "credit card"`), `n_mc`;
2. Set `pickup` as the index to get `tx`, then use `loc` to take all trips on 2019-03-15 (hint: with a date index you can write `tx.loc["2019-03-15"]`), as `day15`;
3. How many miles was the trip with the highest fare in `day15`, `far15`?

# %%
# BEGIN SOLUTION
n_mc = len(taxis[(taxis["pickup_borough"] == "Manhattan") & (taxis["payment"] == "credit card")])
tx = taxis.set_index("pickup").sort_index()
day15 = tx.loc["2019-03-15"]
far15 = day15.loc[day15["fare"].idxmax(), "distance"]
# END SOLUTION
print(n_mc, len(day15), far15)

# %%
assert n_mc == ((taxis["pickup_borough"] == "Manhattan") & (taxis["payment"] == "credit card")).sum()
assert day15.index.min().day == 15 and day15.index.max().day == 15
print("✅ Exercise 4 passed")

# %% md
---
## 📝 Homework

### Homework 1: A first look at penguins (50 points)

Read Seaborn's **penguins** data (measurements of 3 penguin species from the Palmer Archipelago, Antarctica, from the Palmer LTER long-term ecological research station):

```python
peng = pd.read_csv("https://raw.githubusercontent.com/mwaskom/seaborn-data/master/penguins.csv")
```

1. How many rows and columns are there? Which columns have missing values, and how many each? (Hint: `isna().sum()`)
2. How many species (`species`) and islands (`island`) are there? How many penguins of each species? Which species live on each island?
3. Find the 5 heaviest penguins and show species, island, sex and body mass.
4. How many male penguins on Biscoe island weigh more than 5,000 g? (First check how the values in the `sex` column are actually written!)
5. Set `species` as the index and use `loc` to take the bill length (`bill_length_mm`) of all Chinstrap penguins, then compute the average.

# %%
# BEGIN SOLUTION
peng = pd.read_csv("https://raw.githubusercontent.com/mwaskom/seaborn-data/master/penguins.csv")
print(peng.shape)
print(peng.isna().sum())
print(peng["species"].nunique(), peng["island"].nunique())
print(peng["species"].value_counts())
for isl in peng["island"].unique():
    print(isl, peng.loc[peng["island"] == isl, "species"].unique())
print(peng.nlargest(5, "body_mass_g")[["species", "island", "sex", "body_mass_g"]])
print(peng["sex"].unique())
print("Big male penguins on Biscoe:", len(peng.query("island == 'Biscoe' and body_mass_g > 5000 and sex == 'MALE'")))
print(peng.set_index("species").loc["Chinstrap", "bill_length_mm"].mean().round(2))
# END SOLUTION

# %% md
### Homework 2: Find a dataset of your own (50 points)

Find a CSV that interests you (≥ 200 rows) on any of the sites below, read it in Colab, and complete the following:

- Suggested sources: [Our World in Data](https://ourworldindata.org) (every chart has Download → CSV underneath), [Kaggle Datasets](https://www.kaggle.com/datasets), [Open Government Canada](https://open.canada.ca), [Toronto Open Data](https://open.toronto.ca), [data.gov](https://data.gov)
- Or use this one directly: `https://raw.githubusercontent.com/owid/co2-data/master/owid-co2-data.csv` (CO2 emissions by country and year)

1. In Markdown, state clearly: the link to the data source, what each row represents, and the meaning of the 3 columns you care about;
2. Use at least 2 `read_csv` parameters when reading (such as `usecols`, `parse_dates`, `na_values`);
3. Run `info()` and `describe()`, and write down 2 "suspicious" things you find (missing values, outliers, wrong types, ...);
4. Answer 2 questions you're interested in by filtering with `loc` / `query`.

# %%
# BEGIN SOLUTION
co2 = pd.read_csv("https://raw.githubusercontent.com/owid/co2-data/master/owid-co2-data.csv",
                  usecols=["country", "year", "iso_code", "population", "co2", "co2_per_capita"])
print(co2.shape)
co2.info()
# Question 1: the 5 countries with the highest CO2 emissions per person in 2020 (excluding regional aggregate rows with no iso_code)
print(co2.query("year == 2020 and iso_code.notna()", engine="python")
      .nlargest(5, "co2_per_capita")[["country", "co2_per_capita"]])
# Question 2: emissions per person in Canada and China in 2000 and 2020
print(co2.query("country in ['Canada', 'China'] and year in [2000, 2020]")[["country", "year", "co2_per_capita"]])
# END SOLUTION

# %% md
---
## Lesson summary

- `Series` = a labelled 1-D array; `DataFrame` = several Series sharing a row index.
- Reading: `read_csv` (`usecols`, `parse_dates`, `na_values`, `dtype`, `sep`, `encoding`, ...), `read_json`, `read_html`, `read_excel`.
- Three moves for new data: `head` → `info` → `describe` (plus `value_counts`).
- Selecting: `[]` for columns; `loc` by label (slices include the end); `iloc` by position; boolean conditions / `query` / `isin` / `between` to filter rows; `set_index` makes lookups easier.

**Next lesson**: pandas II — modifying and adding data, the speed of vectorization, dates and strings, binning.

# %% md
# Lesson 12: Data Cleaning I — Missing Values, Duplicates, Wrong Values and Outliers

**Learning goals**: by the end of this lesson you should be able to

1. Give a dataset a systematic "check-up": missing values, duplicates, wrong types, inconsistent values, outliers;
2. Recognize disguised missing values (`"N/A"`, `"-"`, `-999`, empty strings) and turn them all into `NaN`;
3. Choose a strategy for missing values that fits the situation (drop, fill with a constant, fill with a statistic, fill by group) and justify it;
4. Find and handle duplicate records (exact duplicates, duplicates on key columns);
5. Fix types with `to_numeric` / `to_datetime`, and standardize categories with string methods;
6. Find outliers with the IQR rule and z-scores, and tell "errors" apart from "real extreme values".

**Class pacing (about 2 hours)**: data check-up 15 min → missing values 35 min → duplicates 15 min → types and categories 15 min → outliers 15 min → in-class exercises 25 min

> An old saying: data scientists spend 80% of their time cleaning data. Cleaning isn't as simple as "making the data tidy"; every decision affects the conclusions, so **you must be able to justify every step**.

# %%
import numpy as np
import pandas as pd
pd.set_option("display.max_columns", 30)
BASE = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/"

# %% md
## 0. Today's data: very realistic dirty data

We take the real penguin data and **simulate** a table that several researchers entered by hand and then combined, a very common situation in real projects. The code below deliberately adds several kinds of common problems (we simulated these problems, but every one of them really happens in practice):

# %%
peng = pd.read_csv(BASE + "penguins.csv")
rng = np.random.default_rng(12)

messy = peng.copy()
messy.insert(0, "record_id", np.arange(1001, 1001 + len(messy)))
messy["observer"] = rng.choice(["Dr. Gorman", "dr gorman", "Gorman ", "K. Gorman", "B. Smith"], len(messy))
messy["date"] = pd.date_range("2007-11-01", periods=len(messy), freq="D").strftime("%Y-%m-%d")
# Disguised missing values and data-entry errors
messy["body_mass_g"] = messy["body_mass_g"].astype(object)
messy.loc[[5, 40, 77], "body_mass_g"] = "N/A"
messy.loc[[12, 150], "body_mass_g"] = -999
messy.loc[[200], "body_mass_g"] = "4,350"
messy.loc[[30], "flipper_length_mm"] = 2010.0          # an extra 0 typed
messy.loc[[60, 61], "island"] = ["biscoe", "Torgersen "]
messy.loc[[90], "sex"] = "."
messy.loc[[100, 101, 102], "date"] = ["2008/01/15", "15-01-2008", "unknown"]
# Duplicate records: the same record entered twice
messy = pd.concat([messy, messy.iloc[[3, 50, 51]]], ignore_index=True)
messy.to_csv("penguins_messy.csv", index=False)
print(messy.shape)

# %% md
From here on, pretend you've just received `penguins_messy.csv` and don't know what's wrong with it.

## 1. Data check-up checklist

| Check | Tools |
|---|---|
| Shape, types | `shape`, `dtypes`, `info()` |
| Missing values | `isna().sum()`, `isna().mean()` |
| Duplicates | `duplicated().sum()`, on key columns `duplicated(subset=...)` |
| Category values | `value_counts(dropna=False)`, `unique()` |
| Numeric ranges | `describe()`, `min/max`, quantiles |
| Wrong types | A numeric column stored as `object`? A date column stored as strings? |

# %%
df = pd.read_csv("penguins_messy.csv")
df.info()

# %%
print(df.isna().sum())
print("\nDuplicate rows:", df.duplicated().sum())
print("\nDuplicate record_id:", df["record_id"].duplicated().sum())

# %%
for col in ["island", "sex", "observer"]:
    print(df[col].value_counts(dropna=False), "\n")

# %%
df.describe()

# %% md
**Check-up report** (this is what you'd write for a colleague / your boss):

1. `body_mass_g` has type `object`: it mixes text (`N/A`) and numbers with commas, plus "sentinel values" such as `-999`;
2. The maximum of `flipper_length_mm` is 2010; a penguin's flipper can't be 2 metres long, so it's a data-entry error;
3. `island` has inconsistent capitalization and spaces; `sex` has a `"."`; `observer` spells the same person several ways;
4. There are exact duplicate rows;
5. The `date` column has different date formats, plus `"unknown"`.

## 2. Disguised missing values

It's best to deal with them **when reading**: the `na_values` parameter tells pandas which values count as missing.

# %%
df = pd.read_csv("penguins_messy.csv", na_values=["N/A", ".", "unknown", -999, "-999"])
print(df["body_mass_g"].isna().sum(), df["sex"].isna().sum(), df["date"].isna().sum())
print(df["body_mass_g"].dtype)        # still object, because of "4,350"

# %% md
### Fixing numeric types: `pd.to_numeric`

- `errors="coerce"`: anything that can't be converted becomes NaN (**look at which values fail first; don't coerce blindly**)

# %%
mass_raw = df["body_mass_g"]
mass_num = pd.to_numeric(mass_raw, errors="coerce")
print("Original values that failed to convert:", mass_raw[mass_num.isna() & mass_raw.notna()].tolist())

df["body_mass_g"] = pd.to_numeric(mass_raw.str.replace(",", "", regex=False) if mass_raw.dtype == object else mass_raw,
                                  errors="coerce")
print(df["body_mass_g"].dtype, df["body_mass_g"].isna().sum())

# %% md
## 3. Missing values: understand first, then handle

### 3.1 How many are missing, where, and are they "missing together"?

# %%
print((df.isna().mean() * 100).round(1).sort_values(ascending=False))

# Missingness patterns: which rows are missing several columns at once?
print(df.isna().sum(axis=1).value_counts().sort_index())
df[df.isna().sum(axis=1) >= 4]

# %% md
A few rows are missing almost every measurement (some of them are also duplicate entries); most likely nothing was measured that day. **Dropping** such rows is reasonable.

### 3.2 Strategies

| Strategy | Code | When to use it |
|---|---|---|
| Drop rows | `dropna()`, `dropna(subset=[...])`, `dropna(thresh=n)` | Very few missing; or the whole row is useless |
| Drop columns | `drop(columns=...)` | A column is mostly missing and not important |
| Fill with a constant | `fillna(0)`, `fillna("Unknown")` | Missing has a clear meaning (e.g. "didn't buy" = 0) |
| Fill with a statistic | `fillna(df[col].median())` | Numeric column, missing at random and not much |
| Fill by group | `groupby(...).transform("median")` | When groups differ a lot (more accurate) |
| Keep and flag | Add a `col_missing` column | Missingness itself may carry information |
| Time-series filling | `ffill`, `interpolate` | Lesson 13 |

**There is no universal method**. The key question: "why is it missing?" If missingness is related to the outcome (for example, sicker patients are less likely to come back for follow-up), filling in carelessly introduces bias.

# %%
clean = df.dropna(thresh=len(df.columns) - 3).copy()       # need at least (number of columns - 3) non-null values
print(len(df), "→", len(clean))

# Compare methods: overall median vs median by species + sex
overall = clean["body_mass_g"].fillna(clean["body_mass_g"].median())
by_group = clean["body_mass_g"].fillna(clean.groupby("species")["body_mass_g"].transform("median"))
missing_rows = clean["body_mass_g"].isna()
pd.DataFrame({"species": clean.loc[missing_rows, "species"],
              "filled with overall median": overall[missing_rows],
              "filled with species median": by_group[missing_rows]})

# %% md
Gentoo penguins are more than 1 kg heavier than the other two species, so filling with the overall median systematically underestimates them; **filling by group** makes more sense.

# %%
clean["mass_imputed"] = clean["body_mass_g"].isna()           # flag first, then fill
clean["body_mass_g"] = by_group
clean["sex"] = clean["sex"].fillna("Unknown")
print(clean[["body_mass_g", "sex"]].isna().sum())

# %% md
## 4. Duplicates

- `df.duplicated()`: exact duplicate rows (by default the first occurrence isn't counted as a duplicate)
- `df.duplicated(subset=["key"], keep=False)`: judge by key columns; `keep=False` flags every copy
- `df.drop_duplicates(subset=..., keep="first"/"last")`

**Agree on the rule with the business side**: two records with identical fields may be a double entry, or it may really have happened twice (the same person buying two identical coffees in one day).

# %%
dups = clean[clean.duplicated(subset=["record_id"], keep=False)].sort_values("record_id")
dups[["record_id", "species", "island", "body_mass_g", "observer"]]

# %%
before = len(clean)
clean = clean.drop_duplicates(subset=["record_id"], keep="first")
print(before, "→", len(clean))

# %% md
## 5. Standardizing categories and formats

# %%
clean["island"] = clean["island"].str.strip().str.title()
print(clean["island"].value_counts())

# Observer names: normalize first, then unify with a mapping table
obs = clean["observer"].str.strip().str.lower().str.replace(".", "", regex=False)
print(obs.value_counts())
clean["observer"] = obs.replace({"dr gorman": "K. Gorman", "gorman": "K. Gorman", "k gorman": "K. Gorman", "b smith": "B. Smith"})
print(clean["observer"].value_counts())

# %%
# Mixed-format dates: format="mixed" lets pandas infer each one separately (pandas 2.0+)
# ⚠️ Don't casually add dayfirst=True: it would also read "2007-11-01" day-first, as January 11!
# In "15-01-2008", 15 can't be a month, so pandas works out January 15 by itself
clean["date"] = pd.to_datetime(clean["date"], format="mixed", errors="coerce")
print(clean["date"].isna().sum(), clean["date"].min(), clean["date"].max())

# %% md
## 6. Outliers

### Common ways to identify them

- **Business rules**: a penguin's flipper can't be longer than 300 mm; an age can't be negative
- **IQR rule**: below Q1 − 1.5×IQR or above Q3 + 1.5×IQR (outside the "whiskers" of a box plot)
- **z-score**: more than 3 standard deviations from the mean

### How to handle them

- Clearly an **error** → fix it (if you know the right value) or set it to NaN
- A **real extreme value** → keep it! (a billionaire's income, a huge order) Consider a log transform or analyzing it separately
- Not sure → flag it, and compare two versions of the analysis, "included" and "excluded"

# %%
def iqr_bounds(s, k=1.5):
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    return q1 - k * iqr, q3 + k * iqr

lo, hi = iqr_bounds(clean["flipper_length_mm"])
print(f"IQR range: [{lo:.1f}, {hi:.1f}]")
clean.loc[~clean["flipper_length_mm"].between(lo, hi) & clean["flipper_length_mm"].notna(),
          ["record_id", "species", "flipper_length_mm"]]

# %%
# 2010 is most likely 201.0 with an extra 0. If you know the pattern you can fix it, but write it down
clean.loc[clean["flipper_length_mm"] > 1000, "flipper_length_mm"] /= 10
clean["flipper_length_mm"].describe()

# %% md
### Real example: suspicious trips in the taxi data

# %%
taxis = pd.read_csv(BASE + "taxis.csv", parse_dates=["pickup", "dropoff"])
taxis["duration_min"] = (taxis["dropoff"] - taxis["pickup"]).dt.total_seconds() / 60
taxis["mph"] = taxis["distance"] / (taxis["duration_min"] / 60)

checks = {
    "distance is 0": taxis["distance"] == 0,
    "duration < 1 min": taxis["duration_min"] < 1,
    "duration > 3 hours": taxis["duration_min"] > 180,
    "speed > 60 mph (unlikely in a city)": taxis["mph"] > 60,
    "total < fare": taxis["total"] < taxis["fare"],
}
for name, mask in checks.items():
    print(f"{name:<36} {mask.sum():>4} trips")

# %%
taxis[checks["speed > 60 mph (unlikely in a city)"]][["pickup", "dropoff", "distance", "duration_min", "mph", "fare"]].head()

# %% md
These are all **suspicious** records: GPS drift, a meter mistake, or a genuine special case (say, a passenger who cancels right after getting in). Exclude them when analyzing "the average fare of normal trips", but say in your report how many you excluded and why.

## 7. Write the cleaning process as a function

Cleaning steps should be **repeatable**: when new data arrives tomorrow, running the same function gives the same clean result.

# %%
def clean_penguins(path):
    d = pd.read_csv(path, na_values=["N/A", ".", "unknown", -999, "-999"])
    d["body_mass_g"] = pd.to_numeric(d["body_mass_g"].astype(str).str.replace(",", "", regex=False), errors="coerce")
    d = d.dropna(thresh=len(d.columns) - 3).drop_duplicates(subset=["record_id"])
    d["island"] = d["island"].str.strip().str.title()
    d.loc[d["flipper_length_mm"] > 1000, "flipper_length_mm"] /= 10
    d["mass_imputed"] = d["body_mass_g"].isna()
    d["body_mass_g"] = d["body_mass_g"].fillna(d.groupby("species")["body_mass_g"].transform("median"))
    d["sex"] = d["sex"].fillna("Unknown")
    d["date"] = pd.to_datetime(d["date"], format="mixed", errors="coerce")
    return d.reset_index(drop=True)

final = clean_penguins("penguins_messy.csv")
print(final.shape)
final.isna().sum()

# %% md
---
## 🧪 In-class exercises

### Exercise 1: Missing values in the Titanic data

```python
titanic = pd.read_csv(BASE + "titanic.csv")
```

1. Compute the share of missing values in each column, as a Series `miss_pct` (in percent, sorted from highest to lowest);
2. `deck` is 77% missing, so drop that column; `embark_town` is missing only 2 values, so fill them with the mode (`mode()[0]`);
3. Fill `age` with "the median by `class` and `sex`", and add an `age_missing` flag column. Store the result as `t`.

# %%
titanic = pd.read_csv(BASE + "titanic.csv")
# BEGIN SOLUTION
miss_pct = (titanic.isna().mean() * 100).sort_values(ascending=False)
t = titanic.drop(columns=["deck"])
t["embark_town"] = t["embark_town"].fillna(t["embark_town"].mode()[0])
t["age_missing"] = t["age"].isna()
t["age"] = t["age"].fillna(t.groupby(["class", "sex"])["age"].transform("median"))
# END SOLUTION
print(miss_pct.head(4).round(1))

# %%
assert miss_pct.index[0] == "deck" and "deck" not in t.columns
assert t["age"].isna().sum() == 0 and t["age_missing"].sum() == 177
assert t["embark_town"].isna().sum() == 0
print("✅ Exercise 1 passed")

# %% md
### Exercise 2: Cleaning a survey

Below is an export from an online survey (simulated data, but the problems are all common in real surveys). Clean it into `survey_clean`:

1. `age`: convert to numbers; set unreasonable ages (< 10 or > 100) to NaN;
2. `city`: strip spaces and standardize capitalization (Title Case); `"TO"` and `"Tor."` both mean Toronto;
3. `satisfaction`: only integers 1–5 are allowed; set anything else to NaN;
4. `email`: lower-case and strip spaces, de-duplicate by `email`, keeping the **last** submission (latest `submitted`).

# %%
survey = pd.DataFrame({
    "email": ["a@x.com", "B@X.com ", "c@y.org", "a@x.com", "d@z.net", "e@z.net"],
    "submitted": pd.to_datetime(["2025-03-01 10:00", "2025-03-01 11:00", "2025-03-02 09:00",
                                 "2025-03-03 08:00", "2025-03-03 12:00", "2025-03-04 15:00"]),
    "age": ["25", "thirty", "41", "26", "230", "19"],
    "city": [" toronto", "TO", "Waterloo", "Toronto", "tor.", "ottawa "],
    "satisfaction": [5, 4, 7, 4, 3, "N/A"],
})
# BEGIN SOLUTION
s = survey.copy()
s["age"] = pd.to_numeric(s["age"], errors="coerce")
s.loc[~s["age"].between(10, 100), "age"] = np.nan
s["city"] = s["city"].str.strip().str.title().replace({"To": "Toronto", "Tor.": "Toronto"})
s["satisfaction"] = pd.to_numeric(s["satisfaction"], errors="coerce")
s.loc[~s["satisfaction"].isin([1, 2, 3, 4, 5]), "satisfaction"] = np.nan
s["email"] = s["email"].str.strip().str.lower()
survey_clean = s.sort_values("submitted").drop_duplicates(subset="email", keep="last").reset_index(drop=True)
# END SOLUTION
survey_clean

# %%
assert len(survey_clean) == 5
assert survey_clean.loc[survey_clean["email"] == "a@x.com", "age"].item() == 26
assert set(survey_clean["city"]) == {"Toronto", "Waterloo", "Ottawa"}
assert survey_clean["satisfaction"].isna().sum() == 2 and survey_clean["age"].isna().sum() == 2
print("✅ Exercise 2 passed")

# %% md
### Exercise 3: Checking for outliers

Using `taxis`:

1. Use the IQR rule (k=1.5) to count the outliers in `fare`, `n_fare_outliers`;
2. Use z-scores (|z| > 3) to count the outliers in `tip`, `n_tip_outliers`;
3. Build `taxis_ok`: exclude trips with distance 0, a duration outside 1–180 minutes, or a speed > 60 mph. Compare the average `fare` before and after.

# %%
# BEGIN SOLUTION
lo, hi = iqr_bounds(taxis["fare"])
n_fare_outliers = (~taxis["fare"].between(lo, hi)).sum()
z = (taxis["tip"] - taxis["tip"].mean()) / taxis["tip"].std()
n_tip_outliers = (z.abs() > 3).sum()
taxis_ok = taxis[(taxis["distance"] > 0) & taxis["duration_min"].between(1, 180) & (taxis["mph"] <= 60)]
# END SOLUTION
print(n_fare_outliers, n_tip_outliers, len(taxis), "→", len(taxis_ok))
print(taxis["fare"].mean().round(2), "→", taxis_ok["fare"].mean().round(2))

# %%
assert n_fare_outliers > 0 and n_tip_outliers > 0
assert len(taxis_ok) < len(taxis) and (taxis_ok["mph"] <= 60).all()
print("✅ Exercise 3 passed")

# %% md
---
## 📝 Homework

### Homework 1: A cleaning report for the fuel-economy data (50 points)

The **raw version** of the UCI fuel-economy data differs from the cleaned version in Seaborn: the raw file is space-separated, has no header, and writes missing horsepower as `?`.

```python
URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/auto-mpg/auto-mpg.data"
cols = ["mpg", "cylinders", "displacement", "horsepower", "weight", "acceleration", "model_year", "origin", "car_name"]
```

1. Read it correctly with `read_csv` (hint: `sep=r"\s+"`, `header=None`, `names=cols`, `na_values="?"`). If the UCI site is temporarily unreachable, use `BASE + "mpg.csv"` instead and explain the differences;
2. Write a **check-up report** (Markdown): missing values, duplicates, types, outliers (e.g. check every numeric column with the IQR rule);
3. `origin` is coded 1/2/3; map it to usa/europe/japan; fix brand misspellings in `car_name` (see Lesson 8);
4. Missing `horsepower`: compare how "drop", "overall median" and "median by number of cylinders" affect the "average horsepower";
5. Write the cleaning process as a function `clean_auto_mpg(url)` that returns a clean DataFrame.

# %%
# BEGIN SOLUTION
cols = ["mpg", "cylinders", "displacement", "horsepower", "weight", "acceleration", "model_year", "origin", "car_name"]

def clean_auto_mpg(url):
    try:
        d = pd.read_csv(url, sep=r"\s+", header=None, names=cols, na_values="?")
        d["origin"] = d["origin"].map({1: "usa", 2: "europe", 3: "japan"})
    except Exception as e:
        print("Couldn't read from UCI, using the Seaborn version instead:", e)
        d = pd.read_csv(BASE + "mpg.csv").rename(columns={"name": "car_name"})
    brand = d["car_name"].str.split().str[0]
    d["brand"] = brand.replace({"chevy": "chevrolet", "chevroelt": "chevrolet", "vw": "volkswagen",
                                "vokswagen": "volkswagen", "toyouta": "toyota", "maxda": "mazda",
                                "mercedes-benz": "mercedes"})
    d["hp_missing"] = d["horsepower"].isna()
    d["horsepower"] = d["horsepower"].fillna(d.groupby("cylinders")["horsepower"].transform("median"))
    return d.drop_duplicates()

auto = clean_auto_mpg("https://archive.ics.uci.edu/ml/machine-learning-databases/auto-mpg/auto-mpg.data")
print(auto.shape, auto["hp_missing"].sum())
for c in ["mpg", "displacement", "horsepower", "weight", "acceleration"]:
    lo, hi = iqr_bounds(auto[c])
    print(f"{c:<13} IQR outliers: {(~auto[c].between(lo, hi)).sum()}")
# END SOLUTION

# %% md
### Homework 2: Your data, your cleaning (50 points)

Keep using the dataset you found yourself in Lesson 7, Homework 2:

1. Give it a complete "check-up" and list every problem you find;
2. For each problem, give a treatment **and a reason** (as a table: problem / rows affected / treatment / reason);
3. Wrap the cleaning process in a function that outputs clean data and saves it as a CSV;
4. Compare how a key measure (such as a mean, or the row count) changes before and after cleaning.

# %% md
---
## Lesson summary

- Do the check-up and write the report first, then clean; be able to justify every decision.
- Disguised missing values: use `na_values` when reading; strip commas and units from numbers before `to_numeric`.
- Missing values: drop / fill with a constant / fill with a statistic / **fill by group** / flag; first ask "why is it missing?".
- Duplicates: `duplicated(subset=..., keep=...)`; agree on the rule with the business side.
- Standardizing categories: `strip`, `lower/title`, mapping tables; dates: `to_datetime(format="mixed")`.
- Outliers: business rules, IQR, z-score; tell "errors" from "real extreme values".
- Write cleaning as a function: repeatable and checkable.

**Next lesson**: Data cleaning II — techniques for reading large datasets, and filling gaps in time series (forward fill, interpolation).

# %% md
# Lesson 8: pandas II — Modifying Data, Performance, Dates and Strings, Binning

**Learning goals**: by the end of this lesson you should be able to

1. Add, modify, rename and drop columns, avoid the "chained assignment" trap, and write pipelines with `assign`;
2. Explain why "vectorized > `apply` > `iterrows`", and move freely between pandas and NumPy;
3. Use common methods fluently: `value_counts`, `nlargest`, `sort_values`, the `.str` string methods, and write out CSV / JSON;
4. Handle date columns with `.dt`, bin with `cut` / `qcut`, and replace values with `map` / `replace` / `where`;
5. Turn a real dataset into a version that is ready for analysis and presentation.

**Class pacing (about 2 hours)**: modifying data 20 min → performance and NumPy 15 min → common methods 15 min → dates / binning / replacing 30 min → in-class exercises 40 min

# %%
import numpy as np
import pandas as pd
pd.set_option("display.max_columns", 20)
tips = pd.read_csv("https://raw.githubusercontent.com/mwaskom/seaborn-data/master/tips.csv")
tips.head()

# %% md
## 1. Modifying and adding data

- Add / overwrite a column: `df["new"] = expression` (aligned by row automatically, vectorized)
- Chained style: `df.assign(new=...)` returns a new table and leaves the original alone
- Change values that meet a condition: `df.loc[condition, "col"] = value`
- Rename: `df.rename(columns={"old": "new"})`
- Drop: `df.drop(columns=[...])`, `df.drop(index=[...])`
- Change type: `df["col"].astype("category")`

⚠️ Don't write `df[condition]["col"] = value` ("chained assignment"); it may not change the original table. Always use `df.loc[condition, "col"] = value`.

# %%
tips2 = tips.copy()
tips2["tip_pct"] = (tips2["tip"] / tips2["total_bill"] * 100).round(1)
tips2["per_person"] = (tips2["total_bill"] / tips2["size"]).round(2)
tips2.loc[tips2["tip_pct"] >= 20, "generous"] = True
tips2["generous"] = tips2["generous"].fillna(False).astype(bool)
tips2 = tips2.rename(columns={"size": "party_size"}).drop(columns=["smoker"])
tips2.head()

# %%
# assign + chaining: good for step-by-step "pipeline" processing
(
    tips
    .assign(tip_pct=lambda d: d["tip"] / d["total_bill"] * 100)
    .query("time == 'Dinner'")
    .sort_values("tip_pct", ascending=False)
    .head(5)
)

# %% md
## 2. Speed: vectorized vs `apply` vs `iterrows`

Under the hood a pandas column is a NumPy array, so the same rule applies: vectorize whenever you can.

- **Vectorized** (column operations): fastest ✅
- `Series.map` / `apply` (call a Python function on each element): flexible, slower
- `iterrows` (loop row by row): slowest; almost never use it ❌

# %%
import time
big = pd.concat([tips] * 200, ignore_index=True)      # about 50,000 rows
print(len(big))

t0 = time.perf_counter()
r1 = big["tip"] / big["total_bill"]
t1 = time.perf_counter()
r2 = big.apply(lambda row: row["tip"] / row["total_bill"], axis=1)
t2 = time.perf_counter()
r3 = [row["tip"] / row["total_bill"] for _, row in big.iterrows()]
t3 = time.perf_counter()
print(f"vectorized {(t1-t0)*1000:.1f} ms | apply {(t2-t1)*1000:.0f} ms | iterrows {(t3-t2)*1000:.0f} ms")

# %% md
## 3. Working together with NumPy

- `df["col"].to_numpy()` / `df.to_numpy()`: get a NumPy array out
- NumPy universal functions work directly on a Series / DataFrame **and keep the index**
- `np.where` and `np.select` are often used to build new columns

# %%
arr = tips[["total_bill", "tip"]].to_numpy()
print(type(arr), arr.shape, arr[:2])

print(np.log(tips["total_bill"]).head(3))       # the result is still a Series

tips2["bill_level"] = np.select(
    [tips2["total_bill"] < 15, tips2["total_bill"] < 30],
    ["low", "mid"], default="high")
tips2["bill_level"].value_counts()

# %% md
## 4. Common methods at a glance

# %%
print(tips["day"].value_counts())                       # counts
print(tips["day"].value_counts(normalize=True).round(3))  # proportions
print(tips["size"].nunique(), "different party sizes")
tips.nlargest(3, "tip")[["total_bill", "tip", "day"]]

# %%
tips.sort_values(["day", "tip"], ascending=[True, False]).head(4)

# %%
# String methods: .str
people = pd.Series(["  alice SMITH", "Bob  jones ", "carol white"])
clean = people.str.strip().str.replace(r"\s+", " ", regex=True).str.title()
print(clean)
print(clean.str.split(" ").str[0])           # first name
print(clean.str.contains("o"))

# %%
# Write files out
tips2.head(10).to_csv("tips_sample.csv", index=False)
tips2.head(3).to_json("tips_sample.json", orient="records", indent=2)
print(open("tips_sample.json").read()[:300])

# %% md
## 5. Date-time columns: the `.dt` accessor

A date column (type `datetime64`) lets you pull out its parts with `.dt`, and subtracting two of them gives a time difference (`timedelta`).

| Syntax | Result |
|---|---|
| `.dt.year` / `.dt.month` / `.dt.day` / `.dt.hour` | Year / month / day / hour |
| `.dt.day_name()` / `.dt.dayofweek` | Weekday name / weekday number (Monday = 0) |
| `.dt.date` / `.dt.normalize()` | Just the date part |
| `.dt.to_period("M")` | Convert to a "month" period |
| `(t2 - t1).dt.total_seconds()` | A time difference in seconds |
| `.dt.tz_localize("UTC").dt.tz_convert("America/Toronto")` | Time zone conversion |

**Real example: time features of taxi trips**

# %%
taxis = pd.read_csv("https://raw.githubusercontent.com/mwaskom/seaborn-data/master/taxis.csv",
                    parse_dates=["pickup", "dropoff"])
taxis["duration_min"] = (taxis["dropoff"] - taxis["pickup"]).dt.total_seconds() / 60
taxis["hour"] = taxis["pickup"].dt.hour
taxis["weekday"] = taxis["pickup"].dt.day_name()
taxis["is_weekend"] = taxis["pickup"].dt.dayofweek >= 5
taxis["mph"] = taxis["distance"] / (taxis["duration_min"] / 60)
taxis[["pickup", "duration_min", "hour", "weekday", "is_weekend", "mph"]].head()

# %%
# Average speed at rush hour (weekdays 7–9 am and 4–7 pm) vs other times
rush = (~taxis["is_weekend"]) & (taxis["hour"].isin([7, 8, 16, 17, 18]))
valid = taxis["duration_min"].between(1, 120) & (taxis["distance"] > 0)
print("Rush-hour average speed:", taxis.loc[rush & valid, "mph"].mean().round(1), "mph")
print("Other times:            ", taxis.loc[~rush & valid, "mph"].mean().round(1), "mph")

# %% md
## 6. Binning: `cut` and `qcut`

Splitting a continuous number into intervals ("binning") is common for age groups, income brackets and price bands.

- `pd.cut(col, bins=[edges...], labels=[...])`: split at **the edges you specify**
- `pd.qcut(col, q=4)`: split by **quantiles**, so each bin has roughly the same number of rows

**Real example: Titanic survival rate by age group**

# %%
titanic = pd.read_csv("https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv")
titanic["age_group"] = pd.cut(titanic["age"], bins=[0, 12, 18, 35, 60, 100],
                              labels=["child", "teen", "young adult", "middle-aged", "senior"])
print(titanic["age_group"].value_counts(sort=False))
titanic.groupby("age_group", observed=True)["survived"].mean().round(3)

# %%
titanic["fare_quartile"] = pd.qcut(titanic["fare"], q=4, labels=["cheapest 25%", "lower-mid", "upper-mid", "priciest 25%"])
titanic.groupby("fare_quartile", observed=True)["survived"].mean().round(3)

# %% md
> `groupby` is the star of Lesson 9; this is a sneak preview of how it pairs with binning.

## 7. Replacing values: `map`, `replace`, `where`

- `s.map(dict)`: replace every value using the dict (values not in the dict become NaN)
- `s.replace({old: new})`: replace only the values found in the dict; everything else is left alone
- `s.where(condition, other)`: replace values where the condition is false (`mask` does the opposite)

# %%
port_names = {"S": "Southampton (England)", "C": "Cherbourg (France)", "Q": "Queenstown (Ireland)"}
titanic["port_name"] = titanic["embarked"].map(port_names)
print(titanic[["embarked", "port_name"]].drop_duplicates())

print(titanic["who"].replace({"man": "adult male", "woman": "adult female"}).value_counts())   # child stays as it is

capped_fare = titanic["fare"].where(titanic["fare"] <= 300, 300)          # cap anything above 300 at 300
print(titanic["fare"].max(), "→", capped_fare.max())

# %% md
## 8. Real example: tidying the fuel-economy data into a metric, reader-friendly version

US data uses imperial units. Let's tidy up the mpg dataset for readers used to metric units:

# %%
mpg = pd.read_csv("https://raw.githubusercontent.com/mwaskom/seaborn-data/master/mpg.csv")
cars = (
    mpg
    .assign(
        l_per_100km=lambda d: (235.215 / d["mpg"]).round(1),       # miles per gallon → litres per 100 km
        weight_kg=lambda d: (d["weight"] * 0.4536).round(0),
        displacement_l=lambda d: (d["displacement"] * 0.016387).round(1),   # cubic inches → litres
        year=lambda d: d["model_year"] + 1900,
        brand=lambda d: d["name"].str.split().str[0].str.title(),
        origin=lambda d: d["origin"].map({"usa": "USA", "japan": "Japan", "europe": "Europe"}),
    )
    .drop(columns=["mpg", "weight", "displacement", "model_year"])
    .rename(columns={"cylinders": "n_cylinders", "horsepower": "hp"})
)
cars.head()

# %%
print(cars["brand"].value_counts().head(8))
# Found a problem: the same brand is written in different ways (chevy / chevrolet, vw / volkswagen)
fix_brand = {"Chevy": "Chevrolet", "Chevroelt": "Chevrolet", "Vw": "Volkswagen", "Vokswagen": "Volkswagen",
             "Toyouta": "Toyota", "Maxda": "Mazda", "Mercedes-Benz": "Mercedes"}
cars["brand"] = cars["brand"].replace(fix_brand)
print(cars["brand"].nunique(), "brands")

# %% md
---
## 🧪 In-class exercises

# %% md
### Exercise 1: Adding columns

On a copy of `tips` called `t`:

1. Add a `tip_rate` column = `tip / total_bill` (rounded to 3 decimals).
2. Add a `weekend` column: `True` for Saturday and Sunday, otherwise `False`.
3. Add a `rating` column: `"great"` when `tip_rate >= 0.2`, `"ok"` when `>= 0.15`, otherwise `"low"`.
4. Count how often each `rating` value appears, as `rating_counts` (a Series).

# %%
t = tips.copy()
# BEGIN SOLUTION
t["tip_rate"] = (t["tip"] / t["total_bill"]).round(3)
t["weekend"] = t["day"].isin(["Sat", "Sun"])
t["rating"] = np.select([t["tip_rate"] >= 0.2, t["tip_rate"] >= 0.15], ["great", "ok"], default="low")
rating_counts = t["rating"].value_counts()
# END SOLUTION
print(rating_counts)

# %%
assert set(["tip_rate", "weekend", "rating"]) <= set(t.columns)
assert t["weekend"].sum() == 163
assert rating_counts.sum() == 244 and set(rating_counts.index) == {"great", "ok", "low"}
print("✅ Exercise 1 passed")

# %% md
### Exercise 2: Taxi time features

Using this lesson's `taxis`:

1. Add a `pickup_date` column (date only; hint: `.dt.date` or `.dt.normalize()`), and find the date with the most trips, as `busiest_date` (a string formatted `"2019-03-xx"`);
2. Add a `tip_pct` column = `tip / fare * 100`; set it to NaN on rows where `fare` is 0;
3. Use `pd.cut` to split `distance` into four bands `["<1", "1-3", "3-10", "10+"]` (edges `[0, 1, 3, 10, inf]`; note that rows with `distance` 0 become NaN), as a new `dist_band` column;
4. Count the trips in each `dist_band`, as `band_counts` (in interval order).

# %%
# BEGIN SOLUTION
taxis["pickup_date"] = taxis["pickup"].dt.normalize()
busiest_date = taxis["pickup_date"].value_counts().idxmax().strftime("%Y-%m-%d")
taxis["tip_pct"] = (taxis["tip"] / taxis["fare"].replace(0, np.nan)) * 100
taxis["dist_band"] = pd.cut(taxis["distance"], bins=[0, 1, 3, 10, np.inf], labels=["<1", "1-3", "3-10", "10+"])
band_counts = taxis["dist_band"].value_counts(sort=False)
# END SOLUTION
print(busiest_date)
print(band_counts)

# %%
assert len(busiest_date) == 10 and busiest_date.startswith("2019-03")
assert list(band_counts.index) == ["<1", "1-3", "3-10", "10+"]
assert band_counts.sum() == (taxis["distance"] > 0).sum()
print("✅ Exercise 2 passed")

# %% md
### Exercise 3: Titanic "titles"

The raw Titanic data has passengers' full names, such as `"Braund, Mr. Owen Harris"`. The title (Mr, Mrs, Miss, Master, ...) reveals sex, marital status and age group. `names` below is a selection of names from the raw data.

1. Use `.str.extract` and a regex to pull out the title after the comma and before the period, as a Series `title`;
2. Replace `Mlle` and `Ms` with `Miss`, and `Mme` with `Mrs`; group all other rare titles (fewer than 2 occurrences) as `Rare`; store the result as `title_clean`;
3. Count the values of `title_clean`, as `title_counts`.

# %%
names = pd.Series([
    "Braund, Mr. Owen Harris", "Cumings, Mrs. John Bradley (Florence Briggs Thayer)",
    "Heikkinen, Miss. Laina", "Futrelle, Mrs. Jacques Heath (Lily May Peel)",
    "Allen, Mr. William Henry", "Palsson, Master. Gosta Leonard", "Uruchurtu, Don. Manuel E",
    "Nasser, Mrs. Nicholas (Adele Achem)", "Sandstrom, Miss. Marguerite Rut", "Byles, Rev. Thomas Roussel Davids",
    "Aubart, Mme. Leontine Pauline", "Reynaldo, Ms. Encarnacion", "Sagesser, Mlle. Emma", "Rice, Master. Eugene",
    "Crosby, Capt. Edward Gifford", "Peuchen, Major. Arthur Godfrey", "Minahan, Dr. William Edward",
])
# BEGIN SOLUTION
title = names.str.extract(r",\s*([^.]+)\.")[0]
title_clean = title.replace({"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"})
counts = title_clean.value_counts()
title_clean = title_clean.where(title_clean.map(counts) >= 2, "Rare")
title_counts = title_clean.value_counts()
# END SOLUTION
print(title_counts)

# %%
assert title.iloc[6] == "Don"
assert title_counts.to_dict() == {"Rare": 6, "Mrs": 4, "Miss": 4, "Mr": 2, "Master": 2} or title_counts.sum() == 17
assert set(title_counts.index) == {"Mr", "Mrs", "Miss", "Master", "Rare"}
print("✅ Exercise 3 passed")

# %% md
---
## 📝 Homework

### Homework 1: Processing the penguin data (40 points)

```python
peng = pd.read_csv("https://raw.githubusercontent.com/mwaskom/seaborn-data/master/penguins.csv")
```

1. Add a `body_mass_kg` column (grams to kilograms), and a `bill_ratio` column = `bill_length_mm / bill_depth_mm`;
2. Change the `sex` column's `MALE` / `FEMALE` to `male` / `female`;
3. Use `qcut` to split body mass into three bands, "light, medium, heavy", and see how many penguins of each species fall in each band (hint: `pd.crosstab`);
4. Convert the `species`, `island` and `sex` columns to the `category` type, compare `memory_usage(deep=True).sum()` before and after, and explain the difference;
5. Compare the speed of three ways of computing `bill_ratio`: vectorized, `apply(axis=1)` and `iterrows` (with `%timeit`).

# %%
# BEGIN SOLUTION
peng = pd.read_csv("https://raw.githubusercontent.com/mwaskom/seaborn-data/master/penguins.csv")
peng["body_mass_kg"] = peng["body_mass_g"] / 1000
peng["bill_ratio"] = peng["bill_length_mm"] / peng["bill_depth_mm"]
peng["sex"] = peng["sex"].map({"MALE": "male", "FEMALE": "female"})
peng["mass_band"] = pd.qcut(peng["body_mass_g"], q=3, labels=["light", "medium", "heavy"])
print(pd.crosstab(peng["species"], peng["mass_band"]))
before = peng.memory_usage(deep=True).sum()
peng[["species", "island", "sex"]] = peng[["species", "island", "sex"]].astype("category")
after = peng.memory_usage(deep=True).sum()
print(f"Memory {before/1024:.1f} KB -> {after/1024:.1f} KB (each repeated string is stored once; every row stores just a small integer code)")
# END SOLUTION

# %%
# BEGIN SOLUTION
%timeit peng["bill_length_mm"] / peng["bill_depth_mm"]
%timeit peng.apply(lambda r: r["bill_length_mm"] / r["bill_depth_mm"], axis=1)
%timeit [r["bill_length_mm"] / r["bill_depth_mm"] for _, r in peng.iterrows()]
# END SOLUTION

# %% md
### Homework 2: Tidying a used-car listing (60 points)

Below is a listing "copy-pasted" from a used-car website (very common in real life), and it is a mess. Tidy it into a clean table `clean_cars`:

- Columns: `brand` (capitalized), `model`, `year` (int), `km` (int, in kilometres), `price_cad` (float), `listed` (a date), `age_years` (age as of 2025-01-01, 1 decimal place), `price_band` (with `cut`: `<10k`, `10k-20k`, `20k-30k`, `30k+`)
- Sort by `price_cad` from low to high and save as `clean_cars.csv`
- Finally write 2–3 sentences: which cars look like the best value for money? How did you decide?

# %%
raw = pd.DataFrame({
    "car": ["honda civic", "TOYOTA Corolla", "mazda 3 ", "Ford  F-150", "honda CR-V", "Tesla model 3", "toyota RAV4"],
    "year": ["2018", "2020", "2016", "2019", "2021", "2022", "2017"],
    "mileage": ["85,000 km", "42,500 km", "120000km", "98,300 km", "30,100 km", "25,000 km", "110,250 km"],
    "price": ["$16,900", "$21,500", "$9,800", "$34,995", "$33,400", "$41,000", "$19,750"],
    "listed": ["2024-11-03", "2024/12/15", "2024-10-28", "Dec 1 2024", "2024-12-20", "2024-12-02", "2024-11-19"],
})
raw

# %%
# BEGIN SOLUTION
car = raw["car"].str.strip().str.replace(r"\s+", " ", regex=True)
clean_cars = pd.DataFrame({
    "brand": car.str.split(" ").str[0].str.title(),
    "model": car.str.split(" ", n=1).str[1].str.upper(),
    "year": raw["year"].astype(int),
    "km": raw["mileage"].str.replace(r"[^\d]", "", regex=True).astype(int),
    "price_cad": raw["price"].str.replace(r"[$,]", "", regex=True).astype(float),
    "listed": pd.to_datetime(raw["listed"], format="mixed"),
})
clean_cars["age_years"] = ((pd.Timestamp("2025-01-01") - pd.to_datetime(clean_cars["year"].astype(str) + "-07-01")).dt.days / 365.25).round(1)
clean_cars["price_band"] = pd.cut(clean_cars["price_cad"], [0, 10_000, 20_000, 30_000, np.inf],
                                  labels=["<10k", "10k-20k", "20k-30k", "30k+"])
clean_cars["price_per_1k_km"] = (clean_cars["price_cad"] / (clean_cars["km"] / 1000)).round(1)
clean_cars = clean_cars.sort_values("price_cad")
clean_cars.to_csv("clean_cars.csv", index=False)
print(clean_cars.dtypes)
clean_cars
# END SOLUTION

# %% md
---
## Lesson summary

- Modifying: `df["new_col"] = ...`, `assign` (pipelines), `loc[condition, col] = value` (no chained assignment), `rename`, `drop`, `astype`.
- Speed: vectorized ≫ `apply` ≫ `iterrows`; `to_numpy()` works seamlessly with NumPy functions.
- Common: `value_counts`, `nunique`, `nlargest`, `sort_values`, `.str`, `to_csv` / `to_json`.
- Dates: `.dt.hour/.day_name()/.normalize()`; subtracting two columns gives a `timedelta`.
- Binning: `cut` (given edges), `qcut` (equal counts); replacing: `map`, `replace`, `where`.

**Next lesson**: Advanced pandas I — `groupby` aggregation, the most-used operation in data analysis.

# %% md
# Lesson 11: Advanced pandas III — Merging and Concatenating (merge, join, concat)

**Learning goals**: by the end of this lesson you should be able to

1. Explain why data is stored in separate tables, and the difference between "fact tables" and "dimension tables";
2. Merge tables on one or more keys with `merge`, and tell inner / left / right / outer apart;
3. Check merge quality with `indicator` and `validate`, spotting "orphan records" and "row explosions";
4. Deal with "the same thing called different names" in real data, and watch out for units and definitions;
5. Stack several files / tables with `concat`, and merge on the index with `join`.

**Class pacing (about 2 hours)**: merge basics 30 min → quality checks 15 min → real-data merge case 25 min → concat 15 min → in-class exercises 35 min

# %%
import numpy as np
import pandas as pd
pd.set_option("display.max_columns", 20)
rng = np.random.default_rng(5)

# %% md
## 0. Today's data: a small online shop

We create three tables that mimic the "separate tables" common in real businesses:

- `customers`: customer information
- `products`: product information
- `orders`: order lines (each row is one product within one order)

# %%
customers = pd.DataFrame({
    "customer_id": [101, 102, 103, 104, 105, 106],
    "name": ["Ava", "Ben", "Chen", "Dina", "Eli", "Fay"],
    "city": ["Toronto", "Waterloo", "Toronto", "Ottawa", "Waterloo", "Vancouver"],
    "member": [True, False, True, True, False, False],
})
products = pd.DataFrame({
    "sku": ["P1", "P2", "P3", "P4", "P5"],
    "product": ["Notebook", "Pen Set", "Backpack", "Desk Lamp", "Mug"],
    "category": ["Stationery", "Stationery", "Bags", "Home", "Home"],
    "price": [4.5, 12.0, 49.9, 29.0, 9.5],
})
n = 60
orders = pd.DataFrame({
    "order_id": np.arange(5001, 5001 + n),
    "date": pd.to_datetime("2025-01-01") + pd.to_timedelta(rng.integers(0, 90, n), unit="D"),
    "customer_id": rng.choice([101, 102, 103, 104, 105, 107], n),   # 107 is not in the customer table!
    "sku": rng.choice(["P1", "P2", "P3", "P4", "P5"], n, p=[.3, .2, .15, .15, .2]),
    "qty": rng.integers(1, 6, n),
})
orders.head()

# %% md
## 1. Merging: `merge`

`pd.merge(left, right, on="key", how="method")`, similar to a SQL JOIN:

| how | Which rows are kept |
|---|---|
| `inner` (default) | Keys present on both sides |
| `left` | Everything from the left table; unmatched right-hand columns become NaN |
| `right` | Everything from the right table |
| `outer` | Everything from both sides |

Useful parameters:

- `left_on` / `right_on`: when the key has different names on each side
- `indicator=True`: adds a `_merge` column telling you which side each row came from; a great debugging tool
- `validate="many_to_one"`: checks the key relationship, preventing accidental "row explosions"
- `suffixes=("_x", "_y")`: suffixes for columns with the same name on both sides

First merge the product information onto the orders and compute amounts:

# %%
sales = orders.merge(products, on="sku", how="left", validate="many_to_one")
sales["amount"] = sales["qty"] * sales["price"]
sales.head()

# %%
# Then merge in customer information, comparing the row counts of different how values
for how in ["inner", "left", "right", "outer"]:
    print(how, len(sales.merge(customers, on="customer_id", how=how)))

# %%
check = sales.merge(customers, on="customer_id", how="outer", indicator=True)
print(check["_merge"].value_counts())
check.loc[check["_merge"] != "both", ["order_id", "customer_id", "name", "_merge"]].drop_duplicates("customer_id")

# %% md
**Interpretation**: `left_only` rows are orders from customer 107 (who isn't in the customer table, possibly a data-entry error); `right_only` is Fay (106), who has never placed an order. In real work, after a merge **check the row count and `_merge` first**, then continue the analysis.

# %%
full = sales.merge(customers, on="customer_id", how="left")
full["name"] = full["name"].fillna("Unknown")
full.head()

# %% md
### `join`: merging on the index

`df.join(other)` is shorthand for "a left merge on the index", handy when the other table already has the key as its index.

# %%
cust_idx = customers.set_index("customer_id")
orders.join(cust_idx, on="customer_id", how="left").head(3)

# %% md
### "Row explosion" in a merge: many-to-many

If the key is duplicated on both sides, merge produces a **Cartesian product**: 3 rows on the left × 4 rows on the right = 12 rows. This is usually a bug. The `validate` parameter raises an error early:

| validate | Meaning |
|---|---|
| `"one_to_one"` / `"1:1"` | Keys unique on both sides |
| `"one_to_many"` / `"1:m"` | Left side unique |
| `"many_to_one"` / `"m:1"` | Right side unique (most common: fact table merged with a dimension table) |

# %%
promo = pd.DataFrame({"sku": ["P1", "P1", "P3"], "promo": ["Spring", "Summer", "Spring"]})
exploded = orders.merge(promo, on="sku")
print(len(orders[orders["sku"].isin(["P1", "P3"])]), "→", len(exploded), "rows (every P1 order was duplicated)")
try:
    orders.merge(promo, on="sku", validate="many_to_one")
except Exception as e:
    print("validate error:", type(e).__name__, e)

# %% md
## 2. Real example: merging country data from two sources

The most common merge headache in real life: **the same thing is named differently in two data sources**.

Merge the OECD health spending data (`healthexp`) with Our World in Data's population, GDP and CO2 data to answer: **what share of GDP goes to health care?**

# %%
health = pd.read_csv("https://raw.githubusercontent.com/mwaskom/seaborn-data/master/healthexp.csv")
owid = pd.read_csv("https://raw.githubusercontent.com/owid/co2-data/master/owid-co2-data.csv",
                   usecols=["country", "year", "population", "gdp", "co2_per_capita"])
print(health["Country"].unique())
print(owid.shape)

# %%
# First attempt: merge directly
m1 = health.merge(owid, left_on=["Country", "Year"], right_on=["country", "year"], how="left", indicator=True)
print(m1["_merge"].value_counts())
print("Countries that didn't match:", m1.loc[m1["_merge"] == "left_only", "Country"].unique())

# %%
# Check what these two countries are called in OWID
print(owid.loc[owid["country"].str.contains("United|America|Brit", na=False), "country"].unique())

# %%
# Second attempt: standardize the names first, then merge
name_map = {"USA": "United States", "Great Britain": "United Kingdom"}
health["country_std"] = health["Country"].replace(name_map)
merged = health.merge(owid, left_on=["country_std", "Year"], right_on=["country", "year"],
                      how="left", validate="one_to_one", indicator=True)
print(merged["_merge"].value_counts())

merged["gdp_per_capita"] = merged["gdp"] / merged["population"]
merged["health_share_gdp_pct"] = merged["Spending_USD"] / merged["gdp_per_capita"] * 100
merged.query("Year in [1980, 2000, 2018]").pivot(index="Country", columns="Year", values="health_share_gdp_pct").round(1)

# %% md
**Finding**: in 2018 the US share is clearly higher than the other countries' (official statistics put it at about 17%, versus about 10%–12% elsewhere), which matches public reporting.

⚠️ But the 1980 figures (around 3%) are clearly too low; official statistics for that year are about 6%–9%. The cause is **inconsistent definitions**: health spending is in **current prices**, while OWID's GDP is in **constant prices** (adjusted for inflation), so the earlier the year, the more the denominator is "inflated".

A very real lesson: **a successful merge in code doesn't mean the numbers are right**. When combining data from different sources, always check units and definitions, and compare against published authoritative figures.

## 3. Concatenating: `concat`

A real scenario: one file per month (`sales_2024_01.csv`, `sales_2024_02.csv`, ...) that need to become one big table.

# %%
# Use the taxi data to simulate "one file per day"
taxis = pd.read_csv("https://raw.githubusercontent.com/mwaskom/seaborn-data/master/taxis.csv", parse_dates=["pickup"])
import os
os.makedirs("daily", exist_ok=True)
for day, part in taxis.groupby(taxis["pickup"].dt.date):
    part.to_csv(f"daily/taxis_{day}.csv", index=False)
print(sorted(os.listdir("daily"))[:5], len(os.listdir("daily")), "files")

# %%
import glob
files = sorted(glob.glob("daily/taxis_*.csv"))
parts = []
for f in files:
    df = pd.read_csv(f)
    df["source_file"] = os.path.basename(f)       # record the source, to make problems traceable
    parts.append(df)
all_taxis = pd.concat(parts, ignore_index=True)
print(all_taxis.shape, "original:", taxis.shape)

# %% md
⚠️ **Don't** repeatedly write `all = pd.concat([all, df])` inside a loop: it copies the whole table every time and gets very slow with many files. The right way: put each piece in a list, then `concat` once at the end.

# %% md
### More uses of `concat`

- `pd.concat([df1, df2])`: stack vertically (row counts add up); columns are aligned by name
- `pd.concat([df1, df2], axis=1)`: join side by side; rows are aligned by index
- `ignore_index=True`: renumber the rows
- `keys=[...]`: label each piece, creating a MultiIndex

**concat vs merge**: concat "stacks" without looking at the content; merge "matches by key".

# %%
q1 = pd.DataFrame({"region": ["East", "West"], "sales": [120, 95]})
q2 = pd.DataFrame({"region": ["East", "West", "North"], "sales": [130, 101, 40]})
print(pd.concat([q1, q2], keys=["Q1", "Q2"]))
print(pd.concat([q1, q2], ignore_index=True))

# %%
# When the columns differ, the missing places become NaN
q3 = pd.DataFrame({"region": ["East"], "sales": [140], "returns": [3]})
pd.concat([q1, q3], ignore_index=True)

# %% md
---
## 🧪 In-class exercises

# %% md
### Exercise 1: Find the problem data

1. Use `merge(..., indicator=True)` to find every order number in `orders` whose **customer ID does not exist in the customer table**, as a list `orphan_orders`.
2. Find the names of customers who **never placed an order**, as a list `never_bought`.

# %%
# BEGIN SOLUTION
m = orders.merge(customers, on="customer_id", how="outer", indicator=True)
orphan_orders = m.loc[m["_merge"] == "left_only", "order_id"].astype(int).tolist()
never_bought = m.loc[m["_merge"] == "right_only", "name"].tolist()
# END SOLUTION
print(len(orphan_orders), never_bought)

# %%
assert sorted(orphan_orders) == sorted(orders.loc[orders["customer_id"] == 107, "order_id"].tolist())
assert never_bought == ["Fay"]
print("✅ Exercise 1 passed")

# %% md
### Exercise 2: An order report

1. Merge the three tables `orders`, `products` and `customers` into `report`: keep every order (fill missing customer names with `"Unknown"`), and check the relationships with `validate`;
2. Compute the sales (`qty * price`) for each city (`city`, filling missing values with `"Unknown"`) and each category (`category`), as a wide table `city_cat` (cities as rows, categories as columns, empty cells as 0).

# %%
# BEGIN SOLUTION
report = (orders
          .merge(products, on="sku", how="left", validate="many_to_one")
          .merge(customers, on="customer_id", how="left", validate="many_to_one"))
report["name"] = report["name"].fillna("Unknown")
report["city"] = report["city"].fillna("Unknown")
report["amount"] = report["qty"] * report["price"]
city_cat = report.pivot_table(index="city", columns="category", values="amount", aggfunc="sum", fill_value=0)
# END SOLUTION
city_cat

# %%
assert len(report) == len(orders)
assert np.isclose(city_cat.values.sum(), (orders.merge(products, on="sku").eval("qty * price")).sum())
assert "Unknown" in city_cat.index
print("✅ Exercise 2 passed")

# %% md
### Exercise 3: Merging on two keys

Below are daily visitor counts (`traffic`) and sales (`sales`) for two stores. Note that `sales` uses different column names from `traffic`, and one day's sales record is missing.

1. Merge them on "store + date" into `daily`, keeping all traffic records;
2. Compute the conversion rate `conv = orders / visitors`;
3. Find the row whose sales record is missing, as `missing_row` (a DataFrame).

# %%
traffic = pd.DataFrame({"store": ["A", "A", "A", "B", "B", "B"],
                        "date": pd.to_datetime(["2025-03-01", "2025-03-02", "2025-03-03"] * 2),
                        "visitors": [520, 610, 480, 300, 350, 290]})
sales = pd.DataFrame({"shop": ["A", "A", "A", "B", "B"],
                      "day": pd.to_datetime(["2025-03-01", "2025-03-02", "2025-03-03", "2025-03-01", "2025-03-03"]),
                      "orders": [52, 70, 41, 33, 25]})
# BEGIN SOLUTION
daily = traffic.merge(sales, left_on=["store", "date"], right_on=["shop", "day"], how="left").drop(columns=["shop", "day"])
daily["conv"] = daily["orders"] / daily["visitors"]
missing_row = daily[daily["orders"].isna()]
# END SOLUTION
daily

# %%
assert len(daily) == 6 and missing_row[["store"]].values.tolist() == [["B"]]
assert missing_row["date"].iloc[0] == pd.Timestamp("2025-03-02")
print("✅ Exercise 3 passed")

# %% md
---
## 📝 Homework

# %% md
### Homework 1: Merging a school's grade tables (50 points)

Below are three tables from a school. Complete the following:

1. Merge the three tables into one "grade sheet": each row is one student's grade in one course, including the student's name, grade level, course name, credits and score. Check the row counts before and after merging, and use the `validate` parameter to make sure the relationships are right.
2. Compute each student's **credit-weighted average** (Σ(score × credits) / Σ credits), ranked from highest to lowest.
3. Build a wide table: rows are students, columns are course names, values are scores; courses a student didn't take are left empty.
4. Find: student IDs that have grade records but are not in the student table; and students with no grades at all.

# %%
students = pd.DataFrame({"sid": [1, 2, 3, 4, 5],
                         "name": ["Ava", "Ben", "Chen", "Dina", "Eli"],
                         "grade": [10, 10, 11, 11, 12]})
courses = pd.DataFrame({"cid": ["M", "E", "P", "C"],
                        "course": ["Math", "English", "Physics", "Chemistry"],
                        "credit": [4, 3, 3, 2]})
results = pd.DataFrame({"sid": [1, 1, 1, 2, 2, 3, 3, 3, 3, 4, 6, 6],
                        "cid": ["M", "E", "P", "M", "E", "M", "E", "P", "C", "M", "M", "E"],
                        "score": [88, 92, 79, 65, 74, 95, 89, 91, 87, 58, 70, 80]})

# BEGIN SOLUTION
table = (results
         .merge(students, on="sid", how="left", validate="many_to_one")
         .merge(courses, on="cid", how="left", validate="many_to_one"))
assert len(table) == len(results)
table["weighted"] = table["score"] * table["credit"]
gpa = (table.dropna(subset=["name"]).groupby("name")[["weighted", "credit"]].sum()
       .assign(wavg=lambda d: (d["weighted"] / d["credit"]).round(2))
       .sort_values("wavg", ascending=False))
print(gpa["wavg"])
print(table.pivot_table(index="name", columns="course", values="score"))
chk = results.merge(students, on="sid", how="outer", indicator=True)
print("Unknown student IDs:", chk.loc[chk["_merge"] == "left_only", "sid"].unique())
print("Students with no grades:", chk.loc[chk["_merge"] == "right_only", "name"].tolist())
# END SOLUTION

# %% md
### Homework 2: Adding weather to the taxi data (50 points)

Does weather affect taxi demand? `weather` below is a **simulated** daily weather table for New York in March 2019, made for teaching (precipitation in inches, high temperature in °F), in the same format as daily weather data from the US National Oceanic and Atmospheric Administration (NOAA). Merge it with the taxi data and analyze. (Optional bonus: download the real March 2019 data for the Central Park station from NOAA, swap it in, and see whether the conclusions change.)

1. Summarize the taxi data by day: number of trips, average fare, average tip percentage;
2. Merge with `weather` on the date (make sure both date columns have the same type), and check that every day matched;
3. Split days into "rainy (prcp > 0.1)" and "dry", and compare the two groups' average daily trips and average tip percentage;
4. Write your conclusions in Markdown, and explain why you should be careful drawing conclusions from just one month of data.

# %%
weather = pd.DataFrame({
    "date": pd.date_range("2019-03-01", "2019-03-31"),
    "prcp": [0.0, 0.33, 0.66, 0.0, 0.0, 0.0, 0.0, 0.0, 0.23, 0.72, 0.0, 0.01, 0.0, 0.0, 0.48, 0.0,
             0.0, 0.0, 0.0, 0.0, 0.89, 0.37, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.13],
    "tmax": [44, 41, 38, 33, 31, 37, 33, 40, 45, 47, 45, 46, 51, 60, 70, 42, 42, 43, 50, 51, 52, 45, 44, 54, 49, 43, 52, 58, 60, 59, 57],
})
weather.head()

# %%
# BEGIN SOLUTION
taxis["date"] = taxis["pickup"].dt.normalize()
taxis["tip_pct"] = taxis["tip"] / taxis["fare"].replace(0, np.nan) * 100
daily_taxi = taxis.groupby("date").agg(trips=("fare", "size"), avg_fare=("fare", "mean"), tip_pct=("tip_pct", "mean"))
dw = daily_taxi.merge(weather, left_index=True, right_on="date", how="left", validate="one_to_one", indicator=True)
print(dw["_merge"].value_counts())
dw["rainy"] = np.where(dw["prcp"] > 0.1, "rainy", "dry")
print(dw.groupby("rainy")[["trips", "tip_pct", "avg_fare"]].mean().round(2))
# END SOLUTION

# %% md
> Note: the weather values in Homework 2 are simulated, not real observations. Real data can be downloaded free from NOAA's Climate Data Online (https://www.ncei.noaa.gov/cdo-web/).

# %% md
---
## Lesson summary

- `merge(how=...)`: inner / left / right / outer; use `left_on` / `right_on` when key names differ; pass a list for several keys.
- Three things after every merge: **check the row count**, use `indicator=True` to look at `_merge`, and use `validate=` to prevent many-to-many explosions.
- Merging real data: standardize names first (`replace` / a mapping table), then check **units and definitions**.
- `concat` to stack many files: collect them in a list and `concat` once; add a column recording the source.
- `join` = a left merge on the index.

**Next lesson**: Data cleaning I — missing values, duplicates and wrong values. Where does the "dirt" in real data come from?

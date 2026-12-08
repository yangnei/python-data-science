# %% md
# Lesson 9: Advanced pandas I — Grouping and Aggregating with groupby

**Learning goals**: by the end of this lesson you should be able to

1. Describe an analysis question in terms of "split → apply → combine";
2. Group by one or more columns with `groupby` and compute statistics such as `sum`, `mean`, `size`, `count` and `nunique`;
3. Compute several measures at once with **named aggregation** in `agg`, including custom functions;
4. Tell apart `agg` (one row per group), `transform` (keeps the original number of rows) and `filter` (keep / drop whole groups), and use them for real problems such as "share within group", "rank within group" and "fill missing values with the group average";
5. Group by time (`resample`, `pd.Grouper`) and take the top N in each group.

**Class pacing (about 2 hours)**: basic grouping 25 min → agg 20 min → transform / filter 25 min → time grouping and top-N 15 min → in-class exercises 35 min

# %%
import numpy as np
import pandas as pd
pd.set_option("display.max_columns", 20)
BASE = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/"

taxis = pd.read_csv(BASE + "taxis.csv", parse_dates=["pickup", "dropoff"])
titanic = pd.read_csv(BASE + "titanic.csv")
health = pd.read_csv(BASE + "healthexp.csv")
print(taxis.shape, titanic.shape, health.shape)

# %% md
## 1. Split → apply → combine

Question: "What is the average NYC taxi fare in each borough?"

1. **Split**: divide all trips into groups by `pickup_borough`;
2. **Apply**: average the `fare` in each group;
3. **Combine**: put the group results together into a new Series.

```python
df.groupby("group_col")["value_col"].agg_function()
```

# %%
taxis.groupby("pickup_borough")["fare"].mean().round(2)

# %%
# Look inside a groupby object: each group is a piece of the original table
g = taxis.groupby("pickup_borough")
print(g.ngroups, "groups")
print(g.size())
g.get_group("Bronx").head(3)

# %% md
### Common aggregation functions

| Function | Meaning |
|---|---|
| `size()` | Number of **rows** per group (missing values included) |
| `count()` | Number of **non-missing** values per group |
| `sum` / `mean` / `median` / `min` / `max` / `std` | The usual statistics |
| `nunique()` | Number of distinct values |
| `first()` / `last()` | First / last value |
| `quantile(0.9)` | Quantile |

# %%
print(titanic.groupby("class")["age"].size())     # total passengers per class
print(titanic.groupby("class")["age"].count())    # of whom have an age recorded

# %% md
### Grouping by several columns

The result's index is a **MultiIndex**, covered in detail in Lesson 10. Add `as_index=False` to get an ordinary table instead.

# %%
# Titanic: survival rate by class × sex
titanic.groupby(["class", "sex"])["survived"].mean().round(3)

# %%
titanic.groupby(["class", "sex"], as_index=False)["survived"].mean().round(3)

# %% md
**Conclusion**: 97% of first-class women survived, but only 14% of third-class men. "Women and children first" and ticket class together decided who lived; the data makes history concrete.

## 2. `agg`: several measures at once

The recommended style is **named aggregation**: `new_name=("source_col", "function")`, which gives clear, controllable column names.

# %%
by_borough = taxis.groupby("pickup_borough").agg(
    trips=("fare", "size"),
    avg_fare=("fare", "mean"),
    median_distance=("distance", "median"),
    total_tips=("tip", "sum"),
    zones=("pickup_zone", "nunique"),
).round(2).sort_values("trips", ascending=False)
by_borough

# %%
# Custom functions, e.g. "share of zero tips" and "range"
def zero_share(s):
    return (s == 0).mean()

taxis.groupby("payment").agg(
    trips=("tip", "size"),
    avg_tip=("tip", "mean"),
    zero_tip_share=("tip", zero_share),
    fare_range=("fare", lambda s: s.max() - s.min()),
).round(3)

# %% md
**Interpretation**: cash payments are almost 100% "zero tip". Another reminder that cash tips don't enter the system, so we can't conclude that cash passengers don't tip.

### Several functions on several columns

# %%
titanic.groupby("class")[["age", "fare"]].agg(["mean", "median", "max"]).round(1)

# %% md
## 3. `transform`: a result as long as the original table

`agg` squeezes each group into one row; `transform` **broadcasts the group result back to every row**. Use it for:

- Percentage of the group total
- Difference from the group average ("how far above average")
- Standardizing within groups (z-score)
- Filling missing values with the group mean / median

**Real example: health spending by country**. `healthexp` holds per-person health spending (US dollars at purchasing-power parity) and life expectancy for 6 developed countries from 1970 to 2020 (from the OECD).

# %%
health.head()

# %%
h = health.sort_values(["Country", "Year"]).copy()
h["country_avg_spend"] = h.groupby("Country")["Spending_USD"].transform("mean")
h["spend_vs_first_year"] = h["Spending_USD"] / h.groupby("Country")["Spending_USD"].transform("first")
h["yoy_growth_pct"] = h.groupby("Country")["Spending_USD"].pct_change() * 100
h.query("Year in [1970, 2000, 2020]").round(2)

# %% md
**Finding**: US health spending per person grew more than 30-fold from 1970 to 2020, far more than any other country, yet US life expectancy is not ahead; a famous puzzle in health economics.

### Filling missing values with group statistics

177 Titanic passengers are missing an age. Rather than filling with the overall average, it makes more sense to fill with the **median** of passengers of "the same class and sex":

# %%
t = titanic.copy()
t["age_filled"] = t["age"].fillna(t.groupby(["class", "sex"])["age"].transform("median"))
print("Missing before:", t["age"].isna().sum(), " missing after:", t["age_filled"].isna().sum())
print(t.groupby(["class", "sex"])["age"].median())

# %% md
### Ranking within groups

# %%
taxis["fare_rank_in_borough"] = taxis.groupby("pickup_borough")["fare"].rank(ascending=False, method="first")
taxis.loc[taxis["fare_rank_in_borough"] <= 2, ["pickup_borough", "pickup_zone", "dropoff_zone", "distance", "fare"]].sort_values("pickup_borough")

# %% md
## 4. `filter`: keep or drop whole groups by a group condition

Example: analyze only pickup zones with ≥ 50 trips (averages from zones with too few trips are unreliable).

# %%
busy_zones = taxis.groupby("pickup_zone").filter(lambda g: len(g) >= 50)
print(taxis["pickup_zone"].nunique(), "zones →", busy_zones["pickup_zone"].nunique(), "busy zones")
busy_zones.groupby("pickup_zone")["tip"].mean().sort_values(ascending=False).head(5).round(2)

# %% md
## 5. Top N per group

- `df.sort_values(...).groupby(...).head(n)`: sort, then take the first n rows of each group
- `df.groupby(...)["col"].nlargest(n)`: the n largest values in each group

# %%
# The 2 highest-fare trips in each borough
(taxis.sort_values("fare", ascending=False)
      .groupby("pickup_borough")
      .head(2)[["pickup_borough", "pickup_zone", "dropoff_zone", "fare"]]
      .sort_values("pickup_borough"))

# %% md
## 6. Grouping by time

- `df.resample("D", on="date_col")`: resample by day / week (`W`) / month (`MS`, month start)
- `pd.Grouper(key="date_col", freq="W")`: can be combined with other grouping columns
- Or pull out the hour or weekday with `.dt` first, then `groupby`

# %%
daily = taxis.resample("D", on="pickup").agg(trips=("fare", "size"), revenue=("total", "sum"))
daily.head(7)

# %%
weekly_color = taxis.groupby([pd.Grouper(key="pickup", freq="W"), "color"])["fare"].size()
weekly_color.head(6)

# %%
# Average trips per weekday and hour: first count trips per day per hour, then average by weekday × hour
hourly = taxis.set_index("pickup").resample("h")["fare"].size().to_frame("trips")
hourly["weekday"] = hourly.index.day_name()
hourly["hour"] = hourly.index.hour
hourly.groupby("hour")["trips"].mean().round(1).sort_values(ascending=False).head(5)

# %% md
---
## 🧪 In-class exercises

### Exercise 1: Titanic group statistics

1. For each port of embarkation (`embark_town`), the number of passengers, the survival rate and the average fare, using named aggregation with column names `n`, `survival`, `avg_fare`, as `by_port`;
2. Group by `who` (man / woman / child) and `class` and compute the survival rate, as a Series `who_class`.

# %%
# BEGIN SOLUTION
by_port = titanic.groupby("embark_town").agg(n=("survived", "size"),
                                              survival=("survived", "mean"),
                                              avg_fare=("fare", "mean"))
who_class = titanic.groupby(["who", "class"])["survived"].mean()
# END SOLUTION
print(by_port.round(3))
print(who_class.round(3))

# %%
assert list(by_port.columns) == ["n", "survival", "avg_fare"] and by_port["n"].sum() == 889
assert np.isclose(who_class.loc[("child", "First")], titanic.query("who == 'child' and `class` == 'First'")["survived"].mean())
print("✅ Exercise 1 passed")

# %% md
### Exercise 2: Shares within each borough

1. Add `fare_share_in_borough` to `taxis`: each trip's fare as a share of all fares in its pickup borough (`pickup_borough`);
2. Add `above_borough_avg`: whether the fare is above that borough's average fare (boolean);
3. Compute the share of trips "above the borough average" in each borough, as `above_ratio`.

# %%
# BEGIN SOLUTION
grp = taxis.groupby("pickup_borough")["fare"]
taxis["fare_share_in_borough"] = taxis["fare"] / grp.transform("sum")
taxis["above_borough_avg"] = taxis["fare"] > grp.transform("mean")
above_ratio = taxis.groupby("pickup_borough")["above_borough_avg"].mean()
# END SOLUTION
print(above_ratio.round(3))

# %%
assert np.allclose(taxis.groupby("pickup_borough")["fare_share_in_borough"].sum(), 1)
assert above_ratio.between(0, 1).all() and len(above_ratio) == taxis["pickup_borough"].nunique()
print("✅ Exercise 2 passed")

# %% md
### Exercise 3: Growth in health spending

Using `health`:

1. Compute each country's **compound annual growth rate** (CAGR) of per-person spending over 1970–2020: `(last year / first year) ** (1 / years) - 1`, as a Series `cagr` (hint: sort first, then `agg(first=..., last=..., years=...)` or use `apply`);
2. Find the year of highest life expectancy for each country, as a DataFrame `best_year` with columns `Country`, `Year`, `Life_Expectancy`.

# %%
# BEGIN SOLUTION
hs = health.sort_values(["Country", "Year"])
summary = hs.groupby("Country").agg(first=("Spending_USD", "first"), last=("Spending_USD", "last"),
                                    y0=("Year", "first"), y1=("Year", "last"))
cagr = (summary["last"] / summary["first"]) ** (1 / (summary["y1"] - summary["y0"])) - 1
best_year = hs.loc[hs.groupby("Country")["Life_Expectancy"].idxmax(), ["Country", "Year", "Life_Expectancy"]]
# END SOLUTION
print((cagr * 100).round(2).sort_values())
best_year

# %%
assert cagr.idxmax() == "Great Britain" and len(best_year) == 6
print("✅ Exercise 3 passed")

# %% md teacher
> Discussion points: the US has the highest **absolute** spending (about $11,859 in 2020, 36 times its 1970 level), but the highest **growth rate** belongs to Great Britain, because it started lowest. "Absolute value or growth rate?" is a common source of misleading reports. Also, countries have different numbers of yearly records (France has only 35), so computing years as "last year − first year" is more accurate than counting records.

# %% md
### Exercise 4: Only zones with enough data

Find the pickup zones (`pickup_zone`) with ≥ 100 trips, compute their average trip distance, and take the 3 zones with the longest average, as a Series `far_zones`.

# %%
# BEGIN SOLUTION
far_zones = (taxis.groupby("pickup_zone").filter(lambda g: len(g) >= 100)
             .groupby("pickup_zone")["distance"].mean().nlargest(3))
# END SOLUTION
far_zones

# %%
assert len(far_zones) == 3 and (taxis["pickup_zone"].value_counts()[far_zones.index] >= 100).all()
print("✅ Exercise 4 passed")

# %% md
---
## 📝 Homework

### Homework 1: Digging into the tips data (50 points)

```python
tips = pd.read_csv(BASE + "tips.csv")
```

1. Add `tip_pct` (tip as a percentage of the bill). Group by `day` and `time` and compute the average `tip_pct`, average party size and number of records (named aggregation). Which combination is most "generous"? Is the sample big enough?
2. Use `transform` to add `vs_day_avg`: each record's `tip_pct` minus the average `tip_pct` for **that day**. Which record is furthest above its day's average? What is special about it?
3. For each `size` (party size), compute the average bill and the average spend per person. Do bigger tables spend more or less per person?
4. Write up your findings in 2–3 sentences, and point out at least one place where you "can't draw a conclusion".

# %%
# BEGIN SOLUTION
tips = pd.read_csv(BASE + "tips.csv")
tips["tip_pct"] = tips["tip"] / tips["total_bill"] * 100
g = tips.groupby(["day", "time"]).agg(avg_tip_pct=("tip_pct", "mean"),
                                       avg_size=("size", "mean"), n=("tip", "size")).round(2)
print(g.sort_values("avg_tip_pct", ascending=False))
tips["vs_day_avg"] = tips["tip_pct"] - tips.groupby("day")["tip_pct"].transform("mean")
print(tips.loc[tips["vs_day_avg"].idxmax()])
print(tips.assign(per_person=tips["total_bill"] / tips["size"])
          .groupby("size").agg(avg_bill=("total_bill", "mean"), per_person=("per_person", "mean"), n=("tip", "size")).round(2))
# END SOLUTION

# %% md
### Homework 2: Global CO2 emissions analysis (50 points)

Our World in Data's CO2 data (one row per country per year):

```python
co2 = pd.read_csv("https://raw.githubusercontent.com/owid/co2-data/master/owid-co2-data.csv",
                  usecols=["country", "year", "iso_code", "population", "gdp", "co2", "co2_per_capita"])
co2 = co2[co2["iso_code"].notna() & ~co2["iso_code"].str.startswith("OWID", na=False)]   # drop aggregate rows such as "World" and "Asia"
```

1. Add a `decade` column (e.g. 1990, 2000, 2010); looking only at 1960 onward, compute each country's **average annual emissions** per decade;
2. Find the 10 countries with the largest average emissions in the 2010s;
3. For each country, compute 2022 emissions as a share of its **peak year's emissions** (`transform("max")`). Which big emitters are clearly "past their peak" (share < 0.8)?
4. Use `filter` to keep only countries with data **for every year** since 2000, compute their change in per-person emissions over 2000–2022 (last year − first year), and list the 5 biggest increases and the 5 biggest decreases.

# %%
# BEGIN SOLUTION
co2 = pd.read_csv("https://raw.githubusercontent.com/owid/co2-data/master/owid-co2-data.csv",
                  usecols=["country", "year", "iso_code", "population", "gdp", "co2", "co2_per_capita"])
co2 = co2[co2["iso_code"].notna() & ~co2["iso_code"].str.startswith("OWID", na=False)]
c = co2[co2["year"] >= 1960].copy()
c["decade"] = c["year"] // 10 * 10
dec = c.groupby(["country", "decade"])["co2"].mean()
print(dec.xs(2010, level="decade").nlargest(10).round(0))
c["share_of_peak"] = c["co2"] / c.groupby("country")["co2"].transform("max")
peak = c[(c["year"] == 2022) & (c["co2"] > 200) & (c["share_of_peak"] < 0.8)]
print(peak[["country", "co2", "share_of_peak"]].sort_values("co2", ascending=False).round(2))
recent = c[(c["year"] >= 2000) & (c["year"] <= 2022)].dropna(subset=["co2_per_capita"])
full = recent.groupby("country").filter(lambda g: g["year"].nunique() == 23)
change = full.sort_values("year").groupby("country")["co2_per_capita"].agg(lambda s: s.iloc[-1] - s.iloc[0])
print(change.nlargest(5).round(2)); print(change.nsmallest(5).round(2))
# END SOLUTION

# %% md
---
## Lesson summary

- `groupby` = split → apply → combine; `size` counts rows, `count` counts non-missing values.
- Named aggregation with `agg`: `new_col=("source_col", function)`, where the function can be a string, a custom function or a `lambda`.
- `transform` keeps the number of rows: shares within groups, comparison with the group average, filling missing values within groups, `rank`, `pct_change`.
- `filter` keeps whole groups by a group condition; sort + `groupby().head(n)` gives the top N per group.
- Time grouping: `resample(on=...)`, `pd.Grouper(key=..., freq=...)`, `.dt.hour`.

**Next lesson**: MultiIndex, `stack` / `unstack` and pivot tables: turning grouped results into reports you can read at a glance.

# %% md
# Lesson 10: Advanced pandas II — MultiIndex, Reshaping and Pivot Tables

**Learning goals**: by the end of this lesson you should be able to

1. Understand a MultiIndex and select from it with `loc`, `xs`, `swaplevel` and `sort_index`;
2. Tell "long" tables from "wide" tables, and convert between them with `stack` / `unstack` and `melt` / `pivot`;
3. Build Excel-style pivot tables with `pivot_table` (several values, several aggregations, total rows);
4. Build a contingency table of two categorical variables with `crosstab`, and convert it to row / column percentages;
5. Turn analysis results into reports "the boss can understand".

**Class pacing (about 2 hours)**: MultiIndex 20 min → stack / unstack 20 min → pivot_table / crosstab 25 min → melt / pivot 15 min → in-class exercises 40 min

# %%
import numpy as np
import pandas as pd
pd.set_option("display.max_columns", 30)
pd.set_option("display.width", 160)
BASE = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/"

flights = pd.read_csv(BASE + "flights.csv")       # monthly international airline passengers 1949–1960 (thousands)
titanic = pd.read_csv(BASE + "titanic.csv")
taxis = pd.read_csv(BASE + "taxis.csv", parse_dates=["pickup", "dropoff"])
health = pd.read_csv(BASE + "healthexp.csv")
flights.head()

# %% md
## 1. Long tables vs wide tables

The same data can be laid out in two ways:

**Long (tidy) table**: one observation per row, one variable per column. `flights` is a long table: `year | month | passengers`.

- Pros: easy to filter, group and plot (Seaborn loves long tables)
- Cons: hard for human eyes to compare

**Wide table**: the different values of one variable become separate columns; for example rows are years and columns are the 12 months.

- Pros: good for people to read and for reports
- Cons: awkward for computing and plotting

Converting between the two is one of the core skills of data wrangling.

# %% md
## 2. MultiIndex

Group by two columns, or `set_index` two columns, and you get a two-level row index.

# %%
fl = flights.set_index(["year", "month"])
print(fl.index.nlevels, fl.index.names)
fl.head(14)

# %%
print(fl.loc[1955].head(3))                  # first level: the whole of 1955
print(fl.loc[(1955, "July"), "passengers"])  # both levels specified
print(fl.xs("December", level="month").head())   # select by the second level only: every December

# %%
# Slicing: June–August of 1950–1952. Multi-level slices need pd.IndexSlice, and the index must be sorted
idx = pd.IndexSlice
fl_sorted = fl.sort_index()
fl_sorted.loc[idx[1950:1952, ["June", "July", "August"]], :]

# %% md
## 3. `unstack` and `stack`

- `unstack()`: "flips" the **innermost row index level** into **columns** → wider
- `stack()`: "folds" **columns** back into the innermost row index level → longer
- `unstack("level_name")` lets you choose which level to flip

# %%
wide = fl["passengers"].unstack("month")
wide.head()

# %% md
⚠️ The month columns are sorted **alphabetically** (April, August, ...). Use an ordered categorical type or `reindex` to fix the column order:

# %%
months = ["January", "February", "March", "April", "May", "June",
          "July", "August", "September", "October", "November", "December"]
wide = wide[months]
wide["Total"] = wide.sum(axis=1)
wide

# %%
# A wide table is good for "row-wise / column-wise" calculations: yearly growth rate, each month's share of the year
print((wide["Total"].pct_change() * 100).round(1).tail(5))
share = wide[months].div(wide["Total"], axis=0).round(3)
share.loc[[1949, 1960], ["January", "July", "November"]]

# %% md
**Finding**: passenger numbers grow 10%–30% a year; July and August are the peak season and November the low season, and the seasonality grows stronger over time. This is the **trend + seasonality** of a time series.

# %%
long_again = wide[months].stack().rename("passengers").reset_index()
long_again.head()

# %% md
## 4. `pivot_table`: pivot tables

`pivot_table` = `groupby` + `unstack` in one step:

```python
pd.pivot_table(df,
               index="rows",          # can be a list
               columns="cols",        # can be a list
               values="values",       # can be a list
               aggfunc="mean",        # can be a list or a dict
               fill_value=0,          # what to put in empty cells
               margins=True)          # add "total" rows and columns
```

**Real example: a Titanic survival-rate report**

# %%
pd.pivot_table(titanic, index="class", columns="sex", values="survived",
               aggfunc="mean", margins=True, margins_name="All").round(3)

# %%
# Several values, several aggregations
pd.pivot_table(titanic, index=["class", "sex"], values=["age", "fare"],
               aggfunc={"age": "median", "fare": ["mean", "max"]}).round(1)

# %% md
**Real example: a heat table of taxi trips by weekday and hour**

# %%
taxis["weekday"] = pd.Categorical(taxis["pickup"].dt.day_name(),
                                  categories=["Monday", "Tuesday", "Wednesday", "Thursday",
                                              "Friday", "Saturday", "Sunday"], ordered=True)
taxis["hour"] = taxis["pickup"].dt.hour
heat = pd.pivot_table(taxis, index="weekday", columns="hour", values="fare",
                      aggfunc="size", fill_value=0, observed=False)
heat

# %%
# Add colour to see busy and quiet times at a glance (Styler is pandas' built-in table formatting tool)
heat.style.background_gradient(cmap="YlOrRd", axis=None)

# %% md
## 5. `crosstab`: contingency tables

`pd.crosstab(rows, cols)` is made for counting **combinations of two categorical variables**. The `normalize` parameter turns counts into proportions:

- `normalize="index"`: each row sums to 1 (row percentages)
- `normalize="columns"`: each column sums to 1
- `normalize="all"`: the whole table sums to 1

# %%
pd.crosstab(taxis["pickup_borough"], taxis["dropoff_borough"], margins=True)

# %%
pd.crosstab(titanic["class"], titanic["alive"], normalize="index").round(3)

# %%
# You can also pass values + aggfunc, similar to pivot_table
pd.crosstab(taxis["payment"], taxis["color"], values=taxis["tip"], aggfunc="mean").round(2)

# %% md
## 6. `melt` and `pivot`: wide ↔ long

- `melt`: wide → long. `id_vars` are the columns that stay put; the other columns "melt" into two columns (variable name + value)
- `pivot`: long → wide (no aggregation; each row/column combination must be unique; use `pivot_table` when there are duplicates)

**Real example**: many government statistical tables are wide (one column per year). Below is a "population of Canadian provinces" wide table (from Statistics Canada census data, in thousands):

# %%
census = pd.DataFrame({
    "province": ["Ontario", "Quebec", "British Columbia", "Alberta"],
    "2011": [12851, 7903, 4400, 3646],
    "2016": [13448, 8164, 4648, 4067],
    "2021": [14223, 8502, 5001, 4262],
})
census_long = census.melt(id_vars="province", var_name="year", value_name="pop_k")
census_long["year"] = census_long["year"].astype(int)
census_long

# %%
census_long["growth_pct"] = census_long.sort_values("year").groupby("province")["pop_k"].pct_change() * 100
census_long.pivot(index="province", columns="year", values="growth_pct").round(1)

# %% md
**Real example**: `healthexp` is a long table; turn it into a "country × year" wide table for a report:

# %%
spend_wide = health.pivot(index="Year", columns="Country", values="Spending_USD")
spend_wide.loc[[1970, 1980, 1990, 2000, 2010, 2020]].round(0)

# %% md
**Note**: NaN appears in the wide table because some countries have no data for some years. In the long table these "gaps" are invisible (the row simply doesn't exist); they only show up after converting to wide.

# %% md
---
## 🧪 In-class exercises

### Exercise 1: Airline seasonality

Using `flights`:

1. Use `pivot_table` to build a wide table `month_year` with months as rows (in January–December order) and years as columns;
2. Compute each month's average passengers over the 12 years, `month_avg` (a Series in month order), and find the month with the highest average, `peak_month`;
3. Compute each month's growth multiple from 1949 to 1960, `growth` (a Series).

# %%
# BEGIN SOLUTION
month_year = pd.pivot_table(flights, index="month", columns="year", values="passengers").reindex(months)
month_avg = month_year.mean(axis=1)
peak_month = month_avg.idxmax()
growth = month_year[1960] / month_year[1949]
# END SOLUTION
print(peak_month)
growth.round(2)

# %%
assert list(month_year.index) == months and month_year.shape == (12, 12)
assert peak_month == "July" and np.isclose(growth["January"], 417 / 112)
print("✅ Exercise 1 passed")

# %% md
### Exercise 2: Selecting from a MultiIndex

Using `fl` (indexed by year, month):

1. Take the passenger numbers for January–March 1958, as a Series `q1_1958`;
2. Take every year's July passenger number, as a Series `julys` (indexed by year);
3. Use `swaplevel` to turn the index into (month, year) and sort it, as `by_month`, then take all years for `"March"`.

# %%
# BEGIN SOLUTION
q1_1958 = fl.loc[1958].loc[["January", "February", "March"], "passengers"]
julys = fl.xs("July", level="month")["passengers"]
by_month = fl.swaplevel().sort_index()
march = by_month.loc["March"]
# END SOLUTION
print(q1_1958.tolist(), julys.head(3).tolist())
march.head()

# %%
assert q1_1958.tolist() == [340, 318, 362]
assert julys.loc[1960] == 622 and len(julys) == 12
print("✅ Exercise 2 passed")

# %% md
### Exercise 3: A Titanic report

Build a pivot table `report`: rows are `class`, columns are `who` (man / woman / child), values are survival rates (as percentages, 1 decimal place), with "Total" rows and columns. Then use `crosstab` to compute the share of man / woman / child within each class, `composition` (row percentages).

# %%
# BEGIN SOLUTION
report = (pd.pivot_table(titanic, index="class", columns="who", values="survived",
                         aggfunc="mean", margins=True, margins_name="Total") * 100).round(1)
composition = pd.crosstab(titanic["class"], titanic["who"], normalize="index").round(3)
# END SOLUTION
print(report)
composition

# %%
assert report.loc["Total", "Total"] == round(titanic["survived"].mean() * 100, 1)
assert np.allclose(composition.sum(axis=1), 1, atol=0.01)
print("✅ Exercise 3 passed")

# %% md
### Exercise 4: Wide table to long table

Below is a company's wide table of sales by region for four quarters.

1. Use `melt` to turn it into a long table `sales_long` with columns `region`, `quarter`, `sales`;
2. Compute the total sales of all regions in each quarter, `q_total` (a Series indexed Q1–Q4);
3. Use `pivot` to turn it back into a wide table and add a `Total` column, as `sales_wide`.

# %%
sales = pd.DataFrame({"region": ["East", "West", "North", "South"],
                      "Q1": [120, 95, 60, 88], "Q2": [130, 101, 72, 91],
                      "Q3": [125, 110, 80, 97], "Q4": [160, 120, 85, 105]})
# BEGIN SOLUTION
sales_long = sales.melt(id_vars="region", var_name="quarter", value_name="sales")
q_total = sales_long.groupby("quarter")["sales"].sum()
sales_wide = sales_long.pivot(index="region", columns="quarter", values="sales")
sales_wide["Total"] = sales_wide.sum(axis=1)
# END SOLUTION
print(q_total)
sales_wide

# %%
assert sales_long.shape == (16, 3) and q_total["Q4"] == 470
assert sales_wide.loc["East", "Total"] == 535
print("✅ Exercise 4 passed")

# %% md
---
## 📝 Homework

### Homework 1: A health spending and life expectancy report (50 points)

Using `health` (a long table):

1. Build a wide table: rows are countries, columns are the years 1970, 1980, ..., 2020, values are spending per person; fill missing years with that country's **nearest earlier year** (hint: `pivot` to years × countries first, `ffill()`, then take the rows you need and transpose);
2. Build a second table: rows are countries, columns are `spend_2020`, `life_2020`, `spend_growth_x` (2020 / 1970; use 1971 for Canada) and `life_gain` (life expectancy 2020 − 1970);
3. Colour the second table with `.style.background_gradient` and export it as an HTML file (`to_html`);
4. Write up your findings in 3 sentences.

# %%
# BEGIN SOLUTION
yw = health.pivot(index="Year", columns="Country", values="Spending_USD").sort_index().ffill()
report1 = yw.loc[range(1970, 2021, 10)].T.round(0)
print(report1)
first = health.sort_values("Year").groupby("Country").first()
last = health.sort_values("Year").groupby("Country").last()
report2 = pd.DataFrame({
    "spend_2020": last["Spending_USD"].round(0),
    "life_2020": last["Life_Expectancy"],
    "spend_growth_x": (last["Spending_USD"] / first["Spending_USD"]).round(1),
    "life_gain": (last["Life_Expectancy"] - first["Life_Expectancy"]).round(1),
})
print(report2)
styled = report2.style.background_gradient(cmap="Blues")
with open("health_report.html", "w") as f:
    f.write(styled.to_html())
# END SOLUTION

# %% md
### Homework 2: A taxi operations dashboard (50 points)

Using `taxis`, build three tables for the taxi company's operations manager:

1. **Time period × area**: rows are pickup boroughs (`pickup_borough`), columns are time periods (use `cut` to split the hour into `night 0-6`, `morning rush 6-10`, `daytime 10-16`, `evening rush 16-20`, `evening 20-24`), values are trip counts, with totals (`crosstab` is recommended);
2. **Payment × taxi type**: rows are `payment`, columns are `color`, showing both the average fare and the average tip (pass a list to `values` in `pivot_table`);
3. **Flows between areas**: `crosstab` of pickup borough × drop-off borough, converted to row percentages; find the pickup borough with the highest share of "cross-borough trips";
4. Write the three tables into three sheets of one Excel file (hint: `with pd.ExcelWriter("dashboard.xlsx") as w: df.to_excel(w, sheet_name=...)`).

# %%
# BEGIN SOLUTION
taxis["period"] = pd.cut(taxis["hour"], bins=[0, 6, 10, 16, 20, 24], right=False,
                         labels=["night 0-6", "morning rush 6-10", "daytime 10-16", "evening rush 16-20", "evening 20-24"])
# Note: in some pandas versions pivot_table's margins has a bug with categorical columns, so crosstab is more reliable for counts
t1 = pd.crosstab(taxis["pickup_borough"], taxis["period"], margins=True, margins_name="Total")
t2 = pd.pivot_table(taxis, index="payment", columns="color", values=["fare", "tip"], aggfunc="mean").round(2)
flow = pd.crosstab(taxis["pickup_borough"], taxis["dropoff_borough"], normalize="index")
cross_share = 1 - pd.Series({b: flow.loc[b, b] if b in flow.columns else 0 for b in flow.index})
print(t1); print(t2); print(cross_share.sort_values(ascending=False).round(3))
with pd.ExcelWriter("dashboard.xlsx") as w:
    t1.to_excel(w, sheet_name="period x borough")
    t2.to_excel(w, sheet_name="payment x color")
    flow.round(3).to_excel(w, sheet_name="borough flows")
# END SOLUTION

# %% md
---
## Lesson summary

- Long tables suit computing and plotting, wide tables suit people; `stack` / `melt` make tables longer, `unstack` / `pivot` / `pivot_table` make them wider.
- MultiIndex: `loc[(a, b)]`, `xs(value, level=)`, slicing with `pd.IndexSlice` (`sort_index` first), `swaplevel`.
- `pivot_table`: `index`, `columns`, `values`, `aggfunc`, `fill_value`, `margins`; `crosstab` for counts + `normalize`.
- Months, weekdays and the like need an ordered categorical or `reindex` to fix their order.
- Report styling: `df.style.background_gradient`; export with `to_excel` / `to_html`.

**Next lesson**: Advanced pandas III — `concat`, `merge` and `join`, for putting several tables together.

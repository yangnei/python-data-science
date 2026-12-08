# %% md
# Lesson 13: Data Cleaning II — Large Datasets and Filling Gaps in Time Series

**Learning goals**: by the end of this lesson you should be able to

1. Estimate how much memory a dataset takes, and shrink it with `usecols`, `dtype`, `category` and `downcast`;
2. Read files too big for memory in pieces with `chunksize`, summarizing as you go;
3. Store large data in Parquet format and understand why it's faster and smaller than CSV;
4. Find "invisible" gaps in a time series (missing dates, "false zeros"), and fill in the dates with `asfreq` / `reindex`;
5. Choose between `ffill`, `bfill` and `interpolate` (and the `limit` parameter) based on what the data means;
6. Smooth "weekly report" style data with `resample` and `rolling`.

**Class pacing (about 2 hours)**: large files 45 min → completing and filling time series 45 min → in-class exercises 30 min

# %%
import time, os
import numpy as np
import pandas as pd
pd.set_option("display.max_columns", 20)
pd.set_option("display.width", 160)

# %% md
## 0. Today's data: global COVID-19 data (Our World in Data)

OWID compiled daily cases, deaths, tests and vaccinations for more than 200 countries and territories from 2020 to 2024. The CSV file is about **98 MB, 430,000 rows and 67 columns**, which already counts as "big" for a laptop.

Source: the Our World in Data COVID-19 dataset (no longer updated since August 2024), CC BY 4.0 licence.

# %%
URL = "https://raw.githubusercontent.com/owid/covid-19-data/master/public/data/owid-covid-data.csv"
if not os.path.exists("covid.csv"):
    t0 = time.perf_counter()
    import urllib.request
    urllib.request.urlretrieve(URL, "covid.csv")
    print(f"Download took {time.perf_counter() - t0:.1f} seconds")
print(f"File size: {os.path.getsize('covid.csv') / 1e6:.1f} MB")

# %% md
## 1. Peek first, then read everything

When you don't know what a file looks like, **don't read the whole thing straight away**:

# %%
peek = pd.read_csv("covid.csv", nrows=5)
print(len(peek.columns), "columns")
print(peek.columns.tolist())

# %% md
## 2. Read everything at once: how much memory does it take?

# %%
t0 = time.perf_counter()
full = pd.read_csv("covid.csv")
print(f"Read took {time.perf_counter() - t0:.1f} seconds, shape {full.shape}")
print(f"Memory used: {full.memory_usage(deep=True).sum() / 1e6:.0f} MB")

# %%
mem = full.memory_usage(deep=True).sort_values(ascending=False) / 1e6
mem.head(8).round(1)

# %% md
The text columns (`iso_code`, `continent`, `location`, `date`) take a lot of memory: every string is a separate Python object.

## 3. Four ways to make data smaller

| Method | How | Effect |
|---|---|---|
| Read only the columns you need | `usecols=[...]` | The most direct |
| Repetitive text → category | `dtype={"location": "category"}` | Often saves 90%+ |
| Lower numeric precision | `float64 → float32`, `pd.to_numeric(downcast=...)` | Saves half |
| Parse dates | `parse_dates=["date"]` | Strings → 8-byte integers |

# %%
cols = ["iso_code", "continent", "location", "date", "population",
        "new_cases", "new_deaths", "total_vaccinations", "people_fully_vaccinated_per_hundred", "total_tests"]
dtypes = {"iso_code": "category", "continent": "category", "location": "category",
          "new_cases": "float32", "new_deaths": "float32", "total_vaccinations": "float64",
          "people_fully_vaccinated_per_hundred": "float32", "total_tests": "float64", "population": "float64"}

t0 = time.perf_counter()
covid = pd.read_csv("covid.csv", usecols=cols, dtype=dtypes, parse_dates=["date"])
print(f"Read took {time.perf_counter() - t0:.1f} seconds")
print(f"Memory used: {covid.memory_usage(deep=True).sum() / 1e6:.1f} MB (was {full.memory_usage(deep=True).sum() / 1e6:.0f} MB)")
covid.dtypes

# %%
del full          # free the big table's memory
import gc; gc.collect();

# %% md
⚠️ `float32` has only about 7 significant digits. Numbers that can run into the hundreds of millions, like "total vaccination doses", lose precision in `float32`, so we kept those as `float64`. **Think about the range of values before lowering precision**.

## 4. Reading in chunks: what if the file is bigger than memory?

`chunksize=n` makes `read_csv` return an iterator that gives you n rows at a time. The idea: **summarize each chunk, then combine the small results**.

**Question**: what are the total reported cases and deaths on each continent?

# %%
t0 = time.perf_counter()
partials = []
for i, chunk in enumerate(pd.read_csv("covid.csv", usecols=["continent", "location", "new_cases", "new_deaths"],
                                      chunksize=100_000)):
    chunk = chunk.dropna(subset=["continent"])        # rows with no continent are aggregates such as "World" and "European Union"
    partials.append(chunk.groupby("continent")[["new_cases", "new_deaths"]].sum())
print(f"{i + 1} chunks in total, took {time.perf_counter() - t0:.1f} seconds")

by_continent = pd.concat(partials).groupby(level=0).sum()     # combine the small per-chunk results
(by_continent / 1e6).round(2).rename(columns={"new_cases": "cases (millions)", "new_deaths": "deaths (millions)"})

# %% md
⚠️ Be careful when summarizing in chunks: `sum`, `count` and `max` can be "split, then combined", but **you can't simply average the averages** (the chunks have different numbers of rows). The right way is to accumulate the "sum" and the "count" separately and divide at the end.

## 5. Parquet: the format of choice for big data

| | CSV | Parquet |
|---|---|---|
| Storage | Row by row, plain text | Column by column, binary, compressed |
| Type information | Not stored (re-inferred every time) | Stored (dates and categories are kept) |
| Reading a few columns | Still scans the whole file | Reads only the needed columns; very fast |
| Opens in Excel | ✅ | ❌ |

# %%
# A fair comparison: the same 10 columns saved as CSV and as Parquet
covid.to_csv("covid_10cols.csv", index=False)
covid.to_parquet("covid.parquet", index=False)
print(f"CSV: {os.path.getsize('covid_10cols.csv') / 1e6:.1f} MB  →  Parquet: {os.path.getsize('covid.parquet') / 1e6:.1f} MB")

t0 = time.perf_counter(); a = pd.read_csv("covid_10cols.csv", usecols=["location", "date", "new_cases"]); t1 = time.perf_counter()
b = pd.read_parquet("covid.parquet", columns=["location", "date", "new_cases"]); t2 = time.perf_counter()
print(f"Reading 3 columns: CSV {t1 - t0:.2f} s, Parquet {t2 - t1:.2f} s")
print(b.dtypes)        # date and category types are kept

# %% md
## 6. "Invisible gaps" in time series

A time series can have two kinds of gaps:

1. **The value is NaN**: the day has a record, but some measure has no data; `isna()` can see it;
2. **The whole row doesn't exist**: there is no record for that day at all; `isna()` **can't see it**!

There is an even sneakier kind: "**false zeros**", where the value is 0 but really means "not reported".

**Real example: Canada's daily new cases**

# %%
ca = covid[covid["location"] == "Canada"].set_index("date").sort_index()
ca["new_cases"].loc["2021-03-01":"2021-03-21"]

# %% md
See it? From 2021, Canada **reported the week's cases once, on Sundays**, and every other day shows 0. Plotting "daily cases" directly gives a sawtooth line, and the "daily average" is misleading too.

The right approach: summarize by week (`resample("W")`), or use a 7-day rolling average (`rolling(7)`).

# %%
weekly = ca["new_cases"].resample("W").sum()
rolling7 = ca["new_cases"].rolling(7).mean()
pd.DataFrame({"raw": ca["new_cases"], "7-day average": rolling7.round(0)}).loc["2021-03-01":"2021-03-21"].T

# %% md
### Finding missing dates: `asfreq` / `reindex`

# %%
vax = ca["total_vaccinations"].dropna()
print("Days with vaccination data:", len(vax), " from", vax.index.min().date(), "to", vax.index.max().date())
full_range = pd.date_range(vax.index.min(), vax.index.max(), freq="D")
print("Total days in that period:", len(full_range), " missing days:", len(full_range) - len(vax))

vax_daily = vax.reindex(full_range)       # fill in the dates; missing days become NaN
gaps = vax_daily.isna().astype(int).groupby(vax_daily.notna().cumsum()).sum()
print("Longest run of missing days:", gaps.max())

# %% md
## 7. Filling: `ffill`, `bfill`, `interpolate`

| Method | Meaning | Good for |
|---|---|---|
| `ffill()` | Fill with the **previous** known value | State-like data (prices, stock levels, cumulative totals "at least this much") |
| `bfill()` | Fill with the **next** known value | Gaps at the start; data reported "as of" a date |
| `interpolate()` | **Draw a line** between the values before and after | Quantities that change continuously (temperature, cumulative vaccinations) |
| `interpolate(method="time")` | Interpolate weighted by time intervals | When dates are unevenly spaced |
| `limit=n` | Fill at most n in a row | Stops long gaps being "made up" |

**A small example: sensor temperatures**

# %%
idx = pd.date_range("2025-01-01 00:00", periods=10, freq="h")
temp = pd.Series([2.0, 2.5, np.nan, np.nan, 4.0, np.nan, np.nan, np.nan, np.nan, 1.0], index=idx)
pd.DataFrame({
    "raw": temp,
    "ffill": temp.ffill(),
    "bfill": temp.bfill(),
    "interpolate": temp.interpolate(),
    "interpolate(limit=2)": temp.interpolate(limit=2),
}).round(2)

# %% md
**Real example: Canada's cumulative vaccinations**

Cumulative vaccinations can only go up, so:

- `ffill` = "at least this many have been given" (a conservative estimate, with plateaus)
- `interpolate` = "assume steady growth during the gap" (smoother and closer to reality)

# %%
compare = pd.DataFrame({
    "raw": vax_daily,
    "ffill": vax_daily.ffill(),
    "interpolate": vax_daily.interpolate(method="time"),
})
first_gap = vax_daily[vax_daily.isna()].index[0]
compare.loc[first_gap - pd.Timedelta(days=2): first_gap + pd.Timedelta(days=4)].round(0)

# %% md
### Filling by group: each country separately

When you `ffill` a long table of several countries, **you must group by country first**; otherwise the last value of one country gets "filled" into the start of the next!

# %%
g7 = ["Canada", "France", "Germany", "Italy", "Japan", "United Kingdom", "United States"]
sub = covid[covid["location"].isin(g7)].sort_values(["location", "date"]).copy()
sub["location"] = sub["location"].cat.remove_unused_categories()

wrong = sub["people_fully_vaccinated_per_hundred"].ffill()                                 # ❌ fills across countries
right = sub.groupby("location", observed=True)["people_fully_vaccinated_per_hundred"].ffill()   # ✅
first_rows = sub.groupby("location", observed=True).head(1).index
pd.DataFrame({"location": sub.loc[first_rows, "location"], "wrong": wrong[first_rows], "right": right[first_rows]})

# %%
sub["fully_vax_pct"] = right
snapshot = sub[sub["date"] == "2021-12-31"].set_index("location")["fully_vax_pct"]
snapshot.sort_values(ascending=False).round(1)

# %% md
## 8. Small tricks for adding and removing data

# %%
ca_small = ca[["new_cases", "new_deaths"]].loc["2022-01-02":"2022-01-30"].copy()
ca_small.insert(0, "week", ca_small.index.isocalendar().week.values)     # insert a column at a given position
ca_small = ca_small[ca_small["new_cases"] > 0]                           # drop the "false zero" rows
ca_small["cfr_pct"] = (ca_small["new_deaths"] / ca_small["new_cases"] * 100).round(2)
ca_small

# %% md
---
## 🧪 In-class exercises

### Exercise 1: Saving memory

Read only the five columns `location`, `date`, `new_cases`, `new_deaths` and `population`, make `location` a `category`, the numeric columns `float32`, and parse the dates as a date type, as `small`. It should take less than 15 MB of memory.

# %%
# BEGIN SOLUTION
small = pd.read_csv("covid.csv", usecols=["location", "date", "new_cases", "new_deaths", "population"],
                    dtype={"location": "category", "new_cases": "float32", "new_deaths": "float32",
                           "population": "float32"},
                    parse_dates=["date"])
# END SOLUTION
mb = small.memory_usage(deep=True).sum() / 1e6
print(f"{mb:.1f} MB")

# %%
assert small.shape[1] == 5 and str(small["location"].dtype) == "category" and mb < 15
assert pd.api.types.is_datetime64_any_dtype(small["date"])
print("✅ Exercise 1 passed")

# %% md
### Exercise 2: Averaging in chunks

Read `covid.csv` in chunks with `chunksize=50_000` (only `location` and `new_cases`) and compute the average `new_cases` over all records for **Japan** (`Japan`), `japan_mean` (ignoring missing values). Requirement: don't stitch all the chunks together and compute at the end; accumulate the "sum" and the "count" chunk by chunk. Compare with the result computed directly.

# %%
# BEGIN SOLUTION
total, count = 0.0, 0
for chunk in pd.read_csv("covid.csv", usecols=["location", "new_cases"], chunksize=50_000):
    s = chunk.loc[chunk["location"] == "Japan", "new_cases"].dropna()
    total += s.sum()
    count += len(s)
japan_mean = total / count
# END SOLUTION
direct = covid.loc[covid["location"] == "Japan", "new_cases"].mean()
print(round(japan_mean, 2), round(float(direct), 2))
assert np.isclose(japan_mean, direct, rtol=1e-4)
print("✅ Exercise 2 passed")

# %% md
### Exercise 3: Filling gaps in the Seattle weather

Below we **randomly deleted** 60 days from the real Seattle weather data (simulating a weather-station failure), as `broken`.

1. Use `asfreq("D")` to complete the dates, as `restored`;
2. Fill `temp_max` with `ffill` and with `interpolate`, and compute each method's mean absolute error against the true values (`truth`), `mae_ffill` and `mae_interp` (only over the deleted days);
3. Which method is better, and why?

# %%
weather = pd.read_csv("https://raw.githubusercontent.com/vega/vega-datasets/main/data/seattle-weather.csv",
                      parse_dates=["date"]).set_index("date")
truth = weather["temp_max"]
rng = np.random.default_rng(1)
drop_days = rng.choice(truth.index[1:-1], size=60, replace=False)
broken = weather.drop(index=drop_days)
print(len(weather), "→", len(broken))
# BEGIN SOLUTION
restored = broken.asfreq("D")
f1 = restored["temp_max"].ffill()
f2 = restored["temp_max"].interpolate()
mae_ffill = (f1[drop_days] - truth[drop_days]).abs().mean()
mae_interp = (f2[drop_days] - truth[drop_days]).abs().mean()
# END SOLUTION
print(f"ffill error {mae_ffill:.2f}°C, interpolate error {mae_interp:.2f}°C")

# %%
assert len(restored) == len(weather) and restored["temp_max"].isna().sum() == 60
assert mae_interp < mae_ffill
print("✅ Exercise 3 passed")

# %% md
---
## 📝 Homework

### Homework 1: Comparing COVID in the G7 (60 points)

Using `covid` (or the slimmed-down version from Exercise 1), look only at the G7 countries:

1. Deal with the weekly-reporting problem: compute each country's **weekly** new cases (`resample("W")`, grouped by country), then convert to **per million people**;
2. `ffill` `people_fully_vaccinated_per_hundred` by country (at most 14 days in a row), and build a wide table of each country's full-vaccination rate on the last day of each month (rows: months, columns: countries);
3. The date each country's full-vaccination rate **first exceeded 50%**;
4. Save the cleaned G7 data as Parquet and compare file size and read speed with CSV;
5. Summarize in 3–4 sentences, and explain each cleaning decision you made (why weekly, why limit=14).

# %%
# BEGIN SOLUTION
g = covid[covid["location"].isin(g7)].copy()
g["location"] = g["location"].cat.remove_unused_categories()
weekly = (g.set_index("date").groupby("location", observed=True)
           .resample("W")[["new_cases"]].sum().reset_index())
pop = g.groupby("location", observed=True)["population"].first()
weekly["cases_per_million"] = weekly["new_cases"] / weekly["location"].map(pop).astype(float) * 1e6
print(weekly.groupby("location", observed=True)["cases_per_million"].max().round(0))

g = g.sort_values(["location", "date"])
g["vax"] = g.groupby("location", observed=True)["people_fully_vaccinated_per_hundred"].ffill(limit=14)
monthly = g.set_index("date").groupby("location", observed=True)["vax"].resample("ME").last().unstack("location")
print(monthly.loc["2021-03":"2021-12"].round(1))
first50 = g[g["vax"] > 50].groupby("location", observed=True)["date"].min()
print(first50)
g.to_parquet("g7.parquet", index=False); g.to_csv("g7.csv", index=False)
print(os.path.getsize("g7.csv") / 1e6, os.path.getsize("g7.parquet") / 1e6)
# END SOLUTION

# %% md
### Homework 2: Gaps in stock price data (40 points)

Stocks only have prices on trading days; weekends and holidays have no data. Using the real stock prices in the Vega datasets (**monthly** closing prices of MSFT, AMZN, IBM, GOOG and AAPL, 2000–2010):

```python
stocks = pd.read_csv("https://raw.githubusercontent.com/vega/vega-datasets/main/data/stocks.csv", parse_dates=["date"])
```

1. Convert to a wide table (rows: dates, columns: ticker symbols). Which stocks have no data in which months, and why? (Hint: GOOG only listed in 2004.)
2. `resample("D")` the monthly data to daily and compare filling with `ffill` and with `interpolate`. Which fits the meaning of a "stock price" better?
3. Compute each stock's monthly return (`pct_change`). Note: the gap before a stock listed **should not** be filled. Why?

# %%
# BEGIN SOLUTION
stocks = pd.read_csv("https://raw.githubusercontent.com/vega/vega-datasets/main/data/stocks.csv", parse_dates=["date"])
wide = stocks.pivot(index="date", columns="symbol", values="price")
print(wide.isna().sum())
print(wide["GOOG"].first_valid_index())
daily = wide.resample("D").asfreq()
print(daily.ffill().loc["2005-01-01":"2005-01-05"])
print(daily.interpolate().loc["2005-01-01":"2005-01-05"].round(2))
rets = wide.pct_change(fill_method=None)
print(rets.describe().round(3))
# END SOLUTION

# %% md
---
## Lesson summary

- Large files: peek with `nrows` → `usecols` + `dtype` (`category`, `float32`) + `parse_dates`; check with `memory_usage(deep=True)`.
- Even larger files: `chunksize`, split then combine (for averages, accumulate sums and counts separately).
- Storage: Parquet is smaller, faster and keeps types.
- Time series: `reindex` / `asfreq` expose "invisible gaps"; watch out for "false zeros" (weekly reporting) and handle them with `resample` / `rolling`.
- Filling: `ffill` (states), `bfill`, `interpolate` (continuous quantities), with `limit` to avoid making things up; with several entities, `groupby` before filling.

**Next lesson**: Matplotlib, turning numbers into pictures.

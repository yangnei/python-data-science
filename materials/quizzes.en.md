# Lesson quizzes (with answers and explanations)

6 questions per lesson; we suggest spending 10 minutes on them at the start of the next class (they can go into Google Forms). Question types: single choice (S), true/false (T/F), short answer / write code (C). Answers are at the end of each lesson.

---

## Lesson 1 Course kickoff: Colab and the data science workflow

1. (S) In Colab, the shortcut that runs the current cell and moves to the next one is: A. Ctrl+Enter &nbsp; B. Shift+Enter &nbsp; C. Alt+Enter &nbsp; D. Ctrl+M B
2. (T/F) After the Colab runtime disconnects, files uploaded to the left file panel are still there.
3. (S) The correct way to install a library in a code cell is: A. `pip install emoji` &nbsp; B. `!pip install emoji` or `%pip install emoji` &nbsp; C. `import pip emoji` &nbsp; D. `install(emoji)`
4. (S) Which step counts as "cleaning the data"? A. Computing the average number of trips per hour &nbsp; B. Removing trips with zero distance or negative duration &nbsp; C. Drawing a histogram of fares &nbsp; D. Fitting a line to fare vs. distance
5. (C) In the taxi data, tips on cash payments are almost always 0. Can we conclude that "cash passengers don't tip"? Why or why not?
6. (C) Write down 6 or more steps of the data science workflow.

**Answers**: 1-B; 2-F (files are lost; use Google Drive for long-term storage); 3-B; 4-B; 5-No. Cash tips usually aren't recorded by the meter system; how the data was generated determines what questions it can answer; 6-Ask a question → get data → understand the data → clean → build metrics → analyze → visualize → model → conclude.

---

## Lesson 2 NumPy basics

1. (S) The result of `np.arange(2, 11, 3)` is: A. `[2, 5, 8]` &nbsp; B. `[2, 5, 8, 11]` &nbsp; C. `[3, 6, 9]` &nbsp; D. `[2, 4, 6, 8, 10]`
2. (S) `scores` has shape (5, 3) (5 students × 3 courses). The average for each course is: A. `scores.mean()` &nbsp; B. `scores.mean(axis=0)` &nbsp; C. `scores.mean(axis=1)` &nbsp; D. `scores.mean(axis=2)`
3. (T/F) `b = a[1:4]; b[0] = 100` does not change `a`.
4. (S) To select the numbers in `x` between 10 and 20 (inclusive), the correct code is: A. `x[10 <= x <= 20]` &nbsp; B. `x[(x >= 10) and (x <= 20)]` &nbsp; C. `x[(x >= 10) & (x <= 20)]` &nbsp; D. `x[x >= 10 & x <= 20]`
5. (C) `temps` is an array of temperatures for the 365 days of a year. Write one line of code for the share of days above 30 degrees.
6. (C) Why is `np.array([1, 2, 3.5]).dtype` `float64`?

**Answers**: 1-A; 2-B; 3-F (a slice is a view, so it changes a); 4-C; 5-`(temps > 30).mean()`; 6-All elements of a NumPy array must share one type, so the integers are "upcast" to floats.

---

## Lesson 3 Broadcasting, vectorization and reshaping

1. (S) Adding arrays of shape (4, 1) and (3,) gives a result of shape: A. error &nbsp; B. (4, 3) &nbsp; C. (4, 1) &nbsp; D. (3, 4)
2. (S) To subtract each row's mean from every row of a (5, 3) array, the correct code is: A. `a - a.mean(axis=1)` &nbsp; B. `a - a.mean(axis=0)` &nbsp; C. `a - a.mean(axis=1, keepdims=True)` &nbsp; D. `a - a.mean()`
3. (T/F) `np.where(x > 0, x, 0)` and `np.maximum(x, 0)` give the same result.
4. (S) The shape of `np.arange(12).reshape(3, -1)` is: A. (3, 4) &nbsp; B. (4, 3) &nbsp; C. (3, 1) &nbsp; D. error
5. (C) Write tiered electricity pricing in vectorized form: the first 100 kWh cost $0.5 each, anything above costs $0.8, and `usage` is an array.
6. (C) Explain why "vectorization" is faster than a Python loop.

**Answers**: 1-B; 2-C; 3-T; 4-A; 5-`np.minimum(usage, 100) * 0.5 + np.maximum(usage - 100, 0) * 0.8`; 6-The work runs in compiled C code over contiguous memory in bulk, avoiding the interpreter overhead of handling Python objects one at a time.

---

## Lesson 4 Fancy indexing, random simulation, linear algebra

1. (S) `a[np.argsort(a)[::-1][:3]]` gives: A. the 3 smallest numbers &nbsp; B. the 3 largest numbers (largest first) &nbsp; C. the first 3 elements &nbsp; D. the last 3 elements
2. (S) The best distribution for simulating "customers arriving per hour" is: A. normal &nbsp; B. uniform &nbsp; C. Poisson &nbsp; D. binomial
3. (T/F) The bootstrap resamples from the sample **without** replacement.
4. (S) `A` has shape (4, 3) and `w` has shape (3,). The shape of `A @ w` is: A. (4,) &nbsp; B. (3,) &nbsp; C. (4, 3) &nbsp; D. error
5. (C) Use `rng = np.random.default_rng(0)` to simulate 1000 coin flips and compute the share of heads.
6. (C) An A/B test has a p-value of 0.07. How would you explain that to your boss?

**Answers**: 1-B; 2-C; 3-F (with replacement); 4-A; 5-`rng.integers(0, 2, 1000).mean()` (or `rng.random(1000) < 0.5` then take the mean); 6-If the two versions were really no different, there is about a 7% chance of seeing a gap this big by luck alone. The evidence isn't strong enough yet; suggest collecting more data rather than saying "it has no effect".

---

## Lesson 5 Timing, dates and time zones, CSV and JSON

1. (S) The best way to measure how long a piece of code takes is: A. `time.time()` &nbsp; B. `time.perf_counter()` &nbsp; C. `datetime.now()` &nbsp; D. `time.sleep()`
2. (S) In `datetime.strptime("2025/03/14", "%Y/%m/%d")`, what does `strptime` do? A. time → string &nbsp; B. string → time &nbsp; C. change time zone &nbsp; D. compute a time difference
3. (T/F) Best practice is to store times in local time and convert to UTC for display.
4. (S) What type are the numbers read in with `csv.DictReader`? A. int &nbsp; B. float &nbsp; C. str &nbsp; D. detected automatically
5. (C) What does JSON `null` become in Python? How do you stop `json.dump` from turning non-ASCII text such as `Zoë` into `\uXXXX`?
6. (C) Write code that converts 2025-07-01 09:00 Toronto time to Shanghai time.

**Answers**: 1-B; 2-B; 3-F (store UTC, display local); 4-C; 5-`None`; add `ensure_ascii=False`; 6-`datetime(2025, 7, 1, 9, 0, tzinfo=ZoneInfo("America/Toronto")).astimezone(ZoneInfo("Asia/Shanghai"))` (result: 21:00).

---

## Lesson 6 Regex, logging, testing

1. (S) The regex `\d{3}-\d{4}` matches: A. `555-1234` &nbsp; B. `55-12345` &nbsp; C. `abc-defg` &nbsp; D. `5551234`
2. (S) To extract both links from `'<a href="/a">A</a><a href="/b">B</a>'`, use: A. `href="(.*)"` &nbsp; B. `href="(.*?)"` &nbsp; C. `href=(.*)` &nbsp; D. `href="(.+)"`
3. (T/F) When `logging` is set to level `WARNING`, the content of `logger.info(...)` is not shown.
4. (S) To check whether an entire string is a valid postal code, use: A. `re.search` &nbsp; B. `re.findall` &nbsp; C. `re.fullmatch` &nbsp; D. `re.sub`
5. (C) Write a regex that extracts `1,299.00` from `"Price: $1,299.00"`.
6. (C) Write a pytest-style test that checks `normalize_phone("(519) 888-4567") == "519-888-4567"`.

**Answers**: 1-A; 2-B (non-greedy); 3-T; 4-C; 5-`r"\$([\d,]+\.\d{2})"`; 6-`def test_phone(): assert normalize_phone("(519) 888-4567") == "519-888-4567"`.

---

## Lesson 7 pandas I: reading and selecting

1. (S) With the default integer index, how many rows do `df.loc[2:4]` and `df.iloc[2:4]` return? A. 3 and 2 &nbsp; B. 2 and 3 &nbsp; C. 3 and 3 &nbsp; D. 2 and 2
2. (S) The `read_csv` argument that turns `"N/A"` and `"-"` into missing values is: A. `usecols` &nbsp; B. `na_values` &nbsp; C. `dtype` &nbsp; D. `parse_dates`
3. (T/F) `df["a", "b"]` selects columns a and b together.
4. (S) The most direct way to see the types and missing values of new data is: A. `df.head()` &nbsp; B. `df.info()` &nbsp; C. `df.describe()` &nbsp; D. `df.shape`
5. (C) Using `query`, select Titanic passengers in first class who are younger than 18.
6. (C) Why write `dtype={"zip": str}` when reading a postal code column?

**Answers**: 1-A (loc includes the end point); 2-B; 3-F (write `df[["a", "b"]]`); 4-B; 5-`titanic.query("pclass == 1 and age < 18")`; 6-Otherwise it is read as a number and loses leading zeros (`02134` becomes `2134`).

---

## Lesson 8 pandas II: modifying data, dates, binning

1. (S) Which code may fail to change the original table (chained assignment)? A. `df.loc[df.a > 0, "b"] = 1` &nbsp; B. `df[df.a > 0]["b"] = 1` &nbsp; C. `df["b"] = 1` &nbsp; D. `df = df.assign(b=1)`
2. (S) The correct order from fastest to slowest is: A. apply > vectorized > iterrows &nbsp; B. vectorized > apply > iterrows &nbsp; C. iterrows > apply > vectorized &nbsp; D. all the same
3. (T/F) `pd.qcut(s, 4)` puts roughly the same number of values in each bin.
4. (S) To get the weekday name from a date column: A. `s.dt.weekday_name` &nbsp; B. `s.dt.day_name()` &nbsp; C. `s.day()` &nbsp; D. `s.str.day`
5. (C) How do `s.map({"S": "Southampton"})` and `s.replace({"S": "Southampton"})` differ for values not in the dictionary?
6. (C) Write code that converts a price column like `"$16,900"` to floats.

**Answers**: 1-B; 2-B; 3-T; 4-B; 5-map turns values not in the dictionary into NaN, replace keeps them unchanged; 6-`df["price"].str.replace(r"[$,]", "", regex=True).astype(float)`.

---

## Lesson 9 groupby: grouping and aggregating

1. (S) The number of rows in each group (including missing values) is given by: A. `count()` &nbsp; B. `size()` &nbsp; C. `nunique()` &nbsp; D. `len()`
2. (S) To add a column "share of this customer's total spending for each order", use: A. `agg` &nbsp; B. `transform` &nbsp; C. `filter` &nbsp; D. `apply`
3. (T/F) `groupby(...).filter(lambda g: len(g) >= 50)` may return fewer rows than the original table.
4. (S) The correct named-aggregation syntax is: A. `agg(total="amount.sum")` &nbsp; B. `agg(total=("amount", "sum"))` &nbsp; C. `agg({"total": sum})` &nbsp; D. `agg("amount", "sum", name="total")`
5. (C) Fill missing Titanic ages with the median age of passengers of the same class and sex.
6. (C) Why do you `groupby("Country")` before `pct_change()` when computing growth rates per country?

**Answers**: 1-B; 2-B; 3-T; 4-B; 5-`t["age"].fillna(t.groupby(["class", "sex"])["age"].transform("median"))`; 6-Otherwise the last year of one country is compared with the first year of the next, producing a bogus "growth rate".

---

## Lesson 10 MultiIndex, reshaping, pivot tables

1. (S) The method that turns a long table into a wide one is: A. `melt` &nbsp; B. `stack` &nbsp; C. `unstack` &nbsp; D. `concat`
2. (S) The main difference between `pivot` and `pivot_table`: A. none &nbsp; B. `pivot_table` can aggregate duplicate combinations &nbsp; C. `pivot` can add total rows &nbsp; D. `pivot` is faster so it's always better
3. (T/F) `pd.crosstab(a, b, normalize="index")` makes each row sum to 1.
4. (S) After `unstack`, the month columns are in alphabetical order. The fix is: A. `sort_values` &nbsp; B. `reindex(columns=months)` or an ordered categorical &nbsp; C. `rename` &nbsp; D. it can't be fixed
5. (C) Turn a wide table `region, Q1, Q2, Q3, Q4` into a long table `region, quarter, sales`.
6. (C) Why do NaNs "pop up" after turning a long table into a wide one?

**Answers**: 1-C; 2-B; 3-T; 4-B; 5-`df.melt(id_vars="region", var_name="quarter", value_name="sales")`; 6-In the long table a missing combination simply has no row, so you can't see it; the wide table lists every combination, which exposes the gaps.

---

## Lesson 11 merge, join, concat

1. (S) The merge type that keeps every row of the left table is: A. inner &nbsp; B. left &nbsp; C. right &nbsp; D. outer
2. (S) Merging an order-lines table with a products table (one row per product), `validate` should be: A. `"one_to_one"` &nbsp; B. `"one_to_many"` &nbsp; C. `"many_to_one"` &nbsp; D. `"many_to_many"`
3. (T/F) If the merged table has more rows than the left table, the code must be correct.
4. (S) To see which table each row came from, add: A. `how="outer"` &nbsp; B. `indicator=True` &nbsp; C. `suffixes` &nbsp; D. `on=`
5. (C) The health data says `USA` while OWID says `United States`. What do you do before merging?
6. (C) Reading and combining 100 monthly CSVs, why is `all = pd.concat([all, df])` inside the loop a bad idea?

**Answers**: 1-B; 2-C; 3-F (more likely a many-to-many "row explosion"); 4-B; 5-First unify names with a mapping such as `replace({"USA": "United States"})`, then merge and check `_merge`; 6-Each step copies the whole table, so time grows with the square of the number of files; collect the frames in a list and concat once at the end.

---

## Lesson 12 Data cleaning I

1. (S) When `pd.to_numeric(s, errors="coerce")` meets a value it can't convert, it: A. raises an error &nbsp; B. turns it into 0 &nbsp; C. turns it into NaN &nbsp; D. leaves it as is
2. (S) A column is 77% missing and not important. The most sensible move is: A. fill with the mean &nbsp; B. drop the column &nbsp; C. drop every row with a missing value &nbsp; D. fill with 0
3. (T/F) All outliers should be removed.
4. (S) Deduplicate by email and keep the latest submission: A. `drop_duplicates("email")` &nbsp; B. `sort_values("submitted").drop_duplicates("email", keep="last")` &nbsp; C. `duplicated("email")` &nbsp; D. `groupby("email").first()`
5. (C) Write the formulas for the lower and upper bounds of the IQR outlier rule.
6. (C) Why is filling penguin body mass with "the median per species" better than the overall median?

**Answers**: 1-C; 2-B; 3-F (tell errors apart from genuine extreme values); 4-B; 5-lower bound Q1 − 1.5×IQR, upper bound Q3 + 1.5×IQR, IQR = Q3 − Q1; 6-Body mass differs a lot between species; the overall median would systematically underestimate the heavy species and overestimate the light ones.

---

## Lesson 13 Large datasets and filling gaps in time series

1. (S) A column has 430,000 rows but only 200-odd distinct country names. The most memory-efficient type is: A. object &nbsp; B. str &nbsp; C. category &nbsp; D. float32
2. (S) The correct way to compute a mean in chunks: A. average the chunk averages &nbsp; B. accumulate the total and the count separately, divide at the end &nbsp; C. use only the first chunk &nbsp; D. take the median of the chunks
3. (T/F) Parquet files let you read only the columns you need, and are faster than CSV.
4. (S) A cumulative vaccination count is missing a few days. The best fill method is: A. fill with 0 &nbsp; B. `interpolate()` &nbsp; C. unlimited `bfill()` &nbsp; D. drop them
5. (C) In a long table with many countries, why do you `groupby("location")` before `ffill`?
6. (C) Canada's case data is reported only on Sundays, with 0 on all other days. What problem does this cause, and how do you handle it?

**Answers**: 1-C; 2-B; 3-T; 4-B (cumulative values grow steadily, so interpolation is closer to reality; or ffill as a conservative estimate); 5-Otherwise the last value of one country gets filled into the start of the next; 6-"Fake zeros": daily data looks like a saw blade and daily averages mislead; use `resample("W").sum()` or `rolling(7).mean()`.

---

## Lesson 14 Matplotlib I

1. (S) The recommended way to plot is: A. only `plt.plot` &nbsp; B. `fig, ax = plt.subplots()` then `ax.plot(...)` &nbsp; C. `pd.plot` &nbsp; D. all the same
2. (S) `Polynomial([2, -3, 1])` represents: A. 2x² − 3x + 1 &nbsp; B. x² − 3x + 2 &nbsp; C. 2 − 3x + x² (same as B) &nbsp; D. both B and C
3. (T/F) On a log scale, two lines with the same growth rate have the same slope.
4. (S) To color a scatter plot by a third numeric variable you need: A. `hue=` &nbsp; B. `c=` + `colorbar` &nbsp; C. `label=` &nbsp; D. `marker=`
5. (C) Use `Polynomial.fit` to fit a degree-2 curve to `x`, `y`, and find the x of the highest point.
6. (C) List any 3 of the "5 rules for good charts".

**Answers**: 1-B; 2-D; 3-T; 4-B; 5-`f = P.fit(x, y, 2); x_best = f.deriv().roots()[0]`; 6-One chart tells one story, with a takeaway title; axis labels with meaning and units; few, meaningful colors that highlight the point; the legend doesn't cover the data; never sacrifice accuracy (bar chart y axes start at 0).

---

## Lesson 15 Matplotlib II

1. (S) The best chart for trip counts across 10 zones is: A. pie chart &nbsp; B. horizontal bar chart &nbsp; C. line chart &nbsp; D. scatter plot
2. (S) In a right-skewed distribution: A. mean < median &nbsp; B. mean > median &nbsp; C. they are equal &nbsp; D. can't tell
3. (T/F) The "box" of a box plot contains the middle 50% of the data.
4. (S) In a stacked bar chart, the argument the second segment needs is: A. `width` &nbsp; B. `bottom` &nbsp; C. `stack=True` &nbsp; D. `align`
5. (C) Write code that formats the y-axis ticks as percentages (the data are fractions between 0 and 1).
6. (C) When is a pie chart acceptable?

**Answers**: 1-B; 2-B; 3-T (Q1 to Q3); 4-B; 5-`ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))`; 6-Few categories (≤ 5), showing shares of a whole, with clearly different parts.

---

## Lesson 16 Seaborn I

1. (S) To color by species, the argument is: A. `color=` &nbsp; B. `hue=` &nbsp; C. `style=` &nbsp; D. `col=`
2. (S) To compare distribution shapes of two groups of very different sizes, `histplot` should set: A. `multiple="stack"` &nbsp; B. `common_norm=False` &nbsp; C. `kde=False` &nbsp; D. `bins=5`
3. (T/F) When `lineplot` sees several y values for the same x, it draws the mean and a 95% confidence interval.
4. (S) The function that supports faceting with `col=` is: A. `histplot` &nbsp; B. `scatterplot` &nbsp; C. `relplot` &nbsp; D. `kdeplot`
5. (C) Why are "Ideal-cut diamonds cheaper" on average? How should you compare them properly?
6. (C) What advantages does an ECDF plot have over a histogram?

**Answers**: 1-B; 2-B; 3-T; 4-C (also displot and catplot); 5-Ideal-cut diamonds tend to have smaller carats, and carat drives price; control for carat (e.g. compare only 0.9–1.1 carat stones) or use a model that accounts for several factors at once; 6-No bin count or bandwidth to choose, so no subjectivity from tuning, and comparing several groups is clear.

---

## Lesson 17 Seaborn II

1. (S) By default, the bar height in `barplot` is: A. the sum of the raw values &nbsp; B. the mean of each group &nbsp; C. the count of each group &nbsp; D. the median
2. (S) To see the raw distribution of a few hundred points without overlap: A. `stripplot` &nbsp; B. `swarmplot` &nbsp; C. `boxplot` &nbsp; D. `countplot`
3. (T/F) A correlation of −0.83 shows that heavier cars **cause** lower fuel efficiency.
4. (S) The best palette type for a correlation matrix is: A. qualitative &nbsp; B. sequential &nbsp; C. diverging &nbsp; D. anything
5. (C) In one line of code, draw the pairwise relationships of the four penguin measurements, colored by species.
6. (C) Why should each category keep a fixed color throughout a report? How do you do it?

**Answers**: 1-B; 2-B; 3-F (correlation is not causation, and the correlation coefficient only measures linear relationships); 4-C; 5-`sns.pairplot(peng, hue="species")`; 6-Readers can match the same category across charts, which reduces misreading; use a `palette={"Adelie": "...", ...}` dictionary.

---

## Lesson 18 Machine learning I: regression

1. (S) Predicting house prices is: A. classification &nbsp; B. regression &nbsp; C. clustering &nbsp; D. dimensionality reduction
2. (S) Which metric has the same unit as the target and is easiest to explain to business people? A. R² &nbsp; B. MAE &nbsp; C. MSE &nbsp; D. AUC
3. (T/F) A model with very small error on the training set and large error on the test set is overfitting.
4. (S) The most common way to handle a categorical feature `color` is: A. drop it &nbsp; B. one-hot encoding &nbsp; C. use it directly as a number &nbsp; D. standardization
5. (C) Write down the 5 basic steps of modeling with scikit-learn.
6. (C) When predicting taxi fares, why can't you use `tip` and `total` as features?

**Answers**: 1-B; 2-B; 3-T; 4-B; 5-Prepare X, y → train_test_split → build the model (Pipeline) → fit → predict and evaluate (compare with a baseline); 6-These values aren't known before the ride starts; using them is data leakage: the model can't get them in real use, and the test score is inflated.

---

## Lesson 19 Machine learning II: classification and clustering

1. (S) In cancer screening, where a missed diagnosis is least acceptable, focus on: A. accuracy &nbsp; B. precision &nbsp; C. recall &nbsp; D. training time
2. (S) Fraud is only 1% of cases. The accuracy of a model that "predicts everything as normal" is: A. 1% &nbsp; B. 50% &nbsp; C. 99% &nbsp; D. 0%
3. (T/F) AUC = 0.5 means the model is about as good as random guessing.
4. (S) Features are standardized before K-Means because: A. it is faster &nbsp; B. K-Means groups by distance, so features with large units dominate &nbsp; C. values must be positive &nbsp; D. it isn't necessary
5. (C) When you raise the classification threshold, how do precision and recall usually change?
6. (C) Give an example of how a machine learning model can be unfair, and how to guard against it.

**Answers**: 1-C; 2-C; 3-T; 4-B; 5-Precision goes up and recall goes down; 6-For example, a loan approval model that uses sex, race or a proxy for them (postal code) and systematically rejects certain groups; guard against it by reviewing features, evaluating error rates by group, keeping the model explainable, and following the relevant regulations.

---

## Lesson 20 Capstone project

There is no quiz for the capstone; it is graded with the rubric in the L20 notebook. Consider a peer-review form: each student rates the other groups 1–5 on "clarity of the question / chart quality / credibility of the conclusions" and writes one suggestion.

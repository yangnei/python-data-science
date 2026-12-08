# Python for Data Science and AI Applications · Syllabus (20 sessions × 2 hours)

This course follows the module structure of the University of Waterloo WatSPEED course *Python 2: Data Science and AI Applications* (NumPy, other Python modules, pandas, data munging, Matplotlib, Seaborn), written independently and extended with an introduction to machine learning with scikit-learn and a capstone project. All notes, examples, exercises and homework are original, and the examples use real public data wherever possible.

## Course information

- **Audience**: students who already know Python basics (functions, loops, conditionals, lists, dictionaries)
- **Format**: one (or two) 2-hour sessions per week, 40 hours in total; everything runs in Google Colab, nothing to install
- **Materials per lesson**: one Colab notebook with explanations, runnable examples, in-class exercises (auto-checked) and homework; plus a teacher edition (with all solutions) and a short quiz
- **Suggested grading**: homework 40% + weekly quizzes 20% + capstone project 40%

## Overview

| Session | Topic | Real data | Exercises | Homework |
|---|---|---|---|---|
| 1 | Course Kickoff — Getting Started with Colab and a Preview of the Data Science Workflow | NYC taxi trips (TLC sample), Restaurant tips | 3 | 3 |
| 2 | NumPy Basics — Arrays, Arithmetic and Boolean Masks | Seattle daily weather | 4 | 3 |
| 3 | Advanced NumPy I — Broadcasting, Vectorization and Reshaping | Car fuel economy (UCI Auto MPG) | 4 | 3 |
| 4 | Advanced NumPy II — Fancy Indexing, Random Simulation and Intro to Linear Algebra | Car fuel economy (UCI Auto MPG) | 4 | 3 |
| 5 | Toolbox I — Timing, Dates and Time Zones, CSV and JSON | Seattle daily weather, 2001 US flight delays, Movie box office & ratings | 4 | 3 |
| 6 | Toolbox II — Regular Expressions, Logging and Automated Testing | Restaurant tips, Movie box office & ratings, Real Apache web server logs | 4 | 2 |
| 7 | pandas I — Series, DataFrame, Reading and Selecting Data | NYC taxi trips (TLC sample), Titanic passengers, Palmer penguins, Restaurant tips | 4 | 2 |
| 8 | pandas II — Modifying Data, Performance, Dates and Strings, Binning | NYC taxi trips (TLC sample), Titanic passengers, Palmer penguins, Restaurant tips | 3 | 2 |
| 9 | Advanced pandas I — Grouping and Aggregating with groupby | NYC taxi trips (TLC sample), Titanic passengers, Restaurant tips, OECD health spending & life expectancy | 4 | 2 |
| 10 | Advanced pandas II — MultiIndex, Reshaping and Pivot Tables | NYC taxi trips (TLC sample), Titanic passengers, Monthly airline passengers, OECD health spending & life expectancy | 4 | 2 |
| 11 | Advanced pandas III — Merging and Concatenating (merge, join, concat) | NYC taxi trips (TLC sample), OECD health spending & life expectancy, OWID CO2 emissions by country | 3 | 2 |
| 12 | Data Cleaning I — Missing Values, Duplicates, Wrong Values and Outliers | NYC taxi trips (TLC sample), Titanic passengers, Palmer penguins, Car fuel economy (UCI Auto MPG) | 3 | 2 |
| 13 | Data Cleaning II — Large Datasets and Filling Gaps in Time Series | OWID global COVID-19 data (98 MB), Seattle daily weather, Monthly tech stock prices | 3 | 2 |
| 14 | Matplotlib I — NumPy Polynomials, Function Plots, Line Charts and Scatter Plots | NYC taxi trips (TLC sample), Car fuel economy (UCI Auto MPG), Monthly airline passengers, OECD health spending & life expectancy | 3 | 3 |
| 15 | Matplotlib II — Bar Charts, Pie Charts, Histograms, Box Plots, Layout and Customization | NYC taxi trips (TLC sample), Titanic passengers, Palmer penguins, Restaurant tips | 3 | 2 |
| 16 | Seaborn I — Distribution Plots and Relational Plots | NYC taxi trips (TLC sample), Palmer penguins, Restaurant tips, Car fuel economy (UCI Auto MPG) | 3 | 2 |
| 17 | Seaborn II — Categorical Plots, Joint Plots, Pair Plots, Heat Maps and Customization | NYC taxi trips (TLC sample), Titanic passengers, Palmer penguins, Restaurant tips | 3 | 2 |
| 18 | Intro to Machine Learning I — scikit-learn and Regression | NYC taxi trips (TLC sample), Car fuel economy (UCI Auto MPG), Diamond prices | 3 | 2 |
| 19 | Intro to Machine Learning II — Classification, Model Evaluation and Clustering | Titanic passengers, Palmer penguins, IBM telecom customer churn | 3 | 2 |
| 20 | Capstone Project Presentations | OECD health spending & life expectancy, OWID CO2 emissions by country | 0 | 0 |

## Mapping to the original modules

| Original module | Sessions in this course |
|---|---|
| Module 1: Introduction to NumPy | Lesson 2 |
| Module 2: Advanced NumPy | Lessons 3, 4 |
| Module 3: Other Python Modules (time, datetime/zoneinfo, CSV, JSON, regex, logging, ipytest) | Lessons 5, 6 |
| Module 4: Pandas | Lessons 7, 8 |
| Module 5: Advanced pandas (groupby, stack/unstack, pivoting, merging) | Lessons 9, 10, 11 |
| Module 6: Data Munging (large datasets, missing and bad data, adding/removing data, forward/backward fill) | Lessons 12, 13 |
| Module 7: Graphing and Matplotlib (polynomials, plotting with NumPy, customizing Matplotlib) | Lessons 14, 15 |
| Module 8: Seaborn | Lessons 16, 17 |
| Extra: AI applications (scikit-learn) | Lessons 18, 19 |
| Course intro / capstone project | Lessons 1, 20 |

## Lesson details

### Lesson 1: Course Kickoff — Getting Started with Colab and a Preview of the Data Science Workflow

📓 Notebook: `notebooks/L01_course_intro.ipynb` (teacher edition: `teacher/L01_course_intro_solutions.ipynb`)

**Class pacing**: course intro 15 min → Colab demo 25 min → end-to-end case demo 45 min → in-class exercises 25 min → wrap-up 10 min

**Learning goals**

1. Describe what this course covers, how it is assessed, and the basic data science workflow;
2. Use Google Colab fluently: code and text cells, shortcuts, the runtime, installing libraries, uploading and saving files;
3. Follow a real case study (New York taxi trips) through the full pipeline "read data → clean → analyze → plot → draw conclusions", and see where each later lesson fits in that pipeline;
4. Learn to "change a parameter, look at the result" in analysis code someone else wrote, and build the habit of checking as you go.

**Topics**

- What does this course cover?
- Google Colab quick start
- End-to-end case study: one month of New York taxis

**Data used**: NYC taxi trips (TLC sample), Restaurant tips

**In-class exercises**

- Exercise 1: Colab operations
- Exercise 2: Change a parameter, look at the result
- Exercise 3: Ask your own question

**Homework**

- Homework 1: Get comfortable with Colab (40 points)
- Homework 2: Understand a case study (30 points)
- Homework 3: Warm up for the final project (30 points)

---

### Lesson 2: NumPy Basics — Arrays, Arithmetic and Boolean Masks

📓 Notebook: `notebooks/L02_numpy_basics.ipynb` (teacher edition: `teacher/L02_numpy_basics_solutions.ipynb`)

**Class pacing**: explanation + demos 60 min → in-class exercises 45 min → review and wrap-up 15 min

**Learning goals**

1. Explain how a NumPy array (`ndarray`) differs from a Python list, and why data science depends on it;
2. Create arrays in several ways and inspect `shape`, `ndim`, `dtype` and `size`;
3. Do element-wise arithmetic and common statistics (`sum`, `mean`, `max`, ...) on arrays, and understand the `axis` argument;
4. Filter data with indexing, slicing, boolean operators (`&`, `|`, `~`) and boolean masks.

**Topics**

- Setup
- Why NumPy?
- Creating arrays
- Array arithmetic
- Indexing and slicing
- Boolean operations and boolean masks
- Real example: four years of Seattle weather

**Data used**: Seattle daily weather

**In-class exercises**

- Exercise 1: Creating arrays
- Exercise 2: Grade statistics
- Exercise 3: Filtering with boolean masks
- Exercise 4 (challenge): Dice simulation

**Homework**

- Homework 1: City temperature analysis (40 points)
- Homework 2: Hand-written vs NumPy (30 points)
- Homework 3: Questions to think about (30 points; answer in words in the text cell below)

---

### Lesson 3: Advanced NumPy I — Broadcasting, Vectorization and Reshaping

📓 Notebook: `notebooks/L03_numpy_broadcasting.ipynb` (teacher edition: `teacher/L03_numpy_broadcasting_solutions.ipynb`)

**Class pacing**: review 10 min → explanation and demos 55 min → in-class exercises 40 min → wrap-up 15 min

**Learning goals**

1. Use the broadcasting rules to decide whether two arrays of different shapes can be combined, and what the result's shape is;
2. Rewrite "for loop" code as vectorized code, and show the difference with timings;
3. Use common array methods fluently: sorting, de-duplicating, cumulative sums, `clip`, `round` and more;
4. Change array structure with `reshape`, `newaxis`, transposing, joining (`concatenate`/`stack`) and splitting.

**Topics**

- Broadcasting
- Vectorization
- Common array methods
- Reshaping and combining arrays
- Real example: distances between Canadian cities (broadcasting + vectorization)
- Real example: standardizing car data

**Data used**: Car fuel economy (UCI Auto MPG)

**In-class exercises**

- Exercise 1: Will it broadcast?
- Exercise 2: Standardizing (z-score)
- Exercise 3: Remove the for loop
- Exercise 4: Reshaping and joining

**Homework**

- Homework 1: An image is an array (40 points)
- Homework 2: Stock returns (40 points)
- Homework 3: Short answers (20 points)

---

### Lesson 4: Advanced NumPy II — Fancy Indexing, Random Simulation and Intro to Linear Algebra

📓 Notebook: `notebooks/L04_numpy_indexing_random_linalg.ipynb` (teacher edition: `teacher/L04_numpy_indexing_random_linalg_solutions.ipynb`)

**Class pacing**: reading/writing data 10 min → fancy indexing 20 min → randomness and simulation 35 min → linear algebra 25 min → in-class exercises 30 min

**Learning goals**

1. Read a real CSV straight into an array with `np.genfromtxt` / `np.loadtxt`, and save arrays with `np.save` / `np.load`;
2. Use integer arrays for **fancy indexing** to sample, reorder and look up data;
3. Generate random numbers from various distributions with `np.random.default_rng`, and answer practical questions with **Monte Carlo simulation** and the **bootstrap**;
4. Understand matrix multiplication `@` and use it for weighted totals; solve linear systems with `np.linalg.solve` and fit least squares with `lstsq`.

**Topics**

- Reading real data with NumPy
- Fancy indexing
- Random numbers and simulation
- Introduction to linear algebra

**Key examples**

- Example 1: Monte Carlo simulation — how many croissants should a café bake?
- Example 2: The bootstrap — how reliable is an average?
- Example 3: A/B testing — is the new button really better?

**Data used**: Car fuel economy (UCI Auto MPG)

**In-class exercises**

- Exercise 1: Fancy indexing
- Exercise 2: The birthday problem (Monte Carlo)
- Exercise 3: Bookkeeping with matrix multiplication
- Exercise 4: Least squares with several variables

**Homework**

- Homework 1: Queue simulation — how many tellers should a bank open? (40 points)
- Homework 2: "USA vs Japan" in the fuel-economy data (40 points)
- Homework 3: Questions to think about (20 points)

---

### Lesson 5: Toolbox I — Timing, Dates and Time Zones, CSV and JSON

📓 Notebook: `notebooks/L05_toolbox_time_files.ipynb` (teacher edition: `teacher/L05_toolbox_time_files_solutions.ipynb`)

**Class pacing**: timing 15 min → dates and time zones 35 min (with two cases: flights and an international meeting) → CSV/JSON 35 min (with two cases: weather and movies) → in-class exercises 30 min → wrap-up 5 min

**Learning goals**

1. Measure how long code takes with `time.perf_counter` and `timeit` / `%timeit`, and compare approaches with data;
2. Parse, format and compute dates with `datetime`, handle time zones and daylight saving time correctly with `zoneinfo`, and work with Unix timestamps;
3. Read and write tables with the `csv` module and nested data with the `json` module, handling missing values (`null`) in real data;
4. Read public data straight from a URL, and write analysis results out as a JSON report.

**Topics**

- Timing: `time` and `timeit`
- Dates and times: `datetime` and `zoneinfo`
- Reading and writing files: `csv` and `json`

**Key examples**

- Real example: 2001 US flight delays (JSON + date parsing)
- Real example: a meeting for an international team
- Real example: Seattle weather (reading a CSV from the web with the `csv` module)
- Real example: movie data (nested JSON, `null` values)

**Data used**: Seattle daily weather, 2001 US flight delays, Movie box office & ratings

**In-class exercises**

- Exercise 1: Timing comparison
- Exercise 2: Flight times
- Exercise 3: Longest rainy streak in the weather data
- Exercise 4: CSV → JSON

**Homework**

- Homework 1: Flight delay report (50 points)
- Homework 2: A personal schedule converter (30 points)
- Homework 3: Questions to think about (20 points)

---

### Lesson 6: Toolbox II — Regular Expressions, Logging and Automated Testing

📓 Notebook: `notebooks/L06_toolbox_regex_logging_testing.ipynb` (teacher edition: `teacher/L06_toolbox_regex_logging_testing_solutions.ipynb`)

**Class pacing**: regex 55 min (with movie data and a real server log) → logging 20 min → testing 20 min → in-class exercises 25 min

**Learning goals**

1. Read and write common regular expressions, and use `search`, `findall`, `finditer`, `sub` and `fullmatch` to extract, replace and validate text;
2. Solve real data-cleaning problems with regex: standardizing date formats, parsing server logs, extracting amounts and contact details;
3. Use `logging` instead of `print`: set levels and formats, and send output to both the screen and a file;
4. Write tests for data-processing functions with `assert` and `ipytest` (pytest), and see the benefit of "write the test first, then change the code".

**Topics**

- Regular expressions: `re`
- Logging: `logging`
- Testing: `assert` and `ipytest`

**Key examples**

- Real example: cleaning the date strings in movie data
- Real example: finding sequels

**Data used**: Restaurant tips, Movie box office & ratings, Real Apache web server logs

**In-class exercises**

- Exercise 1: Extracting orders with regex
- Exercise 2: Validating and cleaning user input
- Exercise 3: Writing tests for a function
- Exercise 4: Logging the cleaning process

**Homework**

- Homework 1: Analyzing a real web server log (60 points)
- Homework 2: Write a reliable little tool (40 points)

---

### Lesson 7: pandas I — Series, DataFrame, Reading and Selecting Data

📓 Notebook: `notebooks/L07_pandas_read_select.ipynb` (teacher edition: `teacher/L07_pandas_read_select_solutions.ipynb`)

**Class pacing**: objects and reading 35 min → getting to know the data 15 min → selecting and filtering 35 min (with the Titanic case) → in-class exercises 35 min

**Learning goals**

1. Explain what a `Series` and a `DataFrame` are, and how they relate to NumPy arrays and Python dicts;
2. Read real data from various sources with `read_csv` (and its common parameters), `read_json` and `read_html`;
3. Get to know a new dataset quickly with `head` / `info` / `describe` / `value_counts`;
4. Select rows and columns with `[]`, `loc`, `iloc`, boolean conditions, `query`, `isin` and `between`, and set a meaningful index.

**Topics**

- The two core objects
- Read real data and "take a look"
- "Navigating" a DataFrame: selecting columns and rows

**Key examples**

- Real example: Titanic passenger data

**Data used**: NYC taxi trips (TLC sample), Titanic passengers, Palmer penguins, Restaurant tips, OWID CO2 emissions by country, 2001 US flight delays

**In-class exercises**

- Exercise 1: Data overview
- Exercise 2: Selecting and filtering
- Exercise 3: Titanic detective
- Exercise 4: Taxi data

**Homework**

- Homework 1: A first look at penguins (50 points)
- Homework 2: Find a dataset of your own (50 points)

---

### Lesson 8: pandas II — Modifying Data, Performance, Dates and Strings, Binning

📓 Notebook: `notebooks/L08_pandas_transform.ipynb` (teacher edition: `teacher/L08_pandas_transform_solutions.ipynb`)

**Class pacing**: modifying data 20 min → performance and NumPy 15 min → common methods 15 min → dates / binning / replacing 30 min → in-class exercises 40 min

**Learning goals**

1. Add, modify, rename and drop columns, avoid the "chained assignment" trap, and write pipelines with `assign`;
2. Explain why "vectorized > `apply` > `iterrows`", and move freely between pandas and NumPy;
3. Use common methods fluently: `value_counts`, `nlargest`, `sort_values`, the `.str` string methods, and write out CSV / JSON;
4. Handle date columns with `.dt`, bin with `cut` / `qcut`, and replace values with `map` / `replace` / `where`;
5. Turn a real dataset into a version that is ready for analysis and presentation.

**Topics**

- Modifying and adding data
- Speed: vectorized vs `apply` vs `iterrows`
- Working together with NumPy
- Common methods at a glance
- Date-time columns: the `.dt` accessor
- Binning: `cut` and `qcut`
- Replacing values: `map`, `replace`, `where`
- Real example: tidying the fuel-economy data into a metric, reader-friendly version

**Data used**: NYC taxi trips (TLC sample), Titanic passengers, Palmer penguins, Restaurant tips, Car fuel economy (UCI Auto MPG)

**In-class exercises**

- Exercise 1: Adding columns
- Exercise 2: Taxi time features
- Exercise 3: Titanic "titles"

**Homework**

- Homework 1: Processing the penguin data (40 points)
- Homework 2: Tidying a used-car listing (60 points)

---

### Lesson 9: Advanced pandas I — Grouping and Aggregating with groupby

📓 Notebook: `notebooks/L09_pandas_groupby.ipynb` (teacher edition: `teacher/L09_pandas_groupby_solutions.ipynb`)

**Class pacing**: basic grouping 25 min → agg 20 min → transform / filter 25 min → time grouping and top-N 15 min → in-class exercises 35 min

**Learning goals**

1. Describe an analysis question in terms of "split → apply → combine";
2. Group by one or more columns with `groupby` and compute statistics such as `sum`, `mean`, `size`, `count` and `nunique`;
3. Compute several measures at once with **named aggregation** in `agg`, including custom functions;
4. Tell apart `agg` (one row per group), `transform` (keeps the original number of rows) and `filter` (keep / drop whole groups), and use them for real problems such as "share within group", "rank within group" and "fill missing values with the group average";
5. Group by time (`resample`, `pd.Grouper`) and take the top N in each group.

**Topics**

- Split → apply → combine
- `agg`: several measures at once
- `transform`: a result as long as the original table
- `filter`: keep or drop whole groups by a group condition
- Top N per group
- Grouping by time

**Data used**: NYC taxi trips (TLC sample), Titanic passengers, Restaurant tips, OECD health spending & life expectancy, OWID CO2 emissions by country

**In-class exercises**

- Exercise 1: Titanic group statistics
- Exercise 2: Shares within each borough
- Exercise 3: Growth in health spending
- Exercise 4: Only zones with enough data

**Homework**

- Homework 1: Digging into the tips data (50 points)
- Homework 2: Global CO2 emissions analysis (50 points)

---

### Lesson 10: Advanced pandas II — MultiIndex, Reshaping and Pivot Tables

📓 Notebook: `notebooks/L10_pandas_reshape_pivot.ipynb` (teacher edition: `teacher/L10_pandas_reshape_pivot_solutions.ipynb`)

**Class pacing**: MultiIndex 20 min → stack / unstack 20 min → pivot_table / crosstab 25 min → melt / pivot 15 min → in-class exercises 40 min

**Learning goals**

1. Understand a MultiIndex and select from it with `loc`, `xs`, `swaplevel` and `sort_index`;
2. Tell "long" tables from "wide" tables, and convert between them with `stack` / `unstack` and `melt` / `pivot`;
3. Build Excel-style pivot tables with `pivot_table` (several values, several aggregations, total rows);
4. Build a contingency table of two categorical variables with `crosstab`, and convert it to row / column percentages;
5. Turn analysis results into reports "the boss can understand".

**Topics**

- Long tables vs wide tables
- MultiIndex
- `unstack` and `stack`
- `pivot_table`: pivot tables
- `crosstab`: contingency tables
- `melt` and `pivot`: wide ↔ long

**Data used**: NYC taxi trips (TLC sample), Titanic passengers, Monthly airline passengers, OECD health spending & life expectancy

**In-class exercises**

- Exercise 1: Airline seasonality
- Exercise 2: Selecting from a MultiIndex
- Exercise 3: A Titanic report
- Exercise 4: Wide table to long table

**Homework**

- Homework 1: A health spending and life expectancy report (50 points)
- Homework 2: A taxi operations dashboard (50 points)

---

### Lesson 11: Advanced pandas III — Merging and Concatenating (merge, join, concat)

📓 Notebook: `notebooks/L11_pandas_merge_concat.ipynb` (teacher edition: `teacher/L11_pandas_merge_concat_solutions.ipynb`)

**Class pacing**: merge basics 30 min → quality checks 15 min → real-data merge case 25 min → concat 15 min → in-class exercises 35 min

**Learning goals**

1. Explain why data is stored in separate tables, and the difference between "fact tables" and "dimension tables";
2. Merge tables on one or more keys with `merge`, and tell inner / left / right / outer apart;
3. Check merge quality with `indicator` and `validate`, spotting "orphan records" and "row explosions";
4. Deal with "the same thing called different names" in real data, and watch out for units and definitions;
5. Stack several files / tables with `concat`, and merge on the index with `join`.

**Topics**

- Today's data: a small online shop
- Merging: `merge`
- Real example: merging country data from two sources
- Concatenating: `concat`

**Data used**: NYC taxi trips (TLC sample), OECD health spending & life expectancy, OWID CO2 emissions by country

**In-class exercises**

- Exercise 1: Find the problem data
- Exercise 2: An order report
- Exercise 3: Merging on two keys

**Homework**

- Homework 1: Merging a school's grade tables (50 points)
- Homework 2: Adding weather to the taxi data (50 points)

---

### Lesson 12: Data Cleaning I — Missing Values, Duplicates, Wrong Values and Outliers

📓 Notebook: `notebooks/L12_cleaning_missing_duplicates.ipynb` (teacher edition: `teacher/L12_cleaning_missing_duplicates_solutions.ipynb`)

**Class pacing**: data check-up 15 min → missing values 35 min → duplicates 15 min → types and categories 15 min → outliers 15 min → in-class exercises 25 min

**Learning goals**

1. Give a dataset a systematic "check-up": missing values, duplicates, wrong types, inconsistent values, outliers;
2. Recognize disguised missing values (`"N/A"`, `"-"`, `-999`, empty strings) and turn them all into `NaN`;
3. Choose a strategy for missing values that fits the situation (drop, fill with a constant, fill with a statistic, fill by group) and justify it;
4. Find and handle duplicate records (exact duplicates, duplicates on key columns);
5. Fix types with `to_numeric` / `to_datetime`, and standardize categories with string methods;
6. Find outliers with the IQR rule and z-scores, and tell "errors" apart from "real extreme values".

**Topics**

- Today's data: very realistic dirty data
- Data check-up checklist
- Disguised missing values
- Missing values: understand first, then handle
- Duplicates
- Standardizing categories and formats
- Outliers
- Write the cleaning process as a function

**Key examples**

- Real example: suspicious trips in the taxi data

**Data used**: NYC taxi trips (TLC sample), Titanic passengers, Palmer penguins, Car fuel economy (UCI Auto MPG), UCI raw auto data

**In-class exercises**

- Exercise 1: Missing values in the Titanic data
- Exercise 2: Cleaning a survey
- Exercise 3: Checking for outliers

**Homework**

- Homework 1: A cleaning report for the fuel-economy data (50 points)
- Homework 2: Your data, your cleaning (50 points)

---

### Lesson 13: Data Cleaning II — Large Datasets and Filling Gaps in Time Series

📓 Notebook: `notebooks/L13_cleaning_large_timeseries.ipynb` (teacher edition: `teacher/L13_cleaning_large_timeseries_solutions.ipynb`)

**Class pacing**: large files 45 min → completing and filling time series 45 min → in-class exercises 30 min

**Learning goals**

1. Estimate how much memory a dataset takes, and shrink it with `usecols`, `dtype`, `category` and `downcast`;
2. Read files too big for memory in pieces with `chunksize`, summarizing as you go;
3. Store large data in Parquet format and understand why it's faster and smaller than CSV;
4. Find "invisible" gaps in a time series (missing dates, "false zeros"), and fill in the dates with `asfreq` / `reindex`;
5. Choose between `ffill`, `bfill` and `interpolate` (and the `limit` parameter) based on what the data means;
6. Smooth "weekly report" style data with `resample` and `rolling`.

**Topics**

- Today's data: global COVID-19 data (Our World in Data)
- Peek first, then read everything
- Read everything at once: how much memory does it take?
- Four ways to make data smaller
- Reading in chunks: what if the file is bigger than memory?
- Parquet: the format of choice for big data
- "Invisible gaps" in time series
- Filling: `ffill`, `bfill`, `interpolate`
- Small tricks for adding and removing data

**Data used**: OWID global COVID-19 data (98 MB), Seattle daily weather, Monthly tech stock prices

**In-class exercises**

- Exercise 1: Saving memory
- Exercise 2: Averaging in chunks
- Exercise 3: Filling gaps in the Seattle weather

**Homework**

- Homework 1: Comparing COVID in the G7 (60 points)
- Homework 2: Gaps in stock price data (40 points)

---

### Lesson 14: Matplotlib I — NumPy Polynomials, Function Plots, Line Charts and Scatter Plots

📓 Notebook: `notebooks/L14_matplotlib_basics.ipynb` (teacher edition: `teacher/L14_matplotlib_basics_solutions.ipynb`)

**Class pacing**: Figure / Axes 15 min → polynomials and function plots 30 min → line charts 20 min → scatter plots and fitting 20 min → in-class exercises 35 min

**Learning goals**

1. Understand Matplotlib's two core objects, the `Figure` (canvas) and the `Axes` (coordinate system), and use the recommended "object-oriented" style;
2. Generate data with NumPy to plot functions, and create, evaluate, find roots of, differentiate and fit polynomials with `np.polynomial.Polynomial`;
3. Draw well-formed line charts and scatter plots: title, axis labels, legend, grid, colours, line styles, markers, transparency;
4. Plot trends from real data, add fitted curves and annotations, and set up fonts so any text displays correctly;
5. Save high-resolution images for reports and slides.

**Topics**

- How Matplotlib is organized: Figure and Axes
- Plotting functions with NumPy
- NumPy polynomials: `np.polynomial.Polynomial`
- Line charts: showing trends
- Scatter plots: showing the relationship between two variables
- Saving images

**Key examples**

- Real example: fitting a "profit curve" with a polynomial
- Real example: health spending per person by country (with annotations)

**Data used**: NYC taxi trips (TLC sample), Car fuel economy (UCI Auto MPG), Monthly airline passengers, OECD health spending & life expectancy, OWID CO2 emissions by country

**In-class exercises**

- Exercise 1: Polynomial basics
- Exercise 2: Fitting a trend to the airline data
- Exercise 3: A taxi scatter plot

**Homework**

- Homework 1: Global CO2 emission trends (50 points)
- Homework 2: The risks of polynomial extrapolation (30 points)
- Homework 3: Chart critique (20 points)

---

### Lesson 15: Matplotlib II — Bar Charts, Pie Charts, Histograms, Box Plots, Layout and Customization

📓 Notebook: `notebooks/L15_matplotlib_charts_layout.ipynb` (teacher edition: `teacher/L15_matplotlib_charts_layout_solutions.ipynb`)

**Class pacing**: choosing charts 10 min → bar charts 25 min → pie charts 10 min → histograms and box plots 25 min → layout and customization 20 min → in-class exercises 30 min

**Learning goals**

1. Choose a suitable chart type for the question (comparison / composition / distribution / relationship / trend);
2. Draw single, grouped, stacked and horizontal bar charts, with values labelled on the bars;
3. Draw pie and donut charts, and know when **not** to use a pie chart;
4. Show distributions with histograms and box plots, and read a box plot's five numbers and outliers;
5. Lay out multiple subplots with `subplots` and `GridSpec`, customize tick formats, colours and style sheets, and produce charts ready to drop into a report.

**Topics**

- Choosing the right chart
- Bar charts
- Pie and donut charts
- Histograms: how values are distributed
- Box plots: five numbers in one picture
- Laying out multiple subplots
- Customizing the details

**Data used**: NYC taxi trips (TLC sample), Titanic passengers, Palmer penguins, Restaurant tips

**In-class exercises**

- Exercise 1: A grouped bar chart of penguins
- Exercise 2: Histogram + box plot combo
- Exercise 3: Fix a "bad chart"

**Homework**

- Homework 1: A Titanic infographic (50 points)
- Homework 2: Your data, your charts (50 points)

---

### Lesson 16: Seaborn I — Distribution Plots and Relational Plots

📓 Notebook: `notebooks/L16_seaborn_distribution_relational.ipynb` (teacher edition: `teacher/L16_seaborn_distribution_relational_solutions.ipynb`)

**Class pacing**: the Seaborn idea 15 min → distribution plots 40 min → relational plots 35 min → in-class exercises 30 min

**Learning goals**

1. Describe how Seaborn relates to Matplotlib, and Seaborn's core idea: **long table + mappings** (`x`, `y`, `hue`, `size`, `style`);
2. Show and compare distributions with `histplot`, `kdeplot`, `ecdfplot` and `rugplot`, and understand parameters such as `stat`, `common_norm` and `multiple`;
3. Show the relationship between two variables with `scatterplot` and `lineplot`, and understand the confidence interval `lineplot` computes automatically;
4. Make **faceted plots** (split into several subplots by category) with `displot` and `relplot`;
5. Tell "axes-level functions" from "figure-level functions", and know how to customize each.

**Topics**

- Why Seaborn?
- Distribution plots
- Relational plots
- Axes-level vs figure-level functions

**Data used**: NYC taxi trips (TLC sample), Palmer penguins, Restaurant tips, Car fuel economy (UCI Auto MPG), Diamond prices, Monthly airline passengers, OECD health spending & life expectancy, OWID CO2 emissions by country, fMRI brain imaging experiment

**In-class exercises**

- Exercise 1: Comparing distributions
- Exercise 2: Faceting with `displot`
- Exercise 3: Relational plots

**Homework**

- Homework 1: Analyzing diamond prices (50 points)
- Homework 2: World development trends (50 points)

---

### Lesson 17: Seaborn II — Categorical Plots, Joint Plots, Pair Plots, Heat Maps and Customization

📓 Notebook: `notebooks/L17_seaborn_categorical_advanced.ipynb` (teacher edition: `teacher/L17_seaborn_categorical_advanced_solutions.ipynb`)

**Class pacing**: counts and means 20 min → comparing distributions 25 min → several variables 25 min → customization 15 min → in-class exercises 35 min

**Learning goals**

1. Compare counts and averages across categories with `countplot`, `barplot` and `pointplot`, and understand what the error bars mean;
2. Compare group distributions with `boxplot`, `violinplot`, `stripplot`, `swarmplot` and `boxenplot`, and combine them;
3. Facet categorical plots with `catplot`;
4. Explore the relationships among two or more variables with `jointplot` and `pairplot`; show correlation matrices and pivot tables with `heatmap`;
5. Customize charts with themes (style / context), palettes and Matplotlib methods, producing report charts in a consistent style.

**Topics**

- Counts and averages
- Comparing distributions
- Relationships among several variables
- Customization: themes, context, palettes

**Data used**: NYC taxi trips (TLC sample), Titanic passengers, Palmer penguins, Restaurant tips, Car fuel economy (UCI Auto MPG), Diamond prices, Monthly airline passengers

**In-class exercises**

- Exercise 1: Categorical plots of the tips data
- Exercise 2: The EDA trio
- Exercise 3: A faceted categorical plot of taxis

**Homework**

- Homework 1: A complete EDA report on the Titanic (60 points)
- Homework 2: A chart template with a consistent style (40 points)

---

### Lesson 18: Intro to Machine Learning I — scikit-learn and Regression

📓 Notebook: `notebooks/L18_ml_regression.ipynb` (teacher edition: `teacher/L18_ml_regression_solutions.ipynb`)

**Class pacing**: concepts 15 min → a first model 25 min → feature handling and Pipeline 25 min → overfitting and cross-validation 20 min → in-class exercises 35 min

**Learning goals**

1. Explain what machine learning is, and tell supervised learning (regression, classification) from unsupervised learning;
2. Master scikit-learn's uniform workflow: **prepare X / y → split into training and test sets → `fit` → `predict` → evaluate**;
3. Evaluate regression models with MAE, RMSE and R², and compare them against a "baseline model";
4. Handle categorical features (one-hot encoding) and numeric features (standardization) with `Pipeline` and `ColumnTransformer`;
5. Understand overfitting, and compare linear regression, polynomial regression, decision trees and random forests with cross-validation;
6. Interpret models: linear regression coefficients and random forest feature importances.

**Topics**

- What is machine learning?
- A first model: predicting diamond prices
- Evaluating regression models
- Using more features: what about categorical variables?
- Overfitting and model complexity
- Cross-validation: a more reliable evaluation

**Data used**: NYC taxi trips (TLC sample), Car fuel economy (UCI Auto MPG), Diamond prices

**In-class exercises**

- Exercise 1: Predicting fuel economy
- Exercise 2: Try another model
- Exercise 3: Draw a residual plot

**Homework**

- Homework 1: A taxi fare estimator (60 points)
- Homework 2: Questions to think about (40 points)

---

### Lesson 19: Intro to Machine Learning II — Classification, Model Evaluation and Clustering

📓 Notebook: `notebooks/L19_ml_classification.ipynb` (teacher edition: `teacher/L19_ml_classification_solutions.ipynb`)

**Class pacing**: a first classifier 20 min → evaluation metrics 30 min → tuning and thresholds 20 min → clustering 20 min → in-class exercises 30 min

**Learning goals**

1. Solve classification problems with logistic regression, decision trees and random forests, and understand "predicted probabilities" and "thresholds";
2. Read a confusion matrix, compute and explain accuracy, precision, recall, F1 and ROC-AUC, and know when accuracy is misleading;
3. Chain missing-value imputation, encoding and a model with `Pipeline`, and tune it with `GridSearchCV`;
4. Choose a classification threshold based on business costs;
5. Cluster without labels using K-Means, choosing the number of clusters with the silhouette score and the "elbow method";
6. Save a trained model and turn it into a callable function.

**Topics**

- A classification problem: who survived the Titanic?
- Evaluating classification models
- More models: decision trees and random forests
- Tuning: `GridSearchCV`
- Choosing a threshold: bringing in business costs
- Unsupervised learning: K-Means clustering
- From model to application: saving and calling

**Data used**: Titanic passengers, Palmer penguins, IBM telecom customer churn

**In-class exercises**

- Exercise 1: Classifying penguin species
- Exercise 2: Precision and recall
- Exercise 3: Tuning a tree

**Homework**

- Homework 1: Predicting customer churn (60 points)
- Homework 2: Final project proposal (40 points)

---

### Lesson 20: Capstone Project Presentations

📓 Notebook: `notebooks/L20_capstone_project.ipynb` (teacher edition: `teacher/L20_capstone_project_solutions.ipynb`)

**Learning goals**

1. A clear, answerable research question;
2. Data source (link) and data description (what one row is, what the key columns mean);
3. Data cleaning: handle at least 3 kinds of issues (missing, duplicates, types, outliers, formats…), with a reason for each step;
4. Analysis: use at least two of `groupby` / `pivot_table` / `merge`;
5. Visualization: at least 5 charts and at least 3 chart types, all with takeaway titles, axis labels and units;
6. Conclusions: 3–5 key points, each backed by numbers, plus a discussion of limitations;
7. (Bonus) A machine learning model, compared against a baseline, with the results explained.

**Topics**

- Project requirements
- Rubric (100 points)
- Recommended data sources
- FAQ
- Project info
- Research question
- Data
- Data health check
- Data cleaning
- Exploratory analysis and visualization
- (Optional) Modeling
- Conclusions

**Data used**: OECD health spending & life expectancy, OWID CO2 emissions by country

---

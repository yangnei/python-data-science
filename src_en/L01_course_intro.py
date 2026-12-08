# %% md
# Lesson 1: Course Kickoff — Getting Started with Colab and a Preview of the Data Science Workflow

**Learning goals**: by the end of this lesson you should be able to

1. Describe what this course covers, how it is assessed, and the basic data science workflow;
2. Use Google Colab fluently: code and text cells, shortcuts, the runtime, installing libraries, uploading and saving files;
3. Follow a real case study (New York taxi trips) through the full pipeline "read data → clean → analyze → plot → draw conclusions", and see where each later lesson fits in that pipeline;
4. Learn to "change a parameter, look at the result" in analysis code someone else wrote, and build the habit of checking as you go.

**Class pacing (about 2 hours)**: course intro 15 min → Colab demo 25 min → end-to-end case demo 45 min → in-class exercises 25 min → wrap-up 10 min

> The case-study code in this lesson uses tools we only cover properly later. You don't need to understand every line now; focus on the **workflow** and **what problem each step solves**.

# %% md
## 0. What does this course cover?

A typical data science workflow:

```
Ask a question → get data → clean and tidy → explore → visualize → model → tell the story (report conclusions)
```

| Stage | Lessons | Tools |
|---|---|---|
| Numerical computing | Lessons 2–4 | NumPy |
| Engineering toolbox | Lessons 5–6 | time, datetime, csv, json, re, logging, ipytest |
| Tabular analysis | Lessons 7–11 | pandas |
| Data cleaning | Lessons 12–13 | pandas |
| Visualization | Lessons 14–17 | Matplotlib, Seaborn |
| Intro to AI applications | Lessons 18–19 | scikit-learn |
| Final project | Lesson 20 | Everything |

**Suggested grading**: homework 40% + per-lesson quizzes 20% + final project 40%.

# %% md
## 1. Google Colab quick start

Colab is Google's free online Jupyter notebook: open it in a browser and write Python, with nothing to install.

**Two kinds of cells**

- **Code cell**: write Python; press `Shift + Enter` to run it and move to the next cell
- **Text cell**: write Markdown notes, with headings, lists, tables and formulas (for example $E = mc^2$)

**Common shortcuts** (press `Ctrl + M`, then a letter; on a Mac use `Cmd + M`)

| Action | Shortcut |
|---|---|
| Run the current cell | `Shift + Enter` |
| Insert a code cell below | `Ctrl + M`, `B` |
| Insert a code cell above | `Ctrl + M`, `A` |
| Delete the current cell | `Ctrl + M`, `D` |
| Code cell ↔ text cell | `Ctrl + M`, `M` / `Y` |

**Runtime**: your code runs on a temporary Google machine.

- Variables stay in memory until you "restart the runtime";
- After a long idle period it disconnects, and **your variables and uploaded files are lost**;
- Before handing in homework, use "Runtime → Restart and run all" to make sure the notebook runs from top to bottom without errors.

**Saving**: `File → Save a copy in Drive`; otherwise your changes are not saved to your own Google Drive.

# %%
# In Colab, lines starting with ! run shell commands; lines starting with % are "magic commands"
!python --version
%pip list 2>/dev/null | grep -i -E "^(numpy|pandas|matplotlib|seaborn|scikit-learn) "

# %%
# See what files are in the current folder (uploaded files show up here)
import os
print(os.getcwd())
print(os.listdir("."))

# %% md
**Three ways to upload files**

1. Click the 📁 icon on the left and drag files in (they disappear when the runtime disconnects);
2. Use code: `from google.colab import files; files.upload()`;
3. Mount Google Drive (files are kept long term):

```python
from google.colab import drive
drive.mount('/content/drive')
# Afterwards you can read /content/drive/MyDrive/your_file.csv
```

> The next two code cells only work in Colab; anywhere else they report that Colab is unavailable, which is expected.

# %%
try:
    from google.colab import drive   # noqa: F401
    IN_COLAB = True
except ImportError:
    IN_COLAB = False
print("Running in Colab:", IN_COLAB)

# %% md
## 2. End-to-end case study: one month of New York taxis

**Business questions** (imagine you are an analyst at a ride-hailing company):

1. How far does a typical NYC taxi trip go, and how much does it cost?
2. Which hours of the day are busiest?
3. How do passengers pay? Is tipping related to the payment method?
4. Between which areas (boroughs) are trips most common?

Data: Seaborn's public `taxis` dataset, about 6,400 real trips from March 2019 (a sample of the open data published by the NYC Taxi & Limousine Commission, TLC).

### Step 1: Get the data (covered in Lesson 7)

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

#@include cjk_font
sns.set_theme(style="whitegrid", font=CN_FONT, rc={"axes.unicode_minus": False})

taxis = pd.read_csv("https://raw.githubusercontent.com/mwaskom/seaborn-data/master/taxis.csv",
                    parse_dates=["pickup", "dropoff"])
print(taxis.shape)
taxis.head()

# %% md
### Step 2: Get to know the data (Lesson 7)

First look at each column's type and missing values, then at the distributions of the numeric columns.

# %%
taxis.info()

# %%
taxis.describe().round(2)

# %% md
**Observations**: the minimum `distance` is 0 and the maximum `fare` is very high, so there may be bad records; columns such as `payment` and `pickup_zone` have a few missing values. These are all problems for the "cleaning" stage.

### Step 3: Clean the data (Lessons 12–13)

# %%
before = len(taxis)
taxis = taxis.dropna(subset=["payment", "pickup_borough", "dropoff_borough"])
taxis = taxis[(taxis["distance"] > 0) & (taxis["fare"] > 0)]
taxis["duration_min"] = (taxis["dropoff"] - taxis["pickup"]).dt.total_seconds() / 60
taxis = taxis[taxis["duration_min"].between(1, 180)]
print(f"{before} rows before cleaning, {len(taxis)} after, {before - len(taxis)} removed")

# %% md
### Step 4: Build new measures (Lessons 2–4, 8)

# %%
taxis["hour"] = taxis["pickup"].dt.hour
taxis["weekday"] = taxis["pickup"].dt.day_name()
taxis["speed_mph"] = taxis["distance"] / (taxis["duration_min"] / 60)
taxis["tip_pct"] = np.where(taxis["fare"] > 0, taxis["tip"] / taxis["fare"] * 100, np.nan)
taxis[["distance", "duration_min", "speed_mph", "fare", "tip", "tip_pct"]].describe().round(1)

# %% md
### Step 5: Analyze (Lessons 9–11)

**Question 1: how far, and how much?** The median is more robust than the mean (extreme values don't move it).

# %%
print("Median trip distance:", taxis["distance"].median(), "miles")
print("Median trip duration:", round(taxis["duration_min"].median(), 1), "minutes")
print("Median fare: $", taxis["fare"].median())

# %% md
**Question 2: which hours are busiest?**

# %%
by_hour = taxis.groupby("hour").agg(trips=("fare", "size"), avg_speed=("speed_mph", "mean")).round(1)
by_hour.sort_values("trips", ascending=False).head(5)

# %% md
**Question 3: payment method and tips**

# %%
taxis.groupby("payment").agg(trips=("fare", "size"),
                             avg_tip=("tip", "mean"),
                             median_tip_pct=("tip_pct", "median")).round(2)

# %% md
**Finding**: cash payments have almost no recorded tips. That does not necessarily mean cash passengers don't tip; **cash tips are usually not recorded by the system**. A good reminder: before interpreting data, find out how it was produced.

**Question 4: flows between areas**

# %%
pd.crosstab(taxis["pickup_borough"], taxis["dropoff_borough"], margins=True)

# %% md
### Step 6: Visualize (Lessons 14–17)

# %%
fig, axes = plt.subplots(1, 3, figsize=(16, 4))

by_hour["trips"].plot(kind="bar", ax=axes[0], color="steelblue")
axes[0].set(title="Trips started per hour", xlabel="Hour", ylabel="Trips")

sns.histplot(data=taxis, x="fare", bins=40, ax=axes[1])
axes[1].set(title="Fare distribution", xlabel="Fare ($)", xlim=(0, 80))

sns.scatterplot(data=taxis.sample(1500, random_state=0), x="distance", y="fare",
                hue="color", alpha=0.6, ax=axes[2])
axes[2].set(title="Distance vs fare", xlabel="Distance (miles)", ylabel="Fare ($)")
plt.tight_layout()
plt.show()

# %% md
> Tip: Colab's default font has no Chinese/CJK glyphs, so Step 1 also downloads a CJK font (`NotoSansSC`). You only need it when a chart contains Chinese text; English labels work without it.

### Step 7: Simple modeling (Lessons 18–19)

Fare and distance are almost a straight-line relationship. Fit a line and you can "predict" roughly what a trip will cost.

# %%
slope, intercept = np.polyfit(taxis["distance"], taxis["fare"], deg=1)
print(f"fare ≈ {intercept:.2f} + {slope:.2f} × distance")
for d in [1, 3, 10]:
    print(f"  {d} miles costs about ${intercept + slope * d:.2f}")

# %% md
### Step 8: Report the conclusions

A good conclusion **answers the original questions, gives numbers, and states the limitations**:

- A typical trip is about 1.6 miles and around 10 minutes, with a median fare of about $9;
- 6–7 pm is the busiest, the early morning the quietest, and average speed drops clearly at peak hours;
- Card-paying passengers tip a median of about 20%+ of the fare; cash tips are not recorded, so the two can't be compared directly;
- The vast majority of trips happen within Manhattan.
- Limitations: only one month of sampled data, so it doesn't represent the whole year; no weather or holiday information.

# %% md
---
## 🧪 In-class exercises

The focus of today's exercises is **getting comfortable with Colab, and learning to "change a little, run it, see what changes"**.

### Exercise 1: Colab operations

1. Insert a **text cell** below this one, write a level-3 heading "My notes", and below it list 3 things you learned today;
2. Insert a **code cell** below that and print how many rows `taxis` has;
3. Move that code cell to just after "Step 2", then move it back (use the arrows at the top right of the cell).

### Exercise 2: Change a parameter, look at the result

In the code cell below:

1. Change `color` to `"green"` and see how the median fare and median distance of green taxis (which mainly serve areas outside Manhattan) differ;
2. Change the condition to look only at **weekend** trips (`weekday` is `"Saturday"` or `"Sunday"`). Do the busiest hours change?

# %%
color = "yellow"
sub = taxis[taxis["color"] == color]
print(color, "trips:", len(sub), " median distance:", sub["distance"].median(), " median fare:", sub["fare"].median())

weekend = taxis[taxis["weekday"].isin(["Saturday", "Sunday"])]
print("Busiest 3 hours on weekends:", weekend["hour"].value_counts().head(3).index.tolist())
print("Busiest 3 hours all week:", taxis["hour"].value_counts().head(3).index.tolist())

# %% md
### Exercise 3: Ask your own question

Look at the column names of `taxis` and come up with **2** interesting questions this data could answer; write them in the text cell below. (For example: "Are trips from the airport more expensive?") Pick one and try to answer it by imitating the code above; for parts you can't write yet, describe your approach in words.

# %%
# BEGIN SOLUTION
# Reference: are trips that start at an airport more expensive?
airport = taxis["pickup_zone"].str.contains("Airport", na=False)
print(taxis.groupby(airport)["fare"].median().rename({True: "From airport", False: "Other"}))
# END SOLUTION

# %% md
*Write your questions and approach here:*

1.
2.

# %% md
---
## 📝 Homework

### Homework 1: Get comfortable with Colab (40 points)

1. "Save a copy in Drive" of this notebook and rename it `L01_your_name.ipynb`;
2. Add a text cell at the very top and write a short self-introduction in Markdown: one level-2 heading, one list, some **bold** text, one link and one formula;
3. Use `!pip install` to install a library that interests you (for example `emoji`), import it and run a one-line example;
4. Mount your Google Drive, create a `python2-course` folder in it, and save the `taxis` data there as a CSV (hint: `taxis.to_csv("/content/drive/MyDrive/python2-course/taxis.csv", index=False)`);
5. Finally "Restart and run all" and confirm there are no errors.

### Homework 2: Understand a case study (30 points)

Run "Step 1" through "Step 8" one by one. Under each step add a text cell and write a sentence or two: **what does this step do, and why is it needed?** When you hit a function you don't understand, hover over its name to see Colab's tooltip, or search the official documentation.

### Homework 3: Warm up for the final project (30 points)

The final project asks you to answer a question you care about using **real public data**. Please:

1. List 2 questions you would most like to answer with data (from work, study or daily life);
2. For each question, find a possible data source (suggestions: Kaggle Datasets, Our World in Data, government open-data portals, Statistics Canada);
3. Write down what "dirty" problems you expect that data to have.

# %% md
*Write your answers here:*

1.
2.
3.

# %% md
---
## Lesson summary

- Colab: code cells / text cells, `Shift + Enter` to run; the runtime disconnects, so "Restart and run all" before handing in; remember to save a copy.
- The data science workflow: **question → get → understand → clean → build measures → analyze → visualize → model → conclude**.
- Before reading conclusions, understand how the data was produced (e.g. cash tips are not recorded).

**Next lesson**: NumPy, the secret weapon that makes numerical work in Python dozens of times faster.

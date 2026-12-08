# %% md
# Lesson 15: Matplotlib II — Bar Charts, Pie Charts, Histograms, Box Plots, Layout and Customization

**Learning goals**: by the end of this lesson you should be able to

1. Choose a suitable chart type for the question (comparison / composition / distribution / relationship / trend);
2. Draw single, grouped, stacked and horizontal bar charts, with values labelled on the bars;
3. Draw pie and donut charts, and know when **not** to use a pie chart;
4. Show distributions with histograms and box plots, and read a box plot's five numbers and outliers;
5. Lay out multiple subplots with `subplots` and `GridSpec`, customize tick formats, colours and style sheets, and produce charts ready to drop into a report.

**Class pacing (about 2 hours)**: choosing charts 10 min → bar charts 25 min → pie charts 10 min → histograms and box plots 25 min → layout and customization 20 min → in-class exercises 30 min

# %%
import numpy as np
import pandas as pd
import matplotlib.ticker as mtick
#@include cjk_font
BASE = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/"
titanic = pd.read_csv(BASE + "titanic.csv")
taxis = pd.read_csv(BASE + "taxis.csv", parse_dates=["pickup", "dropoff"])
tips = pd.read_csv(BASE + "tips.csv")
peng = pd.read_csv(BASE + "penguins.csv").dropna()

# %% md
## 1. Choosing the right chart

| What you want to show | Recommended chart |
|---|---|
| **Comparison** of sizes across categories | Bar chart (horizontal when there are many categories or long names) |
| **Composition**: each part's share of the whole | Stacked bar chart; pie / donut chart (only with ≤ 5 categories) |
| **Distribution**: how values are spread, any outliers | Histogram, box plot, (Seaborn) violin plot |
| **Relationship**: whether two variables are related | Scatter plot |
| **Trend**: change over time | Line chart |

## 2. Bar charts

### 2.1 A basic bar chart + value labels

**Real example: Titanic survival rate by class**

# %%
rate = titanic.groupby("class")["survived"].mean().reindex(["First", "Second", "Third"])

fig, ax = plt.subplots(figsize=(6, 4))
bars = ax.bar(["First", "Second", "Third"], rate.values, color=["#2a6f97", "#61a5c2", "#a9d6e5"])
ax.bar_label(bars, labels=[f"{v:.0%}" for v in rate.values], padding=3)
ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
ax.set_ylim(0, 0.8)
ax.set_title("The higher the class, the higher the survival rate")
ax.spines[["top", "right"]].set_visible(False)      # remove the top and right frame for a cleaner look
plt.show()

# %% md
### 2.2 Horizontal bar charts: many categories, long names

**Real example: the 10 most common NYC taxi pickup zones**

# %%
top_zones = taxis["pickup_zone"].value_counts().head(10).sort_values()

fig, ax = plt.subplots(figsize=(8, 5))
ax.barh(top_zones.index, top_zones.values, color="tab:orange")
for i, v in enumerate(top_zones.values):
    ax.text(v + 3, i, str(v), va="center")
ax.set(title="The 10 pickup zones with the most trips (March 2019)", xlabel="Trips")
ax.spines[["top", "right"]].set_visible(False)
plt.show()

# %% md
### 2.3 Grouped bar charts

Matplotlib has no direct "grouped bar chart" function; compute each group's bar positions yourself (with NumPy):

# %%
pivot = titanic.pivot_table(index="class", columns="sex", values="survived").reindex(["First", "Second", "Third"])
x = np.arange(len(pivot))
width = 0.38

fig, ax = plt.subplots(figsize=(7, 4))
b1 = ax.bar(x - width / 2, pivot["female"], width, label="Women", color="#e07a5f")
b2 = ax.bar(x + width / 2, pivot["male"], width, label="Men", color="#3d405b")
ax.bar_label(b1, fmt="%.2f", padding=2); ax.bar_label(b2, fmt="%.2f", padding=2)
ax.set_xticks(x, ["First", "Second", "Third"])
ax.set(ylim=(0, 1.1), ylabel="Survival rate", title="In every class, women survived far more often than men")
ax.legend()
plt.show()

# %% md
> A quicker way: `pivot.plot(kind="bar", ax=ax)`. pandas has built-in plotting methods based on Matplotlib, handy for quick exploration.

### 2.4 Stacked bar charts: showing composition

**Real example: payment methods by taxi borough**

# %%
comp = pd.crosstab(taxis["pickup_borough"], taxis["payment"], normalize="index")

fig, ax = plt.subplots(figsize=(8, 4))
bottom = np.zeros(len(comp))
for col, color in zip(comp.columns, ["#457b9d", "#e9c46a"]):
    ax.bar(comp.index, comp[col], bottom=bottom, label=col, color=color)
    for i, (v, b) in enumerate(zip(comp[col], bottom)):
        ax.text(i, b + v / 2, f"{v:.0%}", ha="center", va="center", color="white", fontsize=10)
    bottom += comp[col].values
ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
ax.set_title("Payment methods by borough: credit cards dominate")
ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
plt.show()

# %% md
## 3. Pie and donut charts

A pie chart only suits: **few categories (≤ 5), showing "share of the whole", with clearly different parts**.

Human eyes compare angles and areas far less accurately than lengths, so a bar chart is usually better.

# %%
counts = titanic["embark_town"].value_counts()

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
axes[0].pie(counts, labels=counts.index, autopct="%1.1f%%", startangle=90,
            colors=["#264653", "#2a9d8f", "#e9c46a"], wedgeprops=dict(edgecolor="white"))
axes[0].set_title("Pie chart: port of embarkation")

axes[1].pie(counts, labels=counts.index, autopct="%1.1f%%", startangle=90, pctdistance=0.8,
            colors=["#264653", "#2a9d8f", "#e9c46a"], wedgeprops=dict(width=0.4, edgecolor="white"))
axes[1].text(0, 0, f"{counts.sum()}\npassengers", ha="center", va="center", fontsize=12)
axes[1].set_title("Donut chart: room for the total in the middle")
plt.show()

# %% md
**A bad example**: a pie chart of 10 zones tells you almost nothing:

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
z = taxis["pickup_zone"].value_counts().head(10)
axes[0].pie(z, labels=z.index, textprops={"fontsize": 7})
axes[0].set_title("Bad: a pie of 10 categories is hard to compare")
axes[1].barh(z.index[::-1], z.values[::-1])
axes[1].set_title("Better: the same data as a bar chart")
plt.tight_layout()
plt.show()

# %% md
## 4. Histograms: how values are distributed

`ax.hist(data, bins=n_bins)`. Too few bins hide the shape and too many look "noisy"; 20–50 is common.

**Real example: the distribution of taxi fares**

# %%
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, b in zip(axes, [5, 30, 200]):
    ax.hist(taxis["fare"], bins=b, color="tab:blue", edgecolor="white")
    ax.set(title=f"bins = {b}", xlim=(0, 80), xlabel="Fare ($)")
plt.tight_layout()
plt.show()

# %% md
The fare distribution is **right-skewed** (the long tail is on the right): most trips are cheap and a few long trips are expensive. For right-skewed data, **mean > median**.

# %%
fig, ax = plt.subplots(figsize=(8, 4))
ax.hist(taxis["fare"], bins=60, range=(0, 80), color="lightgray", edgecolor="white")
ax.axvline(taxis["fare"].mean(), color="red", linestyle="--", label=f"Mean {taxis['fare'].mean():.1f}")
ax.axvline(taxis["fare"].median(), color="blue", label=f"Median {taxis['fare'].median():.1f}")
ax.set(title="Right-skewed: a few expensive trips pull the mean up", xlabel="Fare ($)", ylabel="Trips")
ax.legend()
plt.show()

# %% md
### Overlaying several histograms: comparing groups

# %%
fig, ax = plt.subplots(figsize=(8, 4))
for sp, color in zip(peng["species"].unique(), ["tab:orange", "tab:purple", "tab:green"]):
    ax.hist(peng.loc[peng["species"] == sp, "flipper_length_mm"], bins=20, alpha=0.5, label=sp, color=color)
ax.set(title="Flipper lengths of the three species barely overlap", xlabel="Flipper length (mm)", ylabel="Penguins")
ax.legend()
plt.show()

# %% md
## 5. Box plots: five numbers in one picture

```
   outlier o
          ─┬─  upper whisker: the largest value ≤ Q3 + 1.5×IQR
           │
        ┌──┴──┐ Q3 (75th percentile)
        │     │
        ├─────┤ median
        │     │
        └──┬──┘ Q1 (25th percentile)       IQR = Q3 − Q1
           │
          ─┴─  lower whisker: the smallest value ≥ Q1 − 1.5×IQR
```

Box plots are great for **comparing the distributions of several groups side by side**.

**Real example: tip percentage by day of the week**

# %%
tips["tip_pct"] = tips["tip"] / tips["total_bill"] * 100
days = ["Thur", "Fri", "Sat", "Sun"]
data = [tips.loc[tips["day"] == d, "tip_pct"] for d in days]

fig, ax = plt.subplots(figsize=(8, 4.5))
bp = ax.boxplot(data, tick_labels=["Thu", "Fri", "Sat", "Sun"], patch_artist=True, widths=0.5)
for patch, c in zip(bp["boxes"], ["#a8dadc", "#a8dadc", "#457b9d", "#457b9d"]):
    patch.set_facecolor(c)
ax.set(title="The median tip is about 15% every day; weekends are more spread out", ylabel="Tip as % of bill")
ax.grid(axis="y", alpha=0.3)
plt.show()

# %%
# Where do the numbers in a box plot come from?
s = tips.loc[tips["day"] == "Sun", "tip_pct"]
q1, med, q3 = s.quantile([0.25, 0.5, 0.75])
iqr = q3 - q1
print(f"Q1={q1:.1f}, median={med:.1f}, Q3={q3:.1f}, IQR={iqr:.1f}")
print("Outliers:", s[(s > q3 + 1.5 * iqr) | (s < q1 - 1.5 * iqr)].round(1).tolist())

# %% md
## 6. Laying out multiple subplots

- `plt.subplots(rows, cols, figsize=…, sharex=True, sharey=True)`
- `axes` is a 2-D array; take one with `axes[0, 1]`; `axes.flat` iterates over them one by one
- Irregular layouts: `fig.add_gridspec` or `plt.subplot_mosaic`
- `fig.suptitle` for an overall title; `plt.tight_layout()` / `layout="constrained"` adjust spacing automatically

**Real example: a one-page "taxi operations overview"**

# %%
taxis["hour"] = taxis["pickup"].dt.hour
fig, axd = plt.subplot_mosaic([["trend", "trend", "pay"],
                               ["hist", "box", "pay"]],
                              figsize=(14, 7), layout="constrained")

daily = taxis.set_index("pickup").resample("D")["fare"].size()
axd["trend"].plot(daily.index, daily.values, marker="o", markersize=3)
axd["trend"].set(title="Trips per day", ylabel="Trips")

pay = taxis["payment"].value_counts()
axd["pay"].pie(pay, labels=pay.index, autopct="%1.0f%%", wedgeprops=dict(width=0.4))
axd["pay"].set_title("Payment method")

axd["hist"].hist(taxis["distance"], bins=40, range=(0, 20), color="tab:green", edgecolor="white")
axd["hist"].set(title="Trip distance distribution", xlabel="Miles")

boroughs = taxis["pickup_borough"].dropna().unique()
axd["box"].boxplot([taxis.loc[taxis["pickup_borough"] == b, "fare"] for b in boroughs],
                   tick_labels=boroughs, showfliers=False)
axd["box"].set(title="Fares by borough (outliers hidden)", ylabel="US$")

fig.suptitle("NYC taxi operations overview, March 2019", fontsize=16)
fig.savefig("taxi_dashboard.png", dpi=150)
plt.show()

# %% md
## 7. Customizing the details

### 7.1 Tick formats

| Need | Syntax |
|---|---|
| Percentages | `ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))` |
| Thousands separators | `mtick.StrMethodFormatter("{x:,.0f}")` |
| Currency | `mtick.FuncFormatter(lambda v, _: f"${v:,.0f}")` |
| Dates | `import matplotlib.dates as mdates; ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))` |
| Tick spacing | `ax.xaxis.set_major_locator(mtick.MultipleLocator(5))` |

### 7.2 Style sheets

`plt.style.available` lists all built-in styles; `with plt.style.context("ggplot"):` applies one to a single block of code.

# %%
print(plt.style.available[:10])

fig, axes = plt.subplots(1, 3, figsize=(15, 3.5))
for ax_, style in zip(axes, ["default", "ggplot", "fivethirtyeight"]):
    with plt.style.context(style):
        plt.rcParams["font.family"] = CN_FONT
        f, a = plt.subplots(figsize=(5, 3))
        a.bar(["A", "B", "C"], [3, 5, 2])
        a.set_title(f"Style: {style}")
        f.canvas.draw()
        img = np.asarray(f.canvas.buffer_rgba())
        plt.close(f)
    ax_.imshow(img); ax_.axis("off")
plt.rcParams["font.family"] = CN_FONT
plt.show()

# %% md
### 7.3 A chart "ready for the report": from default to polished

# %%
monthly = taxis.groupby(taxis["pickup"].dt.day_name())["total"].sum().reindex(
    ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"])
day_labels = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
axes[0].bar(monthly.index, monthly.values)
axes[0].set_title("Default")

ax = axes[1]
colors = ["#bbbbbb"] * 7
colors[int(np.argmax(monthly.values))] = "#d62828"
bars = ax.bar(day_labels, monthly.values, color=colors, width=0.6)
ax.bar_label(bars, labels=[f"${v / 1000:.1f}k" for v in monthly.values], padding=3, fontsize=9)
ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda v, _: f"${v / 1000:.0f}k"))
ax.spines[["top", "right", "left"]].set_visible(False)
ax.tick_params(left=False)
ax.grid(axis="y", alpha=0.3)
ax.set_title(f"{day_labels[int(np.argmax(monthly.values))]} brings in the most revenue", loc="left", fontsize=14, fontweight="bold")
ax.text(0, 1.02, "NYC taxis, March 2019: total revenue by weekday (including tips and tolls)", transform=ax.transAxes,
        fontsize=9, color="gray")
plt.tight_layout()
plt.show()

# %% md
The polished version does these things: a **conclusion as the title**, a subtitle naming the data source, colour used to **highlight what matters**, values labelled directly on the bars, unnecessary frames and ticks removed, and a consistent currency format.

# %% md
---
## 🧪 In-class exercises

### Exercise 1: A grouped bar chart of penguins

Draw a grouped bar chart: the x axis shows the three islands (`island`), with one bar per species (`species`) on each island showing how many penguins there are, labelled with numbers. Where an island has no penguins of a species, the bar height is 0. Make the title state your finding.

# %%
# BEGIN SOLUTION
ct = pd.crosstab(peng["island"], peng["species"])
x = np.arange(len(ct)); w = 0.27
fig, ax = plt.subplots(figsize=(8, 4.5))
for i, sp in enumerate(ct.columns):
    b = ax.bar(x + (i - 1) * w, ct[sp], w, label=sp)
    ax.bar_label(b, padding=2)
ax.set_xticks(x, ct.index)
ax.set(title="Gentoo live only on Biscoe, Chinstrap only on Dream, Adelie on all three", ylabel="Penguins")
ax.legend()
plt.show()
# END SOLUTION

# %% md
### Exercise 2: Histogram + box plot combo

Make a 1-row, 2-column figure comparing the fares (`fare`) of Titanic **survivors** and **victims**:

1. Left: the two groups' fare histograms overlaid (`alpha=0.5`, x axis limited to 0–200);
2. Right: the two groups' box plots side by side (outliers hidden with `showfliers=False`), with the y axis formatted in dollars;
3. Add an overall title. What is your conclusion?

# %%
# BEGIN SOLUTION
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
for val, lab, c in [(1, "Survived", "tab:green"), (0, "Died", "tab:red")]:
    axes[0].hist(titanic.loc[titanic["survived"] == val, "fare"], bins=40, range=(0, 200), alpha=0.5, label=lab, color=c)
axes[0].legend(); axes[0].set(xlabel="Fare", ylabel="Passengers", title="Fare distribution")
axes[1].boxplot([titanic.loc[titanic["survived"] == 1, "fare"], titanic.loc[titanic["survived"] == 0, "fare"]],
                tick_labels=["Survived", "Died"], showfliers=False)
axes[1].yaxis.set_major_formatter(mtick.FuncFormatter(lambda v, _: f"${v:.0f}"))
axes[1].set_title("Fare box plots")
fig.suptitle("Survivors generally paid higher fares (linked to class)")
plt.tight_layout(); plt.show()
# END SOLUTION

# %% md
### Exercise 3: Fix a "bad chart"

The chart below has many problems. Find at least 4 of them and draw an improved version.

# %%
bad = tips.groupby("day")["total_bill"].mean()
fig, ax = plt.subplots(figsize=(5, 3))
ax.bar(bad.index, bad.values, color=["red", "green", "blue", "yellow"])
ax.set_ylim(15, 22)
plt.show()

# %% md
*List of problems:*

1.
2.
3.
4.

# %%
# BEGIN SOLUTION
# Problems: the y axis doesn't start at 0, exaggerating differences; meaningless, garish colours; no title or axis labels; weekdays in alphabetical order; no value labels
good = tips.groupby("day")["total_bill"].mean().reindex(["Thur", "Fri", "Sat", "Sun"])
fig, ax = plt.subplots(figsize=(7, 4))
b = ax.bar(["Thu", "Fri", "Sat", "Sun"], good.values, color="#457b9d")
ax.bar_label(b, fmt="$%.1f", padding=2)
ax.set(ylim=(0, 25), ylabel="Average bill ($)", title="Average bills are slightly higher at the weekend")
ax.spines[["top", "right"]].set_visible(False)
plt.show()
# END SOLUTION

# %% md
---
## 📝 Homework

### Homework 1: A Titanic infographic (50 points)

Use `subplot_mosaic` or `GridSpec` to make a 2×3 "Titanic passenger overview" infographic containing at least:

1. Number of passengers in each class (bar chart, with numbers);
2. Survival rate by sex × class (grouped bar chart);
3. Age distribution (histogram, with the mean and median marked);
4. Fares by class (box plot, log scale);
5. Composition by port of embarkation (donut chart);
6. One chart of your own choosing.

Requirements: an overall title, a conclusion-style title on every subplot, a consistent colour scheme, saved as a 300 dpi PNG.

# %%
# BEGIN SOLUTION
fig, axd = plt.subplot_mosaic([["count", "surv", "age"], ["fare", "port", "family"]],
                              figsize=(16, 9), layout="constrained")
order = ["First", "Second", "Third"]; cn = ["First", "Second", "Third"]
cnt = titanic["class"].value_counts().reindex(order)
b = axd["count"].bar(cn, cnt.values, color="#457b9d"); axd["count"].bar_label(b)
axd["count"].set_title("More than half the passengers were in third class")
pv = titanic.pivot_table(index="class", columns="sex", values="survived").reindex(order)
x = np.arange(3)
axd["surv"].bar(x - 0.2, pv["female"], 0.4, label="Women", color="#e07a5f")
axd["surv"].bar(x + 0.2, pv["male"], 0.4, label="Men", color="#3d405b")
axd["surv"].set_xticks(x, cn); axd["surv"].legend(); axd["surv"].set_title("Women survived far more often than men")
age = titanic["age"].dropna()
axd["age"].hist(age, bins=30, color="#a8dadc", edgecolor="white")
axd["age"].axvline(age.mean(), color="red", ls="--", label=f"Mean {age.mean():.1f}")
axd["age"].axvline(age.median(), color="blue", label=f"Median {age.median():.1f}")
axd["age"].legend(); axd["age"].set_title("Most passengers were aged 20–40")
axd["fare"].boxplot([titanic.loc[titanic["class"] == c, "fare"].clip(lower=1) for c in order], tick_labels=cn)
axd["fare"].set_yscale("log"); axd["fare"].set_title("First-class fares were about 10× third-class fares")
pc = titanic["embark_town"].value_counts()
axd["port"].pie(pc, labels=pc.index, autopct="%1.0f%%", wedgeprops=dict(width=0.4))
axd["port"].set_title("Over 70% boarded at Southampton")
fam = titanic.assign(family=titanic["sibsp"] + titanic["parch"]).groupby("family")["survived"].mean()
axd["family"].plot(fam.index, fam.values, marker="o"); axd["family"].set(xlabel="Relatives aboard", title="Survival was highest with 1–3 relatives aboard")
fig.suptitle("Overview of the Titanic's 891 passengers", fontsize=18)
fig.savefig("titanic_infographic.png", dpi=300)
plt.show()
# END SOLUTION

# %% md
### Homework 2: Your data, your charts (50 points)

Using the data you chose yourself (Lessons 7 and 12 homework), make 3 charts of different types (from bar / stacked / histogram / box / pie / scatter / line). For each chart:

1. First write down the question this chart answers;
2. Explain why you chose this chart type;
3. A conclusion-style title, axis labels, units and the data source;
4. "Polish" at least one chart (highlight what matters, remove clutter, label values directly).

# %% md
---
## Lesson summary

- Choosing charts: comparison → bar; composition → stacked bar / pie with few categories; distribution → histogram / box plot; relationship → scatter; trend → line.
- Bar charts: `bar` / `barh`; grouped with x offsets; stacked with `bottom=`; label values with `bar_label`.
- Pie charts: only with few categories; donut with `wedgeprops=dict(width=...)`.
- Histograms show shape (skew, multiple peaks); box plots compare several groups side by side (Q1, median, Q3, whiskers, outliers).
- Layout: `subplots`, `subplot_mosaic`, `layout="constrained"`, `suptitle`; customizing: `ticker` formatters, style sheets, removing frames, highlighting.

**Next lesson**: Seaborn, statistical charts in one line of code, with grouping and faceting built in.

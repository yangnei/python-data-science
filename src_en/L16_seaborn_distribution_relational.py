# %% md
# Lesson 16: Seaborn I — Distribution Plots and Relational Plots

**Learning goals**: by the end of this lesson you should be able to

1. Describe how Seaborn relates to Matplotlib, and Seaborn's core idea: **long table + mappings** (`x`, `y`, `hue`, `size`, `style`);
2. Show and compare distributions with `histplot`, `kdeplot`, `ecdfplot` and `rugplot`, and understand parameters such as `stat`, `common_norm` and `multiple`;
3. Show the relationship between two variables with `scatterplot` and `lineplot`, and understand the confidence interval `lineplot` computes automatically;
4. Make **faceted plots** (split into several subplots by category) with `displot` and `relplot`;
5. Tell "axes-level functions" from "figure-level functions", and know how to customize each.

**Class pacing (about 2 hours)**: the Seaborn idea 15 min → distribution plots 40 min → relational plots 35 min → in-class exercises 30 min

# %%
import numpy as np
import pandas as pd
#@include cjk_font
import seaborn as sns
sns.set_theme(style="whitegrid", font=CN_FONT, rc={"axes.unicode_minus": False})
print("seaborn", sns.__version__)

# %% md
## 1. Why Seaborn?

Seaborn is built on top of Matplotlib and specializes in **statistical charts**:

| | Matplotlib | Seaborn |
|---|---|---|
| Input | Arrays | **DataFrame + column names** |
| Colouring by group | Write a loop yourself | One parameter: `hue="column"` |
| Statistical computation | Do it yourself (binning, means, confidence intervals) | Done automatically |
| Appearance | Needs tweaking | Good by default |
| Fine control | ✅ Strong | Done through Matplotlib |

Compare: last lesson the "flipper length distribution of three penguin species" took a loop; in Seaborn it's one line:

# %%
peng = sns.load_dataset("penguins")          # equivalent to pd.read_csv(".../penguins.csv")
sns.histplot(data=peng, x="flipper_length_mm", hue="species")
plt.show()

# %% md
### The core of Seaborn: "mapping" columns to visual elements

| Parameter | Maps to | Example |
|---|---|---|
| `x`, `y` | Position | `x="bill_length_mm"` |
| `hue` | Colour | `hue="species"` |
| `size` | Point size | `size="body_mass_g"` |
| `style` | Point shape / line style | `style="sex"` |
| `col`, `row` | Split into several subplots (figure-level functions only) | `col="island"` |

The data needs to be a **long table** (one observation per row); `melt` from Lesson 10 is very useful here.

## 2. Distribution plots

### 2.1 Histograms with `histplot`

Important parameters:

- `bins` / `binwidth`: number of bins / bin width
- `stat`: `"count"` (default), `"percent"`, `"density"` (area sums to 1), `"probability"`
- `multiple`: how to arrange several groups: `"layer"` (overlaid), `"stack"`, `"dodge"` (side by side), `"fill"` (filled, to see proportions)
- `common_norm=False`: normalize each group separately (important when group sizes differ a lot)
- `kde=True`: add a smooth curve
- `log_scale=True`: log scale

# %%
fig, axes = plt.subplots(2, 2, figsize=(13, 8))
for ax, m in zip(axes.flat, ["layer", "stack", "dodge", "fill"]):
    sns.histplot(data=peng, x="body_mass_g", hue="species", multiple=m, bins=20, ax=ax)
    ax.set_title(f'multiple="{m}"')
plt.tight_layout()
plt.show()

# %% md
**Real example: diamond prices** (prices, carats, cut, colour and clarity of about 54,000 diamonds). Prices span a huge range (a few hundred to nearly $20,000), so a log scale shows them more clearly.

# %%
diamonds = sns.load_dataset("diamonds")
print(diamonds.shape)

fig, axes = plt.subplots(1, 2, figsize=(14, 4))
sns.histplot(data=diamonds, x="price", ax=axes[0])
axes[0].set_title("Linear scale: extremely right-skewed")
sns.histplot(data=diamonds, x="price", log_scale=True, kde=True, ax=axes[1])
axes[1].set_title("Log scale: two 'peaks' appear")
plt.show()

# %% md
### 2.2 Kernel density estimates with `kdeplot`

A KDE estimates the shape of a distribution with a **smooth curve**, which is better than a histogram for **overlaying several groups**.

- `bw_adjust`: amount of smoothing (smaller is "jumpier", larger is smoother)
- `fill=True`: fill the area
- `common_norm=False`: the area under each group's curve is 1

# %%
fig, axes = plt.subplots(1, 3, figsize=(16, 4))
for ax, bw in zip(axes, [0.3, 1, 3]):
    sns.kdeplot(data=peng, x="flipper_length_mm", hue="species", fill=True, bw_adjust=bw, ax=ax)
    ax.set_title(f"bw_adjust = {bw}")
plt.tight_layout()
plt.show()

# %% md
**Real example: does a better diamond cut mean a higher price?**

# %%
fig, ax = plt.subplots(figsize=(10, 4.5))
sns.kdeplot(data=diamonds, x="price", hue="cut", log_scale=True, common_norm=False, ax=ax)
ax.set_title("Surprise: the best cut (Ideal) clusters at low prices")
plt.show()

# %% md
This is a classic **Simpson's paradox**-style trap: Ideal-cut diamonds tend to be **smaller in carat**, and carat is the main driver of price. Before comparing prices, control for carat (we check this with a scatter plot below).

### 2.3 Empirical cumulative distributions with `ecdfplot`

An ECDF answers "what share of the data is ≤ x?" It needs no choice of bins or bandwidth, **no tuning at all**, and is very clear when comparing several groups.

# %%
taxis = sns.load_dataset("taxis")
fig, ax = plt.subplots(figsize=(9, 4.5))
sns.ecdfplot(data=taxis, x="distance", hue="color", ax=ax)
ax.set(xlim=(0, 15), title="Green taxi trips are longer: half of them exceed about 2 miles", xlabel="Distance (miles)", ylabel="Cumulative share")
ax.axhline(0.5, color="gray", linestyle=":")
plt.show()

# %% md
### 2.4 Two-dimensional distributions

For the joint distribution of two numeric variables, `histplot(x=, y=)` draws a 2-D histogram (heat cells) and `kdeplot(x=, y=)` draws contours. With many points (tens of thousands) these are clearer than a scatter plot.

# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
sns.histplot(data=diamonds, x="carat", y="price", bins=60, log_scale=(False, True), cmap="mako", ax=axes[0])
axes[0].set_title("2-D histogram: carat vs price")
sns.kdeplot(data=peng, x="bill_length_mm", y="bill_depth_mm", hue="species", ax=axes[1])
axes[1].set_title("2-D KDE: bill shapes of the three species")
plt.show()

# %% md
### 2.5 The figure-level function `displot`: faceting in one call

`displot` can draw all the distribution plots above (`kind="hist"/"kde"/"ecdf"`) and supports splitting into subplots with `col` / `row`.

# %%
g = sns.displot(data=peng, x="flipper_length_mm", hue="sex", col="species",
                kind="kde", fill=True, height=3.5, aspect=1.1)
g.set_axis_labels("Flipper length (mm)", "Density")
g.set_titles("{col_name}")
g.figure.suptitle("Within every species, males have longer flippers", y=1.05)
plt.show()

# %% md
## 3. Relational plots

### 3.1 Scatter plots with `scatterplot`

# %%
mpg = sns.load_dataset("mpg").dropna()
fig, ax = plt.subplots(figsize=(9, 5.5))
sns.scatterplot(data=mpg, x="horsepower", y="mpg", hue="origin", size="weight",
                sizes=(20, 200), alpha=0.6, ax=ax)
ax.set(title="More horsepower, worse mileage; Japanese cars cluster at low power and high efficiency", xlabel="Horsepower", ylabel="Fuel economy (mpg)")
ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
plt.show()

# %% md
**Back to the diamond question**: once carat is controlled for, are better-cut diamonds really more expensive?

# %%
sub = diamonds[diamonds["carat"].between(0.9, 1.1)]
fig, axes = plt.subplots(1, 2, figsize=(15, 5))
sns.scatterplot(data=diamonds.sample(5000, random_state=0), x="carat", y="price", hue="cut",
                alpha=0.5, s=10, ax=axes[0])
axes[0].set(yscale="log", title="Price is driven mainly by carat")
sns.kdeplot(data=sub, x="price", hue="cut", common_norm=False, ax=axes[1])
axes[1].set_title("Only 0.9–1.1 carats: the better the cut, the further right the prices")
plt.show()

# %% md
### 3.2 Line plots with `lineplot`: automatic aggregation + confidence interval

When one x has **several y values**, `lineplot` automatically draws a line through the **mean** with a shaded **95% confidence interval** (computed by bootstrap, as in Lesson 4).

- `errorbar=("ci", 95)`: confidence interval (default)
- `errorbar="sd"`: standard deviation (describes how spread out the data is)
- `errorbar=None`: draw nothing
- `estimator="median"`: use the median instead

**Real example: airline passengers**. Each year has 12 months, and `lineplot` averages each year automatically:

# %%
flights = sns.load_dataset("flights")
fig, axes = plt.subplots(1, 2, figsize=(15, 4.5))
sns.lineplot(data=flights, x="year", y="passengers", ax=axes[0])
axes[0].set_title("Average passengers per year (shading = 95% confidence interval)")
sns.lineplot(data=flights, x="year", y="passengers", errorbar="sd", ax=axes[1])
axes[1].set_title("Shading = ±1 standard deviation (month-to-month variation)")
plt.show()

# %%
fig, ax = plt.subplots(figsize=(11, 5))
sns.lineplot(data=flights, x="month", y="passengers", hue="year", palette="viridis", marker="o", ax=ax)
ax.set_title("Every year peaks in July and August")
ax.legend(ncol=2, bbox_to_anchor=(1.02, 1), loc="upper left")
plt.show()

# %% md
**Real example: a brain-imaging (fMRI) experiment**. The `fmri` dataset records signals over time from two brain regions in 14 subjects under two kinds of events. Each time point has data from 14 people, and `lineplot` automatically computes the mean and confidence interval:

# %%
fmri = sns.load_dataset("fmri")
print(fmri.head())
fig, ax = plt.subplots(figsize=(10, 5))
sns.lineplot(data=fmri, x="timepoint", y="signal", hue="event", style="region", ax=ax)
ax.set(title="The signal peaks about 5 s after the stimulus (stim); the parietal region responds more strongly", xlabel="Time point (s)", ylabel="Signal")
plt.show()

# %% md
### 3.3 The figure-level function `relplot`: relational plots + facets

`relplot(kind="scatter"/"line", col=, row=)`

# %%
health = sns.load_dataset("healthexp")
g = sns.relplot(data=health, x="Spending_USD", y="Life_Expectancy", hue="Country",
                kind="line", sort=False, marker="o", markersize=3, height=5, aspect=1.4)
g.set_axis_labels("Health spending per person (US$)", "Life expectancy (years)")
g.figure.suptitle("Spending more ≠ living longer: the USA is the clear exception", y=1.02)
plt.show()

# %%
g = sns.relplot(data=taxis, x="distance", y="fare", col="pickup_borough", col_wrap=2,
                hue="payment", alpha=0.4, height=3.5, aspect=1.3)
g.set(xlim=(0, 25), ylim=(0, 90))
g.set_titles("Pickup borough: {col_name}")
plt.show()

# %% md
## 4. Axes-level vs figure-level functions

| | Axes-level | Figure-level |
|---|---|---|
| Examples | `histplot`, `kdeplot`, `scatterplot`, `lineplot` | `displot`, `relplot`, `catplot`, `jointplot`, `pairplot` |
| Where it draws | On one `ax`, which you can pass with `ax=` | Creates the whole figure itself |
| Facets `col`/`row` | ❌ | ✅ |
| Controlling size | `plt.subplots(figsize=...)` | `height=`, `aspect=` |
| Titles / axis labels | `ax.set(...)` | `g.set_axis_labels`, `g.set_titles`, `g.figure.suptitle` |
| Returns | `Axes` | A `FacetGrid` or similar object (`g.axes` is the array of subplots) |

**Rule of thumb**: to combine with other charts → axes-level; to split into subplots by category → figure-level.

# %% md
---
## 🧪 In-class exercises

### Exercise 1: Comparing distributions

Using `tips = sns.load_dataset("tips")`:

1. Draw a histogram of `total_bill` coloured by `time` (Lunch / Dinner), with `stat="density"`, `common_norm=False` and a KDE curve;
2. Draw an ECDF of `tip` coloured by `day`;
3. Put the two charts side by side, each with a title. What is your conclusion?

# %%
tips = sns.load_dataset("tips")
# BEGIN SOLUTION
fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
sns.histplot(data=tips, x="total_bill", hue="time", stat="density", common_norm=False, kde=True, ax=axes[0])
axes[0].set_title("Dinner bills are higher overall than lunch bills")
sns.ecdfplot(data=tips, x="tip", hue="day", ax=axes[1])
axes[1].set_title("Weekend (Sat/Sun) tips sit further to the right")
plt.show()
# END SOLUTION

# %% md
### Exercise 2: Faceting with `displot`

Using `diamonds`, draw a `displot`: x is `price` (log scale), `kind="hist"`, split into 7 subplots by `color` (diamond colour grades D–J) (`col="color", col_wrap=4`), each 2.5 high. Write your finding as the overall title (hint: D is the best colour).

# %%
# BEGIN SOLUTION
g = sns.displot(data=diamonds, x="price", col="color", col_wrap=4, log_scale=True, height=2.5, kind="hist")
g.figure.suptitle("Worse colour grades (J) have more expensive diamonds, because large diamonds often have poorer colour", y=1.04)
plt.show()
# END SOLUTION

# %% md
### Exercise 3: Relational plots

Using `mpg`:

1. Draw a `lineplot`: x is `model_year`, y is `mpg`, coloured by `origin`, showing the 95% confidence interval. Make the title a conclusion;
2. Draw a `relplot`: x is `weight`, y is `acceleration`, coloured by `cylinders`, with one column per `origin`.

# %%
# BEGIN SOLUTION
fig, ax = plt.subplots(figsize=(9, 4.5))
sns.lineplot(data=mpg, x="model_year", y="mpg", hue="origin", ax=ax)
ax.set(title="After the 1970s oil crises, cars everywhere became more fuel-efficient", xlabel="Model year (19xx)", ylabel="mpg")
plt.show()
g = sns.relplot(data=mpg, x="weight", y="acceleration", hue="cylinders", col="origin", palette="flare", height=3.5)
plt.show()
# END SOLUTION

# %% md
---
## 📝 Homework

### Homework 1: Analyzing diamond prices (50 points)

You're a data analyst at an online jeweller, and your boss asks: "What determines the price of a diamond?" Answer with Seaborn (at least 4 charts):

1. The overall distribution of price (choose a suitable scale and chart type);
2. The relationship between carat and price (too many points: consider a 2-D histogram, or sampling + transparency);
3. After controlling for carat (e.g. only 0.95–1.05 carats), how do `cut`, `color` and `clarity` each affect price? (KDE or ECDF, `common_norm=False`)
4. Use `relplot` facets to show the carat vs price relationship for each `clarity`;
5. Write a conclusion of about 100 words for your boss (no jargon).

# %%
# BEGIN SOLUTION
fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
sns.histplot(data=diamonds, x="price", log_scale=True, kde=True, ax=axes[0]); axes[0].set_title("Price distribution (log)")
sns.histplot(data=diamonds, x="carat", y="price", bins=80, log_scale=(True, True), cmap="rocket_r", ax=axes[1])
axes[1].set_title("Bigger carats, higher prices (roughly a power law)")
plt.show()
one = diamonds[diamonds["carat"].between(0.95, 1.05)]
fig, axes = plt.subplots(1, 3, figsize=(18, 4.5))
for ax, col in zip(axes, ["cut", "color", "clarity"]):
    sns.ecdfplot(data=one, x="price", hue=col, ax=ax); ax.set_title(f"Around 1 carat: {col}")
plt.show()
g = sns.relplot(data=diamonds.sample(8000, random_state=1), x="carat", y="price", col="clarity", col_wrap=4,
                height=2.6, alpha=0.3, s=8)
g.set(yscale="log")
plt.show()
# END SOLUTION

# %% md
### Homework 2: World development trends (50 points)

Using the OWID CO2 data (used in Lesson 14 homework) or your own data:

1. Pick 6–8 countries and use `relplot(kind="line")` to draw the path over time of GDP per person (`gdp / population`) against emissions per person (`sort=False`, like the health spending chart above);
2. Use `displot` to draw the distribution of emissions per person across countries in 2022 (log scale), marking where China, the USA, Canada and India sit (`ax.axvline` + text);
3. Both charts need conclusion-style titles. Do you see an "environmental Kuznets curve" (rise, then fall)?

# %%
# BEGIN SOLUTION
co2 = pd.read_csv("https://raw.githubusercontent.com/owid/co2-data/master/owid-co2-data.csv",
                  usecols=["country", "year", "iso_code", "gdp", "population", "co2_per_capita"])
sel = ["United States", "United Kingdom", "Germany", "China", "India", "Canada", "Japan", "Brazil"]
d = co2[co2["country"].isin(sel) & (co2["year"] >= 1960)].dropna().assign(gdp_pc=lambda x: x["gdp"] / x["population"])
g = sns.relplot(data=d, x="gdp_pc", y="co2_per_capita", hue="country", kind="line", sort=False, height=5, aspect=1.5)
g.set(xscale="log"); g.set_axis_labels("GDP per person (log)", "Emissions per person (tonnes)")
g.figure.suptitle("Emissions per person in rich countries rose, then fell", y=1.02)
plt.show()
y22 = co2[(co2["year"] == 2022) & co2["iso_code"].notna() & ~co2["iso_code"].str.startswith("OWID", na=False)].dropna(subset=["co2_per_capita"])
g = sns.displot(data=y22, x="co2_per_capita", log_scale=True, kde=True, height=4, aspect=2)
ax = g.ax
for name in ["China", "United States", "Canada", "India"]:
    v = y22.loc[y22["country"] == name, "co2_per_capita"].item()
    ax.axvline(v, color="red", linestyle=":"); ax.text(v, ax.get_ylim()[1] * 0.9, name, rotation=90)
plt.show()
# END SOLUTION

# %% md
---
## Lesson summary

- Seaborn = DataFrame + column mappings (`x`, `y`, `hue`, `size`, `style`), with the statistics computed automatically.
- Distributions: `histplot` (`stat`, `multiple`, `common_norm`, `log_scale`), `kdeplot` (`bw_adjust`, `fill`), `ecdfplot` (no tuning needed), 2-D `histplot` / `kdeplot`.
- Relationships: `scatterplot`; `lineplot` aggregates automatically and draws confidence intervals (`errorbar=`).
- The figure-level `displot` / `relplot` support `col` and `row` facets, sized with `height` and `aspect`.
- Before comparing, ask "is there a confounder?" (diamond cut vs carat).

**Next lesson**: Seaborn II — charts for categorical data (bar, count, box, violin), joint plots, pair plots, heat maps, and customizing themes and colours.

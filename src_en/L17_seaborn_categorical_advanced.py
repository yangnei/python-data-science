# %% md
# Lesson 17: Seaborn II — Categorical Plots, Joint Plots, Pair Plots, Heat Maps and Customization

**Learning goals**: by the end of this lesson you should be able to

1. Compare counts and averages across categories with `countplot`, `barplot` and `pointplot`, and understand what the error bars mean;
2. Compare group distributions with `boxplot`, `violinplot`, `stripplot`, `swarmplot` and `boxenplot`, and combine them;
3. Facet categorical plots with `catplot`;
4. Explore the relationships among two or more variables with `jointplot` and `pairplot`; show correlation matrices and pivot tables with `heatmap`;
5. Customize charts with themes (style / context), palettes and Matplotlib methods, producing report charts in a consistent style.

**Class pacing (about 2 hours)**: counts and means 20 min → comparing distributions 25 min → several variables 25 min → customization 15 min → in-class exercises 35 min

# %%
import numpy as np
import pandas as pd
#@include cjk_font
import seaborn as sns
sns.set_theme(style="whitegrid", font=CN_FONT, rc={"axes.unicode_minus": False})

titanic = sns.load_dataset("titanic")
tips = sns.load_dataset("tips")
peng = sns.load_dataset("penguins").dropna()
taxis = sns.load_dataset("taxis")
diamonds = sns.load_dataset("diamonds")

# %% md
## 1. Counts and averages

### 1.1 `countplot`: how many in each category

# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
sns.countplot(data=titanic, x="class", hue="alive", ax=axes[0])
axes[0].set_title("Survivors / victims in each class")
order = taxis["pickup_borough"].value_counts().index
sns.countplot(data=taxis, y="pickup_borough", order=order, hue="color", ax=axes[1])
axes[1].set_title("Manhattan accounts for the vast majority of trips (sorted by count)")
plt.tight_layout(); plt.show()

# %% md
### 1.2 `barplot`: each category's average + error bars

`barplot` does **not** draw the raw values; it computes the **mean** of each group (`estimator=`), and the black vertical line is the 95% confidence interval (`errorbar=`).

⚠️ A long error bar = the group has few samples or varies a lot, so its mean isn't very reliable.

# %%
fig, axes = plt.subplots(1, 3, figsize=(17, 4.5))
sns.barplot(data=titanic, x="class", y="survived", hue="sex", ax=axes[0])
axes[0].set(title="Survival rate (mean + 95% confidence interval)", ylabel="Survival rate")
sns.barplot(data=tips, x="day", y="tip", estimator="median", errorbar=None, ax=axes[1])
axes[1].set_title("Median tip (no error bars)")
for c in axes[1].containers:
    axes[1].bar_label(c, fmt="$%.2f")
sns.barplot(data=taxis, x="fare", y="payment", errorbar="sd", ax=axes[2])
axes[2].set_title("Average fare ± 1 standard deviation")
plt.tight_layout(); plt.show()

# %% md
### 1.3 `pointplot`: just the change in means, and interactions

Points and lines instead of bars, ideal for seeing **interaction effects**: whether one factor's effect changes with another (whether the lines are parallel).

# %%
fig, ax = plt.subplots(figsize=(8, 4.5))
sns.pointplot(data=titanic, x="class", y="survived", hue="who", dodge=0.3, ax=ax)
ax.set_title("Over 80% of first- and second-class children survived, versus about 40% in third class")
plt.show()

# %% md
## 2. Comparing distributions

| Chart | What it shows | Good for |
|---|---|---|
| `boxplot` | Five-number summary + outliers | Comparing many groups side by side |
| `violinplot` | KDE shape (+ a box inside) | Seeing the shape (multiple peaks, skew) |
| `stripplot` | Every raw data point (jittered) | Small datasets |
| `swarmplot` | Raw points, spread so they don't overlap | Up to a few hundred points |
| `boxenplot` | An "enhanced box plot" with more quantiles | Large datasets (tens of thousands of rows) |

# %%
fig, axes = plt.subplots(2, 2, figsize=(14, 9))
sns.boxplot(data=peng, x="species", y="body_mass_g", hue="sex", ax=axes[0, 0])
axes[0, 0].set_title("boxplot")
sns.violinplot(data=peng, x="species", y="body_mass_g", hue="sex", split=True, inner="quart", ax=axes[0, 1])
axes[0, 1].set_title("violinplot (split=True, one sex on each side)")
sns.stripplot(data=peng, x="species", y="body_mass_g", hue="sex", dodge=True, alpha=0.6, ax=axes[1, 0])
axes[1, 0].set_title("stripplot")
sns.swarmplot(data=peng, x="species", y="body_mass_g", hue="sex", dodge=True, size=3, ax=axes[1, 1])
axes[1, 1].set_title("swarmplot")
plt.tight_layout(); plt.show()

# %% md
### Combining: box plot + raw points

A common approach in reports: the box plot gives the summary, and semi-transparent points on top show the sample size and the details.

# %%
fig, ax = plt.subplots(figsize=(9, 5))
order = ["Thur", "Fri", "Sat", "Sun"]
sns.boxplot(data=tips, x="day", y="total_bill", order=order, color="lightgray", showfliers=False, ax=ax)
sns.stripplot(data=tips, x="day", y="total_bill", order=order, hue="time", alpha=0.6, ax=ax)
ax.set_title("Friday has very few samples (only 19 tables), so be cautious")
plt.show()

# %% md
### Large datasets: `boxenplot`

# %%
fig, ax = plt.subplots(figsize=(11, 4.5))
sns.boxenplot(data=diamonds, x="clarity", y="price", order=["I1", "SI2", "SI1", "VS2", "VS1", "VVS2", "VVS1", "IF"], ax=ax)
ax.set(yscale="log", title="Higher clarity, lower median price? Carat strikes again (high-clarity diamonds tend to be smaller)")
plt.show()

# %% md
### `catplot`: the faceted version of categorical plots

`catplot(kind="strip"/"swarm"/"box"/"violin"/"boxen"/"point"/"bar"/"count", col=, row=)`

# %%
g = sns.catplot(data=titanic, x="class", y="age", hue="sex", col="alive", kind="violin",
                split=True, inner="quart", height=4, aspect=1.2)
g.set_titles("{col_name}")
g.figure.suptitle("Age by class, split by survival: victims were mostly young and middle-aged men", y=1.04)
plt.show()

# %% md
## 3. Relationships among several variables

### 3.1 `jointplot`: a two-variable relationship + each variable's distribution

# %%
g = sns.jointplot(data=peng, x="bill_length_mm", y="bill_depth_mm", hue="species", height=6)
g.figure.suptitle("Bill length and depth clearly separate the three penguin species", y=1.02)
plt.show()

# %%
g = sns.jointplot(data=diamonds, x="carat", y="price", kind="hex", height=6, color="#4c72b0")
g.ax_joint.set(xlim=(0, 3))
plt.show()

# %%
g = sns.jointplot(data=tips, x="total_bill", y="tip", kind="reg", height=6)
g.figure.suptitle("Bigger bills, bigger tips (with regression line and confidence band)", y=1.02)
plt.show()

# %% md
### 3.2 `pairplot`: every pair of numeric variables

The "first chart" of exploratory data analysis (EDA): the diagonal shows each variable's distribution, and the other cells are pairwise scatter plots.

# %%
g = sns.pairplot(peng, hue="species", corner=True, height=2.2,
                 vars=["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"])
plt.show()

# %% md
### 3.3 `heatmap`: a matrix shown as colour

**Correlation matrix**: the strength of the linear relationship between each pair of variables (−1 to 1).

# %%
mpg = sns.load_dataset("mpg").dropna()
corr = mpg.select_dtypes("number").corr()
mask = np.triu(np.ones_like(corr, dtype=bool))      # show only the lower triangle, avoiding repetition

fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, square=True, ax=ax)
ax.set_title("Fuel economy is strongly negatively correlated with weight, displacement, horsepower and cylinders")
plt.show()

# %% md
⚠️ Correlation ≠ causation. And the correlation coefficient measures only **linear** relationships; in Lesson 14 weight and fuel economy actually had a curved relationship.

**A pivot-table heat map**: the airline data from Lesson 10.

# %%
fl = sns.load_dataset("flights").pivot(index="month", columns="year", values="passengers")
fig, ax = plt.subplots(figsize=(11, 6))
sns.heatmap(fl, annot=True, fmt="d", cmap="YlGnBu", linewidths=0.5, cbar_kws={"label": "thousands"}, ax=ax)
ax.set_title("Colour shows it at a glance: growth every year, busiest in summer")
plt.show()

# %% md
## 4. Customization: themes, context, palettes

### 4.1 `style` and `context`

- `style`: background and grid: `"whitegrid"`, `"darkgrid"`, `"white"`, `"dark"`, `"ticks"`
- `context`: overall scaling: `"paper"` < `"notebook"` (default) < `"talk"` < `"poster"` (use `talk` for slides)
- `sns.despine()`: removes the top and right frame

# %%
fig, axes = plt.subplots(1, 4, figsize=(18, 3.5))
for ax, st in zip(axes, ["whitegrid", "darkgrid", "white", "ticks"]):
    with sns.axes_style(st):
        sub = fig.add_subplot(ax.get_subplotspec())
        ax.remove()
        sns.boxplot(data=tips, x="day", y="tip", ax=sub)
        sub.set_title(st)
sns.set_theme(style="whitegrid", font=CN_FONT, rc={"axes.unicode_minus": False})
plt.tight_layout(); plt.show()

# %% md
### 4.2 Palettes

Three kinds of palette, chosen by data type:

| Type | Used for | Examples |
|---|---|---|
| **Qualitative** | Unordered categories (countries, species) | `"deep"`, `"Set2"`, `"tab10"`, `"colorblind"` |
| **Sequential** | Small to large (years, amounts) | `"viridis"`, `"rocket"`, `"Blues"`, `"YlGnBu"` |
| **Diverging** | Has a midpoint (positive/negative, correlations) | `"RdBu_r"`, `"vlag"`, `"coolwarm"` |

`"colorblind"` is friendly to colour-blind readers and recommended for formal reports.

# %%
for name in ["deep", "colorblind", "Set2", "viridis", "rocket", "RdBu_r"]:
    sns.palplot(sns.color_palette(name, 8))
    plt.title(name, loc="left")
plt.show()

# %%
# Use a dict to give each category a fixed colour, so "the same category is always the same colour" throughout a report
species_colors = {"Adelie": "#ff7f0e", "Chinstrap": "#9467bd", "Gentoo": "#2ca02c"}
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
sns.scatterplot(data=peng, x="flipper_length_mm", y="body_mass_g", hue="species", palette=species_colors, ax=axes[0])
sns.boxplot(data=peng, x="species", y="bill_length_mm", hue="species", palette=species_colors, legend=False, ax=axes[1])
sns.despine()
plt.show()

# %% md
### 4.3 A "report-grade" Seaborn chart

After Seaborn draws, what you get back is a Matplotlib `Axes`, so every customization from Lesson 15 still works.

# %%
sns.set_theme(style="ticks", context="talk", font=CN_FONT, rc={"axes.unicode_minus": False})
fig, ax = plt.subplots(figsize=(11, 6))
order = ["First", "Second", "Third"]
sns.barplot(data=titanic, x="class", y="survived", hue="who", order=order,
            hue_order=["child", "woman", "man"], palette="colorblind", errorbar=None, ax=ax)
for c in ax.containers:
    ax.bar_label(c, labels=[f"{v:.0%}" for v in c.datavalues], fontsize=12, padding=2)
ax.set_xticks(range(3), ["First", "Second", "Third"])
ax.set(ylim=(0, 1.1), xlabel="", ylabel="Survival rate")
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
handles, _ = ax.get_legend_handles_labels()
ax.legend(handles, ["Children", "Women", "Adult men"], title="", frameon=False, ncol=3, loc="upper right")
ax.set_title("Titanic: adult men had the lowest survival rate in every class", loc="left", fontweight="bold")
sns.despine()
fig.savefig("titanic_report.png", dpi=200, bbox_inches="tight")
plt.show()
sns.set_theme(style="whitegrid", font=CN_FONT, rc={"axes.unicode_minus": False})   # restore the default

# %% md
---
## 🧪 In-class exercises

### Exercise 1: Categorical plots of the tips data

Using `tips`, draw in one 1×3 figure:

1. `countplot`: number of tables per day, coloured by `time`;
2. `barplot`: the average tip percentage per day (create a `tip_pct` column), coloured by `smoker`;
3. `violinplot`: the distribution of `total_bill` for each `size` (party size).

Give every chart a conclusion-style title.

# %%
# BEGIN SOLUTION
tips["tip_pct"] = tips["tip"] / tips["total_bill"] * 100
fig, axes = plt.subplots(1, 3, figsize=(18, 4.5))
sns.countplot(data=tips, x="day", hue="time", ax=axes[0]); axes[0].set_title("Thursday is mostly lunch; weekends are all dinner")
sns.barplot(data=tips, x="day", y="tip_pct", hue="smoker", ax=axes[1]); axes[1].set_title("Smokers' tip percentages vary more")
sns.violinplot(data=tips, x="size", y="total_bill", ax=axes[2]); axes[2].set_title("Bigger parties, bigger bills")
plt.tight_layout(); plt.show()
# END SOLUTION

# %% md
### Exercise 2: The EDA trio

Do EDA on the `mpg` data:

1. `pairplot`: variables `mpg`, `horsepower`, `weight`, `acceleration`, coloured by `origin`, `corner=True`;
2. A correlation heat map (lower triangle only, with values);
3. From the heat map, find the variable with the **strongest positive** correlation with `mpg`, as a string `best_pos`, and the one with the **strongest negative** correlation, as `best_neg`.

# %%
# BEGIN SOLUTION
sns.pairplot(mpg, vars=["mpg", "horsepower", "weight", "acceleration"], hue="origin", corner=True, height=2.2)
plt.show()
c = mpg.select_dtypes("number").corr()
fig, ax = plt.subplots(figsize=(7, 5.5))
sns.heatmap(c, mask=np.triu(np.ones_like(c, dtype=bool)), annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, ax=ax)
plt.show()
r = c["mpg"].drop("mpg")
best_pos, best_neg = r.idxmax(), r.idxmin()
# END SOLUTION
print(best_pos, best_neg)

# %%
assert best_pos == "model_year" and best_neg == "weight"
print("✅ Exercise 2 passed")

# %% md
### Exercise 3: A faceted categorical plot of taxis

Use `catplot` to draw: x is `payment`, y is `tip`, `kind="box"`, one column per `pickup_borough` (`col_wrap=2`), with outliers hidden. Write your finding as the overall title.

# %%
# BEGIN SOLUTION
g = sns.catplot(data=taxis.dropna(subset=["payment", "pickup_borough"]), x="payment", y="tip",
                col="pickup_borough", col_wrap=2, kind="box", showfliers=False, height=3.2, aspect=1.3)
g.figure.suptitle("In every borough, cash trips have almost no recorded tips", y=1.03)
plt.show()
# END SOLUTION

# %% md
---
## 📝 Homework

### Homework 1: A complete EDA report on the Titanic (60 points)

Bring together what you learned in Lessons 7–17 and write a complete exploratory analysis report on the Titanic data (as a notebook, with charts and text):

1. **Overview**: rows and columns, the meaning of each column, missing values (visualize them with a heat map: `sns.heatmap(titanic.isna(), cbar=False)`);
2. **Cleaning**: handle missing values (with reasons), and add features (such as family size, age group, title);
3. **Single variables**: at least 3 distribution / count plots;
4. **Two variables**: at least 4 charts analyzing how sex, class, age, fare and family size relate to survival;
5. **Several variables**: at least 1 faceted chart or `pointplot` showing an interaction effect;
6. **Conclusions**: at most 5 points, each backed by numbers.

Use one consistent colour scheme for all charts (a `palette` dict), conclusion-style titles and clear labels.

# %%
# BEGIN SOLUTION
t = titanic.copy()
fig, ax = plt.subplots(figsize=(8, 3))
sns.heatmap(t.isna().T, cbar=False, ax=ax); ax.set_title("Missing values: deck is mostly missing, age partly missing"); plt.show()
t["age"] = t["age"].fillna(t.groupby(["class", "sex"])["age"].transform("median"))
t["family"] = t["sibsp"] + t["parch"]
t["age_group"] = pd.cut(t["age"], [0, 12, 18, 35, 60, 100], labels=["child", "teen", "young adult", "middle-aged", "senior"])
pal = {"yes": "#2a9d8f", "no": "#e76f51"}
fig, axes = plt.subplots(1, 3, figsize=(18, 4))
sns.countplot(data=t, x="class", ax=axes[0]); sns.histplot(data=t, x="age", bins=30, ax=axes[1]); sns.histplot(data=t, x="fare", log_scale=True, ax=axes[2])
plt.show()
fig, axes = plt.subplots(2, 2, figsize=(14, 9))
sns.barplot(data=t, x="sex", y="survived", ax=axes[0, 0]); sns.barplot(data=t, x="class", y="survived", ax=axes[0, 1])
sns.barplot(data=t, x="age_group", y="survived", ax=axes[1, 0]); sns.pointplot(data=t, x="family", y="survived", ax=axes[1, 1])
plt.tight_layout(); plt.show()
sns.catplot(data=t, x="age_group", y="survived", hue="sex", col="class", kind="point", height=3.5); plt.show()
# END SOLUTION

# %% md
### Homework 2: A chart template with a consistent style (40 points)

Write a function `apply_report_style(ax, title, subtitle=None, source=None)` that adds to any `Axes` a left-aligned bold title, a grey subtitle and a data source at the bottom right, and removes the top and right frame. Then use it to restyle 3 charts from this lesson and save them as PNG. (You can reuse it directly in your final project.)

# %%
# BEGIN SOLUTION
def apply_report_style(ax, title, subtitle=None, source=None):
    ax.set_title(title, loc="left", fontsize=14, fontweight="bold", pad=22 if subtitle else 8)
    if subtitle:
        ax.text(0, 1.02, subtitle, transform=ax.transAxes, fontsize=10, color="gray")
    if source:
        ax.text(1, -0.15, f"Source: {source}", transform=ax.transAxes, ha="right", fontsize=8, color="gray")
    sns.despine(ax=ax)
    return ax

fig, ax = plt.subplots(figsize=(9, 5))
sns.boxplot(data=peng, x="species", y="body_mass_g", hue="sex", ax=ax)
apply_report_style(ax, "Gentoo penguins are the heaviest", "Body mass of three penguin species (g), by sex", "Palmer Station LTER")
fig.savefig("peng_report.png", dpi=200, bbox_inches="tight"); plt.show()
# END SOLUTION

# %% md
---
## Lesson summary

- Counts: `countplot`; means: `barplot` (mind the error bars), `pointplot` (for interactions).
- Comparing distributions: `boxplot`, `violinplot`, `stripplot` / `swarmplot`, `boxenplot`; "box + raw points" is a common combination; `catplot` for facets.
- Several variables: `jointplot` (relationship + marginal distributions), `pairplot` (the first EDA chart), `heatmap` (correlation matrices, pivot tables).
- Customizing: `set_theme(style=, context=, palette=)`, `despine`; palettes are qualitative / sequential / diverging; fix category colours with a dict; Seaborn returns a Matplotlib `Axes` you can keep polishing.

**Next lesson**: Introduction to machine learning: letting the computer "learn" patterns from data with scikit-learn, starting with regression.

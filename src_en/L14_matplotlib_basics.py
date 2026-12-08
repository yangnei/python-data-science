# %% md
# Lesson 14: Matplotlib I — NumPy Polynomials, Function Plots, Line Charts and Scatter Plots

**Learning goals**: by the end of this lesson you should be able to

1. Understand Matplotlib's two core objects, the `Figure` (canvas) and the `Axes` (coordinate system), and use the recommended "object-oriented" style;
2. Generate data with NumPy to plot functions, and create, evaluate, find roots of, differentiate and fit polynomials with `np.polynomial.Polynomial`;
3. Draw well-formed line charts and scatter plots: title, axis labels, legend, grid, colours, line styles, markers, transparency;
4. Plot trends from real data, add fitted curves and annotations, and set up fonts so any text displays correctly;
5. Save high-resolution images for reports and slides.

**Class pacing (about 2 hours)**: Figure / Axes 15 min → polynomials and function plots 30 min → line charts 20 min → scatter plots and fitting 20 min → in-class exercises 35 min

# %%
import numpy as np
import pandas as pd
#@include cjk_font
BASE = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/"

# %% md
## 1. How Matplotlib is organized: Figure and Axes

```
Figure (the whole canvas)
 └── Axes (one coordinate system, one "subplot")
      ├── title
      ├── x axis / y axis (ticks, labels)
      ├── graphical elements: lines, points, bars, ...
      └── legend
```

Two styles:

- `plt.plot(...)`: quick and simple (the "state machine" style)
- `fig, ax = plt.subplots()` then `ax.plot(...)`: **recommended**; stays tidy with multiple subplots and fine control

# %%
x = np.linspace(0, 2 * np.pi, 200)

fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(x, np.sin(x), label="sin(x)")
ax.plot(x, np.cos(x), label="cos(x)", linestyle="--")
ax.set_title("Sine and cosine")
ax.set_xlabel("x (radians)")
ax.set_ylabel("y")
ax.axhline(0, color="gray", linewidth=0.8)
ax.legend()
ax.grid(alpha=0.3)
plt.show()

# %% md
## 2. Plotting functions with NumPy

Steps: generate a dense enough x with `np.linspace` → compute y with vectorized operations → `ax.plot(x, y)`.

**Example: compound vs simple interest**. A principal of $10,000 at 5% a year for 30 years.

# %%
years = np.linspace(0, 30, 301)
simple = 10_000 * (1 + 0.05 * years)
compound = 10_000 * (1 + 0.05) ** years
continuous = 10_000 * np.exp(0.05 * years)

fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(years, simple, label="Simple interest")
ax.plot(years, compound, label="Compounded yearly")
ax.plot(years, continuous, label="Compounded continuously", linestyle=":")
ax.set(title="Growth of $10,000 at 5% a year", xlabel="Years", ylabel="Amount ($)")
ax.legend()
ax.grid(alpha=0.3)
plt.show()

# %% md
## 3. NumPy polynomials: `np.polynomial.Polynomial`

The polynomial $p(x) = 2 - 3x + x^2$ is written with coefficients `[2, -3, 1]` (**starting from the constant term**, lowest degree first).

> The older `np.poly1d` and `np.polyfit` list coefficients from the highest degree down, which is easy to mix up. New code should use `np.polynomial.Polynomial`.

| Operation | Syntax |
|---|---|
| Create | `P = Polynomial([2, -3, 1])` |
| Evaluate | `P(x)` (x can be an array) |
| Roots | `P.roots()` |
| Derivative / integral | `P.deriv()` / `P.integ()` |
| Add, subtract, multiply | `P + Q`, `P * Q` |
| Fit data | `Polynomial.fit(x, y, deg)` |

# %%
from numpy.polynomial import Polynomial as P

p = P([2, -3, 1])
print(p)
print("p(0), p(1), p(3) =", p(np.array([0, 1, 3])))
print("Roots:", p.roots())
print("Derivative:", p.deriv(), "  where the derivative is 0:", p.deriv().roots())

xs = np.linspace(-1, 4, 200)
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(xs, p(xs), label="p(x) = x² − 3x + 2")
ax.plot(xs, p.deriv()(xs), label="p'(x)", linestyle="--")
ax.scatter(p.roots(), [0, 0], color="red", zorder=3, label="Roots")
vertex = p.deriv().roots()[0]
ax.scatter([vertex], [p(vertex)], color="green", zorder=3, label="Minimum")
ax.axhline(0, color="gray", linewidth=0.8)
ax.legend(); ax.grid(alpha=0.3)
ax.set_title("A polynomial, its derivative, roots and extremum")
plt.show()

# %% md
### Real example: fitting a "profit curve" with a polynomial

A café tried different prices and recorded its daily profit (the Monte Carlo idea from Lesson 4, this time with real "experimental" data). Profit versus price is usually a "rise then fall" parabola. Fit a quadratic polynomial and find the most profitable price.

# %%
price = np.array([3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5])
profit = np.array([410, 520, 600, 640, 655, 610, 560, 470])

fit2 = P.fit(price, profit, deg=2)
best_price = fit2.deriv().roots()[0]
print(f"Fit: {fit2.convert()}")
print(f"Best price ≈ ${best_price:.2f}, expected profit ≈ ${fit2(best_price):.0f}/day")

grid = np.linspace(2.8, 6.8, 200)
fig, ax = plt.subplots(figsize=(7, 4))
ax.scatter(price, profit, label="Actual data", zorder=3)
ax.plot(grid, fit2(grid), label="Quadratic fit", color="tab:orange")
ax.axvline(best_price, linestyle=":", color="gray")
ax.annotate(f"Best price ${best_price:.2f}", xy=(best_price, fit2(best_price)),
            xytext=(best_price + 0.4, fit2(best_price) - 120),
            arrowprops=dict(arrowstyle="->"))
ax.set(xlabel="Unit price ($)", ylabel="Daily profit ($)", title="Price and profit")
ax.legend(); ax.grid(alpha=0.3)
plt.show()

# %% md
> Internally `P.fit` rescales x to [-1, 1] for numerical stability, so the coefficients you see when printing `fit2` aren't those for the "original x". Use `fit2.convert()` to get the coefficients in the original coordinates.

## 4. Line charts: showing trends

Line charts suit an **ordered x** (usually time).

**Real example: international airline passengers, 1949–1960**

# %%
flights = pd.read_csv(BASE + "flights.csv")
flights["date"] = pd.to_datetime(flights["year"].astype(str) + "-" + flights["month"], format="%Y-%B")

fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(flights["date"], flights["passengers"], marker="o", markersize=3, linewidth=1.2)
ax.set(title="Monthly international airline passengers (1949–1960)", xlabel="Date", ylabel="Passengers (thousands)")
ax.grid(alpha=0.3)
plt.show()

# %% md
### Several lines + line styles / colours / markers

Common parameters: `color` (`"tab:blue"`, `"#1f77b4"`), `linestyle` (`"-"`, `"--"`, `":"`, `"-."`), `linewidth`, `marker` (`"o"`, `"s"`, `"^"`, `"x"`), `alpha` (transparency), `label`.

# %%
wide = flights.pivot(index="month", columns="year", values="passengers")
months = ["January", "February", "March", "April", "May", "June",
          "July", "August", "September", "October", "November", "December"]
wide = wide.reindex(months)

fig, ax = plt.subplots(figsize=(9, 4.5))
for yr, style in [(1949, ":"), (1954, "--"), (1960, "-")]:
    ax.plot(range(1, 13), wide[yr], linestyle=style, marker="o", label=str(yr))
ax.set_xticks(range(1, 13))
ax.set_xticklabels([m[:3] for m in months])
ax.set(title="Seasonality grows stronger over time", ylabel="Passengers (thousands)")
ax.legend(title="Year")
ax.grid(alpha=0.3)
plt.show()

# %% md
### Real example: health spending per person by country (with annotations)

# %%
health = pd.read_csv(BASE + "healthexp.csv")
fig, ax = plt.subplots(figsize=(10, 5))
for country, g in health.groupby("Country"):
    lw = 2.5 if country == "USA" else 1.2
    ax.plot(g["Year"], g["Spending_USD"], linewidth=lw, label=country)
usa_2020 = health.query("Country == 'USA' and Year == 2020")["Spending_USD"].item()
ax.annotate(f"USA in 2020: ${usa_2020:,.0f}", xy=(2020, usa_2020), xytext=(1995, 10500),
            arrowprops=dict(arrowstyle="->", color="black"))
ax.set(title="Health spending per person (US$, PPP)", xlabel="Year", ylabel="US$")
ax.legend(ncol=2)
ax.grid(alpha=0.3)
plt.show()

# %% md
### Logarithmic scales

When values span several orders of magnitude, use `ax.set_yscale("log")`. On a log scale, **the same growth rate** shows up as **the same slope**.

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for country, g in health.groupby("Country"):
    axes[0].plot(g["Year"], g["Spending_USD"], label=country)
    axes[1].plot(g["Year"], g["Spending_USD"], label=country)
axes[0].set_title("Linear scale")
axes[1].set_yscale("log")
axes[1].set_title("Log scale: slope = growth rate")
axes[1].legend(fontsize=8)
plt.tight_layout()
plt.show()

# %% md
## 5. Scatter plots: showing the relationship between two variables

`ax.scatter(x, y, s=size, c=colour, alpha=transparency)`. With many points, lower `alpha` so density becomes visible.

**Real example: car weight and fuel economy**

# %%
mpg = pd.read_csv(BASE + "mpg.csv").dropna()

fig, ax = plt.subplots(figsize=(8, 5))
colors = {"usa": "tab:blue", "europe": "tab:green", "japan": "tab:red"}
nice_names = {"usa": "USA", "europe": "Europe", "japan": "Japan"}
for origin, g in mpg.groupby("origin"):
    ax.scatter(g["weight"], g["mpg"], s=g["horsepower"] / 3, alpha=0.5,
               color=colors[origin], label=nice_names[origin], edgecolor="white")

w = np.linspace(mpg["weight"].min(), mpg["weight"].max(), 200)
for deg, ls in [(1, "--"), (2, "-")]:
    fit = P.fit(mpg["weight"], mpg["mpg"], deg)
    ax.plot(w, fit(w), color="black", linestyle=ls, label=f"degree-{deg} polynomial fit")
ax.set(title="Heavier cars burn more fuel (point size = horsepower)", xlabel="Weight (lb)", ylabel="Fuel economy (mpg, higher is better)")
ax.legend()
ax.grid(alpha=0.3)
plt.show()

# %% md
The quadratic curve fits better than a straight line: beyond a certain weight, fuel economy falls more slowly. This kind of "non-linear" relationship is what the regression models of Lesson 18 deal with.

### Showing a third variable with colour: `c=` + `colorbar`

# %%
fig, ax = plt.subplots(figsize=(8, 5))
sc = ax.scatter(mpg["horsepower"], mpg["mpg"], c=mpg["model_year"] + 1900, cmap="viridis", alpha=0.8)
cbar = fig.colorbar(sc, ax=ax)
cbar.set_label("Model year")
ax.set(xlabel="Horsepower", ylabel="Fuel economy (mpg)", title="Same horsepower, newer cars are more efficient")
plt.show()

# %% md
## 6. Saving images

- `fig.savefig("filename.png", dpi=200, bbox_inches="tight")`
- PNG suits web pages / slides; PDF and SVG are vector formats that stay sharp when enlarged, good for papers and print
- In Colab, after saving, download from the file panel on the left, or save to Google Drive

# %%
fig.savefig("mpg_hp_year.png", dpi=200, bbox_inches="tight")
fig.savefig("mpg_hp_year.pdf", bbox_inches="tight")
print(os.path.getsize("mpg_hp_year.png") // 1024, "KB")

# %% md
### 5 rules for good charts

1. **One chart, one message**, with the conclusion as the title ("Heavier cars burn more fuel" beats "weight vs mpg");
2. Label the axes with **meaning and units**;
3. Few, meaningful colours: emphasize what matters and fade the background (e.g. draw only the US line thick);
4. Don't let the legend cover the data;
5. Don't sacrifice accuracy for looks (e.g. a bar chart whose y axis doesn't start at 0 exaggerates differences).

# %% md
---
## 🧪 In-class exercises

### Exercise 1: Polynomial basics

1. Create the polynomial $q(x) = x^3 - 6x^2 + 11x - 6$ as `q`;
2. Find its three roots `q_roots` (sorted from smallest to largest);
3. Find the extrema of $q$ (the roots of the derivative), `q_crit`;
4. Plot $q(x)$ on [0, 4], marking the roots with red dots and the extrema with green dots, with a title and a grid.

# %%
# BEGIN SOLUTION
q = P([-6, 11, -6, 1])
q_roots = np.sort(q.roots())
q_crit = np.sort(q.deriv().roots())
xs = np.linspace(0, 4, 200)
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(xs, q(xs), label="q(x)")
ax.scatter(q_roots, q(q_roots), color="red", zorder=3, label="Roots")
ax.scatter(q_crit, q(q_crit), color="green", zorder=3, label="Extrema")
ax.axhline(0, color="gray", linewidth=0.8)
ax.set_title("A cubic polynomial"); ax.grid(alpha=0.3); ax.legend()
plt.show()
# END SOLUTION
print(q_roots, q_crit)

# %%
assert np.allclose(q_roots, [1, 2, 3])
assert np.allclose(q_crit, [2 - 1 / np.sqrt(3), 2 + 1 / np.sqrt(3)])
print("✅ Exercise 1 passed")

# %% md
### Exercise 2: Fitting a trend to the airline data

1. Add a column `t` to `flights` (the month number starting from 0, 0–143);
2. Fit `passengers ~ t` with degree-1 and degree-2 polynomials, as `fit1` and `fit2_f`;
3. Plot the raw data and both fitted lines, and use each fit to predict passengers in December 1961 (`t = 155`), `pred1` and `pred2`. Which is more reasonable?

# %%
# BEGIN SOLUTION
flights["t"] = np.arange(len(flights))
fit1 = P.fit(flights["t"], flights["passengers"], 1)
fit2_f = P.fit(flights["t"], flights["passengers"], 2)
tt = np.arange(0, 160)
fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(flights["t"], flights["passengers"], label="Actual", color="gray")
ax.plot(tt, fit1(tt), "--", label="Degree 1")
ax.plot(tt, fit2_f(tt), label="Degree 2")
ax.set(xlabel="Month number", ylabel="Passengers (thousands)", title="Trend fits")
ax.legend(); ax.grid(alpha=0.3)
plt.show()
pred1, pred2 = fit1(155), fit2_f(155)
# END SOLUTION
print(round(pred1), round(pred2))

# %%
assert 400 < pred1 < 520 and pred2 > pred1
print("✅ Exercise 2 passed")

# %% md
### Exercise 3: A taxi scatter plot

Using `taxis = pd.read_csv(BASE + "taxis.csv")`:

Draw a scatter plot of `distance` (x) against `fare` (y), with these requirements:

1. Yellow and green taxis in different colours (just use `"gold"` and `"green"`), `alpha=0.4`, point size 10;
2. Add a degree-1 fitted line over all the data, with the formula in the legend (for example `fare ≈ 4.6 + 2.7 × distance`);
3. Limit the x axis to 0–25 miles and the y axis to $0–100;
4. Make the title a conclusion; save as `taxi_fare.png` (dpi=150).

# %%
taxis = pd.read_csv(BASE + "taxis.csv")
# BEGIN SOLUTION
fig, ax = plt.subplots(figsize=(8, 5))
for color, g in taxis.groupby("color"):
    ax.scatter(g["distance"], g["fare"], s=10, alpha=0.4, color={"yellow": "gold", "green": "green"}[color],
               label=f"{color} taxi")
lin = P.fit(taxis["distance"], taxis["fare"], 1).convert()
b0, b1 = lin.coef
d = np.linspace(0, 25, 100)
ax.plot(d, lin(d), color="black", label=f"fare ≈ {b0:.1f} + {b1:.1f} × distance")
ax.set(xlim=(0, 25), ylim=(0, 100), xlabel="Distance (miles)", ylabel="Fare ($)",
       title="Fare is roughly proportional to distance: about $2.70 per mile")
ax.legend(); ax.grid(alpha=0.3)
fig.savefig("taxi_fare.png", dpi=150, bbox_inches="tight")
plt.show()
# END SOLUTION

# %%
assert os.path.exists("taxi_fare.png")
print("✅ Exercise 3 passed")

# %% md
---
## 📝 Homework

### Homework 1: Global CO2 emission trends (50 points)

```python
co2 = pd.read_csv("https://raw.githubusercontent.com/owid/co2-data/master/owid-co2-data.csv",
                  usecols=["country", "year", "co2", "co2_per_capita", "population"])
```

1. Draw a line chart of annual emissions (`co2`, million tonnes) for China, the USA, India, the EU (`European Union (27)`) and Canada, 1950–2022. Emphasize China and the USA (thick lines) and draw the others thin; annotate the year China overtook the USA;
2. Draw a second line chart for the same countries using emissions **per person**, and describe how the impressions given by the two charts differ;
3. Draw a scatter plot for all countries in 2022 of "population" (x, log scale) against "emissions per person" (y), with point size showing total emissions, and label the 5 largest emitters by name (`ax.text`);
4. All three charts need conclusion-style titles, axis labels and units; save them as PNG.

# %%
# BEGIN SOLUTION
co2 = pd.read_csv("https://raw.githubusercontent.com/owid/co2-data/master/owid-co2-data.csv",
                  usecols=["country", "year", "iso_code", "co2", "co2_per_capita", "population"])
sel = ["China", "United States", "India", "European Union (27)", "Canada"]
c = co2[co2["country"].isin(sel) & (co2["year"] >= 1950)]

fig, ax = plt.subplots(figsize=(10, 5))
for name, g in c.groupby("country"):
    ax.plot(g["year"], g["co2"], linewidth=2.5 if name in ["China", "United States"] else 1.2, label=name)
w = c.pivot(index="year", columns="country", values="co2")
cross = w.index[(w["China"] > w["United States"])].min()
ax.annotate(f"{cross}: China overtakes the USA", xy=(cross, w.loc[cross, "China"]), xytext=(1965, 8000),
            arrowprops=dict(arrowstyle="->"))
ax.set(title="China has become the largest emitter", xlabel="Year", ylabel="Annual emissions (million tonnes CO2)")
ax.legend(); ax.grid(alpha=0.3)
fig.savefig("co2_total.png", dpi=150, bbox_inches="tight"); plt.show()

fig, ax = plt.subplots(figsize=(10, 5))
for name, g in c.groupby("country"):
    ax.plot(g["year"], g["co2_per_capita"], label=name)
ax.set(title="Per person, the USA and Canada are still highest", xlabel="Year", ylabel="Emissions per person (tonnes CO2)")
ax.legend(); ax.grid(alpha=0.3)
fig.savefig("co2_per_capita.png", dpi=150, bbox_inches="tight"); plt.show()

y22 = co2[(co2["year"] == 2022) & co2["iso_code"].notna() & ~co2["iso_code"].str.startswith("OWID", na=False)].dropna()
fig, ax = plt.subplots(figsize=(10, 6))
ax.scatter(y22["population"], y22["co2_per_capita"], s=y22["co2"] / 20, alpha=0.5)
for _, r in y22.nlargest(5, "co2").iterrows():
    ax.text(r["population"], r["co2_per_capita"], r["country"], fontsize=9)
ax.set_xscale("log")
ax.set(title="A large population doesn't mean high emissions per person", xlabel="Population (log scale)", ylabel="Emissions per person (tonnes)")
fig.savefig("co2_scatter.png", dpi=150, bbox_inches="tight"); plt.show()
# END SOLUTION

# %% md
### Homework 2: The risks of polynomial extrapolation (30 points)

Using the `flights` data, fit polynomials of degree 1, 2, 3 and 6 using **only 1949–1958**, predict 1959–1960, and compare with the actual values (plot + mean absolute error). Answer in 3–4 sentences: is a higher degree always better? What is "overfitting"?

# %%
# BEGIN SOLUTION
train = flights[flights["year"] <= 1958]; test = flights[flights["year"] > 1958]
fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(flights["t"], flights["passengers"], color="gray", label="Actual")
for deg in [1, 2, 3, 6]:
    f = P.fit(train["t"], train["passengers"], deg)
    mae = np.abs(f(test["t"]) - test["passengers"]).mean()
    ax.plot(flights["t"], f(flights["t"]), label=f"degree {deg} (test MAE={mae:.0f})")
ax.axvline(train["t"].max(), linestyle=":", color="black")
ax.set_ylim(0, 800); ax.legend(); ax.set_title("High-degree polynomials 'run wild' outside the training range")
plt.show()
# END SOLUTION

# %% md
### Homework 3: Chart critique (20 points)

Find a chart on a news site or social media that you think is **misleading**, paste a screenshot below, explain what's wrong (using the "5 rules for good charts"), and describe how you would fix it.

# %% md
*Write your answers here:*

# %% md
---
## Lesson summary

- `fig, ax = plt.subplots()`, then work on `ax`: `plot`, `scatter`, `set(title=, xlabel=, ylabel=)`, `legend`, `grid`, `annotate`.
- Polynomials: `Polynomial([constant, linear, ...])`, evaluation, `roots`, `deriv`, `Polynomial.fit(x, y, deg)` + `convert()`.
- Line charts show trends (over time), scatter plots show relationships; a third variable can be shown by colour (`c=` + `colorbar`) or size (`s=`).
- Log scales: for data spanning orders of magnitude; slope = growth rate.
- Fonts: load a CJK font first if your charts contain Chinese text; saving: `savefig(dpi=, bbox_inches="tight")`.

**Next lesson**: Matplotlib II — bar charts, pie charts, histograms, box plots, plus multi-subplot layout and fine-tuning.

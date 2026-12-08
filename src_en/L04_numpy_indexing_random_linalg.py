# %% md
# Lesson 4: Advanced NumPy II — Fancy Indexing, Random Simulation and Intro to Linear Algebra

**Learning goals**: by the end of this lesson you should be able to

1. Read a real CSV straight into an array with `np.genfromtxt` / `np.loadtxt`, and save arrays with `np.save` / `np.load`;
2. Use integer arrays for **fancy indexing** to sample, reorder and look up data;
3. Generate random numbers from various distributions with `np.random.default_rng`, and answer practical questions with **Monte Carlo simulation** and the **bootstrap**;
4. Understand matrix multiplication `@` and use it for weighted totals; solve linear systems with `np.linalg.solve` and fit least squares with `lstsq`.

**Class pacing (about 2 hours)**: reading/writing data 10 min → fancy indexing 20 min → randomness and simulation 35 min → linear algebra 25 min → in-class exercises 30 min

# %%
import numpy as np
rng = np.random.default_rng(2025)
np.set_printoptions(suppress=True, precision=3)

# %% md
## 1. Reading real data with NumPy

Today we use a classic real dataset: **fuel economy of 398 car models from 1970–1982** (the UCI Auto MPG dataset). Columns include fuel economy `mpg` (miles per gallon), cylinders, displacement, horsepower, weight (lb), acceleration time, model year, origin and name.

`np.genfromtxt` can handle missing values (empty cells become `nan`); `loadtxt` is faster but needs clean data. A NumPy array holds only one type, so we read only the numeric columns.

# %%
import urllib.request
URL = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/mpg.csv"
urllib.request.urlretrieve(URL, "mpg.csv")

with open("mpg.csv") as f:
    header = f.readline().strip().split(",")
print(header)

cols = [0, 1, 2, 3, 4, 5, 6]               # the first 7 columns are numeric
cars = np.genfromtxt("mpg.csv", delimiter=",", skip_header=1, usecols=cols)
names = np.genfromtxt("mpg.csv", delimiter=",", skip_header=1, usecols=8, dtype=str)
print(cars.shape, names[:3])
print("Number of missing cells:", np.isnan(cars).sum())

# %%
mpg, cyl, disp, hp, weight, accel, year = cars.T     # split the columns into 7 1-D arrays
print("Average fuel economy:", np.mean(mpg).round(1), "mpg")
print("Average horsepower (ignoring missing):", np.nanmean(hp).round(1))

# Convert to "litres per 100 km", the unit used in Canada and most of the world: 235.215 / mpg
l_per_100km = 235.215 / mpg
print("Most fuel-efficient car:", names[l_per_100km.argmin()], l_per_100km.min().round(2), "L/100km")

# %%
# Save and load NumPy's own format (fast, keeps the dtype)
np.save("cars.npy", cars)
np.savez("cars_parts.npz", mpg=mpg, weight=weight)
back = np.load("cars_parts.npz")
print(back["mpg"][:5], np.load("cars.npy").shape)

# %% md
## 2. Fancy indexing

Besides slices and boolean masks, you can use an **integer array** as the index to pick elements at any positions, in any order you like.

- `a[[3, 0, 2]]`: take elements 3, 0 and 2
- `a[np.argsort(a)]`: reorder into sorted order
- `arr2d[row_array, col_array]`: take elements in pairs
- Fancy indexing returns a **copy** (not a view)

# %%
idx = np.argsort(mpg)[::-1][:5]          # indices of the 5 most fuel-efficient cars
for i in idx:
    print(f"{names[i]:<35} {mpg[i]:>5} mpg  {int(year[i]) + 1900}")

# %%
# Randomly sample 5 cars (without replacement)
sample_idx = rng.choice(len(mpg), size=5, replace=False)
print(sample_idx, names[sample_idx])

# Lookup table: map "number of cylinders" to a "tax band", using an array as the table
tax_table = np.array([0, 0, 0, 100, 150, 200, 300, 0, 500])   # index = number of cylinders
tax = tax_table[cyl.astype(int)]
print(np.unique(cyl), "→", np.unique(tax))

# %%
# 2-D fancy indexing: take each student's "best course" from a score table
scores = rng.integers(50, 100, size=(4, 3))
best_col = scores.argmax(axis=1)
print(scores)
print("Each student's best score:", scores[np.arange(4), best_col])

# %% md
## 3. Random numbers and simulation

`rng = np.random.default_rng(seed)` is the recommended style today (the older `np.random.seed` + `np.random.rand` is still common, but not recommended).

| Method | Purpose | Real-world example |
|---|---|---|
| `rng.integers(lo, hi, size)` | Uniform integers | Dice rolls, random IDs |
| `rng.random(size)` | Uniform decimals in [0, 1) | Whether a probabilistic event happens |
| `rng.normal(mean, std, size)` | Normal distribution | Heights, measurement error |
| `rng.binomial(n, p, size)` | Binomial distribution | How many of 100 visitors place an order |
| `rng.poisson(lam, size)` | Poisson distribution | Customers per hour, support calls |
| `rng.exponential(scale, size)` | Exponential distribution | Time between two customer arrivals |
| `rng.choice(a, size, p=…)` | Sampling with probabilities | A weighted prize draw |
| `rng.permutation(a)` / `rng.shuffle(a)` | Shuffling | Random group assignment |

# %%
print("Dice:", rng.integers(1, 7, 10))
print("Heights:", rng.normal(170, 8, 5).round(1))
print("100 visitors at 3% conversion, orders over 5 days:", rng.binomial(100, 0.03, 5))
print("Calls per hour:", rng.poisson(12, 8))
print("Random 4 groups:", np.array_split(rng.permutation(["A", "B", "C", "D", "E", "F", "G", "H"]), 4))

# %% md
### Example 1: Monte Carlo simulation — how many croissants should a café bake?

A café bakes croissants every morning. Daily demand roughly follows a Poisson distribution with mean 80. Each croissant costs $1.20 to make and sells for $3.50; anything unsold that day is thrown away. **How many should it bake each day to maximize profit?**

The Monte Carlo idea: simulate 100,000 random days, compute the average profit for each stock level, and pick the largest.

# %%
demand = rng.poisson(80, size=100_000)          # simulated demand for 100,000 days
stock_options = np.arange(60, 111, 5)

profits = []
for stock in stock_options:
    sold = np.minimum(demand, stock)
    profit = sold * 3.5 - stock * 1.2
    profits.append(profit.mean())
profits = np.array(profits)

for s, p in zip(stock_options, profits):
    bar = "█" * int((p - profits.min()) / 3)
    print(f"Bake {s:>3}: average profit ${p:6.1f} {bar}")
print("Best stock level:", stock_options[profits.argmax()])

# %% md
**Broadcasting** can remove this for loop too: turn `stock_options` into a column `(11, 1)` and combine it with `demand` `(100000,)` to get an `(11, 100000)` profit table.

# %%
profit_table = np.minimum(demand, stock_options[:, None]) * 3.5 - stock_options[:, None] * 1.2
print(profit_table.shape, np.allclose(profit_table.mean(axis=1), profits))

# %% md
### Example 2: The bootstrap — how reliable is an average?

We only have one sample. How do we know how uncertain the "average fuel economy" is?

**The bootstrap**: resample from the sample **with replacement** many times, computing the mean each time; the spread of those means reflects how much the estimate wobbles. The middle 95% of them is a 95% confidence interval.

# %%
usa = mpg[np.char.find(np.genfromtxt("mpg.csv", delimiter=",", skip_header=1, usecols=7, dtype=str), "usa") >= 0]
print("US car sample size:", len(usa), " average mpg:", usa.mean().round(2))

boot_idx = rng.integers(0, len(usa), size=(10_000, len(usa)))   # generate 10,000 sets of indices at once
boot_means = usa[boot_idx].mean(axis=1)
lo, hi = np.percentile(boot_means, [2.5, 97.5])
print(f"95% confidence interval: [{lo:.2f}, {hi:.2f}]")

# %% md
### Example 3: A/B testing — is the new button really better?

A website randomly splits visitors into two groups: group A sees the old button and 52 of 1,000 place an order; group B sees the new button and 68 of 1,000 place an order. Could a 1.6-point difference just be luck?

The **permutation test** idea: if the button really makes no difference, then after shuffling everyone's "ordered / didn't order" labels and regrouping, how likely is a difference of 1.6 points or more?

# %%
a = np.r_[np.ones(52), np.zeros(948)]
b = np.r_[np.ones(68), np.zeros(932)]
observed = b.mean() - a.mean()
pooled = np.r_[a, b]

diffs = np.empty(10_000)
for i in range(10_000):
    perm = rng.permutation(pooled)
    diffs[i] = perm[1000:].mean() - perm[:1000].mean()
p_value = (diffs >= observed).mean()
print(f"Observed difference: {observed:.3f}, one-sided p-value ≈ {p_value:.3f}")

# %% md
The p-value is about 0.07: if the button made no difference, there would be roughly a 7% chance of seeing a difference this large by luck alone. By the usual 5% standard, **the evidence is not yet strong enough**; keep collecting data.

## 4. Introduction to linear algebra

### 4.1 Matrix multiplication `@`: the tool for weighted totals

`A @ B`: each row of A meets each column of B, "multiply matching entries, then add". The number of columns of A must equal the number of rows of B.

**Example: final grades**. 4 students × 3 components (homework, quizzes, final project), weighted 40% / 20% / 40%.

# %%
grades = np.array([[85, 78, 92],
                   [70, 88, 65],
                   [95, 90, 98],
                   [60, 75, 80]])
weights = np.array([0.4, 0.2, 0.4])
print("Final grades:", grades @ weights)

# Several weighting schemes at once: (4,3) @ (3,2) -> (4,2)
schemes = np.array([[0.4, 0.3],
                    [0.2, 0.2],
                    [0.4, 0.5]])
print(grades @ schemes)

# %% md
**Example: a portfolio**. Daily returns of 3 stocks over 5 days, portfolio weights 50% / 30% / 20%; portfolio daily return = return matrix @ weights.

# %%
daily_ret = np.array([[0.012, -0.004, 0.006],
                      [-0.008, 0.010, 0.002],
                      [0.004, 0.003, -0.011],
                      [0.015, -0.002, 0.007],
                      [-0.003, 0.006, 0.001]])
w = np.array([0.5, 0.3, 0.2])
port = daily_ret @ w
print("Portfolio daily returns:", port)
print("5-day cumulative:", (np.prod(1 + port) - 1).round(4))
cov = np.cov(daily_ret, rowvar=False)               # covariance matrix (3,3)
print("Portfolio volatility (daily):", np.sqrt(w @ cov @ w).round(4))

# %% md
### 4.2 Solving linear systems with `np.linalg.solve`

**Example: a blending problem**. A drinks factory blends juice from three ingredients. The sugar, vitamin C and volume per litre of each are below, and 10 litres of juice must contain 900 g of sugar and 4,000 mg of vitamin C. How many litres of each ingredient are needed?

| | Ingredient A | Ingredient B | Ingredient C |
|---|---|---|---|
| Sugar (g/L) | 120 | 80 | 60 |
| Vitamin C (mg/L) | 300 | 500 | 350 |
| Volume (L) | 1 | 1 | 1 |

# %%
A = np.array([[120, 80, 60],
              [300, 500, 350],
              [1, 1, 1]])
b = np.array([900, 4000, 10])
x = np.linalg.solve(A, b)
print("Litres of A, B, C:", x.round(3))
print("Check:", A @ x)

# %% md
### 4.3 Least-squares fitting with `np.linalg.lstsq`

When there are more equations than unknowns (far more data points than parameters), there is no exact solution; we find the one with the "smallest sum of squared errors". This is the mathematical core of **linear regression** (Lesson 18 does it again with scikit-learn).

**Example: do heavier cars burn more fuel?** Predict fuel economy from weight: `mpg ≈ a + b × weight`.

# %%
X = np.column_stack([np.ones_like(weight), weight / 1000])   # add a column of 1s for the intercept; weight in thousands of lb
coef, residuals, rank, _ = np.linalg.lstsq(X, mpg, rcond=None)
a_hat, b_hat = coef
print(f"mpg ≈ {a_hat:.2f} + ({b_hat:.2f}) × weight (1000 lb)")

pred = X @ coef
r2 = 1 - ((mpg - pred) ** 2).sum() / ((mpg - mpg.mean()) ** 2).sum()
print(f"R² = {r2:.3f} (weight explains about {r2:.0%} of the variation in mpg)")
print("Predicted mpg for a 3,000 lb car:", round(a_hat + b_hat * 3, 1), "mpg")

# %% md
---
## 🧪 In-class exercises

### Exercise 1: Fancy indexing

Using `mpg`, `year` and `names`:

1. Find the names of the 3 cars with the **worst** fuel economy (lowest mpg), ordered from worst to better, as a list `worst3`.
2. Among cars from 1980 onward (`year >= 80`), find the name of the most fuel-efficient one, `best_80s`. (Hint: get the indices with a mask and `np.nonzero`, or `argmax` on the sub-array and map back to the original array.)

# %%
# BEGIN SOLUTION
worst3 = names[np.argsort(mpg)[:3]].tolist()
idx80 = np.nonzero(year >= 80)[0]
best_80s = names[idx80[mpg[idx80].argmax()]]
# END SOLUTION
print(worst3, best_80s)

# %%
assert len(worst3) == 3 and mpg[names == worst3[0]].min() == mpg.min()
assert best_80s == "mazda glc"
print("✅ Exercise 1 passed")

# %% md
### Exercise 2: The birthday problem (Monte Carlo)

In a class of 30, what is the probability that at least two people share a birthday? (Ignore leap years and assume birthdays are spread evenly over 365 days.)

Use `rng.integers` to simulate 20,000 classes and estimate the probability `p_same`. (Hint: generate a `(20000, 30)` array; sort each row and check whether any neighbours are equal: `np.diff(np.sort(...), axis=1) == 0`.)

The theoretical value is about 0.706.

# %%
# BEGIN SOLUTION
classes = rng.integers(0, 365, size=(20_000, 30))
same = (np.diff(np.sort(classes, axis=1), axis=1) == 0).any(axis=1)
p_same = same.mean()
# END SOLUTION
print(f"Estimated probability: {p_same:.3f}")
assert abs(p_same - 0.706) < 0.02
print("✅ Exercise 2 passed")

# %% md
### Exercise 3: Bookkeeping with matrix multiplication

A small grocery chain has a sales matrix `qty` for 3 stores and 4 products this week (stores × products), with unit prices `price` and unit costs `cost`:

1. Each store's revenue, `revenue` (length 3);
2. Each store's gross margin, `margin` (length 3);
3. Total units of each product across all stores, `total_qty` (length 4; hint: you can use `np.ones(3) @ qty`).

# %%
qty = np.array([[120, 40, 15, 60],
                [ 90, 55, 22, 48],
                [150, 30, 10, 75]])
price = np.array([2.5, 6.0, 18.0, 3.2])
cost = np.array([1.6, 4.1, 12.5, 2.0])
# BEGIN SOLUTION
revenue = qty @ price
margin = qty @ (price - cost)
total_qty = np.ones(3) @ qty
# END SOLUTION
print(revenue, margin, total_qty)

# %%
assert np.allclose(revenue, [1002.0, 1104.6, 975.0])
assert np.allclose(margin, [338.5, 364.1, 337.0])
assert np.allclose(total_qty, [360, 125, 47, 183])
print("✅ Exercise 3 passed")

# %% md
### Exercise 4: Least squares with several variables

Besides weight, add horsepower `hp` and fit `mpg ≈ a + b × weight (1000 lb) + c × horsepower/100`. Note that `hp` has missing values, so first drop the rows with missing values using a mask. Compute the coefficients `coef2` and `r2_2`, and compare with the R² from weight alone.

# %%
# BEGIN SOLUTION
ok = ~np.isnan(hp)
X2 = np.column_stack([np.ones(ok.sum()), weight[ok] / 1000, hp[ok] / 100])
coef2 = np.linalg.lstsq(X2, mpg[ok], rcond=None)[0]
pred2 = X2 @ coef2
r2_2 = 1 - ((mpg[ok] - pred2) ** 2).sum() / ((mpg[ok] - mpg[ok].mean()) ** 2).sum()
# END SOLUTION
print("Coefficients:", coef2.round(3), " R²:", round(r2_2, 3))
assert len(coef2) == 3 and 0.70 < r2_2 < 0.72
print("✅ Exercise 4 passed")

# %% md
---
## 📝 Homework

### Homework 1: Queue simulation — how many tellers should a bank open? (40 points)

In a bank branch between 9 and 10 am, the gaps between customer arrivals follow an exponential distribution with mean 1.5 minutes (`rng.exponential(1.5)`), and each customer's service time follows an exponential distribution with mean 4 minutes.

1. Write a function `simulate(n_windows, rng)`: simulate one hour of customers, assign each in arrival order to the teller who is **free earliest**, and return the average waiting time of all customers. (Hint: keep an array of length `n_windows` recording "when each teller is free", and use `argmin` for each new customer.)
2. Simulate 500 times each for 2, 3, 4 and 5 tellers and compare the average waiting times.
3. If the bank's target is "average wait no more than 3 minutes", how many tellers are needed at minimum? Write your conclusion in a sentence or two.

# %%
# BEGIN SOLUTION
def simulate(n_windows, rng):
    arrivals = np.cumsum(rng.exponential(1.5, size=80))
    arrivals = arrivals[arrivals <= 60]
    service = rng.exponential(4, size=len(arrivals))
    free_at = np.zeros(n_windows)
    waits = np.empty(len(arrivals))
    for i, (t, s) in enumerate(zip(arrivals, service)):
        k = free_at.argmin()
        start = max(t, free_at[k])
        waits[i] = start - t
        free_at[k] = start + s
    return waits.mean()

for n in [2, 3, 4, 5]:
    res = np.array([simulate(n, rng) for _ in range(500)])
    print(f"{n} tellers: average wait {res.mean():5.2f} min (no more than {np.percentile(res, 90):5.2f} in 90% of runs)")
# END SOLUTION

# %% md
### Homework 2: "USA vs Japan" in the fuel-economy data (40 points)

Using `mpg.csv`:

1. Read the origin column (column 7, strings) and get separate mpg arrays for US and Japanese cars;
2. Use the bootstrap to compute a 95% confidence interval for each group's average mpg;
3. Use a permutation test to decide whether "Japanese cars have higher average mpg than US cars" is significant (one-sided p-value);
4. Write your conclusion in 3–4 sentences, including the limitations of this data (1970–1982).

# %%
# BEGIN SOLUTION
origin = np.genfromtxt("mpg.csv", delimiter=",", skip_header=1, usecols=7, dtype=str)
us, jp = mpg[origin == "usa"], mpg[origin == "japan"]

def boot_ci(x, n=10_000):
    m = x[rng.integers(0, len(x), size=(n, len(x)))].mean(axis=1)
    return np.percentile(m, [2.5, 97.5])

print("USA:", us.mean().round(2), boot_ci(us).round(2))
print("Japan:", jp.mean().round(2), boot_ci(jp).round(2))
obs = jp.mean() - us.mean()
pool = np.r_[us, jp]
cnt = 0
for _ in range(10_000):
    p = rng.permutation(pool)
    cnt += (p[len(us):].mean() - p[:len(us)].mean()) >= obs
print("Difference:", obs.round(2), " p-value:", cnt / 10_000)
# END SOLUTION

# %% md
### Homework 3: Questions to think about (20 points)

1. Fancy indexing `a[[1, 2]]` returns a copy, while the slice `a[1:3]` returns a view. Write code that demonstrates each.
2. In the A/B test of Example 3, if each group had 10,000 people and the order rates were still 5.2% and 6.8%, would the p-value get bigger or smaller? Change the code and check.

# %% md
*Write your answers here:*

1.
2.

# %% md
---
## Lesson summary

- Reading data: `genfromtxt` (handles missing values) / `loadtxt`; saving: `np.save` / `np.savez`.
- Fancy indexing: pick elements with integer arrays, together with `argsort`, `choice` and lookup tables; it returns a copy.
- Randomness: `default_rng(seed)`; Monte Carlo = average over many random simulations; bootstrap = resample with replacement to estimate uncertainty; permutation test = shuffle the labels to see whether a difference could be chance.
- Linear algebra: `@` for weighted totals; `solve` for systems of equations; `lstsq` for least-squares fitting (linear regression).

**Next lesson**: the data scientist's "toolbox": timing, dates and time zones, CSV and JSON.

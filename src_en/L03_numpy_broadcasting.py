# %% md
# Lesson 3: Advanced NumPy I — Broadcasting, Vectorization and Reshaping

**Learning goals**: by the end of this lesson you should be able to

1. Use the broadcasting rules to decide whether two arrays of different shapes can be combined, and what the result's shape is;
2. Rewrite "for loop" code as vectorized code, and show the difference with timings;
3. Use common array methods fluently: sorting, de-duplicating, cumulative sums, `clip`, `round` and more;
4. Change array structure with `reshape`, `newaxis`, transposing, joining (`concatenate`/`stack`) and splitting.

**Class pacing (about 2 hours)**: review 10 min → explanation and demos 55 min → in-class exercises 40 min → wrap-up 15 min

# %%
import numpy as np
import time
rng = np.random.default_rng(7)

# %% md
## 1. Broadcasting

Last lesson we did `prices * 0.8`: an array times a number. Behind the scenes NumPy "stretches" `0.8` to the same shape as `prices`. This automatic stretching is called **broadcasting**.

**Broadcasting rules** (compare dimensions one by one, starting from the rightmost):

1. The two dimensions are equal → fine;
2. One of them is 1 → it is "stretched" to the other's length;
3. Different numbers of dimensions → pad the shorter shape with 1s on the **left**, then compare;
4. None of the above → error `operands could not be broadcast together`.

Example: `(3, 4)` and `(4,)` → `(3, 4)` and `(1, 4)` → result `(3, 4)` ✅
`(3, 4)` and `(3,)` → `(3, 4)` and `(1, 3)` → 4 ≠ 3 ❌

# %%
scores = np.array([[78, 85, 92],
                   [64, 70, 58],
                   [90, 95, 98],
                   [55, 80, 71]])           # 4 students × 3 courses, shape (4, 3)
bonus = np.array([0, 5, 2])                 # bonus points per course, shape (3,)

print(scores + bonus)                       # (4,3) + (3,) -> (4,3)

# Subtract each course's mean (centering)
centered = scores - scores.mean(axis=0)     # (4,3) - (3,)
print(centered.round(1))

# %% md
### Broadcasting across rows: you need `newaxis` or `keepdims`

To subtract each student's **own** average, note that `scores.mean(axis=1)` has shape `(4,)`, which clashes with `(4, 3)` if you subtract directly. The fix is to turn it into `(4, 1)`:

# %%
row_mean = scores.mean(axis=1)
print(row_mean.shape)

try:
    scores - row_mean
except ValueError as e:
    print("Error:", e)

print((scores - row_mean[:, np.newaxis]).round(1))         # option 1: newaxis
print((scores - scores.mean(axis=1, keepdims=True)).round(1))  # option 2: keepdims

# %% md
### A classic use of broadcasting: outer products / all pairs

Combining an `(n, 1)` column with an `(m,)` row gives an `(n, m)` table, for example a multiplication table or a pairwise distance matrix.

# %%
a = np.arange(1, 10)
print(a[:, np.newaxis] * a)        # 9×9 multiplication table

# Coordinates of 5 cities (in km); compute the straight-line distance between every pair
cities = rng.uniform(0, 100, size=(5, 2))
diff = cities[:, np.newaxis, :] - cities[np.newaxis, :, :]   # (5,1,2) - (1,5,2) -> (5,5,2)
dist = np.sqrt((diff ** 2).sum(axis=-1))
print(dist.round(1))

# %% md
## 2. Vectorization

**Vectorization** = replacing Python for loops with whole-array operations. Benefits: shorter code, faster code, and code that looks more like the math formula.

In NumPy all of these are vectorized: arithmetic, comparisons, **universal functions (ufuncs)** such as `np.sqrt`, `np.exp`, `np.log`, `np.abs`, `np.maximum`, and aggregations like `sum`/`mean`.

Example: compute BMI and flag overweight.

# %%
n = 200_000
height = rng.normal(1.70, 0.1, n)      # metres
weight = rng.normal(68, 12, n)          # kilograms

def bmi_loop(h, w):
    out = []
    for hi, wi in zip(h, w):
        out.append(wi / hi ** 2)
    return np.array(out)

t0 = time.perf_counter(); b1 = bmi_loop(height, weight); t1 = time.perf_counter()
b2 = weight / height ** 2;                               t2 = time.perf_counter()
print(f"Loop: {(t1-t0)*1000:.0f} ms   Vectorized: {(t2-t1)*1000:.2f} ms   Same result: {np.allclose(b1, b2)}")
print("Share overweight:", (b2 >= 25).mean().round(3))

# %% md
### Vectorizing if/else

An `if` inside a loop can usually be replaced by: a boolean mask, `np.where`, `np.select`, `np.clip`, `np.maximum`/`np.minimum`.

Example: tiered electricity pricing. The first 200 kWh cost 0.5 per kWh, 200–400 kWh cost 0.6, and anything above 400 costs 0.8.

# %%
usage = np.array([150, 230, 480, 90, 400, 610])

tier1 = np.minimum(usage, 200)
tier2 = np.clip(usage - 200, 0, 200)
tier3 = np.maximum(usage - 400, 0)
bill = tier1 * 0.5 + tier2 * 0.6 + tier3 * 0.8
print(bill)

# np.select: match conditions in order
level = np.select([usage <= 200, usage <= 400], ["low", "medium"], default="high")
print(level)

# %% md
## 3. Common array methods

| Purpose | Methods |
|---|---|
| Sorting | `np.sort(a)` (returns a new array), `a.sort()` (in place), `np.argsort(a)` (indices in sorted order) |
| Unique values and counts | `np.unique(a, return_counts=True)` |
| Cumulative | `cumsum`, `cumprod`, `np.diff` |
| Rounding | `round`, `np.floor`, `np.ceil` |
| Clipping | `clip(lo, hi)` |
| Quantiles | `np.percentile`, `np.median`, `np.quantile` |
| Searching | `np.argmax`, `np.argmin`, `np.nonzero`, `np.isin` |

# %%
sales = np.array([120, 95, 143, 143, 88, 210, 95, 167])

print("Sorted:", np.sort(sales))
print("Largest first:", np.sort(sales)[::-1])
order = np.argsort(sales)[::-1]
print("Indices of the top 3:", order[:3], "sales:", sales[order[:3]])

vals, counts = np.unique(sales, return_counts=True)
print("Unique:", vals, "counts:", counts)

print("Cumulative sales:", sales.cumsum())
print("Day-over-day change:", np.diff(sales))
print("Median:", np.median(sales), " 90th percentile:", np.percentile(sales, 90))
print("In the target list?", np.isin(sales, [95, 143]))

# %% md
## 4. Reshaping and combining arrays

- `reshape(rows, cols)`: change the shape, keeping the number of elements; write `-1` for one dimension to let NumPy work it out
- `ravel()` / `flatten()`: flatten to 1-D (the first returns a view when it can, the second always copies)
- `.T`: transpose
- `np.concatenate([a, b], axis=…)`: join along an existing dimension
- `np.vstack` / `np.hstack`: stack vertically / horizontally
- `np.stack([a, b], axis=…)`: stack along a **new** dimension
- `np.split` / `np.array_split`: split

# %%
x = np.arange(12)
m = x.reshape(3, -1)
print(m, m.shape)
print("Transposed:\n", m.T)
print("Flattened:", m.ravel())

q1 = np.array([[1, 2], [3, 4]])
q2 = np.array([[5, 6], [7, 8]])
print("vstack:\n", np.vstack([q1, q2]))
print("hstack:\n", np.hstack([q1, q2]))
print("stack shape:", np.stack([q1, q2]).shape)    # (2, 2, 2)

parts = np.array_split(np.arange(10), 3)
print("Split into 3 parts:", parts)

# %% md
### Example: turning 1-D hourly data into a "day × hour" table

# %%
hourly = rng.poisson(lam=30, size=24 * 7)     # visits per hour for one week
table = hourly.reshape(7, 24)
print("Total visits per day:", table.sum(axis=1))
print("Hour with the most visits on average:", table.mean(axis=0).argmax(), ":00")

# %% md
## 5. Real example: distances between Canadian cities (broadcasting + vectorization)

Given each city's latitude and longitude, use the **haversine formula** to compute distances on the sphere. Broadcasting computes the distance between every pair of cities at once, with no loops at all. (Coordinates are approximate city centres.)

# %%
cities = np.array(["Toronto", "Montreal", "Vancouver", "Calgary", "Ottawa", "Halifax", "Winnipeg", "Waterloo"])
lat = np.array([43.65, 45.50, 49.28, 51.05, 45.42, 44.65, 49.90, 43.46])
lon = np.array([-79.38, -73.57, -123.12, -114.07, -75.70, -63.58, -97.14, -80.52])

phi, lam = np.radians(lat), np.radians(lon)
dphi = phi[:, None] - phi[None, :]          # (8,1) - (1,8) -> (8,8)
dlam = lam[:, None] - lam[None, :]
a = np.sin(dphi / 2) ** 2 + np.cos(phi[:, None]) * np.cos(phi[None, :]) * np.sin(dlam / 2) ** 2
dist_km = 2 * 6371 * np.arcsin(np.sqrt(a))
print(dist_km.round(0).astype(int))

i, j = np.unravel_index(dist_km.argmax(), dist_km.shape)
print(f"Farthest pair: {cities[i]} - {cities[j]}, about {dist_km[i, j]:.0f} km")
nearest = np.where(np.eye(len(cities), dtype=bool), np.inf, dist_km).argmin(axis=1)   # exclude the city itself
for c, n in zip(cities, nearest):
    print(f"Closest to {c}: {cities[n]}")

# %% md
## 6. Real example: standardizing car data

Features come in very different units (car weights in the thousands of pounds, acceleration times of a dozen-odd seconds), so before comparing or modeling we often **standardize** them. Below we load real fuel-economy data (horsepower, weight, acceleration), standardize it in one line with broadcasting, and find the "most unusual" cars.

# %%
import urllib.request
urllib.request.urlretrieve("https://raw.githubusercontent.com/mwaskom/seaborn-data/master/mpg.csv", "mpg.csv")
cars = np.genfromtxt("mpg.csv", delimiter=",", skip_header=1, usecols=(3, 4, 5))   # horsepower, weight, acceleration
names = np.genfromtxt("mpg.csv", delimiter=",", skip_header=1, usecols=8, dtype=str)
ok = ~np.isnan(cars).any(axis=1)            # drop rows with missing values
cars, names = cars[ok], names[ok]
z = (cars - cars.mean(axis=0)) / cars.std(axis=0)       # (n,3) broadcast with (3,)
weirdness = np.sqrt((z ** 2).sum(axis=1))               # distance from the "average car"
for k in np.argsort(weirdness)[::-1][:3]:
    print(f"{names[k]:<30} hp {cars[k, 0]:.0f}  weight {cars[k, 1]:.0f}  accel {cars[k, 2]:.1f}s")

# %% md
---
## 🧪 In-class exercises

### Exercise 1: Will it broadcast?

Without running any code, work out for each pair of shapes below whether they broadcast and what the result shape is; then fill your answers into the dictionary `answers` (write `None` if they can't broadcast) and run the check.

| No. | Shape of A | Shape of B |
|---|---|---|
| a | (5, 3) | (3,) |
| b | (5, 3) | (5,) |
| c | (5, 1) | (1, 4) |
| d | (2, 1, 3) | (4, 1) |

# %%
# BEGIN SOLUTION
answers = {"a": (5, 3), "b": None, "c": (5, 4), "d": (2, 4, 3)}
# END SOLUTION

def check(sa, sb):
    try:
        return np.broadcast_shapes(sa, sb)
    except ValueError:
        return None

truth = {"a": check((5, 3), (3,)), "b": check((5, 3), (5,)),
         "c": check((5, 1), (1, 4)), "d": check((2, 1, 3), (4, 1))}
for k in truth:
    print(k, "your answer:", answers[k], " correct answer:", truth[k], "✅" if answers[k] == truth[k] else "❌")

# %% md
### Exercise 2: Standardizing (z-score)

For the `data` below (100 rows × 4 columns, each column a feature), standardize every column **without a loop**:

$$ z = \frac{x - \text{column mean}}{\text{column std}} $$

Store the result as `z`. After standardizing, each column's mean should be close to 0 and its standard deviation close to 1.

# %%
data = rng.normal(loc=[10, 50, 0, -5], scale=[2, 10, 1, 3], size=(100, 4))
# BEGIN SOLUTION
z = (data - data.mean(axis=0)) / data.std(axis=0)
# END SOLUTION
print(z.mean(axis=0).round(6), z.std(axis=0).round(6))

# %%
assert z.shape == (100, 4)
assert np.allclose(z.mean(axis=0), 0) and np.allclose(z.std(axis=0), 1)
print("✅ Exercise 2 passed")

# %% md
### Exercise 3: Remove the for loop

The function below uses a loop to compute "each number's distance from the array mean, flagging anything more than 2 standard deviations away as an outlier". Write a **vectorized** version `outliers_vec(a)` that returns the same boolean array, and compare the speed.

# %%
def outliers_loop(a):
    mean = sum(a) / len(a)
    std = (sum((v - mean) ** 2 for v in a) / len(a)) ** 0.5
    result = []
    for v in a:
        result.append(abs(v - mean) > 2 * std)
    return np.array(result)

def outliers_vec(a):
    # BEGIN SOLUTION
    return np.abs(a - a.mean()) > 2 * a.std()
    # END SOLUTION

sample = rng.normal(0, 1, 100_000)
t0 = time.perf_counter(); r1 = outliers_loop(sample); t1 = time.perf_counter()
r2 = outliers_vec(sample); t2 = time.perf_counter()
assert np.array_equal(r1, r2)
print(f"✅ Same result. Loop {(t1-t0)*1000:.0f} ms, vectorized {(t2-t1)*1000:.2f} ms, {r2.sum()} outliers")

# %% md
### Exercise 4: Reshaping and joining

1. Turn `np.arange(1, 25)` into a 4-row, 6-column `grid`.
2. Take the top-right 2×3 block of `grid` as `corner`.
3. Sum each row of `grid` and attach the sums as a new column on the right, giving a 4×7 `with_total`.

# %%
# BEGIN SOLUTION
grid = np.arange(1, 25).reshape(4, 6)
corner = grid[:2, -3:]
with_total = np.hstack([grid, grid.sum(axis=1, keepdims=True)])
# END SOLUTION
print(with_total)

# %%
assert grid.shape == (4, 6) and corner.tolist() == [[4, 5, 6], [10, 11, 12]]
assert with_total.shape == (4, 7) and with_total[:, -1].tolist() == [21, 57, 93, 129]
print("✅ Exercise 4 passed")

# %% md
---
## 📝 Homework

### Homework 1: An image is an array (40 points)

A grayscale image is a 2-D array where each value is a brightness from 0 to 255. Below we generate a 64×64 "image". Using **only vectorized operations**, produce:

1. `inverted`: the negative (255 minus the original value).
2. `brighter`: brightness +60, but never above 255 (use `clip`).
3. `binary`: pixels brighter than the mean set to 255, all others to 0.
4. `small`: shrunk to 32×32, each new pixel being the average of the matching 2×2 block. (Hint: `reshape(32, 2, 32, 2)`, then average over two axes.)
5. (Optional) Use `plt.imshow(img, cmap="gray")` from Matplotlib to see the result; we study plotting properly in Lesson 14.

# %%
yy, xx = np.mgrid[0:64, 0:64]
img = (128 + 100 * np.sin(xx / 6) * np.cos(yy / 9) + rng.normal(0, 10, (64, 64))).clip(0, 255).astype(np.uint8)

# BEGIN SOLUTION
img_i = img.astype(int)                 # convert to int first to avoid uint8 overflow wrap-around
inverted = 255 - img_i
brighter = (img_i + 60).clip(0, 255)
binary = np.where(img_i > img_i.mean(), 255, 0)
small = img_i.reshape(32, 2, 32, 2).mean(axis=(1, 3))
print(inverted.shape, brighter.max(), np.unique(binary), small.shape)
# END SOLUTION

# %% md
### Homework 2: Stock returns (40 points)

`prices` holds the closing prices of 5 stocks over 250 trading days (rows are days, columns are stocks).

1. Compute daily returns `returns = today / yesterday - 1`; the shape should be `(249, 5)`. (Hint: divide offset slices.)
2. Each stock's annualized volatility = standard deviation of daily returns × √252.
3. Each stock's cumulative return (last day / first day − 1), and the stock indices ranked from highest to lowest.
4. Each stock's **maximum drawdown**: the largest value of `1 - price / running maximum price`. (Hint: `np.maximum.accumulate`.)

# %%
daily = rng.normal(0.0004, 0.015, size=(250, 5)) + np.array([0, 0.0005, -0.0003, 0.001, 0])
prices = 100 * np.cumprod(1 + daily, axis=0)

# BEGIN SOLUTION
returns = prices[1:] / prices[:-1] - 1
vol = returns.std(axis=0) * np.sqrt(252)
total_ret = prices[-1] / prices[0] - 1
ranking = np.argsort(total_ret)[::-1]
running_max = np.maximum.accumulate(prices, axis=0)
max_drawdown = (1 - prices / running_max).max(axis=0)
print("Annualized volatility:", vol.round(3))
print("Cumulative return:", total_ret.round(3), " ranking:", ranking)
print("Maximum drawdown:", max_drawdown.round(3))
# END SOLUTION

# %% md
### Homework 3: Short answers (20 points)

1. In your own words: why does subtracting a `(4,)` array from a `(4, 3)` array fail, while subtracting a `(4, 1)` array works?
2. In Homework 1, why convert with `astype(int)` first? What happens if you do `img + 60` directly on `uint8`?

# %% md
*Write your answers here:*

1.
2.

# %% md
---
## Lesson summary

- **Broadcasting**: align shapes from the right; dimensions that are equal or 1 can be stretched; for row-wise operations use `[:, np.newaxis]` or `keepdims=True`.
- **Vectorization**: replace loops with array operations and ufuncs; `if/else` → masks, `where`, `select`, `clip`.
- **Array methods**: `sort/argsort`, `unique`, `cumsum/diff`, `percentile`, `isin`.
- **Reshaping**: `reshape(-1)`, `.T`, `concatenate/vstack/hstack/stack`, `split`.

**Next lesson**: Advanced NumPy II — fancy indexing, random simulation and an introduction to linear algebra.

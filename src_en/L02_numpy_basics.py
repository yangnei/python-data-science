# %% md
# Lesson 2: NumPy Basics — Arrays, Arithmetic and Boolean Masks

**Learning goals**: by the end of this lesson you should be able to

1. Explain how a NumPy array (`ndarray`) differs from a Python list, and why data science depends on it;
2. Create arrays in several ways and inspect `shape`, `ndim`, `dtype` and `size`;
3. Do element-wise arithmetic and common statistics (`sum`, `mean`, `max`, ...) on arrays, and understand the `axis` argument;
4. Filter data with indexing, slicing, boolean operators (`&`, `|`, `~`) and boolean masks.

**Class pacing (about 2 hours)**: explanation + demos 60 min → in-class exercises 45 min → review and wrap-up 15 min

> How to use this notebook: run each code cell in order in Colab (`Shift + Enter`). Places marked `TODO` are where you write your own code.

# %% md
## 0. Setup

Colab comes with NumPy preinstalled; just import it. By convention it is abbreviated `np`.

# %%
import numpy as np
print("NumPy version:", np.__version__)

# %% md
## 1. Why NumPy?

Python lists are flexible and can hold anything, but that flexibility makes them slow for numerical work: every element is a separate Python object.

What sets a NumPy array (`ndarray`) apart:

| | Python `list` | NumPy `ndarray` |
|---|---|---|
| Element type | Can be mixed | Uniform (one `dtype`) |
| Memory | Scattered object pointers | One contiguous block |
| Operations | Need a loop | Whole-array operations (vectorized) |
| Speed | Slow | Usually dozens of times faster |

A quick comparison first: multiply a million numbers by 2.

# %%
import time

py_list = list(range(1_000_000))
np_arr = np.arange(1_000_000)

t0 = time.perf_counter()
doubled_list = [x * 2 for x in py_list]
t1 = time.perf_counter()
doubled_arr = np_arr * 2
t2 = time.perf_counter()

print(f"List comprehension: {(t1 - t0) * 1000:.1f} ms")
print(f"NumPy array: {(t2 - t1) * 1000:.1f} ms")

# %% md
## 2. Creating arrays

The most common ways:

- `np.array(list)`: create from existing data
- `np.zeros`, `np.ones`, `np.full`: create an array filled with one value
- `np.arange(start, stop, step)`: like `range`, but returns an array
- `np.linspace(start, stop, num)`: `num` evenly spaced points over an interval (end point included)
- `np.random.default_rng(seed)`: a random number generator (a fixed `seed` makes results reproducible)

# %%
a = np.array([3, 1, 4, 1, 5, 9, 2, 6])
b = np.array([[1, 2, 3],
              [4, 5, 6]])

print(a)
print(b)
print("zeros:", np.zeros(4))
print("full:", np.full((2, 3), 7))
print("arange:", np.arange(0, 20, 5))
print("linspace:", np.linspace(0, 1, 5))

rng = np.random.default_rng(42)
print("Random integers:", rng.integers(1, 7, size=10))   # roll a die 10 times

# %% md
### Array attributes

- `shape`: the length of each dimension, e.g. `(2, 3)` means 2 rows and 3 columns
- `ndim`: the number of dimensions
- `size`: the total number of elements
- `dtype`: the element type, e.g. `int64`, `float64`, `bool`

# %%
for name, arr in [("a", a), ("b", b)]:
    print(f"{name}: shape={arr.shape}, ndim={arr.ndim}, size={arr.size}, dtype={arr.dtype}")

# dtype is "upcast" automatically: mixing integers and decimals gives float
print(np.array([1, 2, 3.5]).dtype)
# You can also convert by hand
print(np.array([1.9, 2.5, -0.7]).astype(int))   # note: the decimals are truncated, not rounded

# %% md
## 3. Array arithmetic

NumPy operations are **element-wise**: adding two arrays of the same shape adds the matching positions. When you combine an array with a single number, the number applies to every element.

# %%
prices = np.array([12.5, 8.0, 23.9, 5.5])
qty = np.array([2, 10, 1, 4])

print("Subtotals:", prices * qty)
print("20% off:", prices * 0.8)
print("Total:", (prices * qty).sum())
print("Squares:", qty ** 2)
print("Floor division and remainder:", qty // 3, qty % 3)

# %% md
### Common statistics and `axis`

For a 2-D array, `axis=0` means **collapse down the rows** (one value per column), and `axis=1` means **collapse across the columns** (one value per row).

Memory aid: `axis` is the dimension that "disappears".

# %%
# Scores of 3 students × 4 quizzes
scores = np.array([[78, 85, 92, 88],
                   [64, 70, 58, 75],
                   [90, 95, 98, 94]])

print("Overall mean:", scores.mean())
print("Mean per quiz (axis=0):", scores.mean(axis=0))
print("Mean per student (axis=1):", scores.mean(axis=1))
print("Best score per student:", scores.max(axis=1))
print("Quiz index of the best score:", scores.argmax(axis=1))
print("Standard deviation:", scores.std().round(2))

# %% md
## 4. Indexing and slicing

As with lists, indices start at 0 and negative numbers count from the end. For a 2-D array use `arr[row, col]`.

A slice `start:stop:step` includes start and excludes stop.

⚠️ **Important difference**: a NumPy slice is a **view** of the original array, so modifying the slice changes the original! Use `.copy()` when you need an independent copy.

# %%
print(scores[0])        # first row
print(scores[1, 2])     # row 2, column 3
print(scores[:, 0])     # first column
print(scores[-1, -2:])  # last two values of the last row
print(scores[::2])      # every other row

part = scores[0, :2]
part[0] = 0
print("After modifying the slice, the original array is:\n", scores)
scores[0, 0] = 78  # change it back

safe = scores[0, :2].copy()
safe[0] = -1
print("With copy() the original is unaffected:", scores[0])

# %% md
## 5. Boolean operations and boolean masks

Comparisons (`>`, `==`, `!=` ...) on an array return a **boolean array** of the same shape.

When combining several conditions:

- Use `&` (and), `|` (or), `~` (not); **do not** use `and` / `or` / `not`
- Put parentheses around each condition: `(x > 0) & (x < 10)`

Put a boolean array inside square brackets and you select the elements that are `True`. This is called a **boolean mask**.

# %%
temps = np.array([-5, 3, 12, 18, 25, 31, 22, 9, -2])

hot = temps > 20
print(hot)
print("Hot days:", temps[hot])
print("Mild days:", temps[(temps >= 10) & (temps <= 25)])
print("Extreme days:", temps[(temps < 0) | (temps > 30)])
print("Not below zero:", temps[~(temps < 0)])

# True counts as 1 and False as 0, so you can count and take proportions directly
print("Number of hot days:", hot.sum(), "share:", hot.mean())

# np.any / np.all
print("Any below zero?", np.any(temps < 0), "  All above -10?", np.all(temps > -10))

# %% md
### Modifying data with a mask, and `np.where`

# %%
readings = np.array([12.1, -999.0, 13.4, 12.8, -999.0, 14.0])  # -999 means a sensor fault

clean = readings.copy()
clean[clean == -999.0] = np.nan          # replace fault values with NaN (Not a Number)
print(clean)
print("Mean ignoring NaN:", np.nanmean(clean))

# np.where(condition, value if true, value if false)
labels = np.where(temps > 20, "hot", "not hot")
print(labels)

# %% md
## 6. Real example: four years of Seattle weather

Time to practise on real data: Seattle's daily precipitation (mm), high / low temperature (°C) and wind speed (m/s) for 2012–2015. We read the numeric columns straight into a NumPy array (`np.loadtxt` is covered in detail in Lesson 4; here we just use it).

# %%
import urllib.request
urllib.request.urlretrieve("https://raw.githubusercontent.com/vega/vega-datasets/main/data/seattle-weather.csv",
                           "seattle-weather.csv")
w = np.loadtxt("seattle-weather.csv", delimiter=",", skiprows=1, usecols=(1, 2, 3, 4))
precip, tmax, tmin, wind = w.T          # split into columns
print(w.shape, w[:3])

# %%
print("Total days:", len(precip))
print("Share of rainy days (precip > 0):", (precip > 0).mean().round(3))
print("Average yearly precipitation:", (precip.sum() / 4).round(0), "mm")
print("Hottest day:", tmax.max(), "°C, day index", tmax.argmax())
print("Freezing days (low < 0):", (tmin < 0).sum())
print("Average daily temperature range:", (tmax - tmin).mean().round(1), "°C")

# How many "miserable" days were cold, wet and windy at once?
bad = (tmax < 8) & (precip > 5) & (wind > 4)
print("Miserable days:", bad.sum())
print("Average wind speed on those days:", wind[bad].mean().round(1))

# %%
# Split into the 4 years (2012 is a leap year with 366 days) and compare precipitation
years = np.split(precip, [366, 366 + 365, 366 + 365 * 2])
for y, arr in zip([2012, 2013, 2014, 2015], years):
    print(y, "precipitation", arr.sum().round(0), "mm, rainy days:", (arr > 0).sum())

# %% md
**Conclusion**: Seattle's reputation for "always raining" is roughly true: a little over 40% of days have some precipitation, yet the yearly total is not remarkable (about 1,100 mm, similar to Shanghai). It rains often, but lightly.

# %% md
---
## 🧪 In-class exercises

### Exercise 1: Creating arrays

1. Use `np.arange` to create all **even** numbers from 1 to 20 (20 included) and store them as `evens`.
2. Use `np.linspace` to take 11 evenly spaced points between 0 and 100 and store them as `ticks`.
3. Create a 3×4 array filled with `0.5`, store it as `halves`, and print its `shape` and `dtype`.

# %%
# BEGIN SOLUTION
evens = np.arange(2, 21, 2)
ticks = np.linspace(0, 100, 11)
halves = np.full((3, 4), 0.5)
# END SOLUTION
print(evens)
print(ticks)
print(halves.shape, halves.dtype)

# %%
# Automatic check (just run it; no error means you got it right)
assert evens.tolist() == list(range(2, 21, 2))
assert np.allclose(ticks, [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100])
assert halves.shape == (3, 4) and np.all(halves == 0.5)
print("✅ Exercise 1 passed")

# %% md
### Exercise 2: Grade statistics

Below are the grades of 5 students in 3 courses (rows are students, columns are courses).

1. Compute the average for each course, `course_mean` (length 3).
2. Compute each student's total, `student_total` (length 5).
3. Find the index `best` of the student with the highest total.

# %%
grades = np.array([[82, 74, 90],
                   [55, 68, 61],
                   [91, 88, 95],
                   [70, 79, 66],
                   [64, 92, 73]])
# BEGIN SOLUTION
course_mean = grades.mean(axis=0)
student_total = grades.sum(axis=1)
best = student_total.argmax()
# END SOLUTION
print(course_mean, student_total, best)

# %%
assert np.allclose(course_mean, [72.4, 80.2, 77.0])
assert student_total.tolist() == [246, 184, 274, 215, 229]
assert best == 2
print("✅ Exercise 2 passed")

# %% md
### Exercise 3: Filtering with boolean masks

Keep using `grades`:

1. Count the **failing** grades (< 60) and store the count as `n_fail`.
2. Take all grades between 70 and 89 (both included) and store them as `mid` (a 1-D array).
3. Copy `grades` into `curved` and add 5 points to every grade below 65 (don't change the original `grades`).

# %%
# BEGIN SOLUTION
n_fail = (grades < 60).sum()
mid = grades[(grades >= 70) & (grades <= 89)]
curved = grades.copy()
curved[curved < 65] += 5
# END SOLUTION
print(n_fail, mid)
print(curved)

# %%
assert n_fail == 1
assert sorted(mid.tolist()) == [70, 73, 74, 79, 82, 88]
assert curved[1].tolist() == [60, 68, 66] and grades[1, 0] == 55
print("✅ Exercise 3 passed")

# %% md
### Exercise 4 (challenge): Dice simulation

Use `rng = np.random.default_rng(0)` to simulate rolling two dice 10,000 times, giving two arrays `d1` and `d2` of length 10,000.

1. Compute the sum of the two dice, `total`.
2. Estimate the probability that the sum equals 7, `p7` (the theoretical value is 1/6 ≈ 0.1667).
3. Estimate the probability that both dice show the same number, `p_double`.

# %%
rng = np.random.default_rng(0)
# BEGIN SOLUTION
d1 = rng.integers(1, 7, size=10_000)
d2 = rng.integers(1, 7, size=10_000)
total = d1 + d2
p7 = (total == 7).mean()
p_double = (d1 == d2).mean()
# END SOLUTION
print(f"P(sum=7) ≈ {p7:.4f}, P(double) ≈ {p_double:.4f}")

# %%
assert total.shape == (10_000,) and total.min() >= 2 and total.max() <= 12
assert abs(p7 - 1/6) < 0.02 and abs(p_double - 1/6) < 0.02
print("✅ Exercise 4 passed")

# %% md
---
## 📝 Homework

**How to submit**: complete it in this notebook, check that "Run all" (`Runtime → Run all`) gives no errors, then hand in the `.ipynb` file.

### Homework 1: City temperature analysis (40 points)

The code below generates a city's daily high temperature (°C) for the 365 days of a year. Complete the following:

1. The yearly average, maximum and minimum temperature, and on which day (index) the maximum occurs.
2. How many days are above 30°C? How many are below 0°C?
3. Reshape the array to `(52, 7)` (using only the first 364 days), compute the average temperature of each week as `weekly_mean`, and find the hottest week (index).
4. Build a label array of the same length, `season_label`: `"cold"` below 5°C, `"mild"` for 5–25°C, `"hot"` above 25°C. (Hint: `np.where` can be nested, or use `np.select`.)

# %%
rng = np.random.default_rng(2024)
day = np.arange(365)
daily_temp = (12 - 15 * np.cos(2 * np.pi * (day - 15) / 365) + rng.normal(0, 3, 365)).round(1)

# BEGIN SOLUTION
print("Mean:", daily_temp.mean().round(2), "Max:", daily_temp.max(), "Min:", daily_temp.min(),
      "Max on day", daily_temp.argmax())
print("Days > 30°C:", (daily_temp > 30).sum(), "  Days < 0°C:", (daily_temp < 0).sum())

weekly_mean = daily_temp[:364].reshape(52, 7).mean(axis=1)
print("Hottest week:", weekly_mean.argmax(), "average", weekly_mean.max().round(2))

season_label = np.where(daily_temp < 5, "cold", np.where(daily_temp <= 25, "mild", "hot"))
print({lab: int((season_label == lab).sum()) for lab in ["cold", "mild", "hot"]})
# END SOLUTION

# %% md
### Homework 2: Hand-written vs NumPy (30 points)

1. Write a **pure Python** function `py_mean_std(values)` that uses a loop to compute the mean and (population) standard deviation of a list and returns `(mean, std)`.
2. Check with `np.mean` and `np.std` that the results agree (use `np.isclose`).
3. Compare the run time of both approaches on 1,000,000 random numbers, and explain the difference in a sentence or two.

# %%
# BEGIN SOLUTION
def py_mean_std(values):
    n = len(values)
    mean = sum(values) / n
    var = sum((v - mean) ** 2 for v in values) / n
    return mean, var ** 0.5

data = np.random.default_rng(1).normal(50, 10, 1_000_000)
data_list = data.tolist()

t0 = time.perf_counter(); m1, s1 = py_mean_std(data_list); t1 = time.perf_counter()
m2, s2 = data.mean(), data.std(); t2 = time.perf_counter()
print(np.isclose(m1, m2), np.isclose(s1, s2))
print(f"Pure Python: {(t1-t0)*1000:.0f} ms, NumPy: {(t2-t1)*1000:.1f} ms")
# Explanation: NumPy loops in compiled C code over contiguous memory, avoiding the interpreter overhead of handling Python objects one at a time.
# END SOLUTION

# %% md
### Homework 3: Questions to think about (30 points; answer in words in the text cell below)

1. Do `scores[0, :2]` and `scores[[0], :2]` return the same shape? What is each one? (Try it.)
2. Why does `(temps > 0) and (temps < 20)` raise an error? What does the error message mean?
3. Give an example from your own life of a data problem that the "boolean mask" idea could solve.

# %% md
*Write your answers here:*

1.
2.
3.

# %% md
---
## Lesson summary

- `ndarray` has a uniform type and contiguous memory, so it is fast; it is the foundation of the whole Python data science ecosystem.
- Creating: `array`, `zeros`/`ones`/`full`, `arange`, `linspace`, `default_rng`.
- Operations are element-wise; statistics use `axis` to say which dimension "disappears".
- A slice is a **view**; use `.copy()` when you need independent data.
- Boolean mask = condition + square brackets; combine conditions with `& | ~` and parentheses.

**Next lesson**: broadcasting, or how arrays of different shapes are combined, plus vectorized thinking and reshaping tricks.

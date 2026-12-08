# %% md
# 第 2 课：NumPy 基础——数组、运算与布尔掩码

**本课目标**：学完这节课，你应该能够

1. 说清楚 NumPy 数组（`ndarray`）和 Python 列表的区别，以及为什么数据科学离不开它；
2. 用多种方式创建数组，并查看 `shape`、`ndim`、`dtype`、`size`；
3. 对数组做逐元素算术运算和常用统计（`sum`、`mean`、`max` 等），理解 `axis` 参数；
4. 用索引、切片、布尔运算（`&`、`|`、`~`）和布尔掩码筛选数据。

**课堂节奏（约 2 小时）**：讲解 + 演示 60 分钟 → 课堂练习 45 分钟 → 讲评与小结 15 分钟

> 使用方法：在 Colab 中依次运行每个代码格（`Shift + Enter`）。标有 `TODO` 的地方需要你自己写代码。

# %% md
## 0. 准备环境

Colab 已经预装了 NumPy，直接导入即可。按惯例简写为 `np`。

# %%
import numpy as np
print("NumPy 版本:", np.__version__)

# %% md
## 1. 为什么需要 NumPy？

Python 列表很灵活，可以放任何类型的东西，但正因为灵活，它做数值计算时很慢：每个元素都是一个独立的 Python 对象。

NumPy 数组（`ndarray`）的特点：

| | Python `list` | NumPy `ndarray` |
|---|---|---|
| 元素类型 | 可以混合 | 统一（同一个 `dtype`） |
| 内存 | 分散的对象指针 | 一整块连续内存 |
| 运算 | 需要写循环 | 整体运算（向量化） |
| 速度 | 慢 | 通常快几十倍 |

先看一个直观的对比：把一百万个数都乘以 2。

# %%
import time

py_list = list(range(1_000_000))
np_arr = np.arange(1_000_000)

t0 = time.perf_counter()
doubled_list = [x * 2 for x in py_list]
t1 = time.perf_counter()
doubled_arr = np_arr * 2
t2 = time.perf_counter()

print(f"列表推导式: {(t1 - t0) * 1000:.1f} ms")
print(f"NumPy 数组: {(t2 - t1) * 1000:.1f} ms")

# %% md
## 2. 创建数组

常用的几种方式：

- `np.array(列表)`：从已有数据创建
- `np.zeros`、`np.ones`、`np.full`：创建填满某个值的数组
- `np.arange(start, stop, step)`：类似 `range`，但返回数组
- `np.linspace(start, stop, num)`：在区间内均匀取 `num` 个点（包含终点）
- `np.random.default_rng(seed)`：随机数生成器（固定 `seed` 让结果可复现）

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
print("随机整数:", rng.integers(1, 7, size=10))   # 掷 10 次骰子

# %% md
### 数组的属性

- `shape`：每个维度的长度，例如 `(2, 3)` 表示 2 行 3 列
- `ndim`：维度个数
- `size`：元素总数
- `dtype`：元素类型，例如 `int64`、`float64`、`bool`

# %%
for name, arr in [("a", a), ("b", b)]:
    print(f"{name}: shape={arr.shape}, ndim={arr.ndim}, size={arr.size}, dtype={arr.dtype}")

# dtype 会自动"向上兼容"：整数和小数混在一起就变成 float
print(np.array([1, 2, 3.5]).dtype)
# 也可以手动转换
print(np.array([1.9, 2.5, -0.7]).astype(int))   # 注意：直接截断小数部分，不是四舍五入

# %% md
## 3. 数组算术

NumPy 的运算是**逐元素**（element-wise）的：两个形状相同的数组相加，就是对应位置相加。数组和一个数运算，这个数会作用到每一个元素上。

# %%
prices = np.array([12.5, 8.0, 23.9, 5.5])
qty = np.array([2, 10, 1, 4])

print("小计:", prices * qty)
print("打 8 折:", prices * 0.8)
print("总价:", (prices * qty).sum())
print("平方:", qty ** 2)
print("整除和取余:", qty // 3, qty % 3)

# %% md
### 常用统计函数与 `axis`

对二维数组，`axis=0` 表示**沿着行的方向压缩**（结果是每一列一个值），`axis=1` 表示**沿着列的方向压缩**（结果是每一行一个值）。

记忆方法：`axis` 指的是"被消掉"的那个维度。

# %%
# 3 名学生 × 4 次测验的成绩
scores = np.array([[78, 85, 92, 88],
                   [64, 70, 58, 75],
                   [90, 95, 98, 94]])

print("全部平均:", scores.mean())
print("每次测验的平均 (axis=0):", scores.mean(axis=0))
print("每个学生的平均 (axis=1):", scores.mean(axis=1))
print("每个学生的最高分:", scores.max(axis=1))
print("最高分所在的测验编号:", scores.argmax(axis=1))
print("标准差:", scores.std().round(2))

# %% md
## 4. 索引与切片

和列表一样，下标从 0 开始，负数表示从后往前数。二维数组用 `arr[行, 列]`。

切片 `start:stop:step` 左闭右开。

⚠️ **重要区别**：NumPy 的切片是原数组的**视图（view）**，修改切片会改到原数组！需要独立副本时用 `.copy()`。

# %%
print(scores[0])        # 第一行
print(scores[1, 2])     # 第 2 行第 3 列
print(scores[:, 0])     # 第一列
print(scores[-1, -2:])  # 最后一行的最后两个
print(scores[::2])      # 隔一行取一行

part = scores[0, :2]
part[0] = 0
print("修改切片后，原数组变成:\n", scores)
scores[0, 0] = 78  # 改回来

safe = scores[0, :2].copy()
safe[0] = -1
print("用 copy() 后原数组不受影响:", scores[0])

# %% md
## 5. 布尔运算与布尔掩码

比较运算（`>`、`==`、`!=` …）作用在数组上，返回同样形状的**布尔数组**。

组合多个条件时：

- 用 `&`（与）、`|`（或）、`~`（非），**不要**用 `and` / `or` / `not`
- 每个条件都要加括号：`(x > 0) & (x < 10)`

把布尔数组放进方括号里，就能筛选出为 `True` 的元素，这叫**布尔掩码（boolean mask）**。

# %%
temps = np.array([-5, 3, 12, 18, 25, 31, 22, 9, -2])

hot = temps > 20
print(hot)
print("高温天:", temps[hot])
print("温和天:", temps[(temps >= 10) & (temps <= 25)])
print("极端天:", temps[(temps < 0) | (temps > 30)])
print("非零下:", temps[~(temps < 0)])

# True 当作 1，False 当作 0，所以可以直接计数和求比例
print("高温天数:", hot.sum(), "占比:", hot.mean())

# np.any / np.all
print("有没有零下?", np.any(temps < 0), "  全都高于 -10?", np.all(temps > -10))

# %% md
### 用掩码修改数据，以及 `np.where`

# %%
readings = np.array([12.1, -999.0, 13.4, 12.8, -999.0, 14.0])  # -999 表示传感器故障

clean = readings.copy()
clean[clean == -999.0] = np.nan          # 把故障值换成 NaN（Not a Number）
print(clean)
print("忽略 NaN 的平均值:", np.nanmean(clean))

# np.where(条件, 为真时的值, 为假时的值)
labels = np.where(temps > 20, "热", "不热")
print(labels)

# %% md
## 6. 真实例子：西雅图四年的天气

学了这么多，用一份真实数据练练手：西雅图 2012–2015 年每天的降水量（mm）、最高 / 最低气温（°C）、风速（m/s）。我们直接把数值列读成 NumPy 数组（`np.loadtxt` 第 4 课会细讲，这里先用起来）。

# %%
import urllib.request
urllib.request.urlretrieve("https://raw.githubusercontent.com/vega/vega-datasets/main/data/seattle-weather.csv",
                           "seattle-weather.csv")
w = np.loadtxt("seattle-weather.csv", delimiter=",", skiprows=1, usecols=(1, 2, 3, 4))
precip, tmax, tmin, wind = w.T          # 按列拆开
print(w.shape, w[:3])

# %%
print("一共", len(precip), "天")
print("下雨天（降水 > 0）占比:", (precip > 0).mean().round(3))
print("年均降水量:", (precip.sum() / 4).round(0), "mm")
print("最热的一天:", tmax.max(), "°C，第", tmax.argmax(), "天")
print("结冰天数（最低气温 < 0）:", (tmin < 0).sum())
print("日温差平均:", (tmax - tmin).mean().round(1), "°C")

# 又冷又湿又大风的"糟糕天气"有多少天？
bad = (tmax < 8) & (precip > 5) & (wind > 4)
print("糟糕天气:", bad.sum(), "天")
print("这些天的平均风速:", wind[bad].mean().round(1))

# %%
# 按年份拆成 4 段（2012 是闰年 366 天），比较每年的降水
years = np.split(precip, [366, 366 + 365, 366 + 365 * 2])
for y, arr in zip([2012, 2013, 2014, 2015], years):
    print(y, "年降水", arr.sum().round(0), "mm，下雨", (arr > 0).sum(), "天")

# %% md
**结论**：西雅图"总在下雨"的名声大致属实——四成多的日子有降水，但年降水总量并不惊人（约 1100 mm，和上海差不多），是"下得勤、下得小"。

# %% md
---
## 🧪 课堂练习

### 练习 1：创建数组

1. 用 `np.arange` 创建 1 到 20（含 20）的所有**偶数**，存为 `evens`。
2. 用 `np.linspace` 在 0 到 100 之间均匀取 11 个点，存为 `ticks`。
3. 创建一个 3×4、全是 `0.5` 的数组，存为 `halves`，并打印它的 `shape` 和 `dtype`。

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
# 自动检查（运行即可，没有报错说明做对了）
assert evens.tolist() == list(range(2, 21, 2))
assert np.allclose(ticks, [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100])
assert halves.shape == (3, 4) and np.all(halves == 0.5)
print("✅ 练习 1 通过")

# %% md
### 练习 2：成绩统计

下面是 5 名学生 3 门课的成绩（行是学生，列是课程）。

1. 计算每门课的平均分 `course_mean`（长度 3）。
2. 计算每个学生的总分 `student_total`（长度 5）。
3. 找出总分最高的学生的下标 `best`。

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
print("✅ 练习 2 通过")

# %% md
### 练习 3：布尔掩码筛选

继续用 `grades`：

1. 统计所有成绩中**不及格（< 60）**的个数，存为 `n_fail`。
2. 取出所有在 70 到 89 分之间（含两端）的成绩，存为 `mid`（一维数组）。
3. 把 `grades` 复制一份为 `curved`，给所有低于 65 分的成绩加 5 分（不要改动原来的 `grades`）。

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
print("✅ 练习 3 通过")

# %% md
### 练习 4（挑战）：掷骰子模拟

用 `rng = np.random.default_rng(0)` 模拟掷两颗骰子 10,000 次，得到两个长度为 10,000 的数组 `d1`、`d2`。

1. 计算两颗骰子点数之和 `total`。
2. 估计"点数之和等于 7"的概率 `p7`（理论值是 1/6 ≈ 0.1667）。
3. 估计"两颗骰子点数相同"的概率 `p_double`。

# %%
rng = np.random.default_rng(0)
# BEGIN SOLUTION
d1 = rng.integers(1, 7, size=10_000)
d2 = rng.integers(1, 7, size=10_000)
total = d1 + d2
p7 = (total == 7).mean()
p_double = (d1 == d2).mean()
# END SOLUTION
print(f"P(和=7) ≈ {p7:.4f}, P(对子) ≈ {p_double:.4f}")

# %%
assert total.shape == (10_000,) and total.min() >= 2 and total.max() <= 12
assert abs(p7 - 1/6) < 0.02 and abs(p_double - 1/6) < 0.02
print("✅ 练习 4 通过")

# %% md
---
## 📝 课后作业

**提交方式**：在本笔记本里完成，确认"全部运行"（`代码执行程序 → 全部运行`）没有报错后，把 `.ipynb` 文件提交。

### 作业 1：城市气温分析（40 分）

下面的代码生成了某城市一年 365 天的日最高气温（单位 °C）。请完成：

1. 全年平均气温、最高气温、最低气温，以及最高温出现在第几天（下标）。
2. 有多少天高于 30°C？有多少天低于 0°C？
3. 把数组变形成 `(52, 7)`（只取前 364 天），算出每周平均气温 `weekly_mean`，并找出最热的一周（下标）。
4. 生成一个同长度的标签数组 `season_label`：低于 5°C 为 `"cold"`，5–25°C 为 `"mild"`，高于 25°C 为 `"hot"`。（提示：`np.where` 可以嵌套，或用 `np.select`）

# %%
rng = np.random.default_rng(2024)
day = np.arange(365)
daily_temp = (12 - 15 * np.cos(2 * np.pi * (day - 15) / 365) + rng.normal(0, 3, 365)).round(1)

# BEGIN SOLUTION
print("平均:", daily_temp.mean().round(2), "最高:", daily_temp.max(), "最低:", daily_temp.min(),
      "最高温在第", daily_temp.argmax(), "天")
print("> 30°C 天数:", (daily_temp > 30).sum(), "  < 0°C 天数:", (daily_temp < 0).sum())

weekly_mean = daily_temp[:364].reshape(52, 7).mean(axis=1)
print("最热的一周:", weekly_mean.argmax(), "平均", weekly_mean.max().round(2))

season_label = np.where(daily_temp < 5, "cold", np.where(daily_temp <= 25, "mild", "hot"))
print({lab: int((season_label == lab).sum()) for lab in ["cold", "mild", "hot"]})
# END SOLUTION

# %% md
### 作业 2：手写 vs NumPy（30 分）

1. 写一个**纯 Python** 函数 `py_mean_std(values)`，用循环计算列表的平均值和（总体）标准差，返回 `(mean, std)`。
2. 用 `np.mean` 和 `np.std` 验证结果一致（用 `np.isclose`）。
3. 对 1,000,000 个随机数比较两种做法的耗时，用一两句话解释差别。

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
print(f"纯 Python: {(t1-t0)*1000:.0f} ms, NumPy: {(t2-t1)*1000:.1f} ms")
# 解释：NumPy 在连续内存上用编译好的 C 代码循环，避免了逐个 Python 对象的解释开销。
# END SOLUTION

# %% md
### 作业 3：思考题（30 分，用文字回答，写在下面的文本格里）

1. `scores[0, :2]` 和 `scores[[0], :2]` 返回的形状一样吗？分别是什么？（动手试一试）
2. 为什么 `(temps > 0) and (temps < 20)` 会报错？报错信息说的是什么意思？
3. 举一个你身边可以用"布尔掩码"思路解决的数据问题。

# %% md
*在这里写你的答案：*

1.
2.
3.

# %% md
---
## 本课小结

- `ndarray` 类型统一、内存连续，运算快，是整个 Python 数据科学生态的地基。
- 创建：`array`、`zeros`/`ones`/`full`、`arange`、`linspace`、`default_rng`。
- 运算是逐元素的；统计函数用 `axis` 指定"消掉"哪个维度。
- 切片是**视图**，需要独立数据时 `.copy()`。
- 布尔掩码 = 条件 + 方括号；组合条件用 `& | ~` 并加括号。

**下节课预告**：广播（broadcasting）——形状不同的数组怎么运算？以及向量化思维和数组变形技巧。

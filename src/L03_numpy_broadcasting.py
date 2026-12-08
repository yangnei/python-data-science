# %% md
# 第 3 课：NumPy 进阶 I——广播、向量化与数组变形

**本课目标**：学完这节课，你应该能够

1. 用广播规则判断两个不同形状的数组能否运算，以及结果的形状；
2. 把"写 for 循环"的代码改写成向量化代码，并用计时说明差别；
3. 熟练使用常用数组方法：排序、去重、累计、`clip`、`round` 等；
4. 用 `reshape`、`newaxis`、转置、拼接（`concatenate`/`stack`）、拆分来改变数组结构。

**课堂节奏（约 2 小时）**：复习 10 分钟 → 讲解演示 55 分钟 → 课堂练习 40 分钟 → 小结 15 分钟

# %%
import numpy as np
import time
rng = np.random.default_rng(7)

# %% md
## 1. 广播（Broadcasting）

上节课我们做过 `prices * 0.8`：一个数组乘以一个数。其实 NumPy 是把 `0.8` "扩展"成了和 `prices` 一样的形状。这种自动扩展机制叫**广播**。

**广播规则**（从最右边的维度开始，逐个比较）：

1. 两个维度相等 → 可以；
2. 其中一个是 1 → 把它"拉伸"成另一个的长度；
3. 维度个数不同 → 在形状**左边**补 1 再比较；
4. 以上都不满足 → 报错 `operands could not be broadcast together`。

例：`(3, 4)` 和 `(4,)` → `(3, 4)` 和 `(1, 4)` → 结果 `(3, 4)` ✅
`(3, 4)` 和 `(3,)` → `(3, 4)` 和 `(1, 3)` → 4 ≠ 3 ❌

# %%
scores = np.array([[78, 85, 92],
                   [64, 70, 58],
                   [90, 95, 98],
                   [55, 80, 71]])           # 4 名学生 × 3 门课, shape (4, 3)
bonus = np.array([0, 5, 2])                 # 每门课的加分, shape (3,)

print(scores + bonus)                       # (4,3) + (3,) -> (4,3)

# 每门课减去该课平均分（中心化）
centered = scores - scores.mean(axis=0)     # (4,3) - (3,)
print(centered.round(1))

# %% md
### 按"行"广播：需要 `newaxis` 或 `keepdims`

如果想让每个学生减去**自己的**平均分，`scores.mean(axis=1)` 的形状是 `(4,)`，直接相减会和 `(4, 3)` 冲突。办法是把它变成 `(4, 1)`：

# %%
row_mean = scores.mean(axis=1)
print(row_mean.shape)

try:
    scores - row_mean
except ValueError as e:
    print("报错:", e)

print((scores - row_mean[:, np.newaxis]).round(1))         # 方法一：newaxis
print((scores - scores.mean(axis=1, keepdims=True)).round(1))  # 方法二：keepdims

# %% md
### 广播的经典用法：外积 / 两两组合

一个 `(n, 1)` 的列和一个 `(m,)` 的行运算，会得到 `(n, m)` 的表格。例如乘法表、两两距离矩阵。

# %%
a = np.arange(1, 10)
print(a[:, np.newaxis] * a)        # 9×9 乘法表

# 5 个城市的坐标（单位 km），计算两两之间的直线距离
cities = rng.uniform(0, 100, size=(5, 2))
diff = cities[:, np.newaxis, :] - cities[np.newaxis, :, :]   # (5,1,2) - (1,5,2) -> (5,5,2)
dist = np.sqrt((diff ** 2).sum(axis=-1))
print(dist.round(1))

# %% md
## 2. 向量化（Vectorization）

**向量化** = 用整个数组的运算代替 Python 的 for 循环。好处：代码更短、更快、更接近数学公式。

NumPy 中这些都是向量化的：算术运算、比较运算、**通用函数（ufunc）**如 `np.sqrt`、`np.exp`、`np.log`、`np.abs`、`np.maximum`，以及 `sum`/`mean` 等聚合函数。

例：计算 BMI 并判断是否超重。

# %%
n = 200_000
height = rng.normal(1.70, 0.1, n)      # 米
weight = rng.normal(68, 12, n)          # 公斤

def bmi_loop(h, w):
    out = []
    for hi, wi in zip(h, w):
        out.append(wi / hi ** 2)
    return np.array(out)

t0 = time.perf_counter(); b1 = bmi_loop(height, weight); t1 = time.perf_counter()
b2 = weight / height ** 2;                               t2 = time.perf_counter()
print(f"循环: {(t1-t0)*1000:.0f} ms   向量化: {(t2-t1)*1000:.2f} ms   结果一致: {np.allclose(b1, b2)}")
print("超重比例:", (b2 >= 25).mean().round(3))

# %% md
### 把 if/else 向量化

循环里的 `if` 通常可以换成：布尔掩码、`np.where`、`np.select`、`np.clip`、`np.maximum`/`np.minimum`。

例：阶梯电价——前 200 度 0.5 元/度，200–400 度 0.6 元/度，超过 400 度 0.8 元/度。

# %%
usage = np.array([150, 230, 480, 90, 400, 610])

tier1 = np.minimum(usage, 200)
tier2 = np.clip(usage - 200, 0, 200)
tier3 = np.maximum(usage - 400, 0)
bill = tier1 * 0.5 + tier2 * 0.6 + tier3 * 0.8
print(bill)

# np.select：按条件依次匹配
level = np.select([usage <= 200, usage <= 400], ["低", "中"], default="高")
print(level)

# %% md
## 3. 常用数组方法

| 用途 | 方法 |
|---|---|
| 排序 | `np.sort(a)`（返回新数组）、`a.sort()`（原地）、`np.argsort(a)`（排序后的下标） |
| 去重计数 | `np.unique(a, return_counts=True)` |
| 累计 | `cumsum`、`cumprod`、`np.diff` |
| 取整 | `round`、`np.floor`、`np.ceil` |
| 截断 | `clip(lo, hi)` |
| 分位数 | `np.percentile`、`np.median`、`np.quantile` |
| 查找 | `np.argmax`、`np.argmin`、`np.nonzero`、`np.isin` |

# %%
sales = np.array([120, 95, 143, 143, 88, 210, 95, 167])

print("排序:", np.sort(sales))
print("从大到小:", np.sort(sales)[::-1])
order = np.argsort(sales)[::-1]
print("销量前三的下标:", order[:3], "销量:", sales[order[:3]])

vals, counts = np.unique(sales, return_counts=True)
print("去重:", vals, "次数:", counts)

print("累计销量:", sales.cumsum())
print("日环比变化:", np.diff(sales))
print("中位数:", np.median(sales), " 第 90 百分位:", np.percentile(sales, 90))
print("是否在目标列表中:", np.isin(sales, [95, 143]))

# %% md
## 4. 数组变形与组合

- `reshape(行, 列)`：改变形状，元素总数不变；某一维写 `-1` 让 NumPy 自动推算
- `ravel()` / `flatten()`：拉平成一维（前者尽量返回视图，后者一定是副本）
- `.T`：转置
- `np.concatenate([a, b], axis=…)`：沿已有维度拼接
- `np.vstack` / `np.hstack`：竖着 / 横着拼
- `np.stack([a, b], axis=…)`：沿**新**维度堆叠
- `np.split` / `np.array_split`：拆分

# %%
x = np.arange(12)
m = x.reshape(3, -1)
print(m, m.shape)
print("转置:\n", m.T)
print("拉平:", m.ravel())

q1 = np.array([[1, 2], [3, 4]])
q2 = np.array([[5, 6], [7, 8]])
print("vstack:\n", np.vstack([q1, q2]))
print("hstack:\n", np.hstack([q1, q2]))
print("stack 形状:", np.stack([q1, q2]).shape)    # (2, 2, 2)

parts = np.array_split(np.arange(10), 3)
print("拆成 3 份:", parts)

# %% md
### 例子：把一维的小时数据整理成"天 × 小时"表格

# %%
hourly = rng.poisson(lam=30, size=24 * 7)     # 一周每小时的访问量
table = hourly.reshape(7, 24)
print("每天总访问:", table.sum(axis=1))
print("哪个小时平均访问最多:", table.mean(axis=0).argmax(), "点")

# %% md
## 5. 真实例子：加拿大城市之间的距离（广播 + 向量化）

给定城市的经纬度，用**半正矢公式（haversine）**计算球面距离。用广播一次算出所有城市两两之间的距离，不用写任何循环。（经纬度为各市中心的近似坐标）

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
print(f"最远的两个城市: {cities[i]} - {cities[j]}，约 {dist_km[i, j]:.0f} km")
nearest = np.where(np.eye(len(cities), dtype=bool), np.inf, dist_km).argmin(axis=1)   # 排除自己
for c, n in zip(cities, nearest):
    print(f"离 {c} 最近的是 {cities[n]}")

# %% md
## 6. 真实例子：汽车数据的标准化

不同特征的单位差别很大（车重几千磅、加速时间十几秒），比较或建模前常常需要**标准化**。下面读入真实的汽车油耗数据（马力、车重、加速时间），用广播一行完成标准化，再找出"最不寻常"的车。

# %%
import urllib.request
urllib.request.urlretrieve("https://raw.githubusercontent.com/mwaskom/seaborn-data/master/mpg.csv", "mpg.csv")
cars = np.genfromtxt("mpg.csv", delimiter=",", skip_header=1, usecols=(3, 4, 5))   # 马力, 车重, 加速
names = np.genfromtxt("mpg.csv", delimiter=",", skip_header=1, usecols=8, dtype=str)
ok = ~np.isnan(cars).any(axis=1)            # 去掉有缺失的行
cars, names = cars[ok], names[ok]
z = (cars - cars.mean(axis=0)) / cars.std(axis=0)       # (n,3) 与 (3,) 广播
weirdness = np.sqrt((z ** 2).sum(axis=1))               # 离"平均车"的距离
for k in np.argsort(weirdness)[::-1][:3]:
    print(f"{names[k]:<30} 马力 {cars[k, 0]:.0f}  车重 {cars[k, 1]:.0f}  加速 {cars[k, 2]:.1f}s")

# %% md
---
## 🧪 课堂练习

### 练习 1：广播判断

不运行代码，先在脑子里判断下面每一对形状能否广播、结果是什么形状；然后把答案填进字典 `answers`（不能广播就写 `None`），运行检查。

| 编号 | A 的形状 | B 的形状 |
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
    print(k, "你的答案:", answers[k], " 正确答案:", truth[k], "✅" if answers[k] == truth[k] else "❌")

# %% md
### 练习 2：标准化（z-score）

对下面的 `data`（100 行 × 4 列，每列是一个特征），**不用循环**，对每一列做标准化：

$$ z = \frac{x - \text{列平均}}{\text{列标准差}} $$

结果存为 `z`。标准化后每列平均应接近 0、标准差接近 1。

# %%
data = rng.normal(loc=[10, 50, 0, -5], scale=[2, 10, 1, 3], size=(100, 4))
# BEGIN SOLUTION
z = (data - data.mean(axis=0)) / data.std(axis=0)
# END SOLUTION
print(z.mean(axis=0).round(6), z.std(axis=0).round(6))

# %%
assert z.shape == (100, 4)
assert np.allclose(z.mean(axis=0), 0) and np.allclose(z.std(axis=0), 1)
print("✅ 练习 2 通过")

# %% md
### 练习 3：去掉 for 循环

下面的函数用循环计算"每个数离数组平均值的距离，超过 2 倍标准差的标记为异常"。请写一个**向量化**版本 `outliers_vec(a)`，返回同样的布尔数组，并比较速度。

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
print(f"✅ 结果一致。循环 {(t1-t0)*1000:.0f} ms，向量化 {(t2-t1)*1000:.2f} ms，异常值 {r2.sum()} 个")

# %% md
### 练习 4：变形与拼接

1. 把 `np.arange(1, 25)` 变成 4 行 6 列的 `grid`。
2. 取出 `grid` 的右上角 2×3 区域 `corner`。
3. 把 `grid` 的每一行求和，作为新的一列拼到 `grid` 右边，得到 4×7 的 `with_total`。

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
print("✅ 练习 4 通过")

# %% md
---
## 📝 课后作业

### 作业 1：图像就是数组（40 分）

一张灰度图片就是一个二维数组，每个值是 0–255 的亮度。下面生成了一张 64×64 的"图片"。请**只用向量化操作**完成：

1. `inverted`：反色（255 减去原值）。
2. `brighter`：亮度 +60，但不能超过 255（用 `clip`）。
3. `binary`：大于平均亮度的像素设为 255，否则 0。
4. `small`：缩小为 32×32，每个新像素是原图对应 2×2 方块的平均值。（提示：`reshape(32, 2, 32, 2)` 再对两个轴求平均）
5. （选做）安装好 Matplotlib 后可用 `plt.imshow(img, cmap="gray")` 看看效果——我们第 14 课会正式学画图。

# %%
yy, xx = np.mgrid[0:64, 0:64]
img = (128 + 100 * np.sin(xx / 6) * np.cos(yy / 9) + rng.normal(0, 10, (64, 64))).clip(0, 255).astype(np.uint8)

# BEGIN SOLUTION
img_i = img.astype(int)                 # 先转成 int，避免 uint8 溢出回绕
inverted = 255 - img_i
brighter = (img_i + 60).clip(0, 255)
binary = np.where(img_i > img_i.mean(), 255, 0)
small = img_i.reshape(32, 2, 32, 2).mean(axis=(1, 3))
print(inverted.shape, brighter.max(), np.unique(binary), small.shape)
# END SOLUTION

# %% md
### 作业 2：股票收益计算（40 分）

`prices` 是 5 支股票 250 个交易日的收盘价（行是交易日，列是股票）。

1. 计算每日收益率 `returns = 今天/昨天 - 1`，形状应为 `(249, 5)`。（提示：切片错位相除）
2. 每支股票的年化波动率 = 日收益率标准差 × √252。
3. 每支股票的累计收益（最后一天 / 第一天 − 1），按从高到低给出股票编号。
4. 计算每支股票的**最大回撤**：`1 - 价格 / 历史最高价` 的最大值。（提示：`np.maximum.accumulate`）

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
print("年化波动率:", vol.round(3))
print("累计收益:", total_ret.round(3), " 排名:", ranking)
print("最大回撤:", max_drawdown.round(3))
# END SOLUTION

# %% md
### 作业 3：简答（20 分）

1. 用自己的话解释：为什么 `(4, 3)` 的数组减去 `(4,)` 的数组会报错，而减去 `(4, 1)` 不会？
2. 作业 1 里，为什么要先 `astype(int)`？如果直接对 `uint8` 做 `img + 60` 会发生什么？

# %% md
*在这里写你的答案：*

1.
2.

# %% md
---
## 本课小结

- **广播**：从右往左对齐，相等或有一方为 1 就能扩展；需要按行操作时用 `[:, np.newaxis]` 或 `keepdims=True`。
- **向量化**：用数组运算和 ufunc 代替循环；`if/else` → 掩码、`where`、`select`、`clip`。
- **数组方法**：`sort/argsort`、`unique`、`cumsum/diff`、`percentile`、`isin`。
- **变形**：`reshape(-1)`、`.T`、`concatenate/vstack/hstack/stack`、`split`。

**下节课预告**：NumPy 进阶 II——花式索引、随机模拟与线性代数入门。

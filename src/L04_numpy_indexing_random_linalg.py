# %% md
# 第 4 课：NumPy 进阶 II——花式索引、随机模拟与线性代数入门

**本课目标**：学完这节课，你应该能够

1. 用 `np.genfromtxt` / `np.loadtxt` 直接把真实 CSV 读成数组，用 `np.save` / `np.load` 保存数组；
2. 用整数数组做**花式索引**（fancy indexing），对数据进行抽样、重排、查表；
3. 用 `np.random.default_rng` 生成各种分布的随机数，并用**蒙特卡洛模拟**和**自助法（bootstrap）**回答实际问题；
4. 理解矩阵乘法 `@`，用它做加权汇总；用 `np.linalg.solve` 解线性方程组、用 `lstsq` 做最小二乘拟合。

**课堂节奏（约 2 小时）**：读写数据 10 分钟 → 花式索引 20 分钟 → 随机与模拟 35 分钟 → 线性代数 25 分钟 → 课堂练习 30 分钟

# %%
import numpy as np
rng = np.random.default_rng(2025)
np.set_printoptions(suppress=True, precision=3)

# %% md
## 1. 用 NumPy 读真实数据

今天用一份经典的真实数据：**1970–1982 年 398 款汽车的油耗数据**（UCI Auto MPG 数据集）。列包括：油耗 `mpg`（英里/加仑）、气缸数、排量、马力、车重（磅）、加速时间、年份、产地、车名。

`np.genfromtxt` 能处理缺失值（空格子变成 `nan`），`loadtxt` 更快但要求数据干净。NumPy 数组只能放一种类型，所以我们只读数值列。

# %%
import urllib.request
URL = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/mpg.csv"
urllib.request.urlretrieve(URL, "mpg.csv")

with open("mpg.csv") as f:
    header = f.readline().strip().split(",")
print(header)

cols = [0, 1, 2, 3, 4, 5, 6]               # 前 7 列是数值
cars = np.genfromtxt("mpg.csv", delimiter=",", skip_header=1, usecols=cols)
names = np.genfromtxt("mpg.csv", delimiter=",", skip_header=1, usecols=8, dtype=str)
print(cars.shape, names[:3])
print("有缺失的格子数:", np.isnan(cars).sum())

# %%
mpg, cyl, disp, hp, weight, accel, year = cars.T     # 按列拆成 7 个一维数组
print("平均油耗:", np.mean(mpg).round(1), "mpg")
print("马力平均（忽略缺失）:", np.nanmean(hp).round(1))

# 换算成国内常用的"百公里油耗"（升/100 公里）：235.215 / mpg
l_per_100km = 235.215 / mpg
print("最省油的车:", names[l_per_100km.argmin()], l_per_100km.min().round(2), "L/100km")

# %%
# 保存和读取 NumPy 自己的格式（速度快、保留类型）
np.save("cars.npy", cars)
np.savez("cars_parts.npz", mpg=mpg, weight=weight)
back = np.load("cars_parts.npz")
print(back["mpg"][:5], np.load("cars.npy").shape)

# %% md
## 2. 花式索引（Fancy Indexing）

除了切片和布尔掩码，还可以用**整数数组**当下标，一次取出任意位置的元素，顺序随你定。

- `a[[3, 0, 2]]`：取第 3、0、2 个
- `a[np.argsort(a)]`：按排序后的顺序重排
- `arr2d[行数组, 列数组]`：成对取元素
- 花式索引返回的是**副本**（不是视图）

# %%
idx = np.argsort(mpg)[::-1][:5]          # 油耗最好的 5 辆车的下标
for i in idx:
    print(f"{names[i]:<35} {mpg[i]:>5} mpg  {int(year[i]) + 1900}")

# %%
# 随机抽样 5 辆车（不放回）
sample_idx = rng.choice(len(mpg), size=5, replace=False)
print(sample_idx, names[sample_idx])

# 查表：把"气缸数"映射成"税档"，用一个数组当查找表
tax_table = np.array([0, 0, 0, 100, 150, 200, 300, 0, 500])   # 下标 = 气缸数
tax = tax_table[cyl.astype(int)]
print(np.unique(cyl), "→", np.unique(tax))

# %%
# 二维花式索引：从成绩表里取每个学生"最好的那一门"
scores = rng.integers(50, 100, size=(4, 3))
best_col = scores.argmax(axis=1)
print(scores)
print("每人最好成绩:", scores[np.arange(4), best_col])

# %% md
## 3. 随机数与模拟

`rng = np.random.default_rng(种子)` 是现在推荐的写法（旧写法 `np.random.seed` + `np.random.rand` 仍然常见，但不推荐）。

| 方法 | 用途 | 现实例子 |
|---|---|---|
| `rng.integers(lo, hi, size)` | 均匀整数 | 掷骰子、随机编号 |
| `rng.random(size)` | [0, 1) 均匀小数 | 概率事件是否发生 |
| `rng.normal(mean, std, size)` | 正态分布 | 身高、测量误差 |
| `rng.binomial(n, p, size)` | 二项分布 | 100 个访客里有几个下单 |
| `rng.poisson(lam, size)` | 泊松分布 | 每小时到店人数、客服来电数 |
| `rng.exponential(scale, size)` | 指数分布 | 两个顾客到达的间隔时间 |
| `rng.choice(a, size, p=…)` | 按概率抽样 | 按权重抽奖 |
| `rng.permutation(a)` / `rng.shuffle(a)` | 打乱 | 随机分组 |

# %%
print("掷骰子:", rng.integers(1, 7, 10))
print("身高:", rng.normal(170, 8, 5).round(1))
print("100 个访客转化 3%，5 天的下单数:", rng.binomial(100, 0.03, 5))
print("每小时来电:", rng.poisson(12, 8))
print("随机分 4 组:", np.array_split(rng.permutation(["A", "B", "C", "D", "E", "F", "G", "H"]), 4))

# %% md
### 例子 1：蒙特卡洛模拟——咖啡店备货

一家咖啡店每天早上烤可颂。每天需求大致服从均值 80 的泊松分布。每个可颂成本 1.2 元、售价 3.5 元，当天卖不完全部扔掉。**每天烤多少个，利润最高？**

蒙特卡洛的思路：随机模拟 10 万天，对每种备货量算平均利润，挑最大的。

# %%
demand = rng.poisson(80, size=100_000)          # 模拟 10 万天的需求
stock_options = np.arange(60, 111, 5)

profits = []
for stock in stock_options:
    sold = np.minimum(demand, stock)
    profit = sold * 3.5 - stock * 1.2
    profits.append(profit.mean())
profits = np.array(profits)

for s, p in zip(stock_options, profits):
    bar = "█" * int((p - profits.min()) / 3)
    print(f"备 {s:>3} 个: 平均利润 {p:6.1f} 元 {bar}")
print("最优备货量:", stock_options[profits.argmax()])

# %% md
用**广播**还能去掉这个 for 循环：把 `stock_options` 变成列 `(11, 1)`，和 `demand` `(100000,)` 一起运算得到 `(11, 100000)` 的利润表。

# %%
profit_table = np.minimum(demand, stock_options[:, None]) * 3.5 - stock_options[:, None] * 1.2
print(profit_table.shape, np.allclose(profit_table.mean(axis=1), profits))

# %% md
### 例子 2：自助法（Bootstrap）——平均值靠得住吗？

我们只有一份样本，怎么知道"平均油耗"的不确定性有多大？

**自助法**：从样本里**有放回地**重新抽样很多次，每次算一个平均值，这些平均值的分布就反映了估计的波动。取中间 95% 的范围，就是 95% 置信区间。

# %%
usa = mpg[np.char.find(np.genfromtxt("mpg.csv", delimiter=",", skip_header=1, usecols=7, dtype=str), "usa") >= 0]
print("美国车样本量:", len(usa), " 平均油耗:", usa.mean().round(2))

boot_idx = rng.integers(0, len(usa), size=(10_000, len(usa)))   # 一次生成 10000 组下标
boot_means = usa[boot_idx].mean(axis=1)
lo, hi = np.percentile(boot_means, [2.5, 97.5])
print(f"95% 置信区间: [{lo:.2f}, {hi:.2f}]")

# %% md
### 例子 3：A/B 测试——新按钮真的更好吗？

网站把访客随机分两组：A 组看旧按钮，1000 人中 52 人下单；B 组看新按钮，1000 人中 68 人下单。差异 1.6 个百分点，会不会只是运气？

**置换检验**思路：如果按钮其实没有区别，那把所有人的"下单/没下单"打乱后重新分组，差异有多大的可能达到 1.6 个百分点？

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
print(f"观察到的差异: {observed:.3f}，单侧 p 值 ≈ {p_value:.3f}")

# %% md
p 值约 0.07：如果按钮其实没区别，大约有 7% 的机会仅凭运气就看到这么大的差异。按常用的 5% 标准，**证据还不够充分**，建议继续收集数据。

## 4. 线性代数入门

### 4.1 矩阵乘法 `@`：加权汇总的利器

`A @ B`：A 的每一行和 B 的每一列做"对应相乘再相加"。要求 A 的列数 = B 的行数。

**例子：计算期末总评**。4 名学生 × 3 项成绩（作业、小测、期末项目），权重 40% / 20% / 40%。

# %%
grades = np.array([[85, 78, 92],
                   [70, 88, 65],
                   [95, 90, 98],
                   [60, 75, 80]])
weights = np.array([0.4, 0.2, 0.4])
print("总评:", grades @ weights)

# 多套权重方案一起算：(4,3) @ (3,2) -> (4,2)
schemes = np.array([[0.4, 0.3],
                    [0.2, 0.2],
                    [0.4, 0.5]])
print(grades @ schemes)

# %% md
**例子：投资组合**。3 支股票过去 5 天的日收益率，组合权重 50% / 30% / 20%，组合日收益 = 收益矩阵 @ 权重。

# %%
daily_ret = np.array([[0.012, -0.004, 0.006],
                      [-0.008, 0.010, 0.002],
                      [0.004, 0.003, -0.011],
                      [0.015, -0.002, 0.007],
                      [-0.003, 0.006, 0.001]])
w = np.array([0.5, 0.3, 0.2])
port = daily_ret @ w
print("组合日收益:", port)
print("5 天累计:", (np.prod(1 + port) - 1).round(4))
cov = np.cov(daily_ret, rowvar=False)               # 协方差矩阵 (3,3)
print("组合波动率（日）:", np.sqrt(w @ cov @ w).round(4))

# %% md
### 4.2 解线性方程组 `np.linalg.solve`

**例子：配方问题**。一家饮料厂用三种原料调配果汁，每升原料的糖、维生素 C、成本如下，要求配出的 10 升果汁含糖 900 克、维生素 C 4000 毫克。每种原料各用多少升？

| | 原料 A | 原料 B | 原料 C |
|---|---|---|---|
| 糖（克/升） | 120 | 80 | 60 |
| 维生素 C（毫克/升） | 300 | 500 | 350 |
| 体积（升） | 1 | 1 | 1 |

# %%
A = np.array([[120, 80, 60],
              [300, 500, 350],
              [1, 1, 1]])
b = np.array([900, 4000, 10])
x = np.linalg.solve(A, b)
print("A, B, C 各用（升）:", x.round(3))
print("验算:", A @ x)

# %% md
### 4.3 最小二乘拟合 `np.linalg.lstsq`

方程比未知数多时（数据点远多于参数），没有精确解，找"误差平方和最小"的解。这就是**线性回归**的数学核心（第 18 课会用 scikit-learn 再做一次）。

**例子：车越重越费油吗？** 用车重预测油耗：`mpg ≈ a + b × weight`。

# %%
X = np.column_stack([np.ones_like(weight), weight / 1000])   # 加一列 1 作为截距；车重换成千磅
coef, residuals, rank, _ = np.linalg.lstsq(X, mpg, rcond=None)
a_hat, b_hat = coef
print(f"mpg ≈ {a_hat:.2f} + ({b_hat:.2f}) × 车重(千磅)")

pred = X @ coef
r2 = 1 - ((mpg - pred) ** 2).sum() / ((mpg - mpg.mean()) ** 2).sum()
print(f"R² = {r2:.3f}（车重能解释约 {r2:.0%} 的油耗差异）")
print("一辆 3000 磅的车预计油耗:", round(a_hat + b_hat * 3, 1), "mpg")

# %% md
---
## 🧪 课堂练习

### 练习 1：花式索引

用 `mpg`、`year`、`names`：

1. 找出**油耗最差**（mpg 最低）的 3 辆车的名字，按从差到好排列，存为列表 `worst3`。
2. 找出 1980 年及以后（`year >= 80`）的车中油耗最好的那辆车的名字 `best_80s`。（提示：先用掩码得到下标 `np.nonzero`，或者在子数组上 `argmax` 后再映射回原数组）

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
print("✅ 练习 1 通过")

# %% md
### 练习 2：生日问题（蒙特卡洛）

一个 30 人的班级，至少有两个人生日相同的概率是多少？（忽略闰年，假设生日均匀分布在 365 天）

用 `rng.integers` 模拟 20,000 个班级，估计概率 `p_same`。（提示：生成 `(20000, 30)` 的数组；对每一行排序后，看相邻元素是否有相等的：`np.diff(np.sort(...), axis=1) == 0`）

理论值约 0.706。

# %%
# BEGIN SOLUTION
classes = rng.integers(0, 365, size=(20_000, 30))
same = (np.diff(np.sort(classes, axis=1), axis=1) == 0).any(axis=1)
p_same = same.mean()
# END SOLUTION
print(f"估计概率: {p_same:.3f}")
assert abs(p_same - 0.706) < 0.02
print("✅ 练习 2 通过")

# %% md
### 练习 3：矩阵乘法做账

一家小超市 3 家门店本周 4 种商品的销量矩阵 `qty`（门店 × 商品），单价 `price`、成本 `cost`：

1. 每家门店的销售额 `revenue`（长度 3）；
2. 每家门店的毛利 `margin`（长度 3）；
3. 每种商品在所有门店的总销量 `total_qty`（长度 4，提示：可以用 `np.ones(3) @ qty`）。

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
print("✅ 练习 3 通过")

# %% md
### 练习 4：多个变量的最小二乘

在车重之外再加入马力 `hp`，拟合 `mpg ≈ a + b × 车重(千磅) + c × 马力/100`。注意 `hp` 有缺失值，先用掩码去掉有缺失的行。算出系数 `coef2` 和 `r2_2`，和只用车重的 R² 比较。

# %%
# BEGIN SOLUTION
ok = ~np.isnan(hp)
X2 = np.column_stack([np.ones(ok.sum()), weight[ok] / 1000, hp[ok] / 100])
coef2 = np.linalg.lstsq(X2, mpg[ok], rcond=None)[0]
pred2 = X2 @ coef2
r2_2 = 1 - ((mpg[ok] - pred2) ** 2).sum() / ((mpg[ok] - mpg[ok].mean()) ** 2).sum()
# END SOLUTION
print("系数:", coef2.round(3), " R²:", round(r2_2, 3))
assert len(coef2) == 3 and 0.70 < r2_2 < 0.72
print("✅ 练习 4 通过")

# %% md
---
## 📝 课后作业

### 作业 1：排队模拟——银行要开几个窗口？（40 分）

一家银行营业厅早上 9–10 点，顾客到达间隔服从均值 1.5 分钟的指数分布（`rng.exponential(1.5)`），每位顾客办理时间服从均值 4 分钟的指数分布。

1. 写一个函数 `simulate(n_windows, rng)`：模拟一个小时内的顾客，按到达顺序分配给**最早空闲**的窗口，返回所有顾客的平均等待时间。（提示：用一个长度为 `n_windows` 的数组记录每个窗口"何时空闲"，每来一位顾客找 `argmin`）
2. 对 2、3、4、5 个窗口各模拟 500 次，比较平均等待时间。
3. 如果银行的目标是"平均等待不超过 3 分钟"，至少需要几个窗口？用一两句话写结论。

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
    print(f"{n} 个窗口: 平均等待 {res.mean():5.2f} 分钟（90% 的情况下不超过 {np.percentile(res, 90):5.2f}）")
# END SOLUTION

# %% md
### 作业 2：油耗数据的"美国 vs 日本"（40 分）

用 `mpg.csv`：

1. 读出产地列（第 7 列，字符串），分别得到美国车和日本车的 mpg 数组；
2. 用自助法分别计算两组平均油耗的 95% 置信区间；
3. 用置换检验判断"日本车平均油耗高于美国车"是否显著（单侧 p 值）；
4. 用 3–4 句话写出结论，并说明这份数据（1970–1982 年）的局限性。

# %%
# BEGIN SOLUTION
origin = np.genfromtxt("mpg.csv", delimiter=",", skip_header=1, usecols=7, dtype=str)
us, jp = mpg[origin == "usa"], mpg[origin == "japan"]

def boot_ci(x, n=10_000):
    m = x[rng.integers(0, len(x), size=(n, len(x)))].mean(axis=1)
    return np.percentile(m, [2.5, 97.5])

print("美国:", us.mean().round(2), boot_ci(us).round(2))
print("日本:", jp.mean().round(2), boot_ci(jp).round(2))
obs = jp.mean() - us.mean()
pool = np.r_[us, jp]
cnt = 0
for _ in range(10_000):
    p = rng.permutation(pool)
    cnt += (p[len(us):].mean() - p[:len(us)].mean()) >= obs
print("差异:", obs.round(2), " p 值:", cnt / 10_000)
# END SOLUTION

# %% md
### 作业 3：思考题（20 分）

1. 花式索引 `a[[1, 2]]` 返回副本，切片 `a[1:3]` 返回视图。各写一段代码证明这一点。
2. 例子 3 的 A/B 测试中，如果两组各有 10,000 人、下单率仍是 5.2% 和 6.8%，你觉得 p 值会变大还是变小？动手改代码验证。

# %% md
*在这里写你的答案：*

1.
2.

# %% md
---
## 本课小结

- 读数据：`genfromtxt`（能处理缺失）/ `loadtxt`；保存：`np.save` / `np.savez`。
- 花式索引：用整数数组取元素，配合 `argsort`、`choice`、查找表；返回副本。
- 随机：`default_rng(seed)`；蒙特卡洛 = 大量随机模拟取平均；自助法 = 有放回重抽样估计不确定性；置换检验 = 打乱标签看差异是否偶然。
- 线性代数：`@` 做加权汇总；`solve` 解方程组；`lstsq` 做最小二乘拟合（线性回归）。

**下节课预告**：数据科学家的"工具箱"——计时、日期与时区、CSV 与 JSON。

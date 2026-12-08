# %% md
# 第 14 课：Matplotlib I——NumPy 多项式、函数图像、折线图与散点图

**本课目标**：学完这节课，你应该能够

1. 理解 Matplotlib 的两个核心对象 `Figure`（画布）和 `Axes`（坐标系），使用推荐的"面向对象"写法；
2. 用 NumPy 生成数据画函数图像，用 `np.polynomial.Polynomial` 创建、求值、求根、求导和拟合多项式；
3. 画出规范的折线图和散点图：标题、轴标签、图例、网格、颜色、线型、标记、透明度；
4. 用真实数据画趋势图、加拟合曲线、添加注释，正确处理中文显示；
5. 保存高清图片用于报告和幻灯片。

**课堂节奏（约 2 小时）**：Figure / Axes 15 分钟 → 多项式与函数图像 30 分钟 → 折线图 20 分钟 → 散点图与拟合 20 分钟 → 课堂练习 35 分钟

# %%
import numpy as np
import pandas as pd
#@include cjk_font
BASE = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/"

# %% md
## 1. Matplotlib 的结构：Figure 和 Axes

```
Figure（整张画布）
 └── Axes（一个坐标系，一张"子图"）
      ├── 标题 title
      ├── x 轴 / y 轴（刻度、标签）
      ├── 图形元素：线、点、柱……
      └── 图例 legend
```

两种写法：

- `plt.plot(...)`：快速、简单（"状态机"写法）
- `fig, ax = plt.subplots()` 然后 `ax.plot(...)`：**推荐**，多子图、精细控制时不会乱

# %%
x = np.linspace(0, 2 * np.pi, 200)

fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(x, np.sin(x), label="sin(x)")
ax.plot(x, np.cos(x), label="cos(x)", linestyle="--")
ax.set_title("正弦和余弦")
ax.set_xlabel("x（弧度）")
ax.set_ylabel("y")
ax.axhline(0, color="gray", linewidth=0.8)
ax.legend()
ax.grid(alpha=0.3)
plt.show()

# %% md
## 2. 用 NumPy 画函数图像

步骤：`np.linspace` 生成足够密的 x → 用向量化运算算出 y → `ax.plot(x, y)`。

**例子：复利 vs 单利**。本金 10,000 元，年利率 5%，30 年。

# %%
years = np.linspace(0, 30, 301)
simple = 10_000 * (1 + 0.05 * years)
compound = 10_000 * (1 + 0.05) ** years
continuous = 10_000 * np.exp(0.05 * years)

fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(years, simple, label="单利")
ax.plot(years, compound, label="年复利")
ax.plot(years, continuous, label="连续复利", linestyle=":")
ax.set(title="10,000 元在 5% 年利率下的增长", xlabel="年", ylabel="金额（元）")
ax.legend()
ax.grid(alpha=0.3)
plt.show()

# %% md
## 3. NumPy 多项式：`np.polynomial.Polynomial`

多项式 $p(x) = 2 - 3x + x^2$ 用系数 `[2, -3, 1]` 表示（**从常数项开始**，次数从低到高）。

> 旧接口 `np.poly1d`、`np.polyfit` 的系数顺序是从高次到低次，容易混淆。新代码推荐用 `np.polynomial.Polynomial`。

| 操作 | 写法 |
|---|---|
| 创建 | `P = Polynomial([2, -3, 1])` |
| 求值 | `P(x)`（x 可以是数组） |
| 求根 | `P.roots()` |
| 求导 / 积分 | `P.deriv()` / `P.integ()` |
| 加减乘 | `P + Q`、`P * Q` |
| 拟合数据 | `Polynomial.fit(x, y, deg)` |

# %%
from numpy.polynomial import Polynomial as P

p = P([2, -3, 1])
print(p)
print("p(0), p(1), p(3) =", p(np.array([0, 1, 3])))
print("根:", p.roots())
print("导数:", p.deriv(), "  导数为 0 的点:", p.deriv().roots())

xs = np.linspace(-1, 4, 200)
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(xs, p(xs), label="p(x) = x² − 3x + 2")
ax.plot(xs, p.deriv()(xs), label="p'(x)", linestyle="--")
ax.scatter(p.roots(), [0, 0], color="red", zorder=3, label="根")
vertex = p.deriv().roots()[0]
ax.scatter([vertex], [p(vertex)], color="green", zorder=3, label="最低点")
ax.axhline(0, color="gray", linewidth=0.8)
ax.legend(); ax.grid(alpha=0.3)
ax.set_title("多项式、导数、根和极值")
plt.show()

# %% md
### 真实例子：用多项式拟合"利润曲线"

一家咖啡店试过不同的单价，记录了每天的利润（第 4 课蒙特卡洛的思路，这次换成真实的"实验"数据）。利润和价格的关系通常是"先升后降"的抛物线。用二次多项式拟合，找出利润最高的价格。

# %%
price = np.array([3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5])
profit = np.array([410, 520, 600, 640, 655, 610, 560, 470])

fit2 = P.fit(price, profit, deg=2)
best_price = fit2.deriv().roots()[0]
print(f"拟合: {fit2.convert()}")
print(f"最优价格 ≈ {best_price:.2f} 元，预计利润 ≈ {fit2(best_price):.0f} 元/天")

grid = np.linspace(2.8, 6.8, 200)
fig, ax = plt.subplots(figsize=(7, 4))
ax.scatter(price, profit, label="实际数据", zorder=3)
ax.plot(grid, fit2(grid), label="二次拟合", color="tab:orange")
ax.axvline(best_price, linestyle=":", color="gray")
ax.annotate(f"最优价格 {best_price:.2f} 元", xy=(best_price, fit2(best_price)),
            xytext=(best_price + 0.4, fit2(best_price) - 120),
            arrowprops=dict(arrowstyle="->"))
ax.set(xlabel="单价（元）", ylabel="日利润（元）", title="价格与利润")
ax.legend(); ax.grid(alpha=0.3)
plt.show()

# %% md
> `P.fit` 内部会把 x 缩放到 [-1, 1] 以提高数值稳定性，所以直接打印 `fit2` 看到的系数和"原始 x"的系数不一样。用 `fit2.convert()` 可以得到原始坐标下的系数。

## 4. 折线图：展示趋势

折线图适合**有顺序的 x**（通常是时间）。

**真实例子：1949–1960 年国际航线乘客数**

# %%
flights = pd.read_csv(BASE + "flights.csv")
flights["date"] = pd.to_datetime(flights["year"].astype(str) + "-" + flights["month"], format="%Y-%B")

fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(flights["date"], flights["passengers"], marker="o", markersize=3, linewidth=1.2)
ax.set(title="国际航线月度乘客数（1949–1960）", xlabel="日期", ylabel="乘客数（千人）")
ax.grid(alpha=0.3)
plt.show()

# %% md
### 多条线 + 线型 / 颜色 / 标记

常用参数：`color`（`"tab:blue"`、`"#1f77b4"`）、`linestyle`（`"-"`、`"--"`、`":"`、`"-."`）、`linewidth`、`marker`（`"o"`、`"s"`、`"^"`、`"x"`）、`alpha`（透明度）、`label`。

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
ax.set(title="季节性越来越明显", ylabel="乘客数（千人）")
ax.legend(title="年份")
ax.grid(alpha=0.3)
plt.show()

# %% md
### 真实例子：各国人均医疗支出（含注释）

# %%
health = pd.read_csv(BASE + "healthexp.csv")
fig, ax = plt.subplots(figsize=(10, 5))
for country, g in health.groupby("Country"):
    lw = 2.5 if country == "USA" else 1.2
    ax.plot(g["Year"], g["Spending_USD"], linewidth=lw, label=country)
usa_2020 = health.query("Country == 'USA' and Year == 2020")["Spending_USD"].item()
ax.annotate(f"美国 2020 年：${usa_2020:,.0f}", xy=(2020, usa_2020), xytext=(1995, 10500),
            arrowprops=dict(arrowstyle="->", color="black"))
ax.set(title="人均医疗支出（美元，购买力平价）", xlabel="年份", ylabel="美元")
ax.legend(ncol=2)
ax.grid(alpha=0.3)
plt.show()

# %% md
### 对数坐标

数值跨越多个数量级时，用 `ax.set_yscale("log")`。对数坐标下，**相同的增长率**表现为**相同的斜率**。

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for country, g in health.groupby("Country"):
    axes[0].plot(g["Year"], g["Spending_USD"], label=country)
    axes[1].plot(g["Year"], g["Spending_USD"], label=country)
axes[0].set_title("普通坐标")
axes[1].set_yscale("log")
axes[1].set_title("对数坐标：斜率 = 增长率")
axes[1].legend(fontsize=8)
plt.tight_layout()
plt.show()

# %% md
## 5. 散点图：展示两个变量的关系

`ax.scatter(x, y, s=大小, c=颜色, alpha=透明度)`。点很多时把 `alpha` 调低，可以看出密度。

**真实例子：车重和油耗**

# %%
mpg = pd.read_csv(BASE + "mpg.csv").dropna()

fig, ax = plt.subplots(figsize=(8, 5))
colors = {"usa": "tab:blue", "europe": "tab:green", "japan": "tab:red"}
names_cn = {"usa": "美国", "europe": "欧洲", "japan": "日本"}
for origin, g in mpg.groupby("origin"):
    ax.scatter(g["weight"], g["mpg"], s=g["horsepower"] / 3, alpha=0.5,
               color=colors[origin], label=names_cn[origin], edgecolor="white")

w = np.linspace(mpg["weight"].min(), mpg["weight"].max(), 200)
for deg, ls in [(1, "--"), (2, "-")]:
    fit = P.fit(mpg["weight"], mpg["mpg"], deg)
    ax.plot(w, fit(w), color="black", linestyle=ls, label=f"{deg} 次多项式拟合")
ax.set(title="车越重越费油（点的大小 = 马力）", xlabel="车重（磅）", ylabel="油耗（英里/加仑，越高越省油）")
ax.legend()
ax.grid(alpha=0.3)
plt.show()

# %% md
二次曲线比直线贴合得更好：车重增加到一定程度后，油耗下降变缓——这种"非线性"关系是第 18 课回归模型要处理的问题。

### 用颜色表示第三个变量：`c=` + `colorbar`

# %%
fig, ax = plt.subplots(figsize=(8, 5))
sc = ax.scatter(mpg["horsepower"], mpg["mpg"], c=mpg["model_year"] + 1900, cmap="viridis", alpha=0.8)
cbar = fig.colorbar(sc, ax=ax)
cbar.set_label("年款")
ax.set(xlabel="马力", ylabel="油耗（mpg）", title="同样马力，新车更省油")
plt.show()

# %% md
## 6. 保存图片

- `fig.savefig("文件名.png", dpi=200, bbox_inches="tight")`
- PNG 适合网页 / PPT；PDF、SVG 是矢量图，放大不失真，适合论文和印刷
- 在 Colab 中保存后，用左侧文件栏下载，或保存到 Google Drive

# %%
fig.savefig("mpg_hp_year.png", dpi=200, bbox_inches="tight")
fig.savefig("mpg_hp_year.pdf", bbox_inches="tight")
print(os.path.getsize("mpg_hp_year.png") // 1024, "KB")

# %% md
### 好图的 5 条规则

1. **一张图只讲一件事**，标题直接写结论（"车越重越费油"比"weight vs mpg"好）；
2. 轴标签写清楚**含义和单位**；
3. 颜色少而有意义，强调重点、淡化背景（比如只把美国画粗）；
4. 图例不要挡住数据；
5. 不要为了好看牺牲准确（比如柱状图的 y 轴不从 0 开始会夸大差异）。

# %% md
---
## 🧪 课堂练习

### 练习 1：多项式基础

1. 创建多项式 $q(x) = x^3 - 6x^2 + 11x - 6$，存为 `q`；
2. 求出它的三个根 `q_roots`（从小到大排序）；
3. 求 $q$ 的极值点（导数的根）`q_crit`；
4. 在 [0, 4] 上画出 $q(x)$，用红点标出根、用绿点标出极值点，加标题和网格。

# %%
# BEGIN SOLUTION
q = P([-6, 11, -6, 1])
q_roots = np.sort(q.roots())
q_crit = np.sort(q.deriv().roots())
xs = np.linspace(0, 4, 200)
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(xs, q(xs), label="q(x)")
ax.scatter(q_roots, q(q_roots), color="red", zorder=3, label="根")
ax.scatter(q_crit, q(q_crit), color="green", zorder=3, label="极值点")
ax.axhline(0, color="gray", linewidth=0.8)
ax.set_title("三次多项式"); ax.grid(alpha=0.3); ax.legend()
plt.show()
# END SOLUTION
print(q_roots, q_crit)

# %%
assert np.allclose(q_roots, [1, 2, 3])
assert np.allclose(q_crit, [2 - 1 / np.sqrt(3), 2 + 1 / np.sqrt(3)])
print("✅ 练习 1 通过")

# %% md
### 练习 2：航班数据的趋势拟合

1. 给 `flights` 加一列 `t`（从 0 开始的月份序号，0–143）；
2. 分别用 1 次和 2 次多项式拟合 `passengers ~ t`，存为 `fit1`、`fit2_f`；
3. 画出原始数据和两条拟合线，并用两条拟合线分别预测 1961 年 12 月（`t = 155`）的乘客数 `pred1`、`pred2`。哪个更合理？

# %%
# BEGIN SOLUTION
flights["t"] = np.arange(len(flights))
fit1 = P.fit(flights["t"], flights["passengers"], 1)
fit2_f = P.fit(flights["t"], flights["passengers"], 2)
tt = np.arange(0, 160)
fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(flights["t"], flights["passengers"], label="实际", color="gray")
ax.plot(tt, fit1(tt), "--", label="1 次")
ax.plot(tt, fit2_f(tt), label="2 次")
ax.set(xlabel="月份序号", ylabel="乘客（千人）", title="趋势拟合")
ax.legend(); ax.grid(alpha=0.3)
plt.show()
pred1, pred2 = fit1(155), fit2_f(155)
# END SOLUTION
print(round(pred1), round(pred2))

# %%
assert 400 < pred1 < 520 and pred2 > pred1
print("✅ 练习 2 通过")

# %% md
### 练习 3：出租车散点图

用 `taxis = pd.read_csv(BASE + "taxis.csv")`：

画 `distance`（x）和 `fare`（y）的散点图，要求：

1. 黄色出租车和绿色出租车用不同颜色（就用 `"gold"` 和 `"green"`），`alpha=0.4`，点大小 10；
2. 加一条对全部数据的一次拟合线，在图例中写出公式（例如 `车费 ≈ 4.6 + 2.7 × 距离`）；
3. x 轴范围限制在 0–25 英里，y 轴 0–100 美元；
4. 标题写结论；保存为 `taxi_fare.png`（dpi=150）。

# %%
taxis = pd.read_csv(BASE + "taxis.csv")
# BEGIN SOLUTION
fig, ax = plt.subplots(figsize=(8, 5))
for color, g in taxis.groupby("color"):
    ax.scatter(g["distance"], g["fare"], s=10, alpha=0.4, color={"yellow": "gold", "green": "green"}[color],
               label=f"{color} 出租车")
lin = P.fit(taxis["distance"], taxis["fare"], 1).convert()
b0, b1 = lin.coef
d = np.linspace(0, 25, 100)
ax.plot(d, lin(d), color="black", label=f"车费 ≈ {b0:.1f} + {b1:.1f} × 距离")
ax.set(xlim=(0, 25), ylim=(0, 100), xlabel="距离（英里）", ylabel="车费（美元）",
       title="车费基本与距离成正比：每英里约 2.7 美元")
ax.legend(); ax.grid(alpha=0.3)
fig.savefig("taxi_fare.png", dpi=150, bbox_inches="tight")
plt.show()
# END SOLUTION

# %%
assert os.path.exists("taxi_fare.png")
print("✅ 练习 3 通过")

# %% md
---
## 📝 课后作业

### 作业 1：全球碳排放趋势图（50 分）

```python
co2 = pd.read_csv("https://raw.githubusercontent.com/owid/co2-data/master/owid-co2-data.csv",
                  usecols=["country", "year", "co2", "co2_per_capita", "population"])
```

1. 画一张折线图：中国、美国、印度、欧盟（`European Union (27)`）、加拿大 1950–2022 年的年排放量（`co2`，百万吨）。突出中国和美国（粗线），其余细线；在中国超过美国的那一年加注释；
2. 画第二张折线图：同样的国家，改为**人均**排放，并说说两张图给人的印象有什么不同；
3. 画一张散点图：2022 年所有国家的"人口"（x，对数坐标）和"人均排放"（y），点大小表示总排放量，标出排放最多的 5 个国家的名字（`ax.text`）；
4. 三张图都要有结论式标题、轴标签和单位，保存为 PNG。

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
ax.annotate(f"{cross} 年中国超过美国", xy=(cross, w.loc[cross, "China"]), xytext=(1965, 8000),
            arrowprops=dict(arrowstyle="->"))
ax.set(title="中国已成为最大排放国", xlabel="年份", ylabel="年排放量（百万吨 CO2）")
ax.legend(); ax.grid(alpha=0.3)
fig.savefig("co2_total.png", dpi=150, bbox_inches="tight"); plt.show()

fig, ax = plt.subplots(figsize=(10, 5))
for name, g in c.groupby("country"):
    ax.plot(g["year"], g["co2_per_capita"], label=name)
ax.set(title="按人均算，美国和加拿大仍然最高", xlabel="年份", ylabel="人均排放（吨 CO2）")
ax.legend(); ax.grid(alpha=0.3)
fig.savefig("co2_per_capita.png", dpi=150, bbox_inches="tight"); plt.show()

y22 = co2[(co2["year"] == 2022) & co2["iso_code"].notna() & ~co2["iso_code"].str.startswith("OWID", na=False)].dropna()
fig, ax = plt.subplots(figsize=(10, 6))
ax.scatter(y22["population"], y22["co2_per_capita"], s=y22["co2"] / 20, alpha=0.5)
for _, r in y22.nlargest(5, "co2").iterrows():
    ax.text(r["population"], r["co2_per_capita"], r["country"], fontsize=9)
ax.set_xscale("log")
ax.set(title="人口多不一定人均排放高", xlabel="人口（对数坐标）", ylabel="人均排放（吨）")
fig.savefig("co2_scatter.png", dpi=150, bbox_inches="tight"); plt.show()
# END SOLUTION

# %% md
### 作业 2：多项式外推的风险（30 分）

用 `flights` 数据，只用 **1949–1958 年**的数据，分别拟合 1、2、3、6 次多项式，预测 1959–1960 年，与真实值比较（画图 + 计算平均绝对误差）。用 3–4 句话回答：次数越高越好吗？什么是"过拟合"？

# %%
# BEGIN SOLUTION
train = flights[flights["year"] <= 1958]; test = flights[flights["year"] > 1958]
fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(flights["t"], flights["passengers"], color="gray", label="实际")
for deg in [1, 2, 3, 6]:
    f = P.fit(train["t"], train["passengers"], deg)
    mae = np.abs(f(test["t"]) - test["passengers"]).mean()
    ax.plot(flights["t"], f(flights["t"]), label=f"{deg} 次 (测试 MAE={mae:.0f})")
ax.axvline(train["t"].max(), linestyle=":", color="black")
ax.set_ylim(0, 800); ax.legend(); ax.set_title("高次多项式在训练范围外会'失控'")
plt.show()
# END SOLUTION

# %% md
### 作业 3：图表批评（20 分）

在新闻网站或社交媒体上找一张你认为**有误导性**的图表，截图贴在下面，说明问题在哪里（参考"好图的 5 条规则"），并描述你会怎么改。

# %% md
*在这里写你的答案：*

# %% md
---
## 本课小结

- `fig, ax = plt.subplots()`，然后对 `ax` 操作：`plot`、`scatter`、`set(title=, xlabel=, ylabel=)`、`legend`、`grid`、`annotate`。
- 多项式：`Polynomial([常数项, 一次项, ...])`、求值、`roots`、`deriv`、`Polynomial.fit(x, y, deg)` + `convert()`。
- 折线图看趋势（时间），散点图看关系；第三个变量可以用颜色（`c=` + `colorbar`）或大小（`s=`）。
- 对数坐标：跨数量级的数据，斜率 = 增长率。
- 中文显示：先加载中文字体；保存：`savefig(dpi=, bbox_inches="tight")`。

**下节课预告**：Matplotlib II——柱状图、饼图、直方图、箱线图，以及多子图排版和细节定制。

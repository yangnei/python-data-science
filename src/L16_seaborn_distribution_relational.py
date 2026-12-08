# %% md
# 第 16 课：Seaborn I——分布图与关系图

**本课目标**：学完这节课，你应该能够

1. 说出 Seaborn 和 Matplotlib 的关系，以及 Seaborn 的核心思想：**长表 + 映射**（`x`、`y`、`hue`、`size`、`style`）；
2. 用 `histplot`、`kdeplot`、`ecdfplot`、`rugplot` 展示和比较分布，理解 `stat`、`common_norm`、`multiple` 等参数；
3. 用 `scatterplot`、`lineplot` 展示两个变量的关系，理解 `lineplot` 自动计算的置信区间；
4. 用 `displot`、`relplot` 做**分面图**（按类别拆成多个子图）；
5. 区分"坐标轴级函数"和"图形级函数"，知道怎么分别定制它们。

**课堂节奏（约 2 小时）**：Seaborn 思想 15 分钟 → 分布图 40 分钟 → 关系图 35 分钟 → 课堂练习 30 分钟

# %%
import numpy as np
import pandas as pd
#@include cjk_font
import seaborn as sns
sns.set_theme(style="whitegrid", font=CN_FONT, rc={"axes.unicode_minus": False})
print("seaborn", sns.__version__)

# %% md
## 1. 为什么用 Seaborn？

Seaborn 建立在 Matplotlib 之上，专门用来画**统计图**：

| | Matplotlib | Seaborn |
|---|---|---|
| 输入 | 数组 | **DataFrame + 列名** |
| 分组上色 | 自己写循环 | `hue="列名"` 一个参数 |
| 统计计算 | 自己算（分箱、平均、置信区间） | 自动完成 |
| 外观 | 需要调 | 默认就不错 |
| 精细控制 | ✅ 强 | 通过 Matplotlib 完成 |

对比一下：上节课画"三种企鹅鳍长分布"要写一个循环，Seaborn 只要一行：

# %%
peng = sns.load_dataset("penguins")          # 等价于 pd.read_csv(".../penguins.csv")
sns.histplot(data=peng, x="flipper_length_mm", hue="species")
plt.show()

# %% md
### Seaborn 的核心：把列"映射"到视觉元素

| 参数 | 映射到 | 例子 |
|---|---|---|
| `x`、`y` | 位置 | `x="bill_length_mm"` |
| `hue` | 颜色 | `hue="species"` |
| `size` | 点的大小 | `size="body_mass_g"` |
| `style` | 点的形状 / 线型 | `style="sex"` |
| `col`、`row` | 拆成多个子图（只有图形级函数有） | `col="island"` |

数据需要是**长表**（每行一个观测）——第 10 课学的 `melt` 在这里非常有用。

## 2. 分布图

### 2.1 直方图 `histplot`

重要参数：

- `bins` / `binwidth`：箱数 / 箱宽
- `stat`：`"count"`（默认）、`"percent"`、`"density"`（面积为 1）、`"probability"`
- `multiple`：多组时怎么摆——`"layer"`（叠加）、`"stack"`（堆叠）、`"dodge"`（并排）、`"fill"`（填满，看比例）
- `common_norm=False`：每组单独归一化（组的人数差别大时很重要）
- `kde=True`：加一条平滑曲线
- `log_scale=True`：对数坐标

# %%
fig, axes = plt.subplots(2, 2, figsize=(13, 8))
for ax, m in zip(axes.flat, ["layer", "stack", "dodge", "fill"]):
    sns.histplot(data=peng, x="body_mass_g", hue="species", multiple=m, bins=20, ax=ax)
    ax.set_title(f'multiple="{m}"')
plt.tight_layout()
plt.show()

# %% md
**真实例子：钻石价格**（约 54,000 颗钻石的价格、克拉、切工、颜色、净度）。价格跨度很大（几百到近 2 万美元），用对数坐标看得更清楚。

# %%
diamonds = sns.load_dataset("diamonds")
print(diamonds.shape)

fig, axes = plt.subplots(1, 2, figsize=(14, 4))
sns.histplot(data=diamonds, x="price", ax=axes[0])
axes[0].set_title("普通坐标：极度右偏")
sns.histplot(data=diamonds, x="price", log_scale=True, kde=True, ax=axes[1])
axes[1].set_title("对数坐标：出现两个「峰」")
plt.show()

# %% md
### 2.2 核密度估计 `kdeplot`

KDE 用一条**平滑曲线**估计分布的形状，比直方图更适合**叠加比较多个组**。

- `bw_adjust`：平滑程度（越小越"抖"，越大越平滑）
- `fill=True`：填充
- `common_norm=False`：每组曲线下面积都是 1

# %%
fig, axes = plt.subplots(1, 3, figsize=(16, 4))
for ax, bw in zip(axes, [0.3, 1, 3]):
    sns.kdeplot(data=peng, x="flipper_length_mm", hue="species", fill=True, bw_adjust=bw, ax=ax)
    ax.set_title(f"bw_adjust = {bw}")
plt.tight_layout()
plt.show()

# %% md
**真实例子：钻石切工等级越高，价格越高吗？**

# %%
fig, ax = plt.subplots(figsize=(10, 4.5))
sns.kdeplot(data=diamonds, x="price", hue="cut", log_scale=True, common_norm=False, ax=ax)
ax.set_title("意外：最好的切工（Ideal）反而集中在低价区")
plt.show()

# %% md
这是一个经典的**辛普森悖论**式陷阱：Ideal 切工的钻石往往**克拉更小**，而克拉才是决定价格的最主要因素。比较价格之前，要先控制克拉数（下面会用散点图验证）。

### 2.3 经验累积分布 `ecdfplot`

ECDF 回答："有多大比例的数据 ≤ x？" 它不需要选择箱数或带宽，**没有任何调参**，比较多组时非常清楚。

# %%
taxis = sns.load_dataset("taxis")
fig, ax = plt.subplots(figsize=(9, 4.5))
sns.ecdfplot(data=taxis, x="distance", hue="color", ax=ax)
ax.set(xlim=(0, 15), title="绿色出租车的行程更长：一半行程超过约 2 英里", xlabel="距离（英里）", ylabel="累计比例")
ax.axhline(0.5, color="gray", linestyle=":")
plt.show()

# %% md
### 2.4 二维分布

两个数值变量的分布：`histplot(x=, y=)` 画二维直方图（热力格子），`kdeplot(x=, y=)` 画等高线。点很多时（几万个）比散点图更清楚。

# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
sns.histplot(data=diamonds, x="carat", y="price", bins=60, log_scale=(False, True), cmap="mako", ax=axes[0])
axes[0].set_title("二维直方图：克拉 vs 价格")
sns.kdeplot(data=peng, x="bill_length_mm", y="bill_depth_mm", hue="species", ax=axes[1])
axes[1].set_title("二维 KDE：三种企鹅的嘴峰形状")
plt.show()

# %% md
### 2.5 图形级函数 `displot`：一键分面

`displot` 能做上面所有分布图（`kind="hist"/"kde"/"ecdf"`），并支持 `col` / `row` 拆子图。

# %%
g = sns.displot(data=peng, x="flipper_length_mm", hue="sex", col="species",
                kind="kde", fill=True, height=3.5, aspect=1.1)
g.set_axis_labels("鳍长（mm）", "密度")
g.set_titles("{col_name}")
g.figure.suptitle("每种企鹅里，雄性的鳍都更长", y=1.05)
plt.show()

# %% md
## 3. 关系图

### 3.1 散点图 `scatterplot`

# %%
mpg = sns.load_dataset("mpg").dropna()
fig, ax = plt.subplots(figsize=(9, 5.5))
sns.scatterplot(data=mpg, x="horsepower", y="mpg", hue="origin", size="weight",
                sizes=(20, 200), alpha=0.6, ax=ax)
ax.set(title="马力越大越费油；日本车集中在小马力、高油耗效率区", xlabel="马力", ylabel="油耗（mpg）")
ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
plt.show()

# %% md
**回到钻石问题**：控制克拉数之后，切工好的钻石确实更贵吗？

# %%
sub = diamonds[diamonds["carat"].between(0.9, 1.1)]
fig, axes = plt.subplots(1, 2, figsize=(15, 5))
sns.scatterplot(data=diamonds.sample(5000, random_state=0), x="carat", y="price", hue="cut",
                alpha=0.5, s=10, ax=axes[0])
axes[0].set(yscale="log", title="价格主要由克拉决定")
sns.kdeplot(data=sub, x="price", hue="cut", common_norm=False, ax=axes[1])
axes[1].set_title("只看 0.9–1.1 克拉：切工越好，价格分布越靠右")
plt.show()

# %% md
### 3.2 折线图 `lineplot`：自动聚合 + 置信区间

当同一个 x 有**多个 y 值**时，`lineplot` 会自动画出**平均值**的线，以及 **95% 置信区间**的阴影（用 bootstrap 计算，第 4 课讲过）。

- `errorbar=("ci", 95)`：置信区间（默认）
- `errorbar="sd"`：标准差（描述数据离散程度）
- `errorbar=None`：不画
- `estimator="median"`：改用中位数

**真实例子：航班乘客数**。每年 12 个月，`lineplot` 自动算每年平均：

# %%
flights = sns.load_dataset("flights")
fig, axes = plt.subplots(1, 2, figsize=(15, 4.5))
sns.lineplot(data=flights, x="year", y="passengers", ax=axes[0])
axes[0].set_title("年均乘客数（阴影 = 95% 置信区间）")
sns.lineplot(data=flights, x="year", y="passengers", errorbar="sd", ax=axes[1])
axes[1].set_title("阴影 = ±1 个标准差（反映月份间的波动）")
plt.show()

# %%
fig, ax = plt.subplots(figsize=(11, 5))
sns.lineplot(data=flights, x="month", y="passengers", hue="year", palette="viridis", marker="o", ax=ax)
ax.set_title("每一年都在 7、8 月达到高峰")
ax.legend(ncol=2, bbox_to_anchor=(1.02, 1), loc="upper left")
plt.show()

# %% md
**真实例子：脑成像实验（fMRI）**。`fmri` 数据集记录了 14 名受试者在两种刺激下，大脑两个区域的信号随时间的变化。同一时间点有 14 个人的数据，`lineplot` 会自动算平均和置信区间：

# %%
fmri = sns.load_dataset("fmri")
print(fmri.head())
fig, ax = plt.subplots(figsize=(10, 5))
sns.lineplot(data=fmri, x="timepoint", y="signal", hue="event", style="region", ax=ax)
ax.set(title="刺激（stim）后约 5 秒信号达到峰值，顶叶（parietal）反应更强", xlabel="时间点（秒）", ylabel="信号")
plt.show()

# %% md
### 3.3 图形级函数 `relplot`：关系图 + 分面

`relplot(kind="scatter"/"line", col=, row=)`

# %%
health = sns.load_dataset("healthexp")
g = sns.relplot(data=health, x="Spending_USD", y="Life_Expectancy", hue="Country",
                kind="line", sort=False, marker="o", markersize=3, height=5, aspect=1.4)
g.set_axis_labels("人均医疗支出（美元）", "预期寿命（岁）")
g.figure.suptitle("花得更多 ≠ 活得更久：美国是明显的例外", y=1.02)
plt.show()

# %%
g = sns.relplot(data=taxis, x="distance", y="fare", col="pickup_borough", col_wrap=2,
                hue="payment", alpha=0.4, height=3.5, aspect=1.3)
g.set(xlim=(0, 25), ylim=(0, 90))
g.set_titles("上车区：{col_name}")
plt.show()

# %% md
## 4. 坐标轴级 vs 图形级函数

| | 坐标轴级（axes-level） | 图形级（figure-level） |
|---|---|---|
| 例子 | `histplot`、`kdeplot`、`scatterplot`、`lineplot` | `displot`、`relplot`、`catplot`、`jointplot`、`pairplot` |
| 画在哪里 | 一个 `ax` 上，可以 `ax=` 指定 | 自己创建整张图 |
| 分面 `col`/`row` | ❌ | ✅ |
| 控制大小 | `plt.subplots(figsize=...)` | `height=`、`aspect=` |
| 设标题 / 轴标签 | `ax.set(...)` | `g.set_axis_labels`、`g.set_titles`、`g.figure.suptitle` |
| 返回 | `Axes` | `FacetGrid` 等对象（`g.axes` 是子图数组） |

**经验**：要和其他图拼在一起 → 坐标轴级；要按类别拆子图 → 图形级。

# %% md
---
## 🧪 课堂练习

### 练习 1：分布对比

用 `tips = sns.load_dataset("tips")`：

1. 画 `total_bill` 的直方图，按 `time`（Lunch / Dinner）上色，`stat="density"`、`common_norm=False`，加 KDE 曲线；
2. 画 `tip` 的 ECDF，按 `day` 上色；
3. 两张图左右并排，各有标题。你的结论是什么？

# %%
tips = sns.load_dataset("tips")
# BEGIN SOLUTION
fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
sns.histplot(data=tips, x="total_bill", hue="time", stat="density", common_norm=False, kde=True, ax=axes[0])
axes[0].set_title("晚餐账单整体比午餐高")
sns.ecdfplot(data=tips, x="tip", hue="day", ax=axes[1])
axes[1].set_title("周末（Sat/Sun）的小费分布更靠右")
plt.show()
# END SOLUTION

# %% md
### 练习 2：用 `displot` 分面

用 `diamonds`，画 `displot`：x 是 `price`（对数坐标），`kind="hist"`，按 `color`（钻石颜色等级 D–J）分 7 个子图（`col="color", col_wrap=4`），每个子图高 2.5。总标题写出你的发现（提示：D 是最好的颜色）。

# %%
# BEGIN SOLUTION
g = sns.displot(data=diamonds, x="price", col="color", col_wrap=4, log_scale=True, height=2.5, kind="hist")
g.figure.suptitle("颜色等级越差（J），高价钻石反而越多——因为大克拉钻石常常颜色较差", y=1.04)
plt.show()
# END SOLUTION

# %% md
### 练习 3：关系图

用 `mpg`：

1. 画 `lineplot`：x 是 `model_year`，y 是 `mpg`，按 `origin` 上色，显示 95% 置信区间。标题写结论；
2. 画 `relplot`：x 是 `weight`，y 是 `acceleration`，按 `cylinders` 上色、按 `origin` 分列。

# %%
# BEGIN SOLUTION
fig, ax = plt.subplots(figsize=(9, 4.5))
sns.lineplot(data=mpg, x="model_year", y="mpg", hue="origin", ax=ax)
ax.set(title="1970 年代石油危机后，各地汽车都越来越省油", xlabel="年款（19xx）", ylabel="mpg")
plt.show()
g = sns.relplot(data=mpg, x="weight", y="acceleration", hue="cylinders", col="origin", palette="flare", height=3.5)
plt.show()
# END SOLUTION

# %% md
---
## 📝 课后作业

### 作业 1：钻石定价分析（50 分）

你在一家珠宝电商做数据分析，老板问："钻石的价格由什么决定？"请用 Seaborn 回答（至少 4 张图）：

1. 价格的整体分布（选择合适的坐标和图表类型）；
2. 克拉和价格的关系（点太多，考虑二维直方图或抽样 + 透明度）；
3. 控制克拉数（例如只看 0.95–1.05 克拉）后，`cut`、`color`、`clarity` 分别对价格有什么影响？（KDE 或 ECDF，`common_norm=False`）
4. 用 `relplot` 分面展示：不同 `clarity` 下，克拉 vs 价格的关系；
5. 写一段 100 字左右的结论给老板（不要用术语）。

# %%
# BEGIN SOLUTION
fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
sns.histplot(data=diamonds, x="price", log_scale=True, kde=True, ax=axes[0]); axes[0].set_title("价格分布（对数）")
sns.histplot(data=diamonds, x="carat", y="price", bins=80, log_scale=(True, True), cmap="rocket_r", ax=axes[1])
axes[1].set_title("克拉越大，价格越高（近似幂律）")
plt.show()
one = diamonds[diamonds["carat"].between(0.95, 1.05)]
fig, axes = plt.subplots(1, 3, figsize=(18, 4.5))
for ax, col in zip(axes, ["cut", "color", "clarity"]):
    sns.ecdfplot(data=one, x="price", hue=col, ax=ax); ax.set_title(f"1 克拉左右：{col}")
plt.show()
g = sns.relplot(data=diamonds.sample(8000, random_state=1), x="carat", y="price", col="clarity", col_wrap=4,
                height=2.6, alpha=0.3, s=8)
g.set(yscale="log")
plt.show()
# END SOLUTION

# %% md
### 作业 2：世界发展趋势（50 分）

用 OWID 碳排放数据（第 14 课作业用过）或你自己的数据：

1. 选 6–8 个国家，用 `relplot(kind="line")` 画人均 GDP（`gdp / population`）和人均排放的关系随时间的轨迹（`sort=False`，类似上面医疗支出的图）；
2. 用 `displot` 画 2022 年各国人均排放的分布（对数坐标），并标出中国、美国、加拿大、印度的位置（`ax.axvline` + 文字）；
3. 两张图都要有结论式标题。你看到了"环境库兹涅茨曲线"（先升后降）吗？

# %%
# BEGIN SOLUTION
co2 = pd.read_csv("https://raw.githubusercontent.com/owid/co2-data/master/owid-co2-data.csv",
                  usecols=["country", "year", "iso_code", "gdp", "population", "co2_per_capita"])
sel = ["United States", "United Kingdom", "Germany", "China", "India", "Canada", "Japan", "Brazil"]
d = co2[co2["country"].isin(sel) & (co2["year"] >= 1960)].dropna().assign(gdp_pc=lambda x: x["gdp"] / x["population"])
g = sns.relplot(data=d, x="gdp_pc", y="co2_per_capita", hue="country", kind="line", sort=False, height=5, aspect=1.5)
g.set(xscale="log"); g.set_axis_labels("人均 GDP（对数）", "人均排放（吨）")
g.figure.suptitle("富裕国家的人均排放先升后降", y=1.02)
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
## 本课小结

- Seaborn = DataFrame + 列名映射（`x`、`y`、`hue`、`size`、`style`），自动完成统计计算。
- 分布：`histplot`（`stat`、`multiple`、`common_norm`、`log_scale`）、`kdeplot`（`bw_adjust`、`fill`）、`ecdfplot`（无需调参）、二维 `histplot` / `kdeplot`。
- 关系：`scatterplot`；`lineplot` 自动聚合并画置信区间（`errorbar=`）。
- 图形级 `displot` / `relplot` 支持 `col`、`row` 分面，用 `height`、`aspect` 控制大小。
- 比较之前先想"有没有混杂因素"（钻石的切工 vs 克拉）。

**下节课预告**：Seaborn II——类别数据的图（柱状、计数、箱线、小提琴）、联合分布图、配对图、热力图，以及主题和配色定制。

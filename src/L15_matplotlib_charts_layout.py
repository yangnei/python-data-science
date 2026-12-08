# %% md
# 第 15 课：Matplotlib II——柱状图、饼图、直方图、箱线图与排版定制

**本课目标**：学完这节课，你应该能够

1. 根据问题选择合适的图表类型（比较 / 构成 / 分布 / 关系 / 趋势）；
2. 画出单组、分组、堆叠、水平柱状图，并在柱子上标数值；
3. 画饼图和环形图，知道什么时候**不该**用饼图；
4. 用直方图和箱线图展示分布，读懂箱线图的五个数字和异常点；
5. 用 `subplots`、`GridSpec` 做多子图排版，定制刻度格式、颜色、样式表，做出可以直接放进报告的图。

**课堂节奏（约 2 小时）**：选图思路 10 分钟 → 柱状图 25 分钟 → 饼图 10 分钟 → 直方图与箱线图 25 分钟 → 排版与定制 20 分钟 → 课堂练习 30 分钟

# %%
import numpy as np
import pandas as pd
import matplotlib.ticker as mtick
#@include cjk_font
BASE = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/"
titanic = pd.read_csv(BASE + "titanic.csv")
taxis = pd.read_csv(BASE + "taxis.csv", parse_dates=["pickup", "dropoff"])
tips = pd.read_csv(BASE + "tips.csv")
peng = pd.read_csv(BASE + "penguins.csv").dropna()

# %% md
## 1. 选对图表

| 想表达什么 | 推荐图表 |
|---|---|
| **比较**各类别的大小 | 柱状图（类别多或名字长时用水平柱状图） |
| **构成**：各部分占整体的比例 | 堆叠柱状图、（类别 ≤ 5 时）饼图 / 环形图 |
| **分布**：数值怎么分布、有没有异常 | 直方图、箱线图、（Seaborn）小提琴图 |
| **关系**：两个变量是否相关 | 散点图 |
| **趋势**：随时间的变化 | 折线图 |

## 2. 柱状图

### 2.1 基本柱状图 + 数值标签

**真实例子：泰坦尼克号各舱位生还率**

# %%
rate = titanic.groupby("class")["survived"].mean().reindex(["First", "Second", "Third"])

fig, ax = plt.subplots(figsize=(6, 4))
bars = ax.bar(["头等舱", "二等舱", "三等舱"], rate.values, color=["#2a6f97", "#61a5c2", "#a9d6e5"])
ax.bar_label(bars, labels=[f"{v:.0%}" for v in rate.values], padding=3)
ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
ax.set_ylim(0, 0.8)
ax.set_title("舱位越高，生还率越高")
ax.spines[["top", "right"]].set_visible(False)      # 去掉上、右边框，更简洁
plt.show()

# %% md
### 2.2 水平柱状图：类别多、名字长时

**真实例子：纽约出租车最常见的 10 个上车区域**

# %%
top_zones = taxis["pickup_zone"].value_counts().head(10).sort_values()

fig, ax = plt.subplots(figsize=(8, 5))
ax.barh(top_zones.index, top_zones.values, color="tab:orange")
for i, v in enumerate(top_zones.values):
    ax.text(v + 3, i, str(v), va="center")
ax.set(title="行程最多的 10 个上车区域（2019 年 3 月）", xlabel="行程数")
ax.spines[["top", "right"]].set_visible(False)
plt.show()

# %% md
### 2.3 分组柱状图

Matplotlib 没有直接的"分组柱状图"函数，需要手动计算每组柱子的 x 位置（用 NumPy）：

# %%
pivot = titanic.pivot_table(index="class", columns="sex", values="survived").reindex(["First", "Second", "Third"])
x = np.arange(len(pivot))
width = 0.38

fig, ax = plt.subplots(figsize=(7, 4))
b1 = ax.bar(x - width / 2, pivot["female"], width, label="女性", color="#e07a5f")
b2 = ax.bar(x + width / 2, pivot["male"], width, label="男性", color="#3d405b")
ax.bar_label(b1, fmt="%.2f", padding=2); ax.bar_label(b2, fmt="%.2f", padding=2)
ax.set_xticks(x, ["头等舱", "二等舱", "三等舱"])
ax.set(ylim=(0, 1.1), ylabel="生还率", title="各舱位女性生还率都远高于男性")
ax.legend()
plt.show()

# %% md
> 更快的写法：`pivot.plot(kind="bar", ax=ax)`——pandas 内置了基于 Matplotlib 的画图方法，适合快速探索。

### 2.4 堆叠柱状图：展示构成

**真实例子：出租车每个区（borough）的付款方式构成**

# %%
comp = pd.crosstab(taxis["pickup_borough"], taxis["payment"], normalize="index")

fig, ax = plt.subplots(figsize=(8, 4))
bottom = np.zeros(len(comp))
for col, color in zip(comp.columns, ["#457b9d", "#e9c46a"]):
    ax.bar(comp.index, comp[col], bottom=bottom, label=col, color=color)
    for i, (v, b) in enumerate(zip(comp[col], bottom)):
        ax.text(i, b + v / 2, f"{v:.0%}", ha="center", va="center", color="white", fontsize=10)
    bottom += comp[col].values
ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
ax.set_title("各区付款方式构成：信用卡占绝大多数")
ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
plt.show()

# %% md
## 3. 饼图和环形图

饼图只适合：**类别少（≤ 5）、表达"占整体的比例"、各部分差异明显**。

人眼比较角度和面积的能力远不如比较长度，所以多数时候柱状图更好。

# %%
counts = titanic["embark_town"].value_counts()

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
axes[0].pie(counts, labels=counts.index, autopct="%1.1f%%", startangle=90,
            colors=["#264653", "#2a9d8f", "#e9c46a"], wedgeprops=dict(edgecolor="white"))
axes[0].set_title("饼图：登船港口")

axes[1].pie(counts, labels=counts.index, autopct="%1.1f%%", startangle=90, pctdistance=0.8,
            colors=["#264653", "#2a9d8f", "#e9c46a"], wedgeprops=dict(width=0.4, edgecolor="white"))
axes[1].text(0, 0, f"{counts.sum()}\n名乘客", ha="center", va="center", fontsize=12)
axes[1].set_title("环形图：中间可以放总数")
plt.show()

# %% md
**反面例子**：把 10 个区域做成饼图，几乎读不出任何信息：

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
z = taxis["pickup_zone"].value_counts().head(10)
axes[0].pie(z, labels=z.index, textprops={"fontsize": 7})
axes[0].set_title("反例：10 个类别的饼图，难以比较")
axes[1].barh(z.index[::-1], z.values[::-1])
axes[1].set_title("改进：同样的数据用柱状图")
plt.tight_layout()
plt.show()

# %% md
## 4. 直方图：数值的分布

`ax.hist(数据, bins=箱数)`。箱数太少看不出形状，太多又很"毛躁"，常用 20–50。

**真实例子：出租车车费的分布**

# %%
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, b in zip(axes, [5, 30, 200]):
    ax.hist(taxis["fare"], bins=b, color="tab:blue", edgecolor="white")
    ax.set(title=f"bins = {b}", xlim=(0, 80), xlabel="车费（美元）")
plt.tight_layout()
plt.show()

# %% md
车费的分布是**右偏**的（长尾在右边）：大部分行程很便宜，少数长途很贵。右偏数据的**平均数 > 中位数**。

# %%
fig, ax = plt.subplots(figsize=(8, 4))
ax.hist(taxis["fare"], bins=60, range=(0, 80), color="lightgray", edgecolor="white")
ax.axvline(taxis["fare"].mean(), color="red", linestyle="--", label=f"平均数 {taxis['fare'].mean():.1f}")
ax.axvline(taxis["fare"].median(), color="blue", label=f"中位数 {taxis['fare'].median():.1f}")
ax.set(title="右偏分布：平均数被少数高价行程拉高", xlabel="车费（美元）", ylabel="行程数")
ax.legend()
plt.show()

# %% md
### 叠加多个直方图：比较不同组

# %%
fig, ax = plt.subplots(figsize=(8, 4))
for sp, color in zip(peng["species"].unique(), ["tab:orange", "tab:purple", "tab:green"]):
    ax.hist(peng.loc[peng["species"] == sp, "flipper_length_mm"], bins=20, alpha=0.5, label=sp, color=color)
ax.set(title="三种企鹅的鳍长分布几乎不重叠", xlabel="鳍长（mm）", ylabel="只数")
ax.legend()
plt.show()

# %% md
## 5. 箱线图：一张图看五个数字

```
   异常点 o
          ─┬─  上须：≤ Q3 + 1.5×IQR 的最大值
           │
        ┌──┴──┐ Q3（75% 分位数）
        │     │
        ├─────┤ 中位数
        │     │
        └──┬──┘ Q1（25% 分位数）       IQR = Q3 − Q1
           │
          ─┴─  下须：≥ Q1 − 1.5×IQR 的最小值
```

箱线图非常适合**并排比较多个组**的分布。

**真实例子：一周中每天的小费占比**

# %%
tips["tip_pct"] = tips["tip"] / tips["total_bill"] * 100
days = ["Thur", "Fri", "Sat", "Sun"]
data = [tips.loc[tips["day"] == d, "tip_pct"] for d in days]

fig, ax = plt.subplots(figsize=(8, 4.5))
bp = ax.boxplot(data, tick_labels=["周四", "周五", "周六", "周日"], patch_artist=True, widths=0.5)
for patch, c in zip(bp["boxes"], ["#a8dadc", "#a8dadc", "#457b9d", "#457b9d"]):
    patch.set_facecolor(c)
ax.set(title="各天小费占比的中位数都在 15% 左右，周末离散度更大", ylabel="小费占账单 %")
ax.grid(axis="y", alpha=0.3)
plt.show()

# %%
# 箱线图里的数字是怎么来的？
s = tips.loc[tips["day"] == "Sun", "tip_pct"]
q1, med, q3 = s.quantile([0.25, 0.5, 0.75])
iqr = q3 - q1
print(f"Q1={q1:.1f}, 中位数={med:.1f}, Q3={q3:.1f}, IQR={iqr:.1f}")
print("异常点:", s[(s > q3 + 1.5 * iqr) | (s < q1 - 1.5 * iqr)].round(1).tolist())

# %% md
## 6. 多子图排版

- `plt.subplots(行, 列, figsize=…, sharex=True, sharey=True)`
- `axes` 是二维数组，用 `axes[0, 1]` 取；`axes.flat` 可以逐个遍历
- 不规则布局：`fig.add_gridspec` 或 `plt.subplot_mosaic`
- `fig.suptitle` 总标题；`plt.tight_layout()` / `layout="constrained"` 自动调整间距

**真实例子：一页"出租车运营概览"**

# %%
taxis["hour"] = taxis["pickup"].dt.hour
fig, axd = plt.subplot_mosaic([["trend", "trend", "pay"],
                               ["hist", "box", "pay"]],
                              figsize=(14, 7), layout="constrained")

daily = taxis.set_index("pickup").resample("D")["fare"].size()
axd["trend"].plot(daily.index, daily.values, marker="o", markersize=3)
axd["trend"].set(title="每日行程数", ylabel="行程数")

pay = taxis["payment"].value_counts()
axd["pay"].pie(pay, labels=pay.index, autopct="%1.0f%%", wedgeprops=dict(width=0.4))
axd["pay"].set_title("付款方式")

axd["hist"].hist(taxis["distance"], bins=40, range=(0, 20), color="tab:green", edgecolor="white")
axd["hist"].set(title="行程距离分布", xlabel="英里")

boroughs = taxis["pickup_borough"].dropna().unique()
axd["box"].boxplot([taxis.loc[taxis["pickup_borough"] == b, "fare"] for b in boroughs],
                   tick_labels=boroughs, showfliers=False)
axd["box"].set(title="各区车费（不含异常点）", ylabel="美元")

fig.suptitle("纽约出租车 2019 年 3 月运营概览", fontsize=16)
fig.savefig("taxi_dashboard.png", dpi=150)
plt.show()

# %% md
## 7. 定制细节

### 7.1 刻度格式

| 需求 | 写法 |
|---|---|
| 百分比 | `ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))` |
| 千分位 | `mtick.StrMethodFormatter("{x:,.0f}")` |
| 货币 | `mtick.FuncFormatter(lambda v, _: f"${v:,.0f}")` |
| 日期 | `import matplotlib.dates as mdates; ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))` |
| 刻度间隔 | `ax.xaxis.set_major_locator(mtick.MultipleLocator(5))` |

### 7.2 样式表

`plt.style.available` 列出所有内置样式；`with plt.style.context("ggplot"):` 只对一段代码生效。

# %%
print(plt.style.available[:10])

fig, axes = plt.subplots(1, 3, figsize=(15, 3.5))
for ax_, style in zip(axes, ["default", "ggplot", "fivethirtyeight"]):
    with plt.style.context(style):
        plt.rcParams["font.family"] = CN_FONT
        f, a = plt.subplots(figsize=(5, 3))
        a.bar(["A", "B", "C"], [3, 5, 2])
        a.set_title(f"样式：{style}")
        f.canvas.draw()
        img = np.asarray(f.canvas.buffer_rgba())
        plt.close(f)
    ax_.imshow(img); ax_.axis("off")
plt.rcParams["font.family"] = CN_FONT
plt.show()

# %% md
### 7.3 一张"可以直接放进报告"的图：从默认到精修

# %%
monthly = taxis.groupby(taxis["pickup"].dt.day_name())["total"].sum().reindex(
    ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"])
labels_cn = ["周一", "周二", "周三", "周四", "周五", "周六", "周日"]

fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
axes[0].bar(monthly.index, monthly.values)
axes[0].set_title("默认")

ax = axes[1]
colors = ["#bbbbbb"] * 7
colors[int(np.argmax(monthly.values))] = "#d62828"
bars = ax.bar(labels_cn, monthly.values, color=colors, width=0.6)
ax.bar_label(bars, labels=[f"${v / 1000:.1f}k" for v in monthly.values], padding=3, fontsize=9)
ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda v, _: f"${v / 1000:.0f}k"))
ax.spines[["top", "right", "left"]].set_visible(False)
ax.tick_params(left=False)
ax.grid(axis="y", alpha=0.3)
ax.set_title(f"{labels_cn[int(np.argmax(monthly.values))]}的营收最高", loc="left", fontsize=14, fontweight="bold")
ax.text(0, 1.02, "纽约出租车 2019 年 3 月，按星期汇总的总营收（含小费和过路费）", transform=ax.transAxes,
        fontsize=9, color="gray")
plt.tight_layout()
plt.show()

# %% md
精修版做了这些事：**结论式标题**、副标题说明数据来源、用颜色**突出重点**、直接在柱子上标数值、去掉多余的边框和刻度、统一的货币格式。

# %% md
---
## 🧪 课堂练习

### 练习 1：企鹅的分组柱状图

画分组柱状图：x 轴是三个岛（`island`），每个岛上每种企鹅的数量（`species`）各一根柱子，柱子上标数字。没有某种企鹅的岛，柱子高度为 0。标题写出你的发现。

# %%
# BEGIN SOLUTION
ct = pd.crosstab(peng["island"], peng["species"])
x = np.arange(len(ct)); w = 0.27
fig, ax = plt.subplots(figsize=(8, 4.5))
for i, sp in enumerate(ct.columns):
    b = ax.bar(x + (i - 1) * w, ct[sp], w, label=sp)
    ax.bar_label(b, padding=2)
ax.set_xticks(x, ct.index)
ax.set(title="Gentoo 只在 Biscoe 岛，Chinstrap 只在 Dream 岛，Adelie 三个岛都有", ylabel="只数")
ax.legend()
plt.show()
# END SOLUTION

# %% md
### 练习 2：直方图 + 箱线图组合

做一张 1 行 2 列的图，比较泰坦尼克号**生还者**和**遇难者**的票价（`fare`）：

1. 左图：两组的票价直方图叠在一起（`alpha=0.5`，x 轴限制在 0–200）；
2. 右图：两组的箱线图并排（不显示异常点 `showfliers=False`），y 轴格式为美元；
3. 加总标题。你的结论是什么？

# %%
# BEGIN SOLUTION
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
for val, lab, c in [(1, "生还", "tab:green"), (0, "遇难", "tab:red")]:
    axes[0].hist(titanic.loc[titanic["survived"] == val, "fare"], bins=40, range=(0, 200), alpha=0.5, label=lab, color=c)
axes[0].legend(); axes[0].set(xlabel="票价", ylabel="人数", title="票价分布")
axes[1].boxplot([titanic.loc[titanic["survived"] == 1, "fare"], titanic.loc[titanic["survived"] == 0, "fare"]],
                tick_labels=["生还", "遇难"], showfliers=False)
axes[1].yaxis.set_major_formatter(mtick.FuncFormatter(lambda v, _: f"${v:.0f}"))
axes[1].set_title("票价箱线图")
fig.suptitle("生还者的票价普遍更高（与舱位相关）")
plt.tight_layout(); plt.show()
# END SOLUTION

# %% md
### 练习 3：修好一张"坏图"

下面这张图有很多问题。请找出至少 4 个问题，并画一张改进版。

# %%
bad = tips.groupby("day")["total_bill"].mean()
fig, ax = plt.subplots(figsize=(5, 3))
ax.bar(bad.index, bad.values, color=["red", "green", "blue", "yellow"])
ax.set_ylim(15, 22)
plt.show()

# %% md
*问题清单：*

1.
2.
3.
4.

# %%
# BEGIN SOLUTION
# 问题：y 轴不从 0 开始夸大差异；颜色无意义且刺眼；没有标题和轴标签；星期顺序是字母序；没有数值标签
good = tips.groupby("day")["total_bill"].mean().reindex(["Thur", "Fri", "Sat", "Sun"])
fig, ax = plt.subplots(figsize=(7, 4))
b = ax.bar(["周四", "周五", "周六", "周日"], good.values, color="#457b9d")
ax.bar_label(b, fmt="$%.1f", padding=2)
ax.set(ylim=(0, 25), ylabel="平均账单（美元）", title="周末的平均账单略高")
ax.spines[["top", "right"]].set_visible(False)
plt.show()
# END SOLUTION

# %% md
---
## 📝 课后作业

### 作业 1：泰坦尼克号信息图（50 分）

用 `subplot_mosaic` 或 `GridSpec` 做一张 2×3 布局的"泰坦尼克号乘客概览"信息图，至少包含：

1. 各舱位乘客人数（柱状图，标数字）；
2. 性别 × 舱位的生还率（分组柱状图）；
3. 年龄分布（直方图，标出平均数和中位数）；
4. 各舱位票价（箱线图，对数坐标）；
5. 登船港口构成（环形图）；
6. 一个你自己选择的图。

要求：总标题、每个子图有结论式标题、配色统一、保存为 300 dpi 的 PNG。

# %%
# BEGIN SOLUTION
fig, axd = plt.subplot_mosaic([["count", "surv", "age"], ["fare", "port", "family"]],
                              figsize=(16, 9), layout="constrained")
order = ["First", "Second", "Third"]; cn = ["头等", "二等", "三等"]
cnt = titanic["class"].value_counts().reindex(order)
b = axd["count"].bar(cn, cnt.values, color="#457b9d"); axd["count"].bar_label(b)
axd["count"].set_title("三等舱乘客超过一半")
pv = titanic.pivot_table(index="class", columns="sex", values="survived").reindex(order)
x = np.arange(3)
axd["surv"].bar(x - 0.2, pv["female"], 0.4, label="女", color="#e07a5f")
axd["surv"].bar(x + 0.2, pv["male"], 0.4, label="男", color="#3d405b")
axd["surv"].set_xticks(x, cn); axd["surv"].legend(); axd["surv"].set_title("女性生还率远高于男性")
age = titanic["age"].dropna()
axd["age"].hist(age, bins=30, color="#a8dadc", edgecolor="white")
axd["age"].axvline(age.mean(), color="red", ls="--", label=f"平均 {age.mean():.1f}")
axd["age"].axvline(age.median(), color="blue", label=f"中位 {age.median():.1f}")
axd["age"].legend(); axd["age"].set_title("乘客以 20–40 岁为主")
axd["fare"].boxplot([titanic.loc[titanic["class"] == c, "fare"].clip(lower=1) for c in order], tick_labels=cn)
axd["fare"].set_yscale("log"); axd["fare"].set_title("头等舱票价是三等舱的 10 倍左右")
pc = titanic["embark_town"].value_counts()
axd["port"].pie(pc, labels=pc.index, autopct="%1.0f%%", wedgeprops=dict(width=0.4))
axd["port"].set_title("超过七成从南安普顿登船")
fam = titanic.assign(family=titanic["sibsp"] + titanic["parch"]).groupby("family")["survived"].mean()
axd["family"].plot(fam.index, fam.values, marker="o"); axd["family"].set(xlabel="同行亲属数", title="1–3 位亲属同行时生还率最高")
fig.suptitle("泰坦尼克号 891 名乘客概览", fontsize=18)
fig.savefig("titanic_infographic.png", dpi=300)
plt.show()
# END SOLUTION

# %% md
### 作业 2：你的数据，你的图（50 分）

用你自己选的数据（第 7、12 课作业），做 3 张不同类型的图（从柱状 / 堆叠 / 直方 / 箱线 / 饼图 / 散点 / 折线中选），每张图：

1. 先写下这张图要回答的问题；
2. 说明为什么选这种图表类型；
3. 结论式标题、轴标签、单位、数据来源；
4. 至少一张图做"精修"（突出重点、去掉多余元素、直接标注数值）。

# %% md
---
## 本课小结

- 选图：比较 → 柱状；构成 → 堆叠 / 少量类别的饼图；分布 → 直方 / 箱线；关系 → 散点；趋势 → 折线。
- 柱状图：`bar` / `barh`；分组用 x 偏移；堆叠用 `bottom=`；`bar_label` 标数值。
- 饼图：只在类别少时用；环形图 `wedgeprops=dict(width=...)`。
- 直方图看形状（偏态、多峰），箱线图并排比较多组（Q1、中位数、Q3、须、异常点）。
- 排版：`subplots`、`subplot_mosaic`、`layout="constrained"`、`suptitle`；定制：`ticker` 格式化、样式表、去边框、突出重点。

**下节课预告**：Seaborn——用一行代码画出统计图，并且天生支持分组和分面。

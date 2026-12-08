# %% md
# 第 17 课：Seaborn II——类别图、联合图、配对图、热力图与定制

**本课目标**：学完这节课，你应该能够

1. 用 `countplot`、`barplot`、`pointplot` 比较类别之间的数量和平均值，理解误差线的含义；
2. 用 `boxplot`、`violinplot`、`stripplot`、`swarmplot`、`boxenplot` 比较各组的分布，并组合使用；
3. 用 `catplot` 做类别图的分面；
4. 用 `jointplot`、`pairplot` 探索两个或多个变量的关系；用 `heatmap` 展示相关系数矩阵和透视表；
5. 用主题（style / context）、调色板（palette）和 Matplotlib 方法定制图表，做出统一风格的报告图。

**课堂节奏（约 2 小时）**：数量与均值 20 分钟 → 分布比较 25 分钟 → 多变量 25 分钟 → 定制 15 分钟 → 课堂练习 35 分钟

# %%
import numpy as np
import pandas as pd
#@include cjk_font
import seaborn as sns
sns.set_theme(style="whitegrid", font=CN_FONT, rc={"axes.unicode_minus": False})

titanic = sns.load_dataset("titanic")
tips = sns.load_dataset("tips")
peng = sns.load_dataset("penguins").dropna()
taxis = sns.load_dataset("taxis")
diamonds = sns.load_dataset("diamonds")

# %% md
## 1. 数量和平均值

### 1.1 `countplot`：每类有多少个

# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
sns.countplot(data=titanic, x="class", hue="alive", ax=axes[0])
axes[0].set_title("各舱位生还 / 遇难人数")
order = taxis["pickup_borough"].value_counts().index
sns.countplot(data=taxis, y="pickup_borough", order=order, hue="color", ax=axes[1])
axes[1].set_title("曼哈顿占了绝大多数行程（按数量排序）")
plt.tight_layout(); plt.show()

# %% md
### 1.2 `barplot`：每类的平均值 + 误差线

`barplot` **不是**画原始数值，而是对每组计算**平均值**（`estimator=`），黑色竖线是 95% 置信区间（`errorbar=`）。

⚠️ 误差线很长 = 这一组样本少或波动大，平均值不太可靠。

# %%
fig, axes = plt.subplots(1, 3, figsize=(17, 4.5))
sns.barplot(data=titanic, x="class", y="survived", hue="sex", ax=axes[0])
axes[0].set(title="生还率（平均值 + 95% 置信区间）", ylabel="生还率")
sns.barplot(data=tips, x="day", y="tip", estimator="median", errorbar=None, ax=axes[1])
axes[1].set_title("小费中位数（不画误差线）")
for c in axes[1].containers:
    axes[1].bar_label(c, fmt="$%.2f")
sns.barplot(data=taxis, x="fare", y="payment", errorbar="sd", ax=axes[2])
axes[2].set_title("平均车费 ± 1 个标准差")
plt.tight_layout(); plt.show()

# %% md
### 1.3 `pointplot`：只看平均值的变化和交互

用点和线代替柱子，非常适合看**交互效应**：一个因素的影响是否随另一个因素变化（线是否平行）。

# %%
fig, ax = plt.subplots(figsize=(8, 4.5))
sns.pointplot(data=titanic, x="class", y="survived", hue="who", dodge=0.3, ax=ax)
ax.set_title("一、二等舱儿童生还率 80% 以上，三等舱只有约 4 成")
plt.show()

# %% md
## 2. 分布比较

| 图 | 展示什么 | 适合 |
|---|---|---|
| `boxplot` | 五数概括 + 异常点 | 很多组并排比较 |
| `violinplot` | KDE 形状（+ 内部箱线） | 看分布形状（多峰、偏态） |
| `stripplot` | 每个原始数据点（抖动） | 数据不多时 |
| `swarmplot` | 原始点，不重叠排开 | 几百个点以内 |
| `boxenplot` | 更多分位数的"增强箱线图" | 大数据集（几万行） |

# %%
fig, axes = plt.subplots(2, 2, figsize=(14, 9))
sns.boxplot(data=peng, x="species", y="body_mass_g", hue="sex", ax=axes[0, 0])
axes[0, 0].set_title("boxplot")
sns.violinplot(data=peng, x="species", y="body_mass_g", hue="sex", split=True, inner="quart", ax=axes[0, 1])
axes[0, 1].set_title("violinplot（split=True，左右各一个性别）")
sns.stripplot(data=peng, x="species", y="body_mass_g", hue="sex", dodge=True, alpha=0.6, ax=axes[1, 0])
axes[1, 0].set_title("stripplot")
sns.swarmplot(data=peng, x="species", y="body_mass_g", hue="sex", dodge=True, size=3, ax=axes[1, 1])
axes[1, 1].set_title("swarmplot")
plt.tight_layout(); plt.show()

# %% md
### 组合：箱线图 + 原始点

报告中常见的做法：箱线图给概括，叠上半透明的点展示样本量和分布细节。

# %%
fig, ax = plt.subplots(figsize=(9, 5))
order = ["Thur", "Fri", "Sat", "Sun"]
sns.boxplot(data=tips, x="day", y="total_bill", order=order, color="lightgray", showfliers=False, ax=ax)
sns.stripplot(data=tips, x="day", y="total_bill", order=order, hue="time", alpha=0.6, ax=ax)
ax.set_title("周五的样本很少（只有 19 桌），结论要谨慎")
plt.show()

# %% md
### 大数据集：`boxenplot`

# %%
fig, ax = plt.subplots(figsize=(11, 4.5))
sns.boxenplot(data=diamonds, x="clarity", y="price", order=["I1", "SI2", "SI1", "VS2", "VS1", "VVS2", "VVS1", "IF"], ax=ax)
ax.set(yscale="log", title="净度越高，价格中位数反而越低？——又是克拉在作怪（高净度钻石普遍更小）")
plt.show()

# %% md
### `catplot`：类别图的分面版本

`catplot(kind="strip"/"swarm"/"box"/"violin"/"boxen"/"point"/"bar"/"count", col=, row=)`

# %%
g = sns.catplot(data=titanic, x="class", y="age", hue="sex", col="alive", kind="violin",
                split=True, inner="quart", height=4, aspect=1.2)
g.set_titles("{col_name}")
g.figure.suptitle("按是否生还比较各舱位的年龄分布：遇难者以青壮年男性为主", y=1.04)
plt.show()

# %% md
## 3. 多个变量之间的关系

### 3.1 `jointplot`：两变量关系 + 各自的分布

# %%
g = sns.jointplot(data=peng, x="bill_length_mm", y="bill_depth_mm", hue="species", height=6)
g.figure.suptitle("嘴峰长度和深度可以清楚地区分三种企鹅", y=1.02)
plt.show()

# %%
g = sns.jointplot(data=diamonds, x="carat", y="price", kind="hex", height=6, color="#4c72b0")
g.ax_joint.set(xlim=(0, 3))
plt.show()

# %%
g = sns.jointplot(data=tips, x="total_bill", y="tip", kind="reg", height=6)
g.figure.suptitle("账单越多，小费越多（带回归线和置信带）", y=1.02)
plt.show()

# %% md
### 3.2 `pairplot`：所有数值变量两两配对

做探索性分析（EDA）时的"第一张图"：对角线是每个变量的分布，其他格子是两两散点图。

# %%
g = sns.pairplot(peng, hue="species", corner=True, height=2.2,
                 vars=["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"])
plt.show()

# %% md
### 3.3 `heatmap`：矩阵的颜色表示

**相关系数矩阵**：每两个变量之间线性相关的强弱（−1 到 1）。

# %%
mpg = sns.load_dataset("mpg").dropna()
corr = mpg.select_dtypes("number").corr()
mask = np.triu(np.ones_like(corr, dtype=bool))      # 只显示下三角，避免重复

fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, square=True, ax=ax)
ax.set_title("油耗与车重、排量、马力、气缸数强负相关")
plt.show()

# %% md
⚠️ 相关 ≠ 因果。而且相关系数只衡量**线性**关系——第 14 课里车重和油耗其实是曲线关系。

**透视表热力图**：第 10 课的航班数据。

# %%
fl = sns.load_dataset("flights").pivot(index="month", columns="year", values="passengers")
fig, ax = plt.subplots(figsize=(11, 6))
sns.heatmap(fl, annot=True, fmt="d", cmap="YlGnBu", linewidths=0.5, cbar_kws={"label": "千人"}, ax=ax)
ax.set_title("颜色一眼看出：年年增长，夏季最忙")
plt.show()

# %% md
## 4. 定制：主题、上下文、调色板

### 4.1 `style` 和 `context`

- `style`：背景和网格——`"whitegrid"`、`"darkgrid"`、`"white"`、`"dark"`、`"ticks"`
- `context`：整体缩放——`"paper"` < `"notebook"`（默认）< `"talk"` < `"poster"`（做幻灯片时用 `talk`）
- `sns.despine()`：去掉上、右边框

# %%
fig, axes = plt.subplots(1, 4, figsize=(18, 3.5))
for ax, st in zip(axes, ["whitegrid", "darkgrid", "white", "ticks"]):
    with sns.axes_style(st):
        sub = fig.add_subplot(ax.get_subplotspec())
        ax.remove()
        sns.boxplot(data=tips, x="day", y="tip", ax=sub)
        sub.set_title(st)
sns.set_theme(style="whitegrid", font=CN_FONT, rc={"axes.unicode_minus": False})
plt.tight_layout(); plt.show()

# %% md
### 4.2 调色板 palette

三类调色板，按数据类型选：

| 类型 | 用于 | 例子 |
|---|---|---|
| **定性**（qualitative） | 没有顺序的类别（国家、物种） | `"deep"`、`"Set2"`、`"tab10"`、`"colorblind"` |
| **顺序**（sequential） | 从小到大（年份、数量） | `"viridis"`、`"rocket"`、`"Blues"`、`"YlGnBu"` |
| **发散**（diverging） | 有中点（正负、相关系数） | `"RdBu_r"`、`"vlag"`、`"coolwarm"` |

`"colorblind"` 对色盲读者友好，正式报告推荐使用。

# %%
for name in ["deep", "colorblind", "Set2", "viridis", "rocket", "RdBu_r"]:
    sns.palplot(sns.color_palette(name, 8))
    plt.title(name, loc="left")
plt.show()

# %%
# 用字典给每个类别指定固定颜色——同一份报告里"同一个类别永远是同一个颜色"
species_colors = {"Adelie": "#ff7f0e", "Chinstrap": "#9467bd", "Gentoo": "#2ca02c"}
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
sns.scatterplot(data=peng, x="flipper_length_mm", y="body_mass_g", hue="species", palette=species_colors, ax=axes[0])
sns.boxplot(data=peng, x="species", y="bill_length_mm", hue="species", palette=species_colors, legend=False, ax=axes[1])
sns.despine()
plt.show()

# %% md
### 4.3 一张"报告级"的 Seaborn 图

Seaborn 画完之后，返回的就是 Matplotlib 的 `Axes`，所以第 15 课学的所有定制方法都能用。

# %%
sns.set_theme(style="ticks", context="talk", font=CN_FONT, rc={"axes.unicode_minus": False})
fig, ax = plt.subplots(figsize=(11, 6))
order = ["First", "Second", "Third"]
sns.barplot(data=titanic, x="class", y="survived", hue="who", order=order,
            hue_order=["child", "woman", "man"], palette="colorblind", errorbar=None, ax=ax)
for c in ax.containers:
    ax.bar_label(c, labels=[f"{v:.0%}" for v in c.datavalues], fontsize=12, padding=2)
ax.set_xticks(range(3), ["头等舱", "二等舱", "三等舱"])
ax.set(ylim=(0, 1.1), xlabel="", ylabel="生还率")
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
handles, _ = ax.get_legend_handles_labels()
ax.legend(handles, ["儿童", "女性", "成年男性"], title="", frameon=False, ncol=3, loc="upper right")
ax.set_title("泰坦尼克号：成年男性在所有舱位的生还率都最低", loc="left", fontweight="bold")
sns.despine()
fig.savefig("titanic_report.png", dpi=200, bbox_inches="tight")
plt.show()
sns.set_theme(style="whitegrid", font=CN_FONT, rc={"axes.unicode_minus": False})   # 恢复默认

# %% md
---
## 🧪 课堂练习

### 练习 1：小费数据的类别图

用 `tips`，在一张 1×3 的图中画：

1. `countplot`：每天的桌数，按 `time` 上色；
2. `barplot`：每天的平均小费占比（新建 `tip_pct` 列），按 `smoker` 上色；
3. `violinplot`：不同 `size`（人数）的 `total_bill` 分布。

每张图有结论式标题。

# %%
# BEGIN SOLUTION
tips["tip_pct"] = tips["tip"] / tips["total_bill"] * 100
fig, axes = plt.subplots(1, 3, figsize=(18, 4.5))
sns.countplot(data=tips, x="day", hue="time", ax=axes[0]); axes[0].set_title("周四主要是午餐，周末全是晚餐")
sns.barplot(data=tips, x="day", y="tip_pct", hue="smoker", ax=axes[1]); axes[1].set_title("吸烟者小费占比波动更大")
sns.violinplot(data=tips, x="size", y="total_bill", ax=axes[2]); axes[2].set_title("人越多账单越高")
plt.tight_layout(); plt.show()
# END SOLUTION

# %% md
### 练习 2：探索性分析三件套

对 `mpg` 数据做 EDA：

1. `pairplot`：变量用 `mpg`、`horsepower`、`weight`、`acceleration`，按 `origin` 上色，`corner=True`；
2. 相关系数热力图（只显示下三角，标数值）；
3. 从热力图中找出和 `mpg` **正相关最强**的变量，存为字符串 `best_pos`；**负相关最强**的变量，存为 `best_neg`。

# %%
# BEGIN SOLUTION
sns.pairplot(mpg, vars=["mpg", "horsepower", "weight", "acceleration"], hue="origin", corner=True, height=2.2)
plt.show()
c = mpg.select_dtypes("number").corr()
fig, ax = plt.subplots(figsize=(7, 5.5))
sns.heatmap(c, mask=np.triu(np.ones_like(c, dtype=bool)), annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, ax=ax)
plt.show()
r = c["mpg"].drop("mpg")
best_pos, best_neg = r.idxmax(), r.idxmin()
# END SOLUTION
print(best_pos, best_neg)

# %%
assert best_pos == "model_year" and best_neg == "weight"
print("✅ 练习 2 通过")

# %% md
### 练习 3：出租车的分面类别图

用 `catplot` 画：x 是 `payment`，y 是 `tip`，`kind="box"`，按 `pickup_borough` 分列（`col_wrap=2`），不显示异常点。总标题写出你的发现。

# %%
# BEGIN SOLUTION
g = sns.catplot(data=taxis.dropna(subset=["payment", "pickup_borough"]), x="payment", y="tip",
                col="pickup_borough", col_wrap=2, kind="box", showfliers=False, height=3.2, aspect=1.3)
g.figure.suptitle("所有区的现金行程都几乎没有记录到小费", y=1.03)
plt.show()
# END SOLUTION

# %% md
---
## 📝 课后作业

### 作业 1：泰坦尼克号的完整 EDA 报告（60 分）

把第 7–17 课学到的东西串起来，为泰坦尼克号数据写一份完整的探索性分析报告（笔记本形式，图文并茂）：

1. **数据概况**：行列数、每列含义、缺失情况（用热力图 `sns.heatmap(titanic.isna(), cbar=False)` 可视化缺失）；
2. **清洗**：处理缺失（说明理由）、新增特征（如家庭人数、年龄段、称呼）；
3. **单变量**：至少 3 张分布图 / 计数图；
4. **双变量**：至少 4 张图，分析性别、舱位、年龄、票价、家庭人数和生还的关系；
5. **多变量**：至少 1 张分面图或 `pointplot` 展示交互效应；
6. **结论**：5 条以内的要点，每条有数字支持。

所有图统一配色（`palette` 字典），结论式标题，中文标签。

# %%
# BEGIN SOLUTION
t = titanic.copy()
fig, ax = plt.subplots(figsize=(8, 3))
sns.heatmap(t.isna().T, cbar=False, ax=ax); ax.set_title("缺失值分布：deck 大量缺失，age 部分缺失"); plt.show()
t["age"] = t["age"].fillna(t.groupby(["class", "sex"])["age"].transform("median"))
t["family"] = t["sibsp"] + t["parch"]
t["age_group"] = pd.cut(t["age"], [0, 12, 18, 35, 60, 100], labels=["儿童", "青少年", "青年", "中年", "老年"])
pal = {"yes": "#2a9d8f", "no": "#e76f51"}
fig, axes = plt.subplots(1, 3, figsize=(18, 4))
sns.countplot(data=t, x="class", ax=axes[0]); sns.histplot(data=t, x="age", bins=30, ax=axes[1]); sns.histplot(data=t, x="fare", log_scale=True, ax=axes[2])
plt.show()
fig, axes = plt.subplots(2, 2, figsize=(14, 9))
sns.barplot(data=t, x="sex", y="survived", ax=axes[0, 0]); sns.barplot(data=t, x="class", y="survived", ax=axes[0, 1])
sns.barplot(data=t, x="age_group", y="survived", ax=axes[1, 0]); sns.pointplot(data=t, x="family", y="survived", ax=axes[1, 1])
plt.tight_layout(); plt.show()
sns.catplot(data=t, x="age_group", y="survived", hue="sex", col="class", kind="point", height=3.5); plt.show()
# END SOLUTION

# %% md
### 作业 2：统一风格的图表模板（40 分）

写一个函数 `apply_report_style(ax, title, subtitle=None, source=None)`：给任意 `Axes` 加上左对齐的粗体标题、灰色副标题、右下角的数据来源，去掉上右边框。然后用它重新美化本课的 3 张图，并保存为 PNG。（以后做期末项目可以直接复用）

# %%
# BEGIN SOLUTION
def apply_report_style(ax, title, subtitle=None, source=None):
    ax.set_title(title, loc="left", fontsize=14, fontweight="bold", pad=22 if subtitle else 8)
    if subtitle:
        ax.text(0, 1.02, subtitle, transform=ax.transAxes, fontsize=10, color="gray")
    if source:
        ax.text(1, -0.15, f"数据来源：{source}", transform=ax.transAxes, ha="right", fontsize=8, color="gray")
    sns.despine(ax=ax)
    return ax

fig, ax = plt.subplots(figsize=(9, 5))
sns.boxplot(data=peng, x="species", y="body_mass_g", hue="sex", ax=ax)
apply_report_style(ax, "Gentoo 企鹅最重", "三种企鹅体重分布（克），按性别", "Palmer Station LTER")
fig.savefig("peng_report.png", dpi=200, bbox_inches="tight"); plt.show()
# END SOLUTION

# %% md
---
## 本课小结

- 数量：`countplot`；均值：`barplot`（注意误差线）、`pointplot`（看交互）。
- 分布比较：`boxplot`、`violinplot`、`stripplot` / `swarmplot`、`boxenplot`；常用"箱线 + 原始点"组合；`catplot` 分面。
- 多变量：`jointplot`（关系 + 边缘分布）、`pairplot`（EDA 第一张图）、`heatmap`（相关矩阵、透视表）。
- 定制：`set_theme(style=, context=, palette=)`、`despine`；调色板分定性 / 顺序 / 发散；固定类别颜色用字典；Seaborn 返回的是 Matplotlib `Axes`，可继续精修。

**下节课预告**：机器学习入门——用 scikit-learn 让电脑从数据中"学习"规律，从回归开始。

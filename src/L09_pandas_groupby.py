# %% md
# 第 9 课：pandas 进阶 I——分组聚合 groupby

**本课目标**：学完这节课，你应该能够

1. 用"拆分 → 应用 → 合并"（split-apply-combine）的思路描述一个分析问题；
2. 用 `groupby` 按一列或多列分组，计算 `sum`、`mean`、`size`、`count`、`nunique` 等统计量；
3. 用 `agg` 的**命名聚合**一次算出多个指标，并使用自定义函数；
4. 区分 `agg`（每组一行）、`transform`（保持原行数）、`filter`（保留/丢弃整组），并用它们解决"组内占比""组内排名""用组平均填补缺失"等实际问题；
5. 按时间分组（`resample`、`pd.Grouper`）和取每组前 N 名。

**课堂节奏（约 2 小时）**：基本分组 25 分钟 → agg 20 分钟 → transform / filter 25 分钟 → 时间分组与 Top-N 15 分钟 → 课堂练习 35 分钟

# %%
import numpy as np
import pandas as pd
pd.set_option("display.max_columns", 20)
BASE = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/"

taxis = pd.read_csv(BASE + "taxis.csv", parse_dates=["pickup", "dropoff"])
titanic = pd.read_csv(BASE + "titanic.csv")
health = pd.read_csv(BASE + "healthexp.csv")
print(taxis.shape, titanic.shape, health.shape)

# %% md
## 1. 拆分 → 应用 → 合并

问题："纽约出租车在各个区（borough）的平均车费是多少？"

1. **拆分**：按 `pickup_borough` 把所有行程分成若干组；
2. **应用**：对每组的 `fare` 求平均；
3. **合并**：把各组结果拼成一个新的 Series。

```python
df.groupby("分组列")["要算的列"].聚合函数()
```

# %%
taxis.groupby("pickup_borough")["fare"].mean().round(2)

# %%
# 看看 groupby 对象内部：每组是原表的一部分
g = taxis.groupby("pickup_borough")
print(g.ngroups, "组")
print(g.size())
g.get_group("Bronx").head(3)

# %% md
### 常用聚合函数

| 函数 | 含义 |
|---|---|
| `size()` | 每组**行数**（包括缺失值） |
| `count()` | 每组**非缺失值**个数 |
| `sum` / `mean` / `median` / `min` / `max` / `std` | 常规统计 |
| `nunique()` | 不同值的个数 |
| `first()` / `last()` | 第一个 / 最后一个 |
| `quantile(0.9)` | 分位数 |

# %%
print(titanic.groupby("class")["age"].size())     # 每个舱位的总人数
print(titanic.groupby("class")["age"].count())    # 其中有年龄记录的人数

# %% md
### 按多列分组

结果的索引是**多级索引**（MultiIndex），第 10 课会详细讲。加上 `as_index=False` 可以得到普通表格。

# %%
# 泰坦尼克号：舱位 × 性别 的生还率
titanic.groupby(["class", "sex"])["survived"].mean().round(3)

# %%
titanic.groupby(["class", "sex"], as_index=False)["survived"].mean().round(3)

# %% md
**结论**：头等舱女性生还率 97%，三等舱男性只有 14%。"妇女儿童优先"和"舱位"共同决定了生死——数据让历史变得具体。

## 2. `agg`：一次算多个指标

推荐写法是**命名聚合**：`新列名=("原列名", "函数")`，结果的列名清晰可控。

# %%
by_borough = taxis.groupby("pickup_borough").agg(
    trips=("fare", "size"),
    avg_fare=("fare", "mean"),
    median_distance=("distance", "median"),
    total_tips=("tip", "sum"),
    zones=("pickup_zone", "nunique"),
).round(2).sort_values("trips", ascending=False)
by_borough

# %%
# 自定义函数：比如"小费为 0 的比例"、"极差"
def zero_share(s):
    return (s == 0).mean()

taxis.groupby("payment").agg(
    trips=("tip", "size"),
    avg_tip=("tip", "mean"),
    zero_tip_share=("tip", zero_share),
    fare_range=("fare", lambda s: s.max() - s.min()),
).round(3)

# %% md
**解读**：现金付款几乎 100% "零小费"——再次提醒我们：现金小费不进系统，不能据此说现金乘客不给小费。

### 对多列同时用多个函数

# %%
titanic.groupby("class")[["age", "fare"]].agg(["mean", "median", "max"]).round(1)

# %% md
## 3. `transform`：结果和原表一样长

`agg` 每组压成一行；`transform` 把组内结果**广播回每一行**。适用于：

- 占本组的百分比
- 和本组平均的差（"高于平均多少"）
- 组内标准化（z-score）
- 用本组平均 / 中位数填补缺失值

**真实例子：各国医疗支出**。`healthexp` 是 6 个发达国家 1970–2020 年的人均医疗支出（美元，按购买力平价）和人均预期寿命（来自 OECD）。

# %%
health.head()

# %%
h = health.sort_values(["Country", "Year"]).copy()
h["country_avg_spend"] = h.groupby("Country")["Spending_USD"].transform("mean")
h["spend_vs_first_year"] = h["Spending_USD"] / h.groupby("Country")["Spending_USD"].transform("first")
h["yoy_growth_pct"] = h.groupby("Country")["Spending_USD"].pct_change() * 100
h.query("Year in [1970, 2000, 2020]").round(2)

# %% md
**发现**：美国人均医疗支出从 1970 年到 2020 年涨了 30 多倍，远超其他国家，但预期寿命并没有领先——这是医疗经济学里非常有名的现象。

### 用组内统计量填补缺失值

泰坦尼克号有 177 人缺年龄。比起用全体平均年龄填补，用"同舱位、同性别"的**中位数**填补更合理：

# %%
t = titanic.copy()
t["age_filled"] = t["age"].fillna(t.groupby(["class", "sex"])["age"].transform("median"))
print("填补前缺失:", t["age"].isna().sum(), " 填补后缺失:", t["age_filled"].isna().sum())
print(t.groupby(["class", "sex"])["age"].median())

# %% md
### 组内排名

# %%
taxis["fare_rank_in_borough"] = taxis.groupby("pickup_borough")["fare"].rank(ascending=False, method="first")
taxis.loc[taxis["fare_rank_in_borough"] <= 2, ["pickup_borough", "pickup_zone", "dropoff_zone", "distance", "fare"]].sort_values("pickup_borough")

# %% md
## 4. `filter`：按组的条件保留或丢弃整组

例子：只分析行程数 ≥ 50 的上车区域（样本太少的区域，平均值不可靠）。

# %%
busy_zones = taxis.groupby("pickup_zone").filter(lambda g: len(g) >= 50)
print(taxis["pickup_zone"].nunique(), "个区域 →", busy_zones["pickup_zone"].nunique(), "个繁忙区域")
busy_zones.groupby("pickup_zone")["tip"].mean().sort_values(ascending=False).head(5).round(2)

# %% md
## 5. 每组前 N 名

- `df.sort_values(...).groupby(...).head(n)`：排序后每组取前 n 行
- `df.groupby(...)["列"].nlargest(n)`：每组最大的 n 个值

# %%
# 每个区（borough）车费最高的 2 趟行程
(taxis.sort_values("fare", ascending=False)
      .groupby("pickup_borough")
      .head(2)[["pickup_borough", "pickup_zone", "dropoff_zone", "fare"]]
      .sort_values("pickup_borough"))

# %% md
## 6. 按时间分组

- `df.resample("D", on="日期列")`：按天 / 周（`W`）/ 月（`MS` 月初）重采样
- `pd.Grouper(key="日期列", freq="W")`：可以和其他列一起分组
- 也可以先用 `.dt` 取出小时、星期，再 `groupby`

# %%
daily = taxis.resample("D", on="pickup").agg(trips=("fare", "size"), revenue=("total", "sum"))
daily.head(7)

# %%
weekly_color = taxis.groupby([pd.Grouper(key="pickup", freq="W"), "color"])["fare"].size()
weekly_color.head(6)

# %%
# 每周几、每小时的平均行程数：先算每天每小时的行程数，再按 星期×小时 平均
hourly = taxis.set_index("pickup").resample("h")["fare"].size().to_frame("trips")
hourly["weekday"] = hourly.index.day_name()
hourly["hour"] = hourly.index.hour
hourly.groupby("hour")["trips"].mean().round(1).sort_values(ascending=False).head(5)

# %% md
---
## 🧪 课堂练习

### 练习 1：泰坦尼克号分组统计

1. 每个登船港口（`embark_town`）的乘客数、生还率、平均票价，用命名聚合，列名为 `n`、`survival`、`avg_fare`，存为 `by_port`；
2. 按 `who`（man / woman / child）和 `class` 分组，计算生还率，存为 Series `who_class`。

# %%
# BEGIN SOLUTION
by_port = titanic.groupby("embark_town").agg(n=("survived", "size"),
                                              survival=("survived", "mean"),
                                              avg_fare=("fare", "mean"))
who_class = titanic.groupby(["who", "class"])["survived"].mean()
# END SOLUTION
print(by_port.round(3))
print(who_class.round(3))

# %%
assert list(by_port.columns) == ["n", "survival", "avg_fare"] and by_port["n"].sum() == 889
assert np.isclose(who_class.loc[("child", "First")], titanic.query("who == 'child' and `class` == 'First'")["survived"].mean())
print("✅ 练习 1 通过")

# %% md
### 练习 2：出租车各区占比

1. 给 `taxis` 新增 `fare_share_in_borough`：每趟车费占该上车区（`pickup_borough`）全部车费的比例；
2. 新增 `above_borough_avg`：车费是否高于该区平均车费（布尔值）；
3. 统计每个区"高于本区平均"的行程比例，存为 `above_ratio`。

# %%
# BEGIN SOLUTION
grp = taxis.groupby("pickup_borough")["fare"]
taxis["fare_share_in_borough"] = taxis["fare"] / grp.transform("sum")
taxis["above_borough_avg"] = taxis["fare"] > grp.transform("mean")
above_ratio = taxis.groupby("pickup_borough")["above_borough_avg"].mean()
# END SOLUTION
print(above_ratio.round(3))

# %%
assert np.allclose(taxis.groupby("pickup_borough")["fare_share_in_borough"].sum(), 1)
assert above_ratio.between(0, 1).all() and len(above_ratio) == taxis["pickup_borough"].nunique()
print("✅ 练习 2 通过")

# %% md
### 练习 3：医疗支出增长

用 `health`：

1. 计算每个国家 1970–2020 年间人均支出的**年均复合增长率**（CAGR）：`(最后一年 / 第一年) ** (1 / 年数) - 1`，存为 Series `cagr`（提示：先排序，再 `agg(first=..., last=..., years=...)` 或用 `apply`）；
2. 找出每个国家预期寿命最高的那一年，存为 DataFrame `best_year`，列为 `Country`、`Year`、`Life_Expectancy`。

# %%
# BEGIN SOLUTION
hs = health.sort_values(["Country", "Year"])
summary = hs.groupby("Country").agg(first=("Spending_USD", "first"), last=("Spending_USD", "last"),
                                    y0=("Year", "first"), y1=("Year", "last"))
cagr = (summary["last"] / summary["first"]) ** (1 / (summary["y1"] - summary["y0"])) - 1
best_year = hs.loc[hs.groupby("Country")["Life_Expectancy"].idxmax(), ["Country", "Year", "Life_Expectancy"]]
# END SOLUTION
print((cagr * 100).round(2).sort_values())
best_year

# %%
assert cagr.idxmax() == "Great Britain" and len(best_year) == 6
print("✅ 练习 3 通过")

# %% md teacher
> 讲评要点：美国的**绝对值**最高（2020 年约 11,859 美元，是 1970 年的 36 倍），但**增长率**最高的是英国——因为它的起点最低。"看绝对值还是看增长率"是汇报时常见的误导来源。另外，各国的年份记录数并不一样（法国只有 35 年），用"最后一年 − 第一年"计算年数比用记录条数更准确。

# %% md
### 练习 4：只看"够样本"的区域

找出行程数 ≥ 100 的上车区域（`pickup_zone`），计算它们的平均行程距离，取最远的 3 个区域，存为 Series `far_zones`。

# %%
# BEGIN SOLUTION
far_zones = (taxis.groupby("pickup_zone").filter(lambda g: len(g) >= 100)
             .groupby("pickup_zone")["distance"].mean().nlargest(3))
# END SOLUTION
far_zones

# %%
assert len(far_zones) == 3 and (taxis["pickup_zone"].value_counts()[far_zones.index] >= 100).all()
print("✅ 练习 4 通过")

# %% md
---
## 📝 课后作业

### 作业 1：小费数据深挖（50 分）

```python
tips = pd.read_csv(BASE + "tips.csv")
```

1. 新增 `tip_pct`（小费占账单百分比）。按 `day` 和 `time` 分组，计算平均 `tip_pct`、平均人数、记录数（命名聚合），哪个组合最"大方"？样本量够吗？
2. 用 `transform` 新增 `vs_day_avg`：每条记录的 `tip_pct` 减去**当天**平均 `tip_pct`。哪条记录比当天平均高得最多？它有什么特别之处？
3. 每种 `size`（就餐人数）的平均账单和平均人均消费；人多的桌人均消费更高还是更低？
4. 用 2–3 句话写下你的发现，并指出至少一个"不能下结论"的地方。

# %%
# BEGIN SOLUTION
tips = pd.read_csv(BASE + "tips.csv")
tips["tip_pct"] = tips["tip"] / tips["total_bill"] * 100
g = tips.groupby(["day", "time"]).agg(avg_tip_pct=("tip_pct", "mean"),
                                       avg_size=("size", "mean"), n=("tip", "size")).round(2)
print(g.sort_values("avg_tip_pct", ascending=False))
tips["vs_day_avg"] = tips["tip_pct"] - tips.groupby("day")["tip_pct"].transform("mean")
print(tips.loc[tips["vs_day_avg"].idxmax()])
print(tips.assign(per_person=tips["total_bill"] / tips["size"])
          .groupby("size").agg(avg_bill=("total_bill", "mean"), per_person=("per_person", "mean"), n=("tip", "size")).round(2))
# END SOLUTION

# %% md
### 作业 2：全球碳排放分析（50 分）

Our World in Data 的碳排放数据（每个国家每年一行）：

```python
co2 = pd.read_csv("https://raw.githubusercontent.com/owid/co2-data/master/owid-co2-data.csv",
                  usecols=["country", "year", "iso_code", "population", "gdp", "co2", "co2_per_capita"])
co2 = co2[co2["iso_code"].notna() & ~co2["iso_code"].str.startswith("OWID", na=False)]   # 去掉"世界""亚洲"等汇总行
```

1. 新增 `decade` 列（如 1990、2000、2010），只看 1960 年以后，计算每个国家每个年代的**平均年排放量**；
2. 找出 2010 年代平均排放量最大的 10 个国家；
3. 对每个国家，计算 2022 年排放量占其**历史最高年份排放量**的比例（`transform("max")`），哪些大国已经明显"过峰"（比例 < 0.8）？
4. 用 `filter` 只保留 2000 年以后**每年都有数据**的国家，计算它们 2000–2022 年人均排放的变化（最后一年 − 第一年），变化最大的增加和减少各 5 个国家。

# %%
# BEGIN SOLUTION
co2 = pd.read_csv("https://raw.githubusercontent.com/owid/co2-data/master/owid-co2-data.csv",
                  usecols=["country", "year", "iso_code", "population", "gdp", "co2", "co2_per_capita"])
co2 = co2[co2["iso_code"].notna() & ~co2["iso_code"].str.startswith("OWID", na=False)]
c = co2[co2["year"] >= 1960].copy()
c["decade"] = c["year"] // 10 * 10
dec = c.groupby(["country", "decade"])["co2"].mean()
print(dec.xs(2010, level="decade").nlargest(10).round(0))
c["share_of_peak"] = c["co2"] / c.groupby("country")["co2"].transform("max")
peak = c[(c["year"] == 2022) & (c["co2"] > 200) & (c["share_of_peak"] < 0.8)]
print(peak[["country", "co2", "share_of_peak"]].sort_values("co2", ascending=False).round(2))
recent = c[(c["year"] >= 2000) & (c["year"] <= 2022)].dropna(subset=["co2_per_capita"])
full = recent.groupby("country").filter(lambda g: g["year"].nunique() == 23)
change = full.sort_values("year").groupby("country")["co2_per_capita"].agg(lambda s: s.iloc[-1] - s.iloc[0])
print(change.nlargest(5).round(2)); print(change.nsmallest(5).round(2))
# END SOLUTION

# %% md
---
## 本课小结

- `groupby` = 拆分 → 应用 → 合并；`size` 数行、`count` 数非缺失。
- `agg` 命名聚合：`新列=("原列", 函数)`，函数可以是字符串、自定义函数或 `lambda`。
- `transform` 保持行数：组内占比、和组平均比较、组内填补缺失、`rank`、`pct_change`。
- `filter` 按组条件保留整组；排序 + `groupby().head(n)` 取每组前 N。
- 时间分组：`resample(on=...)`、`pd.Grouper(key=..., freq=...)`、`.dt.hour`。

**下节课预告**：多级索引、`stack` / `unstack`、透视表——把分组结果变成一目了然的报表。

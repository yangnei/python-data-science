# %% md
# 第 11 课：pandas 进阶 III——合并与拼接（merge、join、concat）

**本课目标**：学完这节课，你应该能够

1. 解释为什么数据要分表存储，以及"明细表"和"维度表"的区别；
2. 用 `merge` 按一个或多个键合并表格，区分 inner / left / right / outer；
3. 用 `indicator` 和 `validate` 检查合并质量，识别"孤儿记录"和"行数爆炸"；
4. 处理真实数据中"同一事物不同叫法"的问题，并注意单位和口径；
5. 用 `concat` 拼接多个文件 / 多张表，用 `join` 按索引合并。

**课堂节奏（约 2 小时）**：merge 基础 30 分钟 → 质量检查 15 分钟 → 真实数据合并案例 25 分钟 → concat 15 分钟 → 课堂练习 35 分钟

# %%
import numpy as np
import pandas as pd
pd.set_option("display.max_columns", 20)
rng = np.random.default_rng(5)

# %% md
## 0. 今天的数据：一家小网店

我们造三张表，模拟真实业务里常见的"分表存储"：

- `customers`：顾客信息
- `products`：商品信息
- `orders`：订单明细（每行一个订单里的一种商品）

# %%
customers = pd.DataFrame({
    "customer_id": [101, 102, 103, 104, 105, 106],
    "name": ["Ava", "Ben", "Chen", "Dina", "Eli", "Fay"],
    "city": ["Toronto", "Waterloo", "Toronto", "Ottawa", "Waterloo", "Vancouver"],
    "member": [True, False, True, True, False, False],
})
products = pd.DataFrame({
    "sku": ["P1", "P2", "P3", "P4", "P5"],
    "product": ["Notebook", "Pen Set", "Backpack", "Desk Lamp", "Mug"],
    "category": ["Stationery", "Stationery", "Bags", "Home", "Home"],
    "price": [4.5, 12.0, 49.9, 29.0, 9.5],
})
n = 60
orders = pd.DataFrame({
    "order_id": np.arange(5001, 5001 + n),
    "date": pd.to_datetime("2025-01-01") + pd.to_timedelta(rng.integers(0, 90, n), unit="D"),
    "customer_id": rng.choice([101, 102, 103, 104, 105, 107], n),   # 107 不在顾客表里！
    "sku": rng.choice(["P1", "P2", "P3", "P4", "P5"], n, p=[.3, .2, .15, .15, .2]),
    "qty": rng.integers(1, 6, n),
})
orders.head()

# %% md
## 1. 合并：`merge`

`pd.merge(left, right, on="键", how="方式")`，类似 SQL 的 JOIN：

| how | 保留哪些行 |
|---|---|
| `inner`（默认） | 两边都有的键 |
| `left` | 左表全部，右表匹配不到填 NaN |
| `right` | 右表全部 |
| `outer` | 两边全部 |

实用参数：

- `left_on` / `right_on`：两边键名不同时
- `indicator=True`：多一列 `_merge`，告诉你每行来自哪边——排查问题神器
- `validate="many_to_one"`：检查键的对应关系，防止意外"行数爆炸"
- `suffixes=("_x", "_y")`：两边有同名列时的后缀

先把商品信息合并到订单上，计算金额：

# %%
sales = orders.merge(products, on="sku", how="left", validate="many_to_one")
sales["amount"] = sales["qty"] * sales["price"]
sales.head()

# %%
# 再合并顾客信息：比较不同 how 的结果行数
for how in ["inner", "left", "right", "outer"]:
    print(how, len(sales.merge(customers, on="customer_id", how=how)))

# %%
check = sales.merge(customers, on="customer_id", how="outer", indicator=True)
print(check["_merge"].value_counts())
check.loc[check["_merge"] != "both", ["order_id", "customer_id", "name", "_merge"]].drop_duplicates("customer_id")

# %% md
**解读**：`left_only` 是顾客 107 的订单（顾客表里没有这个人，可能是数据录入错误）；`right_only` 是 Fay（106），她从没下过单。实际工作中，合并后**先检查行数和 `_merge`**，再往下分析。

# %%
full = sales.merge(customers, on="customer_id", how="left")
full["name"] = full["name"].fillna("Unknown")
full.head()

# %% md
### `join`：按索引合并

`df.join(other)` 是"按索引的 left merge"的简写，适合另一张表已经把键设为索引的情况。

# %%
cust_idx = customers.set_index("customer_id")
orders.join(cust_idx, on="customer_id", how="left").head(3)

# %% md
### 合并的"行数爆炸"：多对多

如果两边的键都有重复，merge 会产生**笛卡尔积**：左边 3 行 × 右边 4 行 = 12 行。这通常是 bug。`validate` 参数能提前报错：

| validate | 含义 |
|---|---|
| `"one_to_one"` / `"1:1"` | 两边键都唯一 |
| `"one_to_many"` / `"1:m"` | 左边唯一 |
| `"many_to_one"` / `"m:1"` | 右边唯一（最常见：明细表 merge 维度表） |

# %%
promo = pd.DataFrame({"sku": ["P1", "P1", "P3"], "promo": ["Spring", "Summer", "Spring"]})
exploded = orders.merge(promo, on="sku")
print(len(orders[orders["sku"].isin(["P1", "P3"])]), "→", len(exploded), "行（P1 的每个订单被复制了 2 次）")
try:
    orders.merge(promo, on="sku", validate="many_to_one")
except Exception as e:
    print("validate 报错:", type(e).__name__, e)

# %% md
## 2. 真实例子：合并两个来源的国家数据

现实中最常见的合并难题：**同一个东西，两个数据源叫法不一样**。

把 OECD 的医疗支出数据（`healthexp`）和 Our World in Data 的人口、GDP、碳排放数据合并，回答：**医疗支出占 GDP 的比例是多少？**

# %%
health = pd.read_csv("https://raw.githubusercontent.com/mwaskom/seaborn-data/master/healthexp.csv")
owid = pd.read_csv("https://raw.githubusercontent.com/owid/co2-data/master/owid-co2-data.csv",
                   usecols=["country", "year", "population", "gdp", "co2_per_capita"])
print(health["Country"].unique())
print(owid.shape)

# %%
# 第一次尝试：直接合并
m1 = health.merge(owid, left_on=["Country", "Year"], right_on=["country", "year"], how="left", indicator=True)
print(m1["_merge"].value_counts())
print("没匹配上的国家:", m1.loc[m1["_merge"] == "left_only", "Country"].unique())

# %%
# 查一下 OWID 里这两个国家叫什么
print(owid.loc[owid["country"].str.contains("United|America|Brit", na=False), "country"].unique())

# %%
# 第二次：先统一名称，再合并
name_map = {"USA": "United States", "Great Britain": "United Kingdom"}
health["country_std"] = health["Country"].replace(name_map)
merged = health.merge(owid, left_on=["country_std", "Year"], right_on=["country", "year"],
                      how="left", validate="one_to_one", indicator=True)
print(merged["_merge"].value_counts())

merged["gdp_per_capita"] = merged["gdp"] / merged["population"]
merged["health_share_gdp_pct"] = merged["Spending_USD"] / merged["gdp_per_capita"] * 100
merged.query("Year in [1980, 2000, 2018]").pivot(index="Country", columns="Year", values="health_share_gdp_pct").round(1)

# %% md
**发现**：2018 年美国的比例明显高于其他国家（官方统计约 17%，其他国家约 10%–12%），这一点和公开报道一致。

⚠️ 但是 1980 年的数字（3% 左右）明显偏低——官方统计当年大约是 6%–9%。原因是**口径不一致**：医疗支出用的是**当年价格**，而 OWID 的 GDP 是按**固定年份价格**（经过通胀调整）计算的，越早的年份，分母被"放大"得越多。

这是一个非常真实的教训：**代码合并成功了，不代表数字是对的**。合并不同来源的数据时，一定要核对单位和口径，并和公开的权威数字对照一下。

## 3. 拼接：`concat`

真实场景：每个月一个文件（`sales_2024_01.csv`、`sales_2024_02.csv`……），需要合成一张大表。

# %%
# 用出租车数据模拟"每天一个文件"
taxis = pd.read_csv("https://raw.githubusercontent.com/mwaskom/seaborn-data/master/taxis.csv", parse_dates=["pickup"])
import os
os.makedirs("daily", exist_ok=True)
for day, part in taxis.groupby(taxis["pickup"].dt.date):
    part.to_csv(f"daily/taxis_{day}.csv", index=False)
print(sorted(os.listdir("daily"))[:5], len(os.listdir("daily")), "个文件")

# %%
import glob
files = sorted(glob.glob("daily/taxis_*.csv"))
parts = []
for f in files:
    df = pd.read_csv(f)
    df["source_file"] = os.path.basename(f)       # 记录来源，方便追查问题
    parts.append(df)
all_taxis = pd.concat(parts, ignore_index=True)
print(all_taxis.shape, "原始:", taxis.shape)

# %% md
⚠️ **不要**在循环里反复 `all = pd.concat([all, df])`——每次都复制整张表，文件多时非常慢。正确做法：先把每块放进列表，最后 `concat` 一次。

# %% md
### `concat` 的更多用法

- `pd.concat([df1, df2])`：上下拼接（行数相加），列按名字对齐
- `pd.concat([df1, df2], axis=1)`：左右拼接，行按索引对齐
- `ignore_index=True`：重新编号
- `keys=[...]`：给每块加一个标签，形成多级索引

**concat vs merge**：concat 是"堆叠"，不看内容；merge 是"按键匹配"。

# %%
q1 = pd.DataFrame({"region": ["East", "West"], "sales": [120, 95]})
q2 = pd.DataFrame({"region": ["East", "West", "North"], "sales": [130, 101, 40]})
print(pd.concat([q1, q2], keys=["Q1", "Q2"]))
print(pd.concat([q1, q2], ignore_index=True))

# %%
# 列不一致时，缺的地方是 NaN
q3 = pd.DataFrame({"region": ["East"], "sales": [140], "returns": [3]})
pd.concat([q1, q3], ignore_index=True)

# %% md
---
## 🧪 课堂练习

# %% md
### 练习 1：找出问题数据

1. 用 `merge(..., indicator=True)` 找出 `orders` 中所有**顾客编号在顾客表里不存在**的订单号，存为列表 `orphan_orders`。
2. 找出**从未下单**的顾客姓名，存为列表 `never_bought`。

# %%
# BEGIN SOLUTION
m = orders.merge(customers, on="customer_id", how="outer", indicator=True)
orphan_orders = m.loc[m["_merge"] == "left_only", "order_id"].astype(int).tolist()
never_bought = m.loc[m["_merge"] == "right_only", "name"].tolist()
# END SOLUTION
print(len(orphan_orders), never_bought)

# %%
assert sorted(orphan_orders) == sorted(orders.loc[orders["customer_id"] == 107, "order_id"].tolist())
assert never_bought == ["Fay"]
print("✅ 练习 1 通过")

# %% md
### 练习 2：订单报表

1. 把 `orders`、`products`、`customers` 三张表合并成 `report`：保留所有订单（不存在的顾客姓名填 `"Unknown"`），用 `validate` 检查关系；
2. 计算每个城市（`city`，缺失填 `"Unknown"`）每个品类（`category`）的销售额（`qty * price`），做成宽表 `city_cat`（行城市、列品类，空的填 0）。

# %%
# BEGIN SOLUTION
report = (orders
          .merge(products, on="sku", how="left", validate="many_to_one")
          .merge(customers, on="customer_id", how="left", validate="many_to_one"))
report["name"] = report["name"].fillna("Unknown")
report["city"] = report["city"].fillna("Unknown")
report["amount"] = report["qty"] * report["price"]
city_cat = report.pivot_table(index="city", columns="category", values="amount", aggfunc="sum", fill_value=0)
# END SOLUTION
city_cat

# %%
assert len(report) == len(orders)
assert np.isclose(city_cat.values.sum(), (orders.merge(products, on="sku").eval("qty * price")).sum())
assert "Unknown" in city_cat.index
print("✅ 练习 2 通过")

# %% md
### 练习 3：两个 key 的合并

下面是两家门店每天的客流（`traffic`）和销售（`sales`）。注意 `sales` 的列名和 `traffic` 不一样，而且有一天的销售记录缺失。

1. 按"门店 + 日期"合并成 `daily`，保留所有客流记录；
2. 计算转化率 `conv = orders / visitors`；
3. 找出销售记录缺失的那一行，存为 `missing_row`（DataFrame）。

# %%
traffic = pd.DataFrame({"store": ["A", "A", "A", "B", "B", "B"],
                        "date": pd.to_datetime(["2025-03-01", "2025-03-02", "2025-03-03"] * 2),
                        "visitors": [520, 610, 480, 300, 350, 290]})
sales = pd.DataFrame({"shop": ["A", "A", "A", "B", "B"],
                      "day": pd.to_datetime(["2025-03-01", "2025-03-02", "2025-03-03", "2025-03-01", "2025-03-03"]),
                      "orders": [52, 70, 41, 33, 25]})
# BEGIN SOLUTION
daily = traffic.merge(sales, left_on=["store", "date"], right_on=["shop", "day"], how="left").drop(columns=["shop", "day"])
daily["conv"] = daily["orders"] / daily["visitors"]
missing_row = daily[daily["orders"].isna()]
# END SOLUTION
daily

# %%
assert len(daily) == 6 and missing_row[["store"]].values.tolist() == [["B"]]
assert missing_row["date"].iloc[0] == pd.Timestamp("2025-03-02")
print("✅ 练习 3 通过")

# %% md
---
## 📝 课后作业

# %% md
### 作业 1：学校成绩多表合并（50 分）

下面是一所学校的三张表。请完成：

1. 把三张表合并成一张"成绩总表"：每行一名学生的一门课成绩，包含学生姓名、年级、课程名、学分、成绩。合并前后检查行数，并用 `validate` 参数保证关系正确。
2. 计算每名学生的**加权平均分**（按学分加权：Σ(成绩×学分)/Σ学分），按从高到低排名。
3. 做一张宽表：行是学生，列是课程名，值是成绩；没选的课显示为空。
4. 找出：有成绩记录但学生表里没有的学号；以及一门成绩都没有的学生。

# %%
students = pd.DataFrame({"sid": [1, 2, 3, 4, 5],
                         "name": ["王一", "李二", "张三", "赵四", "钱五"],
                         "grade": [10, 10, 11, 11, 12]})
courses = pd.DataFrame({"cid": ["M", "E", "P", "C"],
                        "course": ["数学", "英语", "物理", "化学"],
                        "credit": [4, 3, 3, 2]})
results = pd.DataFrame({"sid": [1, 1, 1, 2, 2, 3, 3, 3, 3, 4, 6, 6],
                        "cid": ["M", "E", "P", "M", "E", "M", "E", "P", "C", "M", "M", "E"],
                        "score": [88, 92, 79, 65, 74, 95, 89, 91, 87, 58, 70, 80]})

# BEGIN SOLUTION
table = (results
         .merge(students, on="sid", how="left", validate="many_to_one")
         .merge(courses, on="cid", how="left", validate="many_to_one"))
assert len(table) == len(results)
table["weighted"] = table["score"] * table["credit"]
gpa = (table.dropna(subset=["name"]).groupby("name")[["weighted", "credit"]].sum()
       .assign(wavg=lambda d: (d["weighted"] / d["credit"]).round(2))
       .sort_values("wavg", ascending=False))
print(gpa["wavg"])
print(table.pivot_table(index="name", columns="course", values="score"))
chk = results.merge(students, on="sid", how="outer", indicator=True)
print("不存在的学号:", chk.loc[chk["_merge"] == "left_only", "sid"].unique())
print("没有成绩的学生:", chk.loc[chk["_merge"] == "right_only", "name"].tolist())
# END SOLUTION

# %% md
### 作业 2：给出租车数据配上天气（50 分）

天气会影响打车需求吗？下面的 `weather` 是为教学**模拟**的纽约 2019 年 3 月每日天气表（降水：英寸，最高气温：华氏度），格式和美国国家海洋和大气管理局（NOAA）的每日气象数据一致。把它和出租车数据合并分析。（选做加分：到 NOAA 官网下载中央公园站 2019 年 3 月的真实数据替换它，看看结论有没有变化。）

1. 把出租车数据按天汇总：行程数、平均车费、平均小费占比；
2. 和 `weather` 按日期合并（注意两边日期列的类型要一致），检查是否每天都匹配上；
3. 把天气分成"下雨（prcp > 0.1）"和"不下雨"，比较两组每天的平均行程数和平均小费占比；
4. 在 Markdown 中写下结论，并说明为什么只凭一个月的数据下结论要谨慎。

# %%
weather = pd.DataFrame({
    "date": pd.date_range("2019-03-01", "2019-03-31"),
    "prcp": [0.0, 0.33, 0.66, 0.0, 0.0, 0.0, 0.0, 0.0, 0.23, 0.72, 0.0, 0.01, 0.0, 0.0, 0.48, 0.0,
             0.0, 0.0, 0.0, 0.0, 0.89, 0.37, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.13],
    "tmax": [44, 41, 38, 33, 31, 37, 33, 40, 45, 47, 45, 46, 51, 60, 70, 42, 42, 43, 50, 51, 52, 45, 44, 54, 49, 43, 52, 58, 60, 59, 57],
})
weather.head()

# %%
# BEGIN SOLUTION
taxis["date"] = taxis["pickup"].dt.normalize()
taxis["tip_pct"] = taxis["tip"] / taxis["fare"].replace(0, np.nan) * 100
daily_taxi = taxis.groupby("date").agg(trips=("fare", "size"), avg_fare=("fare", "mean"), tip_pct=("tip_pct", "mean"))
dw = daily_taxi.merge(weather, left_index=True, right_on="date", how="left", validate="one_to_one", indicator=True)
print(dw["_merge"].value_counts())
dw["rainy"] = np.where(dw["prcp"] > 0.1, "下雨", "不下雨")
print(dw.groupby("rainy")[["trips", "tip_pct", "avg_fare"]].mean().round(2))
# END SOLUTION

# %% md
> 说明：作业 2 的天气数值是模拟的，不是真实观测值。真实数据可以在 NOAA 的 Climate Data Online（https://www.ncei.noaa.gov/cdo-web/）免费下载。

# %% md
---
## 本课小结

- `merge(how=...)`：inner / left / right / outer；键名不同用 `left_on` / `right_on`；多个键传列表。
- 合并三件事：**查行数**、`indicator=True` 看 `_merge`、`validate=` 防止多对多爆炸。
- 真实数据合并：先统一名称（`replace` / 映射表），再核对**单位和口径**。
- `concat` 堆叠多个文件：先放进列表再一次性 `concat`；加一列记录来源。
- `join` = 按索引的 left merge。

**下节课预告**：数据清洗 I——缺失值、重复值、错误值，真实数据的"脏"从哪里来？

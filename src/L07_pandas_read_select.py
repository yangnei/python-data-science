# %% md
# 第 7 课：pandas I——Series、DataFrame、读取与选取数据

**本课目标**：学完这节课，你应该能够

1. 解释 `Series` 和 `DataFrame` 是什么，以及它们和 NumPy 数组、Python 字典的关系；
2. 用 `read_csv`（及其常用参数）、`read_json`、`read_html` 读入各种来源的真实数据；
3. 用 `head` / `info` / `describe` / `value_counts` 快速了解一份新数据；
4. 用 `[]`、`loc`、`iloc`、布尔条件、`query`、`isin`、`between` 选取行和列，设置有意义的索引。

**课堂节奏（约 2 小时）**：对象与读取 35 分钟 → 了解数据 15 分钟 → 选取与筛选 35 分钟（含泰坦尼克号案例）→ 课堂练习 35 分钟

# %%
import numpy as np
import pandas as pd
pd.set_option("display.max_columns", 20)
print("pandas", pd.__version__)

# %% md
## 1. 两个核心对象

- **Series**：带"标签（index）"的一维数组。可以理解为"NumPy 数组 + 字典的键"。
- **DataFrame**：一张表。每一列都是一个 Series，所有列共用同一个行索引（index）。

# %%
s = pd.Series([3.2, 4.8, 2.1], index=["北京", "上海", "广州"], name="GDP增速")
print(s)
print(s["上海"], s.values, s.index.tolist())

df = pd.DataFrame({
    "city": ["Toronto", "Waterloo", "Ottawa", "Montreal"],
    "province": ["ON", "ON", "ON", "QC"],
    "population_k": [2794, 121, 1017, 1762],
    "area_km2": [631, 64, 2790, 365],
})
df

# %% md
## 2. 读入真实数据并"看一眼"

`pd.read_csv` 可以直接读网址。我们使用 Seaborn 公开的示例数据 **tips**（餐厅小费记录，244 行）。

拿到新数据的"三板斧"：

1. `df.head()` / `df.sample()`：看几行长什么样
2. `df.info()`：有多少行、每列什么类型、有没有缺失
3. `df.describe()`：数值列的统计摘要

# %%
URL = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/tips.csv"
tips = pd.read_csv(URL)
tips.head()

# %%
tips.info()

# %%
tips.describe()

# %%
print(tips.shape, tips.columns.tolist())
print(tips["day"].unique())
tips.describe(include="object")

# %% md
### `read_csv` 的常用参数

真实世界的 CSV 很少"刚刚好"。这些参数能解决大部分问题：

| 参数 | 作用 | 例子 |
|---|---|---|
| `sep` | 分隔符 | `sep=";"`（欧洲常见）、`sep="\t"` |
| `usecols` | 只读需要的列 | `usecols=["date", "fare"]` |
| `parse_dates` | 把列解析成日期 | `parse_dates=["pickup"]` |
| `index_col` | 指定索引列 | `index_col="id"` |
| `na_values` | 哪些值当作缺失 | `na_values=["N/A", "-", "?"]` |
| `dtype` | 指定类型 | `dtype={"zip": str}`（邮编前导 0 不丢） |
| `nrows` / `skiprows` | 只读前 n 行 / 跳过某些行 | `nrows=1000` 先试读 |
| `encoding` | 文件编码 | `encoding="gbk"`（中文 Windows 导出的文件） |
| `thousands` | 千分位符号 | `thousands=","` |

**真实例子：纽约出租车行程**。只读需要的列，并把上下车时间解析成日期：

# %%
taxis = pd.read_csv(
    "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/taxis.csv",
    usecols=["pickup", "dropoff", "distance", "fare", "tip", "payment", "pickup_borough"],
    parse_dates=["pickup", "dropoff"],
)
taxis.info()

# %% md
**真实例子：读 JSON**。`pd.read_json` 能直接把"字典列表"格式的 JSON 读成表格——对比上节课手写循环的做法：

# %%
flights = pd.read_json("https://raw.githubusercontent.com/vega/vega-datasets/main/data/flights-2k.json")
flights["date"] = pd.to_datetime(flights["date"], format="%Y/%m/%d %H:%M")
print(flights.dtypes)
flights.head()

# %% md
**真实例子：读网页上的表格**。`pd.read_html` 能把网页里的 `<table>` 直接读成 DataFrame 列表（需要 `lxml`，Colab 已预装）。下面用一个小的 HTML 字符串演示，实际使用时传网址即可。

> 读网页时请遵守网站的使用条款，不要高频抓取。

# %%
from io import StringIO
html = """<table>
<tr><th>Province</th><th>Capital</th><th>Population (2021)</th></tr>
<tr><td>Ontario</td><td>Toronto</td><td>14,223,942</td></tr>
<tr><td>Quebec</td><td>Quebec City</td><td>8,501,833</td></tr>
<tr><td>British Columbia</td><td>Victoria</td><td>5,000,879</td></tr>
</table>"""
provinces = pd.read_html(StringIO(html), thousands=",")[0]
print(provinces.dtypes)
provinces

# %% md
其他常用读取函数：`pd.read_excel`（Excel）、`pd.read_parquet`（大数据常用的列式格式，第 13 课会讲）、`pd.read_sql`（数据库）、`pd.read_clipboard`（直接读你复制的表格，本地 Jupyter 可用）。

# %% md
## 3. 在 DataFrame 中"导航"：选列、选行

| 写法 | 含义 |
|---|---|
| `df["col"]` | 选一列（得到 Series） |
| `df[["a", "b"]]` | 选多列（得到 DataFrame） |
| `df.loc[行标签, 列标签]` | **按标签**选取，切片**包含**终点 |
| `df.iloc[行位置, 列位置]` | **按位置**（整数）选取，切片不含终点 |
| `df[布尔条件]` / `df.loc[布尔条件, 列]` | 按条件筛选行 |
| `df.query("条件字符串")` | 用字符串写条件，更易读 |

# %%
print(tips["total_bill"].head(3))
tips[["total_bill", "tip"]].head(3)

# %%
print(tips.loc[0, "tip"])               # 行标签 0，列 tip
print(tips.iloc[0, 1])                  # 第 0 行，第 1 列
tips.loc[2:4, "total_bill":"sex"]       # 注意：loc 切片包含 4 和 "sex"

# %%
tips.iloc[-3:, :3]                      # 最后 3 行，前 3 列

# %%
# 条件筛选：周末晚餐、账单超过 40 美元
big_weekend = tips[(tips["day"].isin(["Sat", "Sun"])) & (tips["total_bill"] > 40)]
big_weekend

# %%
# 同样的筛选用 query 写
tips.query("day in ['Sat', 'Sun'] and total_bill > 40")[["total_bill", "tip", "size"]]

# %% md
### 设置有意义的索引

默认索引是 0, 1, 2…。如果某一列本身就是唯一标识（比如城市名、学号），可以把它设为索引，方便 `loc` 查找。

# %%
cities = df.set_index("city")
print(cities.loc["Waterloo"])
print(cities.loc[["Toronto", "Ottawa"], "population_k"])
cities.reset_index().head(2)    # 再变回普通列

# %% md
### 真实例子：泰坦尼克号乘客数据

1912 年泰坦尼克号 891 名乘客的记录：是否生还、舱位等级、性别、年龄、同行亲属数、票价、登船港口等。这是数据科学最经典的入门数据集之一。

我们用"选取 + 筛选"回答几个问题：

# %%
titanic = pd.read_csv("https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv")
titanic.head()

# %%
# Q1：整体生还率？女性和男性分别是多少？
print("整体:", titanic["survived"].mean().round(3))
print("女性:", titanic.loc[titanic["sex"] == "female", "survived"].mean().round(3))
print("男性:", titanic.loc[titanic["sex"] == "male", "survived"].mean().round(3))

# %%
# Q2：头等舱的儿童（< 12 岁）有多少人？生还了几个？
kids_first = titanic.query("pclass == 1 and age < 12")
print(len(kids_first), "人，生还", kids_first["survived"].sum(), "人")
kids_first[["sex", "age", "fare", "survived"]]

# %%
# Q3：票价最高的 5 位乘客是谁？他们从哪里登船？
titanic.sort_values("fare", ascending=False).head(5)[["pclass", "sex", "age", "fare", "embark_town", "alive"]]

# %%
# Q4：年龄缺失的乘客多吗？主要在哪个舱位？
missing_age = titanic[titanic["age"].isna()]
print("年龄缺失:", len(missing_age), "人")
print(missing_age["class"].value_counts())

# %% md
**观察**："妇女和儿童优先"在数据里清楚可见；三等舱乘客的年龄缺失最多——这说明**缺失本身也可能带有信息**（三等舱的登记可能更粗糙），第 12 课会继续讨论。

### `between`、`isin`、`str.contains`：常用的筛选辅助

# %%
print(len(titanic[titanic["age"].between(20, 30)]))           # 含两端
print(len(titanic[titanic["embark_town"].isin(["Cherbourg", "Queenstown"])]))
print(len(taxis[taxis["pickup_borough"].str.contains("Man", na=False)]))   # na=False：缺失值当作不匹配

# %% md
---
## 🧪 课堂练习

继续使用 `tips` 数据。

### 练习 1：数据概览

用代码回答（结果存进对应变量）：

1. 一共多少行 `n_rows`、多少列 `n_cols`？
2. 小费 `tip` 的平均值 `tip_mean`（保留 2 位小数）。
3. 吸烟者（`smoker == "Yes"`）的记录有多少条 `n_smoker`？
4. 哪一天的记录最多 `busiest_day`？

# %%
# BEGIN SOLUTION
n_rows, n_cols = tips.shape
tip_mean = round(tips["tip"].mean(), 2)
n_smoker = (tips["smoker"] == "Yes").sum()
busiest_day = tips["day"].value_counts().idxmax()
# END SOLUTION
print(n_rows, n_cols, tip_mean, n_smoker, busiest_day)

# %%
assert (n_rows, n_cols) == (244, 7) and tip_mean == 3.0
assert n_smoker == 93 and busiest_day == "Sat"
print("✅ 练习 1 通过")

# %% md
### 练习 2：选择与筛选

1. 用 `iloc` 取出第 10 到第 14 行（共 5 行）的前 3 列，存为 `block`。
2. 找出**午餐**（`time == "Lunch"`）中，人数 `size` 大于等于 4 的记录，只保留 `total_bill`、`tip`、`size` 三列，存为 `big_lunch`。
3. 用 `query` 找出女性（`sex == "Female"`）且小费超过 5 美元的记录，存为 `generous_f`。

# %%
# BEGIN SOLUTION
block = tips.iloc[10:15, :3]
big_lunch = tips.loc[(tips["time"] == "Lunch") & (tips["size"] >= 4), ["total_bill", "tip", "size"]]
generous_f = tips.query("sex == 'Female' and tip > 5")
# END SOLUTION
print(block.shape, big_lunch.shape, generous_f.shape)

# %%
assert block.shape == (5, 3) and block.index.tolist() == [10, 11, 12, 13, 14]
assert big_lunch.shape == (9, 3) and list(big_lunch.columns) == ["total_bill", "tip", "size"]
assert len(generous_f) == 4
print("✅ 练习 2 通过")

# %% md
### 练习 3：泰坦尼克号小侦探

用 `titanic` 回答（结果存进对应变量）：

1. 从 Cherbourg 登船（`embark_town == "Cherbourg"`）的乘客生还率 `p_cherbourg`（保留 3 位小数）；
2. 独自出行（`alone == True`）的三等舱男性有多少人 `n_alone_3m`；
3. 票价在 50 到 100 之间（含两端）的乘客，按票价从高到低排列，取前 3 名的 `age`、`fare`、`class`，存为 `top_mid_fare`；
4. 用 `iloc` 取出第 100 行（位置）的乘客，存为 Series `p100`，并说说 TA 生还了吗？

# %%
# BEGIN SOLUTION
p_cherbourg = round(titanic.loc[titanic["embark_town"] == "Cherbourg", "survived"].mean(), 3)
n_alone_3m = len(titanic.query("alone and pclass == 3 and sex == 'male'"))
top_mid_fare = (titanic[titanic["fare"].between(50, 100)]
                .sort_values("fare", ascending=False)
                .head(3)[["age", "fare", "class"]])
p100 = titanic.iloc[100]
# END SOLUTION
print(p_cherbourg, n_alone_3m)
print(top_mid_fare)
print(p100[["sex", "age", "class", "alive"]])

# %%
assert p_cherbourg == 0.554 and n_alone_3m == 264
assert len(top_mid_fare) == 3 and top_mid_fare["fare"].iloc[0] <= 100
assert p100["age"] == 28.0
print("✅ 练习 3 通过")

# %% md
### 练习 4：出租车数据

用本课读入的 `taxis`：

1. 曼哈顿（`pickup_borough == "Manhattan"`）上车、用信用卡（`payment == "credit card"`）付款的行程有多少 `n_mc`；
2. 把 `pickup` 设为索引得到 `tx`，再用 `loc` 取出 2019-03-15 这一天的所有行程（提示：日期索引可以直接用 `tx.loc["2019-03-15"]`），存为 `day15`；
3. `day15` 中车费最高的行程距离是多少英里 `far15`？

# %%
# BEGIN SOLUTION
n_mc = len(taxis[(taxis["pickup_borough"] == "Manhattan") & (taxis["payment"] == "credit card")])
tx = taxis.set_index("pickup").sort_index()
day15 = tx.loc["2019-03-15"]
far15 = day15.loc[day15["fare"].idxmax(), "distance"]
# END SOLUTION
print(n_mc, len(day15), far15)

# %%
assert n_mc == ((taxis["pickup_borough"] == "Manhattan") & (taxis["payment"] == "credit card")).sum()
assert day15.index.min().day == 15 and day15.index.max().day == 15
print("✅ 练习 4 通过")

# %% md
---
## 📝 课后作业

### 作业 1：企鹅数据初探（50 分）

读入 Seaborn 的 **penguins** 数据（南极帕尔默群岛 3 种企鹅的测量数据，来自 Palmer LTER 长期生态研究站）：

```python
peng = pd.read_csv("https://raw.githubusercontent.com/mwaskom/seaborn-data/master/penguins.csv")
```

1. 数据有多少行、列？哪些列有缺失值、各缺多少？（提示：`isna().sum()`）
2. 一共有几种企鹅（`species`）、几个岛（`island`）？每种企鹅各有多少只？每个岛上分别有哪些企鹅？
3. 找出体重最重的 5 只企鹅，显示物种、岛屿、性别、体重。
4. 找出 Biscoe 岛上、体重超过 5000 克的雄性企鹅，一共有几只？（先看看 `sex` 列里的值到底是怎么写的！）
5. 把 `species` 设为索引，用 `loc` 取出所有 Chinstrap 企鹅的嘴峰长度（`bill_length_mm`），算平均值。

# %%
# BEGIN SOLUTION
peng = pd.read_csv("https://raw.githubusercontent.com/mwaskom/seaborn-data/master/penguins.csv")
print(peng.shape)
print(peng.isna().sum())
print(peng["species"].nunique(), peng["island"].nunique())
print(peng["species"].value_counts())
for isl in peng["island"].unique():
    print(isl, peng.loc[peng["island"] == isl, "species"].unique())
print(peng.nlargest(5, "body_mass_g")[["species", "island", "sex", "body_mass_g"]])
print(peng["sex"].unique())
print("Biscoe 大块头雄企鹅:", len(peng.query("island == 'Biscoe' and body_mass_g > 5000 and sex == 'MALE'")))
print(peng.set_index("species").loc["Chinstrap", "bill_length_mm"].mean().round(2))
# END SOLUTION

# %% md
### 作业 2：找一份你自己的数据（50 分）

到下面任一网站找一份你感兴趣的 CSV 数据（行数 ≥ 200），在 Colab 中读入，完成：

- 推荐来源：[Our World in Data](https://ourworldindata.org)（每张图下方都有 Download → CSV）、[Kaggle Datasets](https://www.kaggle.com/datasets)、[加拿大开放数据](https://open.canada.ca)、[多伦多开放数据](https://open.toronto.ca)、[国家统计局](https://data.stats.gov.cn)
- 也可以直接用：`https://raw.githubusercontent.com/owid/co2-data/master/owid-co2-data.csv`（各国历年碳排放）

1. 用 Markdown 写清楚：数据来源链接、每行代表什么、你关心的 3 个列是什么意思；
2. 读取时至少用到 `read_csv` 的 2 个参数（如 `usecols`、`parse_dates`、`na_values`）；
3. `info()`、`describe()`，写下你发现的 2 个"可疑"之处（缺失、异常值、类型不对……）；
4. 用 `loc` / `query` 筛选回答 2 个你感兴趣的问题。

# %%
# BEGIN SOLUTION
co2 = pd.read_csv("https://raw.githubusercontent.com/owid/co2-data/master/owid-co2-data.csv",
                  usecols=["country", "year", "iso_code", "population", "co2", "co2_per_capita"])
print(co2.shape)
co2.info()
# 问题 1：2020 年人均碳排放最高的 5 个国家（排除没有 iso_code 的地区汇总行）
print(co2.query("year == 2020 and iso_code.notna()", engine="python")
      .nlargest(5, "co2_per_capita")[["country", "co2_per_capita"]])
# 问题 2：加拿大和中国在 2000 年、2020 年的人均排放
print(co2.query("country in ['Canada', 'China'] and year in [2000, 2020]")[["country", "year", "co2_per_capita"]])
# END SOLUTION

# %% md
---
## 本课小结

- `Series` = 带标签的一维数组；`DataFrame` = 共享行索引的多个 Series。
- 读取：`read_csv`（`usecols`、`parse_dates`、`na_values`、`dtype`、`sep`、`encoding`…）、`read_json`、`read_html`、`read_excel`。
- 新数据三板斧：`head` → `info` → `describe`（再加 `value_counts`）。
- 选取：`[]` 选列；`loc` 按标签（切片含终点）；`iloc` 按位置；布尔条件 / `query` / `isin` / `between` 筛行；`set_index` 让查找更方便。

**下节课预告**：pandas II——修改和新增数据、向量化的速度、日期和字符串处理、分箱。

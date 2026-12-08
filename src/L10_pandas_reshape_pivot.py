# %% md
# 第 10 课：pandas 进阶 II——多级索引、重塑与透视表

**本课目标**：学完这节课，你应该能够

1. 理解多级索引（MultiIndex），会用 `loc`、`xs`、`swaplevel`、`sort_index` 在多级索引中选取数据；
2. 区分"长表"和"宽表"，用 `stack` / `unstack`、`melt` / `pivot` 在两者之间转换；
3. 用 `pivot_table` 做 Excel 式的数据透视表（多个值、多种聚合、合计行）；
4. 用 `crosstab` 做两个类别变量的列联表，并转换为行 / 列百分比；
5. 把分析结果整理成"老板看得懂"的报表。

**课堂节奏（约 2 小时）**：多级索引 20 分钟 → stack / unstack 20 分钟 → pivot_table / crosstab 25 分钟 → melt / pivot 15 分钟 → 课堂练习 40 分钟

# %%
import numpy as np
import pandas as pd
pd.set_option("display.max_columns", 30)
pd.set_option("display.width", 160)
BASE = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/"

flights = pd.read_csv(BASE + "flights.csv")       # 1949–1960 年国际航线每月乘客数（千人）
titanic = pd.read_csv(BASE + "titanic.csv")
taxis = pd.read_csv(BASE + "taxis.csv", parse_dates=["pickup", "dropoff"])
health = pd.read_csv(BASE + "healthexp.csv")
flights.head()

# %% md
## 1. 长表 vs 宽表

同一份数据，两种摆法：

**长表（long / tidy）**：每行一个观测，每列一个变量。`flights` 就是长表：`year | month | passengers`。

- 优点：方便筛选、分组、画图（Seaborn 最喜欢长表）
- 缺点：人眼不好对比

**宽表（wide）**：一个变量的不同取值变成多列，比如行是年份、列是 12 个月。

- 优点：适合人看、做报表
- 缺点：不方便计算和画图

掌握两者之间的转换，是数据整理的核心技能之一。

# %% md
## 2. 多级索引（MultiIndex）

按两列 `groupby`，或者用 `set_index` 设两列为索引，就得到两级行索引。

# %%
fl = flights.set_index(["year", "month"])
print(fl.index.nlevels, fl.index.names)
fl.head(14)

# %%
print(fl.loc[1955].head(3))                  # 第一级：取 1955 年整年
print(fl.loc[(1955, "July"), "passengers"])  # 两级都指定
print(fl.xs("December", level="month").head())   # 只按第二级取：每年 12 月

# %%
# 切片：1950–1952 年的 6–8 月。多级切片要用 pd.IndexSlice，并且索引需要排好序
idx = pd.IndexSlice
fl_sorted = fl.sort_index()
fl_sorted.loc[idx[1950:1952, ["June", "July", "August"]], :]

# %% md
## 3. `unstack` 与 `stack`

- `unstack()`：把**最内层行索引**"翻"成**列** → 变宽
- `stack()`：把**列**"压"回最内层行索引 → 变长
- `unstack("level 名")` 可以指定翻哪一层

# %%
wide = fl["passengers"].unstack("month")
wide.head()

# %% md
⚠️ 月份列是按**字母顺序**排的（April、August……）。用有序的分类类型（ordered categorical）或 `reindex` 固定列顺序：

# %%
months = ["January", "February", "March", "April", "May", "June",
          "July", "August", "September", "October", "November", "December"]
wide = wide[months]
wide["Total"] = wide.sum(axis=1)
wide

# %%
# 宽表很适合做"按行/按列"的计算：每年增长率、每月占全年的比例
print((wide["Total"].pct_change() * 100).round(1).tail(5))
share = wide[months].div(wide["Total"], axis=0).round(3)
share.loc[[1949, 1960], ["January", "July", "November"]]

# %% md
**发现**：乘客量每年增长 10%~30%；7、8 月是旺季，11 月是淡季，而且季节性越来越明显——这就是**时间序列的趋势 + 季节性**。

# %%
long_again = wide[months].stack().rename("passengers").reset_index()
long_again.head()

# %% md
## 4. `pivot_table`：数据透视表

`pivot_table` = `groupby` + `unstack`，一步到位：

```python
pd.pivot_table(df,
               index="行",            # 可以是列表
               columns="列",          # 可以是列表
               values="值",           # 可以是列表
               aggfunc="mean",        # 可以是列表或字典
               fill_value=0,          # 空格子填什么
               margins=True)          # 加"合计"行列
```

**真实例子：泰坦尼克号生还率报表**

# %%
pd.pivot_table(titanic, index="class", columns="sex", values="survived",
               aggfunc="mean", margins=True, margins_name="全体").round(3)

# %%
# 多个值、多种聚合
pd.pivot_table(titanic, index=["class", "sex"], values=["age", "fare"],
               aggfunc={"age": "median", "fare": ["mean", "max"]}).round(1)

# %% md
**真实例子：出租车每周几、每小时的行程数热力表**

# %%
taxis["weekday"] = pd.Categorical(taxis["pickup"].dt.day_name(),
                                  categories=["Monday", "Tuesday", "Wednesday", "Thursday",
                                              "Friday", "Saturday", "Sunday"], ordered=True)
taxis["hour"] = taxis["pickup"].dt.hour
heat = pd.pivot_table(taxis, index="weekday", columns="hour", values="fare",
                      aggfunc="size", fill_value=0, observed=False)
heat

# %%
# 加上颜色，一眼看出忙闲（Styler 是 pandas 内置的表格美化工具）
heat.style.background_gradient(cmap="YlOrRd", axis=None)

# %% md
## 5. `crosstab`：列联表

`pd.crosstab(行, 列)` 专门统计**两个类别变量的组合次数**。`normalize` 参数转换成比例：

- `normalize="index"`：每行加起来是 1（行百分比）
- `normalize="columns"`：每列加起来是 1
- `normalize="all"`：全表加起来是 1

# %%
pd.crosstab(taxis["pickup_borough"], taxis["dropoff_borough"], margins=True)

# %%
pd.crosstab(titanic["class"], titanic["alive"], normalize="index").round(3)

# %%
# 也可以传 values + aggfunc，效果类似 pivot_table
pd.crosstab(taxis["payment"], taxis["color"], values=taxis["tip"], aggfunc="mean").round(2)

# %% md
## 6. `melt` 与 `pivot`：宽 ↔ 长

- `melt`：宽 → 长。`id_vars` 是保持不动的列，其余列"融化"成两列（变量名 + 值）
- `pivot`：长 → 宽（不做聚合，要求行列组合唯一；有重复时用 `pivot_table`）

**真实例子**：很多政府统计表都是宽表（每年一列）。下面模拟一份"加拿大各省人口"宽表（数据来自加拿大统计局人口普查，单位：千人）：

# %%
census = pd.DataFrame({
    "province": ["Ontario", "Quebec", "British Columbia", "Alberta"],
    "2011": [12851, 7903, 4400, 3646],
    "2016": [13448, 8164, 4648, 4067],
    "2021": [14223, 8502, 5001, 4262],
})
census_long = census.melt(id_vars="province", var_name="year", value_name="pop_k")
census_long["year"] = census_long["year"].astype(int)
census_long

# %%
census_long["growth_pct"] = census_long.sort_values("year").groupby("province")["pop_k"].pct_change() * 100
census_long.pivot(index="province", columns="year", values="growth_pct").round(1)

# %% md
**真实例子**：`healthexp` 是长表，转成"国家 × 年份"的宽表来做报表：

# %%
spend_wide = health.pivot(index="Year", columns="Country", values="Spending_USD")
spend_wide.loc[[1970, 1980, 1990, 2000, 2010, 2020]].round(0)

# %% md
**注意**：宽表里出现了 NaN——一些国家某些年份没有数据。长表里这些"缺失"是看不见的（那一行根本不存在），转成宽表后才暴露出来。

# %% md
---
## 🧪 课堂练习

### 练习 1：航班季节性

用 `flights`：

1. 用 `pivot_table` 做出"行是月份（按 1–12 月顺序）、列是年份"的宽表 `month_year`；
2. 计算每个月 12 年的平均乘客数 `month_avg`（Series，按月份顺序），找出平均最多的月份 `peak_month`；
3. 计算 1960 年相对 1949 年每个月的增长倍数 `growth`（Series）。

# %%
# BEGIN SOLUTION
month_year = pd.pivot_table(flights, index="month", columns="year", values="passengers").reindex(months)
month_avg = month_year.mean(axis=1)
peak_month = month_avg.idxmax()
growth = month_year[1960] / month_year[1949]
# END SOLUTION
print(peak_month)
growth.round(2)

# %%
assert list(month_year.index) == months and month_year.shape == (12, 12)
assert peak_month == "July" and np.isclose(growth["January"], 417 / 112)
print("✅ 练习 1 通过")

# %% md
### 练习 2：多级索引选取

用 `fl`（索引为 year、month）：

1. 取出 1958 年 1–3 月的乘客数，存为 Series `q1_1958`；
2. 取出每年 7 月的乘客数，存为 Series `julys`（索引是年份）；
3. 用 `swaplevel` 把索引变成 (month, year) 并排序，存为 `by_month`，取出 `"March"` 的所有年份。

# %%
# BEGIN SOLUTION
q1_1958 = fl.loc[1958].loc[["January", "February", "March"], "passengers"]
julys = fl.xs("July", level="month")["passengers"]
by_month = fl.swaplevel().sort_index()
march = by_month.loc["March"]
# END SOLUTION
print(q1_1958.tolist(), julys.head(3).tolist())
march.head()

# %%
assert q1_1958.tolist() == [340, 318, 362]
assert julys.loc[1960] == 622 and len(julys) == 12
print("✅ 练习 2 通过")

# %% md
### 练习 3：泰坦尼克号报表

做一张透视表 `report`：行是 `class`，列是 `who`（man / woman / child），值是生还率（百分比，保留 1 位小数），带"合计"行列。然后用 `crosstab` 算出每个舱位里 man / woman / child 的人数占比 `composition`（行百分比）。

# %%
# BEGIN SOLUTION
report = (pd.pivot_table(titanic, index="class", columns="who", values="survived",
                         aggfunc="mean", margins=True, margins_name="合计") * 100).round(1)
composition = pd.crosstab(titanic["class"], titanic["who"], normalize="index").round(3)
# END SOLUTION
print(report)
composition

# %%
assert report.loc["合计", "合计"] == round(titanic["survived"].mean() * 100, 1)
assert np.allclose(composition.sum(axis=1), 1, atol=0.01)
print("✅ 练习 3 通过")

# %% md
### 练习 4：宽表变长表

下面是一家公司各区域四个季度的销售额宽表。

1. 用 `melt` 转成长表 `sales_long`，列为 `region`、`quarter`、`sales`；
2. 计算每个季度所有区域的总销售额 `q_total`（Series，索引为 Q1–Q4）；
3. 用 `pivot` 再变回宽表，并新增 `Total` 列，存为 `sales_wide`。

# %%
sales = pd.DataFrame({"region": ["East", "West", "North", "South"],
                      "Q1": [120, 95, 60, 88], "Q2": [130, 101, 72, 91],
                      "Q3": [125, 110, 80, 97], "Q4": [160, 120, 85, 105]})
# BEGIN SOLUTION
sales_long = sales.melt(id_vars="region", var_name="quarter", value_name="sales")
q_total = sales_long.groupby("quarter")["sales"].sum()
sales_wide = sales_long.pivot(index="region", columns="quarter", values="sales")
sales_wide["Total"] = sales_wide.sum(axis=1)
# END SOLUTION
print(q_total)
sales_wide

# %%
assert sales_long.shape == (16, 3) and q_total["Q4"] == 470
assert sales_wide.loc["East", "Total"] == 535
print("✅ 练习 4 通过")

# %% md
---
## 📝 课后作业

### 作业 1：医疗支出与寿命报表（50 分）

用 `health`（长表）：

1. 做一张宽表：行是国家，列是 1970、1980、……、2020 这些年份，值是人均支出；缺失的年份用该国**最接近的前一个年份**补上（提示：先 `pivot` 成年份 × 国家，`ffill()`，再取需要的行并转置）；
2. 做第二张表：行是国家，列是 `spend_2020`、`life_2020`、`spend_growth_x`（2020 年 / 1970 年，加拿大用 1971 年）、`life_gain`（2020 年 − 1970 年寿命）；
3. 用 `.style.background_gradient` 给第二张表上色，导出为 HTML 文件（`to_html`）；
4. 用 3 句话写出你的发现。

# %%
# BEGIN SOLUTION
yw = health.pivot(index="Year", columns="Country", values="Spending_USD").sort_index().ffill()
report1 = yw.loc[range(1970, 2021, 10)].T.round(0)
print(report1)
first = health.sort_values("Year").groupby("Country").first()
last = health.sort_values("Year").groupby("Country").last()
report2 = pd.DataFrame({
    "spend_2020": last["Spending_USD"].round(0),
    "life_2020": last["Life_Expectancy"],
    "spend_growth_x": (last["Spending_USD"] / first["Spending_USD"]).round(1),
    "life_gain": (last["Life_Expectancy"] - first["Life_Expectancy"]).round(1),
})
print(report2)
styled = report2.style.background_gradient(cmap="Blues")
with open("health_report.html", "w") as f:
    f.write(styled.to_html())
# END SOLUTION

# %% md
### 作业 2：出租车运营看板（50 分）

用 `taxis`，为出租车公司运营经理做三张表：

1. **时段 × 区域**：行是上车区（`pickup_borough`），列是时段（建议用 `crosstab`）（用 `cut` 把小时分成 `凌晨 0-6`、`早高峰 6-10`、`白天 10-16`、`晚高峰 16-20`、`夜间 20-24`），值是行程数，带合计；
2. **付款 × 车型**：行是 `payment`，列是 `color`，同时显示平均车费和平均小费（`pivot_table` 的 `values` 传列表）；
3. **区域流向**：`crosstab` 上车区 × 下车区，转成行百分比，找出"跨区行程比例"最高的上车区；
4. 把三张表写进同一个 Excel 文件的三个工作表（提示：`with pd.ExcelWriter("dashboard.xlsx") as w: df.to_excel(w, sheet_name=...)`）。

# %%
# BEGIN SOLUTION
taxis["period"] = pd.cut(taxis["hour"], bins=[0, 6, 10, 16, 20, 24], right=False,
                         labels=["凌晨 0-6", "早高峰 6-10", "白天 10-16", "晚高峰 16-20", "夜间 20-24"])
# 注：pivot_table 的 margins 与分类列一起用时在部分 pandas 版本有 bug，计数用 crosstab 更稳
t1 = pd.crosstab(taxis["pickup_borough"], taxis["period"], margins=True, margins_name="合计")
t2 = pd.pivot_table(taxis, index="payment", columns="color", values=["fare", "tip"], aggfunc="mean").round(2)
flow = pd.crosstab(taxis["pickup_borough"], taxis["dropoff_borough"], normalize="index")
cross_share = 1 - pd.Series({b: flow.loc[b, b] if b in flow.columns else 0 for b in flow.index})
print(t1); print(t2); print(cross_share.sort_values(ascending=False).round(3))
with pd.ExcelWriter("dashboard.xlsx") as w:
    t1.to_excel(w, sheet_name="时段x区域")
    t2.to_excel(w, sheet_name="付款x车型")
    flow.round(3).to_excel(w, sheet_name="区域流向")
# END SOLUTION

# %% md
---
## 本课小结

- 长表适合计算和画图，宽表适合人看；`stack` / `melt` 变长，`unstack` / `pivot` / `pivot_table` 变宽。
- 多级索引：`loc[(a, b)]`、`xs(值, level=)`、`pd.IndexSlice` 切片（先 `sort_index`）、`swaplevel`。
- `pivot_table`：`index`、`columns`、`values`、`aggfunc`、`fill_value`、`margins`；`crosstab` 计数 + `normalize`。
- 月份、星期等要用有序分类或 `reindex` 固定顺序。
- 报表美化：`df.style.background_gradient`；导出 `to_excel` / `to_html`。

**下节课预告**：pandas 进阶 III——`concat`、`merge`、`join`，把多张表拼在一起。

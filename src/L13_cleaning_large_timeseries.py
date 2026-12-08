# %% md
# 第 13 课：数据清洗 II——大数据集与时间序列的缺失填补

**本课目标**：学完这节课，你应该能够

1. 估算一份数据占多少内存，用 `usecols`、`dtype`、`category`、`downcast` 让它变小；
2. 用 `chunksize` 分块读取放不进内存的大文件，并边读边汇总；
3. 用 Parquet 格式存储大数据，理解它为什么比 CSV 更快更小；
4. 发现时间序列中"看不见"的缺失（缺失的日期、"假零"），用 `asfreq` / `reindex` 补齐日期；
5. 根据数据含义选择 `ffill`、`bfill`、`interpolate`，以及 `limit` 参数；
6. 用 `resample` 和 `rolling` 平滑"周报"类数据。

**课堂节奏（约 2 小时）**：大文件 45 分钟 → 时间序列补齐与填充 45 分钟 → 课堂练习 30 分钟

# %%
import time, os
import numpy as np
import pandas as pd
pd.set_option("display.max_columns", 20)
pd.set_option("display.width", 160)

# %% md
## 0. 今天的数据：全球新冠疫情数据（Our World in Data）

OWID 汇总了全球 200 多个国家和地区 2020–2024 年每天的病例、死亡、检测、疫苗接种数据。CSV 文件约 **98 MB、43 万行、67 列**——对笔记本电脑来说已经算"大"了。

数据来源：Our World in Data COVID-19 数据集（2024 年 8 月停止更新），CC BY 4.0 许可。

# %%
URL = "https://raw.githubusercontent.com/owid/covid-19-data/master/public/data/owid-covid-data.csv"
if not os.path.exists("covid.csv"):
    t0 = time.perf_counter()
    import urllib.request
    urllib.request.urlretrieve(URL, "covid.csv")
    print(f"下载用时 {time.perf_counter() - t0:.1f} 秒")
print(f"文件大小: {os.path.getsize('covid.csv') / 1e6:.1f} MB")

# %% md
## 1. 先"偷看"，再全读

不知道文件长什么样时，**不要一上来就读全部**：

# %%
peek = pd.read_csv("covid.csv", nrows=5)
print(len(peek.columns), "列")
print(peek.columns.tolist())

# %% md
## 2. 一次读全部：看看要多少内存

# %%
t0 = time.perf_counter()
full = pd.read_csv("covid.csv")
print(f"读取用时 {time.perf_counter() - t0:.1f} 秒, 形状 {full.shape}")
print(f"内存占用: {full.memory_usage(deep=True).sum() / 1e6:.0f} MB")

# %%
mem = full.memory_usage(deep=True).sort_values(ascending=False) / 1e6
mem.head(8).round(1)

# %% md
文本列（`iso_code`、`continent`、`location`、`date`）占了大量内存：每个字符串都是一个独立的 Python 对象。

## 3. 让数据变小的四招

| 方法 | 做法 | 效果 |
|---|---|---|
| 只读需要的列 | `usecols=[...]` | 最直接 |
| 重复多的文本 → 分类 | `dtype={"location": "category"}` | 往往省 90%+ |
| 数值降精度 | `float64 → float32`，`pd.to_numeric(downcast=...)` | 省一半 |
| 日期解析 | `parse_dates=["date"]` | 字符串 → 8 字节整数 |

# %%
cols = ["iso_code", "continent", "location", "date", "population",
        "new_cases", "new_deaths", "total_vaccinations", "people_fully_vaccinated_per_hundred", "total_tests"]
dtypes = {"iso_code": "category", "continent": "category", "location": "category",
          "new_cases": "float32", "new_deaths": "float32", "total_vaccinations": "float64",
          "people_fully_vaccinated_per_hundred": "float32", "total_tests": "float64", "population": "float64"}

t0 = time.perf_counter()
covid = pd.read_csv("covid.csv", usecols=cols, dtype=dtypes, parse_dates=["date"])
print(f"读取用时 {time.perf_counter() - t0:.1f} 秒")
print(f"内存占用: {covid.memory_usage(deep=True).sum() / 1e6:.1f} MB（原来 {full.memory_usage(deep=True).sum() / 1e6:.0f} MB）")
covid.dtypes

# %%
del full          # 释放大表的内存
import gc; gc.collect();

# %% md
⚠️ `float32` 大约只有 7 位有效数字。像"累计接种剂次"这种可能上亿的数，用 `float32` 会丢失精度，所以我们保留了 `float64`。**降精度之前要想一想数值范围**。

## 4. 分块读取：文件比内存还大怎么办？

`chunksize=n` 让 `read_csv` 返回一个迭代器，每次给你 n 行。思路：**每块先汇总，再把小结果合起来**。

**问题**：每个大洲的累计报告病例和死亡数是多少？

# %%
t0 = time.perf_counter()
partials = []
for i, chunk in enumerate(pd.read_csv("covid.csv", usecols=["continent", "location", "new_cases", "new_deaths"],
                                      chunksize=100_000)):
    chunk = chunk.dropna(subset=["continent"])        # continent 为空的是"世界""欧盟"等汇总行
    partials.append(chunk.groupby("continent")[["new_cases", "new_deaths"]].sum())
print(f"共 {i + 1} 块，用时 {time.perf_counter() - t0:.1f} 秒")

by_continent = pd.concat(partials).groupby(level=0).sum()     # 把各块的小结果再汇总一次
(by_continent / 1e6).round(2).rename(columns={"new_cases": "病例(百万)", "new_deaths": "死亡(百万)"})

# %% md
⚠️ 分块汇总时要小心：`sum`、`count`、`max` 可以"先分后合"，但**平均数不能直接平均**（每块行数不同）。正确做法是分别累加"总和"和"个数"，最后再相除。

## 5. Parquet：大数据的首选格式

| | CSV | Parquet |
|---|---|---|
| 存储方式 | 按行、纯文本 | 按列、二进制、压缩 |
| 类型信息 | 不保存（每次都要重新推断） | 保存（日期、分类都保留） |
| 只读几列 | 也要扫整个文件 | 只读需要的列，非常快 |
| 能用 Excel 打开 | ✅ | ❌ |

# %%
# 公平比较：同样的 10 列内容，分别存成 CSV 和 Parquet
covid.to_csv("covid_10cols.csv", index=False)
covid.to_parquet("covid.parquet", index=False)
print(f"CSV: {os.path.getsize('covid_10cols.csv') / 1e6:.1f} MB  →  Parquet: {os.path.getsize('covid.parquet') / 1e6:.1f} MB")

t0 = time.perf_counter(); a = pd.read_csv("covid_10cols.csv", usecols=["location", "date", "new_cases"]); t1 = time.perf_counter()
b = pd.read_parquet("covid.parquet", columns=["location", "date", "new_cases"]); t2 = time.perf_counter()
print(f"读 3 列：CSV {t1 - t0:.2f} 秒，Parquet {t2 - t1:.2f} 秒")
print(b.dtypes)        # 日期和分类类型都保留了

# %% md
## 6. 时间序列中"看不见的缺失"

时间序列的缺失有两种：

1. **值是 NaN**：这一天有记录，但某个指标没有数据——`isna()` 能看到；
2. **整行不存在**：这一天根本没有记录——`isna()` **看不到**！

还有一种更隐蔽的："**假零**"——值是 0，但其实是"没报告"。

**真实例子：加拿大的每日新增病例**

# %%
ca = covid[covid["location"] == "Canada"].set_index("date").sort_index()
ca["new_cases"].loc["2021-03-01":"2021-03-21"]

# %% md
看到了吗？2021 年起加拿大是**每周日报告一次**本周的病例，其他天都是 0。如果直接画"每日病例"会得到一条锯齿线，计算"日平均"也会被误导。

正确做法：按周汇总（`resample("W")`），或者用 7 日滚动平均（`rolling(7)`）。

# %%
weekly = ca["new_cases"].resample("W").sum()
rolling7 = ca["new_cases"].rolling(7).mean()
pd.DataFrame({"原始": ca["new_cases"], "7日平均": rolling7.round(0)}).loc["2021-03-01":"2021-03-21"].T

# %% md
### 发现缺失的日期：`asfreq` / `reindex`

# %%
vax = ca["total_vaccinations"].dropna()
print("有接种数据的天数:", len(vax), " 从", vax.index.min().date(), "到", vax.index.max().date())
full_range = pd.date_range(vax.index.min(), vax.index.max(), freq="D")
print("这期间的总天数:", len(full_range), " 缺失天数:", len(full_range) - len(vax))

vax_daily = vax.reindex(full_range)       # 补齐日期，缺的天变成 NaN
gaps = vax_daily.isna().astype(int).groupby(vax_daily.notna().cumsum()).sum()
print("最长连续缺失:", gaps.max(), "天")

# %% md
## 7. 填补：`ffill`、`bfill`、`interpolate`

| 方法 | 含义 | 适合 |
|---|---|---|
| `ffill()` | 用**前一个**已知值填 | 状态类数据（价格、库存、累计值"至少是这么多"） |
| `bfill()` | 用**后一个**已知值填 | 开头的缺失；"截至某日"才报告的数据 |
| `interpolate()` | 在前后两个值之间**连线** | 连续变化的量（温度、累计接种数） |
| `interpolate(method="time")` | 按时间间隔加权插值 | 日期不等距时 |
| `limit=n` | 最多连续填 n 个 | 防止长时间缺失被"编造" |

**小例子：传感器温度**

# %%
idx = pd.date_range("2025-01-01 00:00", periods=10, freq="h")
temp = pd.Series([2.0, 2.5, np.nan, np.nan, 4.0, np.nan, np.nan, np.nan, np.nan, 1.0], index=idx)
pd.DataFrame({
    "原始": temp,
    "ffill": temp.ffill(),
    "bfill": temp.bfill(),
    "interpolate": temp.interpolate(),
    "interpolate(limit=2)": temp.interpolate(limit=2),
}).round(2)

# %% md
**真实例子：加拿大累计接种数**

累计接种数只会增加，所以：

- `ffill` = "至少已经打了这么多"（保守估计，会出现平台）
- `interpolate` = "假设缺失期间匀速增长"（更平滑，更接近真实）

# %%
compare = pd.DataFrame({
    "原始": vax_daily,
    "ffill": vax_daily.ffill(),
    "interpolate": vax_daily.interpolate(method="time"),
})
first_gap = vax_daily[vax_daily.isna()].index[0]
compare.loc[first_gap - pd.Timedelta(days=2): first_gap + pd.Timedelta(days=4)].round(0)

# %% md
### 按组填补：每个国家分别填

对多个国家的长表做 `ffill`，**必须先按国家分组**，否则会把上一个国家的最后一个值"填"到下一个国家开头！

# %%
g7 = ["Canada", "France", "Germany", "Italy", "Japan", "United Kingdom", "United States"]
sub = covid[covid["location"].isin(g7)].sort_values(["location", "date"]).copy()
sub["location"] = sub["location"].cat.remove_unused_categories()

wrong = sub["people_fully_vaccinated_per_hundred"].ffill()                                 # ❌ 跨国家填充
right = sub.groupby("location", observed=True)["people_fully_vaccinated_per_hundred"].ffill()   # ✅
first_rows = sub.groupby("location", observed=True).head(1).index
pd.DataFrame({"location": sub.loc[first_rows, "location"], "错误": wrong[first_rows], "正确": right[first_rows]})

# %%
sub["fully_vax_pct"] = right
snapshot = sub[sub["date"] == "2021-12-31"].set_index("location")["fully_vax_pct"]
snapshot.sort_values(ascending=False).round(1)

# %% md
## 8. 增加和删除数据的小技巧

# %%
ca_small = ca[["new_cases", "new_deaths"]].loc["2022-01-02":"2022-01-30"].copy()
ca_small.insert(0, "week", ca_small.index.isocalendar().week.values)     # 在指定位置插入列
ca_small = ca_small[ca_small["new_cases"] > 0]                           # 删除"假零"行
ca_small["cfr_pct"] = (ca_small["new_deaths"] / ca_small["new_cases"] * 100).round(2)
ca_small

# %% md
---
## 🧪 课堂练习

### 练习 1：省内存

只读 `location`、`date`、`new_cases`、`new_deaths`、`population` 五列，把 `location` 设为 `category`，数值列设为 `float32`，日期解析为日期类型，存为 `small`。它的内存应该小于 15 MB。

# %%
# BEGIN SOLUTION
small = pd.read_csv("covid.csv", usecols=["location", "date", "new_cases", "new_deaths", "population"],
                    dtype={"location": "category", "new_cases": "float32", "new_deaths": "float32",
                           "population": "float32"},
                    parse_dates=["date"])
# END SOLUTION
mb = small.memory_usage(deep=True).sum() / 1e6
print(f"{mb:.1f} MB")

# %%
assert small.shape[1] == 5 and str(small["location"].dtype) == "category" and mb < 15
assert pd.api.types.is_datetime64_any_dtype(small["date"])
print("✅ 练习 1 通过")

# %% md
### 练习 2：分块计算平均值

用 `chunksize=50_000` 分块读取 `covid.csv`（只读 `location` 和 `new_cases`），计算**日本**（`Japan`）所有记录的 `new_cases` 平均值 `japan_mean`（忽略缺失值）。要求：不能把所有块拼起来再算，必须分块累加"总和"和"个数"。和直接计算的结果对比。

# %%
# BEGIN SOLUTION
total, count = 0.0, 0
for chunk in pd.read_csv("covid.csv", usecols=["location", "new_cases"], chunksize=50_000):
    s = chunk.loc[chunk["location"] == "Japan", "new_cases"].dropna()
    total += s.sum()
    count += len(s)
japan_mean = total / count
# END SOLUTION
direct = covid.loc[covid["location"] == "Japan", "new_cases"].mean()
print(round(japan_mean, 2), round(float(direct), 2))
assert np.isclose(japan_mean, direct, rtol=1e-4)
print("✅ 练习 2 通过")

# %% md
### 练习 3：西雅图天气的缺失补齐

下面我们从真实的西雅图天气数据里**随机删掉**了 60 天（模拟气象站故障），存为 `broken`。

1. 用 `asfreq("D")` 把日期补全，存为 `restored`；
2. 对 `temp_max` 分别用 `ffill` 和 `interpolate` 填补，计算两种方法相对于真实值（`truth`）的平均绝对误差 `mae_ffill`、`mae_interp`（只在被删掉的那些天上算）；
3. 哪种方法更好？为什么？

# %%
weather = pd.read_csv("https://raw.githubusercontent.com/vega/vega-datasets/main/data/seattle-weather.csv",
                      parse_dates=["date"]).set_index("date")
truth = weather["temp_max"]
rng = np.random.default_rng(1)
drop_days = rng.choice(truth.index[1:-1], size=60, replace=False)
broken = weather.drop(index=drop_days)
print(len(weather), "→", len(broken))
# BEGIN SOLUTION
restored = broken.asfreq("D")
f1 = restored["temp_max"].ffill()
f2 = restored["temp_max"].interpolate()
mae_ffill = (f1[drop_days] - truth[drop_days]).abs().mean()
mae_interp = (f2[drop_days] - truth[drop_days]).abs().mean()
# END SOLUTION
print(f"ffill 误差 {mae_ffill:.2f}°C，interpolate 误差 {mae_interp:.2f}°C")

# %%
assert len(restored) == len(weather) and restored["temp_max"].isna().sum() == 60
assert mae_interp < mae_ffill
print("✅ 练习 3 通过")

# %% md
---
## 📝 课后作业

### 作业 1：G7 疫情对比（60 分）

用 `covid`（或你在练习 1 中生成的精简版），只看 G7 国家：

1. 把每周报告一次的病例问题处理好：计算每个国家**每周**新增病例（`resample("W")`，注意要按国家分组），再换算成**每百万人口**；
2. 对 `people_fully_vaccinated_per_hundred` 按国家 `ffill`（限制最多连续填 14 天），得到每个国家每月最后一天的完全接种率宽表（行：月份，列：国家）；
3. 每个国家完全接种率**第一次超过 50%** 的日期；
4. 把清洗后的 G7 数据保存为 Parquet，和 CSV 比较文件大小和读取速度；
5. 用 3–4 句话总结，并说明你做的每个清洗决定（为什么按周、为什么 limit=14）。

# %%
# BEGIN SOLUTION
g = covid[covid["location"].isin(g7)].copy()
g["location"] = g["location"].cat.remove_unused_categories()
weekly = (g.set_index("date").groupby("location", observed=True)
           .resample("W")[["new_cases"]].sum().reset_index())
pop = g.groupby("location", observed=True)["population"].first()
weekly["cases_per_million"] = weekly["new_cases"] / weekly["location"].map(pop).astype(float) * 1e6
print(weekly.groupby("location", observed=True)["cases_per_million"].max().round(0))

g = g.sort_values(["location", "date"])
g["vax"] = g.groupby("location", observed=True)["people_fully_vaccinated_per_hundred"].ffill(limit=14)
monthly = g.set_index("date").groupby("location", observed=True)["vax"].resample("ME").last().unstack("location")
print(monthly.loc["2021-03":"2021-12"].round(1))
first50 = g[g["vax"] > 50].groupby("location", observed=True)["date"].min()
print(first50)
g.to_parquet("g7.parquet", index=False); g.to_csv("g7.csv", index=False)
print(os.path.getsize("g7.csv") / 1e6, os.path.getsize("g7.parquet") / 1e6)
# END SOLUTION

# %% md
### 作业 2：股价数据的缺口（40 分）

股票只在交易日有价格，周末和节假日没有数据。用 Vega 数据集里的真实股价（2000–2010 年 MSFT、AMZN、IBM、GOOG、AAPL 的**月度**收盘价）：

```python
stocks = pd.read_csv("https://raw.githubusercontent.com/vega/vega-datasets/main/data/stocks.csv", parse_dates=["date"])
```

1. 转成宽表（行：日期，列：股票代码），哪些股票在哪些月份没有数据？为什么？（提示：GOOG 2004 年才上市）
2. 把月度数据 `resample("D")` 成日度，比较 `ffill` 和 `interpolate` 两种填法。哪一种更符合"股价"的含义？
3. 计算每支股票的月收益率（`pct_change`），注意：上市前的缺失**不应该**被填补，为什么？

# %%
# BEGIN SOLUTION
stocks = pd.read_csv("https://raw.githubusercontent.com/vega/vega-datasets/main/data/stocks.csv", parse_dates=["date"])
wide = stocks.pivot(index="date", columns="symbol", values="price")
print(wide.isna().sum())
print(wide["GOOG"].first_valid_index())
daily = wide.resample("D").asfreq()
print(daily.ffill().loc["2005-01-01":"2005-01-05"])
print(daily.interpolate().loc["2005-01-01":"2005-01-05"].round(2))
rets = wide.pct_change(fill_method=None)
print(rets.describe().round(3))
# END SOLUTION

# %% md
---
## 本课小结

- 大文件：先 `nrows` 偷看 → `usecols` + `dtype`（`category`、`float32`）+ `parse_dates`；用 `memory_usage(deep=True)` 检查。
- 更大的文件：`chunksize` 分块，先分后合（平均数要分别累加总和与个数）。
- 存储：Parquet 更小、更快、保留类型。
- 时间序列：`reindex` / `asfreq` 让"看不见的缺失"现形；当心"假零"（周报数据），用 `resample` / `rolling` 处理。
- 填补：`ffill`（状态）、`bfill`、`interpolate`（连续量），用 `limit` 防止编造；多个对象要 `groupby` 后再填。

**下节课预告**：Matplotlib——把数字变成图。

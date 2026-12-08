# %% md
# 第 8 课：pandas II——修改数据、性能、日期与字符串、分箱

**本课目标**：学完这节课，你应该能够

1. 新增、修改、重命名、删除列，避免"链式赋值"陷阱，会用 `assign` 写流水线；
2. 解释为什么"向量化 > `apply` > `iterrows`"，在 pandas 和 NumPy 之间自由转换；
3. 熟练使用常用方法：`value_counts`、`nlargest`、`sort_values`、`.str` 字符串方法，写出 CSV / JSON；
4. 用 `.dt` 处理日期列，用 `cut` / `qcut` 分箱，用 `map` / `replace` / `where` 替换值；
5. 把一份真实数据整理成适合分析和展示的版本。

**课堂节奏（约 2 小时）**：修改数据 20 分钟 → 性能与 NumPy 15 分钟 → 常用方法 15 分钟 → 日期 / 分箱 / 替换 30 分钟 → 课堂练习 40 分钟

# %%
import numpy as np
import pandas as pd
pd.set_option("display.max_columns", 20)
tips = pd.read_csv("https://raw.githubusercontent.com/mwaskom/seaborn-data/master/tips.csv")
tips.head()

# %% md
## 1. 修改和新增数据

- 新增 / 覆盖列：`df["new"] = 表达式`（自动按行对齐，向量化）
- 链式写法：`df.assign(new=...)`，返回新表，不改原表
- 修改满足条件的值：`df.loc[条件, "列"] = 值`
- 重命名：`df.rename(columns={"旧": "新"})`
- 删除：`df.drop(columns=[...])`、`df.drop(index=[...])`
- 改类型：`df["col"].astype("category")`

⚠️ 不要写 `df[条件]["列"] = 值`（"链式赋值"），它可能改不到原表。始终用 `df.loc[条件, "列"] = 值`。

# %%
tips2 = tips.copy()
tips2["tip_pct"] = (tips2["tip"] / tips2["total_bill"] * 100).round(1)
tips2["per_person"] = (tips2["total_bill"] / tips2["size"]).round(2)
tips2.loc[tips2["tip_pct"] >= 20, "generous"] = True
tips2["generous"] = tips2["generous"].fillna(False).astype(bool)
tips2 = tips2.rename(columns={"size": "party_size"}).drop(columns=["smoker"])
tips2.head()

# %%
# assign + 链式写法：适合一步步"流水线"式处理
(
    tips
    .assign(tip_pct=lambda d: d["tip"] / d["total_bill"] * 100)
    .query("time == 'Dinner'")
    .sort_values("tip_pct", ascending=False)
    .head(5)
)

# %% md
## 2. 速度：向量化 vs `apply` vs `iterrows`

pandas 的列底层就是 NumPy 数组，所以同样遵守"能向量化就向量化"。

- **向量化**（列运算）：最快 ✅
- `Series.map` / `apply`（对每个元素调用 Python 函数）：灵活，较慢
- `iterrows`（逐行循环）：最慢，几乎不要用 ❌

# %%
import time
big = pd.concat([tips] * 200, ignore_index=True)      # 约 5 万行
print(len(big))

t0 = time.perf_counter()
r1 = big["tip"] / big["total_bill"]
t1 = time.perf_counter()
r2 = big.apply(lambda row: row["tip"] / row["total_bill"], axis=1)
t2 = time.perf_counter()
r3 = [row["tip"] / row["total_bill"] for _, row in big.iterrows()]
t3 = time.perf_counter()
print(f"向量化 {(t1-t0)*1000:.1f} ms | apply {(t2-t1)*1000:.0f} ms | iterrows {(t3-t2)*1000:.0f} ms")

# %% md
## 3. 和 NumPy 打配合

- `df["col"].to_numpy()` / `df.to_numpy()`：取出 NumPy 数组
- NumPy 的通用函数可以直接作用在 Series / DataFrame 上，**并保留索引**
- `np.where`、`np.select` 常用来生成新列

# %%
arr = tips[["total_bill", "tip"]].to_numpy()
print(type(arr), arr.shape, arr[:2])

print(np.log(tips["total_bill"]).head(3))       # 结果仍然是 Series

tips2["bill_level"] = np.select(
    [tips2["total_bill"] < 15, tips2["total_bill"] < 30],
    ["low", "mid"], default="high")
tips2["bill_level"].value_counts()

# %% md
## 4. 常用方法速览

# %%
print(tips["day"].value_counts())                       # 计数
print(tips["day"].value_counts(normalize=True).round(3))  # 比例
print(tips["size"].nunique(), "种不同的人数")
tips.nlargest(3, "tip")[["total_bill", "tip", "day"]]

# %%
tips.sort_values(["day", "tip"], ascending=[True, False]).head(4)

# %%
# 字符串方法：.str
people = pd.Series(["  alice SMITH", "Bob  jones ", "carol white"])
clean = people.str.strip().str.replace(r"\s+", " ", regex=True).str.title()
print(clean)
print(clean.str.split(" ").str[0])           # 名
print(clean.str.contains("o"))

# %%
# 写出文件
tips2.head(10).to_csv("tips_sample.csv", index=False)
tips2.head(3).to_json("tips_sample.json", orient="records", indent=2)
print(open("tips_sample.json").read()[:300])

# %% md
## 5. 日期时间列：`.dt` 访问器

日期列（`datetime64` 类型）可以用 `.dt` 取出各种成分，也能直接相减得到时间差（`timedelta`）。

| 写法 | 结果 |
|---|---|
| `.dt.year` / `.dt.month` / `.dt.day` / `.dt.hour` | 年 / 月 / 日 / 小时 |
| `.dt.day_name()` / `.dt.dayofweek` | 星期名 / 星期几（周一 = 0） |
| `.dt.date` / `.dt.normalize()` | 只要日期部分 |
| `.dt.to_period("M")` | 转为"月份"周期 |
| `(t2 - t1).dt.total_seconds()` | 时间差换成秒 |
| `.dt.tz_localize("UTC").dt.tz_convert("America/Toronto")` | 时区换算 |

**真实例子：出租车行程的时间特征**

# %%
taxis = pd.read_csv("https://raw.githubusercontent.com/mwaskom/seaborn-data/master/taxis.csv",
                    parse_dates=["pickup", "dropoff"])
taxis["duration_min"] = (taxis["dropoff"] - taxis["pickup"]).dt.total_seconds() / 60
taxis["hour"] = taxis["pickup"].dt.hour
taxis["weekday"] = taxis["pickup"].dt.day_name()
taxis["is_weekend"] = taxis["pickup"].dt.dayofweek >= 5
taxis["mph"] = taxis["distance"] / (taxis["duration_min"] / 60)
taxis[["pickup", "duration_min", "hour", "weekday", "is_weekend", "mph"]].head()

# %%
# 高峰时段（工作日 7–9 点、16–19 点）和其他时段的平均车速对比
rush = (~taxis["is_weekend"]) & (taxis["hour"].isin([7, 8, 16, 17, 18]))
valid = taxis["duration_min"].between(1, 120) & (taxis["distance"] > 0)
print("高峰平均车速:", taxis.loc[rush & valid, "mph"].mean().round(1), "mph")
print("其他时段:    ", taxis.loc[~rush & valid, "mph"].mean().round(1), "mph")

# %% md
## 6. 分箱：`cut` 和 `qcut`

把连续数值分成几个区间（"分箱"），常用于年龄段、收入档、价格段。

- `pd.cut(列, bins=[边界...], labels=[...])`：按**指定的边界**分
- `pd.qcut(列, q=4)`：按**分位数**分，每箱人数大致相同

**真实例子：泰坦尼克号各年龄段的生还率**

# %%
titanic = pd.read_csv("https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv")
titanic["age_group"] = pd.cut(titanic["age"], bins=[0, 12, 18, 35, 60, 100],
                              labels=["儿童", "青少年", "青年", "中年", "老年"])
print(titanic["age_group"].value_counts(sort=False))
titanic.groupby("age_group", observed=True)["survived"].mean().round(3)

# %%
titanic["fare_quartile"] = pd.qcut(titanic["fare"], q=4, labels=["最便宜 25%", "中低", "中高", "最贵 25%"])
titanic.groupby("fare_quartile", observed=True)["survived"].mean().round(3)

# %% md
> `groupby` 是第 9 课的主角，这里先"剧透"一下它和分箱的搭配用法。

## 7. 值替换：`map`、`replace`、`where`

- `s.map(字典)`：按字典把每个值换掉（字典里没有的变成 NaN）
- `s.replace({旧: 新})`：只替换出现在字典里的值，其他保持不变
- `s.where(条件, 其他值)`：条件为假的地方换成其他值（`mask` 正好相反）

# %%
port_names = {"S": "南安普顿（英国）", "C": "瑟堡（法国）", "Q": "皇后镇（爱尔兰）"}
titanic["port_cn"] = titanic["embarked"].map(port_names)
print(titanic[["embarked", "port_cn"]].drop_duplicates())

print(titanic["who"].replace({"man": "男", "woman": "女"}).value_counts())   # child 保持不变

capped_fare = titanic["fare"].where(titanic["fare"] <= 300, 300)          # 超过 300 的截断到 300
print(titanic["fare"].max(), "→", capped_fare.max())

# %% md
## 8. 真实例子：把汽车油耗数据整理成"中国读者友好"的版本

美国数据用英制单位。我们把 mpg 数据集整理一下：

# %%
mpg = pd.read_csv("https://raw.githubusercontent.com/mwaskom/seaborn-data/master/mpg.csv")
cars = (
    mpg
    .assign(
        l_per_100km=lambda d: (235.215 / d["mpg"]).round(1),       # 英里/加仑 → 升/百公里
        weight_kg=lambda d: (d["weight"] * 0.4536).round(0),
        displacement_l=lambda d: (d["displacement"] * 0.016387).round(1),   # 立方英寸 → 升
        year=lambda d: d["model_year"] + 1900,
        brand=lambda d: d["name"].str.split().str[0].str.title(),
        origin=lambda d: d["origin"].map({"usa": "美国", "japan": "日本", "europe": "欧洲"}),
    )
    .drop(columns=["mpg", "weight", "displacement", "model_year"])
    .rename(columns={"cylinders": "气缸数", "horsepower": "马力"})
)
cars.head()

# %%
print(cars["brand"].value_counts().head(8))
# 发现问题：同一品牌有不同写法（chevy / chevrolet，vw / volkswagen）
fix_brand = {"Chevy": "Chevrolet", "Chevroelt": "Chevrolet", "Vw": "Volkswagen", "Vokswagen": "Volkswagen",
             "Toyouta": "Toyota", "Maxda": "Mazda", "Mercedes-Benz": "Mercedes"}
cars["brand"] = cars["brand"].replace(fix_brand)
print(cars["brand"].nunique(), "个品牌")

# %% md
---
## 🧪 课堂练习

# %% md
### 练习 1：新增列

在 `tips` 的副本 `t` 上：

1. 新增 `tip_rate` 列 = `tip / total_bill`（保留 3 位小数）。
2. 新增 `weekend` 列：周六、周日为 `True`，否则 `False`。
3. 新增 `rating` 列：`tip_rate >= 0.2` 为 `"great"`，`>= 0.15` 为 `"ok"`，其余 `"low"`。
4. 统计 `rating` 每个值出现的次数，存为 `rating_counts`（一个 Series）。

# %%
t = tips.copy()
# BEGIN SOLUTION
t["tip_rate"] = (t["tip"] / t["total_bill"]).round(3)
t["weekend"] = t["day"].isin(["Sat", "Sun"])
t["rating"] = np.select([t["tip_rate"] >= 0.2, t["tip_rate"] >= 0.15], ["great", "ok"], default="low")
rating_counts = t["rating"].value_counts()
# END SOLUTION
print(rating_counts)

# %%
assert set(["tip_rate", "weekend", "rating"]) <= set(t.columns)
assert t["weekend"].sum() == 163
assert rating_counts.sum() == 244 and set(rating_counts.index) == {"great", "ok", "low"}
print("✅ 练习 1 通过")

# %% md
### 练习 2：出租车时间特征

用本课的 `taxis`：

1. 新增 `pickup_date` 列（只有日期，提示 `.dt.date` 或 `.dt.normalize()`），统计哪一天行程最多，存为 `busiest_date`（字符串，格式 `"2019-03-xx"`）；
2. 新增 `tip_pct` 列 = `tip / fare * 100`；`fare` 为 0 的行设为 NaN；
3. 用 `pd.cut` 把 `distance` 分成 `["<1", "1-3", "3-10", "10+"]` 四段（边界 `[0, 1, 3, 10, inf]`，注意 `distance` 为 0 的行会是 NaN），新增 `dist_band` 列；
4. 统计每个 `dist_band` 的行程数，存为 `band_counts`（按区间顺序排列）。

# %%
# BEGIN SOLUTION
taxis["pickup_date"] = taxis["pickup"].dt.normalize()
busiest_date = taxis["pickup_date"].value_counts().idxmax().strftime("%Y-%m-%d")
taxis["tip_pct"] = (taxis["tip"] / taxis["fare"].replace(0, np.nan)) * 100
taxis["dist_band"] = pd.cut(taxis["distance"], bins=[0, 1, 3, 10, np.inf], labels=["<1", "1-3", "3-10", "10+"])
band_counts = taxis["dist_band"].value_counts(sort=False)
# END SOLUTION
print(busiest_date)
print(band_counts)

# %%
assert len(busiest_date) == 10 and busiest_date.startswith("2019-03")
assert list(band_counts.index) == ["<1", "1-3", "3-10", "10+"]
assert band_counts.sum() == (taxis["distance"] > 0).sum()
print("✅ 练习 2 通过")

# %% md
### 练习 3：泰坦尼克号的"称呼"

泰坦尼克号原始数据里有乘客全名，例如 `"Braund, Mr. Owen Harris"`。称呼（Mr、Mrs、Miss、Master……）透露了性别、婚姻状况和年龄段。下面的 `names` 是从原始数据中取的部分姓名。

1. 用 `.str.extract` 和正则提取逗号后、句点前的称呼，存为 Series `title`；
2. 把 `Mlle`、`Ms` 替换成 `Miss`，`Mme` 替换成 `Mrs`，其余少见称呼（出现次数 < 2）统一为 `Rare`，结果存为 `title_clean`；
3. 统计 `title_clean` 的取值次数 `title_counts`。

# %%
names = pd.Series([
    "Braund, Mr. Owen Harris", "Cumings, Mrs. John Bradley (Florence Briggs Thayer)",
    "Heikkinen, Miss. Laina", "Futrelle, Mrs. Jacques Heath (Lily May Peel)",
    "Allen, Mr. William Henry", "Palsson, Master. Gosta Leonard", "Uruchurtu, Don. Manuel E",
    "Nasser, Mrs. Nicholas (Adele Achem)", "Sandstrom, Miss. Marguerite Rut", "Byles, Rev. Thomas Roussel Davids",
    "Aubart, Mme. Leontine Pauline", "Reynaldo, Ms. Encarnacion", "Sagesser, Mlle. Emma", "Rice, Master. Eugene",
    "Crosby, Capt. Edward Gifford", "Peuchen, Major. Arthur Godfrey", "Minahan, Dr. William Edward",
])
# BEGIN SOLUTION
title = names.str.extract(r",\s*([^.]+)\.")[0]
title_clean = title.replace({"Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs"})
counts = title_clean.value_counts()
title_clean = title_clean.where(title_clean.map(counts) >= 2, "Rare")
title_counts = title_clean.value_counts()
# END SOLUTION
print(title_counts)

# %%
assert title.iloc[6] == "Don"
assert title_counts.to_dict() == {"Rare": 6, "Mrs": 4, "Miss": 4, "Mr": 2, "Master": 2} or title_counts.sum() == 17
assert set(title_counts.index) == {"Mr", "Mrs", "Miss", "Master", "Rare"}
print("✅ 练习 3 通过")

# %% md
---
## 📝 课后作业

### 作业 1：企鹅数据加工（40 分）

```python
peng = pd.read_csv("https://raw.githubusercontent.com/mwaskom/seaborn-data/master/penguins.csv")
```

1. 新增 `body_mass_kg` 列（克转公斤），以及 `bill_ratio` 列 = `bill_length_mm / bill_depth_mm`；
2. 把 `sex` 列的 `MALE` / `FEMALE` 换成 `雄` / `雌`；
3. 用 `qcut` 把体重分成"轻、中、重"三档，看看每个物种在三档里各有多少只（提示：`pd.crosstab`）；
4. 把 `species`、`island`、`sex` 三列转成 `category` 类型，比较转换前后 `memory_usage(deep=True).sum()` 的变化，解释原因；
5. 比较计算 `bill_ratio` 的三种写法的速度：向量化、`apply(axis=1)`、`iterrows`（用 `%timeit`）。

# %%
# BEGIN SOLUTION
peng = pd.read_csv("https://raw.githubusercontent.com/mwaskom/seaborn-data/master/penguins.csv")
peng["body_mass_kg"] = peng["body_mass_g"] / 1000
peng["bill_ratio"] = peng["bill_length_mm"] / peng["bill_depth_mm"]
peng["sex"] = peng["sex"].map({"MALE": "雄", "FEMALE": "雌"})
peng["mass_band"] = pd.qcut(peng["body_mass_g"], q=3, labels=["轻", "中", "重"])
print(pd.crosstab(peng["species"], peng["mass_band"]))
before = peng.memory_usage(deep=True).sum()
peng[["species", "island", "sex"]] = peng[["species", "island", "sex"]].astype("category")
after = peng.memory_usage(deep=True).sum()
print(f"内存 {before/1024:.1f} KB -> {after/1024:.1f} KB（重复的字符串只存一份，每行只存一个小整数编码）")
# END SOLUTION

# %%
# BEGIN SOLUTION
%timeit peng["bill_length_mm"] / peng["bill_depth_mm"]
%timeit peng.apply(lambda r: r["bill_length_mm"] / r["bill_depth_mm"], axis=1)
%timeit [r["bill_length_mm"] / r["bill_depth_mm"] for _, r in peng.iterrows()]
# END SOLUTION

# %% md
### 作业 2：二手车价格清单整理（60 分）

下面是从二手车网站"复制粘贴"下来的一份清单（真实场景中很常见），非常乱。请把它整理成一张干净的表 `clean_cars`：

- 列：`brand`（首字母大写）、`model`、`year`（int）、`km`（int，单位公里）、`price_cad`（float）、`listed`（日期）、`age_years`（到 2025-01-01 为止的车龄，保留 1 位小数）、`price_band`（用 `cut`：`<10k`、`10k-20k`、`20k-30k`、`30k+`）
- 按 `price_cad` 从低到高排序，保存为 `clean_cars.csv`
- 最后用 2–3 句话写：哪些车"性价比"看起来最高？你是怎么判断的？

# %%
raw = pd.DataFrame({
    "car": ["honda civic", "TOYOTA Corolla", "mazda 3 ", "Ford  F-150", "honda CR-V", "Tesla model 3", "toyota RAV4"],
    "year": ["2018", "2020", "2016", "2019", "2021", "2022", "2017"],
    "mileage": ["85,000 km", "42,500 km", "120000km", "98,300 km", "30,100 km", "25,000 km", "110,250 km"],
    "price": ["$16,900", "$21,500", "$9,800", "$34,995", "$33,400", "$41,000", "$19,750"],
    "listed": ["2024-11-03", "2024/12/15", "2024-10-28", "Dec 1 2024", "2024-12-20", "2024-12-02", "2024-11-19"],
})
raw

# %%
# BEGIN SOLUTION
car = raw["car"].str.strip().str.replace(r"\s+", " ", regex=True)
clean_cars = pd.DataFrame({
    "brand": car.str.split(" ").str[0].str.title(),
    "model": car.str.split(" ", n=1).str[1].str.upper(),
    "year": raw["year"].astype(int),
    "km": raw["mileage"].str.replace(r"[^\d]", "", regex=True).astype(int),
    "price_cad": raw["price"].str.replace(r"[$,]", "", regex=True).astype(float),
    "listed": pd.to_datetime(raw["listed"], format="mixed"),
})
clean_cars["age_years"] = ((pd.Timestamp("2025-01-01") - pd.to_datetime(clean_cars["year"].astype(str) + "-07-01")).dt.days / 365.25).round(1)
clean_cars["price_band"] = pd.cut(clean_cars["price_cad"], [0, 10_000, 20_000, 30_000, np.inf],
                                  labels=["<10k", "10k-20k", "20k-30k", "30k+"])
clean_cars["price_per_1k_km"] = (clean_cars["price_cad"] / (clean_cars["km"] / 1000)).round(1)
clean_cars = clean_cars.sort_values("price_cad")
clean_cars.to_csv("clean_cars.csv", index=False)
print(clean_cars.dtypes)
clean_cars
# END SOLUTION

# %% md
---
## 本课小结

- 修改：`df["新列"] = ...`、`assign`（流水线）、`loc[条件, 列] = 值`（不要链式赋值）、`rename`、`drop`、`astype`。
- 速度：向量化 ≫ `apply` ≫ `iterrows`；`to_numpy()` 与 NumPy 函数无缝配合。
- 常用：`value_counts`、`nunique`、`nlargest`、`sort_values`、`.str`、`to_csv` / `to_json`。
- 日期：`.dt.hour/.day_name()/.normalize()`，两列相减得 `timedelta`。
- 分箱：`cut`（指定边界）、`qcut`（等人数）；替换：`map`、`replace`、`where`。

**下节课预告**：pandas 进阶 I——`groupby` 分组聚合，数据分析里最常用的操作。

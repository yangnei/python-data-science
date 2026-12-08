# %% md
# 第 12 课：数据清洗 I——缺失值、重复值、错误值与异常值

**本课目标**：学完这节课，你应该能够

1. 系统地"体检"一份数据：缺失、重复、类型错误、取值不一致、异常值；
2. 识别各种伪装的缺失值（`"N/A"`、`"-"`、`-999`、空字符串），统一转成 `NaN`；
3. 根据场景选择缺失值处理策略：删除、填常数、填统计量、按组填补，并说明理由；
4. 找出并处理重复记录（完全重复、按关键列重复）；
5. 用 `to_numeric` / `to_datetime` 修正类型，用字符串方法统一类别；
6. 用 IQR 和 z-score 找异常值，区分"错误"和"真实的极端值"。

**课堂节奏（约 2 小时）**：数据体检 15 分钟 → 缺失值 35 分钟 → 重复值 15 分钟 → 类型与类别 15 分钟 → 异常值 15 分钟 → 课堂练习 25 分钟

> 一句老话：数据科学家 80% 的时间在清洗数据。清洗不是"把数据弄干净"这么简单，每个决定都会影响结论，所以**每一步都要能说出理由**。

# %%
import numpy as np
import pandas as pd
pd.set_option("display.max_columns", 30)
BASE = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/"

# %% md
## 0. 今天的数据：一份"真实感"很强的脏数据

我们拿真实的企鹅数据，**模拟**一份从多个研究员手工录入、再合并起来的表格——真实项目里非常常见的情况。下面的代码故意加入了几类常见问题（这些问题是我们模拟加入的，但每一种都是现实中真会遇到的）：

# %%
peng = pd.read_csv(BASE + "penguins.csv")
rng = np.random.default_rng(12)

messy = peng.copy()
messy.insert(0, "record_id", np.arange(1001, 1001 + len(messy)))
messy["observer"] = rng.choice(["Dr. Gorman", "dr gorman", "Gorman ", "K. Gorman", "B. Smith"], len(messy))
messy["date"] = pd.date_range("2007-11-01", periods=len(messy), freq="D").strftime("%Y-%m-%d")
# 伪装的缺失值和录入错误
messy["body_mass_g"] = messy["body_mass_g"].astype(object)
messy.loc[[5, 40, 77], "body_mass_g"] = "N/A"
messy.loc[[12, 150], "body_mass_g"] = -999
messy.loc[[200], "body_mass_g"] = "4,350"
messy.loc[[30], "flipper_length_mm"] = 2010.0          # 多打了一个 0
messy.loc[[60, 61], "island"] = ["biscoe", "Torgersen "]
messy.loc[[90], "sex"] = "."
messy.loc[[100, 101, 102], "date"] = ["2008/01/15", "15-01-2008", "unknown"]
# 重复记录：同一条记录被录入了两次
messy = pd.concat([messy, messy.iloc[[3, 50, 51]]], ignore_index=True)
messy.to_csv("penguins_messy.csv", index=False)
print(messy.shape)

# %% md
从这里开始，假装你刚收到 `penguins_messy.csv`，不知道里面有什么问题。

## 1. 数据体检清单

| 检查项 | 工具 |
|---|---|
| 形状、类型 | `shape`、`dtypes`、`info()` |
| 缺失 | `isna().sum()`、`isna().mean()` |
| 重复 | `duplicated().sum()`、按关键列 `duplicated(subset=...)` |
| 类别取值 | `value_counts(dropna=False)`、`unique()` |
| 数值范围 | `describe()`、`min/max`、分位数 |
| 类型不符 | 数值列是 `object`？日期列是字符串？ |

# %%
df = pd.read_csv("penguins_messy.csv")
df.info()

# %%
print(df.isna().sum())
print("\n重复行:", df.duplicated().sum())
print("\nrecord_id 重复:", df["record_id"].duplicated().sum())

# %%
for col in ["island", "sex", "observer"]:
    print(df[col].value_counts(dropna=False), "\n")

# %%
df.describe()

# %% md
**体检报告**（这就是你要写给同事 / 老板看的东西）：

1. `body_mass_g` 是 `object` 类型——里面混了文字（`N/A`）和带逗号的数字；还有 `-999` 这种"哨兵值"；
2. `flipper_length_mm` 最大值 2010，企鹅鳍长不可能 2 米，是录入错误；
3. `island` 有大小写和空格不一致；`sex` 有一个 `"."`；`observer` 同一个人有多种写法；
4. 有完全重复的行；
5. `date` 列有不同的日期格式，还有 `"unknown"`。

## 2. 伪装的缺失值

最好在**读取时**就处理：`na_values` 参数告诉 pandas 哪些值算缺失。

# %%
df = pd.read_csv("penguins_messy.csv", na_values=["N/A", ".", "unknown", -999, "-999"])
print(df["body_mass_g"].isna().sum(), df["sex"].isna().sum(), df["date"].isna().sum())
print(df["body_mass_g"].dtype)        # 还是 object：因为有 "4,350"

# %% md
### 修正数值类型：`pd.to_numeric`

- `errors="coerce"`：转换不了的变成 NaN（**先看看是哪些值转换失败，不要盲目 coerce**）

# %%
mass_raw = df["body_mass_g"]
mass_num = pd.to_numeric(mass_raw, errors="coerce")
print("转换失败的原值:", mass_raw[mass_num.isna() & mass_raw.notna()].tolist())

df["body_mass_g"] = pd.to_numeric(mass_raw.str.replace(",", "", regex=False) if mass_raw.dtype == object else mass_raw,
                                  errors="coerce")
print(df["body_mass_g"].dtype, df["body_mass_g"].isna().sum())

# %% md
## 3. 缺失值：先理解，再处理

### 3.1 缺失有多少？在哪里？是不是"一起缺"？

# %%
print((df.isna().mean() * 100).round(1).sort_values(ascending=False))

# 缺失的模式：哪些行同时缺多列？
print(df.isna().sum(axis=1).value_counts().sort_index())
df[df.isna().sum(axis=1) >= 4]

# %% md
有几行几乎所有测量值都缺失（其中有的还是重复录入的）——很可能那天根本没测量。这种行**删掉**是合理的。

### 3.2 处理策略

| 策略 | 代码 | 适用场景 |
|---|---|---|
| 删除行 | `dropna()`、`dropna(subset=[...])`、`dropna(thresh=n)` | 缺失很少；或整行都没用 |
| 删除列 | `drop(columns=...)` | 某列大部分缺失，又不重要 |
| 填常数 | `fillna(0)`、`fillna("Unknown")` | 缺失有明确含义（例如"没有购买" = 0） |
| 填统计量 | `fillna(df[col].median())` | 数值列，缺失随机且不多 |
| 按组填补 | `groupby(...).transform("median")` | 不同组差异很大时（更准） |
| 保留并标记 | 新增 `col_missing` 列 | 缺失本身可能有信息 |
| 时间序列填补 | `ffill`、`interpolate` | 第 13 课 |

**没有万能的方法**。关键问题："为什么会缺？" 如果缺失与结果有关（例如病情越重越不来复诊），随便填补会带来偏差。

# %%
clean = df.dropna(thresh=len(df.columns) - 3).copy()       # 至少要有 (总列数 - 3) 个非空值
print(len(df), "→", len(clean))

# 方法对比：全体中位数 vs 按物种+性别的中位数
overall = clean["body_mass_g"].fillna(clean["body_mass_g"].median())
by_group = clean["body_mass_g"].fillna(clean.groupby("species")["body_mass_g"].transform("median"))
missing_rows = clean["body_mass_g"].isna()
pd.DataFrame({"species": clean.loc[missing_rows, "species"],
              "全体中位数填补": overall[missing_rows],
              "按物种中位数填补": by_group[missing_rows]})

# %% md
Gentoo 企鹅比其他两种重 1 公斤以上，用全体中位数填补会系统性地低估它们——**按组填补**更合理。

# %%
clean["mass_imputed"] = clean["body_mass_g"].isna()           # 先标记，再填补
clean["body_mass_g"] = by_group
clean["sex"] = clean["sex"].fillna("Unknown")
print(clean[["body_mass_g", "sex"]].isna().sum())

# %% md
## 4. 重复值

- `df.duplicated()`：完全重复的行（默认第一次出现的不算重复）
- `df.duplicated(subset=["key"], keep=False)`：按关键列判断，`keep=False` 把所有重复的都标出来
- `df.drop_duplicates(subset=..., keep="first"/"last")`

**判断标准要和业务确认**：两条记录所有字段都一样，可能是重复录入；也可能是真的发生了两次（比如同一个人一天买了两杯同样的咖啡）。

# %%
dups = clean[clean.duplicated(subset=["record_id"], keep=False)].sort_values("record_id")
dups[["record_id", "species", "island", "body_mass_g", "observer"]]

# %%
before = len(clean)
clean = clean.drop_duplicates(subset=["record_id"], keep="first")
print(before, "→", len(clean))

# %% md
## 5. 统一类别和格式

# %%
clean["island"] = clean["island"].str.strip().str.title()
print(clean["island"].value_counts())

# 观察者姓名：先标准化，再用映射表统一
obs = clean["observer"].str.strip().str.lower().str.replace(".", "", regex=False)
print(obs.value_counts())
clean["observer"] = obs.replace({"dr gorman": "K. Gorman", "gorman": "K. Gorman", "k gorman": "K. Gorman", "b smith": "B. Smith"})
print(clean["observer"].value_counts())

# %%
# 混合格式的日期：format="mixed" 让 pandas 逐个推断（pandas 2.0+）
# ⚠️ 不要随手加 dayfirst=True：它会把 "2007-11-01" 也按"日在前"理解成 1 月 11 日！
# "15-01-2008" 中 15 不可能是月份，pandas 能自动识别为 1 月 15 日
clean["date"] = pd.to_datetime(clean["date"], format="mixed", errors="coerce")
print(clean["date"].isna().sum(), clean["date"].min(), clean["date"].max())

# %% md
## 6. 异常值

### 常用识别方法

- **业务规则**：企鹅鳍长不可能超过 300 mm，年龄不可能是负数
- **IQR 法则**：低于 Q1 − 1.5×IQR 或高于 Q3 + 1.5×IQR（箱线图的"须"之外）
- **z-score**：离平均值超过 3 个标准差

### 处理方式

- 明确是**错误** → 修正（如果知道正确值）或设为 NaN
- 是**真实的极端值** → 保留！（例如亿万富翁的收入、超级大单）可以考虑对数变换或分开分析
- 不确定 → 标记出来，分析时做"包含 / 排除"两个版本对比

# %%
def iqr_bounds(s, k=1.5):
    q1, q3 = s.quantile([0.25, 0.75])
    iqr = q3 - q1
    return q1 - k * iqr, q3 + k * iqr

lo, hi = iqr_bounds(clean["flipper_length_mm"])
print(f"IQR 范围: [{lo:.1f}, {hi:.1f}]")
clean.loc[~clean["flipper_length_mm"].between(lo, hi) & clean["flipper_length_mm"].notna(),
          ["record_id", "species", "flipper_length_mm"]]

# %%
# 2010 很可能是 201.0 多打了一个 0。知道规律可以修正，但要记录下来
clean.loc[clean["flipper_length_mm"] > 1000, "flipper_length_mm"] /= 10
clean["flipper_length_mm"].describe()

# %% md
### 真实例子：出租车数据里的异常行程

# %%
taxis = pd.read_csv(BASE + "taxis.csv", parse_dates=["pickup", "dropoff"])
taxis["duration_min"] = (taxis["dropoff"] - taxis["pickup"]).dt.total_seconds() / 60
taxis["mph"] = taxis["distance"] / (taxis["duration_min"] / 60)

checks = {
    "距离为 0": taxis["distance"] == 0,
    "时长 < 1 分钟": taxis["duration_min"] < 1,
    "时长 > 3 小时": taxis["duration_min"] > 180,
    "车速 > 60 mph（城市里不太可能）": taxis["mph"] > 60,
    "总价 < 车费": taxis["total"] < taxis["fare"],
}
for name, mask in checks.items():
    print(f"{name:<25} {mask.sum():>4} 条")

# %%
taxis[checks["车速 > 60 mph（城市里不太可能）"]][["pickup", "dropoff", "distance", "duration_min", "mph", "fare"]].head()

# %% md
这些都是**可疑**记录：可能是 GPS 漂移、计价器操作失误，也可能是真实的特殊情况（比如乘客上车后马上取消）。分析"正常行程的平均车费"时应该排除它们，但要在报告里说明排除了多少、为什么。

## 7. 把清洗过程写成函数

清洗步骤应该**可重复**：明天来了新数据，运行同一个函数就能得到同样干净的结果。

# %%
def clean_penguins(path):
    d = pd.read_csv(path, na_values=["N/A", ".", "unknown", -999, "-999"])
    d["body_mass_g"] = pd.to_numeric(d["body_mass_g"].astype(str).str.replace(",", "", regex=False), errors="coerce")
    d = d.dropna(thresh=len(d.columns) - 3).drop_duplicates(subset=["record_id"])
    d["island"] = d["island"].str.strip().str.title()
    d.loc[d["flipper_length_mm"] > 1000, "flipper_length_mm"] /= 10
    d["mass_imputed"] = d["body_mass_g"].isna()
    d["body_mass_g"] = d["body_mass_g"].fillna(d.groupby("species")["body_mass_g"].transform("median"))
    d["sex"] = d["sex"].fillna("Unknown")
    d["date"] = pd.to_datetime(d["date"], format="mixed", errors="coerce")
    return d.reset_index(drop=True)

final = clean_penguins("penguins_messy.csv")
print(final.shape)
final.isna().sum()

# %% md
---
## 🧪 课堂练习

### 练习 1：泰坦尼克号的缺失值

```python
titanic = pd.read_csv(BASE + "titanic.csv")
```

1. 计算每列缺失比例，存为 Series `miss_pct`（百分比，按从高到低排序）；
2. `deck` 缺失 77%，删除这一列；`embark_town` 只缺 2 个，用众数（`mode()[0]`）填补；
3. `age` 用"按 `class` 和 `sex` 分组的中位数"填补，并新增 `age_missing` 标记列。结果存为 `t`。

# %%
titanic = pd.read_csv(BASE + "titanic.csv")
# BEGIN SOLUTION
miss_pct = (titanic.isna().mean() * 100).sort_values(ascending=False)
t = titanic.drop(columns=["deck"])
t["embark_town"] = t["embark_town"].fillna(t["embark_town"].mode()[0])
t["age_missing"] = t["age"].isna()
t["age"] = t["age"].fillna(t.groupby(["class", "sex"])["age"].transform("median"))
# END SOLUTION
print(miss_pct.head(4).round(1))

# %%
assert miss_pct.index[0] == "deck" and "deck" not in t.columns
assert t["age"].isna().sum() == 0 and t["age_missing"].sum() == 177
assert t["embark_town"].isna().sum() == 0
print("✅ 练习 1 通过")

# %% md
### 练习 2：清洗一份调查问卷

下面是一份线上问卷的导出结果（模拟数据，问题都是真实问卷里常见的）。请清洗成 `survey_clean`：

1. `age`：转成数字，不合理的年龄（< 10 或 > 100）设为 NaN；
2. `city`：去空格、统一大小写（Title Case），`"TO"`、`"Tor."` 都是 Toronto；
3. `satisfaction`：只允许 1–5 的整数，其他设为 NaN；
4. `email`：转小写、去空格，按 `email` 去重，保留**最后**一次提交（`submitted` 最晚的）。

# %%
survey = pd.DataFrame({
    "email": ["a@x.com", "B@X.com ", "c@y.org", "a@x.com", "d@z.net", "e@z.net"],
    "submitted": pd.to_datetime(["2025-03-01 10:00", "2025-03-01 11:00", "2025-03-02 09:00",
                                 "2025-03-03 08:00", "2025-03-03 12:00", "2025-03-04 15:00"]),
    "age": ["25", "thirty", "41", "26", "230", "19"],
    "city": [" toronto", "TO", "Waterloo", "Toronto", "tor.", "ottawa "],
    "satisfaction": [5, 4, 7, 4, 3, "N/A"],
})
# BEGIN SOLUTION
s = survey.copy()
s["age"] = pd.to_numeric(s["age"], errors="coerce")
s.loc[~s["age"].between(10, 100), "age"] = np.nan
s["city"] = s["city"].str.strip().str.title().replace({"To": "Toronto", "Tor.": "Toronto"})
s["satisfaction"] = pd.to_numeric(s["satisfaction"], errors="coerce")
s.loc[~s["satisfaction"].isin([1, 2, 3, 4, 5]), "satisfaction"] = np.nan
s["email"] = s["email"].str.strip().str.lower()
survey_clean = s.sort_values("submitted").drop_duplicates(subset="email", keep="last").reset_index(drop=True)
# END SOLUTION
survey_clean

# %%
assert len(survey_clean) == 5
assert survey_clean.loc[survey_clean["email"] == "a@x.com", "age"].item() == 26
assert set(survey_clean["city"]) == {"Toronto", "Waterloo", "Ottawa"}
assert survey_clean["satisfaction"].isna().sum() == 2 and survey_clean["age"].isna().sum() == 2
print("✅ 练习 2 通过")

# %% md
### 练习 3：异常值检查

用 `taxis`：

1. 用 IQR 法则（k=1.5）找出 `fare` 的异常值个数 `n_fare_outliers`；
2. 用 z-score（|z| > 3）找出 `tip` 的异常值个数 `n_tip_outliers`；
3. 构造 `taxis_ok`：排除距离为 0、时长不在 1–180 分钟、车速 > 60 mph 的行程。比较排除前后 `fare` 的平均值。

# %%
# BEGIN SOLUTION
lo, hi = iqr_bounds(taxis["fare"])
n_fare_outliers = (~taxis["fare"].between(lo, hi)).sum()
z = (taxis["tip"] - taxis["tip"].mean()) / taxis["tip"].std()
n_tip_outliers = (z.abs() > 3).sum()
taxis_ok = taxis[(taxis["distance"] > 0) & taxis["duration_min"].between(1, 180) & (taxis["mph"] <= 60)]
# END SOLUTION
print(n_fare_outliers, n_tip_outliers, len(taxis), "→", len(taxis_ok))
print(taxis["fare"].mean().round(2), "→", taxis_ok["fare"].mean().round(2))

# %%
assert n_fare_outliers > 0 and n_tip_outliers > 0
assert len(taxis_ok) < len(taxis) and (taxis_ok["mph"] <= 60).all()
print("✅ 练习 3 通过")

# %% md
---
## 📝 课后作业

### 作业 1：汽车油耗数据的清洗报告（50 分）

UCI 汽车油耗数据的**原始版本**和 Seaborn 里清洗过的版本不同：原始文件用空格分隔、没有表头、缺失的马力写成 `?`。

```python
URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/auto-mpg/auto-mpg.data"
cols = ["mpg", "cylinders", "displacement", "horsepower", "weight", "acceleration", "model_year", "origin", "car_name"]
```

1. 用 `read_csv` 正确读入（提示：`sep=r"\s+"`、`header=None`、`names=cols`、`na_values="?"`）。如果 UCI 网站暂时打不开，用 `BASE + "mpg.csv"` 代替，并说明区别；
2. 写一份**体检报告**（Markdown）：缺失、重复、类型、异常（例如用 IQR 检查每个数值列）；
3. `origin` 是 1/2/3 编码，映射为 usa/europe/japan；`car_name` 中的品牌拼写错误统一（参考第 8 课）；
4. `horsepower` 的缺失值：比较"删除""全体中位数""按气缸数分组的中位数"三种处理方法对"马力平均值"的影响；
5. 把清洗过程写成函数 `clean_auto_mpg(url)`，返回干净的 DataFrame。

# %%
# BEGIN SOLUTION
cols = ["mpg", "cylinders", "displacement", "horsepower", "weight", "acceleration", "model_year", "origin", "car_name"]

def clean_auto_mpg(url):
    try:
        d = pd.read_csv(url, sep=r"\s+", header=None, names=cols, na_values="?")
        d["origin"] = d["origin"].map({1: "usa", 2: "europe", 3: "japan"})
    except Exception as e:
        print("UCI 读取失败，改用 Seaborn 版本:", e)
        d = pd.read_csv(BASE + "mpg.csv").rename(columns={"name": "car_name"})
    brand = d["car_name"].str.split().str[0]
    d["brand"] = brand.replace({"chevy": "chevrolet", "chevroelt": "chevrolet", "vw": "volkswagen",
                                "vokswagen": "volkswagen", "toyouta": "toyota", "maxda": "mazda",
                                "mercedes-benz": "mercedes"})
    d["hp_missing"] = d["horsepower"].isna()
    d["horsepower"] = d["horsepower"].fillna(d.groupby("cylinders")["horsepower"].transform("median"))
    return d.drop_duplicates()

auto = clean_auto_mpg("https://archive.ics.uci.edu/ml/machine-learning-databases/auto-mpg/auto-mpg.data")
print(auto.shape, auto["hp_missing"].sum())
for c in ["mpg", "displacement", "horsepower", "weight", "acceleration"]:
    lo, hi = iqr_bounds(auto[c])
    print(f"{c:<13} IQR 异常: {(~auto[c].between(lo, hi)).sum()}")
# END SOLUTION

# %% md
### 作业 2：你的数据，你的清洗（50 分）

继续使用第 7 课作业 2 中你自己找的数据：

1. 完整做一次"体检"，列出发现的所有问题；
2. 对每个问题给出处理方式**和理由**（写成表格：问题 / 影响行数 / 处理方式 / 理由）；
3. 把清洗过程封装成一个函数，输出干净数据并保存为 CSV；
4. 对比清洗前后某个关键指标（如平均值、行数）的变化。

# %% md
---
## 本课小结

- 先体检、写报告，再动手清洗；每个决定都要能说出理由。
- 伪装的缺失值：读取时用 `na_values`；数字中的逗号、单位要先去掉再 `to_numeric`。
- 缺失值：删除 / 填常数 / 填统计量 / **按组填补** / 标记；先问"为什么缺"。
- 重复值：`duplicated(subset=..., keep=...)`，判断标准和业务确认。
- 类别统一：`strip`、`lower/title`、映射表；日期：`to_datetime(format="mixed")`。
- 异常值：业务规则、IQR、z-score；区分"错误"和"真实极端值"。
- 清洗过程写成函数，可重复、可检查。

**下节课预告**：数据清洗 II——大数据集的读取技巧，以及时间序列的缺失填补（前向填充、插值）。

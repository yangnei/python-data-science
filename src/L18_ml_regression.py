# %% md
# 第 18 课：机器学习入门 I——scikit-learn 与回归

**本课目标**：学完这节课，你应该能够

1. 说清楚什么是机器学习，区分监督学习（回归、分类）和无监督学习；
2. 掌握 scikit-learn 的统一流程：**准备 X / y → 划分训练集和测试集 → `fit` → `predict` → 评估**；
3. 用 MAE、RMSE、R² 评估回归模型，并和"基准模型"比较；
4. 用 `Pipeline` 和 `ColumnTransformer` 处理类别特征（独热编码）和数值特征（标准化）；
5. 理解过拟合，用交叉验证比较线性回归、多项式回归、决策树和随机森林；
6. 解读模型：线性回归的系数、随机森林的特征重要性。

**课堂节奏（约 2 小时）**：概念 15 分钟 → 第一个模型 25 分钟 → 特征处理与 Pipeline 25 分钟 → 过拟合与交叉验证 20 分钟 → 课堂练习 35 分钟

# %%
import numpy as np
import pandas as pd
#@include cjk_font
import seaborn as sns
sns.set_theme(style="whitegrid", font=CN_FONT, rc={"axes.unicode_minus": False})

import sklearn
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.linear_model import LinearRegression
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
print("scikit-learn", sklearn.__version__)

# %% md
## 1. 什么是机器学习？

传统编程：人写规则 → 电脑执行。
机器学习：给电脑**大量例子（数据）**，让它**自己找出规则（模型）**，再用规则预测新情况。

| 类型 | 有没有"答案" | 任务 | 例子 |
|---|---|---|---|
| **监督学习 · 回归** | 有，答案是数值 | 预测多少 | 房价、车费、销量、油耗 |
| **监督学习 · 分类** | 有，答案是类别 | 预测是哪一类 | 是否违约、是否垃圾邮件、企鹅物种 |
| **无监督学习** | 没有 | 找结构 | 客户分群、异常检测 |

术语：

- **特征（features）`X`**：用来预测的输入，例如钻石的克拉、切工、颜色
- **目标（target）`y`**：要预测的值，例如价格
- **训练（fit）**：让模型从数据中学习
- **预测（predict）**：对新数据给出答案

### 为什么要分"训练集"和"测试集"？

如果用同一批数据训练又考试，模型可以"背答案"，分数虚高。所以要留出一部分数据（通常 20%–30%）**完全不让模型看到**，最后用它检验模型在新数据上的真实表现——就像期末考试不能用作业原题。

## 2. 第一个模型：用车费预测出租车总价……不，来点有用的：预测钻石价格

**业务场景**：你在一家二手珠宝平台工作，卖家上传钻石的参数（克拉、切工、颜色、净度、尺寸），平台要自动给出一个**建议价格**。

# %%
diamonds = sns.load_dataset("diamonds")
print(diamonds.shape)
diamonds.head()

# %% md
先只用一个特征 `carat`（克拉），建一个最简单的线性回归：`price ≈ a + b × carat`。

# %%
X = diamonds[["carat"]]          # 注意：X 必须是二维的（DataFrame 或 (n, 1) 数组）
y = diamonds["price"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(X_train.shape, X_test.shape)

model = LinearRegression()
model.fit(X_train, y_train)
print(f"price ≈ {model.intercept_:.0f} + {model.coef_[0]:.0f} × carat")

pred = model.predict(X_test)
print(pred[:5].round(0), y_test.values[:5])

# %% md
## 3. 评估回归模型

| 指标 | 含义 | 解读 |
|---|---|---|
| **MAE** 平均绝对误差 | 预测平均差多少 | "平均差 1000 美元"，单位和 y 一样，最好懂 |
| **RMSE** 均方根误差 | 对大误差惩罚更重 | 单位和 y 一样；比 MAE 大说明有一些很离谱的预测 |
| **R²** 决定系数 | 模型解释了多少比例的波动 | 1 是完美，0 等于"永远猜平均数"，可能为负 |

**一定要和基准（baseline）比较**：最笨的模型"永远预测训练集的平均价格"能做到多少？

# %%
def evaluate(name, y_true, y_pred):
    return {"模型": name,
            "MAE": mean_absolute_error(y_true, y_pred),
            "RMSE": mean_squared_error(y_true, y_pred) ** 0.5,
            "R²": r2_score(y_true, y_pred)}

baseline = DummyRegressor(strategy="mean").fit(X_train, y_train)
results = [evaluate("基准：猜平均数", y_test, baseline.predict(X_test)),
           evaluate("线性回归（克拉）", y_test, pred)]
pd.DataFrame(results).round(3)

# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
sample = X_test.assign(price=y_test, pred=pred).sample(3000, random_state=0)
axes[0].scatter(sample["carat"], sample["price"], s=5, alpha=0.3, label="真实价格")
xs = np.linspace(0, 3.5, 100)
axes[0].plot(xs, model.predict(pd.DataFrame({"carat": xs})), color="red", label="模型")
axes[0].set(xlabel="克拉", ylabel="价格", title="直线拟合不了弯曲的关系", ylim=(-2000, 20000))
axes[0].legend()
axes[1].scatter(sample["price"], sample["pred"], s=5, alpha=0.3)
axes[1].plot([0, 19000], [0, 19000], color="red", linestyle="--")
axes[1].set(xlabel="真实价格", ylabel="预测价格", title="预测 vs 真实（越靠近红线越好）")
plt.show()

# %% md
**问题**：小钻石被预测成**负价格**！因为价格和克拉的关系是弯曲的（大致是指数 / 幂律关系）。

**解决办法之一**：对价格取对数。第 16 课我们看到 `log(price)` 和 `log(carat)` 几乎是直线关系。

# %%
Xl_train, Xl_test = np.log(X_train), np.log(X_test)
log_model = LinearRegression().fit(Xl_train, np.log(y_train))
pred_log = np.exp(log_model.predict(Xl_test))           # 预测后再变回原始单位
results.append(evaluate("线性回归（log 克拉 → log 价格）", y_test, pred_log))
pd.DataFrame(results).round(3)

# %% md
一个简单的变换，MAE 就大幅下降。**理解数据（画图！）往往比换更复杂的模型更有用**。

## 4. 使用更多特征：类别变量怎么办？

`cut`、`color`、`clarity` 是文字类别，模型只认识数字。常用做法是**独热编码（one-hot encoding）**：每个类别变成一列 0/1。

| color | → | color_E | color_F | color_G | … |
|---|---|---|---|---|---|
| E | | 1 | 0 | 0 | |
| G | | 0 | 0 | 1 | |

# %%
pd.get_dummies(diamonds[["color"]].head(), dtype=int)

# %% md
### `Pipeline` + `ColumnTransformer`：把预处理和模型打包

手工 `get_dummies` 容易出错（比如测试集里出现训练集没有的类别）。scikit-learn 推荐把**预处理步骤和模型串成一条流水线**：

```
原始数据 ──► ColumnTransformer ──┬── 数值列：取对数、标准化
                                 └── 类别列：独热编码
                                          │
                                          ▼
                                     回归模型 ──► 预测
```

好处：`fit` 时只用训练集学习预处理参数（避免"数据泄漏"），`predict` 时自动对新数据做同样的处理。

# %%
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer

num_cols = ["carat", "depth", "table", "x", "y", "z"]
cat_cols = ["cut", "color", "clarity"]

X = diamonds[num_cols + cat_cols]
y = diamonds["price"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

preprocess = ColumnTransformer([
    ("num", make_pipeline(FunctionTransformer(np.log1p, feature_names_out="one-to-one"), StandardScaler()), num_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
])

lin_full = Pipeline([("prep", preprocess), ("model", LinearRegression())])
lin_full.fit(X_train, np.log(y_train))
pred_full = np.exp(lin_full.predict(X_test))
results.append(evaluate("线性回归（全部特征，log 价格）", y_test, pred_full))
pd.DataFrame(results).round(3)

# %% md
### 解读线性模型的系数

因为目标是 `log(price)`，系数可以近似理解为"价格变化的百分比"：系数 0.10 ≈ 价格高约 10%。

# %%
feature_names = lin_full.named_steps["prep"].get_feature_names_out()
coef = pd.Series(lin_full.named_steps["model"].coef_, index=feature_names)
color_coef = coef[coef.index.str.startswith("cat__color")].sort_values()
clarity_coef = coef[coef.index.str.startswith("cat__clarity")].sort_values()

fig, axes = plt.subplots(1, 2, figsize=(14, 4))
color_coef.plot(kind="barh", ax=axes[0], color="tab:blue")
axes[0].set_title("颜色：D 最好、J 最差（同等其他条件下）")
clarity_coef.plot(kind="barh", ax=axes[1], color="tab:green")
axes[1].set_title("净度：IF 最好、I1 最差")
plt.tight_layout(); plt.show()

# %% md
现在系数符合常识了：**在克拉等其他条件相同时**，颜色和净度越好越贵。这正是第 16、17 课"切工越好反而越便宜"这个悖论的解答——模型帮我们**控制了**克拉的影响。

## 5. 过拟合与模型复杂度

**过拟合**：模型把训练数据里的噪声也"背"下来了，在训练集上表现很好，在新数据上表现差。

用第 14 课航班数据的例子再看一次——多项式次数越高，训练误差越小，但测试误差先降后升：

# %%
from sklearn.preprocessing import PolynomialFeatures

mpg = sns.load_dataset("mpg").dropna()
Xm, ym = mpg[["horsepower"]], mpg["mpg"]
Xm_tr, Xm_te, ym_tr, ym_te = train_test_split(Xm, ym, test_size=0.3, random_state=1)

rows = []
for deg in [1, 2, 3, 5, 10, 15]:
    m = make_pipeline(StandardScaler(), PolynomialFeatures(deg), LinearRegression()).fit(Xm_tr, ym_tr)
    rows.append({"次数": deg,
                 "训练 MAE": mean_absolute_error(ym_tr, m.predict(Xm_tr)),
                 "测试 MAE": mean_absolute_error(ym_te, m.predict(Xm_te))})
curve = pd.DataFrame(rows)
print(curve.round(2))

fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(curve["次数"], curve["训练 MAE"], marker="o", label="训练集")
ax.plot(curve["次数"], curve["测试 MAE"], marker="o", label="测试集")
ax.set(xlabel="多项式次数（模型复杂度）", ylabel="MAE（mpg）", title="次数适中时最好；次数太高，模型变得不稳定，测试误差急剧上升")
ax.legend(); plt.show()

# %% md
## 6. 交叉验证：更可靠的评估

只划分一次训练 / 测试，结果受"运气"影响。**K 折交叉验证**：把训练数据分成 K 份，轮流用其中 1 份做验证、其余做训练，得到 K 个分数取平均。

```
第 1 轮: [验证][训练][训练][训练][训练]
第 2 轮: [训练][验证][训练][训练][训练]
...
第 5 轮: [训练][训练][训练][训练][验证]
```

**最终测试集只在最后用一次**，用来报告模型的真实水平。

# %%
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

# 为了课堂上跑得快，用 1 万条训练数据做交叉验证
X_cv, y_cv = X_train.sample(10_000, random_state=0), np.log(y_train.sample(10_000, random_state=0))
candidates = {
    "线性回归": LinearRegression(),
    "决策树（深度 5）": DecisionTreeRegressor(max_depth=5, random_state=0),
    "决策树（不限深度）": DecisionTreeRegressor(random_state=0),
    "随机森林": RandomForestRegressor(n_estimators=100, min_samples_leaf=2, n_jobs=-1, random_state=0),
}
cv = KFold(n_splits=5, shuffle=True, random_state=0)
cv_rows = []
for name, est in candidates.items():
    pipe = Pipeline([("prep", preprocess), ("model", est)])
    scores = cross_val_score(pipe, X_cv, y_cv, cv=cv, scoring="neg_mean_absolute_error")
    cv_rows.append({"模型": name, "CV MAE (log 价格)": -scores.mean(), "标准差": scores.std()})
pd.DataFrame(cv_rows).round(4)

# %% md
- **决策树**：像"20 个问题"游戏，不断按特征切分数据；不限深度时容易过拟合；
- **随机森林**：训练很多棵不同的树，取平均——"集体智慧"，通常比单棵树稳得多。

用全部训练数据训练随机森林，最后在测试集上评估一次：

# %%
rf = Pipeline([("prep", preprocess),
               ("model", RandomForestRegressor(n_estimators=100, min_samples_leaf=2, n_jobs=-1, random_state=0))])
rf.fit(X_train, np.log(y_train))
pred_rf = np.exp(rf.predict(X_test))
results.append(evaluate("随机森林（全部特征）", y_test, pred_rf))
pd.DataFrame(results).round(3)

# %% md
### 特征重要性

# %%
imp = pd.Series(rf.named_steps["model"].feature_importances_,
                index=rf.named_steps["prep"].get_feature_names_out()).sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(8, 5))
imp.head(12).sort_values().plot(kind="barh", ax=ax)
ax.set_title("尺寸和克拉决定了绝大部分价格")
plt.show()

# %% md
### 用模型做"产品"：给新钻石估价

# %%
new_diamonds = pd.DataFrame({
    "carat": [0.5, 1.0, 1.0, 2.1], "cut": ["Ideal", "Premium", "Fair", "Very Good"],
    "color": ["E", "G", "J", "H"], "clarity": ["VS1", "SI1", "I1", "VS2"],
    "depth": [61.8, 62.0, 64.5, 61.5], "table": [56, 58, 60, 57],
    "x": [5.1, 6.4, 6.2, 8.2], "y": [5.1, 6.4, 6.1, 8.2], "z": [3.15, 3.97, 3.97, 5.04],
})
new_diamonds["建议价格"] = np.exp(rf.predict(new_diamonds)).round(-1)
new_diamonds

# %% md
---
## 🧪 课堂练习

### 练习 1：油耗预测

用 `mpg` 数据预测 `mpg`：

1. 特征：`cylinders`、`displacement`、`horsepower`、`weight`、`acceleration`、`model_year`（数值）和 `origin`（类别）；
2. `train_test_split(test_size=0.25, random_state=0)`；
3. 建一个 `Pipeline`：数值列 `StandardScaler`，类别列 `OneHotEncoder`，模型 `LinearRegression`；
4. 计算测试集 MAE `mae_lin` 和 R² `r2_lin`，并和"猜平均数"的基准 `mae_base` 比较。

# %%
# BEGIN SOLUTION
num = ["cylinders", "displacement", "horsepower", "weight", "acceleration", "model_year"]
cat = ["origin"]
Xa, ya = mpg[num + cat], mpg["mpg"]
Xa_tr, Xa_te, ya_tr, ya_te = train_test_split(Xa, ya, test_size=0.25, random_state=0)
prep_m = ColumnTransformer([("num", StandardScaler(), num), ("cat", OneHotEncoder(handle_unknown="ignore"), cat)])
lin_m = Pipeline([("prep", prep_m), ("model", LinearRegression())]).fit(Xa_tr, ya_tr)
mae_lin = mean_absolute_error(ya_te, lin_m.predict(Xa_te))
r2_lin = r2_score(ya_te, lin_m.predict(Xa_te))
mae_base = mean_absolute_error(ya_te, np.full(len(ya_te), ya_tr.mean()))
# END SOLUTION
print(f"线性回归 MAE={mae_lin:.2f}, R²={r2_lin:.3f}；基准 MAE={mae_base:.2f}")

# %%
assert mae_lin < 3 and r2_lin > 0.75 and mae_base > 5
print("✅ 练习 1 通过")

# %% md
### 练习 2：换一个模型

在练习 1 的基础上，把模型换成 `RandomForestRegressor(n_estimators=200, random_state=0)`，用 5 折交叉验证（在训练集上，`scoring="neg_mean_absolute_error"`）比较线性回归和随机森林的 MAE，存为 `cv_lin`、`cv_rf`（正数）。哪个更好？

# %%
# BEGIN SOLUTION
cv_lin = -cross_val_score(Pipeline([("prep", prep_m), ("model", LinearRegression())]),
                          Xa_tr, ya_tr, cv=5, scoring="neg_mean_absolute_error").mean()
cv_rf = -cross_val_score(Pipeline([("prep", prep_m), ("model", RandomForestRegressor(n_estimators=200, random_state=0))]),
                         Xa_tr, ya_tr, cv=5, scoring="neg_mean_absolute_error").mean()
# END SOLUTION
print(f"线性回归 CV MAE={cv_lin:.2f}，随机森林 CV MAE={cv_rf:.2f}")

# %%
assert cv_rf < cv_lin
print("✅ 练习 2 通过")

# %% md
### 练习 3：画残差图

用练习 1 的线性模型，画出测试集的"预测值 vs 残差（真实 − 预测）"散点图，加一条 y=0 的虚线。残差有没有明显的规律（比如呈 U 形）？这说明什么？

# %%
# BEGIN SOLUTION
p = lin_m.predict(Xa_te)
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.scatter(p, ya_te - p, alpha=0.6)
ax.axhline(0, linestyle="--", color="red")
ax.set(xlabel="预测 mpg", ylabel="残差", title="残差呈 U 形：线性模型没有捕捉到弯曲关系")
plt.show()
# END SOLUTION

# %% md
---
## 📝 课后作业

### 作业 1：出租车车费预估器（60 分）

为一个打车 App 做"上车前预估车费"功能：用 `taxis` 数据预测 `fare`。

1. 只能用**上车前就知道**的信息作为特征：上车时间（小时、星期几）、上车区、下车区（borough 级别）、`distance`（假设导航能算出）、`color`。为什么**不能**用 `tip`、`total`、`dropoff` 时间？（这叫"数据泄漏"）
2. 先清洗：去掉距离为 0、车费 ≤ 0 的行程；
3. 建至少 3 个模型（基准、线性回归、随机森林），用交叉验证比较，选出最好的；
4. 在测试集上报告 MAE，并画"预测 vs 真实"图；
5. 写一个函数 `estimate_fare(distance, hour, weekday, pickup_borough, dropoff_borough, color)` 返回预估车费，测试 3 个例子。

# %%
# BEGIN SOLUTION
taxis = sns.load_dataset("taxis").dropna(subset=["pickup_borough", "dropoff_borough"])
taxis = taxis[(taxis["distance"] > 0) & (taxis["fare"] > 0)].copy()
taxis["hour"] = taxis["pickup"].dt.hour
taxis["weekday"] = taxis["pickup"].dt.day_name()
feat_num, feat_cat = ["distance", "hour"], ["weekday", "pickup_borough", "dropoff_borough", "color"]
Xt, yt = taxis[feat_num + feat_cat], taxis["fare"]
Xt_tr, Xt_te, yt_tr, yt_te = train_test_split(Xt, yt, test_size=0.2, random_state=0)
prep_t = ColumnTransformer([("num", StandardScaler(), feat_num), ("cat", OneHotEncoder(handle_unknown="ignore"), feat_cat)])
models = {"基准": DummyRegressor(), "线性": LinearRegression(),
          "随机森林": RandomForestRegressor(n_estimators=200, min_samples_leaf=3, random_state=0, n_jobs=-1)}
for name, est in models.items():
    s = -cross_val_score(Pipeline([("prep", prep_t), ("m", est)]), Xt_tr, yt_tr, cv=5, scoring="neg_mean_absolute_error")
    print(f"{name}: CV MAE = {s.mean():.2f}")
best = Pipeline([("prep", prep_t), ("m", models["随机森林"])]).fit(Xt_tr, yt_tr)
print("测试 MAE:", round(mean_absolute_error(yt_te, best.predict(Xt_te)), 2))

def estimate_fare(distance, hour, weekday, pickup_borough, dropoff_borough, color="yellow"):
    row = pd.DataFrame([dict(distance=distance, hour=hour, weekday=weekday,
                             pickup_borough=pickup_borough, dropoff_borough=dropoff_borough, color=color)])
    return round(float(best.predict(row)[0]), 2)

print(estimate_fare(2, 18, "Friday", "Manhattan", "Manhattan"))
print(estimate_fare(17, 8, "Monday", "Queens", "Manhattan"))
# END SOLUTION

# %% md
### 作业 2：思考题（40 分）

1. 用你自己的话解释：为什么要分训练集和测试集？为什么交叉验证比只划分一次更可靠？
2. 钻石模型里，为什么对价格取对数效果更好？还有哪些数据可能也适合取对数？
3. 举一个现实中"数据泄漏"的例子（模型用了在预测时其实拿不到的信息）。
4. 随机森林的 MAE 更低，但线性回归更容易解释。如果你要向珠宝店老板解释"为什么这颗钻石值这个价"，你会选哪个？为什么？

# %% md
*在这里写你的答案：*

1.
2.
3.
4.

# %% md
---
## 本课小结

- 机器学习 = 从数据中学规则；回归预测数值，分类预测类别。
- 流程：`X, y` → `train_test_split` → `fit` → `predict` → 指标；**永远和基准比较**。
- 回归指标：MAE（最好懂）、RMSE（惩罚大误差）、R²。
- `Pipeline` + `ColumnTransformer`：数值标准化、类别独热编码，防止数据泄漏。
- 先画图理解数据（如对数变换），再选模型；过拟合用交叉验证发现。
- 解读：线性模型看系数，树模型看特征重要性。

**下节课预告**：机器学习入门 II——分类问题：谁能在泰坦尼克号上生还？以及怎么正确评估分类模型。

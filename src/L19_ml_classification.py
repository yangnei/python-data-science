# %% md
# 第 19 课：机器学习入门 II——分类、模型评估与聚类

**本课目标**：学完这节课，你应该能够

1. 用逻辑回归、决策树、随机森林解决分类问题，理解"预测概率"和"阈值"；
2. 读懂混淆矩阵，计算并解释准确率、精确率、召回率、F1、ROC-AUC，知道什么时候准确率会骗人；
3. 用 `Pipeline` 把缺失值填补、编码、模型串起来，用 `GridSearchCV` 调参；
4. 根据业务成本选择分类阈值；
5. 用 K-Means 做无监督聚类，并用轮廓系数和"肘部法则"选择簇数；
6. 把训练好的模型保存下来，做成一个可以调用的函数。

**课堂节奏（约 2 小时）**：第一个分类器 20 分钟 → 评估指标 30 分钟 → 调参与阈值 20 分钟 → 聚类 20 分钟 → 课堂练习 30 分钟

# %%
import numpy as np
import pandas as pd
#@include cjk_font
import seaborn as sns
sns.set_theme(style="whitegrid", font=CN_FONT, rc={"axes.unicode_minus": False})

from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
                             confusion_matrix, ConfusionMatrixDisplay, RocCurveDisplay, classification_report)

# %% md
## 1. 分类问题：泰坦尼克号上谁能生还？

我们已经在第 7–17 课从各个角度分析过这份数据。现在换一个问题：**给定一名乘客的信息，模型能预测 TA 是否生还吗？**

# %%
titanic = sns.load_dataset("titanic")
num_cols = ["age", "fare", "sibsp", "parch"]
cat_cols = ["pclass", "sex", "embarked", "who", "alone"]
X = titanic[num_cols + cat_cols]
y = titanic["survived"]
print(y.value_counts(normalize=True).round(3))

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
print(X_train.shape, X_test.shape)

# %% md
`stratify=y`：保证训练集和测试集里"生还 / 遇难"的比例和原数据一样（分层抽样），分类问题里推荐使用。

### 预处理流水线：填补缺失 + 编码

第 12 课我们手工填补了 `age` 的缺失。在机器学习里，**填补也要放进 Pipeline**，这样填补用的中位数只从训练集计算，避免数据泄漏。

# %%
preprocess = ColumnTransformer([
    ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num_cols),
    ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                          OneHotEncoder(handle_unknown="ignore")), cat_cols),
])

logreg = Pipeline([("prep", preprocess), ("model", LogisticRegression(max_iter=1000))])
logreg.fit(X_train, y_train)

pred = logreg.predict(X_test)
proba = logreg.predict_proba(X_test)[:, 1]          # 预测为"生还"的概率
pd.DataFrame({"真实": y_test.values[:8], "预测": pred[:8], "生还概率": proba[:8].round(3)})

# %% md
**逻辑回归**虽然名字叫"回归"，其实是分类模型：它输出 0–1 之间的**概率**，默认概率 ≥ 0.5 就判为 1。

## 2. 评估分类模型

### 2.1 先看基准

# %%
dummy = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
print("基准（全猜遇难）准确率:", round(accuracy_score(y_test, dummy.predict(X_test)), 3))
print("逻辑回归准确率:       ", round(accuracy_score(y_test, pred), 3))

# %% md
"全猜遇难"就有 62% 的准确率！所以**准确率要和基准比较**。

### 2.2 混淆矩阵

|  | 预测：遇难 (0) | 预测：生还 (1) |
|---|---|---|
| **真实：遇难 (0)** | TN 真阴性 ✔ | FP 假阳性（误报） |
| **真实：生还 (1)** | FN 假阴性（漏报） | TP 真阳性 ✔ |

# %%
fig, ax = plt.subplots(figsize=(5, 4))
ConfusionMatrixDisplay.from_predictions(y_test, pred, display_labels=["遇难", "生还"], cmap="Blues", ax=ax)
ax.set(xlabel="预测", ylabel="真实", title="逻辑回归的混淆矩阵")
plt.show()

# %% md
### 2.3 精确率、召回率、F1

- **准确率 Accuracy** = (TP + TN) / 全部：总共猜对多少
- **精确率 Precision** = TP / (TP + FP)：**预测为 1 的里面，有多少真的是 1**（"报警"有多准）
- **召回率 Recall** = TP / (TP + FN)：**真的是 1 的里面，找出了多少**（"漏网之鱼"有多少）
- **F1** = 精确率和召回率的调和平均

**哪个更重要取决于业务**：

| 场景 | 更怕什么 | 看重 |
|---|---|---|
| 癌症筛查 | 漏诊（FN） | 召回率 |
| 垃圾邮件过滤 | 把正常邮件误判为垃圾（FP） | 精确率 |
| 信用卡欺诈检测 | 两者都怕，且欺诈很少 | F1、AUC |

# %%
print(classification_report(y_test, pred, target_names=["遇难", "生还"], digits=3))

# %% md
### 2.4 准确率会骗人：不平衡数据

**真实场景**：信用卡欺诈只占交易的 0.1%。一个"永远预测不是欺诈"的模型准确率高达 99.9%，但一个欺诈都抓不到——召回率是 0。

# %%
rng = np.random.default_rng(0)
y_fraud = (rng.random(10_000) < 0.01).astype(int)          # 1% 是欺诈
always_no = np.zeros_like(y_fraud)
print("准确率:", accuracy_score(y_fraud, always_no), " 召回率:", recall_score(y_fraud, always_no))

# %% md
### 2.5 ROC 曲线和 AUC

把阈值从 1 调到 0，记录每个阈值下的"真阳性率（召回率）"和"假阳性率"，画出来就是 ROC 曲线。**AUC**（曲线下面积）衡量模型"把正例排在负例前面"的能力：0.5 = 瞎猜，1 = 完美。AUC 不依赖于阈值的选择。

# %%
fig, ax = plt.subplots(figsize=(6, 5))
RocCurveDisplay.from_predictions(y_test, proba, name="逻辑回归", ax=ax)
ax.plot([0, 1], [0, 1], "k--", label="瞎猜 (AUC = 0.5)")
ax.set(title="ROC 曲线", xlabel="假阳性率", ylabel="真阳性率（召回率）")
ax.legend()
plt.show()
print("AUC =", round(roc_auc_score(y_test, proba), 3))

# %% md
## 3. 更多模型：决策树和随机森林

### 3.1 决策树：最容易解释的模型

# %%
tree = Pipeline([("prep", preprocess), ("model", DecisionTreeClassifier(max_depth=3, random_state=0))])
tree.fit(X_train, y_train)
names = tree.named_steps["prep"].get_feature_names_out()

fig, ax = plt.subplots(figsize=(18, 7))
plot_tree(tree.named_steps["model"], feature_names=names, class_names=["遇难", "生还"],
          filled=True, rounded=True, fontsize=9, ax=ax)
plt.show()

# %% md
读树：从上往下，每个节点是一个"是/否"问题。第一个问题几乎总是"是不是成年男性"——和我们 EDA 的结论完全一致。

### 3.2 交叉验证比较多个模型

# %%
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
models = {
    "基准": DummyClassifier(strategy="most_frequent"),
    "逻辑回归": LogisticRegression(max_iter=1000),
    "决策树（深度 3）": DecisionTreeClassifier(max_depth=3, random_state=0),
    "决策树（不限深度）": DecisionTreeClassifier(random_state=0),
    "随机森林": RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=-1),
}
rows = []
for name, est in models.items():
    pipe = Pipeline([("prep", preprocess), ("model", est)])
    acc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="accuracy")
    auc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc")
    rows.append({"模型": name, "准确率": acc.mean(), "AUC": auc.mean()})
pd.DataFrame(rows).round(3)

# %% md
## 4. 调参：`GridSearchCV`

模型有很多"超参数"（例如树的深度、森林里树的数量），需要我们自己设定。`GridSearchCV` 自动尝试所有组合，用交叉验证选最好的。

# %%
rf_pipe = Pipeline([("prep", preprocess), ("model", RandomForestClassifier(random_state=0, n_jobs=-1))])
param_grid = {
    "model__n_estimators": [100, 300],
    "model__max_depth": [3, 5, 8, None],
    "model__min_samples_leaf": [1, 3, 5],
}
search = GridSearchCV(rf_pipe, param_grid, cv=cv, scoring="roc_auc", n_jobs=-1)
search.fit(X_train, y_train)
print("最佳参数:", search.best_params_)
print("交叉验证 AUC:", round(search.best_score_, 3))

best = search.best_estimator_
best_proba = best.predict_proba(X_test)[:, 1]
print("测试集 AUC:", round(roc_auc_score(y_test, best_proba), 3),
      " 测试集准确率:", round(accuracy_score(y_test, best.predict(X_test)), 3))

# %% md
## 5. 选阈值：把业务成本放进来

默认阈值 0.5 不一定最好。**真实例子**：假设你是一家银行，模型预测"客户是否会违约"：

- 漏掉一个会违约的客户（FN）：损失 5,000 元
- 拒绝一个不会违约的客户（FP）：损失一笔生意的利润 500 元

这种情况下，宁可多拒绝一些人，阈值应该**调低**。下面用泰坦尼克号的模型演示方法（把"生还"想象成"违约"）：

# %%
thresholds = np.linspace(0.05, 0.95, 19)
cost_fn, cost_fp = 5000, 500
rows = []
for t in thresholds:
    p = (best_proba >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, p).ravel()
    rows.append({"阈值": t, "精确率": precision_score(y_test, p, zero_division=0),
                 "召回率": recall_score(y_test, p), "总成本": fn * cost_fn + fp * cost_fp})
th = pd.DataFrame(rows)
best_t = th.loc[th["总成本"].idxmin(), "阈值"]

fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
axes[0].plot(th["阈值"], th["精确率"], label="精确率")
axes[0].plot(th["阈值"], th["召回率"], label="召回率")
axes[0].set(xlabel="阈值", title="阈值越高：精确率↑ 召回率↓"); axes[0].legend()
axes[1].plot(th["阈值"], th["总成本"] / 1000, marker="o")
axes[1].axvline(best_t, color="red", linestyle="--")
axes[1].set(xlabel="阈值", ylabel="总成本（千元）", title=f"按成本计算，最佳阈值约为 {best_t:.2f}")
plt.show()

# %% md
## 6. 无监督学习：K-Means 聚类

**没有答案**的时候，可以让算法自己把数据分成几"簇"。

**真实场景**：营销团队想把客户分成几类，针对性地推送优惠。这里用企鹅数据演示（假装不知道物种，看算法能不能自己"发现"三种企鹅）。

K-Means 的步骤：随机放 K 个中心 → 每个点归到最近的中心 → 中心移到所属点的平均位置 → 重复直到稳定。

⚠️ K-Means 按**距离**分组，所以特征必须先**标准化**，否则数值大的特征（体重，几千克）会压倒数值小的特征（嘴峰深度，十几毫米）。

# %%
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

peng = sns.load_dataset("penguins").dropna()
features = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]
Xp = StandardScaler().fit_transform(peng[features])

inertia, sil = [], []
ks = range(2, 9)
for k in ks:
    km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(Xp)
    inertia.append(km.inertia_)
    sil.append(silhouette_score(Xp, km.labels_))

fig, axes = plt.subplots(1, 2, figsize=(13, 4))
axes[0].plot(ks, inertia, marker="o"); axes[0].set(xlabel="簇数 K", ylabel="簇内平方和", title="肘部法则：找'拐弯'的地方")
axes[1].plot(ks, sil, marker="o", color="tab:green"); axes[1].set(xlabel="簇数 K", ylabel="轮廓系数", title="轮廓系数：越高越好")
plt.show()

# %% md
两个指标都没有给出"明显的答案"：轮廓系数在 K=2 时最高（Gentoo vs 其他），肘部大致在 K=3。**选 K 不能只看指标，还要结合业务知识**——这里我们知道有 3 个物种，所以选 3。做客户分群时，常常会选一个"业务上好解释、好执行"的数字（比如 4–6 类）。

# %%
km3 = KMeans(n_clusters=3, n_init=10, random_state=0).fit(Xp)
peng["cluster"] = km3.labels_
print(pd.crosstab(peng["species"], peng["cluster"]))

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
sns.scatterplot(data=peng, x="flipper_length_mm", y="bill_depth_mm", hue="cluster", palette="Set2", ax=axes[0])
axes[0].set_title("K-Means 找到的 3 个簇（算法没看过物种标签）")
sns.scatterplot(data=peng, x="flipper_length_mm", y="bill_depth_mm", hue="species", ax=axes[1])
axes[1].set_title("真实物种")
plt.show()

# %% md
算法在**完全不知道物种**的情况下，把 Gentoo 完美地分了出来；Adelie 和 Chinstrap 体型接近，有不少混在一起——只靠这四个测量值，它们本来就不容易区分（看嘴峰长度会好一些）。在客户分群中，我们没有"真实答案"可以对照，就要靠**解读每个簇的特征**（各簇的平均值）来给它们起名字，比如"高价值低频客户"。

## 7. 从模型到应用：保存和调用

# %%
import joblib
joblib.dump(best, "titanic_model.joblib")
loaded = joblib.load("titanic_model.joblib")

def survival_chance(age, fare, sibsp, parch, pclass, sex, embarked, who, alone):
    row = pd.DataFrame([dict(age=age, fare=fare, sibsp=sibsp, parch=parch, pclass=pclass,
                             sex=sex, embarked=embarked, who=who, alone=alone)])
    return float(loaded.predict_proba(row)[0, 1])

print(f"头等舱 30 岁女性，独自出行: {survival_chance(30, 80, 0, 0, 1, 'female', 'C', 'woman', True):.0%}")
print(f"三等舱 25 岁男性，独自出行: {survival_chance(25, 8, 0, 0, 3, 'male', 'S', 'man', True):.0%}")
print(f"二等舱 6 岁男孩，和父母同行: {survival_chance(6, 30, 0, 2, 2, 'male', 'S', 'child', False):.0%}")

# %% md
这就是 AI 应用的雏形：**数据 → 模型 → 一个能被调用的函数**。真实产品里，这个函数会被放到网页、App 或者 API 后面（例如用 Flask、FastAPI、Streamlit），每天处理成千上万次请求。

### 负责任地使用模型

- **公平性**：如果模型用"性别"做决定（比如贷款审批），可能违法或不公平。特征选择要考虑伦理和法规。
- **数据会过时**：用 1912 年的数据训练的模型，不能用来预测今天的邮轮事故。
- **可解释性**：高风险决策（医疗、信贷、招聘）需要能解释"为什么"。

# %% md
---
## 🧪 课堂练习

### 练习 1：企鹅物种分类

用 `peng`（已去掉缺失），预测 `species`（三分类）：

1. 特征：四个测量值 + `island` + `sex`；`train_test_split(test_size=0.3, random_state=0, stratify=y)`；
2. 建 `Pipeline`：数值标准化、类别独热编码、`LogisticRegression(max_iter=1000)`；
3. 计算测试集准确率 `acc_peng`，画混淆矩阵。

# %%
# BEGIN SOLUTION
peng = sns.load_dataset("penguins").dropna()
num_p = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]
cat_p = ["island", "sex"]
Xp_tr, Xp_te, yp_tr, yp_te = train_test_split(peng[num_p + cat_p], peng["species"], test_size=0.3,
                                              random_state=0, stratify=peng["species"])
clf = Pipeline([("prep", ColumnTransformer([("num", StandardScaler(), num_p),
                                            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_p)])),
                ("model", LogisticRegression(max_iter=1000))]).fit(Xp_tr, yp_tr)
acc_peng = accuracy_score(yp_te, clf.predict(Xp_te))
ConfusionMatrixDisplay.from_estimator(clf, Xp_te, yp_te, cmap="Greens")
plt.show()
# END SOLUTION
print(acc_peng)

# %%
assert acc_peng > 0.95
print("✅ 练习 1 通过")

# %% md
### 练习 2：精确率与召回率

用本课的 `best_proba` 和 `y_test`，分别用阈值 0.3、0.5、0.7 计算精确率和召回率，存进 DataFrame `pr_table`（列：`threshold`、`precision`、`recall`）。随着阈值升高，两个指标怎么变化？

# %%
# BEGIN SOLUTION
pr_table = pd.DataFrame([{"threshold": t,
                          "precision": precision_score(y_test, (best_proba >= t).astype(int)),
                          "recall": recall_score(y_test, (best_proba >= t).astype(int))}
                         for t in [0.3, 0.5, 0.7]])
# END SOLUTION
pr_table.round(3)

# %%
assert pr_table["recall"].is_monotonic_decreasing and pr_table["precision"].iloc[2] >= pr_table["precision"].iloc[0]
print("✅ 练习 2 通过")

# %% md
### 练习 3：调一棵树

对决策树（`DecisionTreeClassifier(random_state=0)`）用 `GridSearchCV` 搜索 `max_depth` ∈ {2, 3, 4, 5, 6, 8, 10, None} 和 `min_samples_leaf` ∈ {1, 5, 10, 20}，评分用 `"accuracy"`，5 折。存最佳参数 `tree_best_params` 和交叉验证分数 `tree_best_score`。它比随机森林好还是差？

# %%
# BEGIN SOLUTION
tree_search = GridSearchCV(Pipeline([("prep", preprocess), ("model", DecisionTreeClassifier(random_state=0))]),
                           {"model__max_depth": [2, 3, 4, 5, 6, 8, 10, None],
                            "model__min_samples_leaf": [1, 5, 10, 20]},
                           cv=cv, scoring="accuracy", n_jobs=-1).fit(X_train, y_train)
tree_best_params, tree_best_score = tree_search.best_params_, tree_search.best_score_
# END SOLUTION
print(tree_best_params, round(tree_best_score, 3))

# %%
assert 0.75 < tree_best_score < 0.9
print("✅ 练习 3 通过")

# %% md
---
## 📝 课后作业

### 作业 1：客户流失预测（60 分）

电信公司最关心的问题之一：**哪些客户会流失（取消服务）？** 这里使用 IBM 公开的电信客户流失示例数据（约 7,000 名客户，包含合同类型、月费、使用时长、各项服务等，`Churn` 列为是否流失）：

```python
churn = pd.read_csv("https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv")
```

1. 数据体检和清洗（提示：`TotalCharges` 是文本，有空格需要处理；`customerID` 不能当特征）；
2. EDA：流失率是多少？画图看 `Contract`、`tenure`、`MonthlyCharges`、`InternetService` 和流失的关系；
3. 建立至少 3 个模型（基准、逻辑回归、随机森林），用分层 5 折交叉验证比较 AUC；
4. 调参后在测试集上报告：混淆矩阵、精确率、召回率、AUC；
5. 业务问题：挽留一个客户的优惠成本是 50 美元，失去一个客户损失 500 美元。选择最佳阈值，计算模型能帮公司省多少钱（和"什么都不做"比较）；
6. 用随机森林的特征重要性或逻辑回归的系数，给业务部门写 3 条可执行的建议。

# %%
# BEGIN SOLUTION
URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
churn = pd.read_csv(URL)
churn["TotalCharges"] = pd.to_numeric(churn["TotalCharges"].str.strip(), errors="coerce")
yc = (churn["Churn"] == "Yes").astype(int)
Xc = churn.drop(columns=["customerID", "Churn"])
print("流失率:", yc.mean().round(3))
num_c = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]
cat_c = [c for c in Xc.columns if c not in num_c]
prep_c = ColumnTransformer([
    ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num_c),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_c)])
Xc_tr, Xc_te, yc_tr, yc_te = train_test_split(Xc, yc, test_size=0.25, random_state=0, stratify=yc)
for name, est in {"基准": DummyClassifier(), "逻辑回归": LogisticRegression(max_iter=2000),
                  "随机森林": RandomForestClassifier(n_estimators=300, min_samples_leaf=5, random_state=0, n_jobs=-1)}.items():
    s = cross_val_score(Pipeline([("p", prep_c), ("m", est)]), Xc_tr, yc_tr, cv=cv, scoring="roc_auc")
    print(f"{name}: AUC {s.mean():.3f}")
lr_c = Pipeline([("p", prep_c), ("m", LogisticRegression(max_iter=2000))]).fit(Xc_tr, yc_tr)
pc = lr_c.predict_proba(Xc_te)[:, 1]
print("测试 AUC:", round(roc_auc_score(yc_te, pc), 3))
costs = []
for t in np.linspace(0.05, 0.9, 18):
    act = pc >= t
    cost = act.sum() * 50 + ((~act) & (yc_te == 1)).sum() * 500
    costs.append((t, cost))
t_best, c_best = min(costs, key=lambda x: x[1])
print(f"最佳阈值 {t_best:.2f}，成本 {c_best}，什么都不做的成本 {yc_te.sum() * 500}，全部挽留的成本 {len(yc_te) * 50}")
# 讲评：挽留成本远低于流失损失时，最佳阈值会很低（几乎对所有人都发优惠）；可以让学生试试把挽留成本改成 150 美元
# END SOLUTION

# %% md
> 说明：如果这个网址在你的网络环境下打不开，可以在 Kaggle 搜索 "Telco Customer Churn" 下载同名 CSV 后上传到 Colab。

### 作业 2：期末项目计划书（40 分）

下节课是期末项目展示。请提交一份项目计划书（Markdown，写在笔记本里）：

1. 研究问题（1–2 个，具体可回答）；
2. 数据来源（链接）和数据说明；
3. 计划用到的方法：清洗、分析、可视化、（可选）建模；
4. 预期的图表（至少 4 张，描述每张图要回答什么）；
5. 可能遇到的困难和应对办法。

# %% md
---
## 本课小结

- 分类：逻辑回归（输出概率）、决策树（易解释）、随机森林（通常更准）；`stratify=y` 分层划分。
- 评估：先和基准比；混淆矩阵 → 精确率（报得准）、召回率（找得全）、F1、AUC；不平衡数据别只看准确率。
- Pipeline：`SimpleImputer` + 编码 + 模型，防止数据泄漏；`GridSearchCV` 调参。
- 阈值要根据业务成本选择。
- 无监督：K-Means 先标准化；用肘部法则和轮廓系数选 K；靠解读簇的特征来命名。
- 应用：`joblib` 保存模型 → 封装成函数 → 放进产品；注意公平、时效和可解释性。

**下节课预告**：期末项目展示。

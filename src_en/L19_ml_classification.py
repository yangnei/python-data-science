# %% md
# Lesson 19: Intro to Machine Learning II — Classification, Model Evaluation and Clustering

**Learning goals**: by the end of this lesson you should be able to

1. Solve classification problems with logistic regression, decision trees and random forests, and understand "predicted probabilities" and "thresholds";
2. Read a confusion matrix, compute and explain accuracy, precision, recall, F1 and ROC-AUC, and know when accuracy is misleading;
3. Chain missing-value imputation, encoding and a model with `Pipeline`, and tune it with `GridSearchCV`;
4. Choose a classification threshold based on business costs;
5. Cluster without labels using K-Means, choosing the number of clusters with the silhouette score and the "elbow method";
6. Save a trained model and turn it into a callable function.

**Class pacing (about 2 hours)**: a first classifier 20 min → evaluation metrics 30 min → tuning and thresholds 20 min → clustering 20 min → in-class exercises 30 min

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
## 1. A classification problem: who survived the Titanic?

We have analyzed this data from many angles in Lessons 7–17. Now a different question: **given a passenger's details, can a model predict whether they survived?**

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
`stratify=y`: keeps the share of "survived / died" in the training and test sets the same as in the original data (stratified sampling); recommended for classification problems.

### The preprocessing pipeline: imputation + encoding

In Lesson 12 we filled in missing `age` values by hand. In machine learning, **imputation belongs inside the Pipeline too**, so the median used for filling is computed from the training set only, avoiding data leakage.

# %%
preprocess = ColumnTransformer([
    ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num_cols),
    ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                          OneHotEncoder(handle_unknown="ignore")), cat_cols),
])

logreg = Pipeline([("prep", preprocess), ("model", LogisticRegression(max_iter=1000))])
logreg.fit(X_train, y_train)

pred = logreg.predict(X_test)
proba = logreg.predict_proba(X_test)[:, 1]          # predicted probability of "survived"
pd.DataFrame({"actual": y_test.values[:8], "predicted": pred[:8], "p_survive": proba[:8].round(3)})

# %% md
Despite its name, **logistic regression** is a classification model: it outputs a **probability** between 0 and 1, and by default a probability ≥ 0.5 is classed as 1.

## 2. Evaluating classification models

### 2.1 Start with a baseline

# %%
dummy = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
print("Baseline (always guess 'died') accuracy:", round(accuracy_score(y_test, dummy.predict(X_test)), 3))
print("Logistic regression accuracy:           ", round(accuracy_score(y_test, pred), 3))

# %% md
"Always guess died" already gets 62% accuracy! So **accuracy must be compared with a baseline**.

### 2.2 The confusion matrix

|  | Predicted: died (0) | Predicted: survived (1) |
|---|---|---|
| **Actual: died (0)** | TN true negative ✔ | FP false positive (false alarm) |
| **Actual: survived (1)** | FN false negative (miss) | TP true positive ✔ |

# %%
fig, ax = plt.subplots(figsize=(5, 4))
ConfusionMatrixDisplay.from_predictions(y_test, pred, display_labels=["Died", "Survived"], cmap="Blues", ax=ax)
ax.set(xlabel="Predicted", ylabel="Actual", title="Confusion matrix of the logistic regression")
plt.show()

# %% md
### 2.3 Precision, recall, F1

- **Accuracy** = (TP + TN) / all: how many guesses were right overall
- **Precision** = TP / (TP + FP): **of those predicted 1, how many really are 1** (how accurate the "alarms" are)
- **Recall** = TP / (TP + FN): **of those that really are 1, how many were found** (how many "slip through the net")
- **F1** = the harmonic mean of precision and recall

**Which matters more depends on the business**:

| Scenario | Bigger worry | Focus on |
|---|---|---|
| Cancer screening | Missing a case (FN) | Recall |
| Spam filtering | Flagging a normal email as spam (FP) | Precision |
| Credit card fraud detection | Both, and fraud is rare | F1, AUC |

# %%
print(classification_report(y_test, pred, target_names=["Died", "Survived"], digits=3))

# %% md
### 2.4 Accuracy can lie: imbalanced data

**A real scenario**: credit card fraud is only 0.1% of transactions. A model that "always predicts no fraud" is 99.9% accurate but catches no fraud at all; its recall is 0.

# %%
rng = np.random.default_rng(0)
y_fraud = (rng.random(10_000) < 0.01).astype(int)          # 1% are fraud
always_no = np.zeros_like(y_fraud)
print("Accuracy:", accuracy_score(y_fraud, always_no), " recall:", recall_score(y_fraud, always_no))

# %% md
### 2.5 The ROC curve and AUC

Move the threshold from 1 down to 0, record the "true positive rate (recall)" and the "false positive rate" at each threshold, and plot them: that's the ROC curve. **AUC** (area under the curve) measures how well the model "ranks positives ahead of negatives": 0.5 = random guessing, 1 = perfect. AUC doesn't depend on the choice of threshold.

# %%
fig, ax = plt.subplots(figsize=(6, 5))
RocCurveDisplay.from_predictions(y_test, proba, name="Logistic regression", ax=ax)
ax.plot([0, 1], [0, 1], "k--", label="Random guess (AUC = 0.5)")
ax.set(title="ROC curve", xlabel="False positive rate", ylabel="True positive rate (recall)")
ax.legend()
plt.show()
print("AUC =", round(roc_auc_score(y_test, proba), 3))

# %% md
## 3. More models: decision trees and random forests

### 3.1 Decision trees: the easiest model to explain

# %%
tree = Pipeline([("prep", preprocess), ("model", DecisionTreeClassifier(max_depth=3, random_state=0))])
tree.fit(X_train, y_train)
names = tree.named_steps["prep"].get_feature_names_out()

fig, ax = plt.subplots(figsize=(18, 7))
plot_tree(tree.named_steps["model"], feature_names=names, class_names=["Died", "Survived"],
          filled=True, rounded=True, fontsize=9, ax=ax)
plt.show()

# %% md
Reading the tree: from the top down, each node is a "yes/no" question. The first question is almost always "is this an adult man?", exactly matching our EDA conclusions.

### 3.2 Comparing several models with cross-validation

# %%
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
models = {
    "Baseline": DummyClassifier(strategy="most_frequent"),
    "Logistic regression": LogisticRegression(max_iter=1000),
    "Decision tree (depth 3)": DecisionTreeClassifier(max_depth=3, random_state=0),
    "Decision tree (unlimited depth)": DecisionTreeClassifier(random_state=0),
    "Random forest": RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=-1),
}
rows = []
for name, est in models.items():
    pipe = Pipeline([("prep", preprocess), ("model", est)])
    acc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="accuracy")
    auc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc")
    rows.append({"model": name, "accuracy": acc.mean(), "AUC": auc.mean()})
pd.DataFrame(rows).round(3)

# %% md
## 4. Tuning: `GridSearchCV`

Models have many "hyperparameters" (such as tree depth or the number of trees in a forest) that we set ourselves. `GridSearchCV` tries every combination automatically and picks the best with cross-validation.

# %%
rf_pipe = Pipeline([("prep", preprocess), ("model", RandomForestClassifier(random_state=0, n_jobs=-1))])
param_grid = {
    "model__n_estimators": [100, 300],
    "model__max_depth": [3, 5, 8, None],
    "model__min_samples_leaf": [1, 3, 5],
}
search = GridSearchCV(rf_pipe, param_grid, cv=cv, scoring="roc_auc", n_jobs=-1)
search.fit(X_train, y_train)
print("Best parameters:", search.best_params_)
print("Cross-validated AUC:", round(search.best_score_, 3))

best = search.best_estimator_
best_proba = best.predict_proba(X_test)[:, 1]
print("Test AUC:", round(roc_auc_score(y_test, best_proba), 3),
      " test accuracy:", round(accuracy_score(y_test, best.predict(X_test)), 3))

# %% md
## 5. Choosing a threshold: bringing in business costs

The default threshold of 0.5 isn't necessarily best. **A real example**: suppose you're a bank and the model predicts "will the customer default?":

- Missing a customer who will default (FN): a loss of $5,000
- Rejecting a customer who wouldn't default (FP): the lost profit of one deal, $500

Here it's better to reject a few more people, so the threshold should be **lowered**. Below we demonstrate the method with the Titanic model (imagine "survived" means "defaulted"):

# %%
thresholds = np.linspace(0.05, 0.95, 19)
cost_fn, cost_fp = 5000, 500
rows = []
for t in thresholds:
    p = (best_proba >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, p).ravel()
    rows.append({"threshold": t, "precision": precision_score(y_test, p, zero_division=0),
                 "recall": recall_score(y_test, p), "total_cost": fn * cost_fn + fp * cost_fp})
th = pd.DataFrame(rows)
best_t = th.loc[th["total_cost"].idxmin(), "threshold"]

fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
axes[0].plot(th["threshold"], th["precision"], label="Precision")
axes[0].plot(th["threshold"], th["recall"], label="Recall")
axes[0].set(xlabel="Threshold", title="Higher threshold: precision ↑ recall ↓"); axes[0].legend()
axes[1].plot(th["threshold"], th["total_cost"] / 1000, marker="o")
axes[1].axvline(best_t, color="red", linestyle="--")
axes[1].set(xlabel="Threshold", ylabel="Total cost ($ thousands)", title=f"By cost, the best threshold is about {best_t:.2f}")
plt.show()

# %% md
## 6. Unsupervised learning: K-Means clustering

When there is **no answer**, you can let the algorithm split the data into "clusters" by itself.

**A real scenario**: a marketing team wants to split customers into a few groups for targeted offers. Here we demonstrate with the penguin data (pretending we don't know the species, to see whether the algorithm "discovers" the three species by itself).

K-Means steps: place K centres at random → assign each point to the nearest centre → move each centre to the mean of its points → repeat until stable.

⚠️ K-Means groups by **distance**, so features must be **standardized** first; otherwise features with large numbers (body mass, thousands of grams) swamp features with small numbers (bill depth, a dozen-odd millimetres).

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
axes[0].plot(ks, inertia, marker="o"); axes[0].set(xlabel="Number of clusters K", ylabel="Within-cluster sum of squares", title="Elbow method: look for the 'bend'")
axes[1].plot(ks, sil, marker="o", color="tab:green"); axes[1].set(xlabel="Number of clusters K", ylabel="Silhouette score", title="Silhouette score: higher is better")
plt.show()

# %% md
Neither metric gives an "obvious answer": the silhouette score is highest at K=2 (Gentoo vs the rest), and the elbow is roughly at K=3. **Choosing K takes business knowledge as well as metrics**: here we know there are 3 species, so we pick 3. For customer segmentation, people often pick a number that is "easy to explain and act on" (say 4–6 groups).

# %%
km3 = KMeans(n_clusters=3, n_init=10, random_state=0).fit(Xp)
peng["cluster"] = km3.labels_
print(pd.crosstab(peng["species"], peng["cluster"]))

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
sns.scatterplot(data=peng, x="flipper_length_mm", y="bill_depth_mm", hue="cluster", palette="Set2", ax=axes[0])
axes[0].set_title("The 3 clusters K-Means found (the algorithm never saw the species labels)")
sns.scatterplot(data=peng, x="flipper_length_mm", y="bill_depth_mm", hue="species", ax=axes[1])
axes[1].set_title("Actual species")
plt.show()

# %% md
Knowing **nothing about species**, the algorithm separated Gentoo perfectly; Adelie and Chinstrap are similar in size and a good number are mixed together. With only these four measurements they are genuinely hard to tell apart (bill length helps somewhat). In customer segmentation there is no "right answer" to compare against, so you name the clusters by **interpreting each cluster's characteristics** (the cluster averages), e.g. "high-value, low-frequency customers".

## 7. From model to application: saving and calling

# %%
import joblib
joblib.dump(best, "titanic_model.joblib")
loaded = joblib.load("titanic_model.joblib")

def survival_chance(age, fare, sibsp, parch, pclass, sex, embarked, who, alone):
    row = pd.DataFrame([dict(age=age, fare=fare, sibsp=sibsp, parch=parch, pclass=pclass,
                             sex=sex, embarked=embarked, who=who, alone=alone)])
    return float(loaded.predict_proba(row)[0, 1])

print(f"First-class woman aged 30, travelling alone: {survival_chance(30, 80, 0, 0, 1, 'female', 'C', 'woman', True):.0%}")
print(f"Third-class man aged 25, travelling alone: {survival_chance(25, 8, 0, 0, 3, 'male', 'S', 'man', True):.0%}")
print(f"Second-class boy aged 6, with his parents: {survival_chance(6, 30, 0, 2, 2, 'male', 'S', 'child', False):.0%}")

# %% md
This is the embryo of an AI application: **data → model → a function that can be called**. In a real product the function would sit behind a web page, an app or an API (built with Flask, FastAPI or Streamlit, for example), handling thousands of requests a day.

### Using models responsibly

- **Fairness**: if a model makes decisions based on "sex" (say, for loan approval), that may be illegal or unfair. Choose features with ethics and regulations in mind.
- **Data goes stale**: a model trained on 1912 data can't predict today's cruise-ship accidents.
- **Explainability**: high-stakes decisions (medicine, credit, hiring) need to be able to explain "why".

# %% md
---
## 🧪 In-class exercises

### Exercise 1: Classifying penguin species

Using `peng` (missing values already removed), predict `species` (three classes):

1. Features: the four measurements + `island` + `sex`; `train_test_split(test_size=0.3, random_state=0, stratify=y)`;
2. Build a `Pipeline`: standardize numbers, one-hot encode categories, `LogisticRegression(max_iter=1000)`;
3. Compute the test accuracy `acc_peng` and draw the confusion matrix.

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
print("✅ Exercise 1 passed")

# %% md
### Exercise 2: Precision and recall

Using this lesson's `best_proba` and `y_test`, compute precision and recall at thresholds 0.3, 0.5 and 0.7, and store them in a DataFrame `pr_table` (columns: `threshold`, `precision`, `recall`). How do the two metrics change as the threshold rises?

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
print("✅ Exercise 2 passed")

# %% md
### Exercise 3: Tuning a tree

For a decision tree (`DecisionTreeClassifier(random_state=0)`), use `GridSearchCV` to search `max_depth` ∈ {2, 3, 4, 5, 6, 8, 10, None} and `min_samples_leaf` ∈ {1, 5, 10, 20}, scoring with `"accuracy"`, 5 folds. Store the best parameters as `tree_best_params` and the cross-validated score as `tree_best_score`. Is it better or worse than the random forest?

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
print("✅ Exercise 3 passed")

# %% md
---
## 📝 Homework

### Homework 1: Predicting customer churn (60 points)

One of a telecom company's biggest questions: **which customers will churn (cancel their service)?** We use IBM's public telco churn sample data (about 7,000 customers, with contract type, monthly charges, tenure, services and more; the `Churn` column says whether they left):

```python
churn = pd.read_csv("https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv")
```

1. Check-up and cleaning (hint: `TotalCharges` is text and contains spaces that need handling; `customerID` must not be a feature);
2. EDA: what is the churn rate? Plot how `Contract`, `tenure`, `MonthlyCharges` and `InternetService` relate to churn;
3. Build at least 3 models (baseline, logistic regression, random forest) and compare AUC with stratified 5-fold cross-validation;
4. After tuning, report on the test set: confusion matrix, precision, recall, AUC;
5. Business question: a retention offer costs $50 per customer, and losing a customer costs $500. Choose the best threshold and compute how much the model saves the company (compared with "doing nothing");
6. Using the random forest's feature importances or the logistic regression's coefficients, write 3 actionable recommendations for the business team.

# %%
# BEGIN SOLUTION
URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
churn = pd.read_csv(URL)
churn["TotalCharges"] = pd.to_numeric(churn["TotalCharges"].str.strip(), errors="coerce")
yc = (churn["Churn"] == "Yes").astype(int)
Xc = churn.drop(columns=["customerID", "Churn"])
print("Churn rate:", yc.mean().round(3))
num_c = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]
cat_c = [c for c in Xc.columns if c not in num_c]
prep_c = ColumnTransformer([
    ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num_c),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_c)])
Xc_tr, Xc_te, yc_tr, yc_te = train_test_split(Xc, yc, test_size=0.25, random_state=0, stratify=yc)
for name, est in {"Baseline": DummyClassifier(), "Logistic regression": LogisticRegression(max_iter=2000),
                  "Random forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=5, random_state=0, n_jobs=-1)}.items():
    s = cross_val_score(Pipeline([("p", prep_c), ("m", est)]), Xc_tr, yc_tr, cv=cv, scoring="roc_auc")
    print(f"{name}: AUC {s.mean():.3f}")
lr_c = Pipeline([("p", prep_c), ("m", LogisticRegression(max_iter=2000))]).fit(Xc_tr, yc_tr)
pc = lr_c.predict_proba(Xc_te)[:, 1]
print("Test AUC:", round(roc_auc_score(yc_te, pc), 3))
costs = []
for t in np.linspace(0.05, 0.9, 18):
    act = pc >= t
    cost = act.sum() * 50 + ((~act) & (yc_te == 1)).sum() * 500
    costs.append((t, cost))
t_best, c_best = min(costs, key=lambda x: x[1])
print(f"Best threshold {t_best:.2f}, cost {c_best}; cost of doing nothing {yc_te.sum() * 500}; cost of retaining everyone {len(yc_te) * 50}")
# Discussion: when retention costs far less than a lost customer, the best threshold is very low (send offers to almost everyone); have students try a retention cost of $150
# END SOLUTION

# %% md
> Note: if this URL doesn't open on your network, search Kaggle for "Telco Customer Churn", download the CSV of the same name and upload it to Colab.

### Homework 2: Final project proposal (40 points)

Next lesson is the final project presentation. Hand in a project proposal (Markdown, written in the notebook):

1. Research question(s) (1–2, specific and answerable);
2. Data source (link) and a description of the data;
3. Planned methods: cleaning, analysis, visualization, (optional) modeling;
4. Expected charts (at least 4, describing what each one answers);
5. Difficulties you might meet and how you'll handle them.

# %% md
---
## Lesson summary

- Classification: logistic regression (outputs probabilities), decision trees (easy to explain), random forests (usually more accurate); split with `stratify=y`.
- Evaluation: compare with a baseline first; confusion matrix → precision (alarms are accurate), recall (finds them all), F1, AUC; don't rely on accuracy alone with imbalanced data.
- Pipeline: `SimpleImputer` + encoding + model, preventing data leakage; tune with `GridSearchCV`.
- Choose the threshold based on business costs.
- Unsupervised: standardize before K-Means; choose K with the elbow method and silhouette score; name clusters by interpreting their characteristics.
- Application: save the model with `joblib` → wrap it in a function → put it in a product; mind fairness, staleness and explainability.

**Next lesson**: Final project presentations.

# %% md
# Lesson 18: Intro to Machine Learning I — scikit-learn and Regression

**Learning goals**: by the end of this lesson you should be able to

1. Explain what machine learning is, and tell supervised learning (regression, classification) from unsupervised learning;
2. Master scikit-learn's uniform workflow: **prepare X / y → split into training and test sets → `fit` → `predict` → evaluate**;
3. Evaluate regression models with MAE, RMSE and R², and compare them against a "baseline model";
4. Handle categorical features (one-hot encoding) and numeric features (standardization) with `Pipeline` and `ColumnTransformer`;
5. Understand overfitting, and compare linear regression, polynomial regression, decision trees and random forests with cross-validation;
6. Interpret models: linear regression coefficients and random forest feature importances.

**Class pacing (about 2 hours)**: concepts 15 min → a first model 25 min → feature handling and Pipeline 25 min → overfitting and cross-validation 20 min → in-class exercises 35 min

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
## 1. What is machine learning?

Traditional programming: people write rules → the computer executes them.
Machine learning: give the computer **lots of examples (data)**, let it **find the rules itself (a model)**, then use those rules to predict new cases.

| Type | Is there an "answer"? | Task | Examples |
|---|---|---|---|
| **Supervised learning · regression** | Yes, a number | Predict how much | House prices, taxi fares, sales, fuel economy |
| **Supervised learning · classification** | Yes, a category | Predict which class | Loan default, spam or not, penguin species |
| **Unsupervised learning** | No | Find structure | Customer segmentation, anomaly detection |

Terms:

- **Features `X`**: the inputs used to predict, e.g. a diamond's carat, cut and colour
- **Target `y`**: the value to predict, e.g. the price
- **Training (fit)**: letting the model learn from data
- **Prediction (predict)**: giving answers for new data

### Why split into a "training set" and a "test set"?

If the model is trained and tested on the same data, it can "memorize the answers" and score unrealistically well. So we hold back part of the data (usually 20%–30%) that **the model never sees**, and use it at the end to check how the model really does on new data, just as a final exam shouldn't reuse the homework questions.

## 2. A first model: predicting diamond prices

**Business scenario**: you work at a second-hand jewellery platform. Sellers upload a diamond's specs (carat, cut, colour, clarity, dimensions), and the platform should automatically suggest a **price**.

# %%
diamonds = sns.load_dataset("diamonds")
print(diamonds.shape)
diamonds.head()

# %% md
Start with a single feature, `carat`, and build the simplest linear regression: `price ≈ a + b × carat`.

# %%
X = diamonds[["carat"]]          # note: X must be 2-D (a DataFrame or an (n, 1) array)
y = diamonds["price"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(X_train.shape, X_test.shape)

model = LinearRegression()
model.fit(X_train, y_train)
print(f"price ≈ {model.intercept_:.0f} + {model.coef_[0]:.0f} × carat")

pred = model.predict(X_test)
print(pred[:5].round(0), y_test.values[:5])

# %% md
## 3. Evaluating regression models

| Metric | Meaning | Interpretation |
|---|---|---|
| **MAE** mean absolute error | How far off predictions are on average | "Off by $1,000 on average"; same units as y, the easiest to understand |
| **RMSE** root mean squared error | Penalizes large errors more | Same units as y; larger than MAE means some predictions are way off |
| **R²** coefficient of determination | Share of the variation the model explains | 1 is perfect, 0 equals "always guess the mean"; can be negative |

**Always compare against a baseline**: how well does the dumbest model, "always predict the training set's average price", do?

# %%
def evaluate(name, y_true, y_pred):
    return {"model": name,
            "MAE": mean_absolute_error(y_true, y_pred),
            "RMSE": mean_squared_error(y_true, y_pred) ** 0.5,
            "R²": r2_score(y_true, y_pred)}

baseline = DummyRegressor(strategy="mean").fit(X_train, y_train)
results = [evaluate("Baseline: guess the mean", y_test, baseline.predict(X_test)),
           evaluate("Linear regression (carat)", y_test, pred)]
pd.DataFrame(results).round(3)

# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
sample = X_test.assign(price=y_test, pred=pred).sample(3000, random_state=0)
axes[0].scatter(sample["carat"], sample["price"], s=5, alpha=0.3, label="Actual price")
xs = np.linspace(0, 3.5, 100)
axes[0].plot(xs, model.predict(pd.DataFrame({"carat": xs})), color="red", label="Model")
axes[0].set(xlabel="Carat", ylabel="Price", title="A straight line can't fit a curved relationship", ylim=(-2000, 20000))
axes[0].legend()
axes[1].scatter(sample["price"], sample["pred"], s=5, alpha=0.3)
axes[1].plot([0, 19000], [0, 19000], color="red", linestyle="--")
axes[1].set(xlabel="Actual price", ylabel="Predicted price", title="Predicted vs actual (closer to the red line is better)")
plt.show()

# %% md
**Problem**: small diamonds get **negative prices**! The relationship between price and carat is curved (roughly exponential / power law).

**One solution**: take the log of the price. In Lesson 16 we saw that `log(price)` and `log(carat)` are almost a straight line.

# %%
Xl_train, Xl_test = np.log(X_train), np.log(X_test)
log_model = LinearRegression().fit(Xl_train, np.log(y_train))
pred_log = np.exp(log_model.predict(Xl_test))           # predict, then convert back to the original units
results.append(evaluate("Linear regression (log carat → log price)", y_test, pred_log))
pd.DataFrame(results).round(3)

# %% md
A simple transformation and MAE drops sharply. **Understanding the data (plot it!) often helps more than switching to a fancier model**.

## 4. Using more features: what about categorical variables?

`cut`, `color` and `clarity` are text categories, but models only understand numbers. The usual approach is **one-hot encoding**: each category becomes a 0/1 column.

| color | → | color_E | color_F | color_G | … |
|---|---|---|---|---|---|
| E | | 1 | 0 | 0 | |
| G | | 0 | 0 | 1 | |

# %%
pd.get_dummies(diamonds[["color"]].head(), dtype=int)

# %% md
### `Pipeline` + `ColumnTransformer`: packaging preprocessing with the model

Hand-written `get_dummies` is error-prone (for example, when the test set has a category the training set never saw). scikit-learn recommends **chaining the preprocessing steps and the model into one pipeline**:

```
raw data ──► ColumnTransformer ──┬── numeric columns: log, standardize
                                 └── categorical columns: one-hot encode
                                          │
                                          ▼
                                     regression model ──► predictions
```

Benefits: `fit` learns the preprocessing parameters from the training set only (avoiding "data leakage"), and `predict` automatically applies the same processing to new data.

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
results.append(evaluate("Linear regression (all features, log price)", y_test, pred_full))
pd.DataFrame(results).round(3)

# %% md
### Interpreting the linear model's coefficients

Because the target is `log(price)`, a coefficient can be read roughly as "the percentage change in price": a coefficient of 0.10 ≈ about 10% more expensive.

# %%
feature_names = lin_full.named_steps["prep"].get_feature_names_out()
coef = pd.Series(lin_full.named_steps["model"].coef_, index=feature_names)
color_coef = coef[coef.index.str.startswith("cat__color")].sort_values()
clarity_coef = coef[coef.index.str.startswith("cat__clarity")].sort_values()

fig, axes = plt.subplots(1, 2, figsize=(14, 4))
color_coef.plot(kind="barh", ax=axes[0], color="tab:blue")
axes[0].set_title("Colour: D is best, J is worst (other things being equal)")
clarity_coef.plot(kind="barh", ax=axes[1], color="tab:green")
axes[1].set_title("Clarity: IF is best, I1 is worst")
plt.tight_layout(); plt.show()

# %% md
Now the coefficients make sense: **with carat and everything else held equal**, better colour and clarity mean a higher price. This resolves the "better cut, lower price" paradox from Lessons 16 and 17: the model **controls for** the effect of carat.

## 5. Overfitting and model complexity

**Overfitting**: the model "memorizes" the noise in the training data too, doing well on the training set and badly on new data.

A fuel-economy example: the higher the polynomial degree, the smaller the training error, but the test error first falls and then rises:

# %%
from sklearn.preprocessing import PolynomialFeatures

mpg = sns.load_dataset("mpg").dropna()
Xm, ym = mpg[["horsepower"]], mpg["mpg"]
Xm_tr, Xm_te, ym_tr, ym_te = train_test_split(Xm, ym, test_size=0.3, random_state=1)

rows = []
for deg in [1, 2, 3, 5, 10, 15]:
    m = make_pipeline(StandardScaler(), PolynomialFeatures(deg), LinearRegression()).fit(Xm_tr, ym_tr)
    rows.append({"degree": deg,
                 "train MAE": mean_absolute_error(ym_tr, m.predict(Xm_tr)),
                 "test MAE": mean_absolute_error(ym_te, m.predict(Xm_te))})
curve = pd.DataFrame(rows)
print(curve.round(2))

fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(curve["degree"], curve["train MAE"], marker="o", label="Training set")
ax.plot(curve["degree"], curve["test MAE"], marker="o", label="Test set")
ax.set(xlabel="Polynomial degree (model complexity)", ylabel="MAE (mpg)", title="A moderate degree works best; too high and the model becomes unstable and the test error shoots up")
ax.legend(); plt.show()

# %% md
## 6. Cross-validation: a more reliable evaluation

A single train / test split is affected by "luck". **K-fold cross-validation**: split the training data into K parts, take turns using 1 part for validation and the rest for training, and average the K scores.

```
Round 1: [valid][train][train][train][train]
Round 2: [train][valid][train][train][train]
...
Round 5: [train][train][train][train][valid]
```

**The final test set is used only once, at the very end**, to report the model's real performance.

# %%
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

# To keep class quick, cross-validate on 10,000 training rows
X_cv, y_cv = X_train.sample(10_000, random_state=0), np.log(y_train.sample(10_000, random_state=0))
candidates = {
    "Linear regression": LinearRegression(),
    "Decision tree (depth 5)": DecisionTreeRegressor(max_depth=5, random_state=0),
    "Decision tree (unlimited depth)": DecisionTreeRegressor(random_state=0),
    "Random forest": RandomForestRegressor(n_estimators=100, min_samples_leaf=2, n_jobs=-1, random_state=0),
}
cv = KFold(n_splits=5, shuffle=True, random_state=0)
cv_rows = []
for name, est in candidates.items():
    pipe = Pipeline([("prep", preprocess), ("model", est)])
    scores = cross_val_score(pipe, X_cv, y_cv, cv=cv, scoring="neg_mean_absolute_error")
    cv_rows.append({"model": name, "CV MAE (log price)": -scores.mean(), "std": scores.std()})
pd.DataFrame(cv_rows).round(4)

# %% md
- **Decision tree**: like a game of "20 questions", repeatedly splitting the data on features; with unlimited depth it overfits easily;
- **Random forest**: trains many different trees and averages them ("the wisdom of crowds"), usually far more stable than one tree.

Train the random forest on all the training data, then evaluate once on the test set:

# %%
rf = Pipeline([("prep", preprocess),
               ("model", RandomForestRegressor(n_estimators=100, min_samples_leaf=2, n_jobs=-1, random_state=0))])
rf.fit(X_train, np.log(y_train))
pred_rf = np.exp(rf.predict(X_test))
results.append(evaluate("Random forest (all features)", y_test, pred_rf))
pd.DataFrame(results).round(3)

# %% md
### Feature importance

# %%
imp = pd.Series(rf.named_steps["model"].feature_importances_,
                index=rf.named_steps["prep"].get_feature_names_out()).sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(8, 5))
imp.head(12).sort_values().plot(kind="barh", ax=ax)
ax.set_title("Dimensions and carat determine most of the price")
plt.show()

# %% md
### Using the model as a "product": pricing new diamonds

# %%
new_diamonds = pd.DataFrame({
    "carat": [0.5, 1.0, 1.0, 2.1], "cut": ["Ideal", "Premium", "Fair", "Very Good"],
    "color": ["E", "G", "J", "H"], "clarity": ["VS1", "SI1", "I1", "VS2"],
    "depth": [61.8, 62.0, 64.5, 61.5], "table": [56, 58, 60, 57],
    "x": [5.1, 6.4, 6.2, 8.2], "y": [5.1, 6.4, 6.1, 8.2], "z": [3.15, 3.97, 3.97, 5.04],
})
new_diamonds["suggested_price"] = np.exp(rf.predict(new_diamonds)).round(-1)
new_diamonds

# %% md
---
## 🧪 In-class exercises

### Exercise 1: Predicting fuel economy

Use the `mpg` data to predict `mpg`:

1. Features: `cylinders`, `displacement`, `horsepower`, `weight`, `acceleration`, `model_year` (numeric) and `origin` (categorical);
2. `train_test_split(test_size=0.25, random_state=0)`;
3. Build a `Pipeline`: `StandardScaler` for numeric columns, `OneHotEncoder` for categorical columns, and a `LinearRegression` model;
4. Compute the test MAE `mae_lin` and R² `r2_lin`, and compare with the "guess the mean" baseline `mae_base`.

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
print(f"Linear regression MAE={mae_lin:.2f}, R²={r2_lin:.3f}; baseline MAE={mae_base:.2f}")

# %%
assert mae_lin < 3 and r2_lin > 0.75 and mae_base > 5
print("✅ Exercise 1 passed")

# %% md
### Exercise 2: Try another model

Building on Exercise 1, switch the model to `RandomForestRegressor(n_estimators=200, random_state=0)` and use 5-fold cross-validation (on the training set, `scoring="neg_mean_absolute_error"`) to compare the MAE of linear regression and the random forest, as `cv_lin` and `cv_rf` (positive numbers). Which is better?

# %%
# BEGIN SOLUTION
cv_lin = -cross_val_score(Pipeline([("prep", prep_m), ("model", LinearRegression())]),
                          Xa_tr, ya_tr, cv=5, scoring="neg_mean_absolute_error").mean()
cv_rf = -cross_val_score(Pipeline([("prep", prep_m), ("model", RandomForestRegressor(n_estimators=200, random_state=0))]),
                         Xa_tr, ya_tr, cv=5, scoring="neg_mean_absolute_error").mean()
# END SOLUTION
print(f"Linear regression CV MAE={cv_lin:.2f}, random forest CV MAE={cv_rf:.2f}")

# %%
assert cv_rf < cv_lin
print("✅ Exercise 2 passed")

# %% md
### Exercise 3: Draw a residual plot

Using the linear model from Exercise 1, draw a scatter plot of "predicted value vs residual (actual − predicted)" on the test set, with a dashed line at y=0. Is there a clear pattern in the residuals (a U shape, say)? What does it tell you?

# %%
# BEGIN SOLUTION
p = lin_m.predict(Xa_te)
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.scatter(p, ya_te - p, alpha=0.6)
ax.axhline(0, linestyle="--", color="red")
ax.set(xlabel="Predicted mpg", ylabel="Residual", title="The residuals form a U: the linear model misses a curved relationship")
plt.show()
# END SOLUTION

# %% md
---
## 📝 Homework

### Homework 1: A taxi fare estimator (60 points)

Build an "estimate the fare before the ride" feature for a ride-hailing app: predict `fare` from the `taxis` data.

1. Use as features only information **known before pickup**: pickup time (hour, weekday), pickup borough, drop-off borough, `distance` (assume navigation can compute it) and `color`. Why **can't** you use `tip`, `total` or the `dropoff` time? (This is called "data leakage".)
2. Clean first: remove trips with distance 0 or fare ≤ 0;
3. Build at least 3 models (baseline, linear regression, random forest), compare them with cross-validation, and pick the best;
4. Report the MAE on the test set and draw a "predicted vs actual" plot;
5. Write a function `estimate_fare(distance, hour, weekday, pickup_borough, dropoff_borough, color)` that returns an estimated fare, and test it on 3 examples.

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
models = {"Baseline": DummyRegressor(), "Linear": LinearRegression(),
          "Random forest": RandomForestRegressor(n_estimators=200, min_samples_leaf=3, random_state=0, n_jobs=-1)}
for name, est in models.items():
    s = -cross_val_score(Pipeline([("prep", prep_t), ("m", est)]), Xt_tr, yt_tr, cv=5, scoring="neg_mean_absolute_error")
    print(f"{name}: CV MAE = {s.mean():.2f}")
best = Pipeline([("prep", prep_t), ("m", models["Random forest"])]).fit(Xt_tr, yt_tr)
print("Test MAE:", round(mean_absolute_error(yt_te, best.predict(Xt_te)), 2))

def estimate_fare(distance, hour, weekday, pickup_borough, dropoff_borough, color="yellow"):
    row = pd.DataFrame([dict(distance=distance, hour=hour, weekday=weekday,
                             pickup_borough=pickup_borough, dropoff_borough=dropoff_borough, color=color)])
    return round(float(best.predict(row)[0]), 2)

print(estimate_fare(2, 18, "Friday", "Manhattan", "Manhattan"))
print(estimate_fare(17, 8, "Monday", "Queens", "Manhattan"))
# END SOLUTION

# %% md
### Homework 2: Questions to think about (40 points)

1. In your own words: why split into training and test sets? Why is cross-validation more reliable than a single split?
2. In the diamond model, why does taking the log of price work better? What other data might also suit a log transform?
3. Give a real-world example of "data leakage" (a model using information that wouldn't actually be available at prediction time).
4. The random forest has a lower MAE, but linear regression is easier to explain. If you had to explain to a jeweller "why this diamond is worth this much", which would you choose, and why?

# %% md
*Write your answers here:*

1.
2.
3.
4.

# %% md
---
## Lesson summary

- Machine learning = learning rules from data; regression predicts numbers, classification predicts categories.
- Workflow: `X, y` → `train_test_split` → `fit` → `predict` → metrics; **always compare with a baseline**.
- Regression metrics: MAE (easiest to understand), RMSE (penalizes big errors), R².
- `Pipeline` + `ColumnTransformer`: standardize numbers, one-hot encode categories, prevent data leakage.
- Plot and understand the data first (e.g. a log transform), then choose a model; cross-validation reveals overfitting.
- Interpretation: coefficients for linear models, feature importances for tree models.

**Next lesson**: Intro to Machine Learning II — classification: who survived the Titanic? And how to evaluate classification models properly.

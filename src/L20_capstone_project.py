# %% md
# 第 20 课：期末项目展示

**本课安排（约 2 小时）**

| 时间 | 内容 |
|---|---|
| 0:00–0:10 | 开场：评分标准、提问规则 |
| 0:10–1:40 | 学生展示（每组 8 分钟展示 + 2 分钟提问，约 9 组） |
| 1:40–1:55 | 同学互评、投票"最佳洞察""最佳图表" |
| 1:55–2:00 | 课程总结与后续学习路线 |

> 这本笔记本是**期末项目模板**：学生复制一份，按下面的结构完成自己的项目。教师版附带一个完整的示范项目。

# %% md
## 一、项目要求

用一份**真实的公开数据**，完整走一遍数据科学流程，回答 1–2 个你真正关心的问题。

**必须包含**

1. 明确、可回答的研究问题；
2. 数据来源（链接）和数据说明（每行是什么、关键列含义）；
3. 数据清洗：至少处理 3 类问题（缺失、重复、类型、异常、格式……），每一步说明理由；
4. 分析：至少用到 `groupby` / `pivot_table` / `merge` 中的两种；
5. 可视化：至少 5 张图、至少 3 种图表类型，全部有结论式标题、轴标签、单位；
6. 结论：3–5 条要点，每条有数字支持，并说明局限性；
7. （加分）一个机器学习模型，和基准比较，并解释结果。

**提交**：`.ipynb` 文件（"重启并全部运行"不报错）+ 展示用的 5–8 页幻灯片（可以直接用笔记本里的图）。

## 二、评分标准（100 分）

| 维度 | 分值 | 优秀（满分）的表现 |
|---|---|---|
| 问题与数据 | 10 | 问题具体、有意义；数据来源可靠，说明清楚 |
| 数据清洗 | 20 | 系统体检；处理方式合理且有理由；清洗过程可重复（写成函数） |
| 分析深度 | 20 | 方法用得对；考虑了分组、对比、混杂因素；不止于描述 |
| 可视化 | 20 | 图表类型合适；结论式标题；配色统一、突出重点；无误导 |
| 结论与表达 | 20 | 结论回答了问题；有数字支撑；指出局限；展示清晰、守时 |
| 代码质量 | 10 | 结构清楚、注释适当、可从头运行；无重复粘贴 |
| 加分：建模 | +10 | 正确划分数据、与基准比较、合理解读 |

## 三、推荐数据源

| 来源 | 网址 | 特点 |
|---|---|---|
| Our World in Data | https://ourworldindata.org | 全球发展、健康、能源、环境，每张图都可下载 CSV |
| Kaggle Datasets | https://www.kaggle.com/datasets | 各类主题，质量参差，注意看说明 |
| 加拿大开放数据 | https://open.canada.ca | 政府统计、交通、环境 |
| 多伦多开放数据 | https://open.toronto.ca | 城市数据：共享单车、311 投诉、房屋 |
| 纽约市开放数据 | https://opendata.cityofnewyork.us | 出租车、餐馆卫生检查、空气质量 |
| 国家统计局 | https://data.stats.gov.cn | 中国宏观经济与社会统计 |
| UCI 机器学习库 | https://archive.ics.uci.edu | 经典的建模数据集 |
| Seaborn / Vega 示例数据 | 课上用过的 | 适合练手，但期末项目请尽量选新数据 |

## 四、常见问题

- **数据太大？** 用第 13 课的方法：`usecols`、`dtype`、`chunksize`、抽样。
- **找不到有意思的问题？** 从你的工作 / 专业 / 爱好出发；或者先做 EDA（`pairplot`、分组统计），让数据"告诉"你问题。
- **结果不显著 / 没发现？** "没有发现差异"也是结论，诚实地写出来，并讨论可能的原因。

---

# 项目模板（学生从这里开始）

# %% md
## 0. 项目信息

- **项目名称**：
- **组员**：
- **一句话摘要**（写完项目后再填）：

## 1. 研究问题

1.
2.

**为什么这个问题重要？谁会关心这个答案？**

# %%
import numpy as np
import pandas as pd
#@include cjk_font
import seaborn as sns
sns.set_theme(style="whitegrid", font=CN_FONT, rc={"axes.unicode_minus": False})

# %% md
## 2. 数据

- 来源：
- 获取日期：
- 每行代表：
- 关键列说明：

| 列名 | 含义 | 单位 / 取值 |
|---|---|---|
| | | |

# %%
# TODO: 读取数据
# df = pd.read_csv("...")

# %% md
## 3. 数据体检

# %%
# TODO: shape / info / describe / isna / duplicated / value_counts

# %% md
**体检发现的问题：**

| # | 问题 | 影响行数 | 处理方式 | 理由 |
|---|---|---|---|---|
| 1 | | | | |
| 2 | | | | |
| 3 | | | | |

## 4. 数据清洗

# %%
def clean(raw):
    """把清洗步骤写成函数，保证可重复。"""
    df = raw.copy()
    # TODO
    return df

# %% md
## 5. 探索性分析与可视化

每张图前写一句"这张图要回答什么"，图后写一句"我看到了什么"。

### 5.1

# %%
# TODO

# %% md
### 5.2

# %%
# TODO

# %% md
## 6. （选做）建模

# %%
# TODO

# %% md
## 7. 结论

1.
2.
3.

**局限性：**

**如果有更多时间 / 数据，我会：**

# %% md teacher
---
# 教师版：示范项目

## 示范项目：经济发展、碳排放与健康——"更富裕的国家排放更多吗？花更多钱看病就能活得更久吗？"

下面是一个压缩版的完整示范，展示一份合格项目的结构和深度。数据来自 Our World in Data（人均 GDP、预期寿命、人口、碳排放），课上讲评时可以逐节对照评分标准。

# %% teacher
# BEGIN SOLUTION
URL = "https://raw.githubusercontent.com/owid/co2-data/master/owid-co2-data.csv"
raw = pd.read_csv(URL, usecols=["country", "year", "iso_code", "population", "gdp", "co2_per_capita"])
health = sns.load_dataset("healthexp")

def clean(raw):
    df = raw[raw["iso_code"].notna() & ~raw["iso_code"].str.startswith("OWID", na=False)].copy()
    df = df[df["year"].between(1970, 2022)]
    df["gdp_pc"] = df["gdp"] / df["population"]
    return df.dropna(subset=["gdp_pc", "co2_per_capita"])

df = clean(raw)
print(df.shape, df["country"].nunique(), "个国家")

# 分析 1：收入分组下的人均排放变化
latest = df[df["year"] == df.groupby("country")["year"].transform("max")]
latest = latest.assign(income_group=pd.qcut(latest["gdp_pc"], 4, labels=["低", "中低", "中高", "高"]))
print(latest.groupby("income_group", observed=True)["co2_per_capita"].median().round(2))

fig, axes = plt.subplots(1, 2, figsize=(15, 5))
sns.scatterplot(data=latest, x="gdp_pc", y="co2_per_capita", hue="income_group", size="population",
                sizes=(10, 600), alpha=0.6, ax=axes[0])
axes[0].set(xscale="log", yscale="log", xlabel="人均 GDP（对数）", ylabel="人均排放（吨，对数）",
            title="越富裕的国家人均排放越高——但同等收入下差异可达 10 倍")
axes[0].legend(bbox_to_anchor=(1, 1), fontsize=8)

sel = df[df["country"].isin(["United States", "United Kingdom", "Germany", "China", "India"])]
sns.lineplot(data=sel, x="year", y="co2_per_capita", hue="country", ax=axes[1])
axes[1].set(title="英美德人均排放已从峰值下降，中印仍在上升", ylabel="人均排放（吨）")
plt.tight_layout(); plt.show()

# 分析 2：医疗支出与寿命（OECD 数据）
g = sns.relplot(data=health, x="Spending_USD", y="Life_Expectancy", hue="Country", kind="line",
                sort=False, height=4.5, aspect=1.5)
g.figure.suptitle("医疗支出提高与寿命延长同步，但美国花得最多、寿命却最短", y=1.03)
plt.show()
# 结论示例：
# 1. 高收入组国家人均排放中位数（约 7.5 吨）是低收入组（约 0.3 吨）的二十多倍；
# 2. 英国人均排放较峰值下降超过一半，说明"富裕"不必然意味着"高排放"；
# 3. 局限：GDP 为不变价格估算；国家层面的相关不代表个人层面的因果。
# END SOLUTION

# %% md
---
## 课程总结：我们学了什么？

| 阶段 | 工具 | 你现在能做到 |
|---|---|---|
| 数值计算 | NumPy | 向量化计算、广播、随机模拟、最小二乘 |
| 工程工具箱 | datetime、csv、json、re、logging、ipytest | 处理时间时区、解析日志、写测试 |
| 表格分析 | pandas | 读取、筛选、分组、透视、合并 |
| 数据清洗 | pandas | 缺失、重复、异常、大文件、时间序列填补 |
| 可视化 | Matplotlib、Seaborn | 选对图表，做出报告级的图 |
| 机器学习 | scikit-learn | 回归、分类、评估、调参、聚类 |

## 后续学习路线

- **更深的统计**：假设检验、置信区间、回归诊断（推荐 `statsmodels`、`scipy.stats`）
- **更多机器学习**：梯度提升（XGBoost / LightGBM）、特征工程、模型解释（SHAP）
- **深度学习与 AI**：PyTorch、Hugging Face，以及调用大语言模型 API 做文本分析
- **数据工程**：SQL、DuckDB、Polars、Airflow
- **交互式展示**：Plotly、Streamlit（把你的分析变成网页应用）

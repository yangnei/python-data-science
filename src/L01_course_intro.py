# %% md
# 第 1 课：课程导入——Colab 上手与数据科学全流程预览

**本课目标**：学完这节课，你应该能够

1. 说出这门课要学什么、怎么考核，以及数据科学的基本工作流程；
2. 熟练使用 Google Colab：代码格与文本格、快捷键、运行时、安装库、上传与保存文件；
3. 跟着一个真实案例（纽约出租车行程数据）走完"读数据 → 清洗 → 分析 → 画图 → 得出结论"的全流程，知道后面每节课在流程里的位置；
4. 学会在别人写好的分析代码上"改参数、看结果"，养成边做边验证的习惯。

**课堂节奏（约 2 小时）**：课程介绍 15 分钟 → Colab 演示 25 分钟 → 全流程案例演示 45 分钟 → 课堂练习 25 分钟 → 小结 10 分钟

> 本课的案例代码会用到后面才正式讲的工具。现在不需要看懂每一行，重点是看清楚**流程**和**每一步在解决什么问题**。

# %% md
## 0. 这门课学什么？

数据科学的典型流程：

```
提出问题 → 获取数据 → 清洗整理 → 探索分析 → 可视化 → 建模 → 讲故事（汇报结论）
```

| 阶段 | 课次 | 工具 |
|---|---|---|
| 数值计算 | 第 2–4 课 | NumPy |
| 工程工具箱 | 第 5–6 课 | time、datetime、csv、json、re、logging、ipytest |
| 表格分析 | 第 7–11 课 | pandas |
| 数据清洗 | 第 12–13 课 | pandas |
| 可视化 | 第 14–17 课 | Matplotlib、Seaborn |
| AI 应用入门 | 第 18–19 课 | scikit-learn |
| 期末项目 | 第 20 课 | 全部 |

**考核建议**：课后作业 40% ＋ 每课小测 20% ＋ 期末项目 40%。

# %% md
## 1. Google Colab 快速上手

Colab 是 Google 提供的免费在线 Jupyter 笔记本，浏览器打开就能写 Python，不用安装任何软件。

**两种格子**

- **代码格（Code）**：写 Python，按 `Shift + Enter` 运行并跳到下一格
- **文本格（Text）**：写 Markdown 笔记，支持标题、列表、表格、公式（例如 $E = mc^2$）

**常用快捷键**（先按 `Ctrl + M`，再按一个字母；Mac 用 `Cmd + M`）

| 操作 | 快捷键 |
|---|---|
| 运行当前格 | `Shift + Enter` |
| 在下方插入代码格 | `Ctrl + M`，`B` |
| 在上方插入代码格 | `Ctrl + M`，`A` |
| 删除当前格 | `Ctrl + M`，`D` |
| 代码格 ↔ 文本格 | `Ctrl + M`，`M` / `Y` |

**运行时（Runtime）**：代码在 Google 的一台临时机器上运行。

- 变量会一直保存在内存里，直到"重启运行时"；
- 长时间不操作会自动断开，**变量和上传的文件都会丢失**；
- 交作业前请用"代码执行程序 → 重启并全部运行"检查一遍，确保从头运行不报错。

**保存**：`文件 → 在云端硬盘中保存一份副本`，否则你的修改不会保存到自己的 Google Drive。

# %%
# 在 Colab 中，以 ! 开头可以运行命令行命令；% 开头是"魔法命令"
!python --version
%pip list 2>/dev/null | grep -i -E "^(numpy|pandas|matplotlib|seaborn|scikit-learn) "

# %%
# 查看当前目录里有什么文件（上传的文件会出现在这里）
import os
print(os.getcwd())
print(os.listdir("."))

# %% md
**上传文件的三种方式**

1. 点左侧 📁 图标，把文件拖进去（运行时断开后会消失）；
2. 用代码 `from google.colab import files; files.upload()`；
3. 挂载 Google Drive（文件长期保存）：

```python
from google.colab import drive
drive.mount('/content/drive')
# 之后可以读 /content/drive/MyDrive/你的文件.csv
```

> 下面两个代码格只能在 Colab 里运行，在别的环境运行会提示不可用，这是正常的。

# %%
try:
    from google.colab import drive   # noqa: F401
    IN_COLAB = True
except ImportError:
    IN_COLAB = False
print("在 Colab 中运行:", IN_COLAB)

# %% md
## 2. 全流程案例：纽约出租车的一个月

**业务问题**（假设你是一家出行公司的分析师）：

1. 纽约出租车一般跑多远、收多少钱？
2. 一天中哪几个小时最忙？
3. 乘客用什么方式付款？小费和付款方式有没有关系？
4. 哪些区域（borough）之间的行程最多？

数据：Seaborn 公开的 `taxis` 数据集，约 6,400 条 2019 年 3 月的真实行程记录（来自纽约市出租车与豪华轿车委员会 TLC 公开数据的抽样）。

### 第 1 步：获取数据（第 7 课详细讲）

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

#@include cjk_font
sns.set_theme(style="whitegrid", font=CN_FONT, rc={"axes.unicode_minus": False})

taxis = pd.read_csv("https://raw.githubusercontent.com/mwaskom/seaborn-data/master/taxis.csv",
                    parse_dates=["pickup", "dropoff"])
print(taxis.shape)
taxis.head()

# %% md
### 第 2 步：了解数据（第 7 课）

先看每列的类型和缺失情况，再看数值列的分布。

# %%
taxis.info()

# %%
taxis.describe().round(2)

# %% md
**观察**：`distance` 最小值是 0、`fare` 最大值很高——可能有异常数据；`payment`、`pickup_zone` 等列有少量缺失。这些都是"清洗"阶段要处理的问题。

### 第 3 步：清洗数据（第 12–13 课）

# %%
before = len(taxis)
taxis = taxis.dropna(subset=["payment", "pickup_borough", "dropoff_borough"])
taxis = taxis[(taxis["distance"] > 0) & (taxis["fare"] > 0)]
taxis["duration_min"] = (taxis["dropoff"] - taxis["pickup"]).dt.total_seconds() / 60
taxis = taxis[taxis["duration_min"].between(1, 180)]
print(f"清洗前 {before} 行，清洗后 {len(taxis)} 行，去掉了 {before - len(taxis)} 行")

# %% md
### 第 4 步：构造新指标（第 2–4、8 课）

# %%
taxis["hour"] = taxis["pickup"].dt.hour
taxis["weekday"] = taxis["pickup"].dt.day_name()
taxis["speed_mph"] = taxis["distance"] / (taxis["duration_min"] / 60)
taxis["tip_pct"] = np.where(taxis["fare"] > 0, taxis["tip"] / taxis["fare"] * 100, np.nan)
taxis[["distance", "duration_min", "speed_mph", "fare", "tip", "tip_pct"]].describe().round(1)

# %% md
### 第 5 步：分析（第 9–11 课）

**问题 1：一般跑多远、收多少钱？** 用中位数比平均数更稳（不受极端值影响）。

# %%
print("行程距离中位数:", taxis["distance"].median(), "英里")
print("行程时长中位数:", round(taxis["duration_min"].median(), 1), "分钟")
print("车费中位数: $", taxis["fare"].median())

# %% md
**问题 2：哪几个小时最忙？**

# %%
by_hour = taxis.groupby("hour").agg(trips=("fare", "size"), avg_speed=("speed_mph", "mean")).round(1)
by_hour.sort_values("trips", ascending=False).head(5)

# %% md
**问题 3：付款方式和小费**

# %%
taxis.groupby("payment").agg(trips=("fare", "size"),
                             avg_tip=("tip", "mean"),
                             median_tip_pct=("tip_pct", "median")).round(2)

# %% md
**发现**：现金付款几乎没有记录到小费——这不一定是乘客不给，而是**现金小费通常不会被系统记录**。这是一个很好的提醒：解读数据前要了解数据是怎么产生的。

**问题 4：区域之间的流向**

# %%
pd.crosstab(taxis["pickup_borough"], taxis["dropoff_borough"], margins=True)

# %% md
### 第 6 步：可视化（第 14–17 课）

# %%
fig, axes = plt.subplots(1, 3, figsize=(16, 4))

by_hour["trips"].plot(kind="bar", ax=axes[0], color="steelblue")
axes[0].set(title="每小时出发的行程数", xlabel="小时", ylabel="行程数")

sns.histplot(data=taxis, x="fare", bins=40, ax=axes[1])
axes[1].set(title="车费分布", xlabel="车费 ($)", xlim=(0, 80))

sns.scatterplot(data=taxis.sample(1500, random_state=0), x="distance", y="fare",
                hue="color", alpha=0.6, ax=axes[2])
axes[2].set(title="距离 vs 车费", xlabel="距离 (英里)", ylabel="车费 ($)")
plt.tight_layout()
plt.show()

# %% md
> 小提示：Colab 默认字体不支持中文，所以第 1 步里我们先下载了一个中文字体（`NotoSansSC`）。以后凡是要画带中文的图，都先运行那段代码。

### 第 7 步：简单建模（第 18–19 课）

车费和距离几乎是直线关系。用一条直线拟合，就能"预测"一段行程大概多少钱。

# %%
slope, intercept = np.polyfit(taxis["distance"], taxis["fare"], deg=1)
print(f"车费 ≈ {intercept:.2f} + {slope:.2f} × 距离")
for d in [1, 3, 10]:
    print(f"  {d} 英里大约 ${intercept + slope * d:.2f}")

# %% md
### 第 8 步：讲结论

一份好的结论应该**回答最初的问题、给出数字、指出局限**：

- 典型行程约 1.6 英里、10 分钟左右，车费中位数约 9 美元；
- 傍晚 6–7 点最忙，凌晨最少，平均车速在高峰期明显下降；
- 刷卡乘客的小费中位数约为车费的 20%+；现金小费没有被记录，不能直接比较；
- 绝大多数行程发生在曼哈顿内部。
- 局限：只有一个月的抽样数据，不能代表全年；没有天气、节假日等信息。

# %% md
---
## 🧪 课堂练习

这节课的练习重点是**熟悉 Colab，以及学会"改一点、跑一下、看变化"**。

### 练习 1：Colab 操作

1. 在本格下方插入一个**文本格**，写一个三级标题"我的笔记"，下面用列表写出今天学到的 3 件事；
2. 在它下方插入一个**代码格**，打印 `taxis` 一共有多少行；
3. 把这个代码格移动到"第 2 步"后面，再移回来（单元格右上角的箭头）。

### 练习 2：改参数，看结果

在下面的代码格中：

1. 把 `color` 换成 `"green"`，看看绿色出租车（主要服务曼哈顿以外的区域）的车费中位数和距离中位数有什么不同；
2. 把条件改成只看**周末**的行程（`weekday` 是 `"Saturday"` 或 `"Sunday"`），最忙的小时变了吗？

# %%
color = "yellow"
sub = taxis[taxis["color"] == color]
print(color, "行程数:", len(sub), " 距离中位数:", sub["distance"].median(), " 车费中位数:", sub["fare"].median())

weekend = taxis[taxis["weekday"].isin(["Saturday", "Sunday"])]
print("周末最忙的 3 个小时:", weekend["hour"].value_counts().head(3).index.tolist())
print("全周最忙的 3 个小时:", taxis["hour"].value_counts().head(3).index.tolist())

# %% md
### 练习 3：提出你的问题

看看 `taxis` 的列名，再提出 **2 个**你觉得有意思、可以用这份数据回答的问题，写在下面的文本格里。（比如："从机场出发的行程是不是更贵？"）选一个问题，试着模仿上面的代码回答它，不会写的部分先用文字描述思路。

# %%
# BEGIN SOLUTION
# 参考：从机场出发的行程是否更贵？
airport = taxis["pickup_zone"].str.contains("Airport", na=False)
print(taxis.groupby(airport)["fare"].median().rename({True: "机场出发", False: "其他"}))
# END SOLUTION

# %% md
*在这里写你的问题和思路：*

1.
2.

# %% md
---
## 📝 课后作业

### 作业 1：熟悉 Colab（40 分）

1. 把本笔记本"在云端硬盘中保存一份副本"，重命名为 `L01_你的名字.ipynb`；
2. 在笔记本最上方新建一个文本格，用 Markdown 写一段自我介绍：一个二级标题、一个列表、一处**粗体**、一个链接、一个公式；
3. 用 `!pip install` 安装一个你感兴趣的库（例如 `emoji`），导入它并运行一行示例；
4. 挂载你的 Google Drive，在其中创建 `python2-course` 文件夹，并把 `taxis` 数据保存为 CSV 放进去（提示：`taxis.to_csv("/content/drive/MyDrive/python2-course/taxis.csv", index=False)`）；
5. 最后"重启并全部运行"，确认没有报错。

### 作业 2：读懂一个案例（30 分）

逐个运行"第 1 步"到"第 8 步"，在每一步下方新建一个文本格，用一两句话写：**这一步在做什么？为什么需要这一步？** 遇到看不懂的函数，可以把光标放在函数名上看 Colab 的提示，或者搜索官方文档。

### 作业 3：期末项目选题预热（30 分）

期末项目要求用一份**真实的公开数据**回答你关心的问题。请：

1. 列出 2 个你最想用数据回答的问题（来自工作、学习或生活）；
2. 为每个问题找一个可能的数据来源（推荐：Kaggle Datasets、Our World in Data、各国政府开放数据网站、加拿大统计局 Statistics Canada、国家统计局）；
3. 写下你预计这份数据会有哪些"脏"的地方。

# %% md
*在这里写你的答案：*

1.
2.
3.

# %% md
---
## 本课小结

- Colab：代码格 / 文本格，`Shift + Enter` 运行；运行时会断开，交作业前"重启并全部运行"；记得保存副本。
- 数据科学流程：**问题 → 获取 → 了解 → 清洗 → 构造指标 → 分析 → 可视化 → 建模 → 结论**。
- 读结论前要了解数据是怎么产生的（例如现金小费不被记录）。

**下节课预告**：NumPy——让 Python 做数值计算快几十倍的秘密武器。

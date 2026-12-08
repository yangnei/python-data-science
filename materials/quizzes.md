# 每课小测（含答案与解析）

每课 6 题，建议在下一节课开始时用 10 分钟完成（可以放到 Google Forms / 问卷星）。题型：单选（S）、判断（T/F）、简答 / 写代码（C）。答案在每课末尾。

---

## 第 1 课 课程导入：Colab 与数据科学流程

1. (S) 在 Colab 中运行当前代码格并跳到下一格的快捷键是：A. Ctrl+Enter　B. Shift+Enter　C. Alt+Enter　D. Ctrl+M B
2. (T/F) Colab 运行时断开后，上传到左侧文件栏的文件仍然保留。
3. (S) 在代码格中安装一个库，正确的写法是：A. `pip install emoji`　B. `!pip install emoji` 或 `%pip install emoji`　C. `import pip emoji`　D. `install(emoji)`
4. (S) 下面哪一步属于"清洗数据"？A. 计算每小时平均行程数　B. 删除距离为 0、时长为负的行程　C. 画车费直方图　D. 用直线拟合车费和距离
5. (C) 出租车数据中现金付款的小费几乎都是 0。能不能得出"现金乘客不给小费"的结论？为什么？
6. (C) 写出数据科学流程的 6 个以上步骤。

**答案**：1-B；2-F（文件会丢失，要长期保存用 Google Drive）；3-B；4-B；5-不能，现金小费通常不会被计价系统记录，数据的产生方式决定了它能回答什么问题；6-提出问题 → 获取数据 → 了解数据 → 清洗 → 构造指标 → 分析 → 可视化 → 建模 → 结论。

---

## 第 2 课 NumPy 基础

1. (S) `np.arange(2, 11, 3)` 的结果是：A. `[2, 5, 8]`　B. `[2, 5, 8, 11]`　C. `[3, 6, 9]`　D. `[2, 4, 6, 8, 10]`
2. (S) `scores` 形状为 (5, 3)（5 名学生 × 3 门课），每门课的平均分应写：A. `scores.mean()`　B. `scores.mean(axis=0)`　C. `scores.mean(axis=1)`　D. `scores.mean(axis=2)`
3. (T/F) `b = a[1:4]; b[0] = 100` 不会改变 `a`。
4. (S) 筛选 `x` 中 10 到 20 之间的数（含两端），正确的是：A. `x[10 <= x <= 20]`　B. `x[(x >= 10) and (x <= 20)]`　C. `x[(x >= 10) & (x <= 20)]`　D. `x[x >= 10 & x <= 20]`
5. (C) `temps` 是一年 365 天的气温数组。写一行代码求高于 30 度的天数占全年的比例。
6. (C) 为什么 `np.array([1, 2, 3.5]).dtype` 是 `float64`？

**答案**：1-A；2-B；3-F（切片是视图，会改变 a）；4-C；5-`(temps > 30).mean()`；6-NumPy 数组元素类型必须统一，整数会被"向上兼容"转为浮点数。

---

## 第 3 课 广播、向量化与数组变形

1. (S) 形状 (4, 1) 和 (3,) 的数组相加，结果形状是：A. 报错　B. (4, 3)　C. (4, 1)　D. (3, 4)
2. (S) 想让 (5, 3) 的每一行减去该行平均值，正确的是：A. `a - a.mean(axis=1)`　B. `a - a.mean(axis=0)`　C. `a - a.mean(axis=1, keepdims=True)`　D. `a - a.mean()`
3. (T/F) `np.where(x > 0, x, 0)` 和 `np.maximum(x, 0)` 的结果相同。
4. (S) `np.arange(12).reshape(3, -1)` 的形状是：A. (3, 4)　B. (4, 3)　C. (3, 1)　D. 报错
5. (C) 用向量化写出阶梯电价：前 100 度 0.5 元，超过部分 0.8 元，`usage` 是数组。
6. (C) 解释"向量化"为什么比 Python 循环快。

**答案**：1-B；2-C；3-T；4-A；5-`np.minimum(usage, 100) * 0.5 + np.maximum(usage - 100, 0) * 0.8`；6-运算在编译好的 C 代码中对连续内存批量执行，避免了逐个 Python 对象的解释开销。

---

## 第 4 课 花式索引、随机模拟、线性代数

1. (S) `a[np.argsort(a)[::-1][:3]]` 得到：A. 最小的 3 个数　B. 最大的 3 个数（从大到小）　C. 前 3 个元素　D. 最后 3 个元素
2. (S) 模拟"每小时到店顾客数"，最合适的分布是：A. 正态　B. 均匀　C. 泊松　D. 二项
3. (T/F) 自助法（bootstrap）是从样本中**不放回**地重新抽样。
4. (S) `A` 形状 (4, 3)，`w` 形状 (3,)，`A @ w` 的形状是：A. (4,)　B. (3,)　C. (4, 3)　D. 报错
5. (C) 用 `rng = np.random.default_rng(0)` 模拟抛 1000 次硬币，计算正面比例。
6. (C) A/B 测试的 p 值为 0.07 时，你会怎么向老板解释？

**答案**：1-B；2-C；3-F（有放回）；4-A；5-`rng.integers(0, 2, 1000).mean()`（或 `rng.random(1000) < 0.5` 再求平均）；6-如果两个版本其实没有差别，仅凭运气看到这么大差异的概率约 7%，证据还不够充分，建议继续收集数据，而不是说"没有效果"。

---

## 第 5 课 计时、日期时区、CSV 与 JSON

1. (S) 测量一段代码耗时，最合适的是：A. `time.time()`　B. `time.perf_counter()`　C. `datetime.now()`　D. `time.sleep()`
2. (S) `datetime.strptime("2025/03/14", "%Y/%m/%d")` 中 `strptime` 的作用是：A. 时间 → 字符串　B. 字符串 → 时间　C. 换时区　D. 计算时间差
3. (T/F) 存储时间的最佳实践是：存成当地时间，展示时再换成 UTC。
4. (S) 用 `csv.DictReader` 读进来的数字是什么类型？A. int　B. float　C. str　D. 自动判断
5. (C) JSON 中的 `null` 在 Python 中对应什么？如何让 `json.dump` 输出的中文不变成 `\uXXXX`？
6. (C) 写代码把多伦多时间 2025-07-01 09:00 转换成上海时间。

**答案**：1-B；2-B；3-F（存 UTC，展示本地）；4-C；5-`None`；加 `ensure_ascii=False`；6-`datetime(2025, 7, 1, 9, 0, tzinfo=ZoneInfo("America/Toronto")).astimezone(ZoneInfo("Asia/Shanghai"))`（结果 21:00）。

---

## 第 6 课 正则、日志、测试

1. (S) 正则 `\d{3}-\d{4}` 能匹配：A. `555-1234`　B. `55-12345`　C. `abc-defg`　D. `5551234`
2. (S) 对 `'<a href="/a">A</a><a href="/b">B</a>'` 提取两个链接，应该用：A. `href="(.*)"`　B. `href="(.*?)"`　C. `href=(.*)`　D. `href="(.+)"`
3. (T/F) `logging` 设置级别为 `WARNING` 时，`logger.info(...)` 的内容不会显示。
4. (S) 校验整个字符串是否为合法邮编，应该用：A. `re.search`　B. `re.findall`　C. `re.fullmatch`　D. `re.sub`
5. (C) 写一个正则，从 `"价格：$1,299.00"` 中提取 `1,299.00`。
6. (C) 用 pytest 风格写一个测试，检查 `normalize_phone("(519) 888-4567") == "519-888-4567"`。

**答案**：1-A；2-B（非贪婪）；3-T；4-C；5-`r"\$([\d,]+\.\d{2})"`；6-`def test_phone(): assert normalize_phone("(519) 888-4567") == "519-888-4567"`。

---

## 第 7 课 pandas I：读取与选取

1. (S) `df.loc[2:4]` 和 `df.iloc[2:4]`（默认整数索引）分别返回几行？A. 3 和 2　B. 2 和 3　C. 3 和 3　D. 2 和 2
2. (S) 读取 CSV 时让 `"N/A"` 和 `"-"` 变成缺失值的参数是：A. `usecols`　B. `na_values`　C. `dtype`　D. `parse_dates`
3. (T/F) `df["a", "b"]` 可以同时选出 a、b 两列。
4. (S) 了解新数据的类型和缺失情况，最直接的是：A. `df.head()`　B. `df.info()`　C. `df.describe()`　D. `df.shape`
5. (C) 用 `query` 写出：泰坦尼克号中头等舱、年龄小于 18 岁的乘客。
6. (C) 读取邮编列时，为什么要写 `dtype={"zip": str}`？

**答案**：1-A（loc 含终点）；2-B；3-F（要写 `df[["a", "b"]]`）；4-B；5-`titanic.query("pclass == 1 and age < 18")`；6-否则会被读成数字，丢失前导 0（如 `02134` 变成 `2134`）。

---

## 第 8 课 pandas II：修改数据、日期、分箱

1. (S) 下面哪种写法可能改不到原表（链式赋值）？A. `df.loc[df.a > 0, "b"] = 1`　B. `df[df.a > 0]["b"] = 1`　C. `df["b"] = 1`　D. `df = df.assign(b=1)`
2. (S) 速度从快到慢的正确顺序是：A. apply > 向量化 > iterrows　B. 向量化 > apply > iterrows　C. iterrows > apply > 向量化　D. 三者一样
3. (T/F) `pd.qcut(s, 4)` 会让每个箱子的人数大致相同。
4. (S) 取出日期列的星期名：A. `s.dt.weekday_name`　B. `s.dt.day_name()`　C. `s.day()`　D. `s.str.day`
5. (C) `s.map({"S": "南安普顿"})` 和 `s.replace({"S": "南安普顿"})` 对不在字典里的值处理有什么不同？
6. (C) 写代码把 `"$16,900"` 这样的价格列转成浮点数。

**答案**：1-B；2-B；3-T；4-B；5-map 会把不在字典里的值变成 NaN，replace 保持原值；6-`df["price"].str.replace(r"[$,]", "", regex=True).astype(float)`。

---

## 第 9 课 groupby 分组聚合

1. (S) 每组的行数（包括缺失值）用：A. `count()`　B. `size()`　C. `nunique()`　D. `len()`
2. (S) 想新增一列"每笔订单占该顾客总消费的比例"，应该用：A. `agg`　B. `transform`　C. `filter`　D. `apply`
3. (T/F) `groupby(...).filter(lambda g: len(g) >= 50)` 返回的行数可能比原表少。
4. (S) 命名聚合的正确写法：A. `agg(total="amount.sum")`　B. `agg(total=("amount", "sum"))`　C. `agg({"total": sum})`　D. `agg("amount", "sum", name="total")`
5. (C) 用同舱位、同性别乘客的年龄中位数填补泰坦尼克号的缺失年龄。
6. (C) 为什么按国家计算增长率时要先 `groupby("Country")` 再 `pct_change()`？

**答案**：1-B；2-B；3-T；4-B；5-`t["age"].fillna(t.groupby(["class", "sex"])["age"].transform("median"))`；6-否则会用上一个国家的最后一年和下一个国家的第一年相比，算出错误的"增长率"。

---

## 第 10 课 多级索引、重塑、透视表

1. (S) 把长表变宽表的方法是：A. `melt`　B. `stack`　C. `unstack`　D. `concat`
2. (S) `pivot` 和 `pivot_table` 的主要区别：A. 没有区别　B. `pivot_table` 能对重复组合聚合　C. `pivot` 能加合计行　D. `pivot` 更快所以总是更好
3. (T/F) `pd.crosstab(a, b, normalize="index")` 让每一行加起来等于 1。
4. (S) `unstack` 之后月份列按字母顺序排列，修正的方法是：A. `sort_values`　B. `reindex(columns=months)` 或有序分类　C. `rename`　D. 无法修正
5. (C) 把 `region, Q1, Q2, Q3, Q4` 的宽表变成 `region, quarter, sales` 的长表。
6. (C) 为什么把长表转成宽表后会"冒出"NaN？

**答案**：1-C；2-B；3-T；4-B；5-`df.melt(id_vars="region", var_name="quarter", value_name="sales")`；6-长表里缺失的组合根本没有那一行，看不出缺失；宽表把所有组合都列出来，缺失才显露出来。

---

## 第 11 课 merge、join、concat

1. (S) 保留左表全部行的合并方式是：A. inner　B. left　C. right　D. outer
2. (S) 订单明细表 merge 商品表（每个商品一行），`validate` 应该是：A. `"one_to_one"`　B. `"one_to_many"`　C. `"many_to_one"`　D. `"many_to_many"`
3. (T/F) 合并后的行数比左表多，一定说明代码正确。
4. (S) 查看每行来自哪张表，需要加：A. `how="outer"`　B. `indicator=True`　C. `suffixes`　D. `on=`
5. (C) 健康数据里叫 `USA`、OWID 里叫 `United States`，合并前怎么处理？
6. (C) 读 100 个月度 CSV 并合并，为什么不推荐在循环里反复 `all = pd.concat([all, df])`？

**答案**：1-B；2-C；3-F（很可能是多对多导致的"行数爆炸"）；4-B；5-先用映射表 `replace({"USA": "United States"})` 统一名称，再合并，并检查 `_merge`；6-每次都复制整张表，速度随文件数平方增长；应先放进列表，最后 concat 一次。

---

## 第 12 课 数据清洗 I

1. (S) `pd.to_numeric(s, errors="coerce")` 遇到无法转换的值会：A. 报错　B. 变成 0　C. 变成 NaN　D. 保持原样
2. (S) 某列 77% 缺失且不重要，最合理的处理是：A. 用平均值填补　B. 删除这一列　C. 删除所有有缺失的行　D. 填 0
3. (T/F) 所有异常值都应该删除。
4. (S) 按 email 去重并保留最后一次提交：A. `drop_duplicates("email")`　B. `sort_values("submitted").drop_duplicates("email", keep="last")`　C. `duplicated("email")`　D. `groupby("email").first()`
5. (C) 写出 IQR 法则判断异常值的上下界公式。
6. (C) 为什么用"按物种分组的中位数"填补企鹅体重，比用全体中位数好？

**答案**：1-C；2-B；3-F（要区分错误和真实的极端值）；4-B；5-下界 Q1 − 1.5×IQR，上界 Q3 + 1.5×IQR，IQR = Q3 − Q1；6-不同物种体重差别很大，用全体中位数会系统性地低估重的物种、高估轻的物种。

---

## 第 13 课 大数据集与时间序列填补

1. (S) 一列有 43 万行、只有 200 多种不同的国家名，最省内存的类型是：A. object　B. str　C. category　D. float32
2. (S) 分块计算平均值的正确做法：A. 各块平均值再平均　B. 分别累加总和与个数，最后相除　C. 只用第一块　D. 取各块中位数
3. (T/F) Parquet 文件可以只读取需要的列，比 CSV 快。
4. (S) 累计接种数缺了几天，最合适的填补方法是：A. 填 0　B. `interpolate()`　C. `bfill()` 不限次数　D. 删除
5. (C) 多个国家的长表，`ffill` 前为什么要先 `groupby("location")`？
6. (C) 加拿大病例数据每周日才报告一次，其他天都是 0。这会造成什么问题？怎么处理？

**答案**：1-C；2-B；3-T；4-B（累计值连续增长，插值更接近真实；或 ffill 作为保守估计）；5-否则上一个国家的最后一个值会被填到下一个国家开头；6-"假零"：每日数据呈锯齿状，日平均被误导；用 `resample("W").sum()` 或 `rolling(7).mean()` 处理。

---

## 第 14 课 Matplotlib I

1. (S) 推荐的绘图写法是：A. 只用 `plt.plot`　B. `fig, ax = plt.subplots()` 然后 `ax.plot(...)`　C. `pd.plot`　D. 都一样
2. (S) `Polynomial([2, -3, 1])` 表示：A. 2x² − 3x + 1　B. x² − 3x + 2　C. 2 − 3x + x²（与 B 相同）　D. B 和 C 都对
3. (T/F) 对数坐标下，增长率相同的两条线斜率相同。
4. (S) 散点图用颜色表示第三个数值变量，需要：A. `hue=`　B. `c=` + `colorbar`　C. `label=`　D. `marker=`
5. (C) 用 `Polynomial.fit` 对 `x`、`y` 做 2 次拟合，并求出最高点的 x。
6. (C) 列出"好图的 5 条规则"中的任意 3 条。

**答案**：1-B；2-D；3-T；4-B；5-`f = P.fit(x, y, 2); x_best = f.deriv().roots()[0]`；6-一张图讲一件事、结论式标题；轴标签含义和单位；颜色少而有意义、突出重点；图例不挡数据；不牺牲准确（柱状图 y 轴从 0 开始）。

---

## 第 15 课 Matplotlib II

1. (S) 展示 10 个区域的行程数，最合适的是：A. 饼图　B. 水平柱状图　C. 折线图　D. 散点图
2. (S) 右偏分布中：A. 平均数 < 中位数　B. 平均数 > 中位数　C. 二者相等　D. 无法判断
3. (T/F) 箱线图的"箱子"包含了中间 50% 的数据。
4. (S) 堆叠柱状图中，第二段柱子需要设置的参数是：A. `width`　B. `bottom`　C. `stack=True`　D. `align`
5. (C) 写代码把 y 轴刻度格式化为百分比（数据是 0–1 的小数）。
6. (C) 什么情况下可以用饼图？

**答案**：1-B；2-B；3-T（Q1 到 Q3）；4-B；5-`ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))`；6-类别少（≤ 5）、表达占整体的比例、各部分差异明显。

---

## 第 16 课 Seaborn I

1. (S) 按物种分别上色，参数是：A. `color=`　B. `hue=`　C. `style=`　D. `col=`
2. (S) 两组人数差别很大时比较分布形状，`histplot` 应设置：A. `multiple="stack"`　B. `common_norm=False`　C. `kde=False`　D. `bins=5`
3. (T/F) `lineplot` 遇到同一个 x 有多个 y 时，会画平均值和 95% 置信区间。
4. (S) 能使用 `col=` 分面的函数是：A. `histplot`　B. `scatterplot`　C. `relplot`　D. `kdeplot`
5. (C) 为什么"Ideal 切工的钻石价格反而偏低"？应该怎么正确比较？
6. (C) ECDF 图相比直方图有什么优点？

**答案**：1-B；2-B；3-T；4-C（以及 displot、catplot）；5-Ideal 切工的钻石普遍克拉更小，而克拉决定价格；应控制克拉（如只比 0.9–1.1 克拉）或用模型同时考虑多个因素；6-不需要选择箱数或带宽，没有调参带来的主观性，多组比较清楚。

---

## 第 17 课 Seaborn II

1. (S) `barplot` 默认画的柱子高度是：A. 原始值之和　B. 每组的平均值　C. 每组的计数　D. 中位数
2. (S) 想看几百个点的原始分布且点不重叠：A. `stripplot`　B. `swarmplot`　C. `boxplot`　D. `countplot`
3. (T/F) 相关系数为 −0.83 说明车重增加**导致**油耗效率下降。
4. (S) 相关系数矩阵最适合的调色板类型是：A. 定性　B. 顺序　C. 发散　D. 随意
5. (C) 用一行代码画出企鹅四个测量值的两两关系图，按物种上色。
6. (C) 为什么建议同一份报告中给每个类别固定颜色？怎么做？

**答案**：1-B；2-B；3-F（相关不等于因果，且相关系数只衡量线性关系）；4-C；5-`sns.pairplot(peng, hue="species")`；6-读者可以在不同图之间对应同一个类别，减少误读；用 `palette={"Adelie": "...", ...}` 字典。

---

## 第 18 课 机器学习 I：回归

1. (S) 预测房价属于：A. 分类　B. 回归　C. 聚类　D. 降维
2. (S) 下面哪个指标的单位和目标变量相同、最容易向业务人员解释？A. R²　B. MAE　C. MSE　D. AUC
3. (T/F) 模型在训练集上误差很小，在测试集上误差很大，这叫过拟合。
4. (S) 类别特征 `color` 最常用的处理方法是：A. 删除　B. 独热编码　C. 直接当数字　D. 标准化
5. (C) 写出 scikit-learn 建模的 5 个基本步骤。
6. (C) 预测出租车车费时，为什么不能用 `tip` 和 `total` 作为特征？

**答案**：1-B；2-B；3-T；4-B；5-准备 X、y → train_test_split → 建模型（Pipeline）→ fit → predict 并评估（和基准比较）；6-上车前不知道这些值，用了就是数据泄漏，模型在实际使用时无法得到它们，测试分数会虚高。

---

## 第 19 课 机器学习 II：分类与聚类

1. (S) 癌症筛查中最不能接受漏诊，应重点关注：A. 准确率　B. 精确率　C. 召回率　D. 训练时间
2. (S) 欺诈只占 1%，"全部预测为正常"的模型准确率为：A. 1%　B. 50%　C. 99%　D. 0%
3. (T/F) AUC = 0.5 表示模型和随机猜测差不多。
4. (S) K-Means 之前对特征做标准化，是因为：A. 加快速度　B. K-Means 按距离分组，单位大的特征会主导结果　C. 必须是正数　D. 没有必要
5. (C) 提高分类阈值，精确率和召回率通常怎样变化？
6. (C) 举一个机器学习模型可能带来不公平的例子，并说明如何防范。

**答案**：1-C；2-C；3-T；4-B；5-精确率上升、召回率下降；6-例如贷款审批模型使用性别、种族或其代理变量（邮编），导致某些群体被系统性拒绝；防范：审查特征、分群体评估错误率、保持可解释性、遵守相关法规。

---

## 第 20 课 期末项目

期末项目不设小测，按 L20 笔记本中的评分标准评分。建议设置同学互评表：每位同学为其他组的"问题清晰度 / 图表质量 / 结论可信度"各打 1–5 分，并写一条建议。

import re, glob, pathlib, os
EN = os.environ.get("COURSE_LANG") == "en"
DS = [("taxis", "纽约出租车行程（NYC TLC 抽样）"), ("titanic", "泰坦尼克号乘客"), ("penguins", "帕尔默企鹅"),
      ("tips", "餐厅小费"), ("mpg", "汽车油耗（UCI Auto MPG）"), ("diamonds", "钻石价格"), ("flights.csv", "国际航线月度客流"),
      ('load_dataset("flights")', "国际航线月度客流"), ("healthexp", "OECD 医疗支出与寿命"), ("owid-co2", "OWID 各国碳排放"),
      ("covid-19-data", "OWID 全球新冠数据（98 MB）"), ("seattle-weather", "西雅图每日天气"), ("flights-2k", "2001 年美国航班延误"),
      ("movies.json", "电影票房与评分"), ("apache_logs", "真实网站 Apache 访问日志"), ("stocks.csv", "科技股月度股价"),
      ("fmri", "fMRI 脑成像实验"), ("Telco-Customer-Churn", "IBM 电信客户流失"), ("auto-mpg.data", "UCI 原始汽车数据")]
DS_EN = {"纽约出租车行程（NYC TLC 抽样）": "NYC taxi trips (TLC sample)", "泰坦尼克号乘客": "Titanic passengers", "帕尔默企鹅": "Palmer penguins",
 "餐厅小费": "Restaurant tips", "汽车油耗（UCI Auto MPG）": "Car fuel economy (UCI Auto MPG)", "钻石价格": "Diamond prices",
 "国际航线月度客流": "Monthly airline passengers", "OECD 医疗支出与寿命": "OECD health spending & life expectancy",
 "OWID 各国碳排放": "OWID CO2 emissions by country", "OWID 全球新冠数据（98 MB）": "OWID global COVID-19 data (98 MB)",
 "西雅图每日天气": "Seattle daily weather", "2001 年美国航班延误": "2001 US flight delays", "电影票房与评分": "Movie box office & ratings",
 "真实网站 Apache 访问日志": "Real Apache web server logs", "科技股月度股价": "Monthly tech stock prices", "fMRI 脑成像实验": "fMRI brain imaging experiment",
 "IBM 电信客户流失": "IBM telecom customer churn", "UCI 原始汽车数据": "UCI raw auto data"}
if EN:
    DS = [(k, DS_EN[v]) for k, v in DS]
SRC, SEP = ("src_en", ", ") if EN else ("src", "、")
if EN:
    R_TITLE, R_PACE_SPLIT, R_PACE = r"^# (Lesson \d+: .+)$", "**Class pacing", r"\*\*Class pacing[^*]*\*\*: ?(.+)"
    R_SUBS, R_EXS, R_HWS = r"^### (Real example: .+|Example \d.+)$", r"^### (Exercise \d+[:( ].+)$", r"^### (Homework \d+: .+)$"
else:
    R_TITLE, R_PACE_SPLIT, R_PACE = r"^# (第 \d+ 课：.+)$", "**课堂节奏", r"\*\*课堂节奏[^*]*\*\*：(.+)"
    R_SUBS, R_EXS, R_HWS = r"^### (真实例子[：:].+|例子 \d.+)$", r"^### (练习 \d+[：（].+)$", r"^### (作业 \d+：.+)$"
lessons = []
for f in sorted(glob.glob(SRC + "/L*.py")):
    t = pathlib.Path(f).read_text()
    title = re.search(R_TITLE, t, re.M).group(1)
    goals = re.findall(r"^\d\. (.+)$", t.split(R_PACE_SPLIT)[0], re.M)
    pace = re.search(R_PACE, t)
    secs = [s for s in re.findall(r"^## (\d+\. .+)$", t, re.M)]
    subs = re.findall(R_SUBS, t, re.M)
    exs = re.findall(R_EXS, t, re.M)
    hws = re.findall(R_HWS, t, re.M)
    ds = []
    for key, name in DS:
        if key in t and name not in ds:
            ds.append(name)
    lessons.append(dict(stem=pathlib.Path(f).stem, title=title, goals=goals, pace=pace.group(1) if pace else "",
                        secs=secs, subs=subs, exs=exs, hws=hws, ds=ds))

if EN:
    exec(open(pathlib.Path(__file__).with_name("make_syllabus_en.py")).read())
    raise SystemExit
out = ["# Python 数据科学与 AI 应用 · 课程大纲（20 次课 × 2 小时）", "",
"本课程参照滑铁卢大学 WatSPEED《Python 2: Data Science and AI Applications》的模块结构（NumPy、Python 常用模块、pandas、数据清洗、Matplotlib、Seaborn）独立编写，并补充了 scikit-learn 机器学习入门和期末项目。所有讲义、例子、练习和作业均为原创，例子尽量使用真实的公开数据。", "",
"## 课程信息", "",
"- **对象**：已掌握 Python 基础（函数、循环、条件、列表、字典）的学生",
"- **形式**：每周 1 次（或 2 次）、每次 2 小时，共 40 小时；全部在 Google Colab 中完成，无需安装软件",
"- **每课材料**：一个 Colab 笔记本，含知识点讲解、可运行的例子、课堂练习（带自动检查）、课后作业；另有教师版（含全部答案）和小测题",
"- **考核建议**：课后作业 40% ＋ 每课小测 20% ＋ 期末项目 40%", "",
"## 课程总览", "", "| 课次 | 主题 | 真实数据 | 课堂练习 | 课后作业 |", "|---|---|---|---|---|"]
for i, L in enumerate(lessons, 1):
    out.append(f"| {i} | {L['title'].split('：',1)[1]} | {'、'.join(L['ds'][:4]) or '—'} | {len(L['exs'])} | {len(L['hws'])} |")
out += ["", "## 模块对应关系", "",
"| 原课程模块 | 本课程课次 |", "|---|---|",
"| Module 1: Introduction to NumPy | 第 2 课 |", "| Module 2: Advanced NumPy | 第 3、4 课 |",
"| Module 3: Other Python Modules（time、datetime/zoneinfo、CSV、JSON、正则、logging、ipytest） | 第 5、6 课 |",
"| Module 4: Pandas | 第 7、8 课 |", "| Module 5: Advanced pandas（groupby、stack/unstack、透视、合并） | 第 9、10、11 课 |",
"| Module 6: Data Munging（大数据集、缺失与错误数据、增删数据、前后向填充） | 第 12、13 课 |",
"| Module 7: Graphing and Matplotlib（多项式、NumPy 绘图、Matplotlib 定制） | 第 14、15 课 |",
"| Module 8: Seaborn | 第 16、17 课 |", "| 补充：AI 应用（scikit-learn） | 第 18、19 课 |", "| 课程导入 / 期末项目 | 第 1、20 课 |", "",
"## 每课详细安排", ""]
for i, L in enumerate(lessons, 1):
    out += [f"### {L['title']}", "", f"📓 笔记本：`notebooks/{L['stem']}.ipynb`（教师版：`teacher/{L['stem']}_solutions.ipynb`）", ""]
    if L["pace"]:
        out += [f"**课堂节奏**：{L['pace']}", ""]
    if L["goals"]:
        out += ["**学习目标**", ""] + [f"{k}. {g}" for k, g in enumerate(L["goals"], 1)] + [""]
    if L["secs"]:
        out += ["**知识点**", ""] + [f"- {s.split('. ', 1)[1]}" for s in L["secs"]] + [""]
    if L["subs"]:
        out += ["**重点例子**", ""] + [f"- {s}" for s in L["subs"]] + [""]
    if L["ds"]:
        out += [f"**使用的数据**：{'、'.join(L['ds'])}", ""]
    if L["exs"]:
        out += ["**课堂练习**", ""] + [f"- {s}" for s in L["exs"]] + [""]
    if L["hws"]:
        out += ["**课后作业**", ""] + [f"- {s}" for s in L["hws"]] + [""]
    out += ["---", ""]
pathlib.Path("materials/syllabus.md").write_text("\n".join(out))
print(len(out), "lines")

# %% md
# 第 5 课：工具箱 I——计时、日期与时区、CSV 与 JSON

**本课目标**：学完这节课，你应该能够

1. 用 `time.perf_counter` 和 `timeit` / `%timeit` 测量代码耗时，用数据比较不同写法；
2. 用 `datetime` 解析、格式化、计算日期，用 `zoneinfo` 正确处理时区和夏令时，会处理 Unix 时间戳；
3. 用 `csv` 模块读写表格文件，用 `json` 模块读写嵌套数据，处理真实数据里的缺失值（`null`）；
4. 直接从网址读取公开数据，并把分析结果输出成 JSON 报告。

**课堂节奏（约 2 小时）**：计时 15 分钟 → 日期时区 35 分钟（含航班、跨国会议两个案例）→ CSV/JSON 35 分钟（含天气、电影两个案例）→ 课堂练习 30 分钟 → 小结 5 分钟

# %% md
## 1. 计时：`time` 与 `timeit`

- `time.time()`：当前时间戳（秒），适合记录"什么时候"
- `time.perf_counter()`：高精度计时器，适合测量"花了多久"
- `timeit`：自动重复运行多次，结果更稳定。笔记本里可以直接用魔法命令 `%timeit`

# %%
import time, timeit

start = time.perf_counter()
total = sum(i * i for i in range(1_000_000))
print(f"耗时 {time.perf_counter() - start:.4f} 秒")

# 用 timeit 比较两种拼接字符串的写法（各运行 200 次）
words = ["data"] * 1000
t_plus = timeit.timeit(lambda: "".join(w for w in words), number=200)
def concat():
    s = ""
    for w in words:
        s += w
    return s
t_loop = timeit.timeit(concat, number=200)
print(f"join: {t_plus:.4f}s   +=: {t_loop:.4f}s")

# %%
# 魔法命令写法（只能在 Jupyter / Colab 里用）
%timeit sum(range(10_000))

# %% md
## 2. 日期时间：`datetime` 与 `zoneinfo`

核心类型：

- `date`（日期）、`time`（时刻）、`datetime`（日期+时刻）、`timedelta`（时间差）
- 字符串 → 时间：`datetime.strptime(文本, 格式)`；时间 → 字符串：`dt.strftime(格式)`
- ISO 格式最省心：`datetime.fromisoformat("2025-03-14T09:30:00")`

常用格式符：`%Y` 年、`%m` 月、`%d` 日、`%H` 时、`%M` 分、`%S` 秒、`%A` 星期名、`%b` 月份缩写。

# %%
from datetime import datetime, date, timedelta

dt = datetime.strptime("2025/03/14 09:30", "%Y/%m/%d %H:%M")
print(dt, "|", dt.strftime("%Y年%m月%d日 %A"))

deadline = dt + timedelta(days=10, hours=3)
print("截止时间:", deadline)
print("相差:", deadline - dt, "=", (deadline - dt).total_seconds() / 3600, "小时")

birthday = date(2000, 8, 15)
today = date(2025, 3, 14)
print("活了", (today - birthday).days, "天")
print("星期几（周一=0）:", today.weekday())

# %% md
### 时区：没有时区信息的时间是"有歧义"的

- **naive** datetime：不带时区，Python 不知道它是哪里的时间
- **aware** datetime：带 `tzinfo`，可以安全地换算、比较
- 用标准库 `zoneinfo.ZoneInfo("地区/城市")` 获取时区，会自动处理夏令时

**最佳实践**：存储和计算一律用 UTC，只在展示给人看时转换成本地时区。

# %%
from zoneinfo import ZoneInfo

toronto = ZoneInfo("America/Toronto")
shanghai = ZoneInfo("Asia/Shanghai")

meeting = datetime(2025, 3, 14, 9, 30, tzinfo=toronto)
print("多伦多:", meeting)
print("上海:  ", meeting.astimezone(shanghai))
print("UTC:   ", meeting.astimezone(ZoneInfo("UTC")))

# 夏令时：2025-03-09 多伦多从 UTC-5 变为 UTC-4
before = datetime(2025, 3, 8, 12, 0, tzinfo=toronto)
after = datetime(2025, 3, 10, 12, 0, tzinfo=toronto)
print(before.utcoffset(), after.utcoffset())

# %% md
### 真实例子：2001 年美国航班延误数据（JSON + 日期解析）

Vega 公开数据集里的 `flights-2k.json`：2000 条 2001 年美国国内航班记录，日期是 `"2001/01/01 06:55"` 这样的字符串。我们用 `json` 读入、用 `strptime` 解析时间，回答：**一天中什么时候起飞最容易延误？星期几最容易延误？**

# %%
import json, urllib.request
from collections import defaultdict

with urllib.request.urlopen("https://raw.githubusercontent.com/vega/vega-datasets/main/data/flights-2k.json") as resp:
    flights = json.load(resp)
print(len(flights), flights[0])

by_hour = defaultdict(list)
by_weekday = defaultdict(list)
for fl in flights:
    t = datetime.strptime(fl["date"], "%Y/%m/%d %H:%M")
    by_hour[t.hour].append(fl["delay"])
    by_weekday[t.strftime("%a")].append(fl["delay"])

print("\n起飞小时  航班数  平均延误(分钟)")
for h in sorted(by_hour):
    d = by_hour[h]
    print(f"{h:>6}    {len(d):>4}    {sum(d) / len(d):6.1f}")

print({k: round(sum(v) / len(v), 1) for k, v in by_weekday.items()})

# %% md
**发现**：清晨的航班平均提前到达或准点，越到晚上延误越严重——因为前面航班的延误会一路"传递"下去。这也是为什么商务出行常建议订早班机。

### 真实例子：跨国团队开会

你在多伦多，同事分别在温哥华、伦敦、上海。大家的工作时间都是当地 9:00–18:00。**多伦多时间几点开会，四个地方都在工作时间内？**

# %%
offices = {"Toronto": "America/Toronto", "Vancouver": "America/Vancouver",
           "London": "Europe/London", "Shanghai": "Asia/Shanghai"}
day = datetime(2025, 11, 12, tzinfo=ZoneInfo("America/Toronto"))

print("多伦多 | " + " | ".join(f"{c:>9}" for c in offices))
for h in range(0, 24):
    t = day.replace(hour=h)
    local_hours = [t.astimezone(ZoneInfo(z)).hour for z in offices.values()]
    ok = all(9 <= lh < 18 for lh in local_hours)
    if any(9 <= lh < 18 for lh in local_hours):
        print(f"{h:>5}:00 | " + " | ".join(f"{lh:>7}:00" for lh in local_hours) + ("  ✅" if ok else ""))

# %% md
**结论**：四地没有共同的工作时间（上海和温哥华相差 16 小时）。实际工作中只能轮流"牺牲"——这类问题用代码算一遍，比在脑子里换算可靠得多。

### 处理"时间戳"（Unix timestamp）

很多系统和 API 用"从 1970-01-01 UTC 起经过的秒数"表示时间。

# %%
ts = 1736937000
print(datetime.fromtimestamp(ts, tz=ZoneInfo("UTC")))
print(datetime.fromtimestamp(ts, tz=ZoneInfo("America/Toronto")))
print(int(datetime(2025, 1, 1, tzinfo=ZoneInfo("UTC")).timestamp()))

# %% md
## 3. 读写文件：`csv` 与 `json`

**CSV**（逗号分隔值）：表格数据最常见的格式。

- `csv.writer` / `csv.reader`：按行（列表）读写
- `csv.DictWriter` / `csv.DictReader`：按字典读写，带表头，更推荐
- 注意：读进来的全是**字符串**，需要自己转换类型

**JSON**：网络接口和配置文件最常见的格式，结构和 Python 的 dict / list 一一对应。

- `json.dumps(对象)` → 字符串；`json.loads(字符串)` → 对象
- `json.dump(对象, 文件)` / `json.load(文件)`：直接读写文件
- 中文要加 `ensure_ascii=False`，美观输出加 `indent=2`

# %%
import csv

rows = [
    {"name": "Alice", "city": "Toronto", "score": 88},
    {"name": "Bob", "city": "Waterloo", "score": 75},
    {"name": "张伟", "city": "上海", "score": 92},
]

with open("students.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["name", "city", "score"])
    writer.writeheader()
    writer.writerows(rows)

with open("students.csv", encoding="utf-8") as f:
    loaded = list(csv.DictReader(f))
print(loaded[0], type(loaded[0]["score"]))     # 注意 score 变成了字符串
avg = sum(int(r["score"]) for r in loaded) / len(loaded)
print("平均分:", round(avg, 2))

# %%
config = {"course": "Python 2", "sessions": 20, "topics": ["NumPy", "pandas", "Seaborn"],
          "teacher": {"name": "李老师", "email": None}}

text = json.dumps(config, ensure_ascii=False, indent=2)
print(text)

with open("config.json", "w", encoding="utf-8") as f:
    json.dump(config, f, ensure_ascii=False, indent=2)
with open("config.json", encoding="utf-8") as f:
    back = json.load(f)
print(back["topics"][1], back["teacher"]["email"])    # null -> None

# %% md
⚠️ JSON 不认识 `datetime`、`set`、NumPy 类型。遇到时先转换，例如 `dt.isoformat()`、`list(s)`、`int(np_value)`，或者传 `default=str`。

# %%
record = {"when": datetime(2025, 3, 14, 9, 30), "tags": {"a", "b"}}
print(json.dumps(record, default=str))

# %% md
### 真实例子：西雅图天气（用 `csv` 模块读网上的 CSV）

`seattle-weather.csv`：西雅图 2012–2015 年每天的降水、最高/最低气温、风速和天气类型。我们**只用标准库**回答：每年下雨天有多少？哪个月最潮湿？

# %%
import io

with urllib.request.urlopen("https://raw.githubusercontent.com/vega/vega-datasets/main/data/seattle-weather.csv") as resp:
    text = resp.read().decode("utf-8")
with open("seattle-weather.csv", "w", encoding="utf-8") as f:
    f.write(text)

rain_days = defaultdict(int)
month_precip = defaultdict(float)
with open("seattle-weather.csv", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    print("列名:", reader.fieldnames)
    for row in reader:
        d = date.fromisoformat(row["date"])
        if row["weather"] == "rain":
            rain_days[d.year] += 1
        month_precip[d.month] += float(row["precipitation"])

print("每年 rain 天数:", dict(rain_days))
wettest = max(month_precip, key=month_precip.get)
print("4 年累计降水最多的月份:", wettest, "月", round(month_precip[wettest], 1), "mm")

# %% md
### 真实例子：电影数据（嵌套 JSON、`null` 值）

`movies.json` 有 3000 多部电影，每部电影是一个字典，很多字段是 `null`（Python 里变成 `None`）。真实的 JSON 数据常常这样不完整，读的时候要处理。

**问题**：哪些导演的电影平均 IMDB 评分最高（至少 5 部作品）？投资回报率最高的电影是哪些？

# %%
with urllib.request.urlopen("https://raw.githubusercontent.com/vega/vega-datasets/main/data/movies.json") as resp:
    movies = json.load(resp)
print(len(movies))
print(json.dumps(movies[100], indent=2, ensure_ascii=False))

# %%
director_scores = defaultdict(list)
for m in movies:
    if m["Director"] and m["IMDB Rating"] is not None:
        director_scores[m["Director"]].append(m["IMDB Rating"])

top = sorted(((sum(v) / len(v), d, len(v)) for d, v in director_scores.items() if len(v) >= 5), reverse=True)[:5]
for avg, d, n in top:
    print(f"{d:<22} {avg:.2f}  ({n} 部)")

roi = [(m["Worldwide Gross"] / m["Production Budget"], m["Title"])
       for m in movies if m["Worldwide Gross"] and m["Production Budget"] and m["Production Budget"] >= 1_000_000]
for r, t in sorted(roi, reverse=True)[:5]:
    print(f"{t:<35} 回报 {r:.0f} 倍")

# %% md
### 把结果写成 JSON 报告

分析结果常常要交给别的程序（网页、仪表板）使用，JSON 是最通用的交换格式。

# %%
report = {
    "generated_at": datetime.now(ZoneInfo("UTC")).isoformat(timespec="seconds"),
    "top_directors": [{"director": d, "avg_imdb": round(a, 2), "n_movies": n} for a, d, n in top],
}
with open("movie_report.json", "w", encoding="utf-8") as f:
    json.dump(report, f, ensure_ascii=False, indent=2)
print(open("movie_report.json", encoding="utf-8").read())

# %% md
---
## 🧪 课堂练习

# %% md
### 练习 1：计时比较

用 `timeit.timeit(..., number=100)` 比较两种判断成员的方式：在一个含 10,000 个整数的 **list** 里查找 `9999`，和在同样内容的 **set** 里查找。把两个耗时存为 `t_list`、`t_set`，并打印哪个快、快多少倍。

# %%
nums_list = list(range(10_000))
nums_set = set(nums_list)
# BEGIN SOLUTION
t_list = timeit.timeit(lambda: 9999 in nums_list, number=100)
t_set = timeit.timeit(lambda: 9999 in nums_set, number=100)
# END SOLUTION
print(f"list: {t_list:.6f}s  set: {t_set:.6f}s  set 快约 {t_list / t_set:.0f} 倍")

# %% md
### 练习 2：航班时间

一架航班 **多伦多当地时间** 2025-07-01 22:40 起飞，飞行 13 小时 35 分钟，降落在上海。

1. 计算降落时的**上海当地时间** `arrive_sh`。
2. 用 `strftime` 把它格式化为类似 `"01月15日 星期三 08:05"` 这样的字符串 `label`（星期用中文，可以自己写一个列表映射 `weekday()`）。

# %%
# BEGIN SOLUTION
depart = datetime(2025, 7, 1, 22, 40, tzinfo=toronto)
arrive_sh = (depart + timedelta(hours=13, minutes=35)).astimezone(shanghai)
week_cn = ["星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日"]
label = arrive_sh.strftime("%m月%d日 ") + week_cn[arrive_sh.weekday()] + arrive_sh.strftime(" %H:%M")
# END SOLUTION
print(arrive_sh, label)

# %%
assert arrive_sh.utcoffset() == timedelta(hours=8)
assert (arrive_sh.month, arrive_sh.day, arrive_sh.hour, arrive_sh.minute) == (7, 3, 0, 15)
assert label == "07月03日 星期四 00:15"
print("✅ 练习 2 通过")

# %% md teacher
> 讲评要点：7 月份多伦多是夏令时 UTC-4，上海是 UTC+8，相差 12 小时；起飞时已是 UTC 7 月 2 日 02:40，再飞 13 小时 35 分、加上 8 小时时差，落地是上海 7 月 3 日凌晨。

# %% md
### 练习 3：天气数据的连续雨天

用上面下载的 `seattle-weather.csv`（用 `csv.DictReader` 读），找出**最长的连续降水日**（`precipitation > 0`）：从哪天开始、到哪天结束、一共几天。分别存为 `streak_start`、`streak_end`（`date` 类型）和 `streak_len`。

# %%
# BEGIN SOLUTION
best_len, cur_len, cur_start = 0, 0, None
with open("seattle-weather.csv", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        d = date.fromisoformat(row["date"])
        if float(row["precipitation"]) > 0:
            if cur_len == 0:
                cur_start = d
            cur_len += 1
            if cur_len > best_len:
                best_len, streak_start, streak_end = cur_len, cur_start, d
        else:
            cur_len = 0
streak_len = best_len
# END SOLUTION
print(streak_start, "→", streak_end, streak_len, "天")

# %%
assert (streak_end - streak_start).days + 1 == streak_len
assert streak_len == 19
print("✅ 练习 3 通过")

# %% md
### 练习 4：CSV → JSON

下面的 `orders` 是从网店后台导出的订单列表。把它写成 `orders.csv`（带表头），再读回来，计算每个订单的金额 `amount = qty * price`，最后把"带金额的订单列表 + 总金额"写成 `orders.json`，结构如下：

```json
{"orders": [{"id": "A1023", "qty": 3, "price": 19.99, "amount": 59.97}, ...], "total": 233.97}
```

金额保留两位小数。

# %%
orders = [{"id": "A1023", "qty": 3, "price": 19.99},
          {"id": "B2001", "qty": 12, "price": 4.5},
          {"id": "C0007", "qty": 1, "price": 120.0}]
# BEGIN SOLUTION
with open("orders.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["id", "qty", "price"])
    w.writeheader(); w.writerows(orders)

result = []
with open("orders.csv", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        qty, price = int(r["qty"]), float(r["price"])
        result.append({"id": r["id"], "qty": qty, "price": price, "amount": round(qty * price, 2)})
summary = {"orders": result, "total": round(sum(o["amount"] for o in result), 2)}
with open("orders.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)
# END SOLUTION
print(open("orders.json", encoding="utf-8").read())

# %%
with open("orders.json", encoding="utf-8") as f:
    chk = json.load(f)
assert chk["total"] == 233.97 and chk["orders"][1]["amount"] == 54.0
print("✅ 练习 4 通过")

# %% md
---
## 📝 课后作业

### 作业 1：航班延误报告（50 分）

继续使用 `flights-2k.json`：

1. 写函数 `load_flights(url)`，返回列表，每个元素是字典，`date` 字段已转换为 `datetime`；
2. 统计每个**出发机场**（`origin`）的航班数、平均延误、延误超过 30 分钟的比例，只保留航班数 ≥ 30 的机场，按平均延误从高到低排序；
3. 这些时间是机场当地时间。假设 `LAX`、`SFO`、`SJC` 在 `America/Los_Angeles`，其他机场在 `America/Chicago`，把每个航班的起飞时间统一换算成 **UTC**，找出 UTC 时间最早和最晚的航班；
4. 把第 2 步的结果和生成时间写成 `airport_report.json`；同时写一份 `airport_report.csv`。
5. 用 `%timeit` 比较两种统计方式的速度：(a) 对每个机场都遍历一遍全部航班；(b) 只遍历一遍、用字典累加。

# %%
# BEGIN SOLUTION
def load_flights(url):
    with urllib.request.urlopen(url) as resp:
        data = json.load(resp)
    for fl in data:
        fl["date"] = datetime.strptime(fl["date"], "%Y/%m/%d %H:%M")
    return data

fl = load_flights("https://raw.githubusercontent.com/vega/vega-datasets/main/data/flights-2k.json")

def stats_one_pass(fl):
    acc = defaultdict(lambda: [0, 0, 0])
    for f in fl:
        a = acc[f["origin"]]
        a[0] += 1; a[1] += f["delay"]; a[2] += f["delay"] > 30
    return {k: {"n": n, "avg_delay": round(s / n, 1), "late30_pct": round(l / n * 100, 1)}
            for k, (n, s, l) in acc.items() if n >= 30}

def stats_many_pass(fl):
    out = {}
    for ap in {f["origin"] for f in fl}:
        d = [f["delay"] for f in fl if f["origin"] == ap]
        if len(d) >= 30:
            out[ap] = {"n": len(d), "avg_delay": round(sum(d) / len(d), 1),
                       "late30_pct": round(sum(x > 30 for x in d) / len(d) * 100, 1)}
    return out

stats = dict(sorted(stats_one_pass(fl).items(), key=lambda kv: kv[1]["avg_delay"], reverse=True))
for k, v in stats.items():
    print(k, v)

west = {"LAX", "SFO", "SJC"}
for f in fl:
    tz = ZoneInfo("America/Los_Angeles") if f["origin"] in west else ZoneInfo("America/Chicago")
    f["utc"] = f["date"].replace(tzinfo=tz).astimezone(ZoneInfo("UTC"))
first = min(fl, key=lambda f: f["utc"]); last = max(fl, key=lambda f: f["utc"])
print("最早:", first["origin"], first["utc"], " 最晚:", last["origin"], last["utc"])

with open("airport_report.json", "w", encoding="utf-8") as f:
    json.dump({"generated_at": datetime.now(ZoneInfo("UTC")).isoformat(), "airports": stats}, f, indent=2)
with open("airport_report.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["origin", "n", "avg_delay", "late30_pct"])
    for k, v in stats.items():
        w.writerow([k, v["n"], v["avg_delay"], v["late30_pct"]])
# END SOLUTION

# %%
# BEGIN SOLUTION
%timeit stats_one_pass(fl)
%timeit stats_many_pass(fl)
# END SOLUTION

# %% md
### 作业 2：个人日程换算器（30 分）

写一个函数 `convert_schedule(events, to_zone)`：`events` 是列表，每个元素形如 `{"title": "周会", "start": "2025-03-09 09:00", "zone": "America/Toronto"}`。函数返回一个新列表：每个事件增加 `local_start`（换算到 `to_zone` 的字符串，格式 `"2025-03-09 22:00 (星期日)"`）。

用下面的 `events` 测试，换算到 `Asia/Shanghai`。注意 2025-03-09 是北美夏令时开始的日子，观察前后两天换算结果的差别，并用一句话解释。

# %%
events = [
    {"title": "周会", "start": "2025-03-07 09:00", "zone": "America/Toronto"},
    {"title": "周会", "start": "2025-03-10 09:00", "zone": "America/Toronto"},
    {"title": "伦敦客户电话", "start": "2025-03-31 15:30", "zone": "Europe/London"},
]
# BEGIN SOLUTION
WEEK = "一二三四五六日"
def convert_schedule(events, to_zone):
    out = []
    for e in events:
        start = datetime.strptime(e["start"], "%Y-%m-%d %H:%M").replace(tzinfo=ZoneInfo(e["zone"]))
        local = start.astimezone(ZoneInfo(to_zone))
        out.append({**e, "local_start": local.strftime("%Y-%m-%d %H:%M") + f" (星期{WEEK[local.weekday()]})"})
    return out

for e in convert_schedule(events, "Asia/Shanghai"):
    print(e["title"], e["start"], "→", e["local_start"])
# 3 月 7 日多伦多是 UTC-5，与上海差 13 小时；3 月 10 日已进入夏令时 UTC-4，只差 12 小时。
# END SOLUTION

# %% md
### 作业 3：思考题（20 分）

1. 为什么 `csv` 模块读进来的数字都是字符串？这样设计有什么好处和坏处？
2. 找一个你常用的网站或 App 的数据导出功能（如银行流水、运动记录），它导出的是 CSV 还是 JSON？截取几行（隐去隐私）说说它的结构。

# %% md
*在这里写你的答案：*

1.
2.

# %% md
---
## 本课小结

- 计时：`perf_counter` 测一次，`timeit` / `%timeit` 测多次取稳定值；先测量再优化。
- 时间：`strptime` / `strftime` 互转；带时区用 `ZoneInfo`；**存 UTC、展示本地**；时间戳用 `fromtimestamp(ts, tz=...)`。
- CSV：`DictReader` / `DictWriter`，读进来都是字符串，记得转换类型；写文件加 `newline=""`。
- JSON：`load` / `dump`，`null` ↔ `None`；中文 `ensure_ascii=False`；`datetime` 等类型要先转字符串。
- 网上的公开数据可以用 `urllib.request.urlopen` 直接读。

**下节课预告**：工具箱 II——正则表达式、日志和自动化测试。我们会分析一份真实的网站服务器日志。

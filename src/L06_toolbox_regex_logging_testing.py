# %% md
# 第 6 课：工具箱 II——正则表达式、日志与自动化测试

**本课目标**：学完这节课，你应该能够

1. 读懂并写出常用的正则表达式，用 `search`、`findall`、`finditer`、`sub`、`fullmatch` 提取、替换和校验文本；
2. 用正则解决真实的数据清洗问题：统一日期格式、解析服务器日志、提取金额和联系方式；
3. 用 `logging` 代替 `print`：设置级别、格式，同时输出到屏幕和文件；
4. 用 `assert` 和 `ipytest`（pytest）给数据处理函数写测试，理解"先写测试再改代码"的好处。

**课堂节奏（约 2 小时）**：正则 55 分钟（含电影数据、真实服务器日志）→ 日志 20 分钟 → 测试 20 分钟 → 课堂练习 25 分钟

# %%
# ipytest 在 Colab 上没有预装，先安装（只需运行一次）
%pip install -q ipytest

# %% md
## 4. 正则表达式：`re`

正则表达式是描述"文本模式"的小语言。常用符号：

| 符号 | 含义 | 符号 | 含义 |
|---|---|---|---|
| `\d` | 数字 | `\w` | 字母、数字、下划线 |
| `\s` | 空白 | `.` | 任意字符 |
| `+` | 1 次或更多 | `*` | 0 次或更多 |
| `?` | 0 或 1 次 | `{m,n}` | m 到 n 次 |
| `[abc]` | 其中之一 | `[^abc]` | 都不是 |
| `^` `$` | 开头 / 结尾 | `( )` | 分组（提取） |

常用函数：`re.search`（找第一个）、`re.findall`（找全部）、`re.sub`（替换）、`re.fullmatch`（整串匹配，常用于校验）。正则字符串前加 `r`（原始字符串）。

# %%
import re

log = """2025-03-14 09:12:01 ERROR user=alice ip=10.0.0.5 msg="Disk full"
2025-03-14 09:15:42 INFO user=bob ip=192.168.1.20 msg="Login ok"
2025-03-14 10:01:13 ERROR user=carol ip=10.0.0.7 msg="Timeout after 30s"
"""

print(re.findall(r"\d+\.\d+\.\d+\.\d+", log))            # 所有 IP
print(re.findall(r"user=(\w+)", log))                    # 分组：只取用户名
for m in re.finditer(r"^(\S+ \S+) (ERROR) user=(\w+).*msg=\"(.*)\"$", log, flags=re.M):
    print(m.group(1), m.group(3), "->", m.group(4))

# 命名分组更好读
m = re.search(r"(?P<date>\d{4}-\d{2}-\d{2})", log)
print(m["date"])

# %%
# 清洗：电话号码统一格式
phones = ["(519) 888-4567", "519.888.4567", "5198884567", "+1 519 888 4567"]
for p in phones:
    digits = re.sub(r"\D", "", p)[-10:]          # 去掉所有非数字，取后 10 位
    print(f"{p:>18} -> {digits[:3]}-{digits[3:6]}-{digits[6:]}")

# 校验：简单的邮箱格式检查
for e in ["a.b@uwaterloo.ca", "bad@", "x@y.z"]:
    print(e, bool(re.fullmatch(r"[\w.+-]+@[\w-]+(\.[\w-]+)+", e)))

# %% md
### 真实例子：清洗电影数据里的日期字符串

拿到一列日期字符串时，第一步是搞清楚**到底有几种写法**。一个实用技巧：用正则把数字换成 `9`、字母换成 `a`，看出每个值的"形状"，再统计每种形状出现几次。如果有多种形状，就为每种写一个解析规则。这是真实数据清洗中非常常见的任务。

# %%
import json, urllib.request
from collections import Counter
from datetime import datetime

with urllib.request.urlopen("https://raw.githubusercontent.com/vega/vega-datasets/main/data/movies.json") as resp:
    movies = json.load(resp)

def shape_of(s):
    """把字符串里的数字换成 9、字母换成 a，看出"格式的形状"。"""
    return re.sub(r"[A-Za-z]", "a", re.sub(r"\d", "9", s))

shapes = Counter(shape_of(m["Release Date"]) for m in movies if m["Release Date"])
print(shapes.most_common())

# %%
FORMATS = [
    (re.compile(r"^[A-Z][a-z]{2} \d{2} \d{4}$"), "%b %d %Y"),     # Jun 12 1998
    (re.compile(r"^\d{1,2}-[A-Z][a-z]{2}-\d{2}$"), "%d-%b-%y"),   # 12-Jun-98
    (re.compile(r"^\d{4}-\d{2}-\d{2}$"), "%Y-%m-%d"),
]

def parse_release(s):
    if not s:
        return None
    for pattern, fmt in FORMATS:
        if pattern.match(s):
            return datetime.strptime(s, fmt).date()
    return None

parsed = [parse_release(m["Release Date"]) for m in movies]
print("解析成功:", sum(p is not None for p in parsed), "/", len(movies))
print([p for p in parsed[:5]])

# %% md
这份数据的日期格式很统一（只有一种形状），但**格式对不代表内容对**。看看有没有"未来"上映的老电影：

⚠️ 这是经典的**两位数年份陷阱**：原始数据在某个环节用两位数存年份，`46` 被当成了 2046 而不是 1946（Python 的 `%y` 也会把 00–68 当作 2000 年代）。《太阳浴血记》（Duel in the Sun）明明是 1946 年的电影。

# %%
future = [(m["Title"], p) for m, p in zip(movies, parsed) if p and p.year > 2015]
print(len(future), future[:5])

# 修正：数据截止约 2010 年，晚于 2015 的年份减去 100
fixed = [p.replace(year=p.year - 100) if p and p.year > 2015 else p for p in parsed]
print([f for f, p in zip(fixed, parsed) if p and p.year > 2015][:5])

# %% md
### 真实例子：找出续集电影

用正则从片名中找出续集：片名以数字或罗马数字结尾（`Toy Story 2`、`Rocky III`），或者包含 `Part`。

# %%
sequel_re = re.compile(r"(\s(\d|II|III|IV|V|VI)(:|$))|\bPart\b")
sequels = [m["Title"] for m in movies if isinstance(m["Title"], str) and sequel_re.search(m["Title"])]
print(len(sequels))
print(sequels[:15])

# %% md
看结果会发现**误报**：`24 7: Twenty Four Seven`、`Def-Con 4`、`Volume 1` 都不是续集。正则只能匹配"形状"，不懂"意思"——用正则做分类时，一定要人工抽查结果，再决定是收紧规则还是接受一定的误差。

### 正则小技巧

- `re.compile` 预编译：同一个模式用很多次时更快、更清晰
- `re.IGNORECASE`（`re.I`）忽略大小写；`re.MULTILINE`（`re.M`）让 `^ $` 匹配每一行
- `re.VERBOSE`（`re.X`）可以在正则里换行、写注释，复杂模式更易读
- 贪婪 vs 非贪婪：`.*` 尽量多匹配，`.*?` 尽量少匹配

# %%
html = '<a href="/a.html">A</a> <a href="/b.html">B</a>'
print(re.findall(r'href="(.*)"', html))     # 贪婪：一口气吞到最后一个引号
print(re.findall(r'href="(.*?)"', html))    # 非贪婪：得到两个链接

price_re = re.compile(r"""
    (?P<currency>[$€¥])\s?      # 货币符号
    (?P<amount>\d{1,3}(,\d{3})*(\.\d+)?)   # 金额，允许千分位
""", re.X)
for m in price_re.finditer("原价 $1,299.00，现价 € 999，人民币 ¥8,888"):
    print(m["currency"], float(m["amount"].replace(",", "")))

# %% md
## 5. 日志：`logging`

`print` 适合临时调试；正式代码用 `logging`，因为它可以：

- 分级别：`DEBUG < INFO < WARNING < ERROR < CRITICAL`，按需过滤
- 自动加时间、模块名等信息
- 同时输出到屏幕和文件

# %%
import logging

logger = logging.getLogger("course")
logger.setLevel(logging.DEBUG)
logger.handlers.clear()                              # 笔记本里重复运行时防止重复输出

console = logging.StreamHandler()
console.setLevel(logging.INFO)                       # 屏幕只显示 INFO 及以上
file_handler = logging.FileHandler("run.log", mode="w", encoding="utf-8")
file_handler.setLevel(logging.DEBUG)                 # 文件记录全部
fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", "%H:%M:%S")
for h in (console, file_handler):
    h.setFormatter(fmt)
    logger.addHandler(h)

def safe_divide(a, b):
    logger.debug("safe_divide(%s, %s)", a, b)
    if b == 0:
        logger.warning("除数为 0，返回 None")
        return None
    return a / b

safe_divide(10, 2)
safe_divide(1, 0)
print("---- run.log 文件内容 ----")
print(open("run.log", encoding="utf-8").read())

# %% md
## 6. 测试：`assert` 与 `ipytest`

测试 = 用代码检查代码。最简单的是 `assert 条件, "失败时的提示"`。

`ipytest` 让我们在笔记本里运行 **pytest** 风格的测试：写若干个以 `test_` 开头的函数，然后用 `%%ipytest` 运行整个格子。

# %%
import ipytest
ipytest.autoconfig()

def normalize_phone(text):
    digits = re.sub(r"\D", "", text)
    if len(digits) == 11 and digits.startswith("1"):
        digits = digits[1:]
    if len(digits) != 10:
        raise ValueError(f"无效号码: {text}")
    return f"{digits[:3]}-{digits[3:6]}-{digits[6:]}"

# %%
%%ipytest -q
import pytest

def test_formats():
    assert normalize_phone("(519) 888-4567") == "519-888-4567"
    assert normalize_phone("+1 519 888 4567") == "519-888-4567"

def test_invalid():
    with pytest.raises(ValueError):
        normalize_phone("12345")

# %% md
---
## 🧪 课堂练习

# %% md
### 练习 1：正则提取订单

从下面的订单文本中提取所有订单，得到一个列表 `orders`，每个元素是字典 `{"id": "A1023", "qty": 3, "price": 19.99}`（`qty` 为 int，`price` 为 float）。

# %%
order_text = """订单 A1023：数量 3，单价 $19.99；订单 B2001：数量 12，单价 $4.5
备注……订单 C0007：数量 1，单价 $120.00"""
# BEGIN SOLUTION
pattern = r"订单 (\w+)：数量 (\d+)，单价 \$(\d+(?:\.\d+)?)"
orders = [{"id": i, "qty": int(q), "price": float(p)} for i, q, p in re.findall(pattern, order_text)]
# END SOLUTION
print(orders)

# %%
assert orders == [{"id": "A1023", "qty": 3, "price": 19.99},
                  {"id": "B2001", "qty": 12, "price": 4.5},
                  {"id": "C0007", "qty": 1, "price": 120.0}]
print("✅ 练习 1 通过")

# %% md
### 练习 2：校验与清洗用户输入

注册表单收集到了一批加拿大邮政编码，格式五花八门。加拿大邮编的规则是"字母数字字母 数字字母数字"，例如 `N2L 3G1`。

写函数 `clean_postal(s)`：去掉所有空格和连字符、转大写，如果符合规则就返回标准格式 `"N2L 3G1"`（中间一个空格），否则返回 `None`。

# %%
def clean_postal(s):
    # BEGIN SOLUTION
    t = re.sub(r"[\s-]", "", s).upper()
    if re.fullmatch(r"[A-Z]\d[A-Z]\d[A-Z]\d", t):
        return f"{t[:3]} {t[3:]}"
    return None
    # END SOLUTION

raw = ["n2l3g1", "N2L 3G1", "m5v-2t6", " K1A 0B1 ", "12345", "N2L 3G", "ABC DEF"]
print([clean_postal(s) for s in raw])

# %%
assert [clean_postal(s) for s in raw] == ["N2L 3G1", "N2L 3G1", "M5V 2T6", "K1A 0B1", None, None, None]
print("✅ 练习 2 通过")

# %% md
### 练习 3：给函数写测试

下面的 `parse_money(s)` 想把各种写法的金额字符串转成 float，但它有 bug。

1. 先在 `%%ipytest` 格子里写至少 4 个测试：`"$1,299.99"` → 1299.99、`"1299"` → 1299.0、`"-$45.10"` → -45.10、`"(30.00)"` → -30.0（会计记法里括号表示负数）；
2. 运行测试，看哪些失败；
3. 修改 `parse_money`，直到全部通过。

# %%
def parse_money(s):
    # BEGIN SOLUTION
    s = s.strip()
    negative = s.startswith("-") or (s.startswith("(") and s.endswith(")"))
    value = float(re.sub(r"[^\d.]", "", s))
    return -value if negative else value
    # END SOLUTION

# %%
%%ipytest -q
# BEGIN SOLUTION
def test_basic():
    assert parse_money("$1,299.99") == 1299.99
    assert parse_money("1299") == 1299.0

def test_negative():
    assert parse_money("-$45.10") == -45.10
    assert parse_money("(30.00)") == -30.0
# END SOLUTION

# %% md teacher
> 讲评提示：可以先给学生一个"有 bug 的版本"，例如 `return float(s.replace("$", ""))`，让他们看到测试失败再一步步修。这就是"测试驱动"的体验。

# %% md
### 练习 4：用日志记录清洗过程

改写下面的 `clean_records`：用 `logger` 代替 `print`。成功的记录用 `DEBUG`，跳过的记录用 `WARNING`（写明第几条、原因），最后用 `INFO` 汇总"成功 X 条，跳过 Y 条"。把日志同时写到 `clean.log`。

# %%
records = ["Ava, 88", "Ben, abc", "Chen,95", ", 70", "Dina , 77"]

def clean_records(records):
    # BEGIN SOLUTION
    ok, skipped = [], 0
    for i, r in enumerate(records, 1):
        m = re.fullmatch(r"\s*(\w+)\s*,\s*(\d+)\s*", r)
        if not m:
            logger.warning("第 %d 条格式错误，已跳过: %r", i, r)
            skipped += 1
            continue
        logger.debug("第 %d 条 OK: %s", i, m.groups())
        ok.append((m[1], int(m[2])))
    logger.info("成功 %d 条，跳过 %d 条", len(ok), skipped)
    return ok
    # END SOLUTION

# BEGIN SOLUTION
fh = logging.FileHandler("clean.log", mode="w", encoding="utf-8")
fh.setFormatter(fmt)
logger.addHandler(fh)
# END SOLUTION
print(clean_records(records))

# %%
assert clean_records(records) == [("Ava", 88), ("Chen", 95), ("Dina", 77)]
print("✅ 练习 4 通过")

# %% md
---
## 📝 课后作业

### 作业 1：真实网站服务器日志分析（60 分）

下面这份日志是一个真实网站 2015 年 5 月的 Apache 访问日志（共 10,000 行，由 Elastic 公开作为示例数据）。每行格式（Combined Log Format）：

```
83.149.9.216 - - [17/May/2015:10:05:03 +0000] "GET /presentations/logstash.png HTTP/1.1" 200 203023 "http://referer/" "Mozilla/5.0 ..."
IP            时间                         请求方法 路径                   协议       状态码 字节数 来源页面          浏览器标识(User-Agent)
```

请完成：

1. 写函数 `parse_line(line)`，用一个（建议用 `re.VERBOSE` 写的）正则解析出：`ip`、`time`（带时区的 `datetime`）、`method`、`path`、`status`（int）、`size`（int，`-` 记为 0）、`referer`、`agent`；无法解析返回 `None`；
2. 写函数 `analyze(lines)`：无法解析的行用 `logger.warning` 记录；返回字典，包括：总请求数、状态码分布、访问最多的 10 个路径、流量最大的 5 个 IP（按字节数）、**爬虫**请求占比（`agent` 中包含 `bot`、`spider`、`crawl`，不区分大小写）、按小时（UTC）的请求数；
3. 找出所有 404 请求中最常见的 5 个路径——这些是网站的"死链"，站长需要修复；
4. 把结果写成 `log_report.json`；
5. 用 `%%ipytest` 给 `parse_line` 写至少 3 个测试（正常行、字节数为 `-` 的行、损坏的行）。

# %%
import urllib.request
LOG_URL = "https://raw.githubusercontent.com/elastic/examples/master/Common%20Data%20Formats/apache_logs/apache_logs"
urllib.request.urlretrieve(LOG_URL, "apache_logs.txt")
with open("apache_logs.txt", encoding="utf-8", errors="replace") as f:
    lines = f.read().splitlines()
print(len(lines))
print(lines[0])

# %%
# BEGIN SOLUTION
LOG_RE = re.compile(r"""
    ^(?P<ip>\S+)\s\S+\s\S+\s
    \[(?P<time>[^\]]+)\]\s
    "(?P<method>[A-Z]+)\s(?P<path>\S+)\s[^"]*"\s
    (?P<status>\d{3})\s(?P<size>\d+|-)\s
    "(?P<referer>[^"]*)"\s"(?P<agent>[^"]*)"
""", re.X)

def parse_line(line):
    m = LOG_RE.match(line)
    if not m:
        return None
    d = m.groupdict()
    d["time"] = datetime.strptime(d["time"], "%d/%b/%Y:%H:%M:%S %z")
    d["status"] = int(d["status"])
    d["size"] = 0 if d["size"] == "-" else int(d["size"])
    return d

BOT_RE = re.compile(r"bot|spider|crawl", re.I)

def analyze(lines):
    recs = []
    for i, line in enumerate(lines, 1):
        r = parse_line(line)
        if r is None:
            logger.warning("第 %d 行无法解析: %.80s", i, line)
            continue
        recs.append(r)
    bytes_by_ip = Counter()
    for r in recs:
        bytes_by_ip[r["ip"]] += r["size"]
    return {
        "total": len(recs),
        "status": dict(Counter(r["status"] for r in recs).most_common()),
        "top_paths": Counter(r["path"] for r in recs).most_common(10),
        "top_ips_by_bytes": bytes_by_ip.most_common(5),
        "bot_share": round(sum(bool(BOT_RE.search(r["agent"])) for r in recs) / len(recs), 3),
        "by_hour_utc": dict(sorted(Counter(r["time"].hour for r in recs).items())),
        "top_404": Counter(r["path"] for r in recs if r["status"] == 404).most_common(5),
    }

report = analyze(lines)
for k, v in report.items():
    print(k, ":", v)
with open("log_report.json", "w", encoding="utf-8") as f:
    json.dump(report, f, indent=2)
# END SOLUTION

# %%
%%ipytest -q
# BEGIN SOLUTION
def test_normal():
    r = parse_line(lines[0])
    assert r["ip"] == "83.149.9.216" and r["status"] == 200 and r["size"] == 203023
    assert r["time"].utcoffset().total_seconds() == 0

def test_dash_size():
    line = '1.2.3.4 - - [20/May/2015:21:05:56 +0000] "GET /robots.txt HTTP/1.1" 200 - "-" "UA"'
    assert parse_line(line)["size"] == 0

def test_broken():
    assert parse_line("garbage line") is None
# END SOLUTION

# %% md
### 作业 2：写一个可靠的小工具（40 分）

写函数 `extract_contacts(text)`，从一段自由文本（比如邮件签名、网页"联系我们"）中提取所有**邮箱**和**北美电话号码**，返回 `{"emails": [...], "phones": [...]}`，电话统一为 `"519-888-4567"` 格式，结果去重并保持出现顺序。要求：

1. 至少 5 个 `%%ipytest` 测试，覆盖各种电话写法（`(519) 888-4567`、`519.888.4567`、`+1 519 888 4567`、`1-800-555-0199`）和邮箱写法（含 `+`、`.`、子域名）；
2. 用 `logging` 在 DEBUG 级别记录每次找到的内容；
3. 用下面的 `sample` 测试，并说出你的正则还有哪些已知局限。

# %%
sample = """Contact: Prof. Lee <j.lee+course@cs.uwaterloo.ca>, office (519) 888-4567 ext. 123.
Sales: sales@example.co.uk / 1-800-555-0199; fax 519.888.4500. Duplicate: J.Lee+course@cs.uwaterloo.ca"""
# BEGIN SOLUTION
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
PHONE_RE = re.compile(r"(?:\+?1[\s.-]?)?\(?(\d{3})\)?[\s.-]?(\d{3})[\s.-]?(\d{4})")

def extract_contacts(text):
    emails, phones = [], []
    for e in EMAIL_RE.findall(text):
        if e.lower() not in [x.lower() for x in emails]:
            logger.debug("email: %s", e)
            emails.append(e)
    for a, b, c in PHONE_RE.findall(text):
        p = f"{a}-{b}-{c}"
        if p not in phones:
            logger.debug("phone: %s", p)
            phones.append(p)
    return {"emails": emails, "phones": phones}

print(extract_contacts(sample))
# END SOLUTION

# %% md
---
## 本课小结

- 正则：`\d \w \s . + * ? {m,n} [] ^ $ ()`；`findall` 提取、`sub` 替换、`fullmatch` 校验；命名分组 `(?P<name>...)`；`re.X` 写注释；`.*?` 非贪婪。
- 真实数据清洗：先用"形状"统计看看有哪些格式，再逐一处理；当心两位数年份。
- 日志：`getLogger` + Handler + Formatter；分级别；可同时写屏幕和文件。
- 测试：`assert` 快速检查；`%%ipytest` 写成组的 pytest 测试；先写测试再修 bug。

**下节课预告**：pandas——今天几十行的解析和统计，换成 pandas 往往只要几行。

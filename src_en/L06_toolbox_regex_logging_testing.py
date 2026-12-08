# %% md
# Lesson 6: Toolbox II — Regular Expressions, Logging and Automated Testing

**Learning goals**: by the end of this lesson you should be able to

1. Read and write common regular expressions, and use `search`, `findall`, `finditer`, `sub` and `fullmatch` to extract, replace and validate text;
2. Solve real data-cleaning problems with regex: standardizing date formats, parsing server logs, extracting amounts and contact details;
3. Use `logging` instead of `print`: set levels and formats, and send output to both the screen and a file;
4. Write tests for data-processing functions with `assert` and `ipytest` (pytest), and see the benefit of "write the test first, then change the code".

**Class pacing (about 2 hours)**: regex 55 min (with movie data and a real server log) → logging 20 min → testing 20 min → in-class exercises 25 min

# %%
# ipytest is not preinstalled on Colab; install it first (only needs to run once)
%pip install -q ipytest

# %% md
## 4. Regular expressions: `re`

A regular expression is a small language for describing "text patterns". Common symbols:

| Symbol | Meaning | Symbol | Meaning |
|---|---|---|---|
| `\d` | digit | `\w` | letter, digit or underscore |
| `\s` | whitespace | `.` | any character |
| `+` | 1 or more times | `*` | 0 or more times |
| `?` | 0 or 1 time | `{m,n}` | m to n times |
| `[abc]` | one of these | `[^abc]` | none of these |
| `^` `$` | start / end | `( )` | group (capture) |

Common functions: `re.search` (first match), `re.findall` (all matches), `re.sub` (replace), `re.fullmatch` (whole-string match, often used for validation). Put `r` in front of a regex string (a raw string).

# %%
import re

log = """2025-03-14 09:12:01 ERROR user=alice ip=10.0.0.5 msg="Disk full"
2025-03-14 09:15:42 INFO user=bob ip=192.168.1.20 msg="Login ok"
2025-03-14 10:01:13 ERROR user=carol ip=10.0.0.7 msg="Timeout after 30s"
"""

print(re.findall(r"\d+\.\d+\.\d+\.\d+", log))            # all IPs
print(re.findall(r"user=(\w+)", log))                    # a group: capture only the user name
for m in re.finditer(r"^(\S+ \S+) (ERROR) user=(\w+).*msg=\"(.*)\"$", log, flags=re.M):
    print(m.group(1), m.group(3), "->", m.group(4))

# Named groups are easier to read
m = re.search(r"(?P<date>\d{4}-\d{2}-\d{2})", log)
print(m["date"])

# %%
# Cleaning: put phone numbers into one format
phones = ["(519) 888-4567", "519.888.4567", "5198884567", "+1 519 888 4567"]
for p in phones:
    digits = re.sub(r"\D", "", p)[-10:]          # remove every non-digit, keep the last 10
    print(f"{p:>18} -> {digits[:3]}-{digits[3:6]}-{digits[6:]}")

# Validation: a simple email format check
for e in ["a.b@uwaterloo.ca", "bad@", "x@y.z"]:
    print(e, bool(re.fullmatch(r"[\w.+-]+@[\w-]+(\.[\w-]+)+", e)))

# %% md
### Real example: cleaning the date strings in movie data

When you get a column of date strings, the first step is to find out **how many different formats there really are**. A practical trick: use regex to replace digits with `9` and letters with `a` to see each value's "shape", then count how often each shape occurs. If there are several shapes, write a parsing rule for each. This is a very common task in real data cleaning.

# %%
import json, urllib.request
from collections import Counter
from datetime import datetime

with urllib.request.urlopen("https://raw.githubusercontent.com/vega/vega-datasets/main/data/movies.json") as resp:
    movies = json.load(resp)

def shape_of(s):
    """Replace digits with 9 and letters with a, to reveal the 'shape' of the format."""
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
print("Parsed successfully:", sum(p is not None for p in parsed), "/", len(movies))
print([p for p in parsed[:5]])

# %% md
The dates in this data all have the same format (only one shape), but **a correct format doesn't mean correct content**. Let's look for old movies with a release date "in the future":

⚠️ This is the classic **two-digit year trap**: somewhere along the way the raw data stored years with two digits, and `46` was read as 2046 instead of 1946 (Python's `%y` also treats 00–68 as the 2000s). *Duel in the Sun* is clearly a 1946 film.

# %%
future = [(m["Title"], p) for m, p in zip(movies, parsed) if p and p.year > 2015]
print(len(future), future[:5])

# Fix: the data ends around 2010, so subtract 100 from any year after 2015
fixed = [p.replace(year=p.year - 100) if p and p.year > 2015 else p for p in parsed]
print([f for f, p in zip(fixed, parsed) if p and p.year > 2015][:5])

# %% md
### Real example: finding sequels

Use regex to find sequels in the titles: titles ending in a number or Roman numeral (`Toy Story 2`, `Rocky III`), or containing `Part`.

# %%
sequel_re = re.compile(r"(\s(\d|II|III|IV|V|VI)(:|$))|\bPart\b")
sequels = [m["Title"] for m in movies if isinstance(m["Title"], str) and sequel_re.search(m["Title"])]
print(len(sequels))
print(sequels[:15])

# %% md
Look at the results and you'll find **false positives**: `24 7: Twenty Four Seven`, `Def-Con 4` and `Volume 1` are not sequels. Regex can only match "shape", not "meaning"; when you classify with regex, always spot-check the results by hand, then decide whether to tighten the rule or accept some error.

### Regex tips

- `re.compile` pre-compiles: faster and clearer when the same pattern is used many times
- `re.IGNORECASE` (`re.I`) ignores case; `re.MULTILINE` (`re.M`) makes `^ $` match at every line
- `re.VERBOSE` (`re.X`) lets you break a regex across lines and add comments, so complex patterns are easier to read
- Greedy vs non-greedy: `.*` matches as much as possible, `.*?` as little as possible

# %%
html = '<a href="/a.html">A</a> <a href="/b.html">B</a>'
print(re.findall(r'href="(.*)"', html))     # greedy: swallows everything up to the last quote
print(re.findall(r'href="(.*?)"', html))    # non-greedy: gives the two links

price_re = re.compile(r"""
    (?P<currency>[$€¥])\s?      # currency symbol
    (?P<amount>\d{1,3}(,\d{3})*(\.\d+)?)   # amount, thousands separators allowed
""", re.X)
for m in price_re.finditer("Was $1,299.00, now € 999, or ¥8,888 in RMB"):
    print(m["currency"], float(m["amount"].replace(",", "")))

# %% md
## 5. Logging: `logging`

`print` is fine for quick debugging; real code uses `logging` because it can:

- Use levels: `DEBUG < INFO < WARNING < ERROR < CRITICAL`, filtered as needed
- Add the time, module name and other details automatically
- Write to the screen and a file at the same time

# %%
import logging

logger = logging.getLogger("course")
logger.setLevel(logging.DEBUG)
logger.handlers.clear()                              # avoid duplicate output when re-running in a notebook

console = logging.StreamHandler()
console.setLevel(logging.INFO)                       # the screen shows INFO and above only
file_handler = logging.FileHandler("run.log", mode="w", encoding="utf-8")
file_handler.setLevel(logging.DEBUG)                 # the file records everything
fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", "%H:%M:%S")
for h in (console, file_handler):
    h.setFormatter(fmt)
    logger.addHandler(h)

def safe_divide(a, b):
    logger.debug("safe_divide(%s, %s)", a, b)
    if b == 0:
        logger.warning("Divisor is 0, returning None")
        return None
    return a / b

safe_divide(10, 2)
safe_divide(1, 0)
print("---- contents of run.log ----")
print(open("run.log", encoding="utf-8").read())

# %% md
## 6. Testing: `assert` and `ipytest`

Testing = using code to check code. The simplest form is `assert condition, "message if it fails"`.

`ipytest` lets us run **pytest**-style tests inside a notebook: write several functions whose names start with `test_`, then run the whole cell with `%%ipytest`.

# %%
import ipytest
ipytest.autoconfig()

def normalize_phone(text):
    digits = re.sub(r"\D", "", text)
    if len(digits) == 11 and digits.startswith("1"):
        digits = digits[1:]
    if len(digits) != 10:
        raise ValueError(f"Invalid number: {text}")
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
## 🧪 In-class exercises

# %% md
### Exercise 1: Extracting orders with regex

Extract every order from the order text below into a list `orders`, where each element is a dict `{"id": "A1023", "qty": 3, "price": 19.99}` (`qty` an int, `price` a float).

# %%
order_text = """Order A1023: qty 3, unit price $19.99; Order B2001: qty 12, unit price $4.5
Note... Order C0007: qty 1, unit price $120.00"""
# BEGIN SOLUTION
pattern = r"Order (\w+): qty (\d+), unit price \$(\d+(?:\.\d+)?)"
orders = [{"id": i, "qty": int(q), "price": float(p)} for i, q, p in re.findall(pattern, order_text)]
# END SOLUTION
print(orders)

# %%
assert orders == [{"id": "A1023", "qty": 3, "price": 19.99},
                  {"id": "B2001", "qty": 12, "price": 4.5},
                  {"id": "C0007", "qty": 1, "price": 120.0}]
print("✅ Exercise 1 passed")

# %% md
### Exercise 2: Validating and cleaning user input

A sign-up form collected a batch of Canadian postal codes in all sorts of formats. A Canadian postal code is "letter digit letter digit letter digit", for example `N2L 3G1`.

Write a function `clean_postal(s)`: remove all spaces and hyphens and convert to upper case; if the result follows the rule, return the standard form `"N2L 3G1"` (one space in the middle), otherwise return `None`.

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
print("✅ Exercise 2 passed")

# %% md
### Exercise 3: Writing tests for a function

`parse_money(s)` below tries to turn amount strings written in various ways into a float, but it has bugs.

1. First write at least 4 tests in a `%%ipytest` cell: `"$1,299.99"` → 1299.99, `"1299"` → 1299.0, `"-$45.10"` → -45.10, `"(30.00)"` → -30.0 (in accounting notation, parentheses mean a negative number);
2. Run the tests and see which fail;
3. Fix `parse_money` until they all pass.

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
> Teaching tip: you can first give students a "buggy version", such as `return float(s.replace("$", ""))`, let them watch the tests fail, and fix it step by step. That is the "test-driven" experience.

# %% md
### Exercise 4: Logging the cleaning process

Rewrite `clean_records` below to use `logger` instead of `print`. Log successful records at `DEBUG`, skipped records at `WARNING` (with the record number and the reason), and finish with an `INFO` summary "X succeeded, Y skipped". Write the log to `clean.log` as well.

# %%
records = ["Ava, 88", "Ben, abc", "Chen,95", ", 70", "Dina , 77"]

def clean_records(records):
    # BEGIN SOLUTION
    ok, skipped = [], 0
    for i, r in enumerate(records, 1):
        m = re.fullmatch(r"\s*(\w+)\s*,\s*(\d+)\s*", r)
        if not m:
            logger.warning("Record %d is malformed, skipped: %r", i, r)
            skipped += 1
            continue
        logger.debug("Record %d OK: %s", i, m.groups())
        ok.append((m[1], int(m[2])))
    logger.info("%d succeeded, %d skipped", len(ok), skipped)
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
print("✅ Exercise 4 passed")

# %% md
---
## 📝 Homework

### Homework 1: Analyzing a real web server log (60 points)

The log below is a real website's Apache access log from May 2015 (10,000 lines, published by Elastic as sample data). Each line follows the Combined Log Format:

```
83.149.9.216 - - [17/May/2015:10:05:03 +0000] "GET /presentations/logstash.png HTTP/1.1" 200 203023 "http://referer/" "Mozilla/5.0 ..."
IP            time                         method   path                   protocol   status bytes  referer           user agent
```

Complete the following:

1. Write a function `parse_line(line)` that uses one regex (ideally written with `re.VERBOSE`) to extract `ip`, `time` (a time-zone-aware `datetime`), `method`, `path`, `status` (int), `size` (int, with `-` counted as 0), `referer` and `agent`; return `None` if the line can't be parsed;
2. Write a function `analyze(lines)`: log unparseable lines with `logger.warning`; return a dict with the total number of requests, the status code distribution, the 10 most requested paths, the 5 IPs with the most traffic (by bytes), the share of **crawler** requests (`agent` contains `bot`, `spider` or `crawl`, case-insensitive), and requests per hour (UTC);
3. Find the 5 most common paths among all 404 requests; these are the site's "dead links" that the webmaster needs to fix;
4. Write the results to `log_report.json`;
5. Write at least 3 `%%ipytest` tests for `parse_line` (a normal line, a line whose byte count is `-`, and a corrupted line).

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
            logger.warning("Line %d could not be parsed: %.80s", i, line)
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
### Homework 2: Write a reliable little tool (40 points)

Write a function `extract_contacts(text)` that extracts every **email address** and **North American phone number** from a piece of free text (an email signature, a "Contact us" page), returning `{"emails": [...], "phones": [...]}` with phones in the format `"519-888-4567"`, duplicates removed and the order of appearance kept. Requirements:

1. At least 5 `%%ipytest` tests covering various phone formats (`(519) 888-4567`, `519.888.4567`, `+1 519 888 4567`, `1-800-555-0199`) and email formats (with `+`, `.` and subdomains);
2. Use `logging` at DEBUG level to record everything that is found;
3. Test with the `sample` below, and describe the known limitations of your regex.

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
## Lesson summary

- Regex: `\d \w \s . + * ? {m,n} [] ^ $ ()`; `findall` to extract, `sub` to replace, `fullmatch` to validate; named groups `(?P<name>...)`; `re.X` for comments; `.*?` is non-greedy.
- Real data cleaning: first count the "shapes" to see which formats exist, then handle them one by one; watch out for two-digit years.
- Logging: `getLogger` + Handler + Formatter; levels; can write to the screen and a file at once.
- Testing: `assert` for quick checks; `%%ipytest` for groups of pytest tests; write the test first, then fix the bug.

**Next lesson**: pandas. Today's dozens of lines of parsing and counting often take just a few lines in pandas.

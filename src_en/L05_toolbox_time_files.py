# %% md
# Lesson 5: Toolbox I — Timing, Dates and Time Zones, CSV and JSON

**Learning goals**: by the end of this lesson you should be able to

1. Measure how long code takes with `time.perf_counter` and `timeit` / `%timeit`, and compare approaches with data;
2. Parse, format and compute dates with `datetime`, handle time zones and daylight saving time correctly with `zoneinfo`, and work with Unix timestamps;
3. Read and write tables with the `csv` module and nested data with the `json` module, handling missing values (`null`) in real data;
4. Read public data straight from a URL, and write analysis results out as a JSON report.

**Class pacing (about 2 hours)**: timing 15 min → dates and time zones 35 min (with two cases: flights and an international meeting) → CSV/JSON 35 min (with two cases: weather and movies) → in-class exercises 30 min → wrap-up 5 min

# %% md
## 1. Timing: `time` and `timeit`

- `time.time()`: the current timestamp (seconds); good for recording "when"
- `time.perf_counter()`: a high-resolution timer; good for measuring "how long"
- `timeit`: runs the code many times automatically, for more stable results. In a notebook you can use the magic command `%timeit`

# %%
import time, timeit

start = time.perf_counter()
total = sum(i * i for i in range(1_000_000))
print(f"Took {time.perf_counter() - start:.4f} seconds")

# Use timeit to compare two ways of building a string (200 runs each)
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
# Magic-command style (only works in Jupyter / Colab)
%timeit sum(range(10_000))

# %% md
## 2. Dates and times: `datetime` and `zoneinfo`

The core types:

- `date` (a date), `time` (a time of day), `datetime` (date + time), `timedelta` (a duration)
- String → time: `datetime.strptime(text, format)`; time → string: `dt.strftime(format)`
- ISO format is the least hassle: `datetime.fromisoformat("2025-03-14T09:30:00")`

Common format codes: `%Y` year, `%m` month, `%d` day, `%H` hour, `%M` minute, `%S` second, `%A` weekday name, `%b` abbreviated month name.

# %%
from datetime import datetime, date, timedelta

dt = datetime.strptime("2025/03/14 09:30", "%Y/%m/%d %H:%M")
print(dt, "|", dt.strftime("%B %d, %Y (%A)"))

deadline = dt + timedelta(days=10, hours=3)
print("Deadline:", deadline)
print("Difference:", deadline - dt, "=", (deadline - dt).total_seconds() / 3600, "hours")

birthday = date(2000, 8, 15)
today = date(2025, 3, 14)
print("Days alive:", (today - birthday).days)
print("Weekday (Monday=0):", today.weekday())

# %% md
### Time zones: a time without a time zone is ambiguous

- A **naive** datetime has no time zone; Python doesn't know where that time is
- An **aware** datetime carries `tzinfo`, so it can be converted and compared safely
- Use the standard library's `zoneinfo.ZoneInfo("Region/City")` to get a time zone; daylight saving time is handled automatically

**Best practice**: store and compute everything in UTC, and convert to local time only when showing it to people.

# %%
from zoneinfo import ZoneInfo

toronto = ZoneInfo("America/Toronto")
shanghai = ZoneInfo("Asia/Shanghai")

meeting = datetime(2025, 3, 14, 9, 30, tzinfo=toronto)
print("Toronto: ", meeting)
print("Shanghai:", meeting.astimezone(shanghai))
print("UTC:   ", meeting.astimezone(ZoneInfo("UTC")))

# Daylight saving time: on 2025-03-09 Toronto moves from UTC-5 to UTC-4
before = datetime(2025, 3, 8, 12, 0, tzinfo=toronto)
after = datetime(2025, 3, 10, 12, 0, tzinfo=toronto)
print(before.utcoffset(), after.utcoffset())

# %% md
### Real example: 2001 US flight delays (JSON + date parsing)

`flights-2k.json` from the Vega public datasets: 2,000 US domestic flights from 2001, with dates as strings like `"2001/01/01 06:55"`. We read it with `json`, parse the times with `strptime`, and ask: **at what time of day are departures most likely to be delayed? Which weekday?**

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

print("\nDep. hour  Flights  Avg delay (min)")
for h in sorted(by_hour):
    d = by_hour[h]
    print(f"{h:>6}    {len(d):>4}    {sum(d) / len(d):6.1f}")

print({k: round(sum(v) / len(v), 1) for k, v in by_weekday.items()})

# %% md
**Finding**: early-morning flights arrive early or on time on average, and delays grow as the day goes on, because earlier delays "propagate" through the schedule. That's why business travellers are often told to book the first flight of the day.

### Real example: a meeting for an international team

You are in Toronto, and your colleagues are in Vancouver, London and Shanghai. Everyone works 9:00–18:00 local time. **At what Toronto time can you meet so that all four places are within working hours?**

# %%
offices = {"Toronto": "America/Toronto", "Vancouver": "America/Vancouver",
           "London": "Europe/London", "Shanghai": "Asia/Shanghai"}
day = datetime(2025, 11, 12, tzinfo=ZoneInfo("America/Toronto"))

print("Toronto | " + " | ".join(f"{c:>9}" for c in offices))
for h in range(0, 24):
    t = day.replace(hour=h)
    local_hours = [t.astimezone(ZoneInfo(z)).hour for z in offices.values()]
    ok = all(9 <= lh < 18 for lh in local_hours)
    if any(9 <= lh < 18 for lh in local_hours):
        print(f"{h:>5}:00 | " + " | ".join(f"{lh:>7}:00" for lh in local_hours) + ("  ✅" if ok else ""))

# %% md
**Conclusion**: the four cities have no working hours in common (Shanghai and Vancouver are 16 hours apart). In practice someone has to take turns "sacrificing" an evening or early morning, and working it out in code is far more reliable than converting in your head.

### Handling Unix timestamps

Many systems and APIs represent time as "the number of seconds since 1970-01-01 UTC".

# %%
ts = 1736937000
print(datetime.fromtimestamp(ts, tz=ZoneInfo("UTC")))
print(datetime.fromtimestamp(ts, tz=ZoneInfo("America/Toronto")))
print(int(datetime(2025, 1, 1, tzinfo=ZoneInfo("UTC")).timestamp()))

# %% md
## 3. Reading and writing files: `csv` and `json`

**CSV** (comma-separated values): the most common format for tabular data.

- `csv.writer` / `csv.reader`: read and write rows as lists
- `csv.DictWriter` / `csv.DictReader`: read and write rows as dicts with a header row; recommended
- Note: everything read in is a **string**; you must convert types yourself

**JSON**: the most common format for web APIs and configuration files; its structure maps one-to-one onto Python dicts and lists.

- `json.dumps(obj)` → string; `json.loads(string)` → object
- `json.dump(obj, file)` / `json.load(file)`: read and write files directly
- For non-ASCII text (accents, Chinese, ...) pass `ensure_ascii=False`; for pretty output pass `indent=2`

# %%
import csv

rows = [
    {"name": "Alice", "city": "Toronto", "score": 88},
    {"name": "Bob", "city": "Waterloo", "score": 75},
    {"name": "Zoë", "city": "Montréal", "score": 92},
]

with open("students.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["name", "city", "score"])
    writer.writeheader()
    writer.writerows(rows)

with open("students.csv", encoding="utf-8") as f:
    loaded = list(csv.DictReader(f))
print(loaded[0], type(loaded[0]["score"]))     # note that score has become a string
avg = sum(int(r["score"]) for r in loaded) / len(loaded)
print("Average score:", round(avg, 2))

# %%
config = {"course": "Python 2", "sessions": 20, "topics": ["NumPy", "pandas", "Seaborn"],
          "teacher": {"name": "Prof. Côté", "email": None}}

text = json.dumps(config, ensure_ascii=False, indent=2)
print(text)

with open("config.json", "w", encoding="utf-8") as f:
    json.dump(config, f, ensure_ascii=False, indent=2)
with open("config.json", encoding="utf-8") as f:
    back = json.load(f)
print(back["topics"][1], back["teacher"]["email"])    # null -> None

# %% md
⚠️ JSON doesn't understand `datetime`, `set` or NumPy types. Convert them first, e.g. `dt.isoformat()`, `list(s)`, `int(np_value)`, or pass `default=str`.

# %%
record = {"when": datetime(2025, 3, 14, 9, 30), "tags": {"a", "b"}}
print(json.dumps(record, default=str))

# %% md
### Real example: Seattle weather (reading a CSV from the web with the `csv` module)

`seattle-weather.csv`: Seattle's daily precipitation, high/low temperature, wind speed and weather type for 2012–2015. Using **only the standard library**, we answer: how many rainy days are there each year? Which month is wettest?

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
    print("Columns:", reader.fieldnames)
    for row in reader:
        d = date.fromisoformat(row["date"])
        if row["weather"] == "rain":
            rain_days[d.year] += 1
        month_precip[d.month] += float(row["precipitation"])

print("Rain days per year:", dict(rain_days))
wettest = max(month_precip, key=month_precip.get)
print("Wettest month over 4 years: month", wettest, round(month_precip[wettest], 1), "mm")

# %% md
### Real example: movie data (nested JSON, `null` values)

`movies.json` has over 3,000 movies; each movie is a dict, and many fields are `null` (which becomes `None` in Python). Real JSON data is often incomplete like this, and you have to handle it when reading.

**Questions**: which directors have the highest average IMDB rating (at least 5 films)? Which movies had the highest return on investment?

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
    print(f"{d:<22} {avg:.2f}  ({n} films)")

roi = [(m["Worldwide Gross"] / m["Production Budget"], m["Title"])
       for m in movies if m["Worldwide Gross"] and m["Production Budget"] and m["Production Budget"] >= 1_000_000]
for r, t in sorted(roi, reverse=True)[:5]:
    print(f"{t:<35} return {r:.0f}x")

# %% md
### Writing results as a JSON report

Analysis results are often handed to other programs (web pages, dashboards), and JSON is the most universal exchange format.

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
## 🧪 In-class exercises

# %% md
### Exercise 1: Timing comparison

Use `timeit.timeit(..., number=100)` to compare two ways of testing membership: looking up `9999` in a **list** of 10,000 integers, and in a **set** with the same contents. Store the two times as `t_list` and `t_set`, and print which is faster and by how many times.

# %%
nums_list = list(range(10_000))
nums_set = set(nums_list)
# BEGIN SOLUTION
t_list = timeit.timeit(lambda: 9999 in nums_list, number=100)
t_set = timeit.timeit(lambda: 9999 in nums_set, number=100)
# END SOLUTION
print(f"list: {t_list:.6f}s  set: {t_set:.6f}s  set is about {t_list / t_set:.0f}x faster")

# %% md
### Exercise 2: Flight times

A flight departs at 2025-07-01 22:40 **Toronto local time**, flies for 13 hours 35 minutes, and lands in Shanghai.

1. Compute the **Shanghai local time** of landing, `arrive_sh`.
2. Use `strftime` to format it as a string `label` like `"Jan 15 Wednesday 08:05"` (month abbreviation, day, weekday name, time).

# %%
# BEGIN SOLUTION
depart = datetime(2025, 7, 1, 22, 40, tzinfo=toronto)
arrive_sh = (depart + timedelta(hours=13, minutes=35)).astimezone(shanghai)
# %b = month abbreviation, %d = day, %A = weekday name
label = arrive_sh.strftime("%b %d %A %H:%M")
# END SOLUTION
print(arrive_sh, label)

# %%
assert arrive_sh.utcoffset() == timedelta(hours=8)
assert (arrive_sh.month, arrive_sh.day, arrive_sh.hour, arrive_sh.minute) == (7, 3, 0, 15)
assert label == "Jul 03 Thursday 00:15"
print("✅ Exercise 2 passed")

# %% md teacher
> Discussion points: in July Toronto is on daylight saving time, UTC-4, and Shanghai is UTC+8, 12 hours apart. At departure it is already 02:40 UTC on July 2; add 13 h 35 min of flying and the 8-hour offset, and you land in Shanghai in the small hours of July 3.

# %% md
### Exercise 3: Longest rainy streak in the weather data

Using the `seattle-weather.csv` downloaded above (read it with `csv.DictReader`), find the **longest run of consecutive days with precipitation** (`precipitation > 0`): when it started, when it ended and how many days it lasted. Store them as `streak_start`, `streak_end` (of type `date`) and `streak_len`.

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
print(streak_start, "→", streak_end, streak_len, "days")

# %%
assert (streak_end - streak_start).days + 1 == streak_len
assert streak_len == 19
print("✅ Exercise 3 passed")

# %% md
### Exercise 4: CSV → JSON

`orders` below is an order list exported from an online shop's back office. Write it to `orders.csv` (with a header), read it back, compute each order's amount `amount = qty * price`, and finally write "the orders with amounts + the grand total" to `orders.json` with this structure:

```json
{"orders": [{"id": "A1023", "qty": 3, "price": 19.99, "amount": 59.97}, ...], "total": 233.97}
```

Round amounts to two decimal places.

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
print("✅ Exercise 4 passed")

# %% md
---
## 📝 Homework

### Homework 1: Flight delay report (50 points)

Keep using `flights-2k.json`:

1. Write a function `load_flights(url)` that returns a list of dicts, with the `date` field already converted to `datetime`;
2. For each **origin airport** (`origin`), compute the number of flights, the average delay and the share of flights delayed more than 30 minutes; keep only airports with ≥ 30 flights, sorted by average delay from highest to lowest;
3. These times are airport local times. Assuming `LAX`, `SFO` and `SJC` are in `America/Los_Angeles` and all other airports are in `America/Chicago`, convert every departure time to **UTC** and find the flights with the earliest and latest UTC times;
4. Write the step-2 results plus the generation time to `airport_report.json`, and also write an `airport_report.csv`.
5. Use `%timeit` to compare two ways of computing the statistics: (a) loop over all flights once per airport; (b) loop once, accumulating in a dict.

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
print("Earliest:", first["origin"], first["utc"], " Latest:", last["origin"], last["utc"])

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
### Homework 2: A personal schedule converter (30 points)

Write a function `convert_schedule(events, to_zone)`. `events` is a list whose elements look like `{"title": "Weekly meeting", "start": "2025-03-09 09:00", "zone": "America/Toronto"}`. The function returns a new list in which each event gains `local_start` (the time converted to `to_zone`, as a string formatted `"2025-03-09 22:00 (Sun)"`).

Test it with the `events` below, converting to `Asia/Shanghai`. Note that 2025-03-09 is the day North American daylight saving time begins; look at how the results differ before and after that day, and explain why in one sentence.

# %%
events = [
    {"title": "Weekly meeting", "start": "2025-03-07 09:00", "zone": "America/Toronto"},
    {"title": "Weekly meeting", "start": "2025-03-10 09:00", "zone": "America/Toronto"},
    {"title": "London client call", "start": "2025-03-31 15:30", "zone": "Europe/London"},
]
# BEGIN SOLUTION
# %a gives the abbreviated weekday name (Mon, Tue, ...)
def convert_schedule(events, to_zone):
    out = []
    for e in events:
        start = datetime.strptime(e["start"], "%Y-%m-%d %H:%M").replace(tzinfo=ZoneInfo(e["zone"]))
        local = start.astimezone(ZoneInfo(to_zone))
        out.append({**e, "local_start": local.strftime("%Y-%m-%d %H:%M (%a)")})
    return out

for e in convert_schedule(events, "Asia/Shanghai"):
    print(e["title"], e["start"], "→", e["local_start"])
# On March 7 Toronto is UTC-5, 13 hours behind Shanghai; by March 10 daylight saving time (UTC-4) has started, so the gap is only 12 hours.
# END SOLUTION

# %% md
### Homework 3: Questions to think about (20 points)

1. Why are numbers read by the `csv` module all strings? What are the pros and cons of that design?
2. Find the data-export feature of a website or app you use often (bank statements, workout records, ...). Does it export CSV or JSON? Copy a few lines (hiding anything private) and describe the structure.

# %% md
*Write your answers here:*

1.
2.

# %% md
---
## Lesson summary

- Timing: `perf_counter` for a single measurement, `timeit` / `%timeit` for repeated runs and stable numbers; measure before you optimize.
- Time: convert with `strptime` / `strftime`; use `ZoneInfo` for time zones; **store UTC, display local**; timestamps via `fromtimestamp(ts, tz=...)`.
- CSV: `DictReader` / `DictWriter`; everything is read as a string, so convert types; pass `newline=""` when writing.
- JSON: `load` / `dump`, `null` ↔ `None`; non-ASCII text needs `ensure_ascii=False`; types like `datetime` must be converted to strings first.
- Public data on the web can be read directly with `urllib.request.urlopen`.

**Next lesson**: Toolbox II — regular expressions, logging and automated testing. We'll analyze a real web server log.

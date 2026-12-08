# English output for make_syllabus.py (exec'd with its globals: lessons, pathlib)
out = ["# Python for Data Science and AI Applications · Syllabus (20 sessions × 2 hours)", "",
"This course follows the module structure of the University of Waterloo WatSPEED course *Python 2: Data Science and AI Applications* (NumPy, other Python modules, pandas, data munging, Matplotlib, Seaborn), written independently and extended with an introduction to machine learning with scikit-learn and a capstone project. All notes, examples, exercises and homework are original, and the examples use real public data wherever possible.", "",
"## Course information", "",
"- **Audience**: students who already know Python basics (functions, loops, conditionals, lists, dictionaries)",
"- **Format**: one (or two) 2-hour sessions per week, 40 hours in total; everything runs in Google Colab, nothing to install",
"- **Materials per lesson**: one Colab notebook with explanations, runnable examples, in-class exercises (auto-checked) and homework; plus a teacher edition (with all solutions) and a short quiz",
"- **Suggested grading**: homework 40% + weekly quizzes 20% + capstone project 40%", "",
"## Overview", "", "| Session | Topic | Real data | Exercises | Homework |", "|---|---|---|---|---|"]
for i, L in enumerate(lessons, 1):
    out.append(f"| {i} | {L['title'].split(': ',1)[1]} | {', '.join(L['ds'][:4]) or '—'} | {len(L['exs'])} | {len(L['hws'])} |")
out += ["", "## Mapping to the original modules", "",
"| Original module | Sessions in this course |", "|---|---|",
"| Module 1: Introduction to NumPy | Lesson 2 |", "| Module 2: Advanced NumPy | Lessons 3, 4 |",
"| Module 3: Other Python Modules (time, datetime/zoneinfo, CSV, JSON, regex, logging, ipytest) | Lessons 5, 6 |",
"| Module 4: Pandas | Lessons 7, 8 |", "| Module 5: Advanced pandas (groupby, stack/unstack, pivoting, merging) | Lessons 9, 10, 11 |",
"| Module 6: Data Munging (large datasets, missing and bad data, adding/removing data, forward/backward fill) | Lessons 12, 13 |",
"| Module 7: Graphing and Matplotlib (polynomials, plotting with NumPy, customizing Matplotlib) | Lessons 14, 15 |",
"| Module 8: Seaborn | Lessons 16, 17 |", "| Extra: AI applications (scikit-learn) | Lessons 18, 19 |", "| Course intro / capstone project | Lessons 1, 20 |", "",
"## Lesson details", ""]
for i, L in enumerate(lessons, 1):
    out += [f"### {L['title']}", "", f"📓 Notebook: `notebooks/{L['stem']}.ipynb` (teacher edition: `teacher/{L['stem']}_solutions.ipynb`)", ""]
    if L["pace"]:
        out += [f"**Class pacing**: {L['pace']}", ""]
    if L["goals"]:
        out += ["**Learning goals**", ""] + [f"{k}. {g}" for k, g in enumerate(L["goals"], 1)] + [""]
    if L["secs"]:
        out += ["**Topics**", ""] + [f"- {s.split('. ', 1)[1]}" for s in L["secs"]] + [""]
    if L["subs"]:
        out += ["**Key examples**", ""] + [f"- {s}" for s in L["subs"]] + [""]
    if L["ds"]:
        out += [f"**Data used**: {', '.join(L['ds'])}", ""]
    if L["exs"]:
        out += ["**In-class exercises**", ""] + [f"- {s}" for s in L["exs"]] + [""]
    if L["hws"]:
        out += ["**Homework**", ""] + [f"- {s}" for s in L["hws"]] + [""]
    out += ["---", ""]
pathlib.Path("materials/syllabus.en.md").write_text("\n".join(out))
print(len(out), "lines (en)")

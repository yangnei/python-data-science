"""Build the GitHub Pages site for the Python 2 course.

usage: python3 site/build_site.py <student_nb_dir> <out_docs_dir>
env:   GH_REPO   e.g. yangnei/python-data-science
       NB_PATH   repo path of the notebooks folder, e.g. docs/notebooks
       SITE_LANG zh (default; English twin under en/) or en (English twin of the zh site, links back to ../)
"""
import os, re, sys, json, html, shutil, pathlib, zipfile
import markdown as mdlib


def render(text, number_h2=False):
    out = mdlib.markdown(text, extensions=["fenced_code", "tables", "md_in_html", "sane_lists"])
    out = out.replace('<code class="language-python">', '<code class="language-python hljs-pending">')
    if number_h2:
        k = [0]
        def sub(m):
            k[0] += 1
            return f'<h2 id="s{k[0]}">'
        out = re.sub(r"<h2>", sub, out)
    out = re.sub(r'<a href="(https?://[^"]+)"', r'<a href="\1" target="_blank" rel="noopener"', out)
    return out


HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
NB_DIR = pathlib.Path(sys.argv[1])
OUT = pathlib.Path(sys.argv[2])
GH_REPO = os.environ.get("GH_REPO", "yangnei/python-data-science")
NB_PATH = os.environ.get("NB_PATH", "docs/notebooks")
COLAB = f"https://colab.research.google.com/github/{GH_REPO}/blob/main/{NB_PATH}/"
EN = os.environ.get("SITE_LANG", "zh") == "en"
SUF = ".en" if EN else ""


def T(zh, en):
    return en if EN else zh


SITE_TITLE = T("Python 数据科学", "Python Data Science")
MODULES_EN = [
    ("Kickoff", "Course introduction", [1]),
    ("NumPy", "Arrays, broadcasting, simulation", [2, 3, 4]),
    ("Toolbox", "Time, files, regex, logging, tests", [5, 6]),
    ("pandas", "Read, select, transform", [7, 8]),
    ("Adv. pandas", "Group, reshape, merge", [9, 10, 11]),
    ("Cleaning", "Missing values, outliers, big data", [12, 13]),
    ("Matplotlib", "Function plots and chart types", [14, 15]),
    ("Seaborn", "Statistical graphics", [16, 17]),
    ("ML", "Getting started with scikit-learn", [18, 19]),
    ("Capstone", "Presentations and peer review", [20]),
]
MODULES = [
    ("开篇", "课程导入", [1]),
    ("NumPy", "数组、广播、随机模拟", [2, 3, 4]),
    ("工具箱", "时间、文件、正则、日志、测试", [5, 6]),
    ("pandas", "读取、选取、变换", [7, 8]),
    ("pandas 进阶", "分组、重塑、合并", [9, 10, 11]),
    ("数据清洗", "缺失、异常、大数据集", [12, 13]),
    ("Matplotlib", "函数图像与各类图表", [14, 15]),
    ("Seaborn", "统计图表", [16, 17]),
    ("机器学习", "scikit-learn 入门", [18, 19]),
    ("期末项目", "展示与互评", [20]),
]
if EN:
    MODULES = MODULES_EN

e = html.escape


def esc_script(s):
    return s.replace("</script", "<\\/script")


# ---------- lessons ----------
lessons = []
for p in sorted(NB_DIR.glob("L*.ipynb")):
    n = int(p.name[1:3])
    nb = json.loads(p.read_text())
    lessons.append(dict(n=n, stem=p.stem, nb=nb, path=p))
assert [l["n"] for l in lessons] == list(range(1, 21)), [l["n"] for l in lessons]


def src(cell):
    s = cell["source"]
    return "".join(s) if isinstance(s, list) else s


def h2_list(md):
    """'## ' headings in markdown text, skipping fenced code."""
    out, fence = [], False
    for line in md.splitlines():
        if line.lstrip().startswith("```"):
            fence = not fence
        elif not fence and line.startswith("## "):
            out.append(line[3:].strip())
    return out


def strip_md(t):
    return re.sub(r"[`*_]", "", t)


# syllabus: per-lesson data column + overview rows
syl = (ROOT / f"materials/syllabus{SUF}.md").read_text()
data_col = {}
for m in re.finditer(r"^\| (\d+) \| (.+?) \| (.+?) \| \d+ \| \d+ \|$", syl, re.M):
    data_col[int(m.group(1))] = m.group(3)

# quizzes per lesson
quiz = {}
qtext = (ROOT / f"materials/quizzes{SUF}.md").read_text()
for block in re.split(r"^## ", qtext, flags=re.M)[1:]:
    m = re.match(T(r"第 (\d+) 课[^\n]*\n", r"Lesson (\d+)[^\n]*\n"), block)
    if not m:
        continue
    body = block[m.end():].split("\n---")[0].strip()
    qs, _, ans = body.partition(T("**答案**：", "**Answers**: "))
    quiz[int(m.group(1))] = (qs.strip(), ans.strip())

for l in lessons:
    cells = l["nb"]["cells"]
    first = src(cells[0])
    title = first.splitlines()[0].lstrip("# ").strip()
    m = re.match(T(r"第 \d+ 课：(.+)", r"Lesson \d+: (.+)"), title)
    full = m.group(1) if m else title
    main_t, _, sub_t = full.partition(T("——", " — "))
    l.update(title=title, main=main_t, sub=sub_t, full=full)
    parts = []
    for c in cells:
        if c["cell_type"] == "markdown":
            parts.append(src(c))
        elif c["cell_type"] == "code":
            parts.append("```python\n" + src(c) + "\n```")
    md = "\n\n".join(parts)
    l["md"] = md
    l["h2"] = [strip_md(h) for h in h2_list(md)]


# ---------- shared chrome ----------
def page(title, body, active="", page_id="", fname="index.html"):
    nav = [f'<a href="index.html"{" class=\"active\"" if active=="home" else ""}>{T("首页", "Home")}</a>',
           f'<a href="index.html#toc">{T("目录", "Contents")}</a>']
    for name, _, ns in MODULES[1:-1]:
        first = lessons[ns[0] - 1]
        cls = ' class="active"' if active in [f"L{n:02d}" for n in ns] else ""
        nav.append(f'<a href="{first["stem"]}.html"{cls} title="{T(f'第 {ns[0]}–{ns[-1]} 课', f'Lessons {ns[0]}–{ns[-1]}')}">{e(name)}</a>')
    nav.append(f'<a href="syllabus.html"{" class=\"active\"" if active=="syllabus" else ""}>{T("课程安排", "Syllabus")}</a>')
    nav.append(f'<a class="dl" href="python2-notebooks.zip" download title="{T("全部学生版 notebook", "All student notebooks")}">.ipynb&nbsp;&#8595;</a>')
    other = ("../" if EN else "en/") + fname
    tools = []
    tools.append(f'<a class="lang-toggle" href="{other}" hreflang="{T("en", "zh-CN")}" title="{T("English version", "中文版")}">{T("EN", "中文")}</a>')
    tools.append(f'<button class="theme-toggle" type="button" aria-label="{T("切换明暗主题", "Toggle light/dark theme")}" title="{T("切换明暗", "Toggle theme")}"><span class="ti-moon" aria-hidden="true">&#9790;</span><span class="ti-sun" aria-hidden="true">&#9728;</span></button>')
    return f"""<!doctype html>
<html lang="{T("zh-CN", "en")}">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<script>(function(){{try{{var t=localStorage.getItem("lp.theme");if(t!=="light"&&t!=="dark"){{t="light";}}document.documentElement.setAttribute("data-theme",t);}}catch(e){{}}}})();</script>
<title>{e(title)}</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:ital,wght@0,400;0,500;0,600;1,400&family=Newsreader:ital,opsz,wght@0,6..72,400;0,6..72,500;0,6..72,600;1,6..72,400&family=Space+Grotesk:wght@500;600;700&display=swap">
<link rel="stylesheet" href="assets/style.css">
<link rel="stylesheet" href="assets/course.css">
<link rel="stylesheet" href="https://cdn.jsdelivr.net/gh/highlightjs/cdn-release@11.9.0/build/styles/github-dark.min.css">
</head>
<body data-page="{page_id}">
<header class="site"><div class="nav-inner"><a class="brand" href="index.html">Python <span class="py">{T("数据科学", "Data Science")}</span></a><div class="nav-tools">{"".join(tools)}</div><nav class="nav-links">{"".join(nav)}</nav></div></header>
<main>
{body}
</main>
<script src="https://cdn.jsdelivr.net/gh/highlightjs/cdn-release@11.9.0/build/highlight.min.js"></script>
<script src="assets/course.js"></script>
</body>
</html>
"""


def colab_url(l):
    return COLAB + l["stem"] + ".ipynb"


# ---------- lesson pages ----------
for i, l in enumerate(lessons):
    n = l["n"]
    q = quiz.get(n)
    quiz_html = ""
    if q:
        quiz_html = f"""
  <h2 class="sec">{T("课后小测", "Quiz")}</h2>
  <div id="quiz" class="md">{render(q[0])}
<details><summary>{T("查看答案", "Show answers")}</summary>{render(q[1])}</details></div>"""
    prev_a = f'<a href="{lessons[i-1]["stem"]}.html">&larr; {T(f"第 {n-1} 课", f"Lesson {n-1}")}</a>' if i > 0 else f'<a href="index.html">&larr; {T("首页", "Home")}</a>'
    next_a = f'<a href="{lessons[i+1]["stem"]}.html">{T(f"第 {n+1} 课", f"Lesson {n+1}")} &rarr;</a>' if i < len(lessons) - 1 else f'<a href="syllabus.html">{T("课程安排", "Syllabus")} &rarr;</a>'
    body = f"""<article>
<aside class="nb-bar">
  <a class="nb-btn nb-primary" href="{e(colab_url(l))}" target="_blank" rel="noopener">{T("在 Colab 中打开本课", "Open this lesson in Colab")} &#8599;</a>
  <a class="nb-btn" href="notebooks/{l["stem"]}.ipynb" download>&#8595; {T("下载 .ipynb", "Download .ipynb")}</a>
  <span class="nb-tip">{T("在 Colab 里先点「文件 → 在云端硬盘中保存一份副本」，再开始做题。", "In Colab, first choose “File → Save a copy in Drive”, then start working.")}</span>
</aside>
  <div id="lesson" class="md">{render(l["md"], number_h2=True)}</div>
{quiz_html}
  <div class="page-foot">
    <button id="complete-btn" class="complete-btn" type="button">{T("标记本课完成", "Mark lesson complete")}</button>
    <div class="foot-nav">{prev_a}{next_a}</div>
  </div>
</article>"""
    (OUT / f'{l["stem"]}.html').write_text(page(T(f'第 {n} 课 · {l["full"]}', f'Lesson {n} · {l["full"]}'), body, f"L{n:02d}", l["stem"], f'{l["stem"]}.html'))


# ---------- home page with table of contents ----------
toc = []
for mi, (name, blurb, ns) in enumerate(MODULES):
    items = []
    for n in ns:
        l = lessons[n - 1]
        subs = "".join(
            f'<li><a href="{l["stem"]}.html#s{k+1}">{e(h)}</a></li>' for k, h in enumerate(l["h2"])
        )
        items.append(f"""<li class="toc-lesson" data-page="{l["stem"]}">
  <div class="toc-head"><span class="toc-n">{T(f"第 {n} 课", f"Lesson {n}")}</span><a class="toc-t" href="{l["stem"]}.html">{e(l["main"])}</a><span class="toc-done" aria-hidden="true">✓</span>
    <a class="toc-colab" href="{e(colab_url(l))}" target="_blank" rel="noopener" title="{T("在 Colab 中打开", "Open in Colab")}">Colab &#8599;</a></div>
  {f'<div class="toc-sub">{e(l["sub"])}</div>' if l["sub"] else ""}
  <div class="toc-data">{T("数据：", "Data: ")}{e(data_col.get(n, ""))}</div>
  <details class="toc-more"><summary>{T("本课小节", "Sections")}</summary><ol>{subs}</ol></details>
</li>""")
    toc.append(f"""<section class="toc-mod">
  <h3><span class="toc-mi">{mi:02d}</span>{e(name)}<span class="toc-blurb">{e(blurb)}</span></h3>
  <ol class="toc-list">{"".join(items)}</ol>
</section>""")

home_en = f"""<section class="hero">
  <h1 class="hero-title">Python <span class="py">Data Science</span></h1>
  <p class="hero-lead">20 sessions × 2 hours, from NumPy, pandas and data cleaning to Matplotlib / Seaborn visualization and a first taste of scikit-learn. Every session is a Colab notebook: concepts, examples on real data, auto-checked in-class exercises, and homework.</p>
  <figure class="repl">
<figcaption class="repl-bar">Colab — real NYC taxi data</figcaption>
<pre class="repl-body"><span class="c"># Card payers: which hours tip the highest share of the fare?</span>
<span class="p">&gt;&gt;&gt;</span> card = taxis[taxis.payment == <span class="o">"credit card"</span>]
<span class="p">&gt;&gt;&gt;</span> (card.tip / card.fare).groupby(card.pickup.dt.hour).mean().nlargest(3).round(3)
<span class="o">pickup
2     0.263
23    0.262
1     0.259</span></pre>
  </figure>
  <p class="dl-line"><a class="dl-btn" href="python2-notebooks.zip" download>&#8595; Download all 20 notebooks (.zip)</a>
  <span class="dl-note">or open any lesson in Colab from the contents below.</span></p>
  <p class="dl-note" style="margin:10px 0 0">这是英文版 · <a href="../index.html">切换到中文版</a></p>
</section>

<h2 class="sec" id="toc">Contents</h2>
<div class="toc">
{"".join(toc)}
</div>

<h2 class="sec">How to use</h2>
<ul class="resources">
  <li><strong>In class:</strong> click a lesson's “Colab &#8599;” to open it, then “File → Save a copy in Drive” so your changes are saved in your own Google Drive.</li>
  <li><strong>Exercises and homework:</strong> write your code where it says <code># TODO</code>, then run the check cell below it; <code>✅</code> means you got it right, and an <code>AssertionError</code> means take another look at the hints.</li>
  <li><strong>Data:</strong> all data comes from real public datasets on the web (seaborn-data, vega-datasets, Our World in Data and more). The code reads it straight from a URL, so there is nothing to download.</li>
  <li><a href="syllabus.html">Full syllabus</a>: learning goals, topics, exercises and homework for every lesson.</li>
</ul>
"""
home_zh = f"""<section class="hero">
  <h1 class="hero-title">Python <span class="py">数据科学</span></h1>
  <p class="hero-lead">20 讲 × 2 小时，从 NumPy、pandas、数据清洗，到 Matplotlib / Seaborn 可视化和 scikit-learn 入门。每一讲都是一个 Colab 笔记本：知识点、真实数据的例子、带自动检查的课堂练习和课后作业。</p>
  <figure class="repl">
    <figcaption class="repl-bar">Colab — 纽约出租车真实数据</figcaption>
    <pre class="repl-body"><span class="c"># 刷卡乘客：哪个钟点给的小费比例最高？</span>
<span class="p">&gt;&gt;&gt;</span> card = taxis[taxis.payment == <span class="o">"credit card"</span>]
<span class="p">&gt;&gt;&gt;</span> (card.tip / card.fare).groupby(card.pickup.dt.hour).mean().nlargest(3).round(3)
<span class="o">pickup
2     0.263
23    0.262
1     0.259</span></pre>
  </figure>
  <p class="dl-line"><a class="dl-btn" href="python2-notebooks.zip" download>&#8595; 下载全部 20 个 notebook（.zip）</a>
  <span class="dl-note">—— 也可以在下面的目录里逐课用 Colab 打开。</span></p>
  <p class="dl-note" style="margin:10px 0 0">English version · <a href="en/index.html">Switch to English</a></p>
</section>

<h2 class="sec" id="toc">课程目录</h2>
<div class="toc">
{"".join(toc)}
</div>

<h2 class="sec">怎么用</h2>
<ul class="resources">
  <li><strong>上课：</strong>点每课的「Colab &#8599;」直接打开，然后「文件 → 在云端硬盘中保存一份副本」，你的修改就保存在自己的 Google Drive 里。</li>
  <li><strong>练习和作业：</strong>写在 <code># TODO</code> 的位置，运行下面的检查格；出现 <code>✅</code> 就说明做对了，报 <code>AssertionError</code> 就再看看提示。</li>
  <li><strong>数据：</strong>所有数据都来自网上公开的真实数据集（seaborn-data、vega-datasets、Our World in Data 等），代码里直接用网址读取，不用另外下载。</li>
  <li><a href="syllabus.html">完整课程安排</a> —— 每课的学习目标、知识点、练习和作业清单。</li>
</ul>
"""

home = home_en if EN else home_zh
(OUT / "index.html").write_text(page(f"{SITE_TITLE} — {T('首页', 'Home')}", home, "home"))

# ---------- syllabus ----------
syl_md = re.sub(T(r"（教师版：`[^`]+`）", r" \(teacher edition: `[^`]+`\)"), "", syl)
by_stem = {l["stem"]: l for l in lessons}
syl_md = re.sub(
    T(r"📓 笔记本：`notebooks/(L\d\d_[a-z_]+)\.ipynb`", r"📓 Notebook: `notebooks/(L\d\d_[a-z_]+)\.ipynb`"),
    lambda m: T(f'📓 [打开第 {by_stem[m.group(1)]["n"]} 课页面]({m.group(1)}.html) · [在 Colab 中打开]({colab_url(by_stem[m.group(1)])})',
                f'📓 [Open the Lesson {by_stem[m.group(1)]["n"]} page]({m.group(1)}.html) · [Open in Colab]({colab_url(by_stem[m.group(1)])})'),
    syl_md,
)
syl_md = syl_md.replace("；另有教师版（含全部答案）和小测题", "；每课末尾有小测").replace(
    "; plus a teacher edition (with all solutions) and a short quiz", "; each lesson page ends with a short quiz")
body = f"""<article>
  <div id="syllabus" class="md">{render(syl_md)}</div>
</article>"""
(OUT / "syllabus.html").write_text(page(f"{SITE_TITLE} — {T('课程安排', 'Syllabus')}", body, "syllabus", "", "syllabus.html"))

# ---------- assets + notebooks ----------
(OUT / "assets").mkdir(exist_ok=True)
for f in ["style.css", "course.css", "course.js"]:
    shutil.copy(HERE / "assets" / f, OUT / "assets" / f)
(OUT / ".nojekyll").write_text("")
nbout = OUT / "notebooks"
nbout.mkdir(exist_ok=True)
for l in lessons:
    nb = json.loads(l["path"].read_text())
    badge = {
        "cell_type": "markdown", "metadata": {},
        "source": [f'<a href="{colab_url(l)}" target="_blank"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"/></a>'],
    }
    nb["cells"].insert(0, badge)
    (nbout / f'{l["stem"]}.ipynb').write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n")
with zipfile.ZipFile(OUT / "python2-notebooks.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for l in lessons:
        z.write(nbout / f'{l["stem"]}.ipynb', f'python2-notebooks/{l["stem"]}.ipynb')
print("site built:", OUT, "pages:", len(lessons) + 2)

"""Build the GitHub Pages site for the Python 2 course.

usage: python3 site/build_site.py <student_nb_dir> <out_docs_dir>
env:   GH_REPO   e.g. yangnei/python-data-science
       NB_PATH   repo path of the notebooks folder, e.g. docs/notebooks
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
SITE_TITLE = "Python 数据科学"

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
syl = (ROOT / "materials/syllabus.md").read_text()
data_col = {}
for m in re.finditer(r"^\| (\d+) \| (.+?) \| (.+?) \| \d+ \| \d+ \|$", syl, re.M):
    data_col[int(m.group(1))] = m.group(3)

# quizzes per lesson
quiz = {}
qtext = (ROOT / "materials/quizzes.md").read_text()
for block in re.split(r"^## ", qtext, flags=re.M)[1:]:
    m = re.match(r"第 (\d+) 课[^\n]*\n", block)
    if not m:
        continue
    body = block[m.end():].split("\n---")[0].strip()
    qs, _, ans = body.partition("**答案**：")
    quiz[int(m.group(1))] = (qs.strip(), ans.strip())

for l in lessons:
    cells = l["nb"]["cells"]
    first = src(cells[0])
    title = first.splitlines()[0].lstrip("# ").strip()
    m = re.match(r"第 \d+ 课：(.+)", title)
    full = m.group(1) if m else title
    main_t, _, sub_t = full.partition("——")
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
def page(title, body, active="", page_id=""):
    nav = [f'<a href="index.html"{" class=\"active\"" if active=="home" else ""}>首页</a>',
           f'<a href="index.html#toc">目录</a>']
    for name, _, ns in MODULES[1:-1]:
        first = lessons[ns[0] - 1]
        cls = ' class="active"' if active in [f"L{n:02d}" for n in ns] else ""
        nav.append(f'<a href="{first["stem"]}.html"{cls} title="第 {ns[0]}–{ns[-1]} 课">{e(name)}</a>')
    nav.append(f'<a href="syllabus.html"{" class=\"active\"" if active=="syllabus" else ""}>课程安排</a>')
    nav.append('<a class="dl" href="python2-notebooks.zip" download title="全部学生版 notebook">.ipynb&nbsp;&#8595;</a>')
    nav.append('<button class="theme-toggle" type="button" aria-label="切换明暗主题" title="切换明暗"><span class="ti-moon" aria-hidden="true">&#9790;</span><span class="ti-sun" aria-hidden="true">&#9728;</span></button>')
    return f"""<!doctype html>
<html lang="zh-CN">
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
<header class="site"><div class="nav-inner"><a class="brand" href="index.html">Python <span class="py">数据科学</span></a><nav class="nav-links">{"".join(nav)}</nav></div></header>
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
  <h2 class="sec">课后小测</h2>
  <div id="quiz" class="md">{render(q[0])}
<details><summary>查看答案</summary>{render(q[1])}</details></div>"""
    prev_a = f'<a href="{lessons[i-1]["stem"]}.html">&larr; 第 {n-1} 课</a>' if i > 0 else '<a href="index.html">&larr; 首页</a>'
    next_a = f'<a href="{lessons[i+1]["stem"]}.html">第 {n+1} 课 &rarr;</a>' if i < len(lessons) - 1 else '<a href="syllabus.html">课程安排 &rarr;</a>'
    body = f"""<article>
<aside class="nb-bar">
  <a class="nb-btn nb-primary" href="{e(colab_url(l))}" target="_blank" rel="noopener">在 Colab 中打开本课 &#8599;</a>
  <a class="nb-btn" href="notebooks/{l["stem"]}.ipynb" download>&#8595; 下载 .ipynb</a>
  <span class="nb-tip">在 Colab 里先点「文件 → 在云端硬盘中保存一份副本」，再开始做题。</span>
</aside>
  <div id="lesson" class="md">{render(l["md"], number_h2=True)}</div>
{quiz_html}
  <div class="page-foot">
    <button id="complete-btn" class="complete-btn" type="button">标记本课完成</button>
    <div class="foot-nav">{prev_a}{next_a}</div>
  </div>
</article>"""
    (OUT / f'{l["stem"]}.html').write_text(page(f'第 {n} 课 · {l["full"]}', body, f"L{n:02d}", l["stem"]))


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
  <div class="toc-head"><span class="toc-n">第 {n} 课</span><a class="toc-t" href="{l["stem"]}.html">{e(l["main"])}</a><span class="toc-done" aria-hidden="true">✓</span>
    <a class="toc-colab" href="{e(colab_url(l))}" target="_blank" rel="noopener" title="在 Colab 中打开">Colab &#8599;</a></div>
  {f'<div class="toc-sub">{e(l["sub"])}</div>' if l["sub"] else ""}
  <div class="toc-data">数据：{e(data_col.get(n, ""))}</div>
  <details class="toc-more"><summary>本课小节</summary><ol>{subs}</ol></details>
</li>""")
    toc.append(f"""<section class="toc-mod">
  <h3><span class="toc-mi">{mi:02d}</span>{e(name)}<span class="toc-blurb">{e(blurb)}</span></h3>
  <ol class="toc-list">{"".join(items)}</ol>
</section>""")

home = f"""<section class="hero">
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
(OUT / "index.html").write_text(page(f"{SITE_TITLE} — 首页", home, "home"))

# ---------- syllabus ----------
syl_md = re.sub(r"（教师版：`[^`]+`）", "", syl)
by_stem = {l["stem"]: l for l in lessons}
syl_md = re.sub(
    r"📓 笔记本：`notebooks/(L\d\d_[a-z_]+)\.ipynb`",
    lambda m: f'📓 [打开第 {by_stem[m.group(1)]["n"]} 课页面]({m.group(1)}.html) · [在 Colab 中打开]({colab_url(by_stem[m.group(1)])})',
    syl_md,
)
syl_md = syl_md.replace("；另有教师版（含全部答案）和小测题", "；每课末尾有小测")
body = f"""<article>
  <div id="syllabus" class="md">{render(syl_md)}</div>
</article>"""
(OUT / "syllabus.html").write_text(page(f"{SITE_TITLE} — 课程安排", body, "syllabus"))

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

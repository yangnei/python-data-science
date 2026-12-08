"""Build student/teacher .ipynb from percent-format sources.
Cell markers: '# %% md' (markdown), '# %%' (code).
In code cells, lines between '# BEGIN SOLUTION' and '# END SOLUTION' are
removed in the student version and replaced by a TODO line.
"""
import sys, re, pathlib, nbformat
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell

def parse(text):
    cells, kind, buf = [], None, []
    def flush():
        if kind is not None:
            body = "\n".join(buf).strip("\n")
            if body:
                cells.append((kind, body))
    for line in text.splitlines():
        if line.strip() == "# %% md":
            flush(); kind, buf = "md", []
        elif line.strip() == "# %% teacher":
            flush(); kind, buf = "code_teacher", []
        elif line.strip() == "# %% md teacher":
            flush(); kind, buf = "md_teacher", []
        elif line.strip() == "# %%":
            flush(); kind, buf = "code", []
        else:
            buf.append(line)
    flush()
    return cells

def strip_solution(code):
    out, skipping = [], False
    for line in code.splitlines():
        s = line.strip()
        if s == "# BEGIN SOLUTION":
            indent = line[: len(line) - len(line.lstrip())]
            out.append(indent + TODO)
            out.append(indent + "...")
            skipping = True
        elif s == "# END SOLUTION":
            skipping = False
        elif not skipping:
            out.append(line)
    return "\n".join(out)

def clean(code):
    return "\n".join(l for l in code.splitlines() if l.strip() not in ("# BEGIN SOLUTION", "# END SOLUTION"))

SNIPDIR = pathlib.Path(__file__).resolve().parent.parent / "snippets"
import os
EN = os.environ.get("COURSE_LANG") == "en"
TODO = "# TODO: write your code here" if EN else "# TODO: 在这里写你的代码"
TEACHER_TAG = " (Teacher edition, with solutions)" if EN else "（教师版 · 含答案）"

def expand(text):
    out = []
    for line in text.splitlines():
        if line.startswith("#@include "):
            name = line.split()[1]
            f = SNIPDIR / (name + (".en.py" if EN else ".py"))
            if not f.exists(): f = SNIPDIR / (name + ".py")
            out.append(f.read_text().rstrip("\n"))
        else:
            out.append(line)
    return "\n".join(out)

def build(src, outdir, repo_hint=None):
    cells = parse(expand(pathlib.Path(src).read_text()))
    stem = pathlib.Path(src).stem
    for variant in ("student", "teacher"):
        nb = new_notebook()
        nb.metadata["colab"] = {"provenance": [], "toc_visible": True}
        nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3"}
        nb.metadata["language_info"] = {"name": "python"}
        for kind, body in cells:
            if kind == "code_teacher":
                if variant == "teacher":
                    nb.cells.append(new_code_cell(clean(body)))
                continue
            if kind == "md_teacher":
                if variant == "teacher":
                    nb.cells.append(new_markdown_cell(body))
                continue
            if kind == "md":
                if variant == "teacher" and body.startswith("# "):
                    first, _, rest = body.partition("\n")
                    body = first + TEACHER_TAG + "\n" + rest
                nb.cells.append(new_markdown_cell(body))
            else:
                code = strip_solution(body) if variant == "student" else clean(body)
                nb.cells.append(new_code_cell(code))
        d = pathlib.Path(outdir) / variant
        d.mkdir(parents=True, exist_ok=True)
        name = f"{stem}.ipynb" if variant == "student" else f"{stem}_solutions.ipynb"
        nbformat.write(nb, d / name)

if __name__ == "__main__":
    outdir = sys.argv[1]
    for src in sys.argv[2:]:
        build(src, outdir)
        print("built", src)

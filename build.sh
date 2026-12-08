#!/bin/bash
# 重新生成网站：src/*.py（中文）和 src_en/*.py（英文）→ 学生版 notebook → docs/（GitHub Pages）
# 中文站在 docs/，英文站在 docs/en/，页面右上角可以互相切换。
# 教师版（含答案）生成到 teacher/（英文在 teacher/en/），该目录不进仓库（见 .gitignore）。
set -e
cd "$(dirname "$0")"
TMP=$(mktemp -d)
python3 tools/build_notebooks.py "$TMP/zh" src/*.py >/dev/null
COURSE_LANG=en python3 tools/build_notebooks.py "$TMP/en" src_en/*.py >/dev/null
rm -rf teacher && cp -r "$TMP/zh/teacher" teacher && cp -r "$TMP/en/teacher" teacher/en
python3 tools/make_syllabus.py
COURSE_LANG=en python3 tools/make_syllabus.py
rm -rf docs && mkdir -p docs/en
GH_REPO=yangnei/python-data-science NB_PATH=docs/notebooks python3 site/build_site.py "$TMP/zh/student" docs
GH_REPO=yangnei/python-data-science NB_PATH=docs/en/notebooks SITE_LANG=en python3 site/build_site.py "$TMP/en/student" docs/en
rm -rf "$TMP"
echo "done: docs/ (zh site), docs/en/ (English site), teacher/ (local only)"

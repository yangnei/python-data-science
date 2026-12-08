#!/bin/bash
# 重新生成网站：src/*.py → 学生版 notebook → docs/（GitHub Pages）
# 教师版（含答案）生成到 teacher/，该目录不进仓库（见 .gitignore）。
set -e
cd "$(dirname "$0")"
TMP=$(mktemp -d)
python3 tools/build_notebooks.py "$TMP" src/*.py >/dev/null
rm -rf teacher && cp -r "$TMP/teacher" teacher
python3 tools/make_syllabus.py
rm -rf docs && mkdir docs
GH_REPO=yangnei/python-data-science NB_PATH=docs/notebooks python3 site/build_site.py "$TMP/student" docs
rm -rf "$TMP"
echo "done: docs/ (site), teacher/ (local only)"

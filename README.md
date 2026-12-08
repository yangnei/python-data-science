# Python 数据科学（Python 2：数据科学与 AI 应用）

**课程网站：<https://yangnei.github.io/python-data-science/>** · **English: <https://yangnei.github.io/python-data-science/en/>**

20 讲 × 2 小时，参照 UWaterloo WatSPEED "Python 2: Data Science and AI Applications" 的 8 个模块编排，内容全部原创：NumPy → 常用工具模块 → pandas → pandas 进阶 → 数据清洗 → Matplotlib → Seaborn → scikit-learn 入门 → 期末项目。讲解用中文，代码和术语用英文；另有完整的英文版（每页右上角可以切换 中文 / EN）。

每一讲是一个 Colab 笔记本：知识点讲解、用真实公开数据的例子（seaborn-data、vega-datasets、Our World in Data、IBM Telco 等）、带 `assert` 自动检查的课堂练习和课后作业，网站上每课末尾另有小测。

## 学生怎么用

1. 打开课程网站，在「课程目录」里点某一课的 **Colab ↗**；
2. 在 Colab 里点 **文件 → 在云端硬盘中保存一份副本**，之后的修改都保存在自己的 Drive 里；
3. 在 `# TODO` 的位置写代码，运行检查格，看到 `✅` 就是做对了。

也可以在网站上一次下载全部 20 个 `.ipynb`。

## 仓库结构

```
├── docs/                  ← GitHub Pages 网站（由 build.sh 生成，不要手改）
│   ├── index.html         ← 首页 + 课程目录
│   ├── L01_….html …       ← 每课页面（Colab 链接、下载、小测）
│   ├── syllabus.html      ← 完整课程安排
│   ├── notebooks/         ← 学生版 .ipynb（Colab 从这里打开）
│   └── en/                ← 英文版网站（结构同上）
├── src/                   ← 每课的源文件（percent 格式 .py），改内容改这里
├── src_en/                ← 英文版源文件（行与 src/ 一一对应，改中文时记得同步）
├── materials/             ← syllabus.md、quizzes.md（英文：*.en.md）
├── snippets/              ← 公共代码片段（图表中文字体）
├── site/                  ← 网站生成脚本和样式
├── tools/                 ← notebook 生成、课程安排生成
└── build.sh               ← 一键重新生成
```

## 修改与重新生成

```bash
pip install nbformat markdown
./build.sh          # 生成 docs/ 和 docs/en/（网站 + 学生版）以及 teacher/（教师版，仅本地；英文在 teacher/en/）
git add -A && git commit -m "update" && git push
```

源文件约定：`# %% md` 文本格，`# %%` 代码格；`# BEGIN SOLUTION` / `# END SOLUTION` 之间的答案在学生版里换成 `# TODO`；`# %% md teacher` / `# %% teacher` 只出现在教师版。

**教师版（含全部答案）不放在这个公开仓库里**，`teacher/` 已加入 `.gitignore`。

## GitHub Pages 设置

Settings → Pages → Build and deployment：Source = *Deploy from a branch*，Branch = `main`，Folder = `/docs`。

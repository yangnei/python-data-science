# —— 让图表正常显示中文（Colab 默认字体没有中文，只需运行一次）——
import os, urllib.request
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
FONT_FILE = "NotoSansSC-Regular.otf"
if not os.path.exists(FONT_FILE):
    urllib.request.urlretrieve(
        "https://raw.githubusercontent.com/notofonts/noto-cjk/main/Sans/SubsetOTF/SC/NotoSansSC-Regular.otf",
        FONT_FILE)
fm.fontManager.addfont(FONT_FILE)
CN_FONT = fm.FontProperties(fname=FONT_FILE).get_name()
plt.rcParams["font.family"] = CN_FONT
plt.rcParams["axes.unicode_minus"] = False      # 负号正常显示

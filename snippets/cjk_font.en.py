# -- Font setup: lets charts show CJK text too (run once; English labels work without it) --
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
plt.rcParams["axes.unicode_minus"] = False      # render minus signs correctly

# -*- coding: utf-8 -*-
"""端到端演示：生成 m=0.7 的合成活动矩阵，估出 eta，落盘。"""

import json
import numpy as np

from calibrate2 import build
from threshold_probe import estimate_from_matrix

rng = np.random.default_rng(2026)
X = build(0.7, 1200, 8, rng)
np.save("demo_activity.npy", X)

r = estimate_from_matrix(X, q=None, bin_width=1, gap_factor=3.0)
print(json.dumps(r, ensure_ascii=False, indent=2))
print("\n真值 m=0.70，估计 eta=%.3f，偏差 %+.3f" % (r["eta"], r["eta"] - 0.70))

json.dump(r, open("demo_output.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=2)

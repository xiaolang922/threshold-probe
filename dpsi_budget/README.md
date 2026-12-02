# dpsi_budget — 反馈项逐壳层收支

测的是阈值反馈项 Psi*lap(omega) 在涡量方程里对每个波数壳层做的功，用来判定它究竟是"某波数段的额外耗散"，还是"一个随波数变化的等效粘度"。

结论：是后者。P_Psi(k) 在所有壳层为负（纯耗散），相对粘性的强度从最低波数单调下降，到 k>=8 收敛为常数平台。形状在 48^3 与 128^3 完全同型，与分辨率无关。

## 测什么

涡量方程（符号已修正版本）：

    omega_t = curl(u x omega) + nu*lap(omega) + Psi*lap(omega)

逐壳层定义

    P_Psi(k) = sum_{|k'| in shell} Re[ conj(omega_hat) . F_hat_Psi ] / N^6
    P_nu(k)  = sum_{|k'| in shell} ( -nu k^2 |omega_hat|^2 ) / N^6

两者都是 d/dt(1/2 |omega_hat|^2) 的壳层分量。比值 P_Psi/|P_nu| 就是该壳层的等效粘度倍数 nu_eff(k)/nu。

## 文件

| 文件 | 作用 |
|---|---|
| `gpt_ns_psi_colab.py` | 3D 伪谱 NS + Psi 阈值反馈，RK4，自适应步长；参数全走 NSP_* 环境变量 |
| `dpsi_budget.py` | 复用上面的模块跑轨迹，统计窗口内逐壳层累计 P_Psi(k) 与 P_nu(k) |
| `make_budget_plot.py` | 三面板图：比值谱、绝对功、Psi 场谱 |
| `figures/dpsi_budget_gap.png` | 本次结果 |
| `docs/` | 判定说明与叙事定稿 |
| `dpsi_budget_out/` | 本次三组谱数据（npz，几 KB）与 `budget_summary.json` |

`dpsi_budget.py` 按脚本自身目录查找 `gpt_ns_psi_colab.py`，两个文件放在同一目录即可；输出目录默认 `dpsi_budget_out/`，可用 `BUDGET_OUT` 覆盖。

## 运行

48^3，约 15 秒（GPU）：

```bash
NSP_N=48 NSP_LAMBDA=1e-3 NSP_MU=1 NSP_DPSI=1e-3 NSP_FBMODE=lap \
NSP_TFINAL=6 BUDGET_TAG=lam1e3 python dpsi_budget.py
```

128^3，约 5.6 分钟（RTX 3060 Laptop）：

```bash
NSP_N=128 NSP_LAMBDA=1e-3 NSP_MU=1 NSP_DPSI=1e-3 NSP_FBMODE=lap \
NSP_TFINAL=6 BUDGET_TAG=lam1e3_N128 python dpsi_budget.py
```

作图（读 `dpsi_budget_out/` 里的三组 npz）：

```bash
python make_budget_plot.py
```

依赖：numpy、matplotlib；CuPy 可选，未检测到 GPU 时自动回落到 NumPy（48^3 约 1 分钟，128^3 十几分钟）。

## 本次结果

| 组 | k=1 时 nu_eff/nu | 高 k 平台 | 注入壳层数 |
|---|---|---|---|
| 48^3, lambda=1e-3 | 9.72 | 0.95 | 0 |
| 48^3, lambda=1e-4 | 1.80 | 0.136 | 0 |
| 128^3, lambda=1e-3 | 14.05 | 0.86 | 0 |

平台值随 lambda 近似线性变化；`+Psi*lap(omega)` 是纯耗散，`-Psi*lap(omega)` 是反阻尼（旧写法）。

## 引用

沿用本仓库的 `CITATION.cff` 与 MIT 许可。

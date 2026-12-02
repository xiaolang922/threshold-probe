# dpsi_budget — 反馈项逐壳层收支

**Citation** — 见 `CITATION.cff`，仓库页右侧 "Cite this repository" 可直接复制 BibTeX。
**Replication** — 请在 Issues 里选"复算请求"模板，模板会强制填 N / λ / ν / μ / D / Q_c / 统计窗。
**Contact** — 1021902566@qq.com（不会用 GitHub 的人走这条）。
**谁引用了我** — `python who_cites.py --doi <DOI>`（无 DOI 前跑不通，正常）。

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
| `lambda_scan.py` | 三档 lambda 的平台值与 Psi 水平汇总 |
| `figures/dpsi_budget_gap.png` | 本次结果 |
| `figures/lambda_scan.png` | 平台随 lambda 与 Psi 水平的对照 |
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

lambda 标度汇总（读同一目录，生成 `figures/lambda_scan.png`）：

```bash
python lambda_scan.py
```

依赖：numpy、matplotlib；CuPy 可选，未检测到 GPU 时自动回落到 NumPy（48^3 约 1 分钟，128^3 十几分钟）。

## 本次结果

| 组 | k=1 时 nu_eff/nu | 高 k 平台 | 注入壳层数 |
|---|---|---|---|
| 48^3, lambda=1e-3 | 9.72 | 0.95 | 0 |
| 48^3, lambda=1e-4 | 1.80 | 0.136 | 0 |
| 128^3, lambda=1e-3 | 14.05 | 0.86 | 0 |

平台值随 lambda 单调上升但次线性（10 倍 lambda 只升 4.5 倍）；`+Psi*lap(omega)` 是纯耗散，`-Psi*lap(omega)` 是反阻尼（旧写法）。

## lambda 标度（48^3 三档）

| lambda | <Psi> | Psi_max | 高 k 平台 | 平台/(Psi_max/nu) | 超阈体积 |
|---|---|---|---|---|---|
| 3e-4 | 3.00e-4 | 7.08e-4 | 0.366 | 0.52 | 0.352 |
| 1e-3 | 6.26e-4 | 1.64e-3 | 0.949 | 0.58 | 0.190 |
| 3e-3 | 9.23e-4 | 2.85e-3 | 1.645 | 0.58 | 0.061 |

128^3 同配置（lambda=1e-3）：Psi_max=1.99e-3，平台 0.857，平台/(Psi_max/nu)=0.43。

归一化到 Psi_max 稳定在 0.52-0.58（48^3），128^3 为 0.43；归一化到 <Psi> 则从 1.22 升到 1.78，不恒定。原因是体积平均丢掉了耗散通量权重。

## 解析来源（2026-12-02）

Parseval + 分部积分给出严格等式 `sum_k P_Psi(k) = -int Psi|grad w|^2 - int w (grad Psi . grad w)`。第二项（Psi 梯度交叉项）实测比第一项小四个量级，于是

    nu_eff_inf / nu = <Psi>_W / nu,   <Psi>_W = sum_t int Psi|grad w|^2 / sum_t int |grad w|^2

即**耗散总量加权**的 Psi 平均。实测 <Psi>_W/nu = 0.364 / 0.937 / 1.620（lambda=3e-4/1e-3/3e-3），与谱上 -sum P_Psi / sum P_Psi_nu = 0.368 / 0.948 / 1.647 差 1% 量级，闭合。

因此 c = <Psi>_W/Psi_max = 0.515 / 0.573 / 0.568（48^3），128^3 为 0.43。写：

    nu_eff_inf ~= c * Psi_max / nu,   c = 0.43-0.57

c 不是普适常数，是"耗散加权 Psi 水平/峰值"，随分辨率下降，仍未收敛。0.4-0.6 是当前 48^3-128^3 窗口的观测带。不能写成 nu + <Psi>（低估 1.2-1.8 倍，且忽略通量权重）。

注意时间平均口径：只有"耗散总量加权"这一种与谱和严格相等；"逐时刻比值的算术平均"（0.310/0.643/0.945）和"体积平均"（0.300/0.626/0.923）都低估 15-43%。

详见 `docs/nu_eff_解析_耗散加权Psi_2026-12-02.md`。

## 引用

沿用本仓库的 `CITATION.cff` 与 MIT 许可。

# 第一性原理数学与物理推导专著 (`NMR-READ`)

[English](MATH_AND_PHYSICS.md) · **简体中文** · [系统架构](ARCHITECTURE.md) · [← 返回 README](../README.zh-CN.md)

> 本文推导 `nmr-core`、`nmr-io` 和 `nmr-dsp` 所采用的物理与数值模型。[30 项 Python 数值检验](../scripts/verify_math.py) 覆盖其中的关键不变量，`cargo test --workspace` 则运行 Rust 实现的测试。可用 `--cli` 指定编译后的可执行文件，对比乙醇基准结果。CI 也按此方式运行。

<p align="center">
  <img src="assets/nmr-physics-panels.zh.svg" width="96%" alt="NMR-READ 核心核磁共振物理与数值原理图解：Kramers-Kronig 半采样首点规则、乙醇 Hankel 奇异值断崖与 arPLS 四阶巴特沃斯传递函数">
</p>

---

## 目录

1. [核自旋物理、旋转坐标系 Bloch 方程与 Pascal 自旋哈密顿量](#1-核自旋物理旋转坐标系-bloch-方程与-pascal-自旋哈密顿量)
2. [Bruker 过采样数字滤波与分数群延迟平移定理](#2-bruker-过采样数字滤波与分数群延迟平移定理)
3. [因果傅里叶–拉普拉斯变换、Kramers–Kronig 线型与半采样首点规则](#3-因果傅里叶拉普拉斯变换kramerskronig-线型与半采样首点规则)
4. [切趾窗函数、Ernst 匹配滤波最优性证明与 Savitzky–Golay 矩守恒](#4-切趾窗函数ernst-匹配滤波最优性证明与-savitzkygolay-矩守恒)
5. [相位旋转几何与 ACME 最小熵自动相位校正](#5-相位旋转几何与-acme-最小熵自动相位校正)
6. [arPLS 基线估计、五对角 LDLᵀ 分解与四阶巴特沃斯响应](#6-arpls-基线估计五对角-ldlt-分解与四阶巴特沃斯响应)
7. [正交 QMF 小波滤波器组、孔洞 SWT 与一阶差分 MAD 阈值收缩](#7-正交-qmf-小波滤波器组孔洞-swt-与一阶差分-mad-阈值收缩)
8. [Cadzow Hankel 低秩奇异值去噪：Kronecker 秩定理与无矩阵 O(N log N) 算法](#8-cadzow-hankel-低秩奇异值去噪kronecker-秩定理与无矩阵-on-log-n-算法)
9. [相干多扫描 √M 信噪比增益、亚离散点抛物线寻峰与 1D SSIM](#9-相干多扫描-m-信噪比增益亚离散点抛物线寻峰与-1d-ssim)
10. [二维正交检测与四象限超复数调相](#10-二维正交检测与四象限超复数调相)
11. [纯实谱离散 Hilbert 变换重构](#11-纯实谱离散-hilbert-变换重构)
12. [线性预测（Burg、SVD/TLS、镜像 LP）与单位圆极点反射](#12-线性预测burgsvdtls镜像-lp与单位圆极点反射)
13. [非均匀采样（NUS）迭代软阈值重构](#13-非均匀采样nus迭代软阈值重构)
14. [溶剂抑制、Traficante 切趾与 airPLS/Bernstein 基线](#14-溶剂抑制traficante-切趾与-airplsbernstein-基线)
15. [全局谱峰反卷积（GSD）与伪 Voigt 拟合法](#15-全局谱峰反卷积gsd与伪-voigt-拟合法)
16. [Hoye 多重峰裂分树与 qNMR 不确定度传递](#16-hoye-多重峰裂分树与-qnmr-不确定度传递)
17. [伪二维弛豫（T₁、T₂）与 DOSY Stejskal–Tanner 扩散方程](#17-伪二维弛豫t₁t₂与-dosy-stejskaltanner-扩散方程)
18. [理论 ↔ 源码 ↔ 自动化核验对照矩阵](#18-理论--源码--自动化核验对照矩阵)

---

## 1. 核自旋物理、旋转坐标系 Bloch 方程与 Pascal 自旋哈密顿量

### 1.1 Larmor 进动、化学位移与横向 Bloch 弛豫方程

在沿 $`\hat{\mathbf{z}}`$ 方向的静磁场 $`B_0`$ 中，磁旋比为 $`\gamma`$ 的自旋-1/2 核受到周围电子云的抗磁屏蔽 $`\sigma`$，其有效进动角频率与正交接收机参考频差为

```math
\omega_0 = \gamma B_0 (1 - \sigma),
\qquad
\Omega = \omega_0 - \omega_{\mathrm{ref}}
= 2\pi\,\nu_{\mathrm{SF}}\,(\delta - \delta_{\mathrm{carrier}}),
```

其中 $`\nu_{\mathrm{SF}}`$ 为谱仪观测频率（MHz，[`signal.rs`](../crates/nmr-core/src/signal.rs) 中的 `AxisMeta::spectrometer_freq_mhz`），$`\delta`$ 为以 ppm 计的化学位移，$`\delta_{\mathrm{carrier}}`$ 为载波中心位移。在以 $`\omega_{\mathrm{ref}}`$ 旋转的坐标系下定义复数横向磁化强度 $`M_+(t) = M_x(t) + i M_y(t)`$，联合拉莫尔进动与有效横向弛豫时间 $`T_2^*`$，得到旋转坐标系 **Bloch 横向运动方程**：

```math
\frac{dM_+}{dt} = \left(i\Omega - \frac{1}{T_2^*}\right) M_+,
\qquad
M_+(t) = M_+(0)\,e^{-t/T_2^*}\,e^{i\Omega t}.
```

[`verify_math.py`](../scripts/verify_math.py) 第 1 项通过高阶 Dormand–Prince `RK45` 数值积分实耦合 $`(M_x, M_y)`$ 方程组，与复指数解析解残差仅 **`1.99e-11`**。以采样间隔 $`\Delta t = 1/\mathrm{SW}_{\mathrm{Hz}}`$ 离散采集得到谱宽 $`\mathrm{SW}_{\mathrm{ppm}} = \mathrm{SW}_{\mathrm{Hz}} / \nu_{\mathrm{SF}}`$ 及标准高场在右、低场在左的化学位移轴：

```math
\begin{aligned}
\Delta\delta &= \frac{\mathrm{SW}_{\mathrm{ppm}}}{N},
\qquad \delta[i] = \delta_{\mathrm{left}} - i\Delta\delta,
\qquad 0 \le i < N
\\
\delta_{\mathrm{left}} &= \begin{cases}
\delta_{\mathrm{offset}}, & \text{OFFSET} \\
\delta_{\mathrm{carrier}} + \lfloor N/2 \rfloor \Delta\delta, & \text{default}
\end{cases}.
\end{aligned}
```

有显式 `OFFSET` 时，第一个采样点取该偏移值。否则，索引 $`\lfloor N/2 \rfloor`$ 对应零频和载波位置，奇数点数也遵循同一规则。谱宽覆盖 $`N`$ 个频率格间距，首末两个采样点相距 $`N-1`$ 个间距。

### 1.2 弱耦合 $`AX_n`$ 自旋哈密顿量与 Pascal 简并分裂

考虑观测核 $`A`$ 与 $`n`$ 个磁等价自旋-1/2 邻近核 $`X_1,\dots,X_n`$ 发生弱耦合（$`\lvert J \rvert \ll \lvert \Omega_A - \Omega_X \rvert`$）。略去非久期翻转项 $`\hat{I}_{A+}\hat{I}_{X-}`$，久期哈密顿量（自然单位 $`\hbar = 1`$）为

```math
\hat{H}_{\mathrm{weak}}
= -\Omega_A \hat{I}_{Az} - \Omega_X \sum_{j=1}^{n} \hat{I}_{Xj,z}
  + 2\pi J\,\hat{I}_{Az}\sum_{j=1}^{n} \hat{I}_{Xj,z}.
```

乘积基矢 $`\lvert m_A; m_{X1}, \dots, m_{Xn}\rangle`$（$`m \in \{+\frac{1}{2}, -\frac{1}{2}\}`$）同时对角化总投影 $`M_X = \sum_{j=1}^n m_{Xj} = r - \frac{n}{2}`$（$`r \in \{0,\dots,n\}`$ 为处于 $`\lvert +\frac{1}{2}\rangle`$ 的 $`X`$ 核数目）。依据单量子跃迁选律 $`\Delta m_A = \pm 1,\; \Delta M_X = 0`$，总共 $`2^n`$ 条跃迁按频率与二项式简并度 $`\binom{n}{r}`$ 精确归并为 $`n + 1`$ 条裂分谱线：

```math
\Delta\nu_r = \left(r - \frac{n}{2}\right) J,
\qquad
w_r = \frac{1}{2^n}\binom{n}{r},
\qquad
r = 0, 1, \dots, n.
```

[`crates/nmr-dsp/src/synthetic.rs`](../crates/nmr-dsp/src/synthetic.rs) 中的 `pascal_row` 正是由该量子力学定律直接推导：
- **¹H 乙醇（Ethanol）**：TMS 单峰（`1`）+ CH₃ 三重峰（`3`，`1:2:1`）+ CH₂ 四重峰（`4`，`1:3:3:1`）+ OH 宽单峰（`1`）= **精确 9 个复指数极点**；
- **¹H 乙苯（Ethylbenzene）**：TMS（`1`）+ CH₃（`3`）+ CH₂（`4`）+ 间/对位三重峰（`3`）+ 邻位双峰（`2`）= **精确 13 个极点**。

`verify_math.py` 第 2 项显式构造并对角化 $`2^{n+1}\times 2^{n+1}`$ 维 Kronecker 积哈密顿矩阵（$`n = 2, 3`$），确认跃迁频率误差 **`0.00e+00`**、Pascal 相对强度误差 **`0.00e+00`**。

### 1.3 二维 COSY 相干转移信号模型

在二维相关谱（`generate_synthetic_2d_cosy`）中，$`90^\circ - t_1 - 90^\circ - t_2`$ 脉冲序列在 $`J`$-耦合核对 $`a, b`$ 间传递横向相干，产生双线性时域信号矩阵：

```math
S(t_1, t_2)
= \sum_{(f_\alpha, f_\beta) \in \mathcal{C}}
  A_{\alpha\beta}\, e^{-(t_1 + t_2)/T_2}\,
  e^{i 2\pi (f_\alpha t_1 + f_\beta t_2)},
```

其中集合 $`\mathcal{C} = \{(f_a, f_a), (f_b, f_b), (f_a, f_b), (f_b, f_a)\}`$ 经 `fft_2d` 后分别在主对角线与交叉峰坐标处精确成峰（第 3 项核验误差 `< 0.08 ppm`，小于 1 个采样格点）。

---

## 2. Bruker 过采样数字滤波与分数群延迟平移定理

现代 Bruker Avance 谱仪以高速中频采样后经多级 FIR 数字抽取滤波器（固件版本 `DSPFVS` 10–13，抽取比 `DECIM` 2–2048）输出时域信号。长度为 $`M`$ 的因果线性相位滤波器会在物理激发回波 $`t = 0`$ 之前引入非整数采样点数的**群延迟（Group Delay）** $`\tau_g`$：

```math
s_{\mathrm{raw}}[n] \approx s_{\mathrm{FID}}\!\left((n - \tau_g)\Delta t\right),
\qquad n = 0, 1, \dots, N - 1,
```

直接做 FFT 将在全谱宽产生剧烈的一阶线性相位卷绕（$`\Delta\phi(\omega) = -\omega\tau_g\Delta t`$，常超过 $`10{,}000^\circ`$）以及前导零响应畸变。

### 2.1 傅里叶时移定理与有符号频率相位斜坡

设 $`X[k]`$ 为 $`s_{\mathrm{raw}}`$ 的 $`N`$ 点离散傅里叶变换。采用有符号离散频率索引

```math
k_{\mathrm{signed}} =
\begin{cases}
k, & 0 \le k \le N/2, \\
k - N, & N/2 < k < N,
\end{cases}
```

将信号左移分数点 $`\tau_g`$（使物理 $`t = 0`$ 精确对齐索引 `0`）等价于在 [`remove_digital_filter`](../crates/nmr-dsp/src/digital_filter.rs) 中乘以纯模长为 `1` 的线性相位斜坡再逆变换，并截去末尾循环卷绕的 `ceil(tau_g)` 个采样点：

```math
\widehat{X}[k] = X[k]\,\exp\!\left(+i\,\frac{2\pi\, k_{\mathrm{signed}}\, \tau_g}{N}\right),
\qquad
s_{\mathrm{clean}}[n] = \frac{1}{N}\sum_{k=0}^{N-1} \widehat{X}[k]\,e^{+i 2\pi k n / N}.
```

第 4 项检验完整解析 [`crates/nmr-io/src/bruker/group_delay.rs`](../crates/nmr-io/src/bruker/group_delay.rs) 中内置的全部 **75** 组 `(DSPFVS, DECIM)` 固件参数表，并验证分数延迟 `GRPDLY = 67.98` 还原残差仅 **`2.35e-16`**。对于 Bruker 预处理文件（`pdata/1/1r`, `1i`），则按 `2.0_f64.powi(nc_proc)` 精确还原 `NC_proc` 二的幂缩放。

---

## 3. 因果傅里叶–拉普拉斯变换、Kramers–Kronig 线型与半采样首点规则

### 3.1 Kramers–Kronig 吸收–色散共轭对

由于核磁化强度严格满足因果律（$`t < 0`$ 时 $`M_+(t) = 0`$），其单边傅里叶–拉普拉斯变换在上半复平面 $`\operatorname{Im}(\omega) > 0`$ 解析：

```math
S(\omega)
= \int_0^\infty A\,e^{-(1/T_2^* + i(\omega - \omega_0))t}\,dt
= \frac{A}{\lambda + i\Delta\omega}
= L_A(\Delta\omega) + i\,L_D(\Delta\omega),
```

其中 $`\lambda = 1/T_2^*`$，$`\Delta\omega = \omega - \omega_0`$，实部**吸收峰（Absorption）** $`L_A`$ 与虚部**色散峰（Dispersion）** $`L_D`$ 互为 **Hilbert / Kramers–Kronig 变换对**：

```math
L_A(\Delta\omega) = \frac{A\,\lambda}{\lambda^2 + \Delta\omega^2},
\qquad
L_D(\Delta\omega) = \frac{-A\,\Delta\omega}{\lambda^2 + \Delta\omega^2}
= -\mathcal{H}\big[L_A\big](\Delta\omega).
```

由上式可直接积分得出半高全宽（FWHM）与积分面积不变量：

```math
\Delta\nu_{1/2} = \frac{2\lambda}{2\pi} = \frac{1}{\pi T_2^*},
\qquad
\int_{-\infty}^{\infty} L_A(\Delta\omega)\,d(\Delta\omega)
= A\left[\arctan\!\left(\frac{\Delta\omega}{\lambda}\right)\right]_{-\infty}^{\infty}
= \pi A,
```

这从数学上严格证明了**核磁共振峰积分面积仅正比于等效自旋数 $`A`$，而与线宽/弛豫时间 $`T_2^*`$ 无关**（第 5 项核验 Hilbert 残差 `4.93e-5`，积分精度 `1e-10`）。

### 3.2 半采样首点规则（Otting 等, 1986）的严格洛朗展开证明

考察未乘首点权重的离散复指数求和 $`s[n] = e^{-z n}`$（其中 $`z = (\lambda + i\Delta\omega)\Delta t`$，$`\operatorname{Re}(z) > 0`$）：

```math
S_{\mathrm{rect}}(z)
= \sum_{n=0}^{\infty} e^{-z n}
= \frac{1}{1 - e^{-z}}
= \frac{1}{z} + \frac{1}{2} + \frac{z}{12} - \frac{z^3}{720} + \mathcal{O}(z^5).
```

其洛朗级数中恒定的 $`+\frac{1}{2}`$ 常数项源于在 $`t = 0`$ 因果阶跃跳变处（$`s(0^-) = 0, s(0^+) = s[0]`$）直接赋予权重 `1`。反映到频谱上，会在整个频域产生一个 $`+\frac{1}{2\sqrt{N}} s[0]`$ 的平坦直流基线抬升（已在 Rust 不变量测试 `test_fft_unitarity_parseval_and_half_dwell_baseline_elimination` 中直接测得并消除超过 `100×`）。

将首点乘以 $`\frac{1}{2}`$（[`crates/nmr-dsp/src/fft.rs`](../crates/nmr-dsp/src/fft.rs) 中的 `half_first_point = true`）即等价于梯形积分求积：

```math
S_{\mathrm{trap}}(z)
= \frac{1}{2} + \sum_{n=1}^{\infty} e^{-z n}
= \frac{1}{2}\coth\!\left(\frac{z}{2}\right)
= \frac{1}{z} + \frac{z}{12} - \frac{z^3}{720} + \mathcal{O}(z^5),
```

**精确消除了 $`\mathcal{O}(1)`$ 常数基线偏置**，同时把离散时间求积阶数从 $`\mathcal{O}(\Delta t)`$ 提升为 $`\mathcal{O}(\Delta t^2)`$（第 6 项实测收敛阶从 `1.008` 跃升至 `2.002`）。

### 3.3 酉 DFT 归一化与补零 sinc 内插

[`fft_1d`](../crates/nmr-dsp/src/fft.rs#L38-L65) 采用酉因子 $`1/\sqrt{N}`$ 及置换 $`k(i) = (\lfloor N/2 \rfloor + N - i) \bmod N`$：

```math
S_{\mathrm{NMR}}[i] = \frac{1}{\sqrt{N}}\sum_{n=0}^{N-1} s[n]\,e^{-i 2\pi k(i) n / N},
\qquad
\sum_{i=0}^{N-1}\lvert S_{\mathrm{NMR}}[i]\rvert^2
= \sum_{n=0}^{N-1}\lvert s[n]\rvert^2.
```

第 7 项核验 Parseval 能量守恒误差仅 **`2.24e-16`**；第 8 项验证 `zero_fill` 对补零后的谱图等价于原频域离散点的精确周期 **Dirichlet/sinc 三角内插**（残差 **`4.62e-14`**），根据 Bartholdi–Ernst 因果信息定理释放原本隐含在虚部中的一倍数字分辨率。

---

## 4. 切趾窗函数、Ernst 匹配滤波最优性证明与 Savitzky–Golay 矩守恒

### 4.1 Ernst 匹配滤波定理的 Cauchy–Schwarz 证明

设含白噪声时域信号 $`y(t) = A e^{-t/T_2^*} + \eta(t)`$ 乘以实窗函数 $`w(t)`$ 并在共振中心 $`\omega = \omega_0`$ 处求积分信噪比：

```math
\mathrm{SNR}[w]
= \frac{\left\lvert \int_0^\infty w(t)\,A\,e^{-t/T_2^*}\,dt \right\rvert}
       {\sigma_0 \left(\int_0^\infty w(t)^2\,dt\right)^{1/2}}
\;\le\;
\frac{A}{\sigma_0} \left(\int_0^\infty e^{-2t/T_2^*}\,dt\right)^{1/2},
```

由 **$`L^2([0,\infty))`$ Cauchy–Schwarz 不等式**，等号成立当且仅当 $`w(t) \propto e^{-t/T_2^*}`$！代入指数窗 `WindowType::Exponential`（$`w(t) = e^{-\pi\,\mathrm{LB}\,t}`$，见 [`apodization.rs`](../crates/nmr-dsp/src/apodization.rs)）：

```math
\mathrm{SNR}(\mathrm{LB})
= \frac{A}{\sigma_0}\,\frac{\sqrt{2\pi\,\mathrm{LB}}}{\pi\,\mathrm{LB} + 1/T_2^*},
\qquad
\frac{d\,\mathrm{SNR}}{d\,\mathrm{LB}} = 0
\;\Longleftrightarrow\;
\mathrm{LB}_{\mathrm{opt}} = \frac{1}{\pi T_2^*} = \Delta\nu_{1/2}.
```

第 9 项对 $`T_2^* = 0.20\text{ s}`$ 进行全局数值寻优，精确命中 $`\mathrm{LB}_{\mathrm{opt}} = 1.591549\text{ Hz}`$，且饱和度 `= 1.000000000000000`。

### 4.2 高斯分辨率增强（GM）与 Savitzky–Golay 法方程

| 窗函数 (`WindowType`) | 数学表达式 $`w(t)`$（$`u = t/\mathrm{AQ}`$） | 物理与谱形效应 |
| :--- | :--- | :--- |
| **指数窗 (`EM`)** | $`e^{-\pi\,\mathrm{LB}\,t}`$ | 在 $`\mathrm{LB} = (\pi T_2^*)^{-1}`$ 处取得最大信噪比 |
| **洛伦兹转高斯 (`GM`)** | $`\exp(at - b t^2),\; a=\pi\lvert\mathrm{LB}\rvert,\; b=\frac{a}{2\,\mathrm{GB}\cdot\mathrm{AQ}}`$ | 当 $`a=1/T_2^*`$ 时精确抵消指数衰减，将洛伦兹峰转化为窄拖尾高斯峰 $`e^{-\Delta\omega^2/(4b)}`$（第 10 项残差 `5.55e-17`） |
| **正弦铃窗 (`SineBell`)** | $`\sin^p\!\big(\pi[s + (1-s)u]\big)`$ | 二维模谱零截断伪影抑制（`s=0` 为纯正弦，`s=0.5` 为余弦铃） |
| **Hanning / Hamming** | $`0.5(1 + \cos\pi u)`$ / $`0.54 + 0.46\cos\pi u`$ | 平滑截断旁瓣 |

频域 [`savitzky_golay_smooth`](../crates/nmr-dsp/src/apodization.rs#L78-L126) 通过 `faer` QR 求解 Vandermonde 矩阵 $`A_{r,c} = (r - m)^c`$ 的法方程 $`(\mathbf{A}^\top\mathbf{A})\mathbf{s} = \mathbf{e}_0`$，得到滤波器系数 $`\mathbf{c} = \mathbf{A}\mathbf{s}`$，严格满足离散矩湮灭 $`\sum_{j=-m}^m c_j j^r = \delta_{r,0}`$（$`0 \le r \le d`$，第 11 项误差 **`1.55e-12`**）。

---

## 5. 相位旋转几何与 ACME 最小熵自动相位校正

当群延迟或接收机偏置引入线性相位误差 $`\phi(\nu) = \phi_0 + \phi_1 (\nu/\mathrm{SW} - \nu_{\mathrm{piv}})`$ 时，相敏旋转 $`e^{+i\Delta\phi}`$ 导致吸收谱与色散谱混叠：

```math
\operatorname{Re}\big[S_i\,e^{+i\Delta\phi}\big]
= L_A(\Delta\omega_i)\cos\Delta\phi - L_D(\Delta\omega_i)\sin\Delta\phi.
```

由于 $`\int L_A^2\,d\omega = \int L_D^2\,d\omega`$ 且奇函数乘积积分为零，纯吸收谱的负值能量占比严格为 `0`，而纯色散谱恰有一半 $`L^2`$ 能量落入负半区（$`P_{\mathrm{neg}} = \frac{1}{2}`$）。

[`auto_phase_entropy`](../crates/nmr-dsp/src/phase.rs#L27-L123) 实现了 **ACME** 最小熵算法（Chen et al., *J. Magn. Reson.* 2002），以归一化一阶差分密度 $`h_i = \lvert R_{i+1} - R_i \rvert / \sum_j \lvert R_{j+1} - R_j \rvert`$ 构造无量纲惩罚泛函：

```math
\mathcal{J}_{\mathrm{ACME}}(\phi_0, \phi_1)
= -\sum_{i=0}^{N-2} h_i \ln h_i
  + 1000\,\frac{\sum_{i:\,R_i < 0} R_i^2}{\sum_{i=0}^{N-1} R_i^2}.
```

信息熵最小化驱动尖峰梯度稀疏集中，尺度不变的负瓣 $`L^2`$ 惩罚项则破除 $`180^\circ`$ 倒置伪极小值；经粗网格（$`15^\circ \times 30^\circ`$）与四尺度坐标下降（$`8^\circ \to 0.25^\circ`$）收敛至唯一吸收态极小点（第 12 项负能量比由 `0.298` 降至 **`0.00003`**）。

<p align="center">
  <img src="figures/fig2_conditioning_phase_baseline.png" width="96%" alt="图 2：Bruker 群延迟校齐、Ernst 匹配滤波、ACME 熵相位地形与 arPLS 基线求解">
</p>

> **图 2**：**(a)** Bruker 分数群延迟 `GRPDLY = 67.98` 傅里叶校齐（残差 `2.35e-16`）。**(b)** Ernst 匹配滤波在 $`\mathrm{LB}_{\mathrm{opt}} = (\pi T_2^*)^{-1}`$ 处达到最大信噪比。**(c)** ACME 目标函数二维等高线在 $`(-75^\circ, +90^\circ)`$ 精确锁定全局最小值。**(d)** arPLS $`O(N)`$ 五对角基线拟合及峰区权重的非对称逻辑斯蒂坍缩。

---

## 6. arPLS 基线估计、五对角 LDLᵀ 分解与四阶巴特沃斯响应

### 6.1 Whittaker 变分泛函与严格正定五对角 $`\mathbf{L}\mathbf{D}\mathbf{L}^\top`$ 递推

给定观测实谱 $`\mathbf{y} \in \mathbb{R}^N`$ 与基线权重矩阵 $`\mathbf{W} = \operatorname{diag}(w_0,\dots,w_{N-1})`$（$`w_i \ge 10^{-8}`$），[`arpls_baseline`](../crates/nmr-dsp/src/baseline.rs#L17-L62) 极小化二阶差分惩罚最小二乘泛函：

```math
\min_{\mathbf{z}\in\mathbb{R}^N}
\; \sum_{i=0}^{N-1} w_i (y_i - z_i)^2
+ \lambda \sum_{r=0}^{N-3} (z_{r+2} - 2 z_{r+1} + z_r)^2,
```

其正规方程为 $`(\mathbf{W} + \lambda \mathbf{D}_2^\top \mathbf{D}_2)\,\mathbf{z} = \mathbf{W}\mathbf{y}`$。因 $`\mathbf{W} \succ \mathbf{0}`$、$`\lambda \mathbf{D}_2^\top\mathbf{D}_2 \succeq \mathbf{0}`$，系数矩阵 $`\mathbf{A}`$ **严格对称正定**且带宽仅为 2（主对角 $`a_0`$、次对角 $`a_1`$、二次对角 $`a_2`$）。[`solve_whittaker_d2`](../crates/nmr-dsp/src/baseline.rs#L66-L147) 直接以标量递推执行 **$`\mathcal{O}(N)`$ 带状 Cholesky $`\mathbf{L}\mathbf{D}\mathbf{L}^\top`$ 分解**：

```math
\begin{aligned}
d_i &= a_{0,i} - \ell_{1,i-1}^2 d_{i-1} - \ell_{2,i-2}^2 d_{i-2}, \\
\ell_{1,i} &= \frac{a_{1,i} - \ell_{2,i-1}\ell_{1,i-1} d_{i-1}}{d_i}, \qquad
\ell_{2,i} = \frac{a_{2,i}}{d_i}.
\end{aligned}
```

第 13 项在 $`N=512, \lambda=10^6`$ 下对比稠密矩阵求解，最大偏差仅 **`2.70e-10`**，且完全零稠密分配。

### 6.2 四阶巴特沃斯传递特性与非对称逻辑斯蒂权重

在均匀权重与周期边界下，$`\mathbf{D}_2`$ 被 DFT 对角化为特征值 $`-4\sin^2(\omega_k/2)`$，故 Whittaker 平滑器本质上是一个零相移**四阶巴特沃斯低通滤波器**：

```math
H(\omega_k) = \frac{1}{1 + 16\lambda \sin^4(\omega_k / 2)}
\;\approx\; \frac{1}{1 + (\omega_k / \omega_c)^4},
\qquad \omega_c \approx \lambda^{-1/4},
```

第 14 项验证全部特征值误差仅 **`5.23e-14`**。为消除强吸收峰对基线的上拉偏置，Baek 等（*Analyst*, 2015）仅利用**负残差** $`\mathcal{D}^- = \{d_i = y_i - z_i : d_i < 0\}`$ 估计噪声均值 $`m^-`$ 与标准差 $`\sigma^-`$ 并迭代更新逻辑斯蒂权重：

```math
w_i^{(t+1)} = \frac{1}{1 + \exp\!\left(\dfrac{2\bigl(d_i - (-m^- + 2\sigma^-)\bigr)}{\sigma^-}\right)}.
```

谱峰上方（$`d_i \gg 2\sigma^-`$）权重指数坍缩至 `1e-8`，而基线噪声区保持 `0.92–0.999`（第 15 项实测峰值权重 `1.00e-08`，基线还原 `RMSE = 0.0454`）。

---

## 7. 正交 QMF 小波滤波器组、孔洞 SWT 与一阶差分 MAD 阈值收缩

### 7.1 正交镜像滤波器（QMF）与 Smith–Barnwell 功率互补定理

[`crates/nmr-dsp/src/wavelet.rs`](../crates/nmr-dsp/src/wavelet.rs) 内置 5 类标准正交尺度滤波器 $`h_0`$（`Haar`, `Db2`, `Db4`, `Db6`, `Sym4`），满足 $`\lVert h_0\rVert_2 = 1`$、$`\sum_k h_0[k] = \sqrt{2}`$ 及双步正交性 $`\sum_k h_0[k] h_0[k+2m] = \delta_{m,0}`$。其正交镜像高通滤波器

```math
h_1[k] = (-1)^k\,h_0[L - 1 - k]
```

同时满足 $`M`$ 阶消失矩（$`\sum_k k^p h_1[k] = 0,\; p < M`$，可自动湮灭平滑低阶多项式基线）和 **Smith–Barnwell 功率互补恒等式**：

```math
\lvert H_0(\omega)\rvert^2 + \lvert H_1(\omega)\rvert^2 \equiv 2
\qquad \forall\,\omega \in [0, 2\pi),
```

第 16 项直接从 `wavelet.rs` 源码提取全部 5 组滤波器系数，核验正交性 **`9.34e-13`**、相对消失矩 **`1.61e-11`** 与 Smith–Barnwell 恒等式 **`4.55e-12`**。

### 7.2 孔洞算法（À Trous SWT）、对偶陪集重构与对称镜像延拓

为消除离散小波的平移敏感性并适配任意非 2 的幂信号长度 $`N`$，[`swt_1d`](../crates/nmr-dsp/src/wavelet.rs#L101-L135) 在第 $`j`$ 尺度将滤波器膨胀 $`2^j`$ 倍并沿对偶陪集求均值逆变换：

```math
a_{j+1}[i] = \sum_{k=0}^{L-1} h_0[k]\,a_j\big[(i + k 2^j)\bmod N\big],
\qquad
d_{j+1}[i] = \sum_{k=0}^{L-1} h_1[k]\,a_j\big[(i + k 2^j)\bmod N\big],
```

```math
a_j[i] = \frac{1}{2}\sum_{k=0}^{L-1}
  \Big(h_0[k]\,a_{j+1}[i_k^-] + h_1[k]\,d_{j+1}[i_k^-]\Big),
\qquad
i_k^- = (i - k 2^j)\bmod N,
```

第 17 项在素数长度 $`N = 137`$ 下对全 5 类小波族验证精确完美重构，最大误差 **`5.21e-12`**；同时 `denoise_real_swt` 构造长度为 $`2N`$ 的**对称镜像延拓** $`[x_0,\dots,x_{N-1}, x_{N-1},\dots,x_0]`$，彻底消除 FID 强初始点与末尾噪声之间的周期卷绕阶跃。

### 7.3 一阶差分 MAD 噪声估计与 Donoho–Johnstone 通用阈值收缩

为避免尖锐核磁共振峰污染噪声方差估计，[`estimate_noise_sigma`](../crates/nmr-core/src/metrics.rs#L22-L32) 利用一阶差分中位绝对偏差（MAD）：对独立高斯白噪声 $`\mathcal{N}(0, \sigma^2)`$，$`y_{i+1} - y_i \sim \mathcal{N}(0, 2\sigma^2)`$，其中位数恰好为 $`\Phi^{-1}(3/4)\sqrt{2}\,\sigma \approx 0.67448975\sqrt{2}\,\sigma`$：

```math
\hat{\sigma} = \frac{\operatorname{median}_i \lvert y_{i+1} - y_i\rvert}{\Phi^{-1}(3/4)\,\sqrt{2}},
\qquad
\tau_U = \alpha\,\hat{\sigma}\sqrt{2\ln N}.
```

即使叠加 50 个幅度 `20.0` 的尖峰，第 18 项实测噪声估计相对偏差仅 **`0.24%`**。阈值算子支持硬阈值（Hard）、软阈值（$`\ell_1`$ 近端算子 $`\operatorname{sgn}(d)(\lvert d\rvert - \tau)_+`$）与非负 Garrote 收缩（$`d - \tau^2/d`$，兼具阈值连续性与大信号渐近无偏性）。

<p align="center">
  <img src="figures/fig3_wavelet_and_2d_cosy.png" width="96%" alt="图 3：Sym4 QMF 功率互补谱、2D COSY 相关谱等高线与多扫描 √M 信噪比规律">
</p>

> **图 3**：**(a)** Sym4 正交镜像滤波器严格满足 $`\lvert H_0(\omega)\rvert^2 + \lvert H_1(\omega)\rvert^2 \equiv 2`$。**(b)** `128 × 128` 2D COSY 模谱精确解析对角峰与交叉相关峰 `(1.18, 3.65)`、`(3.65, 1.18)`。**(c)** 多扫描相干累加的噪声衰减实测轨迹严格吻合 $`\sigma_1 / \sqrt{M}`$（$`M \in [1, 256]`$）。

---

## 8. Cadzow Hankel 低秩奇异值去噪：Kronecker 秩定理与无矩阵 O(N log N) 算法

### 8.1 Kronecker / Carathéodory–Prony Vandermonde 秩定理

任意无噪 1D NMR 时域自由感应衰减均为 $`r`$ 个复指数阻尼振子的线性叠加：$`s[n] = \sum_{m=1}^{r} c_m z_m^n`$（$`z_m = e^{(-1/T_{2,m}^* + i\Omega_m)\Delta t}`$）。将其排列为 $`L \times K`$ 维 Hankel 轨迹矩阵 $`\mathbf{H}_{p,q} = s[p + q]`$（$`L + K = N + 1`$），立即获得精确 **Vandermonde 分解**：

```math
\mathbf{H} = \mathbf{V}_L\,\operatorname{diag}(c_1,\dots,c_r)\,\mathbf{V}_K^\top,
\qquad
(\mathbf{V}_L)_{p,m} = z_m^p,\;\; (\mathbf{V}_K)_{q,m} = z_m^q.
```

只要铅笔尺寸 $`\min(L, K) \ge r`$ 且极点互异，不论 $`N`$ 有多大，**$`\operatorname{rank}(\mathbf{H}) \equiv r`$ 严格成立**。对 ¹H 乙醇（`r = 9`），第 19 项验证该分解 Frobenius 残差仅 **`6.46e-12`**，第 9 与第 10 奇异值断崖比 $`\sigma_9 / \sigma_{10} = 3.69 \times 10^9`$；叠加白噪声后，由 Weyl 不等式，小奇异值平台形成 Marchenko–Pastur 噪声本底，从而实现谱峰与噪声的子空间正交分离。

### 8.2 交替投影：Eckart–Young–Mirsky 截断与正交反对角平均

Cadzow 算法在低秩流形 $`\mathcal{M}_r`$ 与 Hankel 仿射子空间 $`\mathcal{S}_{\mathcal{H}}`$ 间交替投影：
1. **最优低秩逼近**：保留前 $`r`$ 组奇异三元组 $`\mathbf{H}_r = \sum_{j=1}^r \sigma_j \mathbf{u}_j \mathbf{v}_j^H`$；
2. **Frobenius 正交 Hankel 投影**：求解 $`\min_{\hat{s}} \lVert \mathbf{H}_r - \mathcal{H}(\hat{s})\rVert_F^2`$ 即等价于沿每条反对角线 $`p + q = k`$ 求算术平均：

```math
\hat{s}[k] = \frac{1}{c_k}\sum_{p+q=k} (\mathbf{H}_r)_{p,q},
\qquad
c_k = \min\big(k+1,\; \min(L, K),\; N-k\big).
```

第 21 项验证该正交投影恒等式 $`\langle \mathbf{H}_r - \mathcal{H}(\hat{s}),\, \mathcal{H}(\mathbf{y})\rangle_F = 0`$ 达到 **`1.07e-12`**。

### 8.3 无矩阵 `FftHankelOperator`、Lanczos 双对角化与单 IFFT 反对角重构

显式构造稠密矩阵 $`\mathbf{H}`$ 需 $`\mathcal{O}(N^2)`$ 内存与 $`\mathcal{O}(N^3)`$ 计算量，在浏览器 Wasm 中完全不可行。[`crates/nmr-dsp/src/cadzow.rs`](../crates/nmr-dsp/src/cadzow.rs) 用 FFT 计算 Hankel 矩阵向量积，省去完整矩阵的分配。设 Lanczos 迭代 $`m`$ 步，每轮 Cadzow 的时间开销为 $`O(mN \log N + m^2N + m^3)`$，内存为 $`O(mN)`$。三个时间项分别对应 FFT 乘积、完全重正交、小矩阵 SVD 的稠密计算上界。

1. **反转卷积矩阵向量乘（`FftHankelOperator`）**：补零至 $`N_{\mathrm{fft}} = 2^{\lceil\log_2(N + \max(L,K))\rceil}`$，把 $`\mathbf{H}\mathbf{v}`$ 与 $`\mathbf{H}^H\mathbf{u}`$ 精确转化为单次线性卷积切片：

```math
\begin{aligned}
(\mathbf{H}\mathbf{v})[p] &= \big(s * \mathrm{rev}(\mathbf{v})\big)[p + K - 1], \qquad 0 \le p < L, \\
(\mathbf{H}^H\mathbf{u})[q] &= \big(\overline{s} * \mathrm{rev}(\mathbf{u})\big)[q + L - 1], \qquad 0 \le q < K,
\end{aligned}
```

第 20 项核验前向乘积、伴随乘积与共轭内积误差分别为 **`1.83e-14`**、**`1.42e-14`** 与 **`7.11e-14`**；
2. **完全重正交 Golub–Kahan–Lanczos 双对角化**：通过 $`m = \min(2r + 12, \min(L, K))`$ 步 Krylov 迭代构建 $`m\times m`$ 实双对角矩阵 $`\mathbf{B}_m`$ 并调用纯 Rust `faer` 求解小 SVD（第 21 项无噪秩 9 乙醇误差 **`3.32e-14`**）；
3. **单次逆 FFT 反对角累加（`reconstruct_antidiagonal_fft`）**：把 $`\sum_{j=1}^r \sigma_j (\mathbf{u}_j * \overline{\mathbf{v}}_j)`$ 先在频域累加，最后**仅执行一次 IFFT** 即得全部 $`N`$ 个反对角均值（第 21 项残差 **`2.84e-14`**）。

<p align="center">
  <img src="figures/fig1_denoising_ethanol.png" width="96%" alt="图 1：¹H 乙醇去噪全谱对比、CH2 四重峰与 CH3 三重峰放大、Hankel 奇异值断崖与噪声扫描基准">
</p>

> **图 1**：**(a)** ¹H 乙醇（`N = 2048, σ = 0.25`）由 Python 参考实现生成的全谱去噪对比：含噪（`39.56 dB`）、Sym4 小波（`73.28 dB`）与 Cadzow SVD（`102.90 dB`, `SSIM = 0.9956`）。**(b)** CH₂ 四重峰（`1:3:3:1`）与 CH₃ 三重峰（`1:2:1`）细节放大，显示 $`J`$ 耦合的多重峰裂分。**(c)** 乙醇（$`r=9`$）与乙苯（$`r=13`$）奇异值断崖及 Marchenko–Pastur 噪声本底。**(d)** 不同噪声强度 $`\sigma \in [0.05, 0.60]`$ 下的 MAD 信噪比估计与 SSIM。

---

## 9. 相干多扫描 √M 信噪比增益、亚离散点抛物线寻峰与 1D SSIM

### 9.1 多扫描相干累加与确定性 SplitMix64 Box–Muller 变换

相干累加 $`M`$ 次独立采样 $`y^{(m)} = s + \eta^{(m)}`$ 使确定性信号幅度按 $`M`$ 增长，而独立高斯噪声方差按 $`M`$ 累加，因而平均后噪声标准差严格服从 $`\sigma / \sqrt{M}`$ 衰减：

```math
\mathrm{SNR}(M) = \sqrt{M}\,\mathrm{SNR}(1),
\qquad
\Delta\mathrm{SNR}_{\mathrm{dB}} = 10\log_{10} M.
```

为确保桌面与浏览器 Wasm 产出完全一致的可复现样本，[`multiscan.rs`](../crates/nmr-dsp/src/multiscan.rs) 使用 `SplitMix64` 与 **Box–Muller** 极坐标变换生成标准正态噪声对（第 22 项验证对数回归斜率 `-0.4796`，决定系数 $`R^2 = 0.99968`$）。

### 9.2 三点抛物线亚离散点寻峰与一维结构相似度（1D SSIM）

对超过 $`\tau\,\hat{\sigma}`$ 阈值的局部峰值三元组 $`(y_{i-1}, y_i, y_{i+1})`$，[`pick_peaks`](../crates/nmr-dsp/src/peaks.rs) 以二次插值顶点偏移修正离散网格误差：

```math
\Delta_i = \frac{y_{i-1} - y_{i+1}}{2\,(y_{i-1} - 2 y_i + y_{i+1})} \in \left[-\frac{1}{2}, +\frac{1}{2}\right],
```

在二次峰与高斯峰上实测偏移误差分别为 `0.00e+00` 与 `0.0050` 离散格点（第 23 项）。谱形保真度由 [`ssim_1d`](../crates/nmr-core/src/metrics.rs#L37-L87) 在 $`w = 31`$ 滑动窗内评估（$`C_1 = (0.01 S_{\max})^2, C_2 = (0.03 S_{\max})^2`$）：

```math
\mathrm{SSIM}(x, y)
= \frac{(2\mu_x\mu_y + C_1)(2\sigma_{xy} + C_2)}
       {(\mu_x^2 + \mu_y^2 + C_1)(\sigma_x^2 + \sigma_y^2 + C_2)}.
```

---

## 10. 二维正交检测与四象限超复数调相

相敏二维 NMR 通过在每个间接维演化点 $`k = 0, \dots, M_1 - 1`$ 采集配对的余弦/正弦或回波/反回波行 $`(S_{2k}, S_{2k+1})`$，在消除镜像假峰的同时分辨间接维频率正负号 $`\pm\Omega_1`$。[`combine_hypercomplex_2d`](../crates/nmr-dsp/src/quadrature2d.rs) 用统一 8 系数线性组合器实现 `States`、`States-TPPI`、`Echo-Antiecho` 与自定义 `f1coef`：

```math
\begin{aligned}
S_{\cos}[k, n] &= \alpha\,(-1)^{s k}\Big[(c_0 - i c_1)\,S_{2k}[n] + (c_2 - i c_3)\,S_{2k+1}[n]\Big], \\
S_{\sin}[k, n] &= \alpha\,(-1)^{s k}\Big[(c_4 - i c_5)\,S_{2k}[n] + (c_6 - i c_7)\,S_{2k+1}[n]\Big],
\end{aligned}
```

其中 $`s = 1`$ 表示施加 TPPI 符号交替 $`(-1)^k`$：
- **States**（$`s=0,\; \alpha=1`$）：$`\mathbf{c} = [1, 0, 0, 0,\; 0, 0, 1, 0]`$；
- **States-TPPI**（$`s=1,\; \alpha=1`$）：同上并乘以 $`(-1)^k`$，将轴峰推至间接维谱边缘；
- **Echo–Antiecho**（$`s=0,\; \alpha=\frac{1}{2}`$）：$`\mathbf{c} = [1, 0, 1, 0,\; 0, 1, 0, -1]`$，将 $`P/N`$ 相干回波对转化为纯超复数通道 $`\cos(\Omega_1 t_1)e^{i\Omega_2 t_2}`$ 与 $`\sin(\Omega_1 t_1)e^{i\Omega_2 t_2}`$；
- **TPPI / QSEQ**：沿 $`2 M_1`$ 个半采样间隔执行实数 F1 FFT 并按低场在左顺序截取正半谱（`QSEQ` 对成对行乘以 $`(-1)^{\lfloor r/2\rfloor}`$）。

先对两通道行做酉 F2 FFT，再分别对 $`\operatorname{Re}(S_{\cos}) + i\operatorname{Re}(S_{\sin})`$ 和 $`\operatorname{Im}(S_{\cos}) + i\operatorname{Im}(S_{\sin})`$ 做列向 F1 FFT，得到完整四象限实平面 $`(RR, RI, IR, II)`$（`HyperComplex4Quad`）。[`phase_correct_4quad`](../crates/nmr-dsp/src/quadrature2d.rs) 直接对四象限做二维实时相位旋转，无需重算 FFT：

```math
\begin{aligned}
R_{1} &= RR\cos\theta_2 + RI\sin\theta_2, \qquad
I_{1} = IR\cos\theta_2 + II\sin\theta_2, \\
\operatorname{Re}\big(S_{\mathrm{out}}[r, c]\big) &= R_{1}\cos\theta_1 + I_{1}\sin\theta_1.
\end{aligned}
```

---

## 11. 纯实谱离散 Hilbert 变换重构

Bruker `1r`、`2rr`、JCAMP-DX 或实数 CSV 仅保存吸收实部，丢弃了调相所需的色散虚部。依据因果律（$`t < 0`$ 时 $`s(t)=0`$），[`hilbert_reconstruct`](../crates/nmr-dsp/src/hilbert.rs) 将实谱 $`R[0..N]`$ 补零至 $`M = 2N`$ 避免循环卷绕，经与 `fft_1d` 符号约定一致的正向 DFT 得到 $`F[k]`$，乘以因果解析掩码 $`H[0]=1,\; H[1..N-1]=2,\; H[N]=1,\; H[N+1..2N-1]=0`$ 后逆变换：

```math
\widehat{S}[i] = R[i] + i\,\operatorname{Im}\!\left(\frac{1}{M}\sum_{k=0}^{M-1} H[k]\,F[k]\,e^{+i 2\pi k i / M}\right),
\qquad 0 \le i < N.
```

输出严格保持原始实部不变且色散符号与 `fft_1d` 完全一致，从而可直接交由 `phase_correct` 调相。二维版本 [`hilbert_reconstruct_2d`](../crates/nmr-dsp/src/hilbert.rs) 先沿 F2（`RR -> RI`）再沿 F1（`(RR, RI) -> (IR, II)`）可分离重构四象限谱。

---

## 12. 线性预测（Burg、SVD/TLS、镜像 LP）与单位圆极点反射

由 $`r`$ 个复指数极点组成的 FID 满足阶数 $`p \ge r`$ 的复自回归（AR）递推。[`crates/nmr-dsp/src/lp.rs`](../crates/nmr-dsp/src/lp.rs) 支持前向延伸间接维采样点与后向恢复前端死时间畸变点：

```math
\hat{x}[n] = \sum_{j=1}^{p} c_j\,x[n - j],
\qquad
\hat{x}_{\mathrm{bwd}}[n] = \sum_{j=1}^{p} \overline{c_j}\,x[n + j].
```

- **复数 Burg 递推**（Andersen, 1974）：以 $`k_m = -2 \sum e_f[n]\overline{e_b[n-1]} / \sum (\lvert e_f[n]\rvert^2 + \lvert e_b[n-1]\rvert^2)`$ 递推反射系数，严格保证 $`\lvert k_m\rvert < 1`$ 极点稳定且复杂度仅 $`\mathcal{O}(Np)`$；
- **SVD 与总体最小二乘（TLS）LP**：构造 $`(N-p)\times p`$ 预测矩阵 $`\mathbf{D}`$ 与目标向量 $`\mathbf{d}`$；SVD 截断噪声奇异值后求最小范数解，TLS 取增广矩阵 $`[\mathbf{D}\;\mathbf{d}]`$ 的最小右奇异向量；
- **镜像 LP**（Zhu & Bax, 1990）：针对零相位恒时实验，利用共轭对称 $`x[-k] = \overline{x[k]}`$ 将有效数据长度翻倍；
- **极点反射稳定（`fix_roots`）**：用 `faer` 求 $`p\times p`$ 伴随矩阵特征值 $`z_k`$，将单位圆外发散极点（$`\lvert z_k\rvert > 1`$）保持进动频率不变地反射入圆内：

```math
z_k' = \frac{1}{\overline{z_k}} = \frac{z_k}{\lvert z_k\rvert^2}
\qquad (\lvert z_k\rvert > 1),
```

再由 $`P(z) = \prod_{k=1}^p (z - z_k')`$ 重建稳定预测系数。

---

## 13. 非均匀采样（NUS）迭代软阈值重构

非均匀采样仅采集间接维全网格 $`\{0,\dots,N-1\}`$ 的稀疏子集 $`\Omega`$，直接补零 FFT 会引入严重的采样点扩散函数（PSF）伪影。[`crates/nmr-dsp/src/nus.rs`](../crates/nmr-dsp/src/nus.rs) 在内部补零网格 $`M \ge 2N`$ 上以复数软阈值算子执行稀疏 $`\ell_1`$ **迭代软阈值（IST）** 重构：

```math
\mathcal{S}_\tau(z) = z \cdot \max\!\left(0,\; 1 - \frac{\tau}{\lvert z\rvert}\right),
\qquad \tau_k = \alpha\,\max_i \lvert R^{(k)}[i]\rvert.
```

1. **残差累加 `IST-S`**（`hmsIST` / Stern–Kazimierczuk–Orekhov）：维护累加谱 $`Y^{(k)}`$ 与仅定义在采样点 $`\Omega`$ 上的时域残差 $`r^{(k)}`$：

```math
\begin{aligned}
R^{(k)} &= \mathcal{F}\!\big[r^{(k)}\big], \qquad
\Delta Y^{(k)} = \mathcal{S}_{\tau_k}\!\big(R^{(k)}\big), \\
Y^{(k+1)} &= Y^{(k)} + \Delta Y^{(k)}, \qquad
r^{(k+1)} = r^{(k)} - \gamma\,P_\Omega\,\mathcal{F}^{-1}\!\big[\Delta Y^{(k)}\big],
\end{aligned}
```

步长取 Parseval 安全上限 $`\gamma = \min\!\big(M/\lvert\Omega\rvert,\; 0.8/(1-\alpha)\big)`$，在 25% 稀疏采样下实现 $`R^2 > 0.99`$ 精确重建；
2. **几何降温 `IST-D`**（Drori, 2007）：每轮按 $`\tau_k = \tau_0\alpha^k`$ 软阈值后强加采样一致性 $`P_\Omega \hat{x}^{(k+1)} = x_\Omega`$；
3. **虚拟回波 IST**（Mayzel 等, 2014）：在 $`M \ge 4N`$ 网格上构造共轭镜像 $`s[M - n] = \overline{s[n]}`$，使零相位信号在频域化为纯实数以提升阈值信噪比。

---

## 14. 溶剂抑制、Traficante 切趾与 airPLS/Bernstein 基线

### 14.1 Marion–Ikura–Bax 时域卷积差分与 HLSVD 极点扣除

[`suppress_solvent`](../crates/nmr-dsp/src/solvent_suppression.rs) 提供三类互补溶剂抑制算法：
- **时域卷积差分**（Marion, Ikura & Bax, 1989）：将溶剂频偏 $`\Delta\nu`$ 解调至零频，用对称镜像边界和归一化低通核 $`g_m`$（`Boxcar`/`Sine`/`Sine2`/`Gaussian`，半宽 $`w`$）估计慢变溶剂包络后调制回原频并扣除，实现 `> 25 dB` 无相位畸变水峰抑制：

```math
s_{\mathrm{sup}}[n] = s[n] - e^{i 2\pi \Delta\nu\,n\Delta t}
  \sum_{m=-w}^{w} g_m\,\Big(s[n+m]\,e^{-i 2\pi \Delta\nu (n+m)\Delta t}\Big).
```

- **HLSVD 状态空间极点扣除**（Pijnappel 等, 1992）：对前 $`L_H`$ 个采样点构建 Hankel 矩阵并以 `faer` 瘦 SVD 提取秩-$`r`$ 左奇异子空间 $`\mathbf{U}_r`$，求解移位不变方程 $`\mathbf{U}_r^{\uparrow}\mathbf{Z} \approx \mathbf{U}_r^{\downarrow}`$ 的特征值 $`z_k = e^{(-\lambda_k + i 2\pi f_k)\Delta t}`$，对落入溶剂频带 $`[f_{\mathrm{low}}, f_{\mathrm{high}}]`$ 的极点经 QR 最小二乘拟合复振幅并从 FID 中精确扣除（实测抑制 `> 40 dB`）；
- **频域 Whittaker 缺口插值**：将溶剂频带内权重置零，由 $`O(N)`$ 五对角二阶差分求解器平滑桥接。

### 14.2 Traficante 窗、airPLS 与 Bernstein 基线

[`crates/nmr-dsp/src/advanced_filters.rs`](../crates/nmr-dsp/src/advanced_filters.rs) 补充了商业工作台常用窗函数与基线算法：
- **TopSpin 移位正弦铃（`SSB`）**：$`w[n] = \sin^p\!\big(\pi[\mathrm{off} + (1-\mathrm{off}) n/(N-1)]\big)`$，其中 $`\mathrm{off} = 1/\mathrm{SSB}`$（$`\mathrm{SSB}=2`$ 为余弦铃）；
- **Traficante `TRAF` / `TRAFS`**（Traficante & Nemeth, 1987）：记 $`E(t) = e^{-\pi\,\mathrm{LB}\,t}`$、$`E_c(t) = e^{-\pi\,\mathrm{LB}\,(T_{\max} - t)}`$，在分辨增强同时抑制尾部噪声放大：

```math
w_{\mathrm{TRAF}}(t) = \frac{E(t)}{E(t)^2 + E_c(t)^2},
\qquad
w_{\mathrm{TRAFS}}(t) = \frac{E(t)^2}{E(t)^3 + E_c(t)^3}.
```

- **airPLS 基线**（Zhang 等, 2010）：复用 $`O(N)`$ 五对角 Whittaker 求解器，迭代第 $`t`$ 轮对正残差（$`d_i \ge 0`$）赋权 `0`，对负残差赋指数权 $`w_i^{(t)} = \exp\!\big(t\lvert d_i\rvert / \sum_{d_j < 0}\lvert d_j\rvert\big)`$；
- **Bernstein 多项式基线**：在凸包保形基函数 $`B_{k,d}(u) = \binom{d}{k} u^k (1-u)^{d-k}`$ 上执行迭代 MAD 截尾最小二乘拟合。

---

## 15. 全局谱峰反卷积（GSD）与伪 Voigt 拟合法

[`crates/nmr-dsp/src/deconv.rs`](../crates/nmr-dsp/src/deconv.rs) 结合导数初筛与非线性最小二乘线型拟合解析重叠谱峰：

1. **GSD 导数寻峰**：利用 [`savitzky_golay_derivative`](../crates/nmr-dsp/src/advanced_filters.rs) 计算平滑一、二阶导数 $`(y', y'')`$；分离主峰对应 $`y''`$ 负极小且 $`y'`$ 向下过零点，隐蔽肩峰则由无过零的 $`y''`$ 负局部极小识别；
2. **伪 Voigt 线型与解析积分面积**：每条谱峰由共享半高半宽 $`\gamma_k`$ 的洛伦兹与高斯分量线性混合（$`\eta_k \in [0, 1]`$），拥有闭式积分面积：

```math
\begin{aligned}
V_k(x) &= A_k \left[
  \eta_k\,\frac{\gamma_k^2}{(x - x_{0,k})^2 + \gamma_k^2}
  + (1 - \eta_k)\,\exp\!\left(-\ln 2\,\frac{(x - x_{0,k})^2}{\gamma_k^2}\right)
\right], \\
\mathcal{A}_k &= \int_{-\infty}^{\infty} V_k(x)\,dx
= A_k\,\gamma_k\left(\eta_k\,\pi + (1 - \eta_k)\sqrt{\frac{\pi}{\ln 2}}\right).
\end{aligned}
```

3. **纯 Rust Levenberg–Marquardt（`faer`）**：将邻近峰划为连通簇，利用解析雅可比矩阵 $`\mathbf{J}`$ 迭代求解阻尼正规方程

```math
\Big(\mathbf{J}^\top\mathbf{J} + \mu\,\operatorname{diag}(\mathbf{J}^\top\mathbf{J})\Big)\,\Delta\boldsymbol{\theta}
= \mathbf{J}^\top\mathbf{r},
```

输出各单峰解析面积、拟合叠加谱、残差曲线、RMSE 与决定系数 $`R^2`$。

---

## 16. Hoye 多重峰裂分树与 qNMR 不确定度传递

### 16.1 逆向递归 $`J`$-裂分树（Hoye 等, 1994）

[`analyze_multiplets`](../crates/nmr-dsp/src/multiplet.rs) 将反卷积谱线按 Hz 频率聚类，自外向内递归剥离对称双峰对：
- 每步测试外侧间距 $`J = \nu_{\max} - \nu_{\mathrm{next}}`$，若簇内所有谱线均能在容差 `j_merge_tol_hz` 与合理强弱比下两两配对，则以各对中点替换原谱线，逐层收敛至中心位移 $`\delta_0`$；
- 相等耦合常数合并为重数（两个相等 $`J`$ 归为三重峰 `t`，三个归为四重峰 `q`；不等耦合依次记为 `dd`、`dt`、`td`、`ddd`；宽峰记为 `br s`；高阶非一级裂分记为 `m`），一键格式化为 `ACS / JOC`、`RSC`、`Angewandte` 或 `Nature` 期刊文本。

### 16.2 内标定量核磁（qNMR）纯度与 RSS 误差合成

内标定量按下式计算单一区间的质量分数及相对标准不确定度。各项假定相互独立。

```math
\begin{aligned}
P_x &= \frac{I_x}{I_{\mathrm{std}}}\,\frac{N_{\mathrm{std}}}{N_x}\,\frac{M_x}{M_{\mathrm{std}}}\,\frac{m_{\mathrm{std}}}{m_x}\,P_{\mathrm{std}}, \\
\frac{u(P_x)}{P_x} &= \sqrt{
  \left(\frac{u(I_x)}{I_x}\right)^2
  + \left(\frac{u(I_{\mathrm{std}})}{I_{\mathrm{std}}}\right)^2
  + \left(\frac{u(m_x)}{m_x}\right)^2
  + \left(\frac{u(m_{\mathrm{std}})}{m_{\mathrm{std}}}\right)^2
  + \left(\frac{u(P_{\mathrm{std}})}{P_{\mathrm{std}}}\right)^2
},
\end{aligned}
```

其中 $`I`$ 为积分面积，$`N`$ 为质子数，$`M`$ 为摩尔质量，$`m`$ 为称样质量，$`P_{\mathrm{std}}`$ 为标准品认证纯度。

多区间计算采用各段摩尔比的算术平均。设第 i 段摩尔比为 rᵢ，面积相对标准不确定度为 uᵢ，待测信号的合成相对项为 √Σ(rᵢuᵢ)² / Σrᵢ。程序取此值与区间相对均值标准误差中的较大者。内标面积、内标质量和认证纯度只各计一次。浓度计算使用体积项替代样品称量项。默认 SNR 阈值 150 仅用于提醒。[定量模型、局限与实验依据](VALIDATION.md)

---

## 17. 伪二维弛豫（T₁、T₂）与 DOSY Stejskal–Tanner 扩散方程

[`crates/nmr-dsp/src/relaxation.rs`](../crates/nmr-dsp/src/relaxation.rs) 沿伪二维数组（`vdlist`/`vclist`/`difflist`）提取选定化学位移处的峰强，经纯 Rust `faer` Levenberg–Marquardt 拟合衰减模型并由协方差矩阵 $`\hat{\sigma}_r^2(\mathbf{J}^\top\mathbf{J})^{-1}`$ 导出参数 $`1\sigma`$ 标准误差：

```math
\begin{aligned}
\text{T1 反转恢复：} &\quad M(t) = M_0\left(1 - 2\alpha\,e^{-t/T_1}\right), \\
\text{T1 饱和恢复：} &\quad M(t) = M_0\left(1 - e^{-t/T_1}\right), \\
\text{T2 CPMG 衰减：} &\quad M(t) = M_0\,e^{-t/T_2} + c, \\
\text{DOSY Stejskal–Tanner：} &\quad I(g) = I_0\,\exp\!\left(-D\,(\gamma\,g\,\delta\,s_{\mathrm{shape}})^2\,\Delta_{\mathrm{eff}}\right),
\end{aligned}
```

其中 $`g`$ 为梯度场强（$`\mathrm{T\,m^{-1}}`$），$`s_{\mathrm{shape}}`$ 为梯度波形因子（Bruker `SMSQ10.100` 取 `0.9`、`SINE` 取 $`2/\pi`$、矩形取 `1.0`），有效扩散时间 $`\Delta_{\mathrm{eff}}`$ 对应不同脉冲序列：
- **单极梯度（`Monopolar`）**：$`\Delta_{\mathrm{eff}} = \Delta - \delta/3`$；
- **双极 LED（`BipolarLed`, `ledbpgp2s`）**：$`\Delta_{\mathrm{eff}} = \Delta - \delta/3 - \tau/2`$；
- **对流补偿双回波（`DoubleSte`, `dstebpgp3s`）**：$`\Delta_{\mathrm{eff}} = \Delta - 5\delta/3 - \tau`$。

构建 **二维 HR-DOSY 伪谱**（[`build_dosy_2d_pseudo_spectrum`](../crates/nmr-dsp/src/relaxation.rs)）时，将每组拟合得到的 $`(D_k, \sigma_{D_k})`$ 以首行一维谱强加权投影为对数扩散轴 $`y = \log_{10} D`$ 上的归一化高斯峰，展宽为 $`\sigma_{\log D} = \sigma_{D_k} / (D_k \ln 10)`$。

---

## 18. 理论 ↔ 源码 ↔ 自动化核验对照矩阵

| 编号 | 数学 / 物理定理 | 对应 Rust 源码 | 自动化核验与实测精度 |
| :---: | :--- | :--- | :--- |
| 1–3 | 旋转系 Bloch 方程、$`AX_n`$ Pascal 哈密顿量（9/13 极点）、2D COSY | `nmr-core/signal.rs`, `nmr-dsp/synthetic.rs` | `verify_math.py` #1–3 (`1.99e-11`, `0.00e+00`, `< 0.08 ppm`)；Rust #1 |
| 4 | Bruker 75 组 `DSPFVS`/`DECIM` 固件表与傅里叶分数 `GRPDLY` 移相 | `nmr-io/bruker/group_delay.rs`, `nmr-dsp/digital_filter.rs` | `verify_math.py` #4 (`2.35e-16`)；Rust #3 (`< 1e-11`) |
| 5–8 | Kramers–Kronig Hilbert 对、$`\frac{1}{2}\coth(z/2)`$ 半采样规则、酉 DFT | `nmr-dsp/fft.rs` | `verify_math.py` #5–8 (`4.93e-5`, 收敛阶 `2.002`, `2.24e-16`, `4.62e-14`)；Rust #2 |
| 9–11 | Ernst 匹配滤波 Cauchy–Schwarz、GM 高斯化、Savitzky–Golay QR 法方程 | `nmr-dsp/apodization.rs` | `verify_math.py` #9–11 (`CS=1.0`, `5.55e-17`, `1.55e-12`)；Rust #4–5 |
| 12 | 相位旋转负瓣规律与 ACME 最小熵全局极值 | `nmr-dsp/phase.rs` | `verify_math.py` #12 (负能量 `0.298 → 3e-5`)；Rust #6 |
| 13–15 | arPLS $`O(N)`$ 五对角 `LDLᵀ`、4 阶 Butterworth $`H(\omega)`$、非对称权重 | `nmr-dsp/baseline.rs` | `verify_math.py` #13–15 (`2.70e-10`, `5.23e-14`, `RMSE=0.0454`)；Rust #7 |
| 16–18 | QMF Smith–Barnwell ($`\lvert H_0\rvert^2+\lvert H_1\rvert^2\equiv 2`$)、à trous SWT、MAD | `nmr-dsp/wavelet.rs`, `nmr-core/metrics.rs` | `verify_math.py` #16–18 (`4.55e-12`, `5.21e-12`, `0.24%`)；Rust #8 |
| 19–21 | Vandermonde 秩 9 定理、`FftHankelOperator`、Lanczos + 单 IFFT 投影 | `nmr-dsp/cadzow.rs` | `verify_math.py` #19–21 (`6.46e-12`, `1.83e-14`, `2.84e-14`)；Rust #9 |
| 22–24 | 多扫描 $`\sqrt{M}`$ 规律、SplitMix64 Box–Muller、抛物线寻峰与 Rust CLI 一致性 | `nmr-dsp/multiscan.rs`, `peaks.rs`, `metrics.rs` | `verify_math.py` #22–24 (`R²=0.99968`, `102.90 dB` 完全一致)；Rust #10 |
| 25–26 | 二维超复数正交（`States`/`States-TPPI`/`Echo-Antiecho`）、四象限调相与 Hilbert `ht` | `nmr-dsp/quadrature2d.rs`, `nmr-dsp/hilbert.rs` | Rust 单元测试（镜像峰抑制、四象限调相 `< 1e-10`、`hilbert_exact` 机器精度） |
| 27–29 | Burg/SVD/TLS/镜像 LP + 极点反射、NUS `IST-S`/`IST-D`/`VirtualEcho`、MIB/HLSVD 抑制 | `nmr-dsp/lp.rs`, `nus.rs`, `solvent_suppression.rs`, `advanced_filters.rs` | Rust 单元测试（SVD/TLS `< 1e-4`、25% NUS `R² > 0.99`、MIB `> 25 dB`、HLSVD `> 40 dB`） |
| 30–32 | GSD + 伪 Voigt LM 反卷积、Hoye $`J`$-树多重峰、qNMR RSS、Marching Squares、T1/T2/DOSY LM | `nmr-dsp/deconv.rs`, `multiplet.rs`, `qnmr.rs`, `contour.rs`, `relaxation.rs` | Rust 单元与工作流集成测试（乙醇 `t`/`q`、qNMR 误差合成、T1/T2/DOSY 参数还原） |

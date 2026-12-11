# 第一性原理数学与物理推导专著 (`NMR-READ`)

[English](MATH_AND_PHYSICS.md) · **简体中文** · [系统架构](ARCHITECTURE.md) · [← 返回 README](../README.zh-CN.md)

> 本文推导 `nmr-core`、`nmr-io` 和 `nmr-dsp` 所采用的物理与数值模型。[24 项 Python 数值检验](../scripts/verify_math.py) 覆盖其中的关键不变量，`cargo test --workspace` 则运行 Rust 实现的测试。可用 `--cli` 指定编译后的可执行文件，对比乙醇基准结果。CI 也按此方式运行。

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
10. [理论 ↔ 源码 ↔ 自动化核验对照矩阵](#10-理论--源码--自动化核验对照矩阵)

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

第 4 项检验完整解析 [`crates/nmr-io/src/bruker.rs`](../crates/nmr-io/src/bruker.rs) 中内置的全部 **75** 组 `(DSPFVS, DECIM)` 固件参数表，并验证分数延迟 `GRPDLY = 67.98` 还原残差仅 **`2.35e-16`**。对于 Bruker 预处理文件（`pdata/1/1r`, `1i`），则按 `2.0_f64.powi(nc_proc)` 精确还原 `NC_proc` 二的幂缩放。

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

## 10. 理论 ↔ 源码 ↔ 自动化核验对照矩阵

| 编号 | 数学 / 物理定理 | 对应 Rust 源码 | 自动化核验与实测精度 |
| :---: | :--- | :--- | :--- |
| 1–3 | 旋转系 Bloch 方程、$`AX_n`$ Pascal 哈密顿量（9/13 极点）、2D COSY | `nmr-core/signal.rs`, `nmr-dsp/synthetic.rs` | `verify_math.py` #1–3 (`1.99e-11`, `0.00e+00`, `< 0.08 ppm`)；Rust #1 |
| 4 | Bruker 75 组 `DSPFVS`/`DECIM` 固件表与傅里叶分数 `GRPDLY` 移相 | `nmr-io/bruker.rs`, `nmr-dsp/digital_filter.rs` | `verify_math.py` #4 (`2.35e-16`)；Rust #3 (`< 1e-11`) |
| 5–8 | Kramers–Kronig Hilbert 对、$`\frac{1}{2}\coth(z/2)`$ 半采样规则、酉 DFT | `nmr-dsp/fft.rs` | `verify_math.py` #5–8 (`4.93e-5`, 收敛阶 `2.002`, `2.24e-16`, `4.62e-14`)；Rust #2 |
| 9–11 | Ernst 匹配滤波 Cauchy–Schwarz、GM 高斯化、Savitzky–Golay QR 法方程 | `nmr-dsp/apodization.rs` | `verify_math.py` #9–11 (`CS=1.0`, `5.55e-17`, `1.55e-12`)；Rust #4–5 |
| 12 | 相位旋转负瓣规律与 ACME 最小熵全局极值 | `nmr-dsp/phase.rs` | `verify_math.py` #12 (负能量 `0.298 → 3e-5`)；Rust #6 |
| 13–15 | arPLS $`O(N)`$ 五对角 `LDLᵀ`、4 阶 Butterworth $`H(\omega)`$、非对称权重 | `nmr-dsp/baseline.rs` | `verify_math.py` #13–15 (`2.70e-10`, `5.23e-14`, `RMSE=0.0454`)；Rust #7 |
| 16–18 | QMF Smith–Barnwell ($`\lvert H_0\rvert^2+\lvert H_1\rvert^2\equiv 2`$)、à trous SWT、MAD | `nmr-dsp/wavelet.rs`, `nmr-core/metrics.rs` | `verify_math.py` #16–18 (`4.55e-12`, `5.21e-12`, `0.24%`)；Rust #8 |
| 19–21 | Vandermonde 秩 9 定理、`FftHankelOperator`、Lanczos + 单 IFFT 投影 | `nmr-dsp/cadzow.rs` | `verify_math.py` #19–21 (`6.46e-12`, `1.83e-14`, `2.84e-14`)；Rust #9 |
| 22–24 | 多扫描 $`\sqrt{M}`$ 规律、SplitMix64 Box–Muller、抛物线寻峰与 Rust CLI 一致性 | `nmr-dsp/multiscan.rs`, `peaks.rs`, `metrics.rs` | `verify_math.py` #22–24 (`R²=0.99968`, `102.90 dB` 完全一致)；Rust #10 |

<div align="center">

<img src="docs/assets/logo.svg" width="96" alt="NMR-READ 标志">

<h1>NMR-READ · 纯 Rust 跨平台核磁共振读取与降噪工作台</h1>

<p><b>多厂商波谱读取 · 类型安全节点图管线 · 无矩阵 <i>O</i>(<i>N</i> log <i>N</i>) Cadzow 低秩去噪 · 桌面端与 WebAssembly</b><br>
零 C/Fortran 外部依赖 · 九大厂商格式纯 Rust 解码 · 第一性原理数学与物理推导</p>

<p>
  <a href="https://felixjiashengfu.github.io/NMR-READ/"><img alt="在线网页版 Wasm" src="https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E7%BD%91%E9%A1%B5%E7%89%88-WebAssembly-0284c7?style=flat-square"></a>
  <img alt="Rust 2024 零 FFI" src="https://img.shields.io/badge/Rust-2024%20%C2%B7%20%E9%9B%B6%20FFI-0f766e?style=flat-square">
  <a href="#系统架构多厂商格式与节点图工作台"><img alt="支持 9 类波谱格式" src="https://img.shields.io/badge/%E6%94%AF%E6%8C%81%E6%A0%BC%E5%BC%8F-9%20%E5%A4%A7%E5%8E%82%E5%95%86%E6%A0%87%E5%87%86-7c3aed?style=flat-square"></a>
  <a href="https://github.com/FelixJiashengFu/NMR-READ/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/FelixJiashengFu/NMR-READ/actions/workflows/ci.yml/badge.svg"></a>
  <a href="scripts/verify_math.py"><img alt="数学核验 24 项通过" src="https://img.shields.io/badge/%E6%95%B0%E5%AD%A6%E6%A0%B8%E9%AA%8C-24%20%2F%2024-15803d?style=flat-square"></a>
  <a href="LICENSE-MIT"><img alt="MIT OR Apache-2.0 许可证" src="https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-334155?style=flat-square"></a>
</p>

<p><a href="README.md">English</a> · <b>简体中文</b></p>

<p>
  <a href="https://felixjiashengfu.github.io/NMR-READ/">在线 Wasm 工作台</a> ·
  <a href="#一分钟概览">项目概览</a> ·
  <a href="#数学与物理第一性原理">数学与物理原理</a> ·
  <a href="#纯-rust-去噪实测基准">去噪基准</a> ·
  <a href="#系统架构多厂商格式与节点图工作台">格式与架构</a> ·
  <a href="#快速开始">快速开始</a> ·
  <a href="#测试校验与开源协议">测试与校验</a>
</p>

<a href="docs/MATH_AND_PHYSICS.zh-CN.md"><img src="docs/assets/hero-showcase.zh.svg" width="880" alt="NMR-READ 全景展示：500 MHz ¹H 乙醇去噪全谱对比、正交复数 FID、纯 Rust 实测信噪比增益与已核验的数学不变量"></a>

<p><sub>上图全部谱线、去噪指标与数学不变量误差均直接由实测 Rust 计算内核（<a href="crates/nmr-dsp/"><code>crates/nmr-dsp</code></a>）及 24 项独立校验脚本（<a href="scripts/verify_math.py"><code>scripts/verify_math.py</code></a>）计算绘制。</sub></p>

</div>

---

## 一分钟概览

**`NMR-READ`** 是一个完全采用 **安全纯 Rust** 独立编写的跨平台核磁共振（NMR）数据处理与交互式分析工作台，涵盖多厂商二进制解码、20 节点有向无环图（DAG）可视化管线、无界面命令行工具（`nmr-read`）以及零安装浏览器 WebAssembly 在线工作室（[**felixjiashengfu.github.io/NMR-READ**](https://felixjiashengfu.github.io/NMR-READ/)）。项目汲取了 `nmrglue`、`cheminfo/nmr-parser`、`loom`、`NMRTools.jl`、`SpectroChemPy`、`spinsolveproc`、`nmrML` 与 `0ffz/node-nmr` 的工程设计精华，将所有傅里叶变换、正交镜像小波（QMF）、带状 Cholesky 基线与无矩阵 Hankel SVD 完全用纯 Rust 实现，**不依赖任何 `FFTW3`、`wavelib`、`PROPACK` 或 `OpenBLAS` 动态库**。

<table>
  <tr>
    <td align="center" width="25%"><h3>+63.3 至 +64.5 dB</h3><sub>Cadzow Hankel SVD 增益<br>¹H 乙醇 <code>39.6 → 102.9 dB</code></sub></td>
    <td align="center" width="25%"><h3>0.9956 – 0.9993</h3><sub>谱线结构保真度<br>对比无噪真值的 1D SSIM</sub></td>
    <td align="center" width="25%"><h3>9 大波谱格式</h3><sub>纯 Rust 二进制与 XML 解析<br>文件夹 · 多文件 · <code>.zip</code> 归档</sub></td>
    <td align="center" width="25%"><h3>零 C / Fortran FFI</h3><sub>单一代码库原生交叉编译<br>桌面端（macOS/Linux/Win）+ Wasm32</sub></td>
  </tr>
</table>

> **配套技术专著**
> - **第一性原理数学与物理推导（全 10 章）**：[**`docs/MATH_AND_PHYSICS.zh-CN.md`**](docs/MATH_AND_PHYSICS.zh-CN.md)（[English Version](docs/MATH_AND_PHYSICS.md)）—— 完整推演旋转系 Bloch 方程、$`AX_n`$ 自旋哈密顿量、Bruker 群延迟移除、Kramers–Kronig 与半采样首点规则、Cauchy–Schwarz 匹配滤波、ACME 熵相位、$`O(N)`$ 五对角 `arPLS`、Smith–Barnwell 小波与无矩阵 $`O(N\log N)`$ Cadzow SVD。
> - **系统架构与 9 格式字节规范**：[**`docs/ARCHITECTURE.md`**](docs/ARCHITECTURE.md) —— Crate 模块依赖拓扑、九大格式底层字节布局与 20 节点 DAG 引擎源码剖析。

---

## 数学与物理第一性原理

<div align="center">
<img src="docs/assets/nmr-physics-panels.zh.svg" width="900" alt="由数学方程实时计算生成的核心核磁物理图解：Kramers-Kronig 半采样首点规则、¹H 乙醇 Hankel 奇异值断崖与 arPLS 四阶巴特沃斯响应">
</div>

### 1. 旋转坐标系 Bloch 方程与 $`AX_n`$ Pascal 自旋哈密顿量（`nmr-core`, `synthetic.rs`）

在静磁场 $`B_0`$ 中，抗磁屏蔽使观测核进动角频率偏移 $`\Omega = 2\pi\nu_{\mathrm{SF}}(\delta - \delta_{\mathrm{carrier}})`$，复横向磁化强度满足 Bloch 弛豫方程 $`dM_+/dt = (i\Omega - 1/T_2^*)M_+`$。当核 $`A`$ 与 $`n`$ 个磁等价邻近核通过久期哈密顿量 $`\hat{H} = -\Omega_A\hat{I}_{Az} - \Omega_X\sum_j \hat{I}_{Xj,z} + 2\pi J\,\hat{I}_{Az}\sum_j \hat{I}_{Xj,z}`$ 弱耦合时，其单量子跃迁归并为 $`n+1`$ 条二项式简并谱线：

```math
\Delta\nu_r = \left(r - \frac{n}{2}\right)J,
\qquad
w_r = \frac{1}{2^n}\binom{n}{r},
\qquad
r = 0,\dots,n.
```

`verify_math.py` 第 2 项对 $`2^{n+1}\times 2^{n+1}`$ 量子自旋哈密顿矩阵直接对角化，与 `synthetic.rs` 误差 **`0.00e+00`**，证实 ¹H 乙醇精确包含 **9 个极点**、¹H 乙苯包含 **13 个极点**。

### 2. Bruker 群延迟移除与半采样首点规则（`digital_filter.rs`, `fft.rs`）

Bruker 过采样数字抽取滤波器（内置 `bruker.rs` 的 **75** 组 `DSPFVS`/`DECIM` 查表）引入分数群延迟 `GRPDLY` $`\tau_g`$；`remove_digital_filter` 通过有符号频率线性相位斜坡 $`e^{+i 2\pi k_{\mathrm{signed}}\tau_g / N}`$ 以 **`2.35e-16`** 精度精确复原 $`t=0`$ 回波起点。随后的傅里叶变换执行 **Otting 半采样首点规则**（$`s[0] \leftarrow \frac{1}{2}s[0]`$）：

```math
\begin{aligned}
S_{\mathrm{rect}}(z) &= \frac{1}{1-e^{-z}} = \frac{1}{z} + \frac{1}{2} + \frac{z}{12} - \mathcal{O}(z^3), \\
S_{\mathrm{trap}}(z) &= \frac{1}{2}\coth\!\left(\frac{z}{2}\right) = \frac{1}{z} + \frac{z}{12} - \frac{z^3}{720} + \mathcal{O}(z^5),
\end{aligned}
```

彻底消除 $`+\frac{1}{2\sqrt{N}}s[0]`$ 直流基线抬升（Rust 测试 #2 实测抑制 `> 100×`），并将离散求积精度从 $`\mathcal{O}(\Delta t)`$ 提升到 $`\mathcal{O}(\Delta t^2)`$（实测收敛阶 `2.002`）。

### 3. Ernst 匹配滤波、ACME 熵自动相位与 $`O(N)`$ 五对角 arPLS（`apodization.rs`, `phase.rs`, `baseline.rs`）

- **Cauchy–Schwarz 匹配滤波**：在 $`L^2([0,\infty))`$ 上极大化信噪比证明指数窗在 $`\mathrm{LB}_{\mathrm{opt}} = (\pi T_2^*)^{-1}`$ 处取得唯一全局最优（饱和度 `= 1.000000000000000`）；`LorentzToGauss` 则精确抵消指数弛豫生成高斯线型（残差 `5.55e-17`）。
- **ACME 自动相位**：`auto_phase_entropy` 极小化归一化一阶差分香农熵与尺度不变负能量惩罚 $`1000\,\sum_{R_i<0} R_i^2 / \sum_i R_i^2`$，将相位畸变负瓣能量比由 `0.298` 压低至 `0.00003`。
- **arPLS 五对角 `LDLᵀ`**：以精确 $`\mathcal{O}(N)`$ 带状 Cholesky 分解求解 $`(\mathbf{W} + \lambda \mathbf{D}_2^\top\mathbf{D}_2)\mathbf{z} = \mathbf{W}\mathbf{y}`$（对比稠密求解仅 `2.70e-10`），实现四阶巴特沃斯平滑 $`H(\omega) = [1 + 16\lambda\sin^4(\omega/2)]^{-1}`$ 并使峰区权重坍缩至 `1e-8`。

<p align="center">
  <img src="docs/figures/fig2_conditioning_phase_baseline.png" width="96%" alt="图 2：Bruker 群延迟移除、Ernst 匹配滤波极值、ACME 2D 相位地形与 arPLS 基线估计">
</p>

### 4. 正交 QMF 孔洞小波与无矩阵 $`O(N \log N)`$ Cadzow Hankel SVD（`wavelet.rs`, `cadzow.rs`）

- **QMF 与孔洞 SWT**：5 类正交滤波器组（`Haar`/`Db2`/`Db4`/`Db6`/`Sym4`）均满足 Smith–Barnwell 恒等式 $`\lvert H_0(\omega)\rvert^2 + \lvert H_1(\omega)\rvert^2 \equiv 2`$（`4.55e-12`）与 $`2N`$ 对称镜像延拓完美重构（素数长度 `5.21e-12`），配合一阶差分 MAD 噪声估计（强峰干扰下误差 `0.24%`）。
- **Kronecker 秩定理与无矩阵 Cadzow**：$`r`$ 极点信号构成的 Hankel 矩阵精确分解为 $`\mathbf{H} = \mathbf{V}_L \operatorname{diag}(\mathbf{c})\mathbf{V}_K^\top`$（残差 `6.46e-12`，¹H 乙醇 $`\sigma_9/\sigma_{10} = 3.69\times 10^9`$）。`cadzow.rs` 结合 FFT 反转卷积算子 `FftHankelOperator`（`1.83e-14`）、完全重正交 Golub–Kahan–Lanczos + `faer` 奇异值（`3.32e-14`）及 **单 IFFT 反对角投影**（`2.84e-14`），在 Wasm 中以线性对数空间实现极致低秩去噪。

<p align="center">
  <img src="docs/figures/fig3_wavelet_and_2d_cosy.png" width="96%" alt="图 3：Sym4 QMF 功率互补谱、2D COSY 相关谱等高线与多扫描 √M 信噪比定律">
</p>

---

## 纯 Rust 去噪实测基准

以下数据均由工作区 `cargo run --release -p nmr-read-cli -- benchmark` 实测得到（确定性 `SplitMix64` Box–Muller 复高斯白噪声 `seed = 42`, `noise = 0.25`）：

<p align="center">
  <img src="docs/figures/fig1_denoising_ethanol.png" width="96%" alt="图 1：¹H 乙醇去噪全谱对比、CH2 四重峰与 CH3 三重峰放大、Hankel 奇异值断崖与噪声扫描基准">
</p>

| 预设分子与点数 | 处理阶段 | 信噪比 SNR (dB) | 信噪比增益 | 均方根误差 RMSE | 结构相似度 SSIM |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **¹H 乙醇** (`N=2048`) | 含噪原始 FFT | `39.56 dB` | — | `0.2495` | `0.8794` |
| *（精确 9 极点）* | **Sym4 SWT 小波**（4 层软阈值） | `73.28 dB` | `+33.72 dB` | `0.1376` | `0.9718` |
| | **Cadzow Hankel SVD**（`r=16`, 2 轮） | **`102.90 dB`** | **`+63.34 dB`** | **`0.0473`** | **`0.9956`** |
| **¹H 乙醇** (`N=1024`) | 含噪原始 FFT | `42.11 dB` | — | `0.2532` | `0.9355` |
| | **Sym4 SWT 小波**（4 层软阈值） | `75.06 dB` | `+32.95 dB` | `0.1690` | `0.9820` |
| | **Cadzow Hankel SVD**（`r=16`, 2 轮） | **`99.63 dB`** | **`+57.52 dB`** | **`0.0654`** | **`0.9957`** |
| **¹H 乙苯** (`N=2048`) | 含噪原始 FFT | `45.06 dB` | — | `0.2495` | `0.9635` |
| *（精确 13 极点）* | **Sym4 SWT 小波**（4 层软阈值） | `78.78 dB` | `+33.72 dB` | `0.1656` | `0.9906` |
| | **Cadzow Hankel SVD**（`r=16`, 2 轮） | **`109.60 dB`** | **`+64.54 dB`** | **`0.0480`** | **`0.9993`** |

---

## 系统架构、多厂商格式与节点图工作台

<p align="center">
  <img src="docs/assets/architecture-pipeline.zh.svg" width="96%" alt="NMR-READ 纯 Rust 工作区架构与无矩阵 O(N log N) Cadzow SVD 流程">
</p>

| 厂商 / 标准格式 | 支持文件与后缀 | 纯 Rust 核心解码与导出能力（`crates/nmr-io`） |
| :--- | :--- | :--- |
| **Bruker TopSpin** | `acqus`, `acqu2s`, `procs`, `fid`, `ser`, `pdata/1/1r`+`1i` | 1D/2D 原始与已处理谱图、`BYTORDP`/`DTYPA`/`NC_proc` 缩放、`GRPDLY` 与 75 组 `DSPFVS`/`DECIM` 数字滤波移除 |
| **JCAMP-DX** | `.dx`, `.jdx` | AFFN 与 **ASDF** 压缩格式（`SQZ` / `DIF` / `DUP`）、`NTUPLES`/`PAGE` 复数页及 AFFN 导出 |
| **Varian / Agilent** | `procpar` + `fid` | 大端 32B 文件头与 28B 块头（`i16`/`i32`/`f32`）、1D 与 2D 多扫描解码 |
| **JEOL Delta** | `.jdf` | 自动识别大/小端（`JEOL.NMR` / `RMN.LOEJ`）、参数块及 1D/2D 分块子矩阵重排 |
| **NMRPipe** | `.fid`, `.ft1`, `.ft2` | 自动识别端序的 2048B `fdata` 头、1D/2D 实虚阵列及 `.ft1`/`.fid` 1D 导出 |
| **Magritek Spinsolve** | `acqu.par` + `data.1d` / `spectrum.1d` / `nmr_fid.dx` | 台式谱仪 32B 小端 `.1d` 二进制与 JCAMP-DX 读取 |
| **Sparky UCSF** | `.ucsf` | 大端 180B 全局头 + 128B 轴头 + 分块二维矩阵 |
| **nmrML** | `.nmrML` | 基于 `quick-xml` 的开放 XML 解析与 Base64（`complex128` / `complex64` / `float64`）数组解码 |
| **CSV / TSV / ZIP** | `.csv`, `.tsv`, `.zip`, `.nmrflow.json` | 谱图与峰表导出、纯 Rust `zip` (`zlib-rs`) 内存目录树解压、序列化节点图工作流 |

<details>
<summary>展开查看全部 20 类交互式节点图模块与 3 套内置演示预设（<code>crates/nmr-read-gui</code>）</summary>

- **三色类型检查端口（`PinKind`）**：青蓝色 `Signal1D`、紫色 `Signal2D`、琥珀色 `PeakList`；由防环 DFS 拓扑求值引擎实时调度并显示每个节点的毫秒级执行耗时（`engine.rs`）。
- **数据源节点（4 类）**：`Synthetic1D`、`Synthetic2DCosy`、`LoadedDataset1D`、`LoadedDataset2D`。
- **时域调理与变换（6 类）**：`RemoveDigitalFilter`、`DcOffset`、`Apodization`（EM/GM/Sine-Bell/Hanning/Hamming）、`ZeroFill`、`Fft1D`、`Ifft1D`。
- **去噪与频域校正（6 类）**：`WaveletDenoise`（`Haar`/`Db2`/`Db4`/`Db6`/`Sym4` × Hard/Soft/Garrote）、`CadzowDenoise`、`SavitzkyGolay`、`PhaseCorrect`（手动或 ACME 自动相位）、`BaselineCorrect`（带状 arPLS 或加权多项式）、`Fft2D`。
- **分析与可视化（4 类）**：`PeakPick`（抛物线亚离散点插值与 FWHM 线宽）、`CompareMetrics`（SNR/RMSE/PSNR/SSIM）、`SpectrumPlot1D`（标准高场在右 ppm 坐标轴）、`HeatmapPlot2D`。
- **内置预设**：`1H Ethanol: Noisy vs Wavelet vs Cadzow`、`1H Ethylbenzene: Apod + Auto-Phase + arPLS Baseline`、`2D COSY FFT & Heatmap`。

</details>

---

## 快速开始

### 1. 零安装浏览器网页版（WebAssembly）

在任意现代浏览器中直接打开：**[https://felixjiashengfu.github.io/NMR-READ/](https://felixjiashengfu.github.io/NMR-READ/)**

- 点击顶部 **`Presets`** 一键切换三套完整演示流程，或把 `.jdx`、`.jdf`、`.ft1`/`.ft2`、`.ucsf`、`.nmrML`、`.csv` 以及打包为 `.zip` 的 Bruker / Varian / Spinsolve 实验目录直接拖入画布。
- 支持一键导出 `.csv`、`.jdx`、`.ft1`、`peaks.csv` 及 **`.nmrflow.json`** 可复现工作流。

### 2. 本地原生桌面端 GUI

预先安装 [Rust 工具链](https://rustup.rs/)（Linux 若需调用系统文件选择对话框请安装 `libgtk-3-dev`）：

```bash
git clone https://github.com/FelixJiashengFu/NMR-READ.git
cd NMR-READ
cargo run --release -p nmr-read-gui
```

### 3. 命令行批处理工具（`nmr-read`）

```bash
# 查看任意实验目录或 NMR 文件的维度、核素、谱宽、GRPDLY 与信噪比
cargo run --release -p nmr-read-cli -- inspect path/to/experiment

# 执行完整 1D 批处理并导出 CSV 谱图与峰表
cargo run --release -p nmr-read-cli -- process path/to/bruker_exp \
  --remove-df --fft --auto-phase --baseline-lambda 1000000 --cadzow-rank 16 \
  --out-csv spectrum.csv --out-peaks peaks.csv

# 在 CSV、JCAMP-DX (.jdx) 与 NMRPipe (.ft1) 格式间自由转换
cargo run --release -p nmr-read-cli -- convert path/to/experiment --to jdx --output spectrum.jdx

# 复现 ¹H 乙醇纯 Rust 去噪基准测试
cargo run --release -p nmr-read-cli -- benchmark --preset ethanol --points 2048 --noise 0.25
```

---

## 测试、校验与开源协议

```bash
# 1. 运行全部 29 项 Rust 工作区单元测试与物理不变量测试
cargo test --workspace

# 2. 验证浏览器 WebAssembly (wasm32-unknown-unknown) 编译通过
cargo check -p nmr-read-gui --target wasm32-unknown-unknown --bin nmr-read-gui

# 3. 运行 24 项独立第一性原理 Python 数学与物理核验
python scripts/verify_math.py

# 4. 校验矢量 SVG 确定性重建与全部 Markdown 文档公式/链接完整性
python scripts/generate_visuals.py --svgs-only
node scripts/check_math.mjs README.md README.zh-CN.md docs/MATH_AND_PHYSICS.md docs/MATH_AND_PHYSICS.zh-CN.md docs/ARCHITECTURE.md
```

<details>
<summary>仓库目录结构</summary>

```text
NMR-READ/
├── crates/
│   ├── nmr-core/       # 1D/2D 复数信号容器、AxisMeta 定标、PeakList、MAD/SSIM 指标
│   ├── nmr-io/         # 9 大波谱格式纯 Rust 编解码器与内存 ZIP VirtualTree
│   ├── nmr-dsp/        # 数字滤波、切趾、FFT、ACME 相位、arPLS LDLᵀ、SWT、Cadzow SVD 及 10 项不变量测试
│   ├── nmr-read-cli/   # 命令行批处理工具（inspect / process / convert / benchmark）
│   └── nmr-read-gui/   # 桌面端与 Wasm32 egui-snarl 节点图工作台（20 类节点）
├── docs/
│   ├── MATH_AND_PHYSICS.md       # 英文 10 章第一性原理数学与物理推导专著
│   ├── MATH_AND_PHYSICS.zh-CN.md # 简体中文 10 章第一性原理数学与物理推导专著
│   ├── ARCHITECTURE.md           # 中英双语工作区架构、厂商字节规范与 DAG 引擎说明
│   ├── assets/                   # 确定性矢量 Logo、双语全景图与原理/架构 SVG
│   └── figures/                  # 300-DPI 科研发表级配图
├── scripts/
│   ├── verify_math.py            # 24 项自动化数学/物理核验与 Rust CLI 一致性测试
│   ├── generate_visuals.py       # 确定性 SVG（--svgs-only）与 300-DPI PNG 配图生成脚本
│   └── check_math.mjs            # MathJax 语法、公式宽度 (<= 95ex)、表格竖线与链接检查器
├── Trunk.toml                    # WebAssembly Trunk 打包配置
└── index.html                    # GitHub Pages Wasm 启动入口
```

</details>

### 引用方式

```bibtex
@software{fu2026nmrread,
  title  = {NMR-READ: Pure-Rust Multi-Vendor NMR Reader, Node-Graph Processor, and Denoising Studio},
  author = {Fu, Jiasheng},
  url    = {https://github.com/FelixJiashengFu/NMR-READ},
  year   = {2026}
}
```

### 开源协议

本项目采用双协议授权，用户可任选 [MIT License](LICENSE-MIT) 或 [Apache License, Version 2.0](LICENSE-APACHE)。

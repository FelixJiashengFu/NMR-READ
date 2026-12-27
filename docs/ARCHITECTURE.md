# 系统架构、厂商二进制规范与节点图引擎 · Architecture & Wire Specifications (`NMR-READ`)

> **语言 · Language**: 本文档以中英双语对照阐述 `NMR-READ` 的零 C/Fortran FFI 纯 Rust 工作区拓扑、9 大波谱格式底层字节布局、`O(N)`/`O(N log N)` 核函数内存设计，以及桌面端与 WebAssembly 共用的 DAG 节点图求值引擎。
>
> This document details the zero-FFI pure-Rust workspace topology of `NMR-READ`, byte-level vendor wire formats across all 9 supported spectroscopy standards, linear/log-linear kernel memory layouts, and the shared native/Wasm node-graph evaluation engine.

**Navigation · 导航**: [README (EN)](../README.md) · [简体中文 README](../README.zh-CN.md) · [Math & Physics (EN)](MATH_AND_PHYSICS.md) · [数学与物理推导 (ZH)](MATH_AND_PHYSICS.zh-CN.md)

---

<p align="center">
  <img src="assets/architecture-pipeline.svg" width="96%" alt="NMR-READ pure-Rust zero-FFI workspace pipeline and matrix-free Cadzow Hankel SVD architecture">
</p>

---

## 1. 工作区模块拓扑 · Workspace Crate Topology

`NMR-READ` 使用 Rust 2024 edition 单一工作区（[`Cargo.toml`](../Cargo.toml)），完全消除 `FFTW3`、`OpenBLAS`、`PROPACK` 与 `wavelib` 等外部动态库依赖，桌面端与 `wasm32-unknown-unknown` 共用 DSP 源码：

```mermaid
flowchart LR
    subgraph CORE["nmr-core (Data, Solvents & Metrics)"]
        SIG["signal.rs · analysis.rs<br/>Signal1D · Signal2D · HyperComplex4Quad · Pseudo2DAxis"]
        DB["solvents.rs · peaks.rs · metrics.rs<br/>Fulmer/Gottlieb DB · Deconv · Multiplet · qNMR · SSIM"]
    end

    subgraph IO["nmr-io (9 Formats + 2D Writers + Reports)"]
        VFS["virtual_fs.rs<br/>Dir · Multi-File · ZIP Tree"]
        VEND["bruker (FnMODE/NUS/vd/vc/diff) · varian (2D)<br/>jeol · pipe (1D/2D) · sparky (2D) · spinsolve · jcamp · nmrml"]
        EXP["svg.rs · report.rs · export.rs<br/>1D/2D Vector SVG · HTML5/MD/JSON Report · CSV/JDX"]
    end

    subgraph DSP["nmr-dsp (Pure-Rust Kernels)"]
        COND["digital_filter · apodization · advanced_filters · fft"]
        REC["hilbert · quadrature2d · lp · nus · solvent_suppression"]
        SPEC["phase · baseline · peaks · deconv · multiplet · qnmr"]
        ANL["solvents · screen · compare · contour · relaxation · wavelet · cadzow"]
    end

    subgraph WF["nmr-workflow (Shared DAG Engine & Presets)"]
        DAG["nodes.rs (32 nodes, 6 PinKinds) · presets.rs (6 presets)<br/>engine/ (Arc memoization) · analysis.rs (.nmrflow.json)"]
    end

    subgraph FRONT["Applications (Native & Wasm32)"]
        CLI["nmr-read-cli<br/>17 subcommands (process · run · deconvolve · multiplets · qnmr · dynamics · svg · report)"]
        GUI["nmr-read-gui (egui + egui-snarl)<br/>TopSpin Cmd Palette · 1D Studio · 2D Explorer · Dynamics"]
    end

    IO --> CORE
    DSP --> CORE
    WF --> CORE
    WF --> IO
    WF --> DSP
    CLI --> WF
    GUI --> WF
```

| Crate | 主要职责 · Primary Responsibility | 核心纯 Rust 依赖 · Pure-Rust Dependencies |
| :--- | :--- | :--- |
| [`crates/nmr-core`](../crates/nmr-core) | 复数/超复数信号容器（`Signal1D`/`Signal2D`/`HyperComplex4Quad`/`Pseudo2DAxis`）、化学位移定标、Fulmer/Gottlieb 溶剂与杂质库、反卷积/多重峰/qNMR/动力学模型及质控指标 | `num-complex`, `serde` |
| [`crates/nmr-io`](../crates/nmr-io) | `VirtualTree` 虚拟目录树、9 大厂商波谱格式解析（含 Bruker `FnMODE`/`nuslist`/`vdlist`/`vclist`/`difflist` 与 Varian 2D）、NMRPipe/Sparky 2D 写出、1D/2D 出版级矢量 SVG 与离线 HTML5/MD/JSON 报告 | `quick-xml`, `base64`, `zip` (`zlib-rs`), `thiserror` |
| [`crates/nmr-dsp`](../crates/nmr-dsp) | 2D 正交超复数处理、Hilbert 变换、Burg/SVD/TLS 线性预测、NUS IST、溶剂抑制、Traficante/airPLS/Bernstein、GSD+Voigt 反卷积、Hoye 多重峰树、qNMR、化合物筛查、Marching Squares 等高线、T1/T2/DOSY 拟合、SWT 与无矩阵 Cadzow | `rustfft`, `faer` (`default-features = false`) |
| [`crates/nmr-workflow`](../crates/nmr-workflow) | 桌面、浏览器与 CLI 共享的类型安全 DAG 求值引擎（32 类节点、6 类端口、`Arc` 增量缓存、6 套内置预设与 `.nmrflow.json` 持久化） | `nmr-core`, `nmr-io`, `nmr-dsp`, `serde_json` |
| [`crates/nmr-read-cli`](../crates/nmr-read-cli) | 17 个命令行子命令：`inspect`、`process`、`run`、`convert`、`integrate`、`quantify`、`analyze2d`、`deconvolve`、`multiplets`、`qnmr`、`reference`、`screen`、`compare`、`dynamics`、`export-svg`、`report`、`benchmark` | `clap`, `nmr-workflow` |
| [`crates/nmr-read-gui`](../crates/nmr-read-gui) | 商业级桌面/Wasm 工作台：全局 TopSpin 命令面板（`Ctrl+K`/`/`）、节点图画布、五模式 `1D Studio`、双极性等高线与联动投影 `2D Explorer` 及 `Dynamics` 动力学工作台 | `eframe`, `egui_plot`, `egui-snarl`, `rfd`, `nmr-workflow` |

---

## 2. 九大波谱格式底层规范 · Multi-Vendor Wire Specifications

所有目录与压缩包文件均先收敛到平台无关的 [`VirtualTree`](../crates/nmr-io/src/virtual_fs.rs)（在浏览器 Wasm 中由拖拽/文件选择器字节流直接填充，在桌面端则直接遍历目录），随后按以下字节规范解码：

| 格式 · Format | 源码实现 · Source | 二进制/文本布局 · Wire Layout | 关键定标与解码特性 · Key Decoding Rules |
| :--- | :--- | :--- | :--- |
| **Bruker TopSpin** | [`bruker.rs`](../crates/nmr-io/src/bruker.rs) | `acqus`/`acqu2s`/`procs`/`proc2s` + `fid`/`ser`/`1r`+`1i`/`2rr` + `nuslist`/`vdlist`/`vclist`/`difflist` | 解析 `BYTORDP`、`DTYPA`、`NC_proc` 幂缩放 $`2^{\mathrm{NC\_proc}}`$、`SOLVENT` 归一、`FnMODE`/`MC2`/`F1COEF` 正交模式、`FnTYPE==2` 非均匀采样表（0/1 起始自动识别）、伪二维延时/循环/扩散梯度列表（`G/cm`/`T/m`/`%` 与梯度形状因子）及 `GRPDLY` / 75 组 `DSPFVS`/`DECIM` 固件延迟表 |
| **JCAMP-DX** | [`jcamp.rs`](../crates/nmr-io/src/jcamp.rs) | ASCII `##KEY=VAL` 头 + `##XYDATA=` + `NTUPLES`/`PAGE` | 完整解码 AFFN 与 **ASDF** 压缩格式：`SQZ`（`@`, `A–I`, `a–i`）、`DIF`（`%`, `J–R`, `j–r`）及 `DUP`（`S–Z`, `s`）差分游程编码；支持 Real/Imag 双页复数读取与 AFFN 导出 |
| **Varian / Agilent** | [`varian.rs`](../crates/nmr-io/src/varian.rs) | `procpar` + 大端 `fid`（32B 文件头 + 28B 块头） | 支持多行字符串数组解析；按 `S_32`/`S_FLOAT`/`S_SPEC` 与有限性校验解码 1D/2D；解析 `sw1`/`dfrq`/`dn`/`ni`/`reffrq1`/`tof1`/`dof`/`phase`/`phase2`/`array`（重排分块 `phase,d2` 为交错对）、`f1coef` 与 `solvent` 填充 `indirect_axis` 与正交模式 |
| **JEOL Delta** | [`jeol.rs`](../crates/nmr-io/src/jeol.rs) | `.jdf` 固定头为大端，接受 `JEOL.NMR` 和 `RMN.LOEJ` 标识。端序标志控制参数与样本读取。 | 支持 `f64`/`f32` 的 1D 实数或复数、2D 实数或双分量完整瓦片（32×32 或 small 4×4），提取 `solvent` 并校验样本有限性。超复数、超过 2D 的布局及裁剪轴会返回错误。 |
| **NMRPipe** | [`pipe.rs`](../crates/nmr-io/src/pipe.rs) | 2048 字节 `fdata`（`512 × f32`）头 + 实虚分离或交错载荷 | 通过 `FDMAGIC == 0.0` 与 `FDFLTFORMAT`/`FDFLTORDER ≈ 2.345` 自动识别端序，支持 1D/2D 读写（含 [`write_nmrpipe_2d`](../crates/nmr-io/src/pipe.rs) 写出小端 2048B `fdata` + 2D 平面） |
| **Magritek Spinsolve** | [`spinsolve.rs`](../crates/nmr-io/src/spinsolve.rs) | `acqu.par` + `nmr_fid.dx` 或 32B 小端头的 `.1d` 二进制 | `.1d` 前 1/3 浮点为横轴（秒或 ppm），后 2/3 为交错 `[Re, Im]` 复数采样；若存在 `nmr_fid.dx` 则转交 JCAMP-DX 解析器并融合参数 |
| **Sparky UCSF** | [`sparky.rs`](../crates/nmr-io/src/sparky.rs) | 180B 大端全局头 + `naxis × 128B` 轴头 + 分块 `f32` 矩阵 | 识别 `UCSF NMR` 魔数，支持 2D 分块瓦片双向读写（含 [`write_sparky_2d`](../crates/nmr-io/src/sparky.rs) 与样本有限性校验） |
| **nmrML** | [`nmrml.rs`](../crates/nmr-io/src/nmrml.rs) | 一维 `<fidData>` / `<spectrumDataArray>`，Base64 载荷可直接存储或经 zlib 压缩 | 标准小端 `Float32` / `Float64` / `Integer32` / `Integer64` 实数和 `Complex64` / `Complex128` 交错复数。兼容旧版 `class java.lang.Integer` FID 的大端交错 `i32` 实虚部。 |
| **出版级导出与容器** | [`svg.rs`](../crates/nmr-io/src/svg.rs) · [`report.rs`](../crates/nmr-io/src/report.rs) · [`export.rs`](../crates/nmr-io/src/export.rs) | 1D/2D 矢量 SVG、离线 HTML5/Markdown/JSON 分析报告、CSV/TSV 及 `.zip` 归档 | 毫米级 `viewBox`、`Light`/`Dark` 主题、最小-最大降采样、防碰撞峰标、积分 S 曲线、多重峰括号、双极性 2D 等高线与联动投影；单文件离线 HTML5 支持 `@media print` 与剪贴板复制；`zlib-rs` 内存解压目录树 |

---

## 3. 类型安全节点图求值引擎 · Typed DAG Node-Graph Engine

共享工作流库 [`crates/nmr-workflow`](../crates/nmr-workflow) 为桌面端、Wasm32 浏览器和 CLI 提供统一、编译期类型检查的 DAG 处理引擎（共 **32 类节点**，**6 套内置预设**，向后兼容 v0.2 `.nmrflow.json`）：

1. **六类强类型端口（`PinKind`）**：
   - **`Signal1D` (`1D`)**：1D 时域 FID 或频域复数谱（含 `AxisMeta`、溶剂元数据与可选基线数组）。
   - **`Signal2D` (`2D`)**：二维正交矩阵或伪二维动力学阵列（含 `indirect_axis`、`quadrature_mode`、`nus_schedule`、`pseudo_2d`）。
   - **`PeakList` (`PK`)**：抛物线亚离散点插值峰表（ppm/Hz、FWHM、MAD 信噪比）。
   - **`Deconvolution` (`DC`)**：GSD + 洛伦兹/高斯/伪 Voigt 反卷积结果（分量参数、重构曲线、残差与 $`R^2`$）。
   - **`Multiplets` (`MP`)**：Hoye $`J`$-裂分树多重峰归属与 ACS/RSC/Angewandte/Nature 期刊文本报告。
   - **`Dynamics` (`DY`)**：伪二维 $`T_1`$ / $`T_2`$ / DOSY 非线性衰减拟合曲线与参数误差表。
2. **增量 `Arc` 缓存求值与视口轨迹缓存**：
   - 显式 `visited` + `visiting` DFS 拓扑排序，遇环报告 `"Cycle detected in node graph"` 且不崩溃；节点级确定性哈希键复用 `Arc<NodeOutput>`，仅重算受参数或上游变更影响的分支。
   - 前端 `nmr-read-gui` 维护视口 `TraceCache` 与按等高线层级合批的多段线缓冲（`O(levels)` 绘制调用），保证桌面与 Wasm32 下 60 FPS 交互与即时响应 TopSpin 命令面板（`Ctrl+K` / `/`）。
   - **32 类节点分组**：
     - **数据源（5）**：`Synthetic1D`、`Synthetic2DCosy`、`SyntheticPseudo2D`、`LoadedDataset1D`、`LoadedDataset2D`
     - **调理、重建与傅里叶（11）**：`RemoveDigitalFilter`、`DcOffset`、`Apodization`（含 `Traficante`/`TraficanteSnr`）、`ZeroFill`（含 `target_len`）、`LinearPrediction`、`NusReconstruct`、`SolventSuppress`、`Fft1D`、`Ifft1D`、`HilbertTransform`、`Fft2D`（含全正交模式与 4 象限相位）
     - **去噪、校正与比较（8）**：`WaveletDenoise`、`CadzowDenoise`、`SavitzkyGolay`、`PhaseCorrect`、`BaselineCorrect`（含 `arPLS`/`airPLS`/`Bernstein`）、`Reference1D`、`AutoReference1D`、`CompareSpectra`
     - **解析与可视化（8）**：`PeakPick`、`Deconvolve1D`、`MultipletAnalyze`、`DynamicsFit`、`CompareMetrics`、`Slice2D`、`SpectrumPlot1D`、`HeatmapPlot2D`（`Heatmap`/`Contour`/`Hybrid` + 联动投影）

---

## 4. 无内存爆炸与纯 Rust 算法复杂度汇总 · Algorithmic Complexity Profile

| 内核 · Kernel | 源码位置 · Source | 朴素实现复杂度 · Naive Cost | `NMR-READ` 实现与复杂度 · Implementation |
| :--- | :--- | :--- | :--- |
| **Cadzow Hankel SVD** | [`cadzow.rs`](../crates/nmr-dsp/src/cadzow.rs) | $`O(N^3)`$ 时间 / $`O(N^2)`$ 内存 | 缓冲复用 `FftHankelOperator`（预分配 `buf`/`scratch`）+ Golub–Kahan–Lanczos + `faer` 缩减 SVD + 单 IFFT 反对角平均：单轮 $`O(mN \log N + m^2N + m^3)`$ 时间、$`O(mN)`$ 内存 |
| **arPLS / airPLS 基线** | [`baseline.rs`](../crates/nmr-dsp/src/baseline.rs) · [`advanced_filters.rs`](../crates/nmr-dsp/src/advanced_filters.rs) | $`O(N^3)`$ 稠密求逆 / $`O(N^2)`$ 内存 | 共享带宽 2 五对角对称正定 Cholesky $`\mathbf{L}\mathbf{D}\mathbf{L}^\top`$ 分解：**$`O(N)`$** 时间 / **$`O(N)`$** 内存 |
| **离散 Hilbert 变换** | [`hilbert.rs`](../crates/nmr-dsp/src/hilbert.rs) | $`O(N^2)`$ 时域奇异卷积 | 2× 补零因果频域掩码 + 逆 FFT：**$`O(N \log N)`$**（1D）与 **$`O(N_1 N_2 \log(N_1 N_2))`$**（2D 4 象限） |
| **2D 正交超复数 FFT** | [`quadrature2d.rs`](../crates/nmr-dsp/src/quadrature2d.rs) | 每次调相重算 2D FFT | 8 系数线性组合 + 4 象限 (`RR/RI/IR/II`) FFT **$`O(N_1 N_2 \log(N_1 N_2))`$**；交互式 F2/F1 相位旋转无需重算 FFT：**$`O(N_1 N_2)`$** |
| **线性预测 (Burg/SVD/TLS)** | [`lp.rs`](../crates/nmr-dsp/src/lp.rs) | $`O(N^3)`$ 全矩阵分解 | 复数 Burg 递推 **$`O(N p)`$**；SVD/TLS 截断 Hankel 分解 **$`O(N p^2)`$**；伴随矩阵特征值单位圆极点反射 **$`O(p^3)`$** |
| **NUS IST-S / 虚拟回波** | [`nus.rs`](../crates/nmr-dsp/src/nus.rs) | 稠密压缩感知二次规划 | 按列复用 FFT 规划的迭代软阈值（`IST-S`/`IST-D`/`VirtualEcho`）：单列 **$`O(K_{\mathrm{iter}} M \log M)`$**，$`O(M)`$ 内存 |
| **溶剂抑制 (MIB / HLSVD)** | [`solvent_suppression.rs`](../crates/nmr-dsp/src/solvent_suppression.rs) | $`O(N^3)`$ 满长 SVD | Marion–Ikura–Bax 解调滑窗 **$`O(w N)`$**；Whittaker 缺口插值 **$`O(N)`$**；截断 Hankel 状态空间 HLSVD **$`O(L_H^2 r)`$** |
| **GSD + 伪 Voigt LM 反卷积** | [`deconv.rs`](../crates/nmr-dsp/src/deconv.rs) | 全局非线性网格搜索 | Savitzky–Golay 一/二阶导数初筛 + `faer` 阻尼 Levenberg–Marquardt：单轮 **$`O(N P^2 + P^3)`$**（$`P`$ 为局部拟合峰参数数） |
| **2D Marching Squares 等高线** | [`contour.rs`](../crates/nmr-dsp/src/contour.rs) | 逐段散乱绘制 $`O(N_1 N_2)`$ draw calls | 渐近判别消歧 + 端点拓扑缝合，按层级合批为 `NaN` 分隔多段线：**$`O(L \cdot N_1 N_2)`$** 计算、$`O(L)`$ 渲染调用 |
| **T1 / T2 / DOSY 动力学拟合** | [`relaxation.rs`](../crates/nmr-dsp/src/relaxation.rs) | 外部 C/Fortran `MINPACK` | 纯 Rust `faer` 阻尼 LM + 解析雅可比与 1σ 协方差估计：**$`O(I \cdot M_{\mathrm{pts}})`$**；HR-DOSY 二维投影 **$`O(N_{\mathrm{f2}} N_{\log D})`$** |
| **1D à trous 小波** | [`wavelet.rs`](../crates/nmr-dsp/src/wavelet.rs) | 边界卷积伪影 + 下采样偏移失真 | $`2N`$ 对称镜像延拓 + 孔洞扩张滤波器 + 对偶陪集平均逆变换：**$`O(L \cdot J \cdot N)`$** |
| **Savitzky–Golay 滤波/求导** | [`apodization.rs`](../crates/nmr-dsp/src/apodization.rs) · [`advanced_filters.rs`](../crates/nmr-dsp/src/advanced_filters.rs) | 逐点多项式最小二乘拟合 $`O(N \cdot m^2)`$ | 预求解一次法方程 $`(\mathbf{A}^\top\mathbf{A})\mathbf{s} = d!\,\mathbf{e}_d`$（`faer` QR）后卷积：**$`O(m N)`$** |
| **ACME 自动相位** | [`phase.rs`](../crates/nmr-dsp/src/phase.rs) | 纯全局细网格 $`O(K_0 K_1 N)`$ | 粗网格搜索 $`(\Delta\phi_0=15^\circ, \Delta\phi_1=30^\circ)`$ + 四级坐标精修（$`8^\circ \to 0.25^\circ`$） |

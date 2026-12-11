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
    subgraph CORE["nmr-core (Data & Metrics)"]
        SIG["signal.rs<br/>Signal1D · Signal2D · AxisMeta"]
        PK["peaks.rs<br/>Peak · IntegralRegion · PeakList"]
        MET["metrics.rs<br/>MAD sigma · SNR · RMSE · 1D SSIM"]
    end

    subgraph IO["nmr-io (9 Formats + VirtualTree)"]
        VFS["virtual_fs.rs<br/>Dir · Multi-File · ZIP Tree"]
        VEND["bruker · varian · jeol · pipe<br/>spinsolve · sparky · jcamp · nmrml"]
        EXP["export.rs<br/>CSV · JCAMP-DX · NMRPipe 1D"]
    end

    subgraph DSP["nmr-dsp (Pure-Rust Kernels)"]
        COND["digital_filter · apodization · fft"]
        SPEC["phase · baseline (arPLS LDL^T) · peaks"]
        DEN["wavelet (SWT) · cadzow (FFT-Hankel) · multiscan"]
    end

    subgraph FRONT["Applications (Native & Wasm32)"]
        CLI["nmr-read-cli<br/>inspect · process · convert · benchmark"]
        GUI["nmr-read-gui (egui + egui-snarl)<br/>Desktop App & Browser WebAssembly"]
    end

    IO --> CORE
    DSP --> CORE
    CLI --> CORE
    CLI --> IO
    CLI --> DSP
    GUI --> CORE
    GUI --> IO
    GUI --> DSP
```

| Crate | 主要职责 · Primary Responsibility | 核心纯 Rust 依赖 · Pure-Rust Dependencies |
| :--- | :--- | :--- |
| [`crates/nmr-core`](../crates/nmr-core) | 复数信号容器（`Signal1D`/`Signal2D`/`SignalSet`）、化学位移定标 `AxisMeta`、寻峰数据结构与质控指标 | `num-complex`, `serde` |
| [`crates/nmr-io`](../crates/nmr-io) | 统一内存/目录树抽象 `VirtualTree`、9 大厂商与标准波谱格式解码与导出 | `quick-xml`, `base64`, `zip` (`zlib-rs`), `thiserror` |
| [`crates/nmr-dsp`](../crates/nmr-dsp) | Bloch/Pascal 合成谱、Bruker `GRPDLY` 移除、切趾、Savitzky–Golay、FFT、ACME 相位、arPLS、`SWT`、Cadzow SVD | `rustfft`, `faer` (`default-features = false`) |
| [`crates/nmr-read-cli`](../crates/nmr-read-cli) | 命令行工作流：`inspect`、`process`、`convert`、`benchmark` | `clap` |
| [`crates/nmr-read-gui`](../crates/nmr-read-gui) | 节点图工作台（`egui` / `eframe` / `egui_plot` / `egui-snarl`），支持 `.nmrflow.json` 序列化与浏览器拖拽加载 | `eframe`, `egui_plot`, `egui-snarl`, `rfd` |

---

## 2. 九大波谱格式底层规范 · Multi-Vendor Wire Specifications

所有目录与压缩包文件均先收敛到平台无关的 [`VirtualTree`](../crates/nmr-io/src/virtual_fs.rs)（在浏览器 Wasm 中由拖拽/文件选择器字节流直接填充，在桌面端则直接遍历目录），随后按以下字节规范解码：

| 格式 · Format | 源码实现 · Source | 二进制/文本布局 · Wire Layout | 关键定标与解码特性 · Key Decoding Rules |
| :--- | :--- | :--- | :--- |
| **Bruker TopSpin** | [`bruker.rs`](../crates/nmr-io/src/bruker.rs) | `acqus`/`acqu2s`/`procs`/`proc2s` + `fid`/`ser`/`pdata/1/1r`+`1i` | 解析 `BYTORDP`（0=LE, 1=BE）、`DTYPA`（0=`i32`, 1=`f32`, 2=`f64`）、`NC_proc` 幂缩放 $`2^{\mathrm{NC\_proc}}`$；优先读取 `GRPDLY`，缺失时查 75 组 `DSPFVS`/`DECIM` 固件延迟表 |
| **JCAMP-DX** | [`jcamp.rs`](../crates/nmr-io/src/jcamp.rs) | ASCII `##KEY=VAL` 头 + `##XYDATA=` + `NTUPLES`/`PAGE` | 完整解码 AFFN 与 **ASDF** 压缩格式：`SQZ`（`@`, `A–I`, `a–i`）、`DIF`（`%`, `J–R`, `j–r`）及 `DUP`（`S–Z`, `s`）差分游程编码；支持 Real/Imag 双页复数读取与 AFFN 导出 |
| **Varian / Agilent** | [`varian.rs`](../crates/nmr-io/src/varian.rs) | `procpar` + 大端 `fid`（32B 文件头 + 28B 块头） | 解析 `S_32` (`0x04`)、`S_FLOAT` (`0x08`)、`S_SPEC` (`0x02`) 状态位，按 `nblocks × ntraces` 重建 1D FID 或 2D 矩阵，依据 `sw`, `sfrq`, `tof`, `reffrq` 定标 |
| **JEOL Delta** | [`jeol.rs`](../crates/nmr-io/src/jeol.rs) | `.jdf` 固定头为大端，接受 `JEOL.NMR` 和 `RMN.LOEJ` 标识。端序标志控制参数与样本读取。 | 支持 `f64`/`f32` 的 1D 实数或复数、2D 实数或双分量完整瓦片。2D 普通格式使用 32×32 瓦片，small 2D 使用 4×4。超复数、超过 2D 的布局，以及裁剪的 2D 或频域轴会返回错误。 |
| **NMRPipe** | [`pipe.rs`](../crates/nmr-io/src/pipe.rs) | 2048 字节 `fdata`（`512 × f32`）头 + 实虚分离或交错载荷 | 通过 `FDMAGIC == 0.0` 与 `FDFLTFORMAT`/`FDFLTORDER ≈ 2.345` 自动识别端序，支持 1D/2D 读取与 `.ft1`/`.fid` 导出 |
| **Magritek Spinsolve** | [`spinsolve.rs`](../crates/nmr-io/src/spinsolve.rs) | `acqu.par` + `nmr_fid.dx` 或 32B 小端头的 `.1d` 二进制 | `.1d` 前 1/3 浮点为横轴（秒或 ppm），后 2/3 为交错 `[Re, Im]` 复数采样；若存在 `nmr_fid.dx` 则转交 JCAMP-DX 解析器并融合参数 |
| **Sparky UCSF** | [`sparky.rs`](../crates/nmr-io/src/sparky.rs) | 180B 大端全局头 + `naxis × 128B` 轴头 + 分块 `f32` 矩阵 | 识别 `UCSF NMR` 魔数，按 `bsize` 分块瓦片步长重组二维光谱矩阵 |
| **nmrML** | [`nmrml.rs`](../crates/nmr-io/src/nmrml.rs) | 一维 `<fidData>` / `<spectrumDataArray>`，Base64 载荷可直接存储或经 zlib 压缩 | 标准小端 `Float32` / `Float64` / `Integer32` / `Integer64` 实数和 `Complex64` / `Complex128` 交错复数。兼容旧版 `class java.lang.Integer` FID 的大端交错 `i32` 实虚部。 |
| **CSV / TSV / ZIP** | [`export.rs`](../crates/nmr-io/src/export.rs) | 表格式（`ppm,real,imag` / `time_s,real,imag` / 峰表）及完整实验目录 `.zip` 归档 | 表头识别频域与时域，支持 `baseline` 列。使用 `zip` + `zlib-rs` 在内存中展开目录树。 |

---

## 3. 类型安全节点图求值引擎 · Typed DAG Node-Graph Engine

[`crates/nmr-read-gui/src/nodes.rs`](../crates/nmr-read-gui/src/nodes.rs) 与 [`engine.rs`](../crates/nmr-read-gui/src/engine.rs) 构成编译期类型检查的交互式处理管线（共 20 类节点）：

1. **三色类型端口（`PinKind`）**：
   - 青蓝色 **`Signal1D`**：承载 1D 时域 FID 或频域复数谱（含 `AxisMeta` 与可选 `baseline` 叠加数组）。
   - 紫色 **`Signal2D`**：承载二维矩阵（间接维 F1 × 直接维 F2，行优先存储）。
   - 琥珀色 **`PeakList`**：承载寻峰坐标、亚离散点抛物线插值 ppm/Hz、FWHM 线宽与 MAD 信噪比。
2. **无递归溢出拓扑求值（`evaluate_graph`）**：
   - 使用显式 `visited` + `visiting` 集合做 DFS 拓扑排序，若用户误连成环则向 `EvalResults.errors` 报告 `"Cycle detected in node graph"` 而绝不崩溃。
   - 每个节点执行均通过 `now_ms()`（桌面端 `std::time::SystemTime`、浏览器端 `web_sys::Performance::now()`）毫秒级计时并回传 UI 节点卡片。
   - **20 类节点清单**：
     - **数据源（4）**：`Synthetic1D`、`Synthetic2DCosy`、`LoadedDataset1D`、`LoadedDataset2D`
     - **调理与傅里叶变换（6）**：`RemoveDigitalFilter`、`DcOffset`、`Apodization`、`ZeroFill`、`Fft1D`、`Ifft1D`
     - **去噪与频域校正（6）**：`WaveletDenoise`、`CadzowDenoise`、`SavitzkyGolay`、`PhaseCorrect`、`BaselineCorrect`、`Fft2D`
     - **分析与可视化（4）**：`PeakPick`、`CompareMetrics`、`SpectrumPlot1D`、`HeatmapPlot2D`

---

## 4. 无内存爆炸与纯 Rust 算法复杂度汇总 · Algorithmic Complexity Profile

| 内核 · Kernel | 源码位置 · Source | 朴素实现复杂度 · Naive Cost | `NMR-READ` 实现与复杂度 · Implementation |
| :--- | :--- | :--- | :--- |
| **Cadzow Hankel SVD** | [`cadzow.rs`](../crates/nmr-dsp/src/cadzow.rs) | $`O(N^3)`$ 时间 / $`O(N^2)`$ 内存 | `FftHankelOperator` + Golub–Kahan–Lanczos + `faer` 缩减 SVD + 单 IFFT 反对角平均：单次迭代时间 $`O(mN \log N + m^2N + m^3)`$，内存 $`O(mN)`$，其中 $`m`$ 为 Lanczos 步数 |
| **arPLS 基线求解** | [`baseline.rs`](../crates/nmr-dsp/src/baseline.rs) | $`O(N^3)`$ 稠密矩阵求逆 / $`O(N^2)`$ 内存 | 带宽 2 五对角对称正定 Cholesky $`\mathbf{L}\mathbf{D}\mathbf{L}^\top`$ 分解：**$`O(N)`$** 时间 / **$`O(N)`$** 内存 |
| **1D à trous 小波** | [`wavelet.rs`](../crates/nmr-dsp/src/wavelet.rs) | 边界卷积伪影 + 下采样偏移失真 | $`2N`$ 对称镜像延拓 + 孔洞扩张滤波器 + 对偶陪集平均逆变换：**$`O(L \cdot J \cdot N)`$** |
| **Savitzky–Golay FIR** | [`apodization.rs`](../crates/nmr-dsp/src/apodization.rs) | 逐点多项式最小二乘拟合 $`O(N \cdot m^2)`$ | 预求解一次法方程 $`(\mathbf{A}^\top\mathbf{A})\mathbf{s} = \mathbf{e}_0`$（`faer` QR）后卷积：**$`O(m N)`$** |
| **ACME 自动相位** | [`phase.rs`](../crates/nmr-dsp/src/phase.rs) | 纯全局细网格 $`O(K_0 K_1 N)`$ | 粗网格搜索 $`(\Delta\phi_0=15^\circ, \Delta\phi_1=30^\circ)`$ + 四级坐标精修（$`8^\circ \to 0.25^\circ`$） |

<img src="docs/assets/logo.svg" width="64" height="64" alt="NMR-READ 标志">

# NMR-READ

[English](README.md) · **简体中文** · [下载 v0.2.0](https://github.com/FelixJiashengFu/NMR-READ/releases/tag/v0.2.0) · [打开网页工作台](https://felixjiashengfu.github.io/NMR-READ/) · [数学与物理推导](docs/MATH_AND_PHYSICS.zh-CN.md) · [架构说明](docs/ARCHITECTURE.md)

NMR-READ 是用 Rust 编写的一维、二维核磁共振工作台。可以在桌面和浏览器中读谱、积分、查看交叉峰，搭建可复用的处理流程，也能用命令行批量比较多个样本。

[![一维积分工作台，展示乙醇三组峰的局部放大图、峰间距及相对积分](docs/assets/integrals.png)](docs/assets/integrals.png)

**从 500 MHz 乙醇示例开始。** [打开网页版](https://felixjiashengfu.github.io/NMR-READ/)或[下载单文件离线 HTML](https://github.com/FelixJiashengFu/NMR-READ/releases/download/v0.2.0/NMR-READ-v0.2.0-offline.html)。把 CH₃ 的积分定为 3，比较 CH₂、OH 的相对面积，再切换到 **2D Explorer**，点选 COSY 交叉峰。[命令行实操与预期结果](docs/ANALYSIS.md)

[快速开始](#快速开始) · [典型工作流](#典型工作流) · [支持的格式](#支持的格式) · [去噪基准](#去噪基准) · [数学与架构](#数学与架构) · [验证](#验证)

## 快速开始

### 下载桌面工作台和命令行工具

选择平台并解压。桌面工作台和命令行工具都在同一个文件夹中，文件夹名与去掉扩展名后的压缩包名一致。

| 平台 | 架构 | 下载 |
| --- | --- | --- |
| **Windows** | `x86_64` | [`NMR-READ-v0.2.0-windows-x86_64.zip`](https://github.com/FelixJiashengFu/NMR-READ/releases/download/v0.2.0/NMR-READ-v0.2.0-windows-x86_64.zip) |
| **macOS** | Apple 芯片 `aarch64` | [`NMR-READ-v0.2.0-macos-aarch64.tar.gz`](https://github.com/FelixJiashengFu/NMR-READ/releases/download/v0.2.0/NMR-READ-v0.2.0-macos-aarch64.tar.gz) |
| **macOS** | Intel `x86_64` | [`NMR-READ-v0.2.0-macos-x86_64.tar.gz`](https://github.com/FelixJiashengFu/NMR-READ/releases/download/v0.2.0/NMR-READ-v0.2.0-macos-x86_64.tar.gz) |
| **Linux** | `x86_64` | [`NMR-READ-v0.2.0-linux-x86_64.tar.gz`](https://github.com/FelixJiashengFu/NMR-READ/releases/download/v0.2.0/NMR-READ-v0.2.0-linux-x86_64.tar.gz) |

- 在 **Windows** 上双击 `nmr-read-gui.exe`，或在解压目录的 PowerShell 中运行 `.\nmr-read.exe --help`。桌面工作台需要支持 OpenGL 的显卡驱动。
- 在 **macOS** 上用访达打开 `NMR-READ.app`，或在解压目录的终端中运行 `./nmr-read --help`。
- 在 **Linux** 上进入解压目录，运行 `./nmr-read-gui` 或 `./nmr-read --help`。发行包在 Ubuntu 24.04 上构建，桌面工作台需要支持 OpenGL 的图形会话。在最小化的 Ubuntu X11 桌面上，用 `sudo apt install libxkbcommon-x11-0` 安装键盘运行库。

macOS 应用采用临时签名（ad hoc），未使用 Developer ID 签名，也未经 Apple 公证。Windows 可执行文件没有 Authenticode 签名。

### 校验下载文件

计算压缩包的 SHA-256，并与校验清单中同名文件一行的值比对。按需替换示例里的文件名。[`SHA256SUMS.txt`](https://github.com/FelixJiashengFu/NMR-READ/releases/download/v0.2.0/SHA256SUMS.txt)

| 平台 | 命令 |
| --- | --- |
| Windows（PowerShell） | `Get-FileHash -Algorithm SHA256 NMR-READ-v0.2.0-windows-x86_64.zip` |
| macOS | `shasum -a 256 NMR-READ-v0.2.0-macos-aarch64.tar.gz` |
| Linux | `sha256sum NMR-READ-v0.2.0-linux-x86_64.tar.gz` |

### 在浏览器中试用

试用内置预设，或把谱图文件和 ZIP 实验包拖进画布。数据处理在浏览器中完成。[打开网页工作台](https://felixjiashengfu.github.io/NMR-READ/)

### 从源码运行

安装 [Rust 工具链](https://rustup.rs/)，然后启动桌面工作台。

```bash
git clone https://github.com/FelixJiashengFu/NMR-READ.git
cd NMR-READ
cargo run --locked --release -p nmr-read-gui
```

Ubuntu 的原生 CI 构建会预先安装 `libgtk-3-dev`、`libxkbcommon-dev` 和 `libwayland-dev`。[CI 工作流](.github/workflows/ci.yml)

## 从 FID 到谱图

[![NMR-READ 工作台实拍，展示乙醇节点图、含噪谱、Cadzow 去噪谱和寻峰标记](docs/assets/studio-preview.png)](docs/assets/studio-preview.png)

在 **Presets** 中选择乙醇去噪对比预设，从同一条合成 ¹H 乙醇 FID 分出 FFT、小波和 Cadzow 处理支路。下方绘图区展示含噪谱、Cadzow 去噪谱和寻峰标记。[命令行基准](#去噪基准)另用固定种子的合成数据，与已知无噪参考谱比较。

## 典型工作流

### 从积分到交叉峰

| 目标 | 工作台操作 |
| --- | --- |
| 多区间积分 | 在 **1D Integrals** 里按节点编号选谱。点击实部谱线的两个边界或用 **Auto regions** 自动选区。可在表中修改名称和范围，点 **Ref** 选参考区并设定数值。**Local baseline** 扣除端点连线形成的局部基线。 |
| 检查峰型 | 看局部放大图或按 **Zoom**。峰型和平均线间距是供复核的提示。缺少观测频率时请通过 **Set MHz** 填入实际值。用 **Spectrum + axis CSV** 导出可在重读时保留谱轴。 |
| 寻找交叉峰 | 在 **2D Explorer** 选择实部正峰、负峰、正负峰或模值，调节阈值后点选热图或候选表。两轴可比时，**Mask** 可排除对角线附近的峰心。显示阈值仅影响图像。 |
| 查看切片 | 切换 F2 行、F1 列或投影。点 **Analyze trace** 新建关联节点，直接进入一维实部积分。可导出 CSV 或 NMRPipe。复数切片在模值预览下仍保留原始实部与虚部。 |
| 恢复分析 | **File → Save Workflow** 保存节点图、所选输出、积分区间、归一化和二维设置。原始文件另存，恢复时一起打开。旧版工作流仍可读取。 |

[![二维 COSY 候选峰、化学位移和选中位置的 F2 行切片](docs/assets/explorer.png)](docs/assets/explorer.png)

### 打开内置预设

工作台界面使用英文，以下为 **Presets** 中的实际名称。

| 预设 | 可以观察什么 |
| --- | --- |
| **Ethanol integration · 3:2:1** | 启动时加载的高分辨率合成乙醇一维谱及合成 COSY 二维谱。 |
| **1H Ethanol: Noisy vs Wavelet vs Cadzow** | 分别切换绘图节点的可见性，对比 CH₃ 三重峰和 CH₂ 四重峰在两种去噪结果中的变化。 |
| **1H Ethylbenzene: Apod + Auto-Phase + arPLS Baseline** | 沿节点图查看切趾、FFT、自动相位校正和基线校正。 |
| **2D COSY FFT & Heatmap** | 在 F1/F2 热图中查看对角峰和成对的交叉峰。 |

### 处理自己的谱图

1. 将支持的文件或 ZIP 拖入画布，或选择 **File → Open File / ZIP / Workflow…**。桌面端可用 **File → Open Bruker / Varian / Spinsolve Folder…** 打开解压的实验目录。
2. 导入后会打开对应的分析页。时域数据自动生成可编辑的 FFT 预览。一维数据带群延迟时先校正数字滤波。**Workflow** 中保留原始节点，可以接入相位和基线校正，再回到 **1D Integrals** 选择相应输出。**Reference 1D** 可把实测峰移到目标 ppm。
3. 把 **Peak Picking** 接到已在频域的一维谱。通过 **File** 将当前 1D 谱导出为 CSV、JCAMP-DX 或 NMRPipe，也可单独导出 CSV 峰表。
4. 保存 `.nmrflow.json` 可复用节点图。保留原始数据，恢复引用外部数据的工作流时一并重新打开对应数据集。

### 命令行查看、处理与导出

从源码运行时，在仓库根目录执行以下命令。使用下载的发行包时，在解压目录运行，并把 `cargo run --locked --release -p nmr-read-cli --` 换成 `./nmr-read`（Windows 上用 `.\nmr-read.exe`）。将示例中的文件或实验目录换成自己的路径。

```bash
# 查看维度、坐标轴、数据域和采集参数，输出 JSON
cargo run --locked --release -p nmr-read-cli -- inspect path/to/experiment --json

# 处理 Bruker 1D FID，导出实部和虚部谱图及峰表
cargo run --locked --release -p nmr-read-cli -- process path/to/bruker_exp \
  --remove-df --fft --auto-phase --baseline-lambda 1000000 \
  --out-csv spectrum.csv --out-peaks peaks.csv

# 将一维谱转成 JCAMP-DX
cargo run --locked --release -p nmr-read-cli -- convert spectrum.csv --to jdx --output spectrum.jdx

# 对指定谱段的实部积分，单位为强度 × ppm
cargo run --locked --release -p nmr-read-cli -- integrate spectrum.csv --from-ppm 1.0 --to-ppm 1.4
```

`inspect` 省略 `--json` 时输出便于直接阅读的报告。JSON 数据形状在 1D 中为 `[点数]`，在 2D 中为 `[F1 行数, F2 列数]`，数据域和坐标轴按相同顺序排列。报告也包含 1D 数据的质量指标。

处理 FID 时，先加 `--fft`，再请求相位校正、基线校正或 ppm 峰表导出。若要保存时域信号，省略 `--fft` 并使用 `--out-csv`，输出时间单位为秒。

用 `quantify --also` 对多份谱图做同区间积分，用 `analyze2d` 提取交叉峰、切片和投影。[可复现实例](docs/ANALYSIS.md)附预期数值。相对积分仅代表面积比，解释峰型或做归属前请检查相位、基线、重叠和分辨率。

## 支持的格式

| 格式 | 输入 | 支持范围 |
| --- | --- | --- |
| **Bruker TopSpin** | `acqus`、`fid` 或 `ser`、`acqu2s`、`procs` 与 `1r` 及可选的 `1i`，或 `2rr`、`procs`、`proc2s` | 原始 1D、2D 和已处理 1D、二维实部。读取 `2rr` 时打开或压缩相应的处理目录。整个实验目录优先读原始数据。原始和已处理数据分别使用各自的字节序与缩放参数。数字滤波延迟取 `GRPDLY`，缺失时查 75 组 `DSPFVS`/`DECIM`。 |
| **Varian / Agilent** | `procpar` 和 `fid` | 读取大端的 1D 和受支持的 2D 轨迹，样本类型为 `i16`、`i32` 或 `f32`。 |
| **JEOL Delta** | `.jdf` | 支持 1D 实数或复数及部分 2D 实数或双分量瓦片式 `f32`/`f64`。超复数、超过 2D 的布局，以及裁剪的 2D 或频域轴会返回错误。 |
| **NMRPipe** | `.fid`、`.ft1`、`.ft2` | 一维读写。二维支持转置、实数间接维及实数或复数直接维。间接维交错正交数据会返回错误。 |
| **Magritek Spinsolve** | `acqu.par` 与 `data.1d`、`fid.1d`、`spectrum.1d`、`spectrum_processed.1d` 或 `nmr_fid.dx` | 支持相应小端 1D 二进制布局及 JCAMP-DX 导入。 |
| **Sparky UCSF** | `.ucsf` | 读取大端分块存储的 2D 谱。 |
| **JCAMP-DX** | `.dx`、`.jdx` | 导入 AFFN、ASDF（`SQZ`、`DIF`、`DUP`）和 `NTUPLES`/`PAGE` 复数数据，导出一维 AFFN。 |
| **nmrML** | `.nmrML` | 支持可选 zlib 压缩的 1D Base64 数据，以及 `Float32`、`Float64`、`Integer32`、`Integer64`、`Complex64`、`Complex128` 和旧版 Java 整数 FID。 |
| **表格与容器** | `.csv`、`.tsv`、`.zip`、`.nmrflow.json` | 导入 1D CSV/TSV，导出 CSV 谱图和峰表，读取 ZIP 实验目录，保存节点图。 |

导入 CSV 或 TSV 时，以 `ppm` 或 `time_s` 作为第一列表头。升序 ppm 会与信号及 `baseline` 基线列一起反转。省略表头时，降序坐标按 ppm 读取，升序坐标按秒读取。[字节布局及解码细节](docs/ARCHITECTURE.md#2-九大波谱格式底层规范--multi-vendor-wire-specifications)

### 实测数据核对

本地使用独立解码结果核对以下固定版本的上游文件及其 CLI 导出。CI 另行运行生成的测试数据和合成基准。

| 实验数据 | 核对结果 | 上游文件 |
| --- | --- | --- |
| IPB 啤酒花，Varian 与 nmrML 配对文件 | 两种格式的 32,768 个 FID 采样点逐点核对，实部和虚部均一致。 | [Varian FID](https://github.com/nmrML/nmrML/tree/99b854e7dc61ca85fcae16a068691dde160fa012/examples/IPB_HopExample/FIDs/FAM013_AHTM.PROTON_04.fid) · [nmrML](https://github.com/nmrML/nmrML/blob/99b854e7dc61ca85fcae16a068691dde160fa012/examples/IPB_HopExample/nmrMLs.v2/FAM013_AHTM.PROTON_04.fid.nmrML) |
| JEOL 芦丁 | 应用 Delta 虚部符号约定后，32,768 个复数 FID 采样点与二进制载荷一致。 | [JDF 文件](https://github.com/cheminfo/jeol-data-test/blob/a1e6e83a08351bbbc6c392788de6f62c67c315ba/data/Rutin_3080ug200uL_DMSOd6_qHNMR_400MHz_Jeol.jdf) |
| Spinsolve lyogel | 8,192 个复数 FID 采样点与 200 µs 采样间隔均与参考数据一致。 | [实验目录](https://github.com/rserial/spinsolveproc/tree/d623cde9ac8fc675027b9f07b0fb4a84caac2800/examples/data/230213-131158%20Proton%20%28lyogel%29) |

## 去噪基准

命令行生成 500 MHz、谱宽 10 ppm 的合成 ¹H FID，加入种子为 42、`σ = 0.25` 的复高斯噪声。基准将含噪 FFT、4 层软阈值 Sym4 变换及秩 16、迭代两轮的 Cadzow 结果与对应无噪参考谱比较。

| 合成 FID | 处理方法 | MAD 信噪比估计（dB） | 对无噪谱 RMSE | 1D SSIM |
| --- | --- | ---: | ---: | ---: |
| 乙醇，2048 点 | 含噪 FFT | 39.56 | 0.2495 | 0.8794 |
|  | Sym4 SWT | 73.28 | 0.1376 | 0.9718 |
|  | Cadzow | 102.90 | **0.0473** | **0.9956** |
| 乙醇，1024 点 | 含噪 FFT | 42.11 | 0.2532 | 0.9355 |
|  | Sym4 SWT | 75.06 | 0.1690 | 0.9820 |
|  | Cadzow | 99.63 | **0.0654** | **0.9957** |
| 乙苯，2048 点 | 含噪 FFT | 45.06 | 0.2495 | 0.9635 |
|  | Sym4 SWT | 78.78 | 0.1656 | 0.9906 |
|  | Cadzow | 109.60 | **0.0480** | **0.9993** |

MAD 信噪比估计用峰值除以由相邻谱点差分估算的噪声量。即使重构与参考谱仍有误差，平滑也可能大幅抬高该估计值。以 2048 点乙醇为例，相对于无噪参考谱，PSNR 从 **39.73 升至 54.16 dB**，RMSE 从 **0.2495 降至 0.0473**。这些数值来自有已知参考答案的合成示例。

```bash
cargo run --locked --release -p nmr-read-cli -- benchmark --preset ethanol --points 2048 --noise 0.25
```

<details>
<summary>查看多重峰叠图、Hankel 奇异值及不同噪声强度的结果</summary>

![基于 Python 参考实现生成的乙醇合成谱、多重峰叠图、Hankel 奇异值和噪声扫描](docs/figures/fig1_denoising_ethanol.png)

曲线依据 Python 参考实现与 Rust 源码中的参数绘制。CI 将乙醇含噪谱和 Cadzow 去噪谱的数值与编译后的 Rust CLI 对照。[绘图脚本](scripts/generate_visuals.py) · [验证脚本](scripts/verify_math.py) · [图解概览](docs/assets/hero-showcase.zh.svg)

</details>

## 数学与架构

| 环节 | 实现方法 |
| --- | --- |
| **信号与定标** | 旋转坐标系 Bloch 衰减、弱耦合多重峰的 Pascal 权重、Bruker 群延迟校正，以及间距为 `SW/N` 的 FFT 频率格点。 |
| **傅里叶处理** | 首点加权以实现梯形求积、补零、酉归一化 1D/2D FFT，以及一维逆 FFT。 |
| **谱图校正** | 指数匹配滤波、Lorentz 到 Gauss 切趾、ACME 熵相位校正、用带状 Whittaker 求解器实现 arPLS 基线估计。 |
| **去噪与测量** | 五种平稳小波、基于 FFT Hankel 乘积的无矩阵 Cadzow，以及峰位插值、FWHM、RMSE、PSNR 和 SSIM。 |

<details>
<summary>查看工作区架构和科学图解</summary>

![Rust 工作区架构和无矩阵 Cadzow 流程图](docs/assets/architecture-pipeline.zh.svg)

[物理图解](docs/assets/nmr-physics-panels.zh.svg) · [群延迟、匹配滤波、相位及基线](docs/figures/fig2_conditioning_phase_baseline.png) · [小波、COSY 与多扫描增益](docs/figures/fig3_wavelet_and_2d_cosy.png)

</details>

桌面和浏览器共用的工作流图连接 1D 信号、2D 信号和峰表端口。内核、绘图和表格导出使用同一套频率坐标定标。图引擎按依赖顺序处理信号，并在相关节点报告循环和无效输入。[完整推导](docs/MATH_AND_PHYSICS.zh-CN.md) · [信号类型](crates/nmr-core) · [格式读写](crates/nmr-io) · [DSP](crates/nmr-dsp) · [CLI](crates/nmr-read-cli) · [工作台](crates/nmr-read-gui)

## 验证

CI 在 macOS、Linux 和 Windows 上运行原生工作区测试，也会编译 Wasm 界面并检查文档公式和链接。[Python 参考套件](scripts/verify_math.py)包含 24 项数值检查，传入 `--cli` 时还要求与指定的可执行文件对照数值。[CI 运行记录](https://github.com/FelixJiashengFu/NMR-READ/actions/workflows/ci.yml)

```bash
cargo test --locked --workspace
rustup target add wasm32-unknown-unknown
cargo check --locked -p nmr-read-gui --target wasm32-unknown-unknown --bin nmr-read-gui

# 需要 NumPy、SciPy 和 Matplotlib
cargo build --locked --release -p nmr-read-cli
python scripts/verify_math.py --cli target/release/nmr-read
python scripts/generate_visuals.py --svgs-only

npm --prefix scripts ci
node scripts/check_math.mjs README.md README.zh-CN.md docs/MATH_AND_PHYSICS.md \
  docs/MATH_AND_PHYSICS.zh-CN.md docs/ARCHITECTURE.md
```

在 Windows 上，将 `target/release/nmr-read.exe` 传给 `--cli`。省略 `--cli` 时，脚本会检查 Python 参考实现并提示已跳过与编译后 CLI 的比较。

## 引用与许可

```bibtex
@software{fu2026nmrread,
  title  = {NMR-READ: Pure-Rust Multi-Vendor NMR Reader, Node-Graph Processor, and Denoising Studio},
  author = {Fu, Jiasheng},
  url    = {https://github.com/FelixJiashengFu/NMR-READ},
  year   = {2026}
}
```

采用 [MIT](LICENSE-MIT) 或 [Apache-2.0](LICENSE-APACHE) 双许可。项目受 `nmrglue`、`cheminfo/nmr-parser`、`loom`、`NMRTools.jl`、`SpectroChemPy`、`spinsolveproc`、`nmrML` 和 `0ffz/node-nmr` 启发。

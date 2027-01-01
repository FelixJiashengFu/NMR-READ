<img src="docs/assets/logo.svg" width="64" height="64" alt="NMR-READ 标志">

# NMR-READ

[English](README.md) · **简体中文** · [下载 v0.3.0](https://github.com/FelixJiashengFu/NMR-READ/releases/tag/v0.3.0) · [打开网页工作台](https://felixjiashengfu.github.io/NMR-READ/) · [数学与物理推导](docs/MATH_AND_PHYSICS.zh-CN.md) · [架构说明](docs/ARCHITECTURE.md)

<a href="https://github.com/FelixJiashengFu/NMR-READ#start-of-content" title="打开仓库后，点击右上角的 Star"><img src=".github/star-zh.svg" width="182" height="36" alt="在 GitHub 点星 · NMR-READ"></a>

NMR-READ 是一款用 Rust 编写的核磁共振数据工作台。桌面端和浏览器可查看一维谱、二维相关谱及伪二维实验。命令行可重放同一份处理图，批量计算积分、内标定量和弛豫参数。

[![内标定量示例，包含三个积分窗、纯度、浓度和边界敏感度](docs/assets/qnmr.png)](docs/assets/qnmr.png)

**试算已知配比。** 在[网页工作台](https://felixjiashengfu.github.io/NMR-READ/)或[单文件离线版](https://github.com/FelixJiashengFu/NMR-READ/releases/download/v0.3.0/NMR-READ-v0.3.0-offline.html)中，打开 **Presets → qNMR · synthetic mixture**。目标值为 98% 和 140 mM。勾选 **Local baseline**，看扣除基线如何影响两个待测峰的面积。[复算步骤和适用范围](docs/VALIDATION.md)

[快速开始](#快速开始) · [典型工作流](#典型工作流) · [支持的格式](#支持的格式) · [去噪基准](#去噪基准) · [数学与架构](#数学与架构) · [验证](#验证)

## 快速开始

### 下载桌面工作台和命令行工具

选择平台并解压。桌面工作台和命令行工具都在同一个文件夹中，文件夹名与去掉扩展名后的压缩包名一致。

| 平台 | 架构 | 下载 |
| --- | --- | --- |
| **Windows** | `x86_64` | [`NMR-READ-v0.3.0-windows-x86_64.zip`](https://github.com/FelixJiashengFu/NMR-READ/releases/download/v0.3.0/NMR-READ-v0.3.0-windows-x86_64.zip) |
| **macOS** | Apple 芯片 `aarch64` | [`NMR-READ-v0.3.0-macos-aarch64.tar.gz`](https://github.com/FelixJiashengFu/NMR-READ/releases/download/v0.3.0/NMR-READ-v0.3.0-macos-aarch64.tar.gz) |
| **macOS** | Intel `x86_64` | [`NMR-READ-v0.3.0-macos-x86_64.tar.gz`](https://github.com/FelixJiashengFu/NMR-READ/releases/download/v0.3.0/NMR-READ-v0.3.0-macos-x86_64.tar.gz) |
| **Linux** | `x86_64` | [`NMR-READ-v0.3.0-linux-x86_64.tar.gz`](https://github.com/FelixJiashengFu/NMR-READ/releases/download/v0.3.0/NMR-READ-v0.3.0-linux-x86_64.tar.gz) |

- 在 **Windows** 上双击 `nmr-read-gui.exe`，或在解压目录的 PowerShell 中运行 `.\nmr-read.exe --help`。桌面工作台需要支持 OpenGL 的显卡驱动。
- 在 **macOS** 上用访达打开 `NMR-READ.app`，或在解压目录的终端中运行 `./nmr-read --help`。
- 在 **Linux** 上进入解压目录，运行 `./nmr-read-gui` 或 `./nmr-read --help`。发行包在 Ubuntu 24.04 上构建，桌面工作台需要支持 OpenGL 的图形会话。在最小化的 Ubuntu X11 桌面上，用 `sudo apt install libxkbcommon-x11-0` 安装键盘运行库。

macOS 应用采用临时签名（ad hoc），未使用 Developer ID 签名，也未经 Apple 公证。Windows 可执行文件没有 Authenticode 签名。

### 校验下载文件

计算压缩包的 SHA-256，并与校验清单中同名文件一行的值比对。按需替换示例里的文件名。[`SHA256SUMS.txt`](https://github.com/FelixJiashengFu/NMR-READ/releases/download/v0.3.0/SHA256SUMS.txt)

| 平台 | 命令 |
| --- | --- |
| Windows（PowerShell） | `Get-FileHash -Algorithm SHA256 NMR-READ-v0.3.0-windows-x86_64.zip` |
| macOS | `shasum -a 256 NMR-READ-v0.3.0-macos-aarch64.tar.gz` |
| Linux | `sha256sum NMR-READ-v0.3.0-linux-x86_64.tar.gz` |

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
| TopSpin 命令快捷驱动 | 在任意页面按 `Ctrl+K` 或 `/`（或点顶栏 **⌘ Command**），以非破坏性节点图方式执行 `efp`、`ft`、`ht`、`apk`、`abs`、`airpls`、`lb <Hz>`、`si 32k`、`sref <solvent>`、`lp`、`solv`、`pp`、`int`、`gsd`、`mult`/`acs`、`xfb`、`t1`/`t2`/`dosy`、`svg`、`report`。 |
| 调相、Hilbert 与自动定标 | 在 **1D Studio → Phase & Ref** 点击设枢轴 ppm、拖动或滑动实时调 PH0/PH1，对纯实部 `1r`/CSV/JCAMP 一键执行 **Hilbert（`ht`）**，并用基于 `SOLVENT` 自动匹配的 **溶剂智能定标（`sref`）** 校准化学位移。 |
| 积分与内标定量 | 在 **1D Studio → Integrals** 选择峰区。切换至 **qNMR**，输入内标和样品参数，查看分区结果、估计不确定度和边界敏感性。用 **Save Workflow** 保存方法。 |
| 反卷积与一键复制期刊文本 | 在 **1D Studio → Multiplets & GSD** 运行 GSD + 洛伦兹/高斯/伪 Voigt 分峰（展示单峰、拟合总谱、联动残差与 $`R^2`$），并自动构建 Hoye $`J`$-裂分括号，一键复制 **ACS / RSC / Angewandte / Nature** 规范文本。 |
| 多谱对比与化合物筛查 | 在 **1D Studio → Compare** 支持重叠、垂直堆叠与斜瀑布视图、四种归一化及 `A − B` 差谱与 Pearson/余弦相似度；在 **Screen** 按溶剂库筛查残留溶剂、常见杂质与试剂并在画布标注。 |
| 二维等高线、投影与体积积分 | 在 **2D Explorer** 切换 **Contour / Heatmap / Hybrid** 双极性 Marching Squares 等高线（支持 `*2`/`/2` 快捷缩放），联动显示**顶部 F2 与左侧 F1 投影**，提取盒式/椭圆交叉峰体积、行列切片并导出 **2D SVG**。 |
| T₁ / T₂ / DOSY 动力学拟合 | 在 **Dynamics** 加载 Bruker `vdlist`/`vclist`/`difflist` 伪二维数据（或点 **Load Demo: T1 / T2 / DOSY**）拟合弛豫与 Stejskal–Tanner 扩散曲线（含 $`1\sigma`$ 误差），并生成 **2D HR-DOSY** 伪谱等高线。 |
| 出版级图件与分析报告 | 通过 **File** 菜单或工具栏导出 1D/2D **出版级矢量 SVG**（`Light`/`Dark`、毫米级画布）与自包含离线/可打印 **HTML5 / Markdown / JSON** 分析报告，或保存 `.nmrflow.json` 工作流。 |

[![二维 COSY 候选峰、化学位移和选中位置的 F2 行切片](docs/assets/explorer.png)](docs/assets/explorer.png)

### 打开内置预设

工作台界面使用英文，以下为 **Presets** 中的实际名称。

| 预设 | 可以观察什么 |
| --- | --- |
| **qNMR · synthetic mixture** | 由合成 FID 计算内标与两段待测峰的面积，检查多区间定量。[下载工作流](docs/examples/qnmr.nmrflow.json) |
| **Ethanol integration · 3:2:1** | 启动时加载的高分辨率合成乙醇一维谱及合成 COSY 二维谱。 |
| **1H Ethanol: Noisy vs Wavelet vs Cadzow** | 分别切换绘图节点的可见性，对比 CH₃ 三重峰和 CH₂ 四重峰在两种去噪结果中的变化。 |
| **1H Ethylbenzene: Apod + Auto-Phase + arPLS Baseline** | 沿节点图查看切趾、FFT、自动相位校正和基线校正。 |
| **2D COSY FFT & Heatmap** | 在 F1/F2 热图中查看对角峰和成对的交叉峰。 |
| **Phase-Sensitive 2D States-TPPI & Contours** | 体验超复数 States-TPPI 正交解码与双极性 Marching Squares 等高线。 |
| **Pseudo-2D T1 / DOSY Dynamics** | 在合成伪二维阵列上运行非线性弛豫与扩散自动拟合。 |

[![乙醇合成谱的积分区间和多重峰](docs/assets/integrals.png)](docs/assets/integrals.png)

### 处理自己的谱图

1. 将支持的文件或 ZIP 拖入画布，或选择 **File → Open File / ZIP / Workflow…**。桌面端可用 **File → Open Bruker / Varian / Spinsolve Folder…** 打开解压的实验目录。
2. 导入后会打开对应的分析页。时域数据自动生成可编辑的 FFT 预览。一维数据带群延迟时先校正数字滤波。**Workflow** 中保留原始节点，可以接入相位和基线校正，再回到 **1D Studio → Integrals** 选择相应输出。**Reference 1D** 可把实测峰移到目标 ppm。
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

# 用已保存的工作台流程批量处理多份样品
cargo run --locked --release -p nmr-read-cli -- run workflow.nmrflow.json samples/*.fid \
  --out-dir out/ --format axis-csv --json

# GSD + 伪 Voigt 反卷积、Hoye 多重峰期刊报告、qNMR、溶剂自动定标与化合物筛查
cargo run --locked --release -p nmr-read-cli -- deconvolve spectrum.csv --shape pseudo-voigt --out-svg deconv.svg --json
cargo run --locked --release -p nmr-read-cli -- multiplets spectrum.csv --style acs --solvent cdcl3 --json
cargo run --locked --release -p nmr-read-cli -- qnmr spectrum.csv --std-from 6.20 --std-to 6.00 --std-mw 116.07 --std-mass 10.0 --std-purity 99.8 --std-h 2 --analyte-region 3.80:3.55 --analyte-mw 46.07 --analyte-mass 12.5 --analyte-h 2 --json
cargo run --locked --release -p nmr-read-cli -- reference spectrum.csv --solvent cdcl3 --screen-impurities --output referenced.csv
cargo run --locked --release -p nmr-read-cli -- screen spectrum.csv --solvent cdcl3 --json
cargo run --locked --release -p nmr-read-cli -- compare sample_a.csv sample_b.csv --norm area --diff-out diff.csv --json

# 伪二维 T1 / T2 / DOSY 拟合、出版级矢量 SVG 与离线自包含 HTML/MD/JSON 报告
cargo run --locked --release -p nmr-read-cli -- dynamics --synthetic dosy --model dosy-mono --out-dosy-svg dosy.svg --json
cargo run --locked --release -p nmr-read-cli -- export-svg spectrum.csv -o fig.svg --theme light --peaks --integrals --multiplets
cargo run --locked --release -p nmr-read-cli -- report spectrum.csv --format html -o report.html --solvent cdcl3 --style acs --include-deconv --include-screen
```

`inspect` 省略 `--json` 时输出便于直接阅读的报告。JSON 数据形状在 1D 中为 `[点数]`，在 2D 中为 `[F1 行数, F2 列数]`，数据域和坐标轴按相同顺序排列。报告也包含 1D 数据的质量指标。

处理 FID 时，先加 `--fft`，再请求相位校正、基线校正或 ppm 峰表导出。若要保存时域信号，省略 `--fft` 并使用 `--out-csv`，输出时间单位为秒。

用 `quantify --also` 对多份谱图做同区间积分，用 `analyze2d` 提取交叉峰、切片和投影。[可复现实例](docs/ANALYSIS.md)附预期数值。相对积分仅代表面积比，解释峰型或做归属前请检查相位、基线、重叠和分辨率。

## 支持的格式

| 格式 | 输入 | 支持范围 |
| --- | --- | --- |
| **Bruker TopSpin** | `acqus`、`fid` 或 `ser`、`acqu2s`、`procs` 与 `1r`/`1i`、`2rr`/`procs`/`proc2s`，以及 `nuslist`、`vdlist`、`vclist`、`difflist` | 原始 1D/2D/伪二维、已处理 1D 与分块/伪二维 `2rr`；解析 `SOLVENT`、`FnMODE`/`MC2`/`F1COEF` 超复数正交、`FnTYPE==2` 非均匀采样表、弛豫/扩散列表，以及 `GRPDLY` / 75 组 `DSPFVS`/`DECIM` 数字滤波延迟。 |
| **Varian / Agilent** | `procpar` 和 `fid` | 大端 1D 与 2D（`i16`/`i32`/`f32`），支持多行 `procpar`、`indirect_axis`（`sw1`/`dfrq`/`ni`/`reffrq1`）、`phase`/`phase2`/`array` 超复数交错重排、`f1coef` 与 `solvent`。 |
| **JEOL Delta** | `.jdf` | 1D 实数/复数与受支持的 2D 瓦片式 `f32`/`f64`，提取 `solvent` 并校验样本有限性。超复数、超 2D 及裁剪轴会返回错误。 |
| **NMRPipe** | `.fid`、`.ft1`、`.ft2` | 一维与二维双向读写（`write_nmrpipe_2d`，小端 2048B `fdata`）。 |
| **Magritek Spinsolve** | `acqu.par` 与 `data.1d`、`fid.1d`、`spectrum.1d`、`spectrum_processed.1d` 或 `nmr_fid.dx` | 支持相应小端 1D 二进制布局及 JCAMP-DX 导入。 |
| **Sparky UCSF** | `.ucsf` | 分块读写二维频域实部。含时域维度的矩阵须先完成变换。 |
| **JCAMP-DX** | `.dx`、`.jdx` | 导入 AFFN、ASDF（`SQZ`、`DIF`、`DUP`）和 `NTUPLES`/`PAGE` 复数数据，导出一维 AFFN。 |
| **nmrML** | `.nmrML` | 支持可选 zlib 压缩的 1D Base64 数据，以及 `Float32`、`Float64`、`Integer32`、`Integer64`、`Complex64`、`Complex128` 和旧版 Java 整数 FID。 |
| **表格、矢量与报告** | `.csv`、`.tsv`、`.svg`、`.html`、`.md`、`.zip`、`.nmrflow.json` | 1D CSV/TSV 读写、1D/2D 出版级矢量 SVG、离线 HTML5/Markdown/JSON 报告、ZIP 实验包（含 `nuslist`/`vdlist`/`vclist`/`difflist`）与 v0.2/v0.3 工作流文件。 |

导入 CSV 或 TSV 时，以 `ppm` 或 `time_s` 作为第一列表头。升序 ppm 会与信号及 `baseline` 基线列一起反转。省略表头时，降序坐标按 ppm 读取，升序坐标按秒读取。[字节布局及解码细节](docs/ARCHITECTURE.md#2-九大波谱格式底层规范--multi-vendor-wire-specifications)

只有 ppm 列的 CSV 可以积分。要计算 Hz 单位的线宽或耦合常数，请在 **Integrals** 设置观测频率，或向 `deconvolve`、`multiplets` 传入 `--sf-mhz`。用 **Spectrum + axis CSV** 保留频率和坐标。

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
| **信号与定标** | 旋转坐标系 Bloch 衰减、弱耦合 Pascal 权重、Bruker 群延迟校正、Fulmer/Gottlieb 溶剂与杂质库及溶剂智能定标（`sref`）。 |
| **傅里叶、正交与重建** | 首点半权酉 1D/2D FFT、8 系数超复数二维正交（`States`/`States-TPPI`/`Echo-Antiecho`/`TPPI`/`QSEQ`）与四象限调相、Hilbert 变换（`ht`）、Burg/SVD/TLS/镜像 LP 及 NUS `IST-S`/`IST-D`/虚拟回波。 |
| **谱图调理与抑制** | 指数匹配滤波、GM、TopSpin `SSB` 正弦铃、Traficante（`TRAF`/`TRAFS`）、ACME 自动调相、Marion–Ikura–Bax / Whittaker / HLSVD 溶剂抑制，以及 $`O(N)`$ 五对角 arPLS / airPLS / Bernstein 基线。 |
| **解析、动力学与去噪** | GSD + 伪 Voigt LM 反卷积、Hoye $`J`$-树多重峰与 ACS/RSC/Angewandte/Nature 格式化、qNMR 纯度与 RSS 误差、Marching Squares 二维等高线与体积积分、T₁/T₂/DOSY 拟合、五种 SWT 小波与无矩阵 Cadzow SVD。 |

<details>
<summary>查看工作区架构和科学图解</summary>

![Rust 工作区架构和无矩阵 Cadzow 流程图](docs/assets/architecture-pipeline.zh.svg)

[物理图解](docs/assets/nmr-physics-panels.zh.svg) · [群延迟、匹配滤波、相位及基线](docs/figures/fig2_conditioning_phase_baseline.png) · [小波、COSY 与多扫描增益](docs/figures/fig3_wavelet_and_2d_cosy.png)

</details>

共享的 [`nmr-workflow`](crates/nmr-workflow) 引擎连接 32 类节点与 6 类强类型端口（`Signal1D`、`Signal2D`、`PeakList`、`Deconvolution`、`Multiplets`、`Dynamics`），支持 `Arc` 增量缓存与环路检测。[完整推导](docs/MATH_AND_PHYSICS.zh-CN.md) · [信号类型](crates/nmr-core) · [格式读写](crates/nmr-io) · [DSP](crates/nmr-dsp) · [工作流](crates/nmr-workflow) · [CLI](crates/nmr-read-cli) · [工作台](crates/nmr-read-gui)

## 验证

CI 在 macOS、Linux 和 Windows 上运行原生工作区测试，也会编译 Wasm 界面并检查文档公式和链接。[Python 参考套件](scripts/verify_math.py)包含 30 项数值检查，传入 `--cli` 时还要求与指定的可执行文件对照数值。[CI 运行记录](https://github.com/FelixJiashengFu/NMR-READ/actions/workflows/ci.yml)

```bash
cargo test --locked --workspace
rustup target add wasm32-unknown-unknown
cargo check --locked -p nmr-read-gui --target wasm32-unknown-unknown --bin nmr-read-gui

# 需要 NumPy、SciPy 和 Matplotlib
cargo build --locked --release -p nmr-read-cli
python scripts/verify_math.py --cli target/release/nmr-read
# With nmrglue 0.12
python scripts/verify_interop.py --cli target/release/nmr-read
python scripts/generate_visuals.py --svgs-only

npm --prefix scripts ci
node scripts/check_math.mjs README.md README.zh-CN.md docs/MATH_AND_PHYSICS.md \
  docs/MATH_AND_PHYSICS.zh-CN.md docs/ARCHITECTURE.md docs/VALIDATION.md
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

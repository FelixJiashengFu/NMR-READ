<div align="center">

<img src="docs/assets/logo.svg" width="96" alt="NMR-READ logo">

<h1>NMR-READ</h1>

<p><b>Pure-Rust Cross-Platform Multi-Vendor NMR Reader, Node-Graph Processor &amp; Denoising Studio</b><br>
Zero C/Fortran FFI · Desktop + Browser WebAssembly · 9 Vendor Formats · Matrix-Free <i>O</i>(<i>N</i> log <i>N</i>) Cadzow SVD · First-Principles Derivations</p>

<p>
  <a href="https://felixjiashengfu.github.io/NMR-READ/"><img alt="Live Web App Wasm" src="https://img.shields.io/badge/Live%20Web%20App-WebAssembly-0284c7?style=flat-square"></a>
  <img alt="Rust 2024 Zero FFI" src="https://img.shields.io/badge/Rust-2024%20%C2%B7%20Zero%20FFI-0f766e?style=flat-square">
  <a href="#architecture-multi-vendor-io--node-graph-studio"><img alt="NMR Formats 9" src="https://img.shields.io/badge/formats-9%20vendors-7c3aed?style=flat-square"></a>
  <a href="https://github.com/FelixJiashengFu/NMR-READ/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/FelixJiashengFu/NMR-READ/actions/workflows/ci.yml/badge.svg"></a>
  <a href="scripts/verify_math.py"><img alt="Math verified 24 of 24" src="https://img.shields.io/badge/math%20verified-24%20%2F%2024-15803d?style=flat-square"></a>
  <a href="LICENSE-MIT"><img alt="License MIT or Apache-2.0" src="https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-334155?style=flat-square"></a>
</p>

<p><b>English</b> · <a href="README.zh-CN.md">简体中文</a></p>

<p>
  <a href="https://felixjiashengfu.github.io/NMR-READ/">Live Wasm Studio</a> ·
  <a href="#at-a-glance">Overview</a> ·
  <a href="#mathematical--physical-foundations">Math &amp; Physics</a> ·
  <a href="#pure-rust-denoising-benchmarks">Benchmarks</a> ·
  <a href="#architecture-multi-vendor-io--node-graph-studio">Formats &amp; Architecture</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#testing-verification--license">Verification</a>
</p>

<a href="docs/MATH_AND_PHYSICS.md"><img src="docs/assets/hero-showcase.svg" width="880" alt="NMR-READ Showcase: 1H Ethanol 500 MHz denoising comparison (Noisy vs Sym4 SWT vs Cadzow SVD), complex quadrature FID, pure-Rust denoising SNR benchmarks, and verified mathematical invariants"></a>

<p><sub>Every trace, denoising metric, and mathematical invariant in the showcase is computed directly from the live Rust kernels (<a href="crates/nmr-dsp/"><code>crates/nmr-dsp</code></a>) and independently verified by <a href="scripts/verify_math.py"><code>scripts/verify_math.py</code></a> (24/24 checks).</sub></p>

</div>

---

## At a Glance

**`NMR-READ`** is a clean-room, pure-Rust nuclear magnetic resonance workbench spanning multi-vendor binary I/O, a typed 20-node DAG processing studio, a headless CLI (`nmr-read`), and a zero-install WebAssembly web app ([**felixjiashengfu.github.io/NMR-READ**](https://felixjiashengfu.github.io/NMR-READ/)). Inspired by `nmrglue`, `cheminfo/nmr-parser`, `loom`, `NMRTools.jl`, `SpectroChemPy`, `spinsolveproc`, `nmrML`, and `0ffz/node-nmr`, it implements every transform, QMF wavelet filter bank, banded solver, and Hankel SVD directly in safe Rust—with **zero C/Fortran dependencies** (`FFTW3`, `wavelib`, `PROPACK`, or `OpenBLAS`).

<table>
  <tr>
    <td align="center" width="25%"><h3>+63.3 to +64.5 dB</h3><sub>Cadzow Hankel SVD Gain<br><code>39.6 → 102.9 dB</code> (¹H Ethanol)</sub></td>
    <td align="center" width="25%"><h3>0.9956 – 0.9993</h3><sub>Spectral Structural Fidelity<br>1D SSIM vs Noise-Free Truth</sub></td>
    <td align="center" width="25%"><h3>9 NMR Formats</h3><sub>Pure-Rust Binary &amp; XML I/O<br>Folder · Multi-File · <code>.zip</code> Archive</sub></td>
    <td align="center" width="25%"><h3>0 C / Fortran FFI</h3><sub>Single Codebase Compilation<br>Desktop (macOS/Linux/Win) + Wasm32</sub></td>
  </tr>
</table>

> **Deep-Dive Technical Monographs**
> - **Full First-Principles Derivations (10 Chapters)**: [**`docs/MATH_AND_PHYSICS.md`**](docs/MATH_AND_PHYSICS.md) ([简体中文版](docs/MATH_AND_PHYSICS.zh-CN.md)) — complete derivations from rotating-frame Bloch equations and $`AX_n`$ spin Hamiltonians through Bruker group delay, Kramers–Kronig half-dwell quadrature, Cauchy–Schwarz matched filters, ACME entropy phasing, $`O(N)`$ banded `arPLS`, QMF Smith–Barnwell wavelets, and matrix-free $`O(N\log N)`$ Cadzow SVD.
> - **Workspace Architecture & Wire Formats**: [**`docs/ARCHITECTURE.md`**](docs/ARCHITECTURE.md) — crate dependency topology, byte-level vendor wire specs across all 9 formats, and the 20-node DAG evaluation engine.

---

## Mathematical & Physical Foundations

<div align="center">
<img src="docs/assets/nmr-physics-panels.svg" width="900" alt="Three-panel computed NMR physics plots: Kramers-Kronig half-dwell rule, 1H Ethanol Hankel singular value cliff at rank 9, and arPLS 4th-order Whittaker Butterworth transfer function">
</div>

### 1. Rotating-Frame Bloch Equations & $`AX_n`$ Pascal Spin Hamiltonian (`nmr-core`, `synthetic.rs`)

In a static field $`B_0`$, nuclear shielding $`\sigma`$ shifts the Larmor frequency to $`\Omega = 2\pi\nu_{\mathrm{SF}}(\delta - \delta_{\mathrm{carrier}})`$, evolving transverse magnetization $`M_+(t) = M_x + i M_y`$ via $`dM_+/dt = (i\Omega - 1/T_2^*)M_+`$. Weakly coupling spin $`A`$ to $`n`$ equivalent neighbors via secular Hamiltonian $`\hat{H} = -\Omega_A\hat{I}_{Az} - \Omega_X\sum_j \hat{I}_{Xj,z} + 2\pi J\,\hat{I}_{Az}\sum_j \hat{I}_{Xj,z}`$ splits resonance $`A`$ into $`n+1`$ lines with exact binomial degeneracies:

```math
\Delta\nu_r = \left(r - \frac{n}{2}\right)J,
\qquad
w_r = \frac{1}{2^n}\binom{n}{r},
\qquad
r = 0,\dots,n.
```

Explicit $`2^{n+1}\times 2^{n+1}`$ spin-Hamiltonian diagonalization in `verify_math.py` (#2) matches `synthetic.rs` to `0.00e+00`, confirming exact Kronecker pole counts of **9** (¹H Ethanol) and **13** (¹H Ethylbenzene).

### 2. Bruker Group-Delay Shift & Half-Dwell First-Point Rule (`digital_filter.rs`, `fft.rs`)

Bruker oversampled FIR decimation (`DSPFVS`/`DECIM` 75-entry firmware table in `bruker.rs`) shifts physical $`t=0`$ forward by a non-integer `GRPDLY` $`\tau_g`$. `remove_digital_filter` cancels this delay to **`2.35e-16`** by multiplying the DFT with signed-frequency ramp $`e^{+i 2\pi k_{\mathrm{signed}}\tau_g / N}`$. Subsequent FFT applies **Otting's half-dwell first-point rule** ($`s[0] \leftarrow \frac{1}{2}s[0]`$), converting the rectangular sum into trapezoidal quadrature:

```math
\begin{aligned}
S_{\mathrm{rect}}(z) &= \frac{1}{1-e^{-z}} = \frac{1}{z} + \frac{1}{2} + \frac{z}{12} - \mathcal{O}(z^3), \\
S_{\mathrm{trap}}(z) &= \frac{1}{2}\coth\!\left(\frac{z}{2}\right) = \frac{1}{z} + \frac{z}{12} - \frac{z^3}{720} + \mathcal{O}(z^5),
\end{aligned}
```

eliminating the $`+\frac{1}{2\sqrt{N}}s[0]`$ DC baseline pedestal (`> 100×` suppression in Rust test #2) and raising quadrature accuracy from $`\mathcal{O}(\Delta t)`$ to $`\mathcal{O}(\Delta t^2)`$ (`2.002` empirical order).

### 3. Ernst Matched-Filter Optimality, ACME Phasing & $`O(N)`$ Banded arPLS (`apodization.rs`, `phase.rs`, `baseline.rs`)

- **Cauchy–Schwarz Matched Filter**: Maximizing peak SNR $`\langle w, s\rangle / (\sigma_0 \lVert w\rVert_2)`$ over $`L^2([0,\infty))`$ proves `WindowType::Exponential` achieves its unique global maximum at $`\mathrm{LB}_{\mathrm{opt}} = (\pi T_2^*)^{-1}`$ (Check #9: saturation `= 1.000000000000000`), while `LorentzToGauss` cancels $`e^{-t/T_2^*}`$ into an exact Gaussian lineshape (`5.55e-17`).
- **ACME Auto-Phasing**: `auto_phase_entropy` minimizes Shannon entropy of normalized first differences $`h_i`$ plus scale-invariant $`L^2`$ negative-lobe energy $`1000\,\sum_{R_i<0} R_i^2 / \sum_i R_i^2`$, collapsing distorted dispersion lobes (`0.298 → 0.00003` in Check #12).
- **arPLS Banded `LDLᵀ` Baseline**: Solves $`(\mathbf{W} + \lambda \mathbf{D}_2^\top\mathbf{D}_2)\mathbf{z} = \mathbf{W}\mathbf{y}`$ in exact $`\mathcal{O}(N)`$ pentadiagonal `LDLᵀ` factorizations (`2.70e-10` vs dense Cholesky, Check #13), realizing a zero-phase 4th-order Butterworth smoother $`H(\omega) = [1 + 16\lambda\sin^4(\omega/2)]^{-1}`$ while collapsing asymmetric logistic weights on peaks to `1e-8`.

<p align="center">
  <img src="docs/figures/fig2_conditioning_phase_baseline.png" width="96%" alt="Figure 2: Bruker group-delay removal, Ernst matched filter optimum, ACME 2D phase landscape, and arPLS baseline estimation">
</p>

### 4. Orthonormal QMF À Trous Wavelets & Matrix-Free $`O(N \log N)`$ Cadzow SVD (`wavelet.rs`, `cadzow.rs`)

- **QMF & À Trous SWT**: All 5 families (`Haar`, `Db2`, `Db4`, `Db6`, `Sym4`) obey Smith–Barnwell power complementarity $`\lvert H_0(\omega)\rvert^2 + \lvert H_1(\omega)\rvert^2 \equiv 2`$ (`4.55e-12`) and $`2N`$-mirror-padded dual-coset perfect reconstruction (`5.21e-12` at prime $`N=137`$), coupled with first-difference MAD noise estimation $`\hat{\sigma} = \operatorname{median}\lvert\Delta y\rvert / (\Phi^{-1}(3/4)\sqrt{2})`$ (`0.24%` relative error under `20.0` spikes).
- **Kronecker Theorem & Matrix-Free Cadzow**: An $`r`$-component FID forms a rank-$`r`$ Vandermonde Hankel matrix $`\mathbf{H} = \mathbf{V}_L \operatorname{diag}(\mathbf{c})\mathbf{V}_K^\top`$ (`6.46e-12` residual; $`\sigma_9/\sigma_{10} = 3.69\times 10^9`$ for ¹H Ethanol). `cadzow.rs` avoids $`\mathcal{O}(N^2)`$ memory via FFT reversed-convolution matvecs `FftHankelOperator` (`1.83e-14`), full-reorthogonalized Golub–Kahan–Lanczos + `faer` SVD (`3.32e-14`), and **single-IFFT anti-diagonal averaging** (`2.84e-14`).

<p align="center">
  <img src="docs/figures/fig3_wavelet_and_2d_cosy.png" width="96%" alt="Figure 3: Sym4 QMF power complementarity, 2D COSY magnitude contours, and coherent multi-scan sqrt(M) SNR law">
</p>

---

## Pure-Rust Denoising Benchmarks

Measured directly with `cargo run --release -p nmr-read-cli -- benchmark` (`seed = 42`, `noise = 0.25` complex i.i.d. Gaussian via deterministic `SplitMix64` Box–Muller):

<p align="center">
  <img src="docs/figures/fig1_denoising_ethanol.png" width="96%" alt="Figure 1: 1H Ethanol denoising comparison, CH2 quartet and CH3 triplet splitting zooms, Hankel singular value cliff, and noise sweep">
</p>

| Preset & Length | Pipeline Stage | SNR (dB) | Noise Gain | RMSE vs Clean | 1D SSIM |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **¹H Ethanol** (`N=2048`) | Unprocessed Noisy FFT | `39.56 dB` | — | `0.2495` | `0.8794` |
| *(9 multiplet poles)* | **Sym4 SWT Wavelet** (`L=4`, Soft) | `73.28 dB` | `+33.72 dB` | `0.1376` | `0.9718` |
| | **Cadzow Hankel SVD** (`r=16`, 2 iter) | **`102.90 dB`** | **`+63.34 dB`** | **`0.0473`** | **`0.9956`** |
| **¹H Ethanol** (`N=1024`) | Unprocessed Noisy FFT | `42.11 dB` | — | `0.2532` | `0.9355` |
| | **Sym4 SWT Wavelet** (`L=4`, Soft) | `75.06 dB` | `+32.95 dB` | `0.1690` | `0.9820` |
| | **Cadzow Hankel SVD** (`r=16`, 2 iter) | **`99.63 dB`** | **`+57.52 dB`** | **`0.0654`** | **`0.9957`** |
| **¹H Ethylbenzene** (`N=2048`) | Unprocessed Noisy FFT | `45.06 dB` | — | `0.2495` | `0.9635` |
| *(13 multiplet poles)* | **Sym4 SWT Wavelet** (`L=4`, Soft) | `78.78 dB` | `+33.72 dB` | `0.1656` | `0.9906` |
| | **Cadzow Hankel SVD** (`r=16`, 2 iter) | **`109.60 dB`** | **`+64.54 dB`** | **`0.0480`** | **`0.9993`** |

---

## Architecture, Multi-Vendor I/O & Node-Graph Studio

<p align="center">
  <img src="docs/assets/architecture-pipeline.svg" width="96%" alt="NMR-READ pure-Rust workspace architecture and matrix-free O(N log N) Cadzow SVD pipeline">
</p>

| Vendor / Standard | Files / Extensions | Pure-Rust Capabilities (`crates/nmr-io`) |
| :--- | :--- | :--- |
| **Bruker TopSpin** | `acqus`, `acqu2s`, `procs`, `fid`, `ser`, `pdata/1/1r`+`1i` | 1D & 2D raw/processed data, `BYTORDP`/`DTYPA`/`NC_proc`, `GRPDLY` & 75-entry `DSPFVS`/`DECIM` table |
| **JCAMP-DX** | `.dx`, `.jdx` | AFFN + compressed **ASDF** (`SQZ` / `DIF` / `DUP`), `NTUPLES`/`PAGE` complex spectra, AFFN exporter |
| **Varian / Agilent** | `procpar` + `fid` | Big-endian 32B file & 28B block headers (`i16`, `i32`, `f32`), 1D & 2D multi-trace decoding |
| **JEOL Delta** | `.jdf` | Auto-detected big/little-endian (`JEOL.NMR` / `RMN.LOEJ`), parameter block, 1D & 2D submatrix reordering |
| **NMRPipe** | `.fid`, `.ft1`, `.ft2` | Auto-endian 2048B `fdata` header, 1D & 2D real/complex arrays, plus 1D `.ft1`/`.fid` exporter |
| **Magritek Spinsolve** | `acqu.par` + `data.1d` / `spectrum.1d` / `nmr_fid.dx` | Benchtop 32B little-endian binary & JCAMP-DX import |
| **Sparky UCSF** | `.ucsf` | Big-endian 180B global + 128B axis headers + tiled 2D matrix |
| **nmrML** | `.nmrML` | Streaming XML (`quick-xml`) + Base64 (`complex128` / `complex64` / `float64`) arrays |
| **CSV / TSV / ZIP** | `.csv`, `.tsv`, `.zip`, `.nmrflow.json` | Tabular spectrum & peak export, in-memory `zip` (`zlib-rs`) experiment directory reader, node-graph workflows |

<details>
<summary>Expand all 20 interactive Node-Graph nodes &amp; 3 built-in presets (<code>crates/nmr-read-gui</code>)</summary>

- **Color-Typed Pins (`PinKind`)**: Cyan `Signal1D` (`0x4fc3f7`), Purple `Signal2D` (`0xab47bc`), Amber `PeakList` (`0xffb74d`); evaluated in cycle-safe topological order with millisecond per-node profiling (`engine.rs`).
- **Sources (4)**: `Synthetic1D`, `Synthetic2DCosy`, `LoadedDataset1D`, `LoadedDataset2D`.
- **Time-Domain & Transform (6)**: `RemoveDigitalFilter`, `DcOffset`, `Apodization` (EM/GM/Sine-Bell/Hanning/Hamming), `ZeroFill`, `Fft1D`, `Ifft1D`.
- **Denoising & Frequency Conditioning (6)**: `WaveletDenoise` (`Haar`/`Db2`/`Db4`/`Db6`/`Sym4` × Hard/Soft/Garrote), `CadzowDenoise`, `SavitzkyGolay`, `PhaseCorrect` (manual or ACME auto-entropy), `BaselineCorrect` (banded arPLS or weighted polynomial), `Fft2D`.
- **Analysis & Visualization (4)**: `PeakPick` (parabolic sub-bin + FWHM), `CompareMetrics` (SNR/RMSE/PSNR/SSIM), `SpectrumPlot1D` (IUPAC high-to-low ppm axis, Re/Im/Mag/Baseline overlays), `HeatmapPlot2D`.
- **Built-in Presets**: `1H Ethanol: Noisy vs Wavelet vs Cadzow`, `1H Ethylbenzene: Apod + Auto-Phase + arPLS Baseline`, `2D COSY FFT & Heatmap`.

</details>

---

## Quick Start

### 1. Zero-Install Browser Studio (WebAssembly)

Launch directly in any modern browser: **[https://felixjiashengfu.github.io/NMR-READ/](https://felixjiashengfu.github.io/NMR-READ/)**

- Switch between the 3 built-in pipelines under **`Presets`**, or drag & drop `.jdx`, `.jdf`, `.ft1`/`.ft2`, `.ucsf`, `.nmrML`, `.csv`, or zipped Bruker/Varian/Spinsolve folders (`.zip`) directly onto the canvas.
- Export active spectra as `.csv`, `.jdx`, `.ft1`, or `peaks.csv`, and save/reload full node graphs via **`.nmrflow.json`**.

### 2. Native Desktop GUI

Requires the [Rust toolchain](https://rustup.rs/) (and `libgtk-3-dev` on Ubuntu/Debian for native file dialogs):

```bash
git clone https://github.com/FelixJiashengFu/NMR-READ.git
cd NMR-READ
cargo run --release -p nmr-read-gui
```

### 3. Command-Line Interface (`nmr-read`)

```bash
# Inspect any NMR file or Bruker/Varian/Spinsolve folder
cargo run --release -p nmr-read-cli -- inspect path/to/experiment

# Full 1D pipeline -> CSV & sub-bin peaks table
cargo run --release -p nmr-read-cli -- process path/to/bruker_exp \
  --remove-df --fft --auto-phase --baseline-lambda 1000000 --cadzow-rank 16 \
  --out-csv spectrum.csv --out-peaks peaks.csv

# Convert between CSV, JCAMP-DX (.jdx), and NMRPipe (.ft1)
cargo run --release -p nmr-read-cli -- convert path/to/experiment --to jdx --output spectrum.jdx

# Reproduce the 1H Ethanol denoising benchmark
cargo run --release -p nmr-read-cli -- benchmark --preset ethanol --points 2048 --noise 0.25
```

---

## Testing, Verification & License

```bash
# 1. All 29 Rust workspace unit & physics-invariant tests
cargo test --workspace

# 2. Verify browser WebAssembly target compiles cleanly
cargo check -p nmr-read-gui --target wasm32-unknown-unknown --bin nmr-read-gui

# 3. Independent 24-check mathematical & physical verification suite
python scripts/verify_math.py

# 4. Verify deterministic SVG asset generation & MathJax syntax across all Markdown docs
python scripts/generate_visuals.py --svgs-only
node scripts/check_math.mjs README.md README.zh-CN.md docs/MATH_AND_PHYSICS.md docs/MATH_AND_PHYSICS.zh-CN.md docs/ARCHITECTURE.md
```

<details>
<summary>Repository Layout</summary>

```text
NMR-READ/
├── crates/
│   ├── nmr-core/       # Complex 1D/2D signal types, AxisMeta calibration, PeakList, MAD/SSIM metrics
│   ├── nmr-io/         # 9-format pure-Rust readers/exporters & in-memory ZIP VirtualTree
│   ├── nmr-dsp/        # Digital filter, apodization, FFT, ACME phase, arPLS LDLᵀ, SWT, Cadzow SVD + 10 invariant tests
│   ├── nmr-read-cli/   # Headless CLI (inspect / process / convert / benchmark)
│   └── nmr-read-gui/   # Desktop + Wasm32 egui-snarl node-graph workbench (20 typed nodes)
├── docs/
│   ├── MATH_AND_PHYSICS.md       # 10-chapter first-principles mathematical & physical monograph (EN)
│   ├── MATH_AND_PHYSICS.zh-CN.md # 10-chapter first-principles mathematical & physical monograph (ZH)
│   ├── ARCHITECTURE.md           # Bilingual crate topology, wire formats & DAG engine specification
│   ├── assets/                   # Deterministic vector logo, hero showcases & physics/architecture SVGs
│   └── figures/                  # 300-DPI publication figures
├── scripts/
│   ├── verify_math.py            # 24 automated first-principles math/physics checks + Rust CLI parity
│   ├── generate_visuals.py       # Rebuilds deterministic SVGs (--svgs-only) and 300-DPI PNG figures
│   └── check_math.mjs            # MathJax formula syntax, width (<= 95ex), table-pipe & link checker
├── Trunk.toml                    # WebAssembly Trunk bundle configuration
└── index.html                    # GitHub Pages Wasm bootstrap
```

</details>

### Citation

```bibtex
@software{fu2026nmrread,
  title  = {NMR-READ: Pure-Rust Multi-Vendor NMR Reader, Node-Graph Processor, and Denoising Studio},
  author = {Fu, Jiasheng},
  url    = {https://github.com/FelixJiashengFu/NMR-READ},
  year   = {2026}
}
```

### License

Dual-licensed under either the [MIT License](LICENSE-MIT) or the [Apache License, Version 2.0](LICENSE-APACHE), at your option.

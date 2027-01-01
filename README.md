<img src="docs/assets/logo.svg" width="64" height="64" alt="NMR-READ logo">

# NMR-READ

**English** · [简体中文](README.zh-CN.md) · [Download v0.3.0](https://github.com/FelixJiashengFu/NMR-READ/releases/tag/v0.3.0) · [Open Web Studio](https://felixjiashengfu.github.io/NMR-READ/) · [Math and physics](docs/MATH_AND_PHYSICS.md) · [Architecture](docs/ARCHITECTURE.md)

<a href="https://github.com/FelixJiashengFu/NMR-READ#start-of-content" title="Open the repository and select Star at the top right"><img src=".github/star.svg" width="192" height="36" alt="Star on GitHub · NMR-READ"></a>

NMR-READ is a Rust workbench for 1D, 2D and pseudo-2D NMR. Open experiments in the desktop app or browser, inspect spectra and replay the same processing graph from the CLI.

[![Synthetic internal-standard assay with three windows, purity, concentration and boundary sensitivity](docs/assets/qnmr.png)](docs/assets/qnmr.png)

**Try a known mixture.** In [Web Studio](https://felixjiashengfu.github.io/NMR-READ/) or the [offline HTML](https://github.com/FelixJiashengFu/NMR-READ/releases/download/v0.3.0/NMR-READ-v0.3.0-offline.html), open **Presets → qNMR · synthetic mixture**. The targets are 98% w/w and 140 mM. Toggle **Local baseline** to see how the two estimates change. [Reproduce the calculation and review its limits](docs/VALIDATION.md)

[Quick start](#quick-start) · [Workflows](#workflows) · [Supported formats](#supported-formats) · [Denoising benchmark](#denoising-benchmark) · [Math and architecture](#math-and-architecture) · [Verification](#verification)

## Quick start

### Download the desktop Studio and CLI

Choose your platform and extract the archive. Each download contains both tools in one folder named after the archive, without the extension.

| Platform | Architecture | Download |
| --- | --- | --- |
| **Windows** | `x86_64` | [`NMR-READ-v0.3.0-windows-x86_64.zip`](https://github.com/FelixJiashengFu/NMR-READ/releases/download/v0.3.0/NMR-READ-v0.3.0-windows-x86_64.zip) |
| **macOS** | Apple Silicon `aarch64` | [`NMR-READ-v0.3.0-macos-aarch64.tar.gz`](https://github.com/FelixJiashengFu/NMR-READ/releases/download/v0.3.0/NMR-READ-v0.3.0-macos-aarch64.tar.gz) |
| **macOS** | Intel `x86_64` | [`NMR-READ-v0.3.0-macos-x86_64.tar.gz`](https://github.com/FelixJiashengFu/NMR-READ/releases/download/v0.3.0/NMR-READ-v0.3.0-macos-x86_64.tar.gz) |
| **Linux** | `x86_64` | [`NMR-READ-v0.3.0-linux-x86_64.tar.gz`](https://github.com/FelixJiashengFu/NMR-READ/releases/download/v0.3.0/NMR-READ-v0.3.0-linux-x86_64.tar.gz) |

- On **Windows**, double-click `nmr-read-gui.exe` or run `.\nmr-read.exe --help` in PowerShell from the extracted folder. The Studio needs an OpenGL-capable graphics driver.
- On **macOS**, open `NMR-READ.app` in Finder or run `./nmr-read --help` in Terminal from the extracted folder.
- On **Linux**, run `./nmr-read-gui` or `./nmr-read --help` from the extracted folder. The Linux package is built on Ubuntu 24.04, and the Studio needs a graphical session with OpenGL support. On a minimal Ubuntu X11 desktop, install the keyboard runtime with `sudo apt install libxkbcommon-x11-0`.

The macOS app is signed ad hoc and ships without Developer ID signing or Apple notarization. The Windows executables have no Authenticode signature.

### Verify an archive

Compute your archive's SHA-256 and compare it with the line for the same filename. Substitute your filename if it differs from the example. [`SHA256SUMS.txt`](https://github.com/FelixJiashengFu/NMR-READ/releases/download/v0.3.0/SHA256SUMS.txt)

| Platform | Command |
| --- | --- |
| Windows (PowerShell) | `Get-FileHash -Algorithm SHA256 NMR-READ-v0.3.0-windows-x86_64.zip` |
| macOS | `shasum -a 256 NMR-READ-v0.3.0-macos-aarch64.tar.gz` |
| Linux | `sha256sum NMR-READ-v0.3.0-linux-x86_64.tar.gz` |

### Try it in the browser

Try the built-in presets or drop files and ZIP experiments onto the canvas. Processing runs in your browser. [Open Web Studio](https://felixjiashengfu.github.io/NMR-READ/)

### Run from source

Install [Rust](https://rustup.rs/), then launch the desktop GUI.

```bash
git clone https://github.com/FelixJiashengFu/NMR-READ.git
cd NMR-READ
cargo run --locked --release -p nmr-read-gui
```

On Ubuntu, the native CI build installs `libgtk-3-dev`, `libxkbcommon-dev`, and `libwayland-dev`. See the [CI workflow](.github/workflows/ci.yml).

## From an FID to a spectrum

[![NMR-READ Studio showing the default ethanol node graph and a spectrum plot with noisy and Cadzow traces and picked peaks](docs/assets/studio-preview.png)](docs/assets/studio-preview.png)

The ethanol denoising preset in **Presets** branches from a synthetic ¹H ethanol FID through FFT, wavelet, and Cadzow processing. The lower panel shows the noisy and Cadzow spectra alongside picked peaks. The [CLI benchmark](#denoising-benchmark) uses a separate seeded synthetic run with a known clean reference.

## Workflows

### Measure and compare

| Goal | In Studio |
| --- | --- |
| Drive via TopSpin commands | Press `Ctrl+K` or `/` (or click **⌘ Command**) from any page to run non-destructive DAG commands (`efp`, `ft`, `ht`, `apk`, `abs`, `airpls`, `lb <Hz>`, `si 32k`, `sref <solvent>`, `lp`, `solv`, `pp`, `int`, `gsd`, `mult`/`acs`, `xfb`, `t1`/`t2`/`dosy`, `svg`, `report`). |
| Phase, Hilbert & auto-reference | In **1D Studio → Phase & Ref**, click to set pivot ppm, adjust live PH0/PH1 sliders or drag-phase, apply 1-click **Hilbert (`ht`)** on real-only `1r`/CSV/JCAMP data, and run **Smart Solvent Auto-Ref (`sref`)** seeded from `SOLVENT`. |
| Integrate and quantify | In **1D Studio → Integrals**, select and label windows. Open **qNMR** to enter standard and sample details, review uncertainty and boundary sensitivity, then save the method with **Save Workflow**. |
| Deconvolve & copy journal text | In **1D Studio → Multiplets & GSD**, run GSD + Lorentzian/Gaussian/Pseudo-Voigt fitting (component + sum + linked residual + $`R^2`$) and Hoye J-coupling tree brackets with 1-click **ACS / RSC / Angewandte / Nature** clipboard copy. |
| Compare & screen compounds | In **1D Studio → Compare**, stack, overlay, or slant-waterfall multiple spectra with `Raw`/`MaxAbs`/`TotalArea`/`NoiseSigma` normalization and `A − B` difference + Pearson/Cosine similarity. In **Screen**, match residual solvents, lab impurities, and compounds with toggleable canvas markers. |
| Explore 2D contours & volumes | In **2D Explorer**, toggle **Contour / Heatmap / Hybrid** dual-polarity Marching Squares contours (`*2` / `/2` scaling), flank the map with linked **top F2 and left F1 projections**, pick refined cross-peaks with box/elliptical volumes, extract F2/F1 slices, and export **2D SVG**. |
| Fit T₁, T₂ & DOSY dynamics | In **Dynamics**, load Bruker `vdlist`/`vclist`/`difflist` pseudo-2D arrays (or click **Load Demo: T1 / T2 / DOSY**) to fit relaxation and Stejskal–Tanner diffusion curves with $`1\sigma`$ errors and render a **2D HR-DOSY** pseudo-spectrum. |
| Export publication figures & reports | From **File** or the Studio toolbar, export 1D/2D **Publication Vector SVG** (`Light`/`Dark`, mm viewBox) and self-contained offline/print **HTML5 / Markdown / JSON** analytical reports, or save reusable `.nmrflow.json` graphs. |

[![COSY peak candidates, ppm coordinates and the selected F2 row in 2D Explorer](docs/assets/explorer.png)](docs/assets/explorer.png)

### Compare the built-in examples

| Preset | What to inspect |
| --- | --- |
| **qNMR · synthetic mixture** | Match the known composition using one standard and two analyte signals. [Workflow file](docs/examples/qnmr.nmrflow.json) |
| **Ethanol integration · 3:2:1** | The starting view combines a high-resolution synthetic spectrum and a synthetic COSY plane. |
| **1H Ethanol: Noisy vs Wavelet vs Cadzow** | Toggle visibility on individual spectrum nodes to compare how denoising affects the CH₃ triplet and CH₂ quartet. |
| **1H Ethylbenzene: Apod + Auto-Phase + arPLS Baseline** | Follow apodization, FFT, automatic phasing, and baseline correction along the graph. |
| **2D COSY FFT & Heatmap** | Inspect the diagonal and symmetric cross-peaks in the F1/F2 heatmap. |
| **Phase-Sensitive 2D States-TPPI & Contours** | Inspect hypercomplex States-TPPI quadrature decoding and dual-polarity Marching Squares contours. |
| **Pseudo-2D T1 / DOSY Dynamics** | Run automated nonlinear relaxation/diffusion fitting on synthetic pseudo-2D arrays. |

[![Ethanol integration windows and multiplets](docs/assets/integrals.png)](docs/assets/integrals.png)

### Process your own spectrum

1. Drag in a supported file or ZIP, or use **File → Open File / ZIP / Workflow…**. On desktop, use **File → Open Bruker / Varian / Spinsolve Folder…** for unpacked experiment directories.
2. Opening a dataset selects its analysis view. Time-domain inputs get an editable FFT preview, with 1D group-delay removal when indicated. **Workflow** keeps the raw source available. Add phase or baseline corrections and select their outputs in **1D Studio → Integrals**. Use **Reference 1D** to shift an observed line to its target ppm.
3. Connect **Peak Picking** to a frequency-domain 1D spectrum. Open **File** to export the active 1D spectrum as CSV, JCAMP-DX, or NMRPipe, or save the peak table as CSV.
4. Save the graph as `.nmrflow.json` to reuse it. Keep the source data alongside it and reopen the datasets when restoring a graph that references them.

### Inspect, process, and export from the CLI

Run these commands from the repository root. With a release download, run them from the extracted folder and replace `cargo run --locked --release -p nmr-read-cli --` with `./nmr-read` or `.\nmr-read.exe` on Windows. Use the paths to your own files or experiment directories.

```bash
# Inspect the dimensions, axes, domains, and acquisition metadata
cargo run --locked --release -p nmr-read-cli -- inspect path/to/experiment --json

# Process a Bruker 1D FID, then export the real/imaginary spectrum and peaks
cargo run --locked --release -p nmr-read-cli -- process path/to/bruker_exp \
  --remove-df --fft --auto-phase --baseline-lambda 1000000 \
  --out-csv spectrum.csv --out-peaks peaks.csv

# Convert a 1D spectrum to JCAMP-DX
cargo run --locked --release -p nmr-read-cli -- convert spectrum.csv --to jdx --output spectrum.jdx

# Run a saved Studio workflow in batch across multiple spectra
cargo run --locked --release -p nmr-read-cli -- run workflow.nmrflow.json samples/*.fid \
  --out-dir out/ --format axis-csv --json

# GSD + Pseudo-Voigt deconvolution, Hoye multiplet report, qNMR, solvent auto-ref & screening
cargo run --locked --release -p nmr-read-cli -- deconvolve spectrum.csv --shape pseudo-voigt --out-svg deconv.svg --json
cargo run --locked --release -p nmr-read-cli -- multiplets spectrum.csv --style acs --solvent cdcl3 --json
cargo run --locked --release -p nmr-read-cli -- qnmr spectrum.csv --std-from 6.20 --std-to 6.00 --std-mw 116.07 --std-mass 10.0 --std-purity 99.8 --std-h 2 --analyte-region 3.80:3.55 --analyte-mw 46.07 --analyte-mass 12.5 --analyte-h 2 --json
cargo run --locked --release -p nmr-read-cli -- reference spectrum.csv --solvent cdcl3 --screen-impurities --output referenced.csv
cargo run --locked --release -p nmr-read-cli -- screen spectrum.csv --solvent cdcl3 --json
cargo run --locked --release -p nmr-read-cli -- compare sample_a.csv sample_b.csv --norm area --diff-out diff.csv --json

# Pseudo-2D T1 / T2 / DOSY fitting, publication SVG, and self-contained HTML/MD/JSON report
cargo run --locked --release -p nmr-read-cli -- dynamics --synthetic dosy --model dosy-mono --out-dosy-svg dosy.svg --json
cargo run --locked --release -p nmr-read-cli -- export-svg spectrum.csv -o fig.svg --theme light --peaks --integrals --multiplets
cargo run --locked --release -p nmr-read-cli -- report spectrum.csv --format html -o report.html --solvent cdcl3 --style acs --include-deconv --include-screen
```

`inspect` also supports a human-readable report without `--json`. The JSON shapes are `[points]` for 1D and `[F1 rows, F2 columns]` for 2D, with domains and axes in the same order. The report includes quality metrics for 1D data.

For FIDs, pass `--fft` before requesting phase correction, baseline correction, or ppm peak export. Omit `--fft` and use `--out-csv` to export a time-domain trace in seconds.

Use `quantify --also` for multiple spectra and `analyze2d` for planes. [Examples with known answers](docs/ANALYSIS.md) include referencing, peak lists, slices and projections. Relative areas are ratios. Check phasing, baseline, overlap and resolution before interpreting line patterns or assigning peaks.

## Supported formats

| Format | Input | Coverage |
| --- | --- | --- |
| **Bruker TopSpin** | `acqus` with `fid` or `ser`, `acqu2s`, `1r`/`1i` with `procs`, `2rr` with `procs`/`proc2s`, plus `nuslist`, `vdlist`, `vclist`, `difflist` | Raw 1D/2D/pseudo-2D, processed 1D and tiled/pseudo-2D `2rr`, `SOLVENT`, `FnMODE`/`MC2`/`F1COEF` hypercomplex quadrature, NUS schedules (`FnTYPE==2`), relaxation/diffusion lists, and `GRPDLY` / 75-entry `DSPFVS`/`DECIM` digital filter removal. |
| **Varian / Agilent** | `procpar` and `fid` | Big-endian 1D and 2D (`i16`/`i32`/`f32`) with multi-line `procpar` parsing, `indirect_axis` (`sw1`/`dfrq`/`ni`/`reffrq1`), `phase`/`phase2`/`array` hypercomplex re-interleaving, `f1coef`, and `solvent`. |
| **JEOL Delta** | `.jdf` | 1D real/complex and supported 2D tiled real/two-component `f32`/`f64`, with `solvent` extraction and finiteness validation. Hypercomplex, >2D, and cropped axes are rejected. |
| **NMRPipe** | `.fid`, `.ft1`, `.ft2` | 1D and 2D read/write (`write_nmrpipe_2d`, 2048B little-endian `fdata`). |
| **Magritek Spinsolve** | `acqu.par` with `data.1d`, `fid.1d`, `spectrum.1d`, `spectrum_processed.1d`, or `nmr_fid.dx` | Supported little-endian 1D binary layouts and JCAMP-DX import. |
| **Sparky UCSF** | `.ucsf` | Tiled real 2D spectra. Both axes must be in the frequency domain for export. |
| **JCAMP-DX** | `.dx`, `.jdx` | Import AFFN, ASDF (`SQZ`, `DIF`, `DUP`), and complex `NTUPLES`/`PAGE` data. Export 1D AFFN. |
| **nmrML** | `.nmrML` | 1D Base64 data with optional zlib compression. Supports `Float32`, `Float64`, `Integer32`, `Integer64`, `Complex64`, `Complex128`, and legacy Java integer FIDs. |
| **Tabular, vector & reports** | `.csv`, `.tsv`, `.svg`, `.html`, `.md`, `.zip`, `.nmrflow.json` | 1D CSV/TSV import/export, 1D/2D publication vector SVG, self-contained HTML5/Markdown/JSON reports, ZIP experiment bundles (incl. `nuslist`/`vdlist`/`vclist`/`difflist`), and v0.2/v0.3 workflow graphs. |

Use `ppm` or `time_s` as the first column heading in CSV or TSV. Ascending ppm input is reversed together with the samples and any named `baseline` column. For headerless data, descending coordinates imply ppm and ascending coordinates imply seconds. [Byte layouts and decoding details](docs/ARCHITECTURE.md#2-九大波谱格式底层规范--multi-vendor-wire-specifications)

Bare ppm CSV files can be integrated. For linewidths and couplings in Hz, pass `--sf-mhz` to `deconvolve` or `multiplets`, or set MHz in **Integrals**. Preserve the field and grid on export with **Spectrum + axis CSV**.

### Checks with acquired data

Local checks compared the CLI exports with independent decoders of these pinned upstream files. CI separately runs generated fixtures and the synthetic benchmark.

| Acquired dataset | Verified result | Upstream files |
| --- | --- | --- |
| Bruker MTBLS1 | All 32,768 complex FID samples and 65,536 complex spectral samples matched nmrglue. | [Fixtures and validation](docs/VALIDATION.md) |
| IPB Hop, paired Varian and nmrML | Matching real and imaginary values for all 32,768 FID points in both encodings. | [Varian FID](https://github.com/nmrML/nmrML/tree/99b854e7dc61ca85fcae16a068691dde160fa012/examples/IPB_HopExample/FIDs/FAM013_AHTM.PROTON_04.fid) · [nmrML](https://github.com/nmrML/nmrML/blob/99b854e7dc61ca85fcae16a068691dde160fa012/examples/IPB_HopExample/nmrMLs.v2/FAM013_AHTM.PROTON_04.fid.nmrML) |
| JEOL Rutin | 32,768 complex FID points matched the binary payload after applying the Delta imaginary-sign convention. | [JDF](https://github.com/cheminfo/jeol-data-test/blob/a1e6e83a08351bbbc6c392788de6f62c67c315ba/data/Rutin_3080ug200uL_DMSOd6_qHNMR_400MHz_Jeol.jdf) |
| Spinsolve lyogel | 8,192 complex FID points and a 200 µs dwell interval matched the reference. | [Experiment folder](https://github.com/rserial/spinsolveproc/tree/d623cde9ac8fc675027b9f07b0fb4a84caac2800/examples/data/230213-131158%20Proton%20%28lyogel%29) |

## Denoising benchmark

The CLI generates synthetic ¹H FIDs at 500 MHz with 10 ppm spectral width, complex Gaussian noise `σ = 0.25`, and seed 42. It compares the noisy FFT, 4-level soft-threshold Sym4 SWT, and rank-16 Cadzow after two iterations with their clean references.

| Synthetic FID | Method | MAD-based SNR (dB) | RMSE vs clean | 1D SSIM |
| --- | --- | ---: | ---: | ---: |
| Ethanol, 2048 points | Noisy FFT | 39.56 | 0.2495 | 0.8794 |
|  | Sym4 SWT | 73.28 | 0.1376 | 0.9718 |
|  | Cadzow | 102.90 | **0.0473** | **0.9956** |
| Ethanol, 1024 points | Noisy FFT | 42.11 | 0.2532 | 0.9355 |
|  | Sym4 SWT | 75.06 | 0.1690 | 0.9820 |
|  | Cadzow | 99.63 | **0.0654** | **0.9957** |
| Ethylbenzene, 2048 points | Noisy FFT | 45.06 | 0.2495 | 0.9635 |
|  | Sym4 SWT | 78.78 | 0.1656 | 0.9906 |
|  | Cadzow | 109.60 | **0.0480** | **0.9993** |

The MAD-based estimate divides the peak amplitude by a noise proxy derived from adjacent-bin differences. Smoothing can raise the estimate sharply even when the reconstruction still differs from the reference. In the 2048-point ethanol comparison, clean-reference PSNR rose from **39.73 to 54.16 dB**, with RMSE falling from **0.2495 to 0.0473**. These are synthetic examples with known references.

```bash
cargo run --locked --release -p nmr-read-cli -- benchmark --preset ethanol --points 2048 --noise 0.25
```

<details>
<summary>See the multiplet overlays, singular-value plot, and noise sweep</summary>

![Python reference plots of the synthetic ethanol spectrum, multiplet overlays, Hankel singular values, and denoising noise sweep](docs/figures/fig1_denoising_ethanol.png)

The traces use Python reference implementations and Rust-derived parameters. CI compares the noisy and Cadzow ethanol metrics with the compiled Rust CLI. [Figure generator](scripts/generate_visuals.py) · [Verification script](scripts/verify_math.py) · [Illustrated overview](docs/assets/hero-showcase.svg)

</details>

## Math and architecture

| Stage | Implemented method |
| --- | --- |
| **Signal & calibration** | Rotating-frame Bloch decay, Pascal weights for weakly coupled multiplets, Bruker group-delay correction, Fulmer/Gottlieb solvent & impurity DB, and smart solvent auto-referencing (`sref`). |
| **Fourier, quadrature & reconstruction** | Half-dwell unitary 1D/2D FFT, 8-coefficient hypercomplex 2D quadrature (`States`, `States-TPPI`, `Echo-Antiecho`, `TPPI`, `QSEQ`) + 4-quadrant phasing, Hilbert transform (`ht`), Burg/SVD/TLS/Mirror LP, and NUS `IST-S`/`IST-D`/Virtual-Echo. |
| **Conditioning & suppression** | EM, GM, TopSpin `SSB` sine-bell, Traficante (`TRAF`/`TRAFS`), ACME auto-phasing, Marion–Ikura–Bax / Whittaker / HLSVD solvent suppression, and banded $`O(N)`$ arPLS / airPLS / Bernstein baselines. |
| **Analysis, dynamics & denoising** | GSD + Pseudo-Voigt LM deconvolution, Hoye $`J`$-tree multiplets + ACS/RSC/Angewandte/Nature formatting, qNMR purity + RSS uncertainty, Marching Squares 2D contours + volume integration, T₁/T₂/DOSY LM fitting, 5 SWT families, and matrix-free Cadzow SVD. |

<details>
<summary>See the workspace pipeline and scientific figures</summary>

![Workspace architecture and matrix-free Cadzow pipeline](docs/assets/architecture-pipeline.svg)

[Physics overview](docs/assets/nmr-physics-panels.svg) · [Group delay, matched filtering, phasing, and baseline](docs/figures/fig2_conditioning_phase_baseline.png) · [Wavelets, COSY, and multi-scan scaling](docs/figures/fig3_wavelet_and_2d_cosy.png)

</details>

The shared [`nmr-workflow`](crates/nmr-workflow) engine connects 32 typed nodes across 6 port kinds (`Signal1D`, `Signal2D`, `PeakList`, `Deconvolution`, `Multiplets`, `Dynamics`) with incremental `Arc` memoization and cycle checks. [Derivations](docs/MATH_AND_PHYSICS.md) · [Signal types](crates/nmr-core) · [I/O](crates/nmr-io) · [DSP](crates/nmr-dsp) · [Workflow](crates/nmr-workflow) · [CLI](crates/nmr-read-cli) · [Studio](crates/nmr-read-gui)

## Verification

CI runs the native workspace tests on macOS, Linux, and Windows, compiles the Wasm frontend, and checks documentation math and links. The [Python reference suite](scripts/verify_math.py) covers 30 numerical checks. Passing `--cli` requires a numeric comparison with the specified executable. [CI runs](https://github.com/FelixJiashengFu/NMR-READ/actions/workflows/ci.yml)

```bash
cargo test --locked --workspace
rustup target add wasm32-unknown-unknown
cargo check --locked -p nmr-read-gui --target wasm32-unknown-unknown --bin nmr-read-gui

# With NumPy, SciPy, and Matplotlib installed
cargo build --locked --release -p nmr-read-cli
python scripts/verify_math.py --cli target/release/nmr-read
# With nmrglue 0.12
python scripts/verify_interop.py --cli target/release/nmr-read
python scripts/generate_visuals.py --svgs-only

npm --prefix scripts ci
node scripts/check_math.mjs README.md README.zh-CN.md docs/MATH_AND_PHYSICS.md \
  docs/MATH_AND_PHYSICS.zh-CN.md docs/ARCHITECTURE.md docs/VALIDATION.md
```

On Windows, use `target/release/nmr-read.exe` with `--cli`. Without `--cli`, the Python script checks the reference implementations and reports that the live comparison was skipped.

## Citation and license

```bibtex
@software{fu2026nmrread,
  title  = {NMR-READ: Pure-Rust Multi-Vendor NMR Reader, Node-Graph Processor, and Denoising Studio},
  author = {Fu, Jiasheng},
  url    = {https://github.com/FelixJiashengFu/NMR-READ},
  year   = {2026}
}
```

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE). Inspired by `nmrglue`, `cheminfo/nmr-parser`, `loom`, `NMRTools.jl`, `SpectroChemPy`, `spinsolveproc`, `nmrML`, and `0ffz/node-nmr`.

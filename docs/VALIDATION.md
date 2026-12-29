# Quantitative NMR and validation · 定量核磁与验证

[English quick start](../README.md) · [简体中文](../README.zh-CN.md) · [Example workflow](examples/qnmr.nmrflow.json) · [Model](MATH_AND_PHYSICS.md)

## 1. Reproduce a known mixture · 复算已知配比

Choose **Presets → qNMR · synthetic mixture (98% w/w)** or press **Ctrl+K** (**Cmd+K** on macOS), type `qnmr demo` and press Enter. A preset replaces the current graph. Save your work first. Use `qnmr` alone to open the selected spectrum without replacing its graph.

在 **Presets** 中选择 **qNMR · synthetic mixture (98% w/w)**。预设会替换当前图，请先保存自己的工作流。命令 `qnmr` 可直接打开当前谱图的定量页，`qnmr demo` 则加载示例。

The example runs offline without separate input files. In a desktop release, open a terminal in the extracted folder. On Windows use `.\nmr-read.exe`. From a checkout, replace `./nmr-read` with `cargo run --locked --release -p nmr-read-cli --`.

```bash
./nmr-read run docs/examples/qnmr.nmrflow.json --out-dir demo --format axis-csv --json
```

| Input or result | Preparation / target | Interpretation |
| --- | ---: | --- |
| Standard S at 6.25 ppm | 10 mg, 100 g/mol, 100% purity, 2 H | 0.100 mmol reference |
| Analyte signal A1 at 3.75 ppm | 2 H | First estimate of the same compound |
| Analyte signal A2 at 1.25 ppm | 3 H | Independent window on the same spectrum |
| Sample | 15 mg, analyte 150 g/mol | 0.098 mmol analyte gives 14.7 mg |
| Final solution | 0.700 mL | 140 mM |
| Purity | 98.00% w/w | 14.7 mg divided by 15 mg |

The 16,384-point 500 MHz FID uses seed 42, a singlet reference, an analyte quartet and triplet with 7 Hz splitting and additive noise. The default integration gave **97.9881%** and **139.9831 mM** in the reference calculation. Enabling **Local baseline** gave **98.1056%** and **140.1509 mM**. This example has no imposed baseline drift. The chord through two noisy endpoints can move an entire integral.

示例直接从合成 FID 计算。两段待测峰来自同一个化合物，按各自质子数校正后取平均。可在 **Integrals** 中调整边界，回到 **qNMR** 查看结果。把样品质量从 15 mg 改成 30 mg，纯度应减半，浓度应保持不变。把体积从 0.700 mL 改成 1.400 mL，浓度应减半，纯度应保持不变。

## 2. Apply a method · 应用到自己的数据

1. Inspect the nucleus, phase, reference and baseline on a processed ¹H spectrum. In **Integrals**, give each window a unique label. In **qNMR**, choose **Set up on this spectrum**. Select the standard and only signals of one analyte. Use the actual masses, certificate, molar masses and proton counts.
2. Enter the sample mass for mass fraction and the final solution volume for concentration. The standard mass and purity refer to the material actually weighed. Use the same total solution or aliquot basis for all quantities.
3. Review the results, SNR, boundary sensitivity and warnings. **Region CSV** exports each measured window. **Export qNMR JSON** retains numerical inputs, assumptions, areas and the uncertainty budget. **Export Report** combines the analysis with the spectrum.
4. **File → Save Workflow** stores per-output methods. Keep the input data separately. Reopening or replaying a workflow recomputes each measurement. Check that the same region names still identify the intended signals and that sample preparation matches the method.

先确认核种、定标、相位与基线。每段峰用独立标签，内标与各待测窗不可重叠。质量用 mg，摩尔质量用 g/mol，体积用最终溶液的 mL。没有称样质量时只报告可计算的量。每批样品的内标质量、样品质量或体积如果不同，应分别设置方法。旧工作流没有 qNMR 配置时，仍按原来的相对积分处理。

This example uses the spectrum exported in step 1. Replace all values and windows for your experiment. The `--std-purity` argument accepts a fraction up to 1 or a percentage above 1. For example, use `0.01` for 1% and `1` or `100` for 100%.

```bash
./nmr-read qnmr demo/qnmr_nmrflow.csv \
  --std-from 6.40 --std-to 6.10 --std-mw 100 --std-mass 10 --std-purity 100 --std-h 2 \
  --analyte-region 3.90:3.60 --analyte-h 2 --analyte-region 1.40:1.10 --analyte-h 3 \
  --analyte-mw 150 --analyte-mass 15 --analyte-volume 0.700 \
  --std-mass-u-pct 0.2 --std-purity-u-pct 0.1 --sample-mass-u-pct 0.2 --volume-u-pct 0.5 \
  --noise-region 9.5:8.5 --out-workflow assay.nmrflow.json \
  --out-report assay.html --out-csv regions.csv --json

./nmr-read run assay.nmrflow.json demo/qnmr_nmrflow.csv --out-dir replay --json
```

Pass more processed spectra to `run` for a batch. Review `summary.json`, `qnmr_summary.csv` and the per-sample `*_qnmr.csv` tables. `--continue-on-error` preserves the successful rows and returns a nonzero status for a partially failed batch. The summary JSON records each failure.

## 3. Evidence and limits · 结果的含义和边界

- **Areas.** The code interpolates each endpoint and integrates signed real intensity by trapezoids. An optional straight baseline joins those endpoints. All windows must be fully covered and contain at least three samples. The area must be positive above numerical noise. Window checks cannot establish chemical selectivity or exclude unresolved overlap.
- **SNR.** By default the noise estimate uses the median absolute adjacent difference divided by 0.67448975 and √2. `--noise-region HIGH:LOW` uses sample SD over at least 16 points in a separate interval. Verify it is signal-free. The peak height is positive real intensity after the selected baseline treatment. The default `--min-snr 150` is advisory. No pharmacopoeial compliance is certified.
- **Boundary sensitivity.** The largest absolute percentage change when both limits move one digital bin inward or outward is reported. Changes above 2% are flagged. At the sampled edge this diagnostic can be unavailable. It measures sensitivity to limits and is excluded from the uncertainty sum.
- **Uncertainty.** `--*-u-pct` inputs are relative standard uncertainties in percent. Saved method fields use fractions. Defaults for standard mass, standard purity, sample mass and volume are 0.2%, 0.1%, 0.2% and 0.5%. Replace them with appropriate values. For the standard and each analyte area, override the SNR proxy with `--std-area-u-pct` and `--analyte-area-u-pct`. Otherwise it uses the larger of 1/SNR and 0.2%, with 0.5% assumed when unavailable. These are engineering estimates.
- **Averaging.** Each molar ratio is the analyte area per H divided by the reference area per H. The mean uses equal region weights. Independent analyte area errors are propagated in absolute ratio units before the division by the sum of ratios. The larger of that relative term and the relative regional SEM enters the budget. Regional RSD above 2% is flagged. Shared standard terms enter once. Sample mass affects only purity and volume affects only concentration. One spectrum does not provide independent replicate preparations.
- **Selectivity.** A recognized solvent enables reference-shift matches within 0.05 ppm of a selected interval. A match is a prompt to inspect that signal. Unknown solvent, temperature, pH, concentration and matrix effects can affect the interpretation.

实际定量还需确认弛豫延迟、脉冲角、接收增益、饱和、峰重叠、内标溯源、独立重复测量和样品制备。各默认不确定度与信噪比阈值只用于估算和提醒。窗口面积对边界的敏感性、同谱多段峰的离散度、独立制样的重复性分别回答不同问题。这里没有验证特定样品的真实纯度，也没有做药典符合性判定。

See [BIPM’s qNMR reference materials and measurement guidance](https://www.bipm.org/en/organic-analysis/qnmr) and [Pauli et al., J. Med. Chem. 2014](https://doi.org/10.1021/jm500734a) for experimental design and sources of bias. The default software heuristics above are specific to NMR-READ.

## 4. Independent software checks · 独立交叉验证

Run from the repository root with Python 3.12. `verify_math.py` runs 30 checks. `verify_interop.py` calls the compiled CLI, reads its output with [nmrglue](https://github.com/jjhelmus/nmrglue/tree/v0.12), and compares the complex transform, axis and integrals against an independent calculation.

```bash
cargo build --release --locked -p nmr-read-cli
python -m pip install "numpy>=2" scipy matplotlib nmrglue==0.12
python scripts/verify_math.py --cli target/release/nmr-read
python scripts/verify_interop.py --cli target/release/nmr-read
```

The interoperability fixture uses a positive complex exponential for positive offsets, exponential broadening of 1 Hz, half weighting at time zero and zero filling from 8,192 to 32,768 points. It uses `--no-dc` to compare the same FID and divides nmrglue's positive-exponent transform by √N for unitary scaling. The synthetic 2:1 area ratio was 1.99976284 with finite integration limits.

The optional acquired-data check uses seven files from [nmrML commit 99b854e](https://github.com/nmrML/nmrML/tree/99b854e7dc61ca85fcae16a068691dde160fa012/examples). Place them under a local `fixtures` directory as shown. The script verifies the SHA-256 of every file before analysis.

| Original experiment | Local path under `fixtures/` | Comparison |
| --- | --- | --- |
| [MTBLS1 Bruker ADG10003u_007/10](https://github.com/nmrML/nmrML/tree/99b854e7dc61ca85fcae16a068691dde160fa012/examples/MTBLS1/FIDs/ADG10003u_007/10) | `bruker/acqus`, `bruker/fid` | 32,768 complex FID samples |
| [Bruker processed spectrum](https://github.com/nmrML/nmrML/tree/99b854e7dc61ca85fcae16a068691dde160fa012/examples/MTBLS1/FIDs/ADG10003u_007/10/pdata/1) | `bruker/pdata/1/procs`, `1r` and `1i` in the same directory | 65,536 complex spectral samples |
| [IPB Hop Varian](https://github.com/nmrML/nmrML/tree/99b854e7dc61ca85fcae16a068691dde160fa012/examples/IPB_HopExample/FIDs/FAM013_AHTM.PROTON_04.fid) | `varian.fid/procpar`, `varian.fid/fid` | 32,768 complex FID samples |

```bash
python scripts/verify_interop.py --cli target/release/nmr-read --acquired fixtures
```

For 2D conversion the same script compares even and odd grids in NMRPipe and real UCSF, including partially filled tiles. It checks both axes with [nmrglue’s Sparky reader](https://github.com/jjhelmus/nmrglue/blob/v0.12/nmrglue/fileio/sparky.py). UCSF stores the real component. The exporter aligns the first sample to the file convention by subtracting half the full spectral width from that sample’s ppm coordinate to obtain the UCSF center.

The local run matched both components of all 131,072 values exactly. Maximum time-axis error was 4.44 × 10⁻¹⁶ s and maximum processed-axis error was 3.56 × 10⁻¹⁵ ppm or less. These comparisons address decoding and coordinates. They do not establish agreement with vendor processing or a certified qNMR assay.

实测数据逐点核对覆盖 Bruker 原始 FID、Bruker 处理后复数谱和 Varian 原始 FID。未把原始样本随软件重新发布。独立数值验证、仪器文件解码对照和合成样品定量分别记录。

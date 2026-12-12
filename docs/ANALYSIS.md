# Measuring NMR spectra from the CLI · 命令行谱图分析

[English README](../README.md) · [中文说明](../README.zh-CN.md)

Use a build of this checkout. The v0.1.0 binaries predate these commands. From the repository root, build the CLI and add its directory to the current shell's search path. The examples use Bash or Zsh.

请从当前源码构建，v0.1.0 发布包尚未包含这些新命令。在仓库根目录运行以下命令，生成的 CLI 只在当前终端加入搜索路径。示例使用 Bash 或 Zsh。

```bash
cargo build --locked --release -p nmr-read-cli
export PATH="${CARGO_TARGET_DIR:-$PWD/target}/release:$PATH"
nmr-read --version
```

## 1. Reference a spectrum · 校准化学位移

Try this idealized 500 MHz spectrum in a fresh directory. Its noiseless lines make it easy to check spacing and area. Ignore SNR for this example because the estimated noise is zero.

在空目录中试用这组理想化的 500 MHz 谱线，方便手算核对峰距和面积。示例没有加入噪声，噪声估计值为零，信噪比没有参考意义。

```bash
cat > lines.csv <<'CSV'
ppm,real
1.140,0
1.135,0
1.130,0
1.125,1
1.120,0
1.115,0
1.110,2
1.105,0
1.100,0
1.095,1
1.090,0
1.085,0
1.080,0
1.075,0
1.070,0
1.065,0
1.060,0
1.055,6
1.050,0
1.045,0
1.040,0
CSV

nmr-read process lines.csv --sf-mhz 500 --reference-ppm 1.110 1.100 \
  --peak-snr 6 --peak-gap 2 --axis-csv --out-csv referenced.csv --out-peaks lines-picked.csv
nmr-read inspect referenced.csv --json
```

`--reference-ppm OBSERVED TARGET` shifts every ppm label by −0.010 here, leaving intensities intact. The four detected lines are at 1.115, 1.100, 1.085 and 1.045 ppm. `--peak-gap` counts samples. `--axis-csv` adds a leading metadata comment so the observing frequency survives reimport. For a direct conversion, use `nmr-read convert spectrum.ft1 --to axis-csv --output spectrum.csv`.

`--reference-ppm 实测值 目标值` 在本例中将所有 ppm 坐标平移 −0.010，峰强不变。四条谱线落在 1.115、1.100、1.085 和 1.045 ppm。`--peak-gap` 以采样点为单位。`--axis-csv` 在首行注释中保留谱轴信息，重新导入后仍可使用观测频率。仅转换格式时，可用 `convert --to axis-csv`。

For a time-domain CSV headed `time_s,real,imag`, enter your acquisition's actual frequency and carrier. With `--fft`, `--fill-factor` (1–16, default 2) pads to a power of two before transforming. Check the phase and baseline before measuring.

若起点为表头是 `time_s,real,imag` 的时域 CSV，请换成实验实际的观测频率和载频。`--fill-factor` 取 1 至 16，默认 2。程序在 FFT 前将点数补零至不小于指定倍数的最小二次幂。积分前先检查相位和基线。

```bash
nmr-read process fid.csv --sf-mhz 500 --carrier-ppm 5 --fft --fill-factor 4 \
  --auto-phase --baseline-lambda 1000000 --axis-csv --out-csv spectrum.csv
```

## 2. Integrate and compare · 多区间积分与峰型提示

```bash
nmr-read quantify referenced.csv --region A:1.125:1.070 --region B:1.065:1.035 \
  --reference A --target 2 --local-baseline --out-csv areas.csv --json
nmr-read quantify referenced.csv --auto --padding-ppm 0.010 --snr 6
```

| Region 区间 | Signed area 有符号面积 (intensity × ppm) | Relative 相对积分 | Pattern hint 峰型提示 | Mean spacing 平均峰距 |
| --- | ---: | ---: | --- | ---: |
| A | 0.020 | 2 | t · triplet 三重峰 | 7.50 Hz |
| B | 0.030 | 3 | s · singlet 单峰 | — |

A spans three lines with 1:2:1 heights. Each gap is 0.015 ppm × 500 MHz = 7.50 Hz. Setting A to 2 gives B a relative area of 0.030 / 0.020 × 2 = 3. Use `--sf-mhz` for spacing if a plain CSV lacks frequency metadata.

A 的三条谱线高度比为 1:2:1，峰距为 0.015 ppm × 500 MHz = 7.50 Hz。将 A 的积分设为 2，B 的相对积分即 0.030 / 0.020 × 2 = 3。普通 CSV 缺少观测频率时，可通过 `--sf-mhz` 提供实际数值以计算峰距。

- Manual windows integrate the phased real channel independently. Endpoints are clipped to the sampled range and interpolated. `--local-baseline` subtracts the straight line between them. Overlapping manual windows count their shared area twice.<br>
  手动区间分别积分实部，边界裁剪到采样范围后插值。`--local-baseline` 扣除端点连线下的面积。手动区间若重叠，共有部分会重复计入。
- `--auto` merges overlapping windows around positive maxima and labels them R1, R2, … from high to low ppm. Review each window. Overlap, poor phasing or low resolution can mislead simple s/d/t/q hints. Treat line spacings as provisional and relative areas as ratios.<br>
  `--auto` 在正峰周围取窗并合并重叠区间，按 ppm 从高到低编号 R1、R2 等。请检查每个区间。重叠、相位偏差和分辨率不足都会影响 s/d/t/q 提示。峰距仍需核实，相对积分仅表示面积比。

### Compare samples · 批量比较

Repeat `--also` to reuse manual windows or those detected by `--auto` on the first spectrum. Sampling densities may differ. Each sample must have the same nucleus label and cover every interval in full. Verify the nucleus for plain CSVs, which default to ¹H. The CLI normalizes each sample to its own reference and labels every output row with its source. This example halves B in the second sample, so its relative integral falls from 3 to 1.5.

重复添加 `--also` 即可将手动区间或 `--auto` 在第一张谱上找到的区间应用于其他样品。采样密度可以不同，核种标签须一致，所有谱均须完整覆盖每个区间。普通 CSV 默认标为 ¹H，请先核对核种。每张谱用自身的参照峰归一化，每行结果注明来源。示例将第二份样品的 B 峰减半，其相对积分从 3 降至 1.5。

```bash
sed 's/^1[.]055,6$/1.055,3/' lines.csv > half.csv
nmr-read process half.csv --sf-mhz 500 --reference-ppm 1.110 1.100 --peak-gap 2 --axis-csv --out-csv second.csv
nmr-read quantify referenced.csv --also second.csv --region A:1.125:1.070 --region B:1.065:1.035 \
  --reference A --target 2 --out-csv comparison.csv --json
```

## 3. Read a Bruker plane · 分析 Bruker 二维谱

Place `2rr`, `procs` and `proc2s` from the [NMRTools.jl ¹⁵N TROSY example](https://github.com/waudbylab/NMRTools.jl/tree/fb59a23cfd31ae66521077d50c83257f8f047126/test/test-data/15n-trosy-ts3/pdata/1) together in `pdata/1/`. Open that processing folder, its ZIP, or the local `2rr` with its siblings. Opening the experiment root gives priority to raw `ser` or `fid`. The reader uses the processed real plane only. Pseudo-2D series require a different analysis.

将上方示例的 `2rr`、`procs`、`proc2s` 一起存到 `pdata/1/`。可传入这一处理目录、该目录的 ZIP，或同目录下有参数文件的本地 `2rr`。打开整个实验根目录会优先读取原始 `ser` 或 `fid`。此处只分析已处理的二维实部平面，不适用于伪二维序列。

```bash
nmr-read inspect pdata/1 --json
nmr-read analyze2d pdata/1 --polarity both --max-peaks 5 --out-peaks peaks.csv \
  --row-at-f1 117.0025 --out-row row.csv --col-at-f2 8.10725 --out-col col.csv \
  --projection max-abs --out-f1 f1.csv --out-f2 f2.csv --axis-csv --json > peaks.json
```

The matrix has 256 F1 rows (¹⁵N) and 2,048 F2 columns (¹H). The strongest candidate is at zero-based row 128, column 1350, or **117.002513 and 8.107249 ppm**. Fix F1 to extract a proton row, or F2 to extract a nitrogen column. Slices snap to the nearest bin. `--out-f1` retains F1 and collapses F2.

谱图有 256 行 F1（¹⁵N）和 2,048 列 F2（¹H）。最强候选峰在从零计数的第 128 行、第 1350 列，对应 **117.002513 和 8.107249 ppm**。固定 F1 得到氢谱行切片，固定 F2 得到氮谱列切片，按最近采样点提取。`--out-f1` 沿 F2 汇总并保留 F1 轴。

| Option 选项 | Interpretation 解读 |
| --- | --- |
| `--polarity` | `positive`, `negative` and `both` pick real extrema. The default `magnitude` uses complex modulus and loses the sign. 前三项按实部正负寻峰，默认模值模式不保留正负号。 |
| `--min-snr`, `--min-percent` | The default cutoff is the larger of 6 times an F2 adjacent-difference noise estimate and 3% of the strongest eligible bin. Noise is approximate, especially for magnitude data. 默认取 6 倍 F2 相邻差分噪声估计值与可选范围内最大强度的 3% 中较大者。模值谱的噪声估计尤其需要谨慎。 |
| `--exclude-diagonal-ppm` | Use only on matching nuclei with similar observe frequencies, e.g. 0.10 for a homonuclear COSY. 仅适用于同核且观测频率相近的谱，例如在同核 COSY 中排除距对角线 0.10 ppm 内的峰。 |
| `--projection` | `max-abs` keeps the signed real extremum, `max-magnitude` the largest modulus, `sum` the unweighted complex sum. 分别取绝对值最大的带符号实部、最大模值或复数直接求和。 |

Use `--fft` only when time-domain axes remain. The picker reports local extrema among eight neighbours, including edge candidates. Inspect the slices before assigning peaks. `total_candidates` counts all qualifying extrema before `--max-peaks` limits the table.

仅在仍有时域轴时使用 `--fft`。寻峰按八邻域判断局部极值，包括边缘点。归属前请先检查切片。`total_candidates` 是应用 `--max-peaks` 数量限制前符合条件的极值总数。

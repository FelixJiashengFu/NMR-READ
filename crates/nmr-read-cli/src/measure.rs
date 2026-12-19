use clap::Args;
use nmr_dsp::measure::{
    MeasureOptions, Measurement, Region, auto_regions, batch_measurements_csv, check_batch_axis,
    quantify,
};
use nmr_io::load_from_path;
use std::{error::Error, fs, path::PathBuf};

#[derive(Args)]
#[command(
    after_help = "Example: nmr-read quantify spectrum.csv --region CH3:1.0:1.4 --region CH2:3.4:3.8 --reference CH3 --target 3 --sf-mhz 500 --json\n\nUse a phased real spectrum. Areas are signed. Single-input windows are clipped to the sampled range. Batches require matching nuclei and full coverage of all windows. Pattern suggestions and mean line spacings require inspection."
)]
pub(crate) struct Quantify {
    /// A processed, frequency-domain 1D spectrum.
    input: PathBuf,
    /// Apply the same ppm windows to another spectrum. Repeat for more samples.
    #[arg(long, value_name = "INPUT")]
    also: Vec<PathBuf>,
    /// Measure a named interval. Repeat for more intervals, in either ppm order.
    #[arg(long, value_name="LABEL:FROM:TO", value_parser=parse_region, required_unless_present="auto", conflicts_with="auto")]
    region: Vec<Region>,
    /// Detect positive lines on the first spectrum, merge windows and label R1, R2, … downfield first.
    #[arg(long)]
    auto: bool,
    /// Half-window per auto-detected line in ppm [default: 0.04].
    #[arg(long, requires = "auto")]
    padding_ppm: Option<f64>,
    /// Label of the positive-area region to use for normalization.
    #[arg(long)]
    reference: Option<String>,
    /// Assign this relative integral to the reference [default: 1].
    #[arg(long, requires = "reference")]
    target: Option<f64>,
    /// Subtract a linear baseline through each interval's interpolated endpoints.
    #[arg(long)]
    local_baseline: bool,
    /// Override observing MHz for line spacings on every input, e.g. for uncalibrated CSV.
    #[arg(long)]
    sf_mhz: Option<f64>,
    /// Minimum positive line height and rise/fall in multiples of noise.
    #[arg(long, default_value_t = 6.0)]
    snr: f64,
    /// Also write all measurements to this CSV file.
    #[arg(long)]
    out_csv: Option<PathBuf>,
    /// Print a JSON array of measurement rows.
    #[arg(long)]
    json: bool,
}

fn parse_region(value: &str) -> Result<Region, String> {
    let parts: Vec<_> = value.split(':').map(str::trim).collect();
    let [label, from, to] = parts.as_slice() else {
        return Err("Expected LABEL:FROM:TO, e.g. CH3:1.0:1.4".into());
    };
    Ok(Region {
        label: label.to_string(),
        from_ppm: from.parse().map_err(|_| "Invalid FROM value in ppm")?,
        to_ppm: to.parse().map_err(|_| "Invalid TO value in ppm")?,
    })
}

struct Sample {
    source: String,
    rows: Vec<Measurement>,
}

fn csv(samples: &[Sample]) -> String {
    let borrowed: Vec<(&str, &[Measurement])> = samples
        .iter()
        .map(|s| (s.source.as_str(), s.rows.as_slice()))
        .collect();
    batch_measurements_csv(&borrowed)
}

impl Quantify {
    pub(crate) fn run(self) -> Result<(), Box<dyn Error>> {
        let batch = !self.also.is_empty();
        let mut regions = self.region;
        let mut samples = Vec::new();
        let mut nucleus = None;
        for path in std::iter::once(&self.input).chain(&self.also) {
            let source = path.display().to_string();
            let context = |e: String| format!("{source}: {e}");
            let spectrum = load_from_path(path)
                .and_then(|ds| ds.into_1d())
                .map_err(|e| context(e.to_string()))?;
            if samples.is_empty() && self.auto {
                regions = auto_regions(&spectrum, self.snr, self.padding_ppm.unwrap_or(0.04))
                    .map_err(context)?;
            }
            if batch {
                check_batch_axis(&spectrum, &regions, &mut nucleus).map_err(context)?;
            }
            let reference = if let Some(label) = &self.reference {
                let idx = regions
                    .iter()
                    .position(|r| r.label == label.trim())
                    .ok_or_else(|| format!("Unknown reference region {label}."))?;
                Some((idx, self.target.unwrap_or(1.0)))
            } else {
                None
            };
            let rows = quantify(
                &spectrum,
                &regions,
                &MeasureOptions {
                    local_baseline: self.local_baseline,
                    reference,
                    sf_mhz: self.sf_mhz,
                    snr: self.snr,
                },
            )
            .map_err(context)?;
            samples.push(Sample { source, rows });
        }

        // Validate every sample before emitting anything, including stdout.
        if let Some(path) = self.out_csv.as_ref() {
            crate::output::validate(std::iter::once(&self.input).chain(&self.also), [path])?;
            fs::write(path, csv(&samples))?;
        }
        if self.json {
            if let [only] = samples.as_slice() {
                println!("{}", serde_json::to_string_pretty(&only.rows)?);
                return Ok(());
            }
            let mut table = Vec::new();
            for sample in samples {
                for row in sample.rows {
                    let mut entry = serde_json::to_value(row)?;
                    entry["source"] = serde_json::json!(sample.source);
                    table.push(entry);
                }
            }
            println!("{}", serde_json::to_string_pretty(&table)?);
        } else {
            let heading = if batch { "Source\t" } else { "" };
            println!(
                "{heading}Region\tHigh ppm\tLow ppm\tArea (intensity*ppm)\tRelative\tLines\tHint\tSpacing Hz"
            );
            for sample in samples {
                let source = if batch {
                    format!("{}\t", sample.source.escape_debug())
                } else {
                    String::new()
                };
                for row in sample.rows {
                    let relative = row.relative.map(|v| format!("{v:.4}")).unwrap_or_default();
                    let hz = row
                        .spacing_hz
                        .map(|v| format!("{v:.3}"))
                        .unwrap_or_default();
                    println!(
                        "{source}{}\t{:.6}\t{:.6}\t{:.8e}\t{relative}\t{}\t{}\t{hz}",
                        row.label,
                        row.from_ppm,
                        row.to_ppm,
                        row.area,
                        row.lines_ppm.len(),
                        row.suggestion
                    );
                }
            }
        }
        Ok(())
    }
}

mod measure;
use clap::{Parser, Subcommand, ValueEnum};
use nmr_core::{AcquisitionParams, AxisMeta, Domain, compute_metrics};
use nmr_dsp::{
    ApodizationConfig, BaselineMethod, CadzowConfig, SyntheticPreset, ThresholdMode, WaveletConfig,
    WaveletFamily, apply_apodization, auto_phase_entropy, cadzow_denoise, dc_offset_correction,
    fft_1d, generate_synthetic_fid, pick_peaks, remove_digital_filter, subtract_baseline,
    wavelet_denoise, zero_fill,
};
use nmr_io::export::{export_axis_csv, export_csv, export_peaks_csv};
use nmr_io::jcamp::write_jcamp_dx;
use nmr_io::pipe::write_nmrpipe_1d;
use nmr_io::{LoadedDataset, load_from_path};
use std::path::PathBuf;

mod output;
mod plane;
mod workflow;

#[derive(Parser)]
#[command(
    name = "nmr-read",
    version,
    about = "NMR-READ CLI: Multi-vendor NMR format inspector, converter, and pure-Rust denoising pipeline"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Clone, Copy, ValueEnum)]
pub(crate) enum ExportFormat {
    Csv,
    /// CSV with an axis metadata comment for reimport.
    AxisCsv,
    Jdx,
    Pipe,
}

#[derive(Clone, Copy, ValueEnum)]
enum PresetArg {
    Ethanol,
    Ethylbenzene,
    TwoPeaks,
}

#[derive(Subcommand)]
enum Commands {
    /// Execute a saved Studio workflow (.nmrflow.json) on one or more spectra
    Run(workflow::Run),
    /// Measure named or auto-detected regions, normalize areas and suggest simple line patterns
    Quantify(measure::Quantify),
    /// Inspect an NMR file or experiment directory (Bruker, Varian, JEOL, Spinsolve, NMRPipe, JCAMP-DX, Sparky, nmrML, ZIP)
    Inspect {
        path: PathBuf,
        /// Print machine-readable metadata. Axes follow shape order (F1, F2 for 2D).
        #[arg(long)]
        json: bool,
        /// Print all raw vendor parameters in text mode.
        #[arg(long)]
        vendor: bool,
    },
    /// Process and denoise an NMR dataset with optional FFT, auto-phase, baseline, wavelet, and Cadzow
    Process {
        input: PathBuf,
        #[arg(long)]
        remove_df: bool,
        /// Set observing MHz. Preserve sample times for FIDs and ppm bins for spectra.
        #[arg(long)]
        sf_mhz: Option<f64>,
        /// Override the carrier ppm for a time-domain input.
        #[arg(long, allow_negative_numbers = true)]
        carrier_ppm: Option<f64>,
        /// Translate the spectrum from an observed shift to its reference.
        #[arg(long, num_args = 2, value_names = ["OBSERVED", "TARGET"], allow_negative_numbers = true)]
        reference_ppm: Vec<f64>,
        /// Include physical axis metadata as a leading CSV comment.
        #[arg(long, requires = "out_csv")]
        axis_csv: bool,
        /// Zero fill to the next power of two at least this multiple of input size.
        #[arg(long, requires = "fft", value_parser = clap::value_parser!(u8).range(1..=16))]
        fill_factor: Option<u8>,
        /// Override the SNR threshold for peak picking.
        #[arg(long, default_value_t = 5.0)]
        peak_snr: f64,
        /// Minimum separation of picked peaks, in samples.
        #[arg(long, default_value_t = 4)]
        peak_gap: usize,
        #[arg(long)]
        lb_hz: Option<f64>,
        #[arg(long, default_value_t = false)]
        fft: bool,
        #[arg(long, default_value_t = false)]
        auto_phase: bool,
        #[arg(long)]
        baseline_lambda: Option<f64>,
        #[arg(long)]
        wavelet_scale: Option<f64>,
        #[arg(long)]
        cadzow_rank: Option<usize>,
        #[arg(long, default_value_t = 3)]
        cadzow_iters: usize,
        #[arg(long)]
        out_csv: Option<PathBuf>,
        #[arg(long)]
        out_peaks: Option<PathBuf>,
    },
    /// Convert any supported 1D NMR dataset to CSV, JCAMP-DX (.jdx), or NMRPipe (.ft1/.fid)
    Convert {
        input: PathBuf,
        #[arg(long, value_enum)]
        to: ExportFormat,
        #[arg(short, long)]
        output: PathBuf,
    },
    /// Integrate the real part of a 1D spectrum over a chemical-shift interval.
    Integrate {
        input: PathBuf,
        #[arg(long, allow_negative_numbers = true)]
        from_ppm: f64,
        #[arg(long, allow_negative_numbers = true)]
        to_ppm: f64,
    },
    /// Generate a synthetic 1H NMR spectrum and benchmark Wavelet vs Cadzow denoising
    Benchmark {
        #[arg(long, value_enum, default_value_t = PresetArg::Ethanol)]
        preset: PresetArg,
        #[arg(long, default_value_t = 2048)]
        points: usize,
        #[arg(long, default_value_t = 0.25)]
        noise: f64,
    },
    /// Pick peaks on a 2D spectrum and export calibrated 1D slices or projections.
    #[command(name = "analyze2d")]
    Analyze2d(plane::Analyze2d),
}

fn inspection_json(dataset: &LoadedDataset) -> serde_json::Value {
    use serde_json::json;
    let (meta, shape, domains, axes, quality) = match dataset {
        LoadedDataset::D1(s) => (
            &s.meta,
            vec![s.len()],
            vec![s.domain],
            vec![Some(&s.meta.axis)],
            Some(compute_metrics(&s.real(), None)),
        ),
        LoadedDataset::D2(s) => (
            &s.meta,
            vec![s.rows, s.cols],
            vec![s.f1_domain, s.f2_domain],
            vec![s.meta.indirect_axis.as_ref(), Some(&s.meta.axis)],
            None,
        ),
    };
    json!({
        "title": meta.title, "format": meta.format, "shape": shape, "domains": domains,
        "axes": axes, "num_scans": meta.num_scans, "group_delay": meta.group_delay,
        "vendor_params": &meta.vendor_params, "quality": quality
    })
}

fn format_axis_summary(axis: &AxisMeta) -> String {
    let mut line = format!(
        "{} | SF: {:.4} MHz | SW: {:.2} Hz ({:.3} ppm) | Carrier: {:.3} ppm",
        axis.nucleus,
        axis.spectrometer_freq_mhz,
        axis.spectral_width_hz,
        axis.sw_ppm(),
        axis.carrier_ppm
    );
    if let Some(offset) = axis.offset_ppm {
        line.push_str(&format!(" | Offset: {offset:.3} ppm"));
    }
    line
}

fn lookup_vendor_highlight(
    params: &std::collections::BTreeMap<String, String>,
    candidates: &[&str],
) -> Option<String> {
    for &key in candidates {
        if let Some(val) = params
            .get(key)
            .or_else(|| {
                params
                    .iter()
                    .find(|(k, _)| k.eq_ignore_ascii_case(key))
                    .map(|(_, v)| v)
            })
            .map(|v| {
                let trimmed = v.trim();
                trimmed
                    .strip_prefix('<')
                    .and_then(|s| s.strip_suffix('>'))
                    .or_else(|| trimmed.strip_prefix('"').and_then(|s| s.strip_suffix('"')))
                    .or_else(|| {
                        trimmed
                            .strip_prefix('\'')
                            .and_then(|s| s.strip_suffix('\''))
                    })
                    .unwrap_or(trimmed)
                    .trim()
            })
            .filter(|v| !v.is_empty())
        {
            return Some(val.to_owned());
        }
    }
    None
}

fn print_vendor_metadata(meta: &AcquisitionParams, show_all: bool) {
    if meta.vendor_params.is_empty() {
        println!("Vendor:  none (0 keys)");
        return;
    }

    let mut highlights = Vec::new();
    if let Some(pulse) = lookup_vendor_highlight(
        &meta.vendor_params,
        &[
            "PULPROG",
            "seqfil",
            "experiment",
            "Protocol",
            ".PULSE SEQUENCE",
            "$PULPROG",
            "pulse_program",
        ],
    ) {
        highlights.push(format!("Pulse: {pulse}"));
    }
    if let Some(solvent) = lookup_vendor_highlight(
        &meta.vendor_params,
        &["SOLVENT", "solvent", "Solvent", ".SOLVENT NAME", "$SOLVENT"],
    ) {
        highlights.push(format!("Solvent: {solvent}"));
    }
    if let Some(temp) = lookup_vendor_highlight(
        &meta.vendor_params,
        &[
            "TE",
            "temp",
            "temp_set",
            "temp_get",
            "Temperature",
            "Temp",
            ".TEMPERATURE",
            "$TE",
        ],
    ) {
        highlights.push(format!("Temp: {temp}"));
    }

    let count = meta.vendor_params.len();
    let unit = if count == 1 { "key" } else { "keys" };
    if highlights.is_empty() {
        if show_all {
            println!("Vendor:  {count} {unit}");
        } else {
            println!("Vendor:  {count} {unit} (use --vendor to list all)");
        }
    } else if show_all {
        println!("Vendor:  {count} {unit} ({})", highlights.join(", "));
    } else {
        println!(
            "Vendor:  {count} {unit} ({}; use --vendor to list all)",
            highlights.join(", ")
        );
    }

    if show_all {
        println!("Vendor Parameters:");
        for (k, v) in &meta.vendor_params {
            println!("  {k} = {v}");
        }
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Run(options) => options.run()?,
        Commands::Quantify(options) => options.run()?,
        Commands::Inspect { path, json, vendor } => {
            let ds = load_from_path(&path)?;
            if json {
                println!("{}", serde_json::to_string_pretty(&inspection_json(&ds))?);
                return Ok(());
            }
            match ds {
                LoadedDataset::D1(s) => {
                    println!("Dataset: {} (1D)", s.meta.title);
                    println!("Format:  {:?}", s.meta.format);
                    println!("Domain:  {:?}", s.domain);
                    println!("Points:  {}", s.len());
                    println!("Scans:   {}", s.meta.num_scans);
                    println!("Nucleus: {}", format_axis_summary(&s.meta.axis));
                    if let Some(d) = s.meta.group_delay {
                        println!("Group Delay (GRPDLY): {d:.4} pts");
                    }
                    let m = compute_metrics(&s.real(), None);
                    println!("SNR: {:.2} dB (sigma={:.4e})", m.snr_db, m.noise_sigma);
                    print_vendor_metadata(&s.meta, vendor);
                }
                LoadedDataset::D2(s2) => {
                    println!("Dataset: {} (2D)", s2.meta.title);
                    println!("Format:  {:?}", s2.meta.format);
                    println!("Shape:   {} rows (F1) x {} cols (F2)", s2.rows, s2.cols);
                    println!("Domains: F2={:?}, F1={:?}", s2.f2_domain, s2.f1_domain);
                    println!("Scans:   {}", s2.meta.num_scans);
                    println!("F2 Axis: {}", format_axis_summary(&s2.meta.axis));
                    match &s2.meta.indirect_axis {
                        Some(f1) => println!("F1 Axis: {}", format_axis_summary(f1)),
                        None => println!("F1 Axis: unavailable"),
                    }
                    if let Some(d) = s2.meta.group_delay {
                        println!("Group Delay (GRPDLY): {d:.4} pts");
                    }
                    print_vendor_metadata(&s2.meta, vendor);
                }
            }
        }
        Commands::Process {
            input,
            remove_df,
            sf_mhz,
            carrier_ppm,
            reference_ppm,
            axis_csv,
            fill_factor,
            peak_snr,
            peak_gap,
            lb_hz,
            fft,
            auto_phase,
            baseline_lambda,
            wavelet_scale,
            cadzow_rank,
            cadzow_iters,
            out_csv,
            out_peaks,
        } => {
            let mut sig = load_from_path(&input)?.into_1d()?;
            output::validate([&input], out_csv.iter().chain(&out_peaks))?;
            if let Some(sf) = sf_mhz {
                sig.set_observe_frequency(sf)?;
            }
            if let Some(ppm) = carrier_ppm {
                if sig.domain != Domain::Time || !ppm.is_finite() {
                    return Err(
                        "--carrier-ppm requires a finite shift and a time-domain input".into(),
                    );
                }
                sig.meta.axis.carrier_ppm = ppm;
                sig.meta.axis.offset_ppm = None;
            }
            if !peak_snr.is_finite() || peak_snr < 1.0 || peak_gap == 0 {
                return Err(
                    "Use a finite --peak-snr of at least 1 and a positive --peak-gap".into(),
                );
            }
            if fill_factor.is_some() && sig.domain != Domain::Time {
                return Err("--fill-factor requires a time-domain input".into());
            }
            if sig.domain == Domain::Time
                && !fft
                && (auto_phase || baseline_lambda.is_some() || out_peaks.is_some())
            {
                return Err("Phase correction, baseline subtraction and peak export require a spectrum. Add --fft for time-domain data.".into());
            }
            if sig.domain == Domain::Frequency
                && (remove_df || lb_hz.is_some() || cadzow_rank.is_some())
            {
                return Err(
                    "--remove-df, --lb-hz and --cadzow-rank require time-domain input.".into(),
                );
            }
            if lb_hz.is_some_and(|v| !v.is_finite())
                || baseline_lambda.is_some_and(|v| !v.is_finite() || v <= 0.0)
                || wavelet_scale.is_some_and(|v| !v.is_finite() || v < 0.0)
                || cadzow_rank == Some(0)
                || cadzow_iters == 0
            {
                return Err("Expected finite parameters, positive baseline lambda, rank and iterations, and nonnegative wavelet scale.".into());
            }
            if sig.domain == Domain::Time {
                if remove_df {
                    sig = remove_digital_filter(&sig, None);
                }
                sig = dc_offset_correction(&sig, 0.15);
                if let Some(rank) = cadzow_rank {
                    sig = cadzow_denoise(
                        &sig,
                        &CadzowConfig {
                            rank,
                            iterations: cadzow_iters,
                            pencil_fraction: 0.4,
                        },
                    );
                }
                if let Some(scale) = wavelet_scale {
                    sig = wavelet_denoise(
                        &sig,
                        &WaveletConfig {
                            family: WaveletFamily::Sym4,
                            levels: 4,
                            mode: ThresholdMode::Soft,
                            threshold_scale: scale,
                        },
                    );
                }
                if let Some(lb) = lb_hz {
                    let (apod, _) = apply_apodization(
                        &sig,
                        &ApodizationConfig {
                            lb_hz: lb,
                            ..Default::default()
                        },
                    );
                    sig = apod;
                }
                if fft {
                    sig = zero_fill(&sig, 0, usize::from(fill_factor.unwrap_or(2)));
                    sig = fft_1d(&sig, true);
                }
            } else if let Some(scale) = wavelet_scale {
                sig = wavelet_denoise(
                    &sig,
                    &WaveletConfig {
                        family: WaveletFamily::Sym4,
                        levels: 4,
                        mode: ThresholdMode::Soft,
                        threshold_scale: scale,
                    },
                );
            }

            if sig.domain == Domain::Frequency && auto_phase {
                let (phased, p0, p1) = auto_phase_entropy(&sig, true);
                sig = phased;
                eprintln!("Auto-phase applied: phi0={p0:.2} deg, phi1={p1:.2} deg");
            }
            if sig.domain == Domain::Frequency
                && let Some(lam) = baseline_lambda
            {
                sig = subtract_baseline(&sig, BaselineMethod::ArPls, lam);
            }

            if let [observed, target] = reference_ppm.as_slice() {
                sig.reference_ppm(*observed, *target)?;
            }
            let peaks = (sig.domain == Domain::Frequency)
                .then(|| pick_peaks(&sig, peak_snr, peak_gap, false));
            let m = compute_metrics(&sig.real(), None);
            print!(
                "Processed {} points ({:?}) | SNR={:.2} dB",
                sig.len(),
                sig.domain,
                m.snr_db
            );
            if let Some(peaks) = &peaks {
                print!(" | Peaks={}", peaks.peaks.len());
            }
            println!();

            if let Some(csv_path) = out_csv {
                std::fs::write(
                    &csv_path,
                    if axis_csv {
                        export_axis_csv(&sig)
                    } else {
                        export_csv(&sig)
                    },
                )?;
                println!("Wrote spectrum CSV -> {}", csv_path.display());
            }
            if let (Some(pk_path), Some(peaks)) = (out_peaks, peaks) {
                std::fs::write(&pk_path, export_peaks_csv(&peaks))?;
                println!("Wrote peak list CSV -> {}", pk_path.display());
            }
        }
        Commands::Convert { input, to, output } => {
            let sig = load_from_path(&input)?.into_1d()?;
            output::validate([&input], [&output])?;
            match to {
                ExportFormat::AxisCsv => std::fs::write(&output, export_axis_csv(&sig))?,
                ExportFormat::Csv => std::fs::write(&output, export_csv(&sig))?,
                ExportFormat::Jdx => std::fs::write(&output, write_jcamp_dx(&sig))?,
                ExportFormat::Pipe => std::fs::write(&output, write_nmrpipe_1d(&sig))?,
            }
            println!("Converted {} -> {}", input.display(), output.display());
        }
        Commands::Integrate {
            input,
            from_ppm,
            to_ppm,
        } => {
            let spectrum = load_from_path(&input)?.into_1d()?;
            let area = nmr_dsp::integrated_area_ppm(&spectrum, from_ppm, to_ppm)
                .ok_or("Integration requires a frequency-domain spectrum and finite ppm limits.")?;
            println!("{area}");
        }
        Commands::Benchmark {
            preset,
            points,
            noise,
        } => {
            if points < 64 || !noise.is_finite() || noise < 0.0 {
                return Err(
                    "Benchmark requires at least 64 points and a finite, nonnegative noise level."
                        .into(),
                );
            }
            let p = match preset {
                PresetArg::Ethanol => SyntheticPreset::Ethanol,
                PresetArg::Ethylbenzene => SyntheticPreset::Ethylbenzene,
                PresetArg::TwoPeaks => SyntheticPreset::TwoPeaks,
            };
            let clean_fid = generate_synthetic_fid(p, points, 500.0, 10.0, 5.0, 0.0, 42);
            let noisy_fid = generate_synthetic_fid(p, points, 500.0, 10.0, 5.0, noise, 42);

            let clean_spec_sig = fft_1d(&clean_fid, true);
            let clean_spec = clean_spec_sig.real();
            let noisy_spec_sig = fft_1d(&noisy_fid, true);
            let noisy_spec = noisy_spec_sig.real();
            let swt_spec = wavelet_denoise(&noisy_spec_sig, &WaveletConfig::default()).real();
            let cad_fid = cadzow_denoise(
                &noisy_fid,
                &CadzowConfig {
                    rank: 16,
                    iterations: 2,
                    pencil_fraction: 0.4,
                },
            );
            let cad_spec = fft_1d(&cad_fid, true).real();

            let m_noisy = compute_metrics(&noisy_spec, Some(&clean_spec));
            let m_swt = compute_metrics(&swt_spec, Some(&clean_spec));
            let m_cad = compute_metrics(&cad_spec, Some(&clean_spec));

            println!(
                "=== NMR-READ Pure-Rust Denoising Benchmark ({p:?}, N={points}, noise={noise}) ==="
            );
            println!(
                "Noisy:   SNR={:.2} dB | RMSE={:.4} | SSIM={:.4}",
                m_noisy.snr_db,
                m_noisy.rmse.unwrap_or(0.0),
                m_noisy.ssim.unwrap_or(0.0)
            );
            println!(
                "Wavelet: SNR={:.2} dB | RMSE={:.4} | SSIM={:.4}",
                m_swt.snr_db,
                m_swt.rmse.unwrap_or(0.0),
                m_swt.ssim.unwrap_or(0.0)
            );
            println!(
                "Cadzow:  SNR={:.2} dB | RMSE={:.4} | SSIM={:.4}",
                m_cad.snr_db,
                m_cad.rmse.unwrap_or(0.0),
                m_cad.ssim.unwrap_or(0.0)
            );
        }
        Commands::Analyze2d(args) => args.run()?,
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use nmr_core::{AcquisitionParams, AxisMeta, Signal2D};

    #[test]
    fn inspect_json_keeps_indirect_axis_and_domain_first() {
        let meta = AcquisitionParams {
            indirect_axis: Some(AxisMeta {
                nucleus: "13C".into(),
                ..Default::default()
            }),
            ..Default::default()
        };
        let ds = LoadedDataset::D2(Signal2D::new(
            2,
            3,
            vec![Default::default(); 6],
            Domain::Frequency,
            Domain::Time,
            meta,
        ));
        let info = inspection_json(&ds);
        assert_eq!(info["shape"], serde_json::json!([2, 3]));
        assert_eq!(info["domains"], serde_json::json!(["Time", "Frequency"]));
        assert_eq!(info["axes"][0]["nucleus"], "13C");
        assert_eq!(info["axes"][1]["nucleus"], "1H");
        assert!(info["quality"].is_null());
    }
}

mod analytics;
mod dynamics;
mod measure;
mod output;
mod plane;
mod process;
mod publish;
mod qnmr;
mod spectral;
mod workflow;

use clap::{Parser, Subcommand, ValueEnum};
use nmr_core::{AcquisitionParams, AxisMeta, compute_metrics};
use nmr_dsp::{
    CadzowConfig, SyntheticPreset, WaveletConfig, cadzow_denoise, fft_1d, generate_synthetic_fid,
    wavelet_denoise,
};
use nmr_io::export::{export_axis_csv, export_csv};
use nmr_io::jcamp::write_jcamp_dx;
use nmr_io::pipe::{write_nmrpipe_1d, write_nmrpipe_2d};
use nmr_io::sparky::write_sparky_2d;
use nmr_io::{LoadedDataset, load_from_path};
use std::path::PathBuf;

#[derive(Parser)]
#[command(
    name = "nmr-read",
    version,
    about = "NMR-READ CLI: Multi-vendor NMR format inspector, converter, and pure-Rust analytical suite"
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
enum ConvertFormat {
    Csv,
    /// CSV with an axis metadata comment for reimport.
    AxisCsv,
    Jdx,
    Pipe,
    /// 2D little-endian NMRPipe binary plane (.ft2/.fid).
    Pipe2d,
    /// 2D big-endian Sparky UCSF tiled spectrum (.ucsf).
    Ucsf,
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
    /// Process and denoise a 1D NMR dataset (FFT, Hilbert, LP, solvent suppression, phasing, baseline, denoising)
    Process(process::Process),
    /// Convert any supported 1D/2D NMR dataset to CSV, JCAMP-DX, NMRPipe (1D/2D), or Sparky UCSF (2D)
    Convert {
        input: PathBuf,
        #[arg(long, value_enum)]
        to: ConvertFormat,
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
    /// Pick peaks on a 2D spectrum, phase-sensitive 2D FFT, volume integration, and SVG/slice exports
    #[command(name = "analyze2d")]
    Analyze2d(plane::Analyze2d),
    /// Global Spectral Deconvolution (GSD) + Lorentzian/Gaussian/Pseudo-Voigt nonlinear peak fitting
    Deconvolve(analytics::Deconvolve),
    /// Automated Hoye J-tree multiplet analysis and ACS/RSC/Angewandte/Nature journal text export
    Multiplets(analytics::Multiplets),
    /// Internal-standard quantitative NMR (qNMR) purity (%) and molar concentration (mM) assay
    Qnmr(qnmr::Qnmr),
    /// Smart solvent auto-referencing (sref) with optional lab impurity screening
    Reference(spectral::Reference),
    /// Compound and laboratory impurity spectral signature screening
    Screen(spectral::Screen),
    /// Multi-spectrum normalization, pairwise similarity matrix, and difference spectrum export
    Compare(spectral::Compare),
    /// Pseudo-2D T1 / T2 relaxation and DOSY pulsed-field-gradient diffusion analysis
    Dynamics(dynamics::Dynamics),
    /// Publication-grade vector SVG exporter for 1D and 2D NMR spectra
    #[command(name = "export-svg")]
    ExportSvg(publish::ExportSvg),
    /// One-click self-contained analytical NMR report generator (HTML5, Markdown, JSON)
    Report(publish::Report),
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
        "solvent": meta.solvent, "quadrature_mode": meta.quadrature_mode,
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

fn run_inspect(path: PathBuf, json: bool, vendor: bool) -> Result<(), Box<dyn std::error::Error>> {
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
    Ok(())
}

fn run_convert(
    input: PathBuf,
    to: ConvertFormat,
    output: PathBuf,
) -> Result<(), Box<dyn std::error::Error>> {
    output::validate([&input], [&output])?;
    let ds = load_from_path(&input)?;
    match to {
        ConvertFormat::AxisCsv => std::fs::write(&output, export_axis_csv(&ds.into_1d()?))?,
        ConvertFormat::Csv => std::fs::write(&output, export_csv(&ds.into_1d()?))?,
        ConvertFormat::Jdx => std::fs::write(&output, write_jcamp_dx(&ds.into_1d()?))?,
        ConvertFormat::Pipe => std::fs::write(&output, write_nmrpipe_1d(&ds.into_1d()?))?,
        ConvertFormat::Pipe2d => {
            let LoadedDataset::D2(sig2) = ds else {
                return Err("convert --to pipe2d requires a 2D dataset.".into());
            };
            std::fs::write(&output, write_nmrpipe_2d(&sig2)?)?;
        }
        ConvertFormat::Ucsf => {
            let LoadedDataset::D2(sig2) = ds else {
                return Err("convert --to ucsf requires a 2D dataset.".into());
            };
            std::fs::write(&output, write_sparky_2d(&sig2)?)?;
        }
    }
    println!("Converted {} -> {}", input.display(), output.display());
    Ok(())
}

fn run_benchmark(
    preset: PresetArg,
    points: usize,
    noise: f64,
) -> Result<(), Box<dyn std::error::Error>> {
    if points < 64 || !noise.is_finite() || noise < 0.0 {
        return Err(
            "Benchmark requires at least 64 points and a finite, nonnegative noise level.".into(),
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

    println!("=== NMR-READ Pure-Rust Denoising Benchmark ({p:?}, N={points}, noise={noise}) ===");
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
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Run(options) => options.run()?,
        Commands::Quantify(options) => options.run()?,
        Commands::Inspect { path, json, vendor } => run_inspect(path, json, vendor)?,
        Commands::Process(options) => options.run()?,
        Commands::Convert { input, to, output } => run_convert(input, to, output)?,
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
        } => run_benchmark(preset, points, noise)?,
        Commands::Analyze2d(args) => args.run()?,
        Commands::Deconvolve(args) => args.run()?,
        Commands::Multiplets(args) => args.run()?,
        Commands::Qnmr(args) => args.run()?,
        Commands::Reference(args) => args.run()?,
        Commands::Screen(args) => args.run()?,
        Commands::Compare(args) => args.run()?,
        Commands::Dynamics(args) => args.run()?,
        Commands::ExportSvg(args) => args.run()?,
        Commands::Report(args) => args.run()?,
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use nmr_core::{AcquisitionParams, AxisMeta, Domain, Signal2D};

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

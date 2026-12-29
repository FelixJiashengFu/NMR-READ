use clap::{Args, ValueEnum};
use nmr_core::{
    AcquisitionParams, AxisMeta, Domain, DynamicsModel, Pseudo2DAxisKind, Signal1D, Signal2D,
    SvgOptions,
};
use nmr_dsp::contour::{ContourOptions, extract_contours_2d};
use nmr_dsp::fft_1d;
use nmr_dsp::plane::{Axis, Projection, projection};
use nmr_dsp::relaxation::{
    analyze_pseudo_2d, build_dosy_2d_pseudo_spectrum, generate_synthetic_dosy_array,
    generate_synthetic_t1_array, generate_synthetic_t2_array,
};
use nmr_io::{LoadedDataset, export_svg_2d, load_from_path};
use std::{error::Error, fmt::Write as _, fs, path::PathBuf};

#[derive(Clone, Copy, ValueEnum)]
pub(crate) enum DynamicsModelArg {
    T1Ir,
    T1Sr,
    T2,
    DosyMono,
    DosyLed,
    DosyDste,
}

impl From<DynamicsModelArg> for DynamicsModel {
    fn from(arg: DynamicsModelArg) -> Self {
        match arg {
            DynamicsModelArg::T1Ir => Self::T1InversionRecovery,
            DynamicsModelArg::T1Sr => Self::T1SaturationRecovery,
            DynamicsModelArg::T2 => Self::T2Cpmg,
            DynamicsModelArg::DosyMono => Self::DosyMonopolar,
            DynamicsModelArg::DosyLed => Self::DosyBipolarLed,
            DynamicsModelArg::DosyDste => Self::DosyDstebpgp3s,
        }
    }
}

#[derive(Clone, Copy, ValueEnum)]
pub(crate) enum SyntheticDynamicsArg {
    T1,
    T2,
    Dosy,
}

#[derive(Args)]
pub(crate) struct Dynamics {
    /// Pseudo-2D NMR dataset (e.g. Bruker ser/2rr with vdlist/vclist/difflist).
    #[arg(required_unless_present = "synthetic", conflicts_with = "synthetic")]
    input: Option<PathBuf>,
    /// Relaxation or diffusion model to fit across the arrayed indirect axis.
    #[arg(long, value_enum)]
    model: Option<DynamicsModelArg>,
    /// Generate a built-in synthetic pseudo-2D dataset when no input path is given.
    #[arg(long, value_enum)]
    synthetic: Option<SyntheticDynamicsArg>,
    /// Measured seconds per loop for an uncalibrated counter list (e.g. Bruker vclist).
    #[arg(long, requires = "input")]
    loop_time_s: Option<f64>,
    /// Comma-separated chemical shifts (ppm) to track; auto-picks peaks if omitted.
    #[arg(long, value_name = "PPM1,PPM2,...", allow_hyphen_values = true)]
    peaks: Option<String>,
    /// Export reconstructed 2D HR-DOSY pseudo-spectrum matrix as CSV.
    #[arg(long)]
    out_dosy_csv: Option<PathBuf>,
    /// Export reconstructed 2D HR-DOSY pseudo-spectrum contour plot as SVG.
    #[arg(long)]
    out_dosy_svg: Option<PathBuf>,
    /// Print DynamicsFitResult as JSON.
    #[arg(long)]
    json: bool,
}

fn parse_peak_list(raw: &str) -> Result<Vec<f64>, Box<dyn Error>> {
    let mut out = Vec::new();
    for tok in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let v: f64 = tok
            .parse()
            .map_err(|_| format!("Invalid ppm value '{tok}' in --peaks"))?;
        if !v.is_finite() {
            return Err("All --peaks ppm values must be finite.".into());
        }
        out.push(v);
    }
    if out.is_empty() {
        return Err("Provide at least one finite shift for --peaks or omit the option.".into());
    }
    Ok(out)
}

fn fft_rows_f2_only(sig: &Signal2D) -> Signal2D {
    let mut out_data = Vec::with_capacity(sig.data.len());
    for r in 0..sig.rows {
        let mut row_meta = sig.meta.clone();
        row_meta.indirect_axis = None;
        let row_sig = Signal1D::new(sig.row(r).to_vec(), Domain::Time, row_meta);
        let spec = fft_1d(&row_sig, true);
        out_data.extend_from_slice(&spec.data);
    }
    Signal2D::new(
        sig.rows,
        sig.cols,
        out_data,
        Domain::Frequency,
        sig.f1_domain,
        sig.meta.clone(),
    )
}

fn is_dosy_model(model: DynamicsModel) -> bool {
    matches!(
        model,
        DynamicsModel::DosyMonopolar
            | DynamicsModel::DosyBipolarLed
            | DynamicsModel::DosyDstebpgp3s
    )
}

fn format_dosy_csv(dosy: &nmr_core::DosySpectrum2D) -> String {
    let mut out = String::with_capacity(dosy.rows * dosy.cols * 8);
    out.push_str("log10_d_m2_s");
    for &ppm in &dosy.f2_ppm {
        let _ = write!(out, ",{ppm:.4}");
    }
    out.push('\n');
    for r in 0..dosy.rows {
        let _ = write!(out, "{:.5}", dosy.log10_d_axis[r]);
        let row = &dosy.matrix[r * dosy.cols..(r + 1) * dosy.cols];
        for &val in row {
            let _ = write!(out, ",{val:.6e}");
        }
        out.push('\n');
    }
    out
}

fn render_dosy_svg(
    src: &Signal2D,
    dosy: &nmr_core::DosySpectrum2D,
) -> Result<String, Box<dyn Error>> {
    let log_min = dosy.log10_d_axis.first().copied().unwrap_or(-11.0);
    let log_max = dosy.log10_d_axis.last().copied().unwrap_or(-8.0);
    let span =
        (log_max - log_min).abs() * dosy.rows as f64 / dosy.rows.saturating_sub(1).max(1) as f64;
    // Flip rows so row 0 is highest log10(D) (matching descending indirect AxisMeta)
    let meta = AcquisitionParams {
        title: format!("{} — 2D HR-DOSY", src.meta.title),
        axis: src.meta.axis.clone(),
        indirect_axis: Some(AxisMeta {
            nucleus: "log10(D)".into(),
            spectrometer_freq_mhz: 1.0,
            spectral_width_hz: span,
            offset_ppm: Some(log_max),
            carrier_ppm: 0.5 * (log_min + log_max),
        }),
        ..Default::default()
    };
    let mut plane = Signal2D::new(
        dosy.rows,
        dosy.cols,
        vec![Default::default(); dosy.rows * dosy.cols],
        Domain::Frequency,
        Domain::Frequency,
        meta,
    );
    for (out_r, src_r) in (0..dosy.rows).rev().enumerate() {
        for c in 0..dosy.cols {
            plane.data[out_r * dosy.cols + c].re = dosy.matrix[src_r * dosy.cols + c];
        }
    }
    let contours = extract_contours_2d(
        &plane,
        &ContourOptions {
            base_fraction: 0.05,
            level_factor: 1.4,
            num_levels: 10,
            positive: true,
            negative: false,
            use_magnitude: false,
        },
    )?;
    let f2_proj = projection(&plane, Axis::F2, Projection::MaxMagnitude)?.real();
    Ok(export_svg_2d(
        &plane,
        &contours,
        &SvgOptions::default(),
        None,
        Some(&f2_proj),
        None,
    ))
}

impl Dynamics {
    pub(crate) fn run(self) -> Result<(), Box<dyn Error>> {
        crate::output::validate(
            self.input.iter(),
            self.out_dosy_csv.iter().chain(&self.out_dosy_svg),
        )?;

        let mut sig = if let Some(syn) = self.synthetic {
            match syn {
                SyntheticDynamicsArg::T1 => generate_synthetic_t1_array(),
                SyntheticDynamicsArg::T2 => generate_synthetic_t2_array(),
                SyntheticDynamicsArg::Dosy => generate_synthetic_dosy_array(),
            }
        } else {
            let path = self
                .input
                .as_ref()
                .ok_or("Provide a pseudo-2D input path or --synthetic t1|t2|dosy.")?;
            let LoadedDataset::D2(s2) = load_from_path(path)? else {
                return Err("dynamics requires a pseudo-2D dataset.".into());
            };
            s2
        };

        if let Some(seconds) = self.loop_time_s {
            let counts = sig
                .meta
                .pseudo_2d
                .as_mut()
                .filter(|a| a.kind == Pseudo2DAxisKind::LoopCount)
                .ok_or("--loop-time-s only applies to a loop-count schedule.")?;
            if !seconds.is_finite() || seconds <= 0.0 {
                return Err("--loop-time-s must be finite and positive.".into());
            }
            counts.tau_s = Some(seconds);
        }
        if sig.f2_domain == Domain::Time {
            sig = fft_rows_f2_only(&sig);
        }

        let model = match self.model {
            Some(m) => m.into(),
            None => match self.synthetic {
                Some(SyntheticDynamicsArg::T1) => DynamicsModel::T1InversionRecovery,
                Some(SyntheticDynamicsArg::T2) => DynamicsModel::T2Cpmg,
                Some(SyntheticDynamicsArg::Dosy) => DynamicsModel::DosyBipolarLed,
                None => match sig.meta.pseudo_2d.as_ref().map(|p| &p.kind) {
                    Some(Pseudo2DAxisKind::LoopCount) => DynamicsModel::T2Cpmg,
                    Some(Pseudo2DAxisKind::GradientTm) => match sig.meta.pseudo_2d.as_ref().and_then(|a| a.dosy_sequence) {
                        Some(nmr_core::DosySequence::Monopolar) => DynamicsModel::DosyMonopolar,
                        Some(nmr_core::DosySequence::Dstebpgp3s) => DynamicsModel::DosyDstebpgp3s,
                        Some(nmr_core::DosySequence::BipolarLed) => DynamicsModel::DosyBipolarLed,
                        None => return Err("Unknown DOSY pulse sequence. Specify --model dosy-mono, dosy-led or dosy-dste.".into()),
                    },
                    _ => DynamicsModel::T1InversionRecovery,
                },
            },
        };

        let peak_ppms = match &self.peaks {
            Some(raw) => parse_peak_list(raw)?,
            None => Vec::new(),
        };
        let fit = analyze_pseudo_2d(&sig, model, &peak_ppms, 2)?;

        if self.out_dosy_csv.is_some() || self.out_dosy_svg.is_some() {
            if !is_dosy_model(model) {
                return Err("--out-dosy-csv and --out-dosy-svg require a DOSY model.".into());
            }
            let (mut lo_log, mut hi_log) = (-11.0_f64, -8.0_f64);
            for c in &fit.curves {
                if c.primary_value > 0.0 && c.primary_value.is_finite() {
                    let ld = c.primary_value.log10();
                    lo_log = lo_log.min((ld - 0.5).floor());
                    hi_log = hi_log.max((ld + 0.5).ceil());
                }
            }
            let dosy = build_dosy_2d_pseudo_spectrum(&sig, &fit, lo_log, hi_log, 64)?;
            if let Some(csv_path) = &self.out_dosy_csv {
                fs::write(csv_path, format_dosy_csv(&dosy))?;
            }
            if let Some(svg_path) = &self.out_dosy_svg {
                fs::write(svg_path, render_dosy_svg(&sig, &dosy)?)?;
            }
        }

        if self.json {
            println!("{}", serde_json::to_string_pretty(&fit)?);
        } else {
            println!(
                "Dynamics Fit ({:?}) | {} curve(s) | unit={}",
                fit.model,
                fit.curves.len(),
                fit.primary_unit
            );
            println!("   δ (ppm)  Label    Amplitude         Value ± Error        R²");
            for c in &fit.curves {
                println!(
                    "{:10.3}  {:<6} {:12.4e}  {:10.4e} ± {:8.2e}  {:.5}",
                    c.ppm,
                    c.label.as_deref().unwrap_or(""),
                    c.amplitude,
                    c.primary_value,
                    c.primary_error,
                    c.r_squared
                );
            }
        }
        Ok(())
    }
}

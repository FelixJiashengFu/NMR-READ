use clap::{Args, ValueEnum};
use nmr_core::{
    Domain, JournalFormat, JournalStyle, LineshapeKind, Nucleus, QnmrAnalyte, QnmrStandard,
    Signal1D, SvgOptions, estimate_noise_sigma, parse_solvent_id,
};
use nmr_dsp::deconv::{GsdOptions, deconvolve_1d};
use nmr_dsp::multiplet::{
    MultipletOptions, analyze_multiplets_from_signal, format_multiplet_report,
};
use nmr_dsp::qnmr::compute_qnmr;
use nmr_dsp::solvents::find_impurity_overlaps;
use nmr_io::{
    export_deconv_csv, export_multiplets_csv, export_qnmr_json, export_svg_1d, load_from_path,
};
use std::{error::Error, fs, path::PathBuf};

#[derive(Clone, Copy, ValueEnum)]
pub(crate) enum ShapeArg {
    Lorentzian,
    Gaussian,
    PseudoVoigt,
}

#[derive(Clone, Copy, ValueEnum)]
pub(crate) enum JournalStyleArg {
    Acs,
    Rsc,
    Angewandte,
    Nature,
}

impl From<JournalStyleArg> for JournalStyle {
    fn from(arg: JournalStyleArg) -> Self {
        match arg {
            JournalStyleArg::Acs => Self::Acs,
            JournalStyleArg::Rsc => Self::Rsc,
            JournalStyleArg::Angewandte => Self::Angewandte,
            JournalStyleArg::Nature => Self::Nature,
        }
    }
}

#[derive(Clone, Copy, ValueEnum)]
pub(crate) enum JournalFormatArg {
    Text,
    Md,
    Latex,
}

impl From<JournalFormatArg> for JournalFormat {
    fn from(arg: JournalFormatArg) -> Self {
        match arg {
            JournalFormatArg::Text => Self::PlainText,
            JournalFormatArg::Md => Self::Markdown,
            JournalFormatArg::Latex => Self::Latex,
        }
    }
}

#[derive(Args)]
pub(crate) struct Deconvolve {
    /// Frequency-domain 1D NMR spectrum.
    input: PathBuf,
    /// Lineshape model for Levenberg-Marquardt fitting.
    #[arg(long, value_enum, default_value_t = ShapeArg::PseudoVoigt)]
    shape: ShapeArg,
    /// Minimum signal-to-noise ratio for GSD peak detection.
    #[arg(long, default_value_t = 5.0)]
    snr: f64,
    /// Disable hidden inflection-shoulder detection.
    #[arg(long)]
    no_shoulders: bool,
    /// Maximum number of peaks to retain and fit.
    #[arg(long, default_value_t = 128)]
    max_peaks: usize,
    /// Export fitted component table to CSV.
    #[arg(long)]
    out_csv: Option<PathBuf>,
    /// Export publication SVG showing spectrum, individual components, and sum curve.
    #[arg(long)]
    out_svg: Option<PathBuf>,
    /// Print full DeconvResult as pretty JSON.
    #[arg(long)]
    json: bool,
}

impl Deconvolve {
    pub(crate) fn run(self) -> Result<(), Box<dyn Error>> {
        let sig = load_from_path(&self.input)?.into_1d()?;
        crate::output::validate([&self.input], self.out_csv.iter().chain(&self.out_svg))?;
        let opts = GsdOptions {
            snr_threshold: self.snr,
            detect_shoulders: !self.no_shoulders,
            lineshape: match self.shape {
                ShapeArg::Lorentzian => LineshapeKind::Lorentzian,
                ShapeArg::Gaussian => LineshapeKind::Gaussian,
                ShapeArg::PseudoVoigt => LineshapeKind::PseudoVoigt,
            },
            max_peaks: self.max_peaks.max(1),
            ..Default::default()
        };
        let result = deconvolve_1d(&sig, &opts)?;

        if let Some(csv_path) = &self.out_csv {
            fs::write(csv_path, export_deconv_csv(&result))?;
        }
        if let Some(svg_path) = &self.out_svg {
            let svg = export_svg_1d(
                &sig,
                &SvgOptions::default(),
                None,
                None,
                None,
                Some(&result),
            );
            fs::write(svg_path, svg)?;
        }
        if self.json {
            println!("{}", serde_json::to_string_pretty(&result)?);
        } else {
            println!(
                "Deconvolved {} peaks | R²={:.5} | RMSE={:.4e} | red-chi2={:.3} | iters={}",
                result.peaks.len(),
                result.r_squared,
                result.rmse,
                result.reduced_chi2,
                result.iterations
            );
            println!("   δ (ppm)     Height   FWHM (Hz)      η        Area  Shape");
            for p in &result.peaks {
                println!(
                    "{:10.4} {:10.3e} {:10.2} {:6.2} {:11.3e}  {:?}",
                    p.ppm, p.height, p.fwhm_hz, p.lorentzian_fraction, p.area, p.kind
                );
            }
        }
        Ok(())
    }
}

#[derive(Args)]
pub(crate) struct Multiplets {
    /// Frequency-domain 1D NMR spectrum.
    input: PathBuf,
    /// Target journal style for experimental text string.
    #[arg(long, value_enum, default_value_t = JournalStyleArg::Acs)]
    style: JournalStyleArg,
    /// Output text markup format.
    #[arg(long, value_enum, default_value_t = JournalFormatArg::Text)]
    format: JournalFormatArg,
    /// Solvent label for journal header (defaults to dataset metadata).
    #[arg(long)]
    solvent: Option<String>,
    /// Maximum scalar coupling J (Hz) when grouping lines into multiplets.
    #[arg(long, default_value_t = 18.0)]
    max_j: f64,
    /// Export multiplet table to CSV.
    #[arg(long)]
    out_csv: Option<PathBuf>,
    /// Print MultipletReport as JSON.
    #[arg(long)]
    json: bool,
}

impl Multiplets {
    pub(crate) fn run(self) -> Result<(), Box<dyn Error>> {
        let sig = load_from_path(&self.input)?.into_1d()?;
        crate::output::validate([&self.input], self.out_csv.iter())?;
        let opts = MultipletOptions {
            max_j_hz: self.max_j,
            ..Default::default()
        };
        let multiplets = analyze_multiplets_from_signal(&sig, &opts)?;
        let solvent = self.solvent.or_else(|| sig.meta.solvent.clone());
        let report = format_multiplet_report(
            &multiplets,
            &sig.meta.axis.nucleus,
            sig.meta.axis.spectrometer_freq_mhz,
            solvent.as_deref(),
            self.style.into(),
            self.format.into(),
        );
        if let Some(csv_path) = &self.out_csv {
            fs::write(csv_path, export_multiplets_csv(&report.multiplets))?;
        }
        if self.json {
            println!("{}", serde_json::to_string_pretty(&report)?);
        } else {
            println!("{}", report.text);
        }
        Ok(())
    }
}

fn parse_ppm_pair(raw: &str) -> Result<(f64, f64), String> {
    let Some((a, b)) = raw.split_once(':') else {
        return Err("Expected HIGH:LOW ppm range, e.g. --analyte-region 4.2:4.0".into());
    };
    let hi: f64 = a.trim().parse().map_err(|_| "Invalid HIGH ppm value")?;
    let lo: f64 = b.trim().parse().map_err(|_| "Invalid LOW ppm value")?;
    if !hi.is_finite() || !lo.is_finite() {
        return Err("Region bounds must be finite ppm values".into());
    }
    Ok((hi.max(lo), hi.min(lo)))
}

fn region_peak_snr(sig: &Signal1D, ppm_hi: f64, ppm_lo: f64, sigma: f64) -> Option<f64> {
    if sigma <= 0.0 || !sigma.is_finite() {
        return None;
    }
    let xs = sig.x_axis_ppm();
    let max_val = xs
        .iter()
        .zip(&sig.data)
        .filter(|&(&ppm, _)| ppm >= ppm_lo && ppm <= ppm_hi)
        .map(|(_, c)| c.re.abs())
        .fold(0.0_f64, f64::max);
    (max_val > 0.0).then_some(max_val / sigma)
}

#[derive(Args)]
pub(crate) struct Qnmr {
    /// Phased, baseline-corrected frequency-domain 1D spectrum.
    input: PathBuf,
    /// Downfield bound (ppm) of internal standard resonance.
    #[arg(long, allow_negative_numbers = true)]
    std_from: f64,
    /// Upfield bound (ppm) of internal standard resonance.
    #[arg(long, allow_negative_numbers = true)]
    std_to: f64,
    /// Molar mass of internal standard (g/mol).
    #[arg(long)]
    std_mw: f64,
    /// Weighed mass of internal standard (mg).
    #[arg(long)]
    std_mass: f64,
    /// Certified purity fraction of standard in (0, 1] (or percent in (1, 100]).
    #[arg(long, default_value_t = 0.999)]
    std_purity: f64,
    /// Number of equivalent protons in the internal standard resonance.
    #[arg(long)]
    std_h: f64,
    /// Analyte integration window HIGH:LOW in ppm (repeatable).
    #[arg(long = "analyte-region", value_name = "HIGH:LOW", value_parser = parse_ppm_pair, required = true)]
    analyte_regions: Vec<(f64, f64)>,
    /// Molar mass of analyte (g/mol).
    #[arg(long)]
    analyte_mw: f64,
    /// Weighed analyte sample mass (mg) for mass-% purity calculation.
    #[arg(long)]
    analyte_mass: Option<f64>,
    /// NMR solution volume (mL) for molar concentration (mM) calculation.
    #[arg(long)]
    analyte_volume: Option<f64>,
    /// Equivalent protons per analyte region (provide once for all regions or once per region).
    #[arg(long = "analyte-h", required = true)]
    analyte_h: Vec<f64>,
    /// Optional solvent name for USP impurity-overlap auditing.
    #[arg(long)]
    solvent: Option<String>,
    /// Print QnmrResult as JSON.
    #[arg(long)]
    json: bool,
}

impl Qnmr {
    pub(crate) fn run(self) -> Result<(), Box<dyn Error>> {
        let sig = load_from_path(&self.input)?.into_1d()?;
        if sig.domain != Domain::Frequency {
            return Err("qnmr requires a frequency-domain 1D spectrum.".into());
        }
        if self.analyte_h.len() != 1 && self.analyte_h.len() != self.analyte_regions.len() {
            return Err("Pass --analyte-h once or once per --analyte-region.".into());
        }
        let purity_fraction = if self.std_purity > 1.0 && self.std_purity <= 100.0 {
            self.std_purity / 100.0
        } else {
            self.std_purity
        };
        let sigma = estimate_noise_sigma(&sig.real());
        let std_hi = self.std_from.max(self.std_to);
        let std_lo = self.std_from.min(self.std_to);
        let std_area = nmr_dsp::integrated_area_ppm(&sig, std_hi, std_lo)
            .ok_or("Failed to integrate internal standard region.")?;
        let std_spec = QnmrStandard {
            name: "Internal Standard".into(),
            mw_g_mol: self.std_mw,
            mass_mg: self.std_mass,
            purity_fraction,
            proton_count: self.std_h,
            integral: std_area,
            snr: region_peak_snr(&sig, std_hi, std_lo, sigma),
            mass_rel_uncertainty: 0.002,
            purity_rel_uncertainty: 0.001,
        };

        let mut analytes = Vec::with_capacity(self.analyte_regions.len());
        for (idx, &(hi, lo)) in self.analyte_regions.iter().enumerate() {
            let area = nmr_dsp::integrated_area_ppm(&sig, hi, lo)
                .ok_or_else(|| format!("Failed to integrate analyte region {hi}:{lo}"))?;
            let nh = if self.analyte_h.len() == 1 {
                self.analyte_h[0]
            } else {
                self.analyte_h[idx]
            };
            analytes.push(QnmrAnalyte {
                name: format!("Analyte R{}", idx + 1),
                mw_g_mol: self.analyte_mw,
                mass_mg: self.analyte_mass,
                volume_ml: self.analyte_volume,
                proton_count: nh,
                integral: area,
                ppm_high: Some(hi),
                ppm_low: Some(lo),
                snr: region_peak_snr(&sig, hi, lo, sigma),
            });
        }

        let solv_name = self.solvent.or_else(|| sig.meta.solvent.clone());
        let overlaps = solv_name
            .as_deref()
            .and_then(parse_solvent_id)
            .map(|sid| {
                let nuc = Nucleus::parse(&sig.meta.axis.nucleus);
                find_impurity_overlaps(&self.analyte_regions, sid, &nuc, 0.05)
            })
            .unwrap_or_default();

        let result = compute_qnmr(&std_spec, &analytes, &overlaps)?;
        if self.json {
            println!("{}", export_qnmr_json(&result)?);
        } else {
            if let Some(p) = result.purity_percent {
                let u = result.purity_uncertainty_percent.unwrap_or(0.0);
                println!("Purity:        {p:.2} ± {u:.2} % w/w");
            }
            if let Some(c) = result.concentration_mm {
                let u = result.concentration_uncertainty_mm.unwrap_or(0.0);
                println!("Concentration: {c:.3} ± {u:.3} mM");
            }
            println!("Molar Ratio:   {:.4}", result.molar_ratio);
            for w in &result.warnings {
                println!("WARNING [{}]: {}", w.code, w.message);
            }
        }
        Ok(())
    }
}

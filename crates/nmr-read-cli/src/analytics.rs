use clap::{Args, ValueEnum};
use nmr_core::{JournalFormat, JournalStyle, LineshapeKind, SvgOptions};
use nmr_dsp::deconv::{GsdOptions, deconvolve_1d};
use nmr_dsp::multiplet::{
    MultipletOptions, analyze_multiplets_from_signal, format_multiplet_report,
};
use nmr_io::{export_deconv_csv, export_multiplets_csv, export_svg_1d, load_from_path};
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
    /// Observing frequency for Hz measurements when not included in the spectrum.
    #[arg(long)]
    sf_mhz: Option<f64>,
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
        let mut sig = load_from_path(&self.input)?.into_1d()?;
        if let Some(sf) = self.sf_mhz {
            sig.set_observe_frequency(sf)?;
        }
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
    /// Observing frequency for Hz measurements when not included in the spectrum.
    #[arg(long)]
    sf_mhz: Option<f64>,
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
        let mut sig = load_from_path(&self.input)?.into_1d()?;
        if let Some(sf) = self.sf_mhz {
            sig.set_observe_frequency(sf)?;
        }
        crate::output::validate([&self.input], self.out_csv.iter())?;
        if !self.max_j.is_finite() || self.max_j <= 0.0 {
            return Err("--max-j must be a finite positive coupling in Hz.".into());
        }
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

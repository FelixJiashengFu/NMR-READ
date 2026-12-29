use clap::{Args, ValueEnum};
use nmr_core::{Domain, Signal1D, SvgOptions, compute_metrics, parse_solvent_id};
use nmr_dsp::{
    ApodizationConfig, BaselineMethod, CadzowConfig, LpDirection, LpMethod, LpOptions, RootFixMode,
    SolventKernel, SolventSuppressMethod, ThresholdMode, WaveletConfig, WaveletFamily, WindowType,
    apply_apodization, auto_phase_entropy, cadzow_denoise, dc_offset_correction, fft_1d,
    hilbert_reconstruct, ifft_1d, linear_predict_1d, phase_correct, pick_peaks,
    remove_digital_filter, savitzky_golay_smooth, solvents::auto_reference_solvent,
    subtract_baseline, suppress_solvent, topspin_sine_bell, wavelet_denoise, zero_fill,
};
use nmr_io::export::{export_axis_csv, export_csv, export_peaks_csv};
use nmr_io::{export_svg_1d, load_from_path};
use std::{error::Error, fs, path::PathBuf};

#[derive(Clone, Copy, ValueEnum)]
pub(crate) enum WindowArg {
    Em,
    Lg,
    Sine,
    Qsine,
    Hanning,
    Hamming,
    Traf,
    Trafs,
}

#[derive(Clone, Copy, ValueEnum)]
pub(crate) enum LpMethodArg {
    Burg,
    Svd,
    Tls,
}

#[derive(Clone, Copy, ValueEnum)]
pub(crate) enum LpDirectionArg {
    Forward,
    Backward,
    Mirror,
}

#[derive(Clone, Copy, ValueEnum)]
pub(crate) enum SolventSuppressArg {
    TdSine,
    TdBoxcar,
    TdGauss,
    Whittaker,
    Hlsvd,
}

#[derive(Clone, Copy, ValueEnum)]
pub(crate) enum BaselineMethodArg {
    Arpls,
    Airpls,
    Bernstein,
    Poly,
}

#[derive(Args)]
pub(crate) struct Process {
    input: PathBuf,
    #[arg(long)]
    remove_df: bool,
    /// Preserve the FID DC level instead of subtracting the mean of its last 15%.
    #[arg(long)]
    no_dc: bool,
    /// Apply unit rather than half weight at t=0 (initial point already corrected).
    #[arg(long, requires = "fft")]
    keep_first_point: bool,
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
    /// Explicit zero-fill target length in complex points (TopSpin SI).
    #[arg(long)]
    zf_target: Option<usize>,
    /// Override the SNR threshold for peak picking.
    #[arg(long, default_value_t = 5.0)]
    peak_snr: f64,
    /// Minimum separation of picked peaks, in samples.
    #[arg(long, default_value_t = 4)]
    peak_gap: usize,
    /// Time-domain apodization window function.
    #[arg(long, value_enum)]
    window: Option<WindowArg>,
    /// Line broadening in Hz (alias: --lb).
    #[arg(long = "lb-hz", alias = "lb", allow_negative_numbers = true)]
    lb_hz: Option<f64>,
    /// Gaussian fraction [0..1] for Lorentz-to-Gauss (--window lg).
    #[arg(long, default_value_t = 0.15)]
    gb: f64,
    /// TopSpin SSB shift parameter for --window sine|qsine (default 2 = cos-bell).
    #[arg(long, default_value_t = 2.0)]
    ssb: f64,
    /// Linear prediction algorithm (burg, svd, tls) on time-domain FID.
    #[arg(long, value_enum)]
    lp_method: Option<LpMethodArg>,
    /// Linear prediction direction (forward, backward, mirror).
    #[arg(long, value_enum, default_value_t = LpDirectionArg::Forward)]
    lp_direction: LpDirectionArg,
    /// Linear prediction AR model order.
    #[arg(long, default_value_t = 16)]
    lp_order: usize,
    /// Number of complex FID points to predict.
    #[arg(long, default_value_t = 64)]
    lp_predict: usize,
    /// Solvent suppression method (time-domain filter, Whittaker gap, or HLSVD).
    #[arg(long, value_enum)]
    suppress_solvent: Option<SolventSuppressArg>,
    /// Solvent center shift in ppm (used by solvent suppression).
    #[arg(long, allow_negative_numbers = true)]
    solvent_ppm: Option<f64>,
    /// Solvent band half-width (ppm for Whittaker, Hz for HLSVD, points for TD filters).
    #[arg(long)]
    solvent_width: Option<f64>,
    #[arg(long, default_value_t = false)]
    fft: bool,
    /// Reconstruct missing imaginary spectrum via Hilbert transform (for real-only 1r/CSV/JCAMP).
    #[arg(long, default_value_t = false)]
    hilbert: bool,
    /// Apply inverse FFT (Frequency -> Time) at the end of spectral processing.
    #[arg(long, default_value_t = false)]
    ifft: bool,
    #[arg(long, default_value_t = false)]
    auto_phase: bool,
    /// Manual zero-order phase correction in degrees.
    #[arg(long, allow_negative_numbers = true)]
    phi0: Option<f64>,
    /// Manual first-order phase correction in degrees.
    #[arg(long, allow_negative_numbers = true)]
    phi1: Option<f64>,
    /// Pivot chemical shift in ppm for manual phase correction (default: center).
    #[arg(long, allow_negative_numbers = true)]
    pivot_ppm: Option<f64>,
    /// Baseline correction stiffness (lambda for arPLS/airPLS) or degree fallback.
    #[arg(long)]
    baseline_lambda: Option<f64>,
    /// Baseline estimation algorithm (arpls, airpls, bernstein, poly).
    #[arg(long, value_enum)]
    baseline_method: Option<BaselineMethodArg>,
    /// Polynomial/Bernstein degree for --baseline-method bernstein|poly.
    #[arg(long, default_value_t = 5)]
    bernstein_degree: usize,
    /// Smart solvent auto-referencing (e.g. cdcl3, dmso, d2o, meod, tms).
    #[arg(long)]
    auto_ref: Option<String>,
    /// Savitzky-Golay smoothing window width (samples, >= 3).
    #[arg(long)]
    sg_window: Option<usize>,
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
    /// Export publication vector SVG of the processed 1D signal.
    #[arg(long)]
    out_svg: Option<PathBuf>,
}

impl Process {
    pub(crate) fn run(self) -> Result<(), Box<dyn Error>> {
        let mut sig = load_from_path(&self.input)?.into_1d()?;
        crate::output::validate(
            [&self.input],
            self.out_csv
                .iter()
                .chain(&self.out_peaks)
                .chain(&self.out_svg),
        )?;
        self.validate_inputs(&mut sig)?;

        let started_time = sig.domain == Domain::Time;
        if started_time {
            sig = self.run_time_stage(sig)?;
        }
        if sig.domain == Domain::Frequency {
            sig = self.run_freq_stage(sig, started_time)?;
        }
        if self.ifft {
            if sig.domain != Domain::Frequency {
                return Err("--ifft requires a frequency-domain spectrum.".into());
            }
            sig = ifft_1d(&sig);
        }

        let peaks = (sig.domain == Domain::Frequency)
            .then(|| pick_peaks(&sig, self.peak_snr, self.peak_gap, false));
        let m = compute_metrics(&sig.real(), None);
        print!(
            "Processed {} points ({:?}) | SNR={:.2} dB",
            sig.len(),
            sig.domain,
            m.snr_db
        );
        if let Some(pks) = &peaks {
            print!(" | Peaks={}", pks.peaks.len());
        }
        println!();

        if let Some(csv_path) = &self.out_csv {
            let text = if self.axis_csv {
                export_axis_csv(&sig)
            } else {
                export_csv(&sig)
            };
            fs::write(csv_path, text)?;
            println!("Wrote spectrum CSV -> {}", csv_path.display());
        }
        if let (Some(pk_path), Some(pks)) = (&self.out_peaks, &peaks) {
            fs::write(pk_path, export_peaks_csv(pks))?;
            println!("Wrote peak list CSV -> {}", pk_path.display());
        }
        if let Some(svg_path) = &self.out_svg {
            let svg = export_svg_1d(
                &sig,
                &SvgOptions::default(),
                peaks.as_ref().map(|p| p.peaks.as_slice()),
                None,
                None,
                None,
            );
            fs::write(svg_path, svg)?;
            println!("Wrote spectrum SVG -> {}", svg_path.display());
        }
        Ok(())
    }

    fn validate_inputs(&self, sig: &mut Signal1D) -> Result<(), Box<dyn Error>> {
        if let Some(sf) = self.sf_mhz {
            sig.set_observe_frequency(sf)?;
        }
        if let Some(ppm) = self.carrier_ppm {
            if sig.domain != Domain::Time || !ppm.is_finite() {
                return Err("--carrier-ppm requires a finite shift and a time-domain input".into());
            }
            sig.meta.axis.carrier_ppm = ppm;
            sig.meta.axis.offset_ppm = None;
        }
        if !self.peak_snr.is_finite() || self.peak_snr < 1.0 || self.peak_gap == 0 {
            return Err("Use a finite --peak-snr of at least 1 and a positive --peak-gap".into());
        }
        if self.fill_factor.is_some() && sig.domain != Domain::Time {
            return Err("--fill-factor requires a time-domain input".into());
        }
        if self.zf_target.is_some() && self.fill_factor.is_some() {
            return Err("Choose --zf-target or --fill-factor, not both.".into());
        }
        if self.zf_target == Some(0) {
            return Err("--zf-target must be a positive number of complex points.".into());
        }
        if self.auto_phase
            && (self.phi0.is_some() || self.phi1.is_some() || self.pivot_ppm.is_some())
        {
            return Err(
                "Choose automatic or explicit phase parameters for a single processing step."
                    .into(),
            );
        }
        if self.pivot_ppm.is_some() && self.phi0.is_none() && self.phi1.is_none() {
            return Err("--pivot-ppm requires --phi0 or --phi1.".into());
        }
        let needs_freq = self.auto_phase
            || self.sg_window.is_some()
            || matches!(self.suppress_solvent, Some(SolventSuppressArg::Whittaker))
            || self.phi0.is_some()
            || self.phi1.is_some()
            || self.hilbert
            || self.baseline_lambda.is_some()
            || self.baseline_method.is_some()
            || self.auto_ref.is_some()
            || !self.reference_ppm.is_empty()
            || self.out_peaks.is_some();
        if sig.domain == Domain::Time && !self.fft && needs_freq {
            return Err(
                "Phase correction, baseline subtraction and peak export require a spectrum. Add --fft for time-domain data."
                    .into(),
            );
        }
        let needs_time = self.remove_df
            || self.no_dc
            || self.keep_first_point
            || matches!(
                self.suppress_solvent,
                Some(
                    SolventSuppressArg::TdSine
                        | SolventSuppressArg::TdBoxcar
                        | SolventSuppressArg::TdGauss
                        | SolventSuppressArg::Hlsvd
                )
            )
            || self.lb_hz.is_some()
            || self.window.is_some()
            || self.lp_method.is_some()
            || self.zf_target.is_some()
            || self.cadzow_rank.is_some();
        if sig.domain == Domain::Frequency && needs_time {
            return Err("The selected FID processing options require time-domain input.".into());
        }
        if self.lb_hz.is_some_and(|v| !v.is_finite())
            || self
                .baseline_lambda
                .is_some_and(|v| !v.is_finite() || v <= 0.0)
            || self
                .wavelet_scale
                .is_some_and(|v| !v.is_finite() || v < 0.0)
            || self.phi0.is_some_and(|v| !v.is_finite())
            || self.phi1.is_some_and(|v| !v.is_finite())
            || self.pivot_ppm.is_some_and(|v| !v.is_finite())
            || self.cadzow_rank == Some(0)
            || self.cadzow_iters == 0
        {
            return Err(
                "Expected finite parameters, positive baseline lambda, rank and iterations, and nonnegative wavelet scale."
                    .into(),
            );
        }
        Ok(())
    }

    fn run_time_stage(&self, mut sig: Signal1D) -> Result<Signal1D, Box<dyn Error>> {
        if self.remove_df {
            sig = remove_digital_filter(&sig, None);
        }
        if !self.no_dc {
            sig = dc_offset_correction(&sig, 0.15);
        }
        if let Some(sup) = self.suppress_solvent {
            sig = self.apply_td_solvent_suppression(&sig, sup)?;
        }
        if let Some(lp) = self.lp_method {
            let opts = LpOptions {
                method: match lp {
                    LpMethodArg::Burg => LpMethod::Burg,
                    LpMethodArg::Svd => LpMethod::Svd {
                        rank: None,
                        tol: 1e-4,
                    },
                    LpMethodArg::Tls => LpMethod::Tls,
                },
                direction: match self.lp_direction {
                    LpDirectionArg::Forward => LpDirection::Forward,
                    LpDirectionArg::Backward => LpDirection::Backward,
                    LpDirectionArg::Mirror => LpDirection::MirrorForward,
                },
                order: self.lp_order.max(1),
                predict_points: self.lp_predict.max(1),
                root_fix: RootFixMode::Reflect,
                replace_initial: false,
            };
            sig = linear_predict_1d(&sig, &opts)?;
        }
        if let Some(rank) = self.cadzow_rank {
            sig = cadzow_denoise(
                &sig,
                &CadzowConfig {
                    rank,
                    iterations: self.cadzow_iters,
                    pencil_fraction: 0.4,
                },
            );
        }
        if let Some(scale) = self.wavelet_scale {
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
        if self.window.is_some() || self.lb_hz.is_some() {
            sig = self.apply_window(&sig);
        }
        if let Some(target) = self.zf_target {
            if target < sig.len() {
                return Err(format!(
                    "--zf-target {target} is shorter than the processed FID ({} points).",
                    sig.len()
                )
                .into());
            }
            sig = zero_fill(&sig, target, 1);
        } else if self.fft {
            sig = zero_fill(&sig, 0, usize::from(self.fill_factor.unwrap_or(2)));
        }
        if self.fft {
            sig = fft_1d(&sig, !self.keep_first_point);
        }
        Ok(sig)
    }

    fn apply_td_solvent_suppression(
        &self,
        sig: &Signal1D,
        kind: SolventSuppressArg,
    ) -> Result<Signal1D, Box<dyn Error>> {
        let offset_hz = self
            .solvent_ppm
            .map(|ppm| (ppm - sig.meta.axis.carrier_ppm) * sig.meta.axis.spectrometer_freq_mhz)
            .unwrap_or(0.0);
        let method = match kind {
            SolventSuppressArg::TdSine => SolventSuppressMethod::TimeDomain {
                kernel: SolventKernel::Sine,
                half_width: self.solvent_width.unwrap_or(32.0).round().max(2.0) as usize,
                offset_hz,
            },
            SolventSuppressArg::TdBoxcar => SolventSuppressMethod::TimeDomain {
                kernel: SolventKernel::Boxcar,
                half_width: self.solvent_width.unwrap_or(32.0).round().max(2.0) as usize,
                offset_hz,
            },
            SolventSuppressArg::TdGauss => SolventSuppressMethod::TimeDomain {
                kernel: SolventKernel::Gaussian,
                half_width: self.solvent_width.unwrap_or(32.0).round().max(2.0) as usize,
                offset_hz,
            },
            SolventSuppressArg::Hlsvd => {
                let hw_hz = self.solvent_width.unwrap_or(50.0).abs().max(1.0);
                SolventSuppressMethod::Hlsvd {
                    rank: 16,
                    freq_low_hz: offset_hz - hw_hz,
                    freq_high_hz: offset_hz + hw_hz,
                    hankel_len: sig.len().min(256),
                }
            }
            SolventSuppressArg::Whittaker => return Ok(sig.clone()),
        };
        Ok(suppress_solvent(sig, &method)?)
    }

    fn apply_window(&self, sig: &Signal1D) -> Signal1D {
        let lb = self.lb_hz.unwrap_or(0.5);
        match self.window.unwrap_or(WindowArg::Em) {
            WindowArg::Sine => topspin_sine_bell(sig, self.ssb, 1.0),
            WindowArg::Qsine => topspin_sine_bell(sig, self.ssb, 2.0),
            other => {
                let window = match other {
                    WindowArg::Em => WindowType::Exponential,
                    WindowArg::Lg => WindowType::LorentzToGauss,
                    WindowArg::Hanning => WindowType::Hanning,
                    WindowArg::Hamming => WindowType::Hamming,
                    WindowArg::Traf => WindowType::Traficante,
                    WindowArg::Trafs => WindowType::TraficanteSnr,
                    WindowArg::Sine | WindowArg::Qsine => unreachable!(),
                };
                let (apod, _) = apply_apodization(
                    sig,
                    &ApodizationConfig {
                        window,
                        lb_hz: lb,
                        gb_frac: self.gb,
                        ..Default::default()
                    },
                );
                apod
            }
        }
    }

    fn run_freq_stage(
        &self,
        mut sig: Signal1D,
        started_time: bool,
    ) -> Result<Signal1D, Box<dyn Error>> {
        if self.hilbert {
            sig = hilbert_reconstruct(&sig)?;
        }
        if !started_time && let Some(scale) = self.wavelet_scale {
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
        if let Some(win) = self.sg_window {
            if win < 3 {
                return Err("--sg-window must be at least 3 samples.".into());
            }
            sig = savitzky_golay_smooth(&sig, win / 2, 3);
        }
        if self.phi0.is_some() || self.phi1.is_some() {
            let pivot_frac = self.resolve_pivot_frac(&sig);
            sig = phase_correct(
                &sig,
                self.phi0.unwrap_or(0.0),
                self.phi1.unwrap_or(0.0),
                pivot_frac,
            );
        } else if self.auto_phase {
            let (phased, p0, p1) = auto_phase_entropy(&sig, true);
            sig = phased;
            eprintln!("Auto-phase applied: phi0={p0:.2} deg, phi1={p1:.2} deg");
        }
        if matches!(self.suppress_solvent, Some(SolventSuppressArg::Whittaker)) {
            let method = SolventSuppressMethod::WhittakerGap {
                center_ppm: self.solvent_ppm.unwrap_or(4.79),
                half_width_ppm: self.solvent_width.unwrap_or(0.15).abs().max(1e-4),
                lambda: 1e4,
            };
            sig = suppress_solvent(&sig, &method)?;
        }
        if self.baseline_lambda.is_some() || self.baseline_method.is_some() {
            let method = match self.baseline_method.unwrap_or(BaselineMethodArg::Arpls) {
                BaselineMethodArg::Arpls => BaselineMethod::ArPls,
                BaselineMethodArg::Airpls => BaselineMethod::AirPls,
                BaselineMethodArg::Bernstein => BaselineMethod::Bernstein,
                BaselineMethodArg::Poly => BaselineMethod::Polynomial,
            };
            let param = match method {
                BaselineMethod::ArPls | BaselineMethod::AirPls => {
                    self.baseline_lambda.unwrap_or(1e6)
                }
                BaselineMethod::Bernstein | BaselineMethod::Polynomial => {
                    self.bernstein_degree.max(1) as f64
                }
            };
            sig = subtract_baseline(&sig, method, param);
        }
        if let Some(ref solv_raw) = self.auto_ref {
            let solv_id = parse_solvent_id(solv_raw)
                .ok_or_else(|| format!("Unknown solvent '{solv_raw}' for --auto-ref"))?;
            let (shifted, info) = auto_reference_solvent(&sig, solv_id, 0.5)?;
            sig = shifted;
            eprintln!(
                "Auto-referenced ({}): observed {:.4} -> target {:.4} ppm (delta {:+.4} ppm)",
                solv_id.display_name(),
                info.observed_ppm,
                info.target_ppm,
                info.delta_ppm
            );
        }
        if let [observed, target] = self.reference_ppm.as_slice() {
            sig.reference_ppm(*observed, *target)?;
        }
        Ok(sig)
    }

    fn resolve_pivot_frac(&self, sig: &Signal1D) -> f64 {
        let Some(piv_ppm) = self.pivot_ppm else {
            return 0.5;
        };
        let n = sig.len();
        if n < 2 {
            return 0.5;
        }
        let first = sig.meta.axis.index_to_ppm(0, n);
        let last = sig.meta.axis.index_to_ppm(n - 1, n);
        let span = first - last;
        if span.abs() <= 1e-12 {
            0.5
        } else {
            ((first - piv_ppm) / span).clamp(0.0, 1.0)
        }
    }
}

use clap::{Args, ValueEnum};
use nmr_core::{Domain, PeakList, Signal1D, SvgOptions, compute_metrics, parse_solvent_id};
use nmr_dsp::{
    ApodizationConfig, BaselineMethod, CadzowConfig, LpDirection, LpMethod, LpOptions,
    SolventKernel, SolventSuppressMethod, WaveletConfig, WindowType,
};
use nmr_io::export::{export_axis_csv, export_csv, export_peaks_csv};
use nmr_io::{export_svg_1d, load_from_path};
use nmr_workflow::{
    AnalysisPage, AnalysisSettings, BASELINE_LAMBDA_EXP_MAX, BASELINE_LAMBDA_EXP_MIN,
    DEFAULT_AUTO_PHASE_ALLOW_FIRST_ORDER, DEFAULT_AUTO_REF_WINDOW_PPM, DEFAULT_BASELINE_LAMBDA_EXP,
    DEFAULT_BASELINE_POLY_DEGREE, DEFAULT_DC_TAIL_FRACTION, DEFAULT_PEAK_GAP, DEFAULT_PEAK_SNR,
    DEFAULT_SG_POLY_ORDER, InPinId, NmrNode, NodeDiagnostic, NodeId, NodeOutput, NodePos, OutPinId,
    WorkflowDocument, WorkflowGraph, evaluate_document,
};
use std::{collections::BTreeMap, error::Error, fs, path::PathBuf, sync::Arc};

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
    #[arg(long, default_value_t = DEFAULT_PEAK_SNR)]
    peak_snr: f64,
    /// Minimum separation of picked peaks, in samples.
    #[arg(long, default_value_t = DEFAULT_PEAK_GAP)]
    peak_gap: usize,
    /// Time-domain apodization window function.
    #[arg(long, value_enum)]
    window: Option<WindowArg>,
    /// Line broadening in Hz (alias: --lb).
    #[arg(long = "lb-hz", alias = "lb", allow_negative_numbers = true)]
    lb_hz: Option<f64>,
    /// Gaussian fraction [0..1] for Lorentz-to-Gauss (--window lg).
    #[arg(long, default_value_t = ApodizationConfig::default().gb_frac)]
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
    #[arg(long, default_value_t = LpOptions::default().order)]
    lp_order: usize,
    /// Number of complex FID points to predict.
    #[arg(long, default_value_t = LpOptions::default().predict_points)]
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
    #[arg(long, default_value_t = DEFAULT_BASELINE_POLY_DEGREE)]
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
    #[arg(long, default_value_t = CadzowConfig::default().iterations)]
    cadzow_iters: usize,
    #[arg(long)]
    out_csv: Option<PathBuf>,
    #[arg(long)]
    out_peaks: Option<PathBuf>,
    /// Export publication vector SVG of the processed 1D signal.
    #[arg(long)]
    out_svg: Option<PathBuf>,
    /// Save a Studio workflow that can also be replayed by nmr-read run.
    #[arg(long, value_name = "METHOD.nmrflow.json")]
    out_workflow: Option<PathBuf>,
}

struct CompiledProcess {
    dataset_key: String,
    doc: WorkflowDocument,
    signal_node: NodeId,
    peaks_node: Option<NodeId>,
}

fn append_node(graph: &mut WorkflowGraph, last: &mut NodeId, x: &mut f32, node: NmrNode) -> NodeId {
    *x += 220.0;
    let id = graph.insert_node(NodePos::new(*x, 96.0), node);
    graph.connect(
        OutPinId {
            node: *last,
            output: 0,
        },
        InPinId { node: id, input: 0 },
    );
    *last = id;
    id
}

impl Process {
    pub(crate) fn run(self) -> Result<(), Box<dyn Error>> {
        if self.out_workflow.as_ref().is_some_and(|p| {
            !p.to_string_lossy()
                .to_lowercase()
                .ends_with(".nmrflow.json")
        }) {
            return Err("Use the .nmrflow.json extension for a Studio workflow.".into());
        }
        let raw_sig = load_from_path(&self.input)?.into_1d()?;
        crate::output::validate(
            [&self.input],
            self.out_csv
                .iter()
                .chain(&self.out_peaks)
                .chain(&self.out_svg)
                .chain(&self.out_workflow),
        )?;
        self.validate_inputs(&raw_sig)?;

        let compiled = self.compile_workflow(&raw_sig)?;
        let mut datasets_1d = BTreeMap::new();
        datasets_1d.insert(compiled.dataset_key.clone(), Arc::new(raw_sig));
        let eval = evaluate_document(&compiled.doc, &datasets_1d, &BTreeMap::new());

        if !eval.errors.is_empty() {
            let errs: Vec<String> = eval
                .errors
                .iter()
                .map(|(&id, msg)| (id, format!("node #{}: {msg}", id.0)))
                .collect::<BTreeMap<_, _>>()
                .into_values()
                .collect();
            return Err(errs.join("; ").into());
        }

        let mut diags: Vec<(NodeId, &NodeDiagnostic)> =
            eval.diagnostics.iter().map(|(&id, d)| (id, d)).collect();
        diags.sort_by_key(|(id, _)| id.0);
        for (_, diag) in diags {
            match diag {
                NodeDiagnostic::AutoPhase { phi0_deg, phi1_deg } => {
                    eprintln!("Auto-phase applied: phi0={phi0_deg:.2} deg, phi1={phi1_deg:.2} deg");
                }
                NodeDiagnostic::AutoReference {
                    solvent,
                    observed_ppm,
                    target_ppm,
                    delta_ppm,
                } => {
                    eprintln!(
                        "Auto-referenced ({solvent}): observed {observed_ppm:.4} -> target {target_ppm:.4} ppm (delta {delta_ppm:+.4} ppm)"
                    );
                }
            }
        }

        let Some(NodeOutput::D1(sig)) = eval.outputs.get(&compiled.signal_node) else {
            return Err("Compiled workflow did not produce a 1D signal.".into());
        };
        let peaks: Option<&PeakList> = compiled
            .peaks_node
            .and_then(|id| eval.outputs.get(&id))
            .and_then(|out| match out {
                NodeOutput::Peaks(p) => Some(p.as_ref()),
                _ => None,
            });

        let m = compute_metrics(&sig.real(), None);
        print!(
            "Processed {} points ({:?}) | SNR={:.2} dB",
            sig.len(),
            sig.domain,
            m.snr_db
        );
        if let Some(pks) = peaks {
            print!(" | Peaks={}", pks.peaks.len());
        }
        println!();

        if let Some(wf_path) = &self.out_workflow {
            fs::write(wf_path, compiled.doc.to_json_pretty()?)?;
            println!("Wrote workflow -> {}", wf_path.display());
        }
        if let Some(csv_path) = &self.out_csv {
            let text = if self.axis_csv {
                export_axis_csv(sig)
            } else {
                export_csv(sig)
            };
            fs::write(csv_path, text)?;
            println!("Wrote spectrum CSV -> {}", csv_path.display());
        }
        if let (Some(pk_path), Some(pks)) = (&self.out_peaks, peaks) {
            fs::write(pk_path, export_peaks_csv(pks))?;
            println!("Wrote peak list CSV -> {}", pk_path.display());
        }
        if let Some(svg_path) = &self.out_svg {
            let svg = export_svg_1d(
                sig,
                &SvgOptions::default(),
                peaks.map(|p| p.peaks.as_slice()),
                None,
                None,
                None,
            );
            fs::write(svg_path, svg)?;
            println!("Wrote spectrum SVG -> {}", svg_path.display());
        }
        Ok(())
    }

    fn validate_inputs(&self, sig: &Signal1D) -> Result<(), Box<dyn Error>> {
        if let Some(sf) = self.sf_mhz {
            let mut probe = sig.clone();
            probe.set_observe_frequency(sf)?;
        }
        if let Some(ppm) = self.carrier_ppm
            && (sig.domain != Domain::Time || !ppm.is_finite())
        {
            return Err("--carrier-ppm requires a finite shift and a time-domain input".into());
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
        if let Some(target) = self.zf_target {
            let expected_fid_len = self.expected_fid_len_before_zf(sig);
            if target < expected_fid_len {
                return Err(format!(
                    "--zf-target {target} is shorter than the processed FID ({expected_fid_len} points)."
                )
                .into());
            }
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
        if self.sg_window.is_some_and(|win| win < 3) {
            return Err("--sg-window must be at least 3 samples.".into());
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
        if self.ifft && sig.domain == Domain::Time && !self.fft {
            return Err("--ifft requires a frequency-domain spectrum.".into());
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
        if let Some(lambda) = self.baseline_lambda {
            let exp = lambda.log10();
            if !lambda.is_finite()
                || lambda <= 0.0
                || !(BASELINE_LAMBDA_EXP_MIN..=BASELINE_LAMBDA_EXP_MAX).contains(&exp)
            {
                return Err(format!(
                    "--baseline-lambda must be finite and within 10^{BASELINE_LAMBDA_EXP_MIN}..=10^{BASELINE_LAMBDA_EXP_MAX}."
                )
                .into());
            }
        }
        if let Some(ref solv_raw) = self.auto_ref
            && parse_solvent_id(solv_raw).is_none()
        {
            return Err(format!("Unknown solvent '{solv_raw}' for --auto-ref").into());
        }
        if self.lb_hz.is_some_and(|v| !v.is_finite())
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

    fn expected_fid_len_before_zf(&self, sig: &Signal1D) -> usize {
        if sig.domain != Domain::Time {
            return sig.len();
        }
        let extra = match (self.lp_method, self.lp_direction) {
            (Some(_), LpDirectionArg::Forward | LpDirectionArg::Mirror) => self.lp_predict.max(1),
            _ => 0,
        };
        sig.len() + extra
    }

    fn compile_workflow(&self, sig: &Signal1D) -> Result<CompiledProcess, Box<dyn Error>> {
        let mut graph = WorkflowGraph::new();
        let dataset_key = self
            .input
            .file_name()
            .ok_or("Input needs a dataset name.")?
            .to_string_lossy()
            .into_owned();
        let mut x = 48.0f32;
        let mut last = graph.insert_node(
            NodePos::new(x, 96.0),
            NmrNode::LoadedDataset1D {
                dataset_key: dataset_key.clone(),
            },
        );

        if self.sf_mhz.is_some() || self.carrier_ppm.is_some() {
            append_node(
                &mut graph,
                &mut last,
                &mut x,
                NmrNode::Reference1D {
                    observed: 0.0,
                    target: 0.0,
                    sf_mhz: self.sf_mhz,
                    carrier_ppm: self.carrier_ppm,
                },
            );
        }

        let started_time = sig.domain == Domain::Time;
        if started_time {
            self.compile_time_stage(sig, &mut graph, &mut last, &mut x);
        }
        let is_freq = !started_time || self.fft;
        if is_freq {
            self.compile_freq_stage(sig, started_time, &mut graph, &mut last, &mut x);
        }
        if self.ifft {
            append_node(&mut graph, &mut last, &mut x, NmrNode::Ifft1D);
        }

        let signal_node = last;
        let final_is_freq = is_freq && !self.ifft;
        let peaks_node = final_is_freq.then(|| {
            let pk = graph.insert_node(
                NodePos::new(x + 220.0, 220.0),
                NmrNode::PeakPick {
                    snr_threshold: self.peak_snr,
                    min_separation_pts: self.peak_gap,
                    use_magnitude: false,
                },
            );
            graph.connect(
                OutPinId {
                    node: signal_node,
                    output: 0,
                },
                InPinId { node: pk, input: 0 },
            );
            pk
        });

        let plot_node = graph.insert_node(
            NodePos::new(x + 440.0, 96.0),
            NmrNode::SpectrumPlot1D {
                label: "Processed".into(),
                visible: true,
                show_real: true,
                show_imag: false,
                show_magnitude: false,
                show_baseline: false,
            },
        );
        graph.connect(
            OutPinId {
                node: signal_node,
                output: 0,
            },
            InPinId {
                node: plot_node,
                input: 0,
            },
        );
        if let Some(pk) = peaks_node {
            graph.connect(
                OutPinId {
                    node: pk,
                    output: 0,
                },
                InPinId {
                    node: plot_node,
                    input: 1,
                },
            );
        }

        let analysis = AnalysisSettings {
            page: AnalysisPage::Workflow,
            spectrum: Some(plot_node.0),
            ..Default::default()
        };
        Ok(CompiledProcess {
            dataset_key,
            doc: WorkflowDocument::from_graph(graph, analysis),
            signal_node,
            peaks_node,
        })
    }

    fn compile_time_stage(
        &self,
        sig: &Signal1D,
        graph: &mut WorkflowGraph,
        last: &mut NodeId,
        x: &mut f32,
    ) {
        if self.remove_df {
            append_node(
                graph,
                last,
                x,
                NmrNode::RemoveDigitalFilter {
                    use_override: false,
                    grpdly_override: 68.0,
                },
            );
        }
        if !self.no_dc {
            append_node(
                graph,
                last,
                x,
                NmrNode::DcOffset {
                    tail_fraction: DEFAULT_DC_TAIL_FRACTION,
                },
            );
        }
        if let Some(method) = self.build_td_solvent_method(sig) {
            append_node(graph, last, x, NmrNode::SolventSuppress { method });
        }
        if let Some(lp) = self.lp_method {
            let defaults = LpOptions::default();
            append_node(
                graph,
                last,
                x,
                NmrNode::LinearPrediction {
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
                    root_fix: defaults.root_fix,
                    replace_initial: defaults.replace_initial,
                },
            );
        }
        if let Some(rank) = self.cadzow_rank {
            append_node(
                graph,
                last,
                x,
                NmrNode::CadzowDenoise {
                    config: CadzowConfig {
                        rank,
                        iterations: self.cadzow_iters,
                        ..CadzowConfig::default()
                    },
                },
            );
        }
        if let Some(scale) = self.wavelet_scale {
            append_node(
                graph,
                last,
                x,
                NmrNode::WaveletDenoise {
                    config: WaveletConfig {
                        threshold_scale: scale,
                        ..WaveletConfig::default()
                    },
                },
            );
        }
        if self.window.is_some() || self.lb_hz.is_some() {
            append_node(
                graph,
                last,
                x,
                NmrNode::Apodization {
                    config: self.build_apodization_config(),
                },
            );
        }
        if let Some(target) = self.zf_target {
            append_node(
                graph,
                last,
                x,
                NmrNode::ZeroFill {
                    multiplier: 1,
                    target_len: Some(target),
                },
            );
        } else if self.fft {
            append_node(
                graph,
                last,
                x,
                NmrNode::ZeroFill {
                    multiplier: usize::from(self.fill_factor.unwrap_or(2)),
                    target_len: None,
                },
            );
        }
        if self.fft {
            append_node(
                graph,
                last,
                x,
                NmrNode::Fft1D {
                    half_first_point: !self.keep_first_point,
                },
            );
        }
    }

    fn compile_freq_stage(
        &self,
        sig: &Signal1D,
        started_time: bool,
        graph: &mut WorkflowGraph,
        last: &mut NodeId,
        x: &mut f32,
    ) {
        if self.hilbert {
            append_node(graph, last, x, NmrNode::HilbertTransform { exact: false });
        }
        if !started_time && let Some(scale) = self.wavelet_scale {
            append_node(
                graph,
                last,
                x,
                NmrNode::WaveletDenoise {
                    config: WaveletConfig {
                        threshold_scale: scale,
                        ..WaveletConfig::default()
                    },
                },
            );
        }
        if let Some(win) = self.sg_window {
            append_node(
                graph,
                last,
                x,
                NmrNode::SavitzkyGolay {
                    half_window: win / 2,
                    poly_order: DEFAULT_SG_POLY_ORDER,
                },
            );
        }
        if self.phi0.is_some() || self.phi1.is_some() {
            append_node(
                graph,
                last,
                x,
                NmrNode::PhaseCorrect {
                    phi0_deg: self.phi0.unwrap_or(0.0),
                    phi1_deg: self.phi1.unwrap_or(0.0),
                    pivot_frac: self.resolve_pivot_frac(sig),
                    auto_entropy: false,
                    allow_first_order: DEFAULT_AUTO_PHASE_ALLOW_FIRST_ORDER,
                },
            );
        } else if self.auto_phase {
            append_node(
                graph,
                last,
                x,
                NmrNode::PhaseCorrect {
                    phi0_deg: 0.0,
                    phi1_deg: 0.0,
                    pivot_frac: 0.5,
                    auto_entropy: true,
                    allow_first_order: DEFAULT_AUTO_PHASE_ALLOW_FIRST_ORDER,
                },
            );
        }
        if matches!(self.suppress_solvent, Some(SolventSuppressArg::Whittaker)) {
            append_node(
                graph,
                last,
                x,
                NmrNode::SolventSuppress {
                    method: SolventSuppressMethod::WhittakerGap {
                        center_ppm: self.solvent_ppm.unwrap_or(4.79),
                        half_width_ppm: self.solvent_width.unwrap_or(0.15).abs().max(1e-4),
                        lambda: 1e4,
                    },
                },
            );
        }
        if self.baseline_lambda.is_some() || self.baseline_method.is_some() {
            let method = match self.baseline_method.unwrap_or(BaselineMethodArg::Arpls) {
                BaselineMethodArg::Arpls => BaselineMethod::ArPls,
                BaselineMethodArg::Airpls => BaselineMethod::AirPls,
                BaselineMethodArg::Bernstein => BaselineMethod::Bernstein,
                BaselineMethodArg::Poly => BaselineMethod::Polynomial,
            };
            append_node(
                graph,
                last,
                x,
                NmrNode::BaselineCorrect {
                    method,
                    lambda_exp: self
                        .baseline_lambda
                        .map(f64::log10)
                        .unwrap_or(DEFAULT_BASELINE_LAMBDA_EXP),
                    poly_degree: self.bernstein_degree.max(1),
                },
            );
        }
        if let Some(ref solv_raw) = self.auto_ref {
            append_node(
                graph,
                last,
                x,
                NmrNode::AutoReference1D {
                    solvent: solv_raw.clone(),
                    search_window_ppm: DEFAULT_AUTO_REF_WINDOW_PPM,
                },
            );
        }
        if let [observed, target] = self.reference_ppm.as_slice() {
            append_node(
                graph,
                last,
                x,
                NmrNode::Reference1D {
                    observed: *observed,
                    target: *target,
                    sf_mhz: None,
                    carrier_ppm: None,
                },
            );
        }
    }

    fn build_td_solvent_method(&self, sig: &Signal1D) -> Option<SolventSuppressMethod> {
        let kind = self.suppress_solvent?;
        let carrier = self.carrier_ppm.unwrap_or(sig.meta.axis.carrier_ppm);
        let sf_mhz = self.sf_mhz.unwrap_or(sig.meta.axis.spectrometer_freq_mhz);
        let offset_hz = self
            .solvent_ppm
            .map(|ppm| (ppm - carrier) * sf_mhz)
            .unwrap_or(0.0);
        let td_hw = self.solvent_width.unwrap_or(32.0).round().max(2.0) as usize;
        match kind {
            SolventSuppressArg::TdSine => Some(SolventSuppressMethod::TimeDomain {
                kernel: SolventKernel::Sine,
                half_width: td_hw,
                offset_hz,
            }),
            SolventSuppressArg::TdBoxcar => Some(SolventSuppressMethod::TimeDomain {
                kernel: SolventKernel::Boxcar,
                half_width: td_hw,
                offset_hz,
            }),
            SolventSuppressArg::TdGauss => Some(SolventSuppressMethod::TimeDomain {
                kernel: SolventKernel::Gaussian,
                half_width: td_hw,
                offset_hz,
            }),
            SolventSuppressArg::Hlsvd => {
                let hw_hz = self.solvent_width.unwrap_or(50.0).abs().max(1.0);
                Some(SolventSuppressMethod::Hlsvd {
                    rank: 16,
                    freq_low_hz: offset_hz - hw_hz,
                    freq_high_hz: offset_hz + hw_hz,
                    hankel_len: sig.len().min(256),
                })
            }
            SolventSuppressArg::Whittaker => None,
        }
    }

    fn build_apodization_config(&self) -> ApodizationConfig {
        let defaults = ApodizationConfig::default();
        let lb_hz = self.lb_hz.unwrap_or(defaults.lb_hz);
        match self.window.unwrap_or(WindowArg::Em) {
            WindowArg::Sine => ApodizationConfig::from_topspin_ssb(self.ssb, 1.0),
            WindowArg::Qsine => ApodizationConfig::from_topspin_ssb(self.ssb, 2.0),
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
                ApodizationConfig {
                    window,
                    lb_hz,
                    gb_frac: self.gb,
                    ..defaults
                }
            }
        }
    }

    fn resolve_pivot_frac(&self, sig: &Signal1D) -> f64 {
        let Some(piv_ppm) = self.pivot_ppm else {
            return 0.5;
        };
        let mut eff_axis = sig.meta.axis.clone();
        if let Some(sf) = self.sf_mhz {
            eff_axis.spectrometer_freq_mhz = sf;
        }
        if let Some(ppm) = self.carrier_ppm {
            eff_axis.carrier_ppm = ppm;
            eff_axis.offset_ppm = None;
        }
        let n = if sig.domain == Domain::Time {
            let pre_zf = self.expected_fid_len_before_zf(sig);
            if let Some(target) = self.zf_target {
                target.max(pre_zf)
            } else if self.fft {
                (pre_zf * usize::from(self.fill_factor.unwrap_or(2))).next_power_of_two()
            } else {
                pre_zf
            }
        } else {
            sig.len()
        };
        if n < 2 {
            return 0.5;
        }
        let first = eff_axis.index_to_ppm(0, n);
        let last = eff_axis.index_to_ppm(n - 1, n);
        let span = first - last;
        if span.abs() <= 1e-12 {
            0.5
        } else {
            ((first - piv_ppm) / span).clamp(0.0, 1.0)
        }
    }
}

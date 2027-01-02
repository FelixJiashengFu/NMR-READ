use super::topo::IncomingWires;
use super::{EvalResults, NodeDiagnostic};
use crate::graph::NodeId;
use crate::nodes::{IntensityScale, NmrNode, NodeOutput, Plot2DMode, SyntheticPseudo2DKind};
use nmr_core::{
    Domain, DynamicsModel, JournalFormat, JournalStyle, LineshapeKind, PeakList, QuadratureMode,
    Signal1D, Signal2D, compute_metrics, parse_solvent_id,
};
use nmr_dsp::compare::{NormMode, difference_spectrum, normalize_signal};
use nmr_dsp::deconv::{GsdOptions, deconvolve_1d};
use nmr_dsp::multiplet::{
    MultipletOptions, analyze_multiplets_from_signal, format_multiplet_report,
};
use nmr_dsp::relaxation::{
    analyze_pseudo_2d, generate_synthetic_dosy_array, generate_synthetic_t1_array,
    generate_synthetic_t2_array,
};
use nmr_dsp::solvents::auto_reference_solvent;
use nmr_dsp::{
    Fft2DPhaseOptions, LpDirection, LpMethod, LpOptions, NusAlgorithm, NusOptions, RootFixMode,
    apply_apodization, auto_phase_entropy, cadzow_denoise, dc_offset_correction, fft_1d, fft_2d,
    fft_2d_phase_sensitive, generate_synthetic_2d_cosy, generate_synthetic_2d_quadrature,
    generate_synthetic_fid, generate_synthetic_states_tppi_2d, hilbert_reconstruct,
    hilbert_reconstruct_2d, hilbert_reconstruct_exact, ifft_1d, linear_predict_1d, phase_correct,
    phase_correct_4quad, pick_peaks, reconstruct_nus_2d, remove_digital_filter,
    savitzky_golay_smooth, subtract_baseline, suppress_solvent, wavelet_denoise, zero_fill,
};
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

pub(super) struct ExecContext<'a> {
    pub incoming: &'a IncomingWires,
    pub datasets_1d: &'a BTreeMap<String, Arc<Signal1D>>,
    pub datasets_2d: &'a BTreeMap<String, Arc<Signal2D>>,
    pub results: &'a mut EvalResults,
}

fn get_in_d1(
    incoming: &IncomingWires,
    outputs: &HashMap<NodeId, NodeOutput>,
    node_id: NodeId,
    pin_idx: usize,
) -> Option<Arc<Signal1D>> {
    let src = incoming.get(&(node_id, pin_idx))?;
    match outputs.get(src)? {
        NodeOutput::D1(s) => Some(Arc::clone(s)),
        _ => None,
    }
}

fn get_in_d2(
    incoming: &IncomingWires,
    outputs: &HashMap<NodeId, NodeOutput>,
    node_id: NodeId,
    pin_idx: usize,
) -> Option<Arc<Signal2D>> {
    let src = incoming.get(&(node_id, pin_idx))?;
    match outputs.get(src)? {
        NodeOutput::D2(s) => Some(Arc::clone(s)),
        _ => None,
    }
}

fn get_in_peaks(
    incoming: &IncomingWires,
    outputs: &HashMap<NodeId, NodeOutput>,
    node_id: NodeId,
    pin_idx: usize,
) -> Option<Arc<PeakList>> {
    let src = incoming.get(&(node_id, pin_idx))?;
    match outputs.get(src)? {
        NodeOutput::Peaks(p) => Some(Arc::clone(p)),
        _ => None,
    }
}

fn map_in_d1(
    node_id: NodeId,
    ctx: &ExecContext<'_>,
    f: impl FnOnce(&Signal1D) -> Signal1D,
) -> Option<NodeOutput> {
    get_in_d1(ctx.incoming, &ctx.results.outputs, node_id, 0)
        .map(|s| NodeOutput::D1(Arc::new(f(&s))))
}

fn try_map_in_d1(
    node_id: NodeId,
    ctx: &mut ExecContext<'_>,
    f: impl FnOnce(&Signal1D) -> Result<Signal1D, String>,
) -> Option<NodeOutput> {
    let s = get_in_d1(ctx.incoming, &ctx.results.outputs, node_id, 0)?;
    match f(&s) {
        Ok(out) => Some(NodeOutput::D1(Arc::new(out))),
        Err(e) => {
            ctx.results.errors.insert(node_id, e);
            None
        }
    }
}

/// Execute a single validated node and return its produced output, recording
/// any runtime node error in `ctx.results.errors`.
#[expect(
    clippy::too_many_lines,
    reason = "Existing exhaustive node dispatch shared by the CLI and Studio"
)]
pub(super) fn execute_node(
    node_id: NodeId,
    node: &NmrNode,
    ctx: &mut ExecContext<'_>,
) -> Option<NodeOutput> {
    match node {
        NmrNode::Synthetic1D {
            preset,
            points,
            sf_mhz,
            sw_ppm,
            carrier_ppm,
            noise_sigma,
            seed,
        } => Some(NodeOutput::D1(Arc::new(generate_synthetic_fid(
            *preset,
            *points,
            *sf_mhz,
            *sw_ppm,
            *carrier_ppm,
            *noise_sigma,
            *seed,
        )))),
        NmrNode::Synthetic2DCosy {
            rows,
            cols,
            noise_sigma,
            seed,
            quadrature_mode,
        } => Some(NodeOutput::D2(Arc::new(exec_synthetic_2d(
            *rows,
            *cols,
            *noise_sigma,
            *seed,
            *quadrature_mode,
        )))),
        NmrNode::SyntheticPseudo2D { model } => Some(NodeOutput::D2(Arc::new(match model {
            SyntheticPseudo2DKind::T1InversionRecovery => generate_synthetic_t1_array(),
            SyntheticPseudo2DKind::T2Cpmg => generate_synthetic_t2_array(),
            SyntheticPseudo2DKind::Dosy => generate_synthetic_dosy_array(),
        }))),
        NmrNode::LoadedDataset1D { dataset_key } => {
            exec_loaded_dataset_1d(node_id, dataset_key, ctx)
        }
        NmrNode::LoadedDataset2D { dataset_key } => {
            exec_loaded_dataset_2d(node_id, dataset_key, ctx)
        }
        NmrNode::RemoveDigitalFilter {
            use_override,
            grpdly_override,
        } => map_in_d1(node_id, ctx, |s| {
            remove_digital_filter(s, use_override.then_some(*grpdly_override))
        }),
        NmrNode::DcOffset { tail_fraction } => {
            map_in_d1(node_id, ctx, |s| dc_offset_correction(s, *tail_fraction))
        }
        NmrNode::Apodization { config } => {
            map_in_d1(node_id, ctx, |s| apply_apodization(s, config).0)
        }
        NmrNode::ZeroFill {
            multiplier,
            target_len,
        } => map_in_d1(node_id, ctx, |s| {
            zero_fill(s, target_len.unwrap_or(0), *multiplier)
        }),
        NmrNode::LinearPrediction {
            method,
            direction,
            order,
            predict_points,
            root_fix,
            replace_initial,
        } => exec_linear_prediction(
            node_id,
            *method,
            *direction,
            *order,
            *predict_points,
            *root_fix,
            *replace_initial,
            ctx,
        ),
        NmrNode::SolventSuppress { method } => {
            try_map_in_d1(node_id, ctx, |s| suppress_solvent(s, method))
        }
        NmrNode::WaveletDenoise { config } => {
            map_in_d1(node_id, ctx, |s| wavelet_denoise(s, config))
        }
        NmrNode::CadzowDenoise { config } => map_in_d1(node_id, ctx, |s| cadzow_denoise(s, config)),
        NmrNode::SavitzkyGolay {
            half_window,
            poly_order,
        } => map_in_d1(node_id, ctx, |s| {
            savitzky_golay_smooth(s, *half_window, *poly_order)
        }),
        NmrNode::NusReconstruct {
            algorithm,
            full_points,
            max_iter,
            threshold_factor,
            zero_fill_factor,
            half_first_point,
        } => exec_nus_reconstruct(
            node_id,
            *algorithm,
            *full_points,
            *max_iter,
            *threshold_factor,
            *zero_fill_factor,
            *half_first_point,
            ctx,
        ),
        NmrNode::Fft1D { half_first_point } => {
            map_in_d1(node_id, ctx, |s| fft_1d(s, *half_first_point))
        }
        NmrNode::Ifft1D => map_in_d1(node_id, ctx, ifft_1d),
        NmrNode::HilbertTransform { exact } => try_map_in_d1(node_id, ctx, |s| {
            if *exact {
                hilbert_reconstruct_exact(s)
            } else {
                hilbert_reconstruct(s)
            }
        }),
        NmrNode::PhaseCorrect {
            phi0_deg,
            phi1_deg,
            pivot_frac,
            auto_entropy,
            allow_first_order,
        } => exec_phase_correct(
            node_id,
            *phi0_deg,
            *phi1_deg,
            *pivot_frac,
            *auto_entropy,
            *allow_first_order,
            ctx,
        ),
        NmrNode::BaselineCorrect {
            method,
            lambda_exp,
            poly_degree,
        } => exec_baseline_correct(node_id, *method, *lambda_exp, *poly_degree, ctx),
        NmrNode::AutoReference1D {
            solvent,
            search_window_ppm,
        } => exec_auto_reference(node_id, solvent, *search_window_ppm, ctx),
        NmrNode::Fft2D {
            transform_f1,
            quadrature_mode,
            f2_p0_deg,
            f2_p1_deg,
            f1_p0_deg,
            f1_p1_deg,
            f2_zero_fill,
            f1_zero_fill,
            remove_df_f2,
        } => exec_fft_2d(
            node_id,
            *transform_f1,
            *quadrature_mode,
            [*f2_p0_deg, *f2_p1_deg, *f1_p0_deg, *f1_p1_deg],
            [*f2_zero_fill, *f1_zero_fill],
            *remove_df_f2,
            ctx,
        ),
        NmrNode::Reference1D {
            observed,
            target,
            sf_mhz,
            carrier_ppm,
        } => exec_reference_1d(node_id, *observed, *target, *sf_mhz, *carrier_ppm, ctx),
        NmrNode::Trace2D {
            axis,
            fixed_ppm,
            projection,
        } => exec_trace_2d(node_id, *axis, *fixed_ppm, *projection, ctx),
        NmrNode::PeakPick {
            snr_threshold,
            min_separation_pts,
            use_magnitude,
        } => exec_peak_pick(
            node_id,
            *snr_threshold,
            *min_separation_pts,
            *use_magnitude,
            ctx,
        ),
        NmrNode::Deconvolve1D {
            lineshape,
            snr_threshold,
            detect_shoulders,
            max_peaks,
        } => exec_deconvolve_1d(
            node_id,
            *lineshape,
            *snr_threshold,
            *detect_shoulders,
            *max_peaks,
            ctx,
        ),
        NmrNode::MultipletAnalyze {
            max_j_hz,
            style,
            format,
            solvent,
        } => exec_multiplet_analyze(node_id, *max_j_hz, *style, *format, solvent.as_deref(), ctx),
        NmrNode::CompareSpectra {
            norm_mode,
            difference,
        } => exec_compare_spectra(node_id, *norm_mode, *difference, ctx),
        NmrNode::CompareMetrics { .. } => exec_compare_metrics(node_id, ctx),
        NmrNode::DynamicsFit {
            model,
            peak_ppms,
            half_window_bins,
        } => exec_dynamics_fit(node_id, *model, peak_ppms, *half_window_bins, ctx),
        NmrNode::SpectrumPlot1D {
            label,
            visible,
            show_real,
            show_imag,
            show_magnitude,
            show_baseline,
        } => get_in_d1(ctx.incoming, &ctx.results.outputs, node_id, 0).map(|signal| {
            let peaks = if signal.domain == Domain::Frequency {
                get_in_peaks(ctx.incoming, &ctx.results.outputs, node_id, 1)
            } else {
                None
            };
            NodeOutput::Plot1D {
                label: label.clone(),
                signal,
                peaks,
                visible: *visible,
                show_real: *show_real,
                show_imag: *show_imag,
                show_magnitude: *show_magnitude,
                show_baseline: *show_baseline,
            }
        }),
        NmrNode::HeatmapPlot2D {
            label,
            visible,
            use_magnitude,
            floor_pct,
            ceil_pct,
            scale,
            opacity,
            view_mode,
            contour_levels,
            contour_factor,
            contour_floor_pct,
            show_projections,
        } => exec_heatmap_plot_2d(
            node_id,
            label,
            *visible,
            *use_magnitude,
            *floor_pct,
            *ceil_pct,
            *scale,
            *opacity,
            *view_mode,
            *contour_levels,
            *contour_factor,
            *contour_floor_pct,
            *show_projections,
            ctx,
        ),
    }
}

fn exec_synthetic_2d(
    rows: usize,
    cols: usize,
    noise_sigma: f64,
    seed: u64,
    quadrature_mode: Option<QuadratureMode>,
) -> Signal2D {
    match quadrature_mode {
        Some(QuadratureMode::StatesTppi) => {
            generate_synthetic_states_tppi_2d(rows.max(16), cols.max(16))
        }
        Some(mode) if mode != QuadratureMode::Undefined => {
            let peaks = [
                (120.0, 8.20, 1.0, 12.0, 10.0),
                (108.5, 7.45, 0.85, 14.0, 12.0),
                (126.0, 7.90, 0.75, 10.0, 9.0),
                (114.0, 6.80, 0.90, 11.0, 11.0),
            ];
            generate_synthetic_2d_quadrature(rows.max(16), cols.max(16), mode, &peaks, 0.0, 0.0)
        }
        _ => generate_synthetic_2d_cosy(rows, cols, noise_sigma, seed),
    }
}

fn exec_loaded_dataset_1d(
    node_id: NodeId,
    dataset_key: &str,
    ctx: &mut ExecContext<'_>,
) -> Option<NodeOutput> {
    if let Some(s) = ctx.datasets_1d.get(dataset_key) {
        Some(NodeOutput::D1(Arc::clone(s)))
    } else {
        ctx.results
            .errors
            .insert(node_id, format!("Dataset '{dataset_key}' not loaded"));
        None
    }
}

fn exec_loaded_dataset_2d(
    node_id: NodeId,
    dataset_key: &str,
    ctx: &mut ExecContext<'_>,
) -> Option<NodeOutput> {
    if let Some(s) = ctx.datasets_2d.get(dataset_key) {
        Some(NodeOutput::D2(Arc::clone(s)))
    } else {
        ctx.results
            .errors
            .insert(node_id, format!("2D dataset '{dataset_key}' not loaded"));
        None
    }
}

#[allow(clippy::too_many_arguments)]
fn exec_linear_prediction(
    node_id: NodeId,
    method: LpMethod,
    direction: LpDirection,
    order: usize,
    predict_points: usize,
    root_fix: RootFixMode,
    replace_initial: bool,
    ctx: &mut ExecContext<'_>,
) -> Option<NodeOutput> {
    let opts = LpOptions {
        method,
        direction,
        order,
        predict_points,
        root_fix,
        replace_initial,
    };
    try_map_in_d1(node_id, ctx, |s| linear_predict_1d(s, &opts))
}

#[allow(clippy::too_many_arguments)]
fn exec_nus_reconstruct(
    node_id: NodeId,
    algorithm: NusAlgorithm,
    full_points: usize,
    max_iter: usize,
    threshold_factor: f64,
    zero_fill_factor: usize,
    half_first_point: bool,
    ctx: &mut ExecContext<'_>,
) -> Option<NodeOutput> {
    let matrix = get_in_d2(ctx.incoming, &ctx.results.outputs, node_id, 0)?;
    let Some(schedule) = matrix.meta.nus_schedule.as_deref() else {
        ctx.results.errors.insert(
            node_id,
            "NUS reconstruction requires a non-empty nus_schedule in dataset metadata.".into(),
        );
        return None;
    };
    let resolved_full = if full_points > 0 {
        full_points
    } else {
        matrix.meta.nus_full_points.unwrap_or(0)
    };
    let opts = NusOptions {
        algorithm,
        full_points: resolved_full,
        max_iter,
        threshold_factor,
        zero_fill_factor: zero_fill_factor.max(2),
        half_first_point,
    };
    match reconstruct_nus_2d(&matrix, schedule, &opts) {
        Ok(out) => Some(NodeOutput::D2(Arc::new(out))),
        Err(e) => {
            ctx.results.errors.insert(node_id, e);
            None
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn exec_phase_correct(
    node_id: NodeId,
    phi0_deg: f64,
    phi1_deg: f64,
    pivot_frac: f64,
    auto_entropy: bool,
    allow_first_order: bool,
    ctx: &mut ExecContext<'_>,
) -> Option<NodeOutput> {
    let signal = get_in_d1(ctx.incoming, &ctx.results.outputs, node_id, 0)?;
    let out = if auto_entropy {
        let (phased, p0, p1) = auto_phase_entropy(&signal, allow_first_order);
        ctx.results.diagnostics.insert(
            node_id,
            NodeDiagnostic::AutoPhase {
                phi0_deg: p0,
                phi1_deg: p1,
            },
        );
        phased
    } else {
        phase_correct(&signal, phi0_deg, phi1_deg, pivot_frac)
    };
    Some(NodeOutput::D1(Arc::new(out)))
}

fn exec_baseline_correct(
    node_id: NodeId,
    method: nmr_dsp::BaselineMethod,
    lambda_exp: f64,
    poly_degree: usize,
    ctx: &mut ExecContext<'_>,
) -> Option<NodeOutput> {
    let signal = get_in_d1(ctx.incoming, &ctx.results.outputs, node_id, 0)?;
    let param = match method {
        nmr_dsp::BaselineMethod::ArPls | nmr_dsp::BaselineMethod::AirPls => {
            10.0_f64.powf(lambda_exp)
        }
        nmr_dsp::BaselineMethod::Polynomial | nmr_dsp::BaselineMethod::Bernstein => {
            poly_degree as f64
        }
    };
    if !param.is_finite() {
        ctx.results.errors.insert(
            node_id,
            format!("Invalid baseline parameter: computed value is {param}"),
        );
        return None;
    }
    Some(NodeOutput::D1(Arc::new(subtract_baseline(
        &signal, method, param,
    ))))
}

fn exec_auto_reference(
    node_id: NodeId,
    solvent: &str,
    search_window_ppm: f64,
    ctx: &mut ExecContext<'_>,
) -> Option<NodeOutput> {
    let Some(sid) = parse_solvent_id(solvent) else {
        ctx.results
            .errors
            .insert(node_id, format!("Unrecognized solvent '{solvent}'"));
        return None;
    };
    let s = get_in_d1(ctx.incoming, &ctx.results.outputs, node_id, 0)?;
    match auto_reference_solvent(&s, sid, search_window_ppm) {
        Ok((sig, info)) => {
            ctx.results.diagnostics.insert(
                node_id,
                NodeDiagnostic::AutoReference {
                    solvent: sid.display_name().to_string(),
                    observed_ppm: info.observed_ppm,
                    target_ppm: info.target_ppm,
                    delta_ppm: info.delta_ppm,
                },
            );
            Some(NodeOutput::D1(Arc::new(sig)))
        }
        Err(e) => {
            ctx.results.errors.insert(node_id, e);
            None
        }
    }
}

fn exec_fft_2d(
    node_id: NodeId,
    transform_f1: bool,
    quadrature_mode: Option<QuadratureMode>,
    phases: [f64; 4],
    zero_fills: [usize; 2],
    remove_df_f2: bool,
    ctx: &mut ExecContext<'_>,
) -> Option<NodeOutput> {
    let s = get_in_d2(ctx.incoming, &ctx.results.outputs, node_id, 0)?;
    let effective_quad = quadrature_mode
        .filter(|&q| q != QuadratureMode::Undefined)
        .unwrap_or(s.meta.quadrature_mode);
    let has_phase = phases.iter().any(|&p| p != 0.0);
    let has_zf = zero_fills[0] > 1 || zero_fills[1] > 1;
    let both_time = s.f1_domain == Domain::Time && s.f2_domain == Domain::Time;
    let any_time = s.f1_domain == Domain::Time || s.f2_domain == Domain::Time;
    let use_phase_sensitive = both_time
        && transform_f1
        && (effective_quad != QuadratureMode::Undefined || has_phase || has_zf || remove_df_f2);

    if use_phase_sensitive {
        let opts = Fft2DPhaseOptions {
            f2_zero_fill_factor: zero_fills[0].max(1),
            f1_zero_fill_factor: zero_fills[1].max(1),
            quadrature_mode: effective_quad,
            remove_digital_filter_f2: remove_df_f2,
            ..Fft2DPhaseOptions::default()
        };
        return match fft_2d_phase_sensitive(&s, &opts) {
            Ok(hc) => {
                let phased =
                    phase_correct_4quad(&hc, phases[0], phases[1], 0.5, phases[2], phases[3], 0.5);
                Some(NodeOutput::D2(Arc::new(phased)))
            }
            Err(e) => {
                ctx.results.errors.insert(node_id, e);
                None
            }
        };
    }

    let transformed = if any_time {
        fft_2d(&s, transform_f1)
    } else {
        (*s).clone()
    };
    if has_phase {
        match hilbert_reconstruct_2d(&transformed) {
            Ok(hc) => {
                let phased =
                    phase_correct_4quad(&hc, phases[0], phases[1], 0.5, phases[2], phases[3], 0.5);
                Some(NodeOutput::D2(Arc::new(phased)))
            }
            Err(e) => {
                ctx.results.errors.insert(node_id, e);
                None
            }
        }
    } else {
        Some(NodeOutput::D2(Arc::new(transformed)))
    }
}

fn exec_reference_1d(
    node_id: NodeId,
    observed: f64,
    target: f64,
    sf_mhz: Option<f64>,
    carrier_ppm: Option<f64>,
    ctx: &mut ExecContext<'_>,
) -> Option<NodeOutput> {
    let signal_arc = get_in_d1(ctx.incoming, &ctx.results.outputs, node_id, 0)?;
    let mut signal = (*signal_arc).clone();
    let result = sf_mhz
        .map_or(Ok(()), |sf| signal.set_observe_frequency(sf))
        .and_then(|()| {
            if let Some(ppm) = carrier_ppm {
                if signal.domain != Domain::Time || !ppm.is_finite() {
                    return Err(
                        "carrier_ppm override requires a finite shift and a time-domain input",
                    );
                }
                signal.meta.axis.carrier_ppm = ppm;
                signal.meta.axis.offset_ppm = None;
            }
            Ok(())
        })
        .and_then(|()| {
            if observed == target
                && (signal.domain == Domain::Frequency || sf_mhz.is_some() || carrier_ppm.is_some())
            {
                Ok(())
            } else {
                signal.reference_ppm(observed, target)
            }
        });
    match result {
        Ok(()) => Some(NodeOutput::D1(Arc::new(signal))),
        Err(e) => {
            ctx.results.errors.insert(node_id, e.into());
            None
        }
    }
}

fn exec_trace_2d(
    node_id: NodeId,
    axis: nmr_dsp::plane::Axis,
    fixed_ppm: f64,
    projection: Option<nmr_dsp::plane::Projection>,
    ctx: &mut ExecContext<'_>,
) -> Option<NodeOutput> {
    let matrix = get_in_d2(ctx.incoming, &ctx.results.outputs, node_id, 0)?;
    let trace = match projection {
        Some(mode) => nmr_dsp::plane::projection(&matrix, axis, mode),
        None => nmr_dsp::plane::slice(&matrix, axis, fixed_ppm),
    };
    match trace {
        Ok(s) => Some(NodeOutput::D1(Arc::new(s))),
        Err(e) => {
            ctx.results.errors.insert(node_id, e.into());
            None
        }
    }
}

fn exec_peak_pick(
    node_id: NodeId,
    snr_threshold: f64,
    min_separation_pts: usize,
    use_magnitude: bool,
    ctx: &mut ExecContext<'_>,
) -> Option<NodeOutput> {
    let s = get_in_d1(ctx.incoming, &ctx.results.outputs, node_id, 0)?;
    if s.domain != Domain::Frequency {
        ctx.results.errors.insert(
            node_id,
            "Peak picking requires a frequency-domain spectrum. Connect a 1D FFT before this node."
                .into(),
        );
        return None;
    }
    Some(NodeOutput::Peaks(Arc::new(pick_peaks(
        &s,
        snr_threshold,
        min_separation_pts,
        use_magnitude,
    ))))
}

fn exec_deconvolve_1d(
    node_id: NodeId,
    lineshape: LineshapeKind,
    snr_threshold: f64,
    detect_shoulders: bool,
    max_peaks: usize,
    ctx: &mut ExecContext<'_>,
) -> Option<NodeOutput> {
    let s = get_in_d1(ctx.incoming, &ctx.results.outputs, node_id, 0)?;
    let opts = GsdOptions {
        lineshape,
        snr_threshold,
        detect_shoulders,
        max_peaks,
        ..GsdOptions::default()
    };
    match deconvolve_1d(&s, &opts) {
        Ok(res) => Some(NodeOutput::Deconvolution(Arc::new(res))),
        Err(e) => {
            ctx.results.errors.insert(node_id, e);
            None
        }
    }
}

fn exec_multiplet_analyze(
    node_id: NodeId,
    max_j_hz: f64,
    style: JournalStyle,
    format: JournalFormat,
    solvent: Option<&str>,
    ctx: &mut ExecContext<'_>,
) -> Option<NodeOutput> {
    let s = get_in_d1(ctx.incoming, &ctx.results.outputs, node_id, 0)?;
    let opts = MultipletOptions {
        max_j_hz,
        ..MultipletOptions::default()
    };
    match analyze_multiplets_from_signal(&s, &opts) {
        Ok(multiplets) => {
            let solv = solvent.or(s.meta.solvent.as_deref());
            let report = format_multiplet_report(
                &multiplets,
                &s.meta.axis.nucleus,
                s.meta.axis.spectrometer_freq_mhz,
                solv,
                style,
                format,
            );
            Some(NodeOutput::Multiplets(Arc::new(report)))
        }
        Err(e) => {
            ctx.results.errors.insert(node_id, e);
            None
        }
    }
}

fn exec_compare_spectra(
    node_id: NodeId,
    norm_mode: NormMode,
    difference: bool,
    ctx: &mut ExecContext<'_>,
) -> Option<NodeOutput> {
    let a = get_in_d1(ctx.incoming, &ctx.results.outputs, node_id, 0)?;
    let b = get_in_d1(ctx.incoming, &ctx.results.outputs, node_id, 1)?;
    let norm_a = match normalize_signal(&a, norm_mode) {
        Ok(s) => s,
        Err(e) => {
            ctx.results.errors.insert(node_id, e);
            return None;
        }
    };
    if !difference {
        return Some(NodeOutput::D1(Arc::new(norm_a)));
    }
    let norm_b = match normalize_signal(&b, norm_mode) {
        Ok(s) => s,
        Err(e) => {
            ctx.results.errors.insert(node_id, e);
            return None;
        }
    };
    match difference_spectrum(&norm_a, &norm_b) {
        Ok(diff) => Some(NodeOutput::D1(Arc::new(diff))),
        Err(e) => {
            ctx.results.errors.insert(node_id, e);
            None
        }
    }
}

fn exec_compare_metrics(node_id: NodeId, ctx: &ExecContext<'_>) -> Option<NodeOutput> {
    let test = get_in_d1(ctx.incoming, &ctx.results.outputs, node_id, 0)?;
    let reference = get_in_d1(ctx.incoming, &ctx.results.outputs, node_id, 1);
    let ref_vec = reference.as_ref().map(|r| r.real());
    Some(NodeOutput::Metrics(compute_metrics(
        &test.real(),
        ref_vec.as_deref(),
    )))
}

fn exec_dynamics_fit(
    node_id: NodeId,
    model: DynamicsModel,
    peak_ppms: &[f64],
    half_window_bins: usize,
    ctx: &mut ExecContext<'_>,
) -> Option<NodeOutput> {
    let matrix = get_in_d2(ctx.incoming, &ctx.results.outputs, node_id, 0)?;
    match analyze_pseudo_2d(&matrix, model, peak_ppms, half_window_bins) {
        Ok(fit) => Some(NodeOutput::Dynamics(Arc::new(fit))),
        Err(e) => {
            ctx.results.errors.insert(node_id, e);
            None
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn exec_heatmap_plot_2d(
    node_id: NodeId,
    label: &str,
    visible: bool,
    use_magnitude: bool,
    floor_pct: f64,
    ceil_pct: f64,
    scale: IntensityScale,
    opacity: f64,
    view_mode: Plot2DMode,
    contour_levels: usize,
    contour_factor: f64,
    contour_floor_pct: f64,
    show_projections: bool,
    ctx: &ExecContext<'_>,
) -> Option<NodeOutput> {
    get_in_d2(ctx.incoming, &ctx.results.outputs, node_id, 0).map(|matrix| NodeOutput::Plot2D {
        label: label.to_owned(),
        matrix,
        visible,
        use_magnitude,
        floor_pct,
        ceil_pct,
        scale,
        opacity,
        view_mode,
        contour_levels,
        contour_factor,
        contour_floor_pct,
        show_projections,
    })
}

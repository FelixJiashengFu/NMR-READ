use super::EvalResults;
use super::topo::IncomingWires;
use crate::nodes::{NmrNode, NodeOutput};
use egui_snarl::NodeId;
use nmr_core::{Domain, PeakList, Signal1D, Signal2D, compute_metrics};
use nmr_dsp::{
    apply_apodization, auto_phase_entropy, cadzow_denoise, dc_offset_correction, fft_1d, fft_2d,
    generate_synthetic_2d_cosy, generate_synthetic_fid, ifft_1d, phase_correct, pick_peaks,
    remove_digital_filter, savitzky_golay_smooth, subtract_baseline, wavelet_denoise, zero_fill,
};
use std::collections::{BTreeMap, HashMap};

pub(super) struct ExecContext<'a> {
    pub incoming: &'a IncomingWires,
    pub datasets_1d: &'a BTreeMap<String, Signal1D>,
    pub datasets_2d: &'a BTreeMap<String, Signal2D>,
    pub results: &'a mut EvalResults,
}

fn get_in_d1_ref<'a>(
    incoming: &IncomingWires,
    outputs: &'a HashMap<NodeId, NodeOutput>,
    node_id: NodeId,
    pin_idx: usize,
) -> Option<&'a Signal1D> {
    let src = incoming.get(&(node_id, pin_idx))?;
    match outputs.get(src)? {
        NodeOutput::D1(s) => Some(s),
        _ => None,
    }
}

fn get_in_d2_ref<'a>(
    incoming: &IncomingWires,
    outputs: &'a HashMap<NodeId, NodeOutput>,
    node_id: NodeId,
    pin_idx: usize,
) -> Option<&'a Signal2D> {
    let src = incoming.get(&(node_id, pin_idx))?;
    match outputs.get(src)? {
        NodeOutput::D2(s) => Some(s),
        _ => None,
    }
}

fn get_in_peaks(
    incoming: &IncomingWires,
    outputs: &HashMap<NodeId, NodeOutput>,
    node_id: NodeId,
    pin_idx: usize,
) -> Option<PeakList> {
    let src = incoming.get(&(node_id, pin_idx))?;
    match outputs.get(src)? {
        NodeOutput::Peaks(p) => Some(p.clone()),
        _ => None,
    }
}

fn map_in_d1(
    node_id: NodeId,
    ctx: &ExecContext<'_>,
    f: impl FnOnce(&Signal1D) -> Signal1D,
) -> Option<NodeOutput> {
    get_in_d1_ref(ctx.incoming, &ctx.results.outputs, node_id, 0).map(|s| NodeOutput::D1(f(s)))
}

/// Execute a single validated node and return its produced output, recording
/// any runtime node error in `ctx.results.errors`.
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
        } => Some(NodeOutput::D1(generate_synthetic_fid(
            *preset,
            *points,
            *sf_mhz,
            *sw_ppm,
            *carrier_ppm,
            *noise_sigma,
            *seed,
        ))),
        NmrNode::Synthetic2DCosy {
            rows,
            cols,
            noise_sigma,
            seed,
        } => Some(NodeOutput::D2(generate_synthetic_2d_cosy(
            *rows,
            *cols,
            *noise_sigma,
            *seed,
        ))),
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
        NmrNode::ZeroFill { multiplier } => {
            map_in_d1(node_id, ctx, |s| zero_fill(s, 0, *multiplier))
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
        NmrNode::Fft1D { half_first_point } => {
            map_in_d1(node_id, ctx, |s| fft_1d(s, *half_first_point))
        }
        NmrNode::Ifft1D => map_in_d1(node_id, ctx, ifft_1d),
        NmrNode::PhaseCorrect {
            phi0_deg,
            phi1_deg,
            pivot_frac,
            auto_entropy,
            allow_first_order,
        } => map_in_d1(node_id, ctx, |s| {
            exec_phase_correct(
                s,
                *phi0_deg,
                *phi1_deg,
                *pivot_frac,
                *auto_entropy,
                *allow_first_order,
            )
        }),
        NmrNode::BaselineCorrect {
            method,
            lambda_exp,
            poly_degree,
        } => map_in_d1(node_id, ctx, |s| {
            exec_baseline_correct(s, *method, *lambda_exp, *poly_degree)
        }),
        NmrNode::Fft2D { transform_f1 } => {
            get_in_d2_ref(ctx.incoming, &ctx.results.outputs, node_id, 0)
                .map(|s| NodeOutput::D2(fft_2d(s, *transform_f1)))
        }
        NmrNode::Reference1D {
            observed,
            target,
            sf_mhz,
        } => exec_reference_1d(node_id, *observed, *target, *sf_mhz, ctx),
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
        NmrNode::CompareMetrics { .. } => exec_compare_metrics(node_id, ctx),
        NmrNode::SpectrumPlot1D {
            label,
            visible,
            show_real,
            show_imag,
            show_magnitude,
            show_baseline,
        } => get_in_d1_ref(ctx.incoming, &ctx.results.outputs, node_id, 0)
            .cloned()
            .map(|signal| {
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
        } => exec_heatmap_plot_2d(node_id, label, *visible, *use_magnitude, *floor_pct, ctx),
    }
}

fn exec_loaded_dataset_1d(
    node_id: NodeId,
    dataset_key: &str,
    ctx: &mut ExecContext<'_>,
) -> Option<NodeOutput> {
    if let Some(s) = ctx.datasets_1d.get(dataset_key) {
        Some(NodeOutput::D1(s.clone()))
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
        Some(NodeOutput::D2(s.clone()))
    } else {
        ctx.results
            .errors
            .insert(node_id, format!("2D dataset '{dataset_key}' not loaded"));
        None
    }
}

fn exec_phase_correct(
    signal: &Signal1D,
    phi0_deg: f64,
    phi1_deg: f64,
    pivot_frac: f64,
    auto_entropy: bool,
    allow_first_order: bool,
) -> Signal1D {
    if auto_entropy {
        auto_phase_entropy(signal, allow_first_order).0
    } else {
        phase_correct(signal, phi0_deg, phi1_deg, pivot_frac)
    }
}

fn exec_baseline_correct(
    signal: &Signal1D,
    method: nmr_dsp::BaselineMethod,
    lambda_exp: f64,
    poly_degree: usize,
) -> Signal1D {
    let param = match method {
        nmr_dsp::BaselineMethod::ArPls => 10.0_f64.powf(lambda_exp),
        nmr_dsp::BaselineMethod::Polynomial => poly_degree as f64,
    };
    subtract_baseline(signal, method, param)
}

fn exec_reference_1d(
    node_id: NodeId,
    observed: f64,
    target: f64,
    sf_mhz: Option<f64>,
    ctx: &mut ExecContext<'_>,
) -> Option<NodeOutput> {
    let mut signal = get_in_d1_ref(ctx.incoming, &ctx.results.outputs, node_id, 0)?.clone();
    let result = sf_mhz
        .map_or(Ok(()), |sf| signal.set_observe_frequency(sf))
        .and_then(|()| {
            if observed == target && signal.domain == Domain::Frequency {
                Ok(())
            } else {
                signal.reference_ppm(observed, target)
            }
        });
    match result {
        Ok(()) => Some(NodeOutput::D1(signal)),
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
    // Borrow the plane. A row extraction should never copy the matrix.
    let trace = {
        let matrix = get_in_d2_ref(ctx.incoming, &ctx.results.outputs, node_id, 0)?;
        match projection {
            Some(mode) => nmr_dsp::plane::projection(matrix, axis, mode),
            None => nmr_dsp::plane::slice(matrix, axis, fixed_ppm),
        }
    };
    match trace {
        Ok(s) => Some(NodeOutput::D1(s)),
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
    let peaks = {
        let s = get_in_d1_ref(ctx.incoming, &ctx.results.outputs, node_id, 0)?;
        if s.domain != Domain::Frequency {
            Err(
                "Peak picking requires a frequency-domain spectrum. Connect a 1D FFT before this node.",
            )
        } else {
            Ok(pick_peaks(
                s,
                snr_threshold,
                min_separation_pts,
                use_magnitude,
            ))
        }
    };
    match peaks {
        Ok(p) => Some(NodeOutput::Peaks(p)),
        Err(msg) => {
            ctx.results.errors.insert(node_id, msg.into());
            None
        }
    }
}

fn exec_compare_metrics(node_id: NodeId, ctx: &ExecContext<'_>) -> Option<NodeOutput> {
    let test = get_in_d1_ref(ctx.incoming, &ctx.results.outputs, node_id, 0)?;
    let reference = get_in_d1_ref(ctx.incoming, &ctx.results.outputs, node_id, 1);
    let ref_vec = reference.map(|r| r.real());
    Some(NodeOutput::Metrics(compute_metrics(
        &test.real(),
        ref_vec.as_deref(),
    )))
}

fn exec_heatmap_plot_2d(
    node_id: NodeId,
    label: &str,
    visible: bool,
    use_magnitude: bool,
    floor_pct: f64,
    ctx: &ExecContext<'_>,
) -> Option<NodeOutput> {
    get_in_d2_ref(ctx.incoming, &ctx.results.outputs, node_id, 0)
        .cloned()
        .map(|matrix| NodeOutput::Plot2D {
            label: label.to_owned(),
            matrix,
            visible,
            use_magnitude,
            floor_pct,
        })
}

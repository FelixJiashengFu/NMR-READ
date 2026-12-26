use super::EvalResults;
use super::topo::IncomingWires;
use crate::graph::NodeId;
use crate::nodes::{NmrNode, NodeOutput};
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

fn get_in_d1(
    incoming: &IncomingWires,
    outputs: &HashMap<NodeId, NodeOutput>,
    node_id: NodeId,
    pin_idx: usize,
) -> Option<Signal1D> {
    let src = incoming.get(&(node_id, pin_idx))?;
    match outputs.get(src)? {
        NodeOutput::D1(s) => Some(s.clone()),
        _ => None,
    }
}

fn get_in_d2(
    incoming: &IncomingWires,
    outputs: &HashMap<NodeId, NodeOutput>,
    node_id: NodeId,
    pin_idx: usize,
) -> Option<Signal2D> {
    let src = incoming.get(&(node_id, pin_idx))?;
    match outputs.get(src)? {
        NodeOutput::D2(s) => Some(s.clone()),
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

/// Execute a single validated node and return its produced output, recording
/// any runtime node error in `ctx.results.errors`.
pub(super) fn execute_node(
    node_id: NodeId,
    node: &NmrNode,
    ctx: &mut ExecContext<'_>,
) -> Option<NodeOutput> {
    match node {
        NmrNode::Synthetic1D { .. }
        | NmrNode::Synthetic2DCosy { .. }
        | NmrNode::LoadedDataset1D { .. }
        | NmrNode::LoadedDataset2D { .. } => execute_source_node(node_id, node, ctx),

        NmrNode::RemoveDigitalFilter { .. }
        | NmrNode::DcOffset { .. }
        | NmrNode::Apodization { .. }
        | NmrNode::ZeroFill { .. }
        | NmrNode::WaveletDenoise { .. }
        | NmrNode::CadzowDenoise { .. }
        | NmrNode::SavitzkyGolay { .. } => execute_conditioning_node(node_id, node, ctx),

        NmrNode::Fft1D { .. }
        | NmrNode::Ifft1D
        | NmrNode::PhaseCorrect { .. }
        | NmrNode::BaselineCorrect { .. }
        | NmrNode::Fft2D { .. }
        | NmrNode::Reference1D { .. }
        | NmrNode::Trace2D { .. } => execute_spectral_node(node_id, node, ctx),

        NmrNode::PeakPick { .. }
        | NmrNode::CompareMetrics { .. }
        | NmrNode::SpectrumPlot1D { .. }
        | NmrNode::HeatmapPlot2D { .. } => execute_analysis_node(node_id, node, ctx),
    }
}

fn execute_source_node(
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
            if let Some(s) = ctx.datasets_1d.get(dataset_key) {
                Some(NodeOutput::D1(s.clone()))
            } else {
                ctx.results
                    .errors
                    .insert(node_id, format!("Dataset '{dataset_key}' not loaded"));
                None
            }
        }
        NmrNode::LoadedDataset2D { dataset_key } => {
            if let Some(s) = ctx.datasets_2d.get(dataset_key) {
                Some(NodeOutput::D2(s.clone()))
            } else {
                ctx.results
                    .errors
                    .insert(node_id, format!("2D dataset '{dataset_key}' not loaded"));
                None
            }
        }
        _ => unreachable!(),
    }
}

fn execute_conditioning_node(
    node_id: NodeId,
    node: &NmrNode,
    ctx: &mut ExecContext<'_>,
) -> Option<NodeOutput> {
    let signal = get_in_d1(ctx.incoming, &ctx.results.outputs, node_id, 0)?;
    let out = match node {
        NmrNode::RemoveDigitalFilter {
            use_override,
            grpdly_override,
        } => remove_digital_filter(&signal, use_override.then_some(*grpdly_override)),
        NmrNode::DcOffset { tail_fraction } => dc_offset_correction(&signal, *tail_fraction),
        NmrNode::Apodization { config } => apply_apodization(&signal, config).0,
        NmrNode::ZeroFill { multiplier } => zero_fill(&signal, 0, *multiplier),
        NmrNode::WaveletDenoise { config } => wavelet_denoise(&signal, config),
        NmrNode::CadzowDenoise { config } => cadzow_denoise(&signal, config),
        NmrNode::SavitzkyGolay {
            half_window,
            poly_order,
        } => savitzky_golay_smooth(&signal, *half_window, *poly_order),
        _ => unreachable!(),
    };
    Some(NodeOutput::D1(out))
}

fn execute_spectral_node(
    node_id: NodeId,
    node: &NmrNode,
    ctx: &mut ExecContext<'_>,
) -> Option<NodeOutput> {
    match node {
        NmrNode::Fft1D { half_first_point } => {
            get_in_d1(ctx.incoming, &ctx.results.outputs, node_id, 0)
                .map(|s| NodeOutput::D1(fft_1d(&s, *half_first_point)))
        }
        NmrNode::Ifft1D => get_in_d1(ctx.incoming, &ctx.results.outputs, node_id, 0)
            .map(|s| NodeOutput::D1(ifft_1d(&s))),
        NmrNode::PhaseCorrect {
            phi0_deg,
            phi1_deg,
            pivot_frac,
            auto_entropy,
            allow_first_order,
        } => get_in_d1(ctx.incoming, &ctx.results.outputs, node_id, 0).map(|s| {
            let out = if *auto_entropy {
                auto_phase_entropy(&s, *allow_first_order).0
            } else {
                phase_correct(&s, *phi0_deg, *phi1_deg, *pivot_frac)
            };
            NodeOutput::D1(out)
        }),
        NmrNode::BaselineCorrect {
            method,
            lambda_exp,
            poly_degree,
        } => get_in_d1(ctx.incoming, &ctx.results.outputs, node_id, 0).and_then(|s| {
            let param = match method {
                nmr_dsp::BaselineMethod::ArPls => 10.0_f64.powf(*lambda_exp),
                nmr_dsp::BaselineMethod::Polynomial => *poly_degree as f64,
            };
            if !param.is_finite() {
                ctx.results.errors.insert(
                    node_id,
                    format!("Invalid baseline parameter: computed value is {param}"),
                );
                return None;
            }
            Some(NodeOutput::D1(subtract_baseline(&s, *method, param)))
        }),
        NmrNode::Fft2D { transform_f1 } => {
            get_in_d2(ctx.incoming, &ctx.results.outputs, node_id, 0)
                .map(|s| NodeOutput::D2(fft_2d(&s, *transform_f1)))
        }
        NmrNode::Reference1D {
            observed,
            target,
            sf_mhz,
        } => get_in_d1(ctx.incoming, &ctx.results.outputs, node_id, 0).and_then(|mut signal| {
            let result = sf_mhz
                .map_or(Ok(()), |sf| signal.set_observe_frequency(sf))
                .and_then(|()| {
                    if observed == target && signal.domain == Domain::Frequency {
                        Ok(())
                    } else {
                        signal.reference_ppm(*observed, *target)
                    }
                });
            match result {
                Ok(()) => Some(NodeOutput::D1(signal)),
                Err(e) => {
                    ctx.results.errors.insert(node_id, e.into());
                    None
                }
            }
        }),
        NmrNode::Trace2D {
            axis,
            fixed_ppm,
            projection,
        } => {
            // Borrow the plane. A row extraction should never copy the matrix.
            let src = ctx.incoming[&(node_id, 0)];
            let Some(NodeOutput::D2(matrix)) = ctx.results.outputs.get(&src) else {
                unreachable!()
            };
            let trace = match projection {
                Some(mode) => nmr_dsp::plane::projection(matrix, *axis, *mode),
                None => nmr_dsp::plane::slice(matrix, *axis, *fixed_ppm),
            };
            match trace {
                Ok(s) => Some(NodeOutput::D1(s)),
                Err(e) => {
                    ctx.results.errors.insert(node_id, e.into());
                    None
                }
            }
        }
        _ => unreachable!(),
    }
}

fn execute_analysis_node(
    node_id: NodeId,
    node: &NmrNode,
    ctx: &mut ExecContext<'_>,
) -> Option<NodeOutput> {
    match node {
        NmrNode::PeakPick {
            snr_threshold,
            min_separation_pts,
            use_magnitude,
        } => get_in_d1(ctx.incoming, &ctx.results.outputs, node_id, 0).and_then(|s| {
            if s.domain != Domain::Frequency {
                ctx.results.errors.insert(
                    node_id,
                    "Peak picking requires a frequency-domain spectrum. Connect a 1D FFT before this node.".into(),
                );
                return None;
            }
            Some(NodeOutput::Peaks(pick_peaks(
                &s,
                *snr_threshold,
                *min_separation_pts,
                *use_magnitude,
            )))
        }),
        NmrNode::CompareMetrics { .. } => {
            let test = get_in_d1(ctx.incoming, &ctx.results.outputs, node_id, 0);
            let reference = get_in_d1(ctx.incoming, &ctx.results.outputs, node_id, 1);
            test.map(|t| {
                let ref_vec = reference.as_ref().map(|r| r.real());
                NodeOutput::Metrics(compute_metrics(&t.real(), ref_vec.as_deref()))
            })
        }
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
        } => get_in_d2(ctx.incoming, &ctx.results.outputs, node_id, 0).map(|matrix| {
            NodeOutput::Plot2D {
                label: label.clone(),
                matrix,
                visible: *visible,
                use_magnitude: *use_magnitude,
                floor_pct: *floor_pct,
            }
        }),
        _ => unreachable!(),
    }
}

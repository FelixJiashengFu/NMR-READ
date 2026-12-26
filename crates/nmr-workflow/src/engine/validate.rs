use super::EvalResults;
use super::topo::IncomingWires;
use crate::graph::NodeId;
use crate::nodes::{NmrNode, NodeOutput, PinKind};

/// Result of validating a node's parameters and connected input pins.
pub(super) struct InputValidation {
    /// Blocking error that prevents the node from executing.
    pub blocked_error: Option<String>,
    /// Non-blocking diagnostic for an invalid optional pin.
    pub note_error: Option<String>,
}

fn pin_kind_name(kind: PinKind) -> &'static str {
    match kind {
        PinKind::Signal1D => "1D signal",
        PinKind::Signal2D => "2D signal",
        PinKind::PeakList => "peak list",
    }
}

fn output_kind_name(out: &NodeOutput) -> &'static str {
    match out {
        NodeOutput::D1(_) => "1D signal",
        NodeOutput::D2(_) => "2D signal",
        NodeOutput::Peaks(_) => "peak list",
        NodeOutput::Metrics(_) => "metrics",
        NodeOutput::Plot1D { .. } => "1D plot",
        NodeOutput::Plot2D { .. } => "2D plot",
    }
}

fn output_matches(out: &NodeOutput, kind: PinKind) -> bool {
    matches!(
        (out, kind),
        (NodeOutput::D1(_), PinKind::Signal1D)
            | (NodeOutput::D2(_), PinKind::Signal2D)
            | (NodeOutput::Peaks(_), PinKind::PeakList)
    )
}

/// Definite parameter errors that would otherwise panic or silently yield empty
/// data (reachable via a hand-edited `.nmrflow.json`, bypassing UI sliders).
fn validation_error(node: &NmrNode) -> Option<String> {
    match node {
        NmrNode::Synthetic1D {
            points,
            sf_mhz,
            sw_ppm,
            carrier_ppm,
            noise_sigma,
            ..
        } => {
            if *points == 0 {
                Some("Invalid parameters: point count is 0".into())
            } else if !sf_mhz.is_finite() || *sf_mhz <= 0.0 {
                Some(format!(
                    "Invalid parameters: spectrometer frequency {sf_mhz} MHz must be finite and > 0"
                ))
            } else if !sw_ppm.is_finite() || *sw_ppm <= 0.0 {
                Some(format!(
                    "Invalid parameters: sweep width {sw_ppm} ppm must be finite and > 0"
                ))
            } else if !(sw_ppm * sf_mhz).is_finite() || (sw_ppm * sf_mhz) <= 0.0 {
                Some(format!(
                    "Invalid parameters: sweep width {sw_ppm} ppm at {sf_mhz} MHz must yield a finite positive Hz width"
                ))
            } else if !carrier_ppm.is_finite() {
                Some(format!(
                    "Invalid parameters: carrier {carrier_ppm} ppm must be finite"
                ))
            } else if !noise_sigma.is_finite() || *noise_sigma < 0.0 {
                Some(format!(
                    "Invalid parameters: noise sigma {noise_sigma} must be finite and >= 0"
                ))
            } else {
                None
            }
        }
        NmrNode::Synthetic2DCosy { rows, cols, .. } if *rows == 0 || *cols == 0 => Some(format!(
            "Invalid parameters: 2D size is {rows}x{cols} (rows and cols must be > 0)"
        )),
        NmrNode::BaselineCorrect {
            method: nmr_dsp::BaselineMethod::ArPls,
            lambda_exp,
            ..
        } if !lambda_exp.is_finite() || !(0.0..=15.0).contains(lambda_exp) => Some(format!(
            "Invalid parameters: log10(lambda) is {lambda_exp} (must be finite and within 0..=15)"
        )),
        NmrNode::BaselineCorrect {
            method: nmr_dsp::BaselineMethod::Polynomial,
            poly_degree,
            ..
        } if *poly_degree == 0 => {
            Some("Invalid parameters: polynomial degree is 0 (must be >= 1)".into())
        }
        _ => None,
    }
}

fn required_inputs(node: &NmrNode) -> &'static [(usize, PinKind)] {
    match node {
        NmrNode::Synthetic1D { .. }
        | NmrNode::Synthetic2DCosy { .. }
        | NmrNode::LoadedDataset1D { .. }
        | NmrNode::LoadedDataset2D { .. } => &[],
        NmrNode::Trace2D { .. } | NmrNode::Fft2D { .. } | NmrNode::HeatmapPlot2D { .. } => {
            &[(0, PinKind::Signal2D)]
        }
        NmrNode::CompareMetrics { .. } | NmrNode::SpectrumPlot1D { .. } => {
            &[(0, PinKind::Signal1D)]
        }
        _ => &[(0, PinKind::Signal1D)],
    }
}

fn optional_input(node: &NmrNode) -> Option<(usize, PinKind)> {
    match node {
        NmrNode::CompareMetrics { .. } => Some((1, PinKind::Signal1D)),
        NmrNode::SpectrumPlot1D { .. } => Some((1, PinKind::PeakList)),
        _ => None,
    }
}

fn check_input_pin(
    node_id: NodeId,
    node: &NmrNode,
    pin_idx: usize,
    expected: PinKind,
    incoming: &IncomingWires,
    results: &EvalResults,
) -> Option<String> {
    let label = node
        .input_pins()
        .get(pin_idx)
        .map(|(l, _)| *l)
        .unwrap_or("input");
    let Some(&src) = incoming.get(&(node_id, pin_idx)) else {
        return Some(format!(
            "Missing required input '{label}': connect a {} output to this pin",
            pin_kind_name(expected)
        ));
    };
    if let Some(up) = results.errors.get(&src) {
        return Some(format!(
            "Input '{label}' unavailable: upstream node #{} failed: {up}",
            src.0
        ));
    }
    match results.outputs.get(&src) {
        Some(out) if output_matches(out, expected) => None,
        Some(out) => Some(format!(
            "Input '{label}' type mismatch: pin expects a {} but node #{} produces a {}",
            pin_kind_name(expected),
            src.0,
            output_kind_name(out)
        )),
        None => Some(format!(
            "Input '{label}' unavailable: upstream node #{} produced no output",
            src.0
        )),
    }
}

/// Validate required and optional pins before evaluating a node.
///
/// Missing required wires, wrong-kind wires (from hand-edited workflows), or
/// failed upstreams produce a blocking error. Optional pins that are wired but
/// invalid produce a non-blocking note so the node still evaluates without them.
pub(super) fn validate_node_inputs(
    node_id: NodeId,
    node: &NmrNode,
    incoming: &IncomingWires,
    results: &EvalResults,
) -> InputValidation {
    let blocked_error = validation_error(node).or_else(|| {
        required_inputs(node)
            .iter()
            .find_map(|&(idx, kind)| check_input_pin(node_id, node, idx, kind, incoming, results))
    });
    let note_error = if blocked_error.is_none() {
        optional_input(node).and_then(|(idx, kind)| {
            incoming.get(&(node_id, idx))?;
            check_input_pin(node_id, node, idx, kind, incoming, results)
                .map(|e| format!("{e}; continuing without this optional input"))
        })
    } else {
        None
    };
    InputValidation {
        blocked_error,
        note_error,
    }
}

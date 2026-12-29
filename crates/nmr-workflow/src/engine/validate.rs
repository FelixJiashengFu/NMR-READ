use super::EvalResults;
use super::topo::IncomingWires;
use crate::graph::NodeId;
use crate::nodes::{NmrNode, NodeOutput, PinKind, PinSpec};

/// Result of validating a node's parameters and connected input pins.
pub(super) struct InputValidation {
    /// Blocking error that prevents the node from executing.
    pub blocked_error: Option<String>,
    /// Non-blocking diagnostic for an invalid optional pin.
    pub note_error: Option<String>,
}

fn output_kind_name(out: &NodeOutput) -> &'static str {
    match out {
        NodeOutput::D1(_) => "1D signal",
        NodeOutput::D2(_) => "2D signal",
        NodeOutput::Peaks(_) => "peak list",
        NodeOutput::Deconvolution(_) => "deconvolution",
        NodeOutput::Multiplets(_) => "multiplets",
        NodeOutput::Dynamics(_) => "dynamics fit",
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
            | (NodeOutput::Deconvolution(_), PinKind::Deconvolution)
            | (NodeOutput::Multiplets(_), PinKind::Multiplets)
            | (NodeOutput::Dynamics(_), PinKind::Dynamics)
    )
}

fn check_input_pin(
    node_id: NodeId,
    pin_idx: usize,
    spec: PinSpec,
    incoming: &IncomingWires,
    results: &EvalResults,
) -> Option<String> {
    let label = spec.label;
    let expected = spec.kind;
    let Some(&src) = incoming.get(&(node_id, pin_idx)) else {
        return Some(format!(
            "Missing required input '{label}': connect a {} output to this pin",
            expected.label()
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
            expected.label(),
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
    let pins = node.input_pins();
    let blocked_error = node.validate_params().or_else(|| {
        pins.iter()
            .enumerate()
            .filter(|(_, spec)| spec.required)
            .find_map(|(idx, &spec)| check_input_pin(node_id, idx, spec, incoming, results))
    });
    let note_error = if blocked_error.is_none() {
        pins.iter()
            .enumerate()
            .filter(|(_, spec)| !spec.required)
            .find_map(|(idx, &spec)| {
                incoming.get(&(node_id, idx))?;
                check_input_pin(node_id, idx, spec, incoming, results)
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

#[cfg(test)]
mod tests {
    use super::*;
    use nmr_core::{AcquisitionParams, Domain, PeakList, Signal1D, Signal2D};
    use std::collections::HashMap;
    use std::sync::Arc;

    fn sample_d1() -> NodeOutput {
        NodeOutput::D1(Arc::new(Signal1D::new(
            vec![Default::default()],
            Domain::Frequency,
            AcquisitionParams::default(),
        )))
    }

    fn sample_d2() -> NodeOutput {
        NodeOutput::D2(Arc::new(Signal2D::new(
            1,
            1,
            vec![Default::default()],
            Domain::Frequency,
            Domain::Frequency,
            AcquisitionParams::default(),
        )))
    }

    fn sample_peaks() -> NodeOutput {
        NodeOutput::Peaks(Arc::new(PeakList {
            peaks: Vec::new(),
            integrals: Vec::new(),
            noise_sigma: 0.0,
        }))
    }

    #[test]
    fn honors_required_pins_for_1d_and_2d_nodes() {
        let incoming: IncomingWires = HashMap::new();
        let results = EvalResults::default();

        let fft_1d = NmrNode::default_fft_1d();
        let v1 = validate_node_inputs(NodeId(1), &fft_1d, &incoming, &results);
        assert!(v1.blocked_error.as_deref().is_some_and(|e| {
            e.contains("Missing required input 'Signal'") && e.contains("1D signal")
        }));
        assert!(v1.note_error.is_none());

        let fft_2d = NmrNode::default_fft_2d();
        let v2 = validate_node_inputs(NodeId(2), &fft_2d, &incoming, &results);
        assert!(v2.blocked_error.as_deref().is_some_and(|e| {
            e.contains("Missing required input '2D Matrix'") && e.contains("2D signal")
        }));
        assert!(v2.note_error.is_none());
    }

    #[test]
    fn honors_required_and_optional_pins_for_multi_input_nodes() {
        let mut results = EvalResults::default();
        results.outputs.insert(NodeId(10), sample_d1());
        results.outputs.insert(NodeId(20), sample_d2());
        results.outputs.insert(NodeId(30), sample_peaks());

        // CompareMetrics: pin 0 (Test, 1D) required, pin 1 (Reference, 1D) optional.
        let compare = NmrNode::default_compare_metrics();
        let mut incoming = HashMap::new();
        incoming.insert((NodeId(1), 0), NodeId(10));
        let ok = validate_node_inputs(NodeId(1), &compare, &incoming, &results);
        assert!(ok.blocked_error.is_none());
        assert!(ok.note_error.is_none());

        // Wrong kind on optional pin 1 yields a non-blocking note, not a block.
        incoming.insert((NodeId(1), 1), NodeId(20));
        let note = validate_node_inputs(NodeId(1), &compare, &incoming, &results);
        assert!(note.blocked_error.is_none());
        assert!(
            note.note_error
                .as_deref()
                .is_some_and(|e| e.contains("Reference")
                    && e.contains("type mismatch")
                    && e.contains("continuing without this optional input"))
        );

        // SpectrumPlot1D: pin 0 (Signal, 1D) required, pin 1 (Peaks (opt), PeakList) optional.
        let plot = NmrNode::default_spectrum_plot_1d();
        let mut plot_in = HashMap::new();
        plot_in.insert((NodeId(2), 0), NodeId(10));
        let ok_no_peaks = validate_node_inputs(NodeId(2), &plot, &plot_in, &results);
        assert!(ok_no_peaks.blocked_error.is_none());
        assert!(ok_no_peaks.note_error.is_none());

        plot_in.insert((NodeId(2), 1), NodeId(30));
        let ok_with_peaks = validate_node_inputs(NodeId(2), &plot, &plot_in, &results);
        assert!(ok_with_peaks.blocked_error.is_none());
        assert!(ok_with_peaks.note_error.is_none());

        // Wrong kind on optional peaks pin yields non-blocking note.
        plot_in.insert((NodeId(2), 1), NodeId(10));
        let bad_peaks = validate_node_inputs(NodeId(2), &plot, &plot_in, &results);
        assert!(bad_peaks.blocked_error.is_none());
        assert!(
            bad_peaks
                .note_error
                .as_deref()
                .is_some_and(|e| e.contains("Peaks (opt)")
                    && e.contains("peak list")
                    && e.contains("continuing without this optional input"))
        );

        // Missing required pin 0 blocks even when optional pin 1 is valid.
        plot_in.remove(&(NodeId(2), 0));
        plot_in.insert((NodeId(2), 1), NodeId(30));
        let missing_req = validate_node_inputs(NodeId(2), &plot, &plot_in, &results);
        assert!(
            missing_req
                .blocked_error
                .as_deref()
                .is_some_and(|e| e.contains("Missing required input 'Signal'"))
        );
        assert!(missing_req.note_error.is_none());
    }
}

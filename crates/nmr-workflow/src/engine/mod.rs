mod exec;
mod topo;
mod validate;

use crate::graph::{NodeId, Wire, WorkflowDocument, WorkflowGraph, WorkflowNode};
use crate::nodes::{NmrNode, NodeOutput};
use nmr_core::{Signal1D, Signal2D};
use nmr_io::LoadedDataset;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

use exec::{ExecContext, execute_node};
use topo::{IncomingWires, build_incoming_wires, topological_sort};
use validate::validate_node_inputs;

/// Default monotonic/wall clock in milliseconds (returns `0.0` on wasm32; callers
/// such as `nmr-read-gui` can supply `performance.now()` via `evaluate_graph_with_clock`).
#[cfg(not(target_arch = "wasm32"))]
fn default_now_ms() -> f64 {
    use std::time::{SystemTime, UNIX_EPOCH};
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64() * 1000.0)
        .unwrap_or(0.0)
}

#[cfg(target_arch = "wasm32")]
fn default_now_ms() -> f64 {
    0.0
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct PinFingerprint {
    pin_idx: usize,
    src_node: NodeId,
    src_version: Option<u64>,
    src_error: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct NodeFingerprint {
    params_json: Vec<u8>,
    dataset_rev: Option<u64>,
    inputs: Vec<PinFingerprint>,
}

/// Structured runtime diagnostics emitted by nodes during evaluation.
#[derive(Debug, Clone, PartialEq)]
pub enum NodeDiagnostic {
    AutoPhase {
        phi0_deg: f64,
        phi1_deg: f64,
    },
    AutoReference {
        solvent: String,
        observed_ppm: f64,
        target_ppm: f64,
        delta_ppm: f64,
    },
}

/// Evaluation results and memoization cache for the node graph.
#[derive(Default)]
pub struct EvalResults {
    pub outputs: HashMap<NodeId, NodeOutput>,
    pub timings_ms: HashMap<NodeId, f64>,
    pub errors: HashMap<NodeId, String>,
    pub diagnostics: HashMap<NodeId, NodeDiagnostic>,
    pub total_ms: f64,
    pub output_versions: HashMap<NodeId, u64>,
    pub changed_nodes: HashSet<NodeId>,
    pub invalidated_textures_2d: HashSet<NodeId>,
    fingerprints: HashMap<NodeId, NodeFingerprint>,
    next_version: u64,
    dataset_1d_revs: HashMap<String, (Arc<Signal1D>, u64)>,
    dataset_2d_revs: HashMap<String, (Arc<Signal2D>, u64)>,
    next_dataset_rev: u64,
}

impl EvalResults {
    /// Clear all cached node outputs, errors, diagnostics, timings, and fingerprints so the
    /// next incremental evaluation re-runs the entire graph from scratch.
    pub fn clear_cache(&mut self) {
        self.outputs.clear();
        self.timings_ms.clear();
        self.errors.clear();
        self.diagnostics.clear();
        self.output_versions.clear();
        self.changed_nodes.clear();
        self.invalidated_textures_2d.clear();
        self.fingerprints.clear();
        self.total_ms = 0.0;
    }

    fn bump_version(&mut self) -> u64 {
        self.next_version = self.next_version.wrapping_add(1);
        if self.next_version == 0 {
            self.next_version = 1;
        }
        self.next_version
    }

    fn resolve_dataset_1d_rev(
        &mut self,
        key: &str,
        datasets_1d: &BTreeMap<String, Arc<Signal1D>>,
    ) -> Option<u64> {
        let Some(current) = datasets_1d.get(key) else {
            self.dataset_1d_revs.remove(key);
            return None;
        };
        if let Some((cached, rev)) = self.dataset_1d_revs.get(key)
            && Arc::ptr_eq(cached, current)
        {
            return Some(*rev);
        }
        self.next_dataset_rev = self.next_dataset_rev.wrapping_add(1);
        let rev = self.next_dataset_rev;
        self.dataset_1d_revs
            .insert(key.to_owned(), (Arc::clone(current), rev));
        Some(rev)
    }

    fn resolve_dataset_2d_rev(
        &mut self,
        key: &str,
        datasets_2d: &BTreeMap<String, Arc<Signal2D>>,
    ) -> Option<u64> {
        let Some(current) = datasets_2d.get(key) else {
            self.dataset_2d_revs.remove(key);
            return None;
        };
        if let Some((cached, rev)) = self.dataset_2d_revs.get(key)
            && Arc::ptr_eq(cached, current)
        {
            return Some(*rev);
        }
        self.next_dataset_rev = self.next_dataset_rev.wrapping_add(1);
        let rev = self.next_dataset_rev;
        self.dataset_2d_revs
            .insert(key.to_owned(), (Arc::clone(current), rev));
        Some(rev)
    }
}

fn same_heatmap_texture(prev: Option<&NodeOutput>, next: Option<&NodeOutput>) -> bool {
    matches!(
        (prev, next),
        (
            Some(NodeOutput::Plot2D {
                matrix: prev_m,
                use_magnitude: prev_mag,
                floor_pct: prev_floor,
                ceil_pct: prev_ceil,
                scale: prev_scale,
                opacity: prev_opacity,
                ..
            }),
            Some(NodeOutput::Plot2D {
                matrix: next_m,
                use_magnitude: next_mag,
                floor_pct: next_floor,
                ceil_pct: next_ceil,
                scale: next_scale,
                opacity: next_opacity,
                ..
            }),
        ) if Arc::ptr_eq(prev_m, next_m)
            && prev_mag == next_mag
            && prev_floor.to_bits() == next_floor.to_bits()
            && prev_ceil.to_bits() == next_ceil.to_bits()
            && prev_scale == next_scale
            && prev_opacity.to_bits() == next_opacity.to_bits()
    )
}

fn compute_node_fingerprint(
    node_id: NodeId,
    node: &NmrNode,
    incoming: &IncomingWires,
    datasets_1d: &BTreeMap<String, Arc<Signal1D>>,
    datasets_2d: &BTreeMap<String, Arc<Signal2D>>,
    results: &mut EvalResults,
) -> Option<NodeFingerprint> {
    let params_json = serde_json::to_vec(node).ok()?;
    let dataset_rev = match node {
        NmrNode::LoadedDataset1D { dataset_key } => {
            results.resolve_dataset_1d_rev(dataset_key, datasets_1d)
        }
        NmrNode::LoadedDataset2D { dataset_key } => {
            results.resolve_dataset_2d_rev(dataset_key, datasets_2d)
        }
        _ => None,
    };
    let mut inputs: Vec<PinFingerprint> = incoming
        .iter()
        .filter(|&(&(dst, _), _)| dst == node_id)
        .map(|(&(_, pin_idx), &src_node)| PinFingerprint {
            pin_idx,
            src_node,
            src_version: results.output_versions.get(&src_node).copied(),
            src_error: results.errors.get(&src_node).cloned(),
        })
        .collect();
    inputs.sort_by_key(|p| p.pin_idx);
    Some(NodeFingerprint {
        params_json,
        dataset_rev,
        inputs,
    })
}

/// Evaluate all nodes in a `WorkflowGraph` in deterministic topological order.
pub fn evaluate_graph(
    graph: &WorkflowGraph,
    datasets_1d: &BTreeMap<String, Arc<Signal1D>>,
    datasets_2d: &BTreeMap<String, Arc<Signal2D>>,
) -> EvalResults {
    let mut results = EvalResults::default();
    evaluate_nodes_incremental(
        &graph.nodes,
        &graph.wires,
        datasets_1d,
        datasets_2d,
        &mut results,
        default_now_ms,
    );
    results
}

/// Evaluate all nodes in a `WorkflowDocument` in deterministic topological order.
pub fn evaluate_document(
    doc: &WorkflowDocument,
    datasets_1d: &BTreeMap<String, Arc<Signal1D>>,
    datasets_2d: &BTreeMap<String, Arc<Signal2D>>,
) -> EvalResults {
    let mut results = EvalResults::default();
    evaluate_nodes_incremental(
        &doc.nodes,
        &doc.wires,
        datasets_1d,
        datasets_2d,
        &mut results,
        default_now_ms,
    );
    results
}

/// Evaluate all nodes in `graph` using a caller-provided millisecond clock.
pub fn evaluate_graph_with_clock(
    graph: &WorkflowGraph,
    datasets_1d: &BTreeMap<String, Arc<Signal1D>>,
    datasets_2d: &BTreeMap<String, Arc<Signal2D>>,
    now_ms: impl Fn() -> f64,
) -> EvalResults {
    let mut results = EvalResults::default();
    evaluate_nodes_incremental(
        &graph.nodes,
        &graph.wires,
        datasets_1d,
        datasets_2d,
        &mut results,
        now_ms,
    );
    results
}

/// Incrementally evaluate `graph` in topological order using the default clock.
pub fn evaluate_graph_incremental(
    graph: &WorkflowGraph,
    datasets_1d: &BTreeMap<String, Arc<Signal1D>>,
    datasets_2d: &BTreeMap<String, Arc<Signal2D>>,
    results: &mut EvalResults,
) {
    evaluate_nodes_incremental(
        &graph.nodes,
        &graph.wires,
        datasets_1d,
        datasets_2d,
        results,
        default_now_ms,
    );
}

/// Incrementally evaluate `graph` in topological order using a caller-provided millisecond clock.
pub fn evaluate_graph_incremental_with_clock(
    graph: &WorkflowGraph,
    datasets_1d: &BTreeMap<String, Arc<Signal1D>>,
    datasets_2d: &BTreeMap<String, Arc<Signal2D>>,
    results: &mut EvalResults,
    now_ms: impl Fn() -> f64,
) {
    evaluate_nodes_incremental(
        &graph.nodes,
        &graph.wires,
        datasets_1d,
        datasets_2d,
        results,
        now_ms,
    );
}

/// Incrementally evaluate all nodes in topological order, reusing cached outputs
/// and timings from `results` for every node whose input fingerprint is unchanged.
fn evaluate_nodes_incremental(
    nodes: &BTreeMap<NodeId, WorkflowNode>,
    wires: &[Wire],
    datasets_1d: &BTreeMap<String, Arc<Signal1D>>,
    datasets_2d: &BTreeMap<String, Arc<Signal2D>>,
    results: &mut EvalResults,
    now_ms: impl Fn() -> f64,
) {
    let t_start = now_ms();
    let incoming = build_incoming_wires(wires);
    let topo = topological_sort(nodes, &incoming);

    let mut prev_outputs = std::mem::take(&mut results.outputs);
    let mut prev_errors = std::mem::take(&mut results.errors);
    let mut prev_diagnostics = std::mem::take(&mut results.diagnostics);
    let mut prev_timings = std::mem::take(&mut results.timings_ms);
    let prev_fingerprints = std::mem::take(&mut results.fingerprints);
    let mut prev_versions = std::mem::take(&mut results.output_versions);
    results.changed_nodes.clear();
    results.invalidated_textures_2d.clear();

    for (cycle_id, err_msg) in topo.cycle_errors {
        let prev_out = prev_outputs.remove(&cycle_id);
        let prev_err = prev_errors.remove(&cycle_id);
        let changed = prev_out.is_some() || prev_err.as_deref() != Some(err_msg.as_str());
        if changed {
            results.changed_nodes.insert(cycle_id);
            if matches!(prev_out, Some(NodeOutput::Plot2D { .. })) {
                results.invalidated_textures_2d.insert(cycle_id);
            }
            let ver = results.bump_version();
            results.output_versions.insert(cycle_id, ver);
        } else if let Some(ver) = prev_versions.remove(&cycle_id) {
            results.output_versions.insert(cycle_id, ver);
        }
        results.errors.insert(cycle_id, err_msg);
    }

    for node_id in topo.order {
        let Some(node) = nodes.get(&node_id).map(|n| &n.value) else {
            continue;
        };
        let fingerprint =
            compute_node_fingerprint(node_id, node, &incoming, datasets_1d, datasets_2d, results);
        let cache_hit = fingerprint
            .as_ref()
            .zip(prev_fingerprints.get(&node_id))
            .is_some_and(|(cur, prev)| cur == prev)
            && prev_versions.contains_key(&node_id);

        if cache_hit {
            if let Some(out) = prev_outputs.remove(&node_id) {
                results.outputs.insert(node_id, out);
            }
            if let Some(err) = prev_errors.remove(&node_id) {
                results.errors.insert(node_id, err);
            }
            if let Some(diag) = prev_diagnostics.remove(&node_id) {
                results.diagnostics.insert(node_id, diag);
            }
            if let Some(ms) = prev_timings.remove(&node_id) {
                results.timings_ms.insert(node_id, ms);
            }
            if let Some(ver) = prev_versions.remove(&node_id) {
                results.output_versions.insert(node_id, ver);
            }
            if let Some(fp) = fingerprint {
                results.fingerprints.insert(node_id, fp);
            }
            continue;
        }

        let prev_out = prev_outputs.remove(&node_id);
        let t0 = now_ms();
        let validation = validate_node_inputs(node_id, node, &incoming, results);

        let produced = if let Some(err) = validation.blocked_error {
            results.errors.insert(node_id, err);
            None
        } else {
            if let Some(note) = validation.note_error {
                results.errors.insert(node_id, note);
            }
            let mut ctx = ExecContext {
                incoming: &incoming,
                datasets_1d,
                datasets_2d,
                results,
            };
            execute_node(node_id, node, &mut ctx)
        };

        if let Some(val) = produced {
            results.outputs.insert(node_id, val);
        }
        results.timings_ms.insert(node_id, (now_ms() - t0).max(0.0));

        let ver = results.bump_version();
        results.output_versions.insert(node_id, ver);
        results.changed_nodes.insert(node_id);
        if (matches!(node, NmrNode::HeatmapPlot2D { .. })
            || matches!(prev_out, Some(NodeOutput::Plot2D { .. })))
            && !same_heatmap_texture(prev_out.as_ref(), results.outputs.get(&node_id))
        {
            results.invalidated_textures_2d.insert(node_id);
        }
        if let Some(fp) = fingerprint {
            results.fingerprints.insert(node_id, fp);
        }
    }

    results
        .dataset_1d_revs
        .retain(|k, _| datasets_1d.contains_key(k));
    results
        .dataset_2d_revs
        .retain(|k, _| datasets_2d.contains_key(k));
    results.total_ms = (now_ms() - t_start).max(0.0);
}

pub fn register_loaded_dataset(
    name: String,
    ds: LoadedDataset,
    datasets_1d: &mut BTreeMap<String, Arc<Signal1D>>,
    datasets_2d: &mut BTreeMap<String, Arc<Signal2D>>,
) -> (bool, String) {
    // Reopening sample.csv from a second folder must not replace the data
    // already used by existing branches or their integration regions.
    let base = name;
    let mut name = base.clone();
    let mut suffix = 1;
    while datasets_1d.contains_key(&name) || datasets_2d.contains_key(&name) {
        suffix += 1;
        name = format!("{base} ({suffix})");
    }
    match ds {
        LoadedDataset::D1(s) => {
            datasets_1d.insert(name.clone(), Arc::new(s));
            (false, name)
        }
        LoadedDataset::D2(s2) => {
            datasets_2d.insert(name.clone(), Arc::new(s2));
            (true, name)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::{AnalysisSettings, evaluate_saved_integrals};
    use crate::graph::{InPinId, NodePos, OutPinId, WorkflowDocument, WorkflowGraph};
    use crate::nodes::{NmrNode, WorkflowPreset};
    use crate::presets::build_preset_graph;

    fn eval(graph: &WorkflowGraph) -> EvalResults {
        evaluate_graph(graph, &BTreeMap::new(), &BTreeMap::new())
    }

    fn err_of(res: &EvalResults, id: NodeId) -> String {
        res.errors.get(&id).cloned().unwrap_or_else(|| {
            panic!(
                "node #{} should have an error, outputs: {:?}",
                id.0,
                res.outputs.keys().map(|k| k.0).collect::<Vec<_>>()
            )
        })
    }

    #[test]
    fn plane_projection_and_reference_chain_roundtrips_as_real_1d() {
        use nmr_dsp::plane::{Axis, Projection};
        let mut g = build_preset_graph(WorkflowPreset::Cosy2D);
        let fft = g
            .node_ids()
            .find(|(_, n)| matches!(n, NmrNode::Fft2D { .. }))
            .unwrap()
            .0;
        let trace = g.insert_node(
            NodePos::new(0., 0.),
            NmrNode::Trace2D {
                axis: Axis::F2,
                fixed_ppm: 0.,
                projection: Some(Projection::MaxMagnitude),
            },
        );
        let cal = g.insert_node(
            NodePos::new(0., 0.),
            NmrNode::Reference1D {
                observed: 1.2,
                target: 1.1,
                sf_mhz: Some(400.),
                carrier_ppm: None,
            },
        );
        for (src, dst) in [(fft, trace), (trace, cal)] {
            g.connect(
                OutPinId {
                    node: src,
                    output: 0,
                },
                InPinId {
                    node: dst,
                    input: 0,
                },
            );
        }
        let graph: WorkflowGraph =
            serde_json::from_slice(&serde_json::to_vec(&g).unwrap()).unwrap();
        let res = eval(&graph);
        assert!(res.errors.is_empty(), "{:?}", res.errors);
        let NodeOutput::D1(t) = &res.outputs[&trace] else {
            panic!()
        };
        let NodeOutput::D1(c) = &res.outputs[&cal] else {
            panic!()
        };
        assert_eq!(t.data, c.data);
        assert_eq!(c.known_sf_mhz(), Some(400.));
        assert!((t.x_axis_ppm()[0] - c.x_axis_ppm()[0] - 0.1).abs() < 1e-9);
    }

    #[test]
    fn presets_evaluate_without_errors() {
        for preset in [
            WorkflowPreset::EthanolIntegration,
            WorkflowPreset::EthanolDenoiseCompare,
            WorkflowPreset::PhaseAndBaseline,
            WorkflowPreset::Cosy2D,
            WorkflowPreset::StatesTppi2D,
            WorkflowPreset::DynamicsPseudo2D,
        ] {
            let graph = build_preset_graph(preset);
            let res = eval(&graph);
            assert!(
                res.errors.is_empty(),
                "{preset:?} preset must stay error-free, got: {:?}",
                res.errors
            );
            assert!(!res.outputs.is_empty(), "{preset:?} produced no outputs");
        }
    }

    #[test]
    fn peak_picker_requires_fft_for_time_domain_input() {
        let mut graph = WorkflowGraph::new();
        let fid = graph.insert_node(NodePos::new(0.0, 0.0), NmrNode::default_synthetic_ethanol());
        let fft = graph.insert_node(
            NodePos::new(0.0, 0.0),
            NmrNode::Fft1D {
                half_first_point: true,
            },
        );
        let peaks = graph.insert_node(
            NodePos::new(0.0, 0.0),
            NmrNode::PeakPick {
                snr_threshold: 5.0,
                min_separation_pts: 4,
                use_magnitude: false,
            },
        );
        let out = OutPinId {
            node: fid,
            output: 0,
        };
        let fft_input = InPinId {
            node: fft,
            input: 0,
        };
        let peaks_input = InPinId {
            node: peaks,
            input: 0,
        };
        graph.connect(out, fft_input);
        graph.connect(out, peaks_input);

        let res = eval(&graph);
        assert!(err_of(&res, peaks).contains("Connect a 1D FFT"));
        assert!(!res.outputs.contains_key(&peaks));

        graph.disconnect(out, peaks_input);
        graph.connect(
            OutPinId {
                node: fft,
                output: 0,
            },
            peaks_input,
        );
        let res = eval(&graph);
        assert!(!res.errors.contains_key(&peaks));
        assert!(matches!(
            res.outputs.get(&peaks),
            Some(NodeOutput::Peaks(_))
        ));
    }

    #[test]
    fn cycle_members_and_downstream_report_errors_independent_branch_survives() {
        let mut graph = WorkflowGraph::new();
        let a = graph.insert_node(
            NodePos::new(0.0, 0.0),
            NmrNode::DcOffset { tail_fraction: 0.1 },
        );
        let b = graph.insert_node(
            NodePos::new(0.0, 0.0),
            NmrNode::DcOffset { tail_fraction: 0.1 },
        );
        let downstream = graph.insert_node(
            NodePos::new(0.0, 0.0),
            NmrNode::Fft1D {
                half_first_point: true,
            },
        );
        let src = graph.insert_node(NodePos::new(0.0, 0.0), NmrNode::default_synthetic_ethanol());
        let independent = graph.insert_node(
            NodePos::new(0.0, 0.0),
            NmrNode::Fft1D {
                half_first_point: true,
            },
        );
        graph.connect(
            OutPinId { node: a, output: 0 },
            InPinId { node: b, input: 0 },
        );
        graph.connect(
            OutPinId { node: b, output: 0 },
            InPinId { node: a, input: 0 },
        );
        graph.connect(
            OutPinId { node: a, output: 0 },
            InPinId {
                node: downstream,
                input: 0,
            },
        );
        graph.connect(
            OutPinId {
                node: src,
                output: 0,
            },
            InPinId {
                node: independent,
                input: 0,
            },
        );

        let res = eval(&graph);
        for id in [a, b] {
            let e = err_of(&res, id);
            assert!(
                e.contains("Cycle or blocked by cyclic input"),
                "node #{} error: {e}",
                id.0
            );
            assert!(
                !res.outputs.contains_key(&id),
                "cycle node #{} must not produce output",
                id.0
            );
        }
        let e = err_of(&res, downstream);
        assert!(
            e.contains("Cycle or blocked by cyclic input"),
            "downstream error names the cycle: {e}"
        );
        assert!(
            res.outputs.contains_key(&independent),
            "independent branch must still evaluate"
        );
        assert!(!res.errors.contains_key(&independent));
    }

    #[test]
    fn self_loop_is_a_cycle_error() {
        let mut graph = WorkflowGraph::new();
        let a = graph.insert_node(
            NodePos::new(0.0, 0.0),
            NmrNode::DcOffset { tail_fraction: 0.1 },
        );
        graph.connect(
            OutPinId { node: a, output: 0 },
            InPinId { node: a, input: 0 },
        );
        let res = eval(&graph);
        assert!(err_of(&res, a).contains("Cycle or blocked by cyclic input"));
        assert!(!res.outputs.contains_key(&a));
    }

    #[test]
    fn bridge_between_two_cycles_is_blocked_not_labelled_a_cycle_member() {
        let mut graph = WorkflowGraph::new();
        let mk = |g: &mut WorkflowGraph| {
            g.insert_node(
                NodePos::new(0.0, 0.0),
                NmrNode::DcOffset { tail_fraction: 0.1 },
            )
        };
        let (a, b, x) = (mk(&mut graph), mk(&mut graph), mk(&mut graph));
        let c = graph.insert_node(
            NodePos::new(0.0, 0.0),
            NmrNode::CompareMetrics { label: "c".into() },
        );
        let d = mk(&mut graph);
        let wire = |g: &mut WorkflowGraph, from: NodeId, to: NodeId| {
            g.connect(
                OutPinId {
                    node: from,
                    output: 0,
                },
                InPinId { node: to, input: 0 },
            );
        };
        wire(&mut graph, a, b);
        wire(&mut graph, b, a);
        wire(&mut graph, c, d);
        graph.connect(
            OutPinId { node: d, output: 0 },
            InPinId { node: c, input: 1 },
        );
        wire(&mut graph, a, x);
        wire(&mut graph, x, c);

        let res = eval(&graph);
        for id in [a, b, x, c, d] {
            let e = err_of(&res, id);
            assert!(
                e.contains("Cycle or blocked by cyclic input"),
                "node #{} error: {e}",
                id.0
            );
            assert!(
                !e.contains("nodes ["),
                "no fabricated cycle-member list: {e}"
            );
            assert!(e.len() < 200, "diagnostic must stay concise: {e}");
            assert!(!res.outputs.contains_key(&id));
        }
    }

    #[test]
    fn cycle_diagnostic_stays_concise_for_large_cycles() {
        let mut graph = WorkflowGraph::new();
        let mut ids = Vec::new();
        for _ in 0..300 {
            ids.push(graph.insert_node(
                NodePos::new(0.0, 0.0),
                NmrNode::DcOffset { tail_fraction: 0.1 },
            ));
        }
        for w in ids.windows(2) {
            graph.connect(
                OutPinId {
                    node: w[0],
                    output: 0,
                },
                InPinId {
                    node: w[1],
                    input: 0,
                },
            );
        }
        let (first, last) = (ids[0], ids[ids.len() - 1]);
        graph.connect(
            OutPinId {
                node: last,
                output: 0,
            },
            InPinId {
                node: first,
                input: 0,
            },
        );

        let res = eval(&graph);
        assert_eq!(res.errors.len(), ids.len());
        for e in res.errors.values() {
            assert!(e.contains("Cycle or blocked by cyclic input"), "got: {e}");
            assert!(e.len() < 200, "error must not grow with cycle size: {e}");
        }
    }

    #[test]
    fn missing_required_input_is_an_error_not_silence() {
        let mut graph = WorkflowGraph::new();
        let fft = graph.insert_node(
            NodePos::new(0.0, 0.0),
            NmrNode::Fft1D {
                half_first_point: true,
            },
        );
        let res = eval(&graph);
        let e = err_of(&res, fft);
        assert!(e.contains("Missing required input 'Signal'"), "got: {e}");
        assert!(!res.outputs.contains_key(&fft));
    }

    #[test]
    fn wrong_kind_wire_and_failed_upstream_surface_errors() {
        let mut graph = WorkflowGraph::new();
        let src2d = graph.insert_node(
            NodePos::new(0.0, 0.0),
            NmrNode::Synthetic2DCosy {
                rows: 32,
                cols: 32,
                noise_sigma: 0.0,
                seed: 1,
                quadrature_mode: None,
            },
        );
        let fft = graph.insert_node(
            NodePos::new(0.0, 0.0),
            NmrNode::Fft1D {
                half_first_point: true,
            },
        );
        let plot = graph.insert_node(
            NodePos::new(0.0, 0.0),
            NmrNode::SpectrumPlot1D {
                label: "x".into(),
                visible: true,
                show_real: true,
                show_imag: false,
                show_magnitude: false,
                show_baseline: false,
            },
        );
        graph.connect(
            OutPinId {
                node: src2d,
                output: 0,
            },
            InPinId {
                node: fft,
                input: 0,
            },
        );
        graph.connect(
            OutPinId {
                node: fft,
                output: 0,
            },
            InPinId {
                node: plot,
                input: 0,
            },
        );

        let res = eval(&graph);
        let e = err_of(&res, fft);
        assert!(e.contains("type mismatch"), "got: {e}");
        assert!(e.contains("2D signal"), "got: {e}");
        let e = err_of(&res, plot);
        assert!(
            e.contains("upstream node"),
            "downstream names failed upstream: {e}"
        );
        assert!(res.outputs.contains_key(&src2d), "2D source itself is fine");
    }

    #[test]
    fn missing_loaded_dataset_names_key_and_blocks_downstream() {
        let mut graph = WorkflowGraph::new();
        let loaded = graph.insert_node(
            NodePos::new(0.0, 0.0),
            NmrNode::LoadedDataset1D {
                dataset_key: "nope.fid".into(),
            },
        );
        let fft = graph.insert_node(
            NodePos::new(0.0, 0.0),
            NmrNode::Fft1D {
                half_first_point: true,
            },
        );
        graph.connect(
            OutPinId {
                node: loaded,
                output: 0,
            },
            InPinId {
                node: fft,
                input: 0,
            },
        );
        let res = eval(&graph);
        assert!(err_of(&res, loaded).contains("'nope.fid' not loaded"));
        assert!(err_of(&res, fft).contains("upstream node"));
    }

    #[test]
    fn very_long_chain_evaluates_without_recursion() {
        let mut graph = WorkflowGraph::new();
        let src = graph.insert_node(
            NodePos::new(0.0, 0.0),
            NmrNode::Synthetic1D {
                preset: nmr_dsp::SyntheticPreset::TwoPeaks,
                points: 128,
                sf_mhz: 500.0,
                sw_ppm: 10.0,
                carrier_ppm: 5.0,
                noise_sigma: 0.0,
                seed: 3,
            },
        );
        let mut prev = src;
        let mut last = src;
        for _ in 0..5000 {
            last = graph.insert_node(
                NodePos::new(0.0, 0.0),
                NmrNode::ZeroFill {
                    multiplier: 1,
                    target_len: None,
                },
            );
            graph.connect(
                OutPinId {
                    node: prev,
                    output: 0,
                },
                InPinId {
                    node: last,
                    input: 0,
                },
            );
            prev = last;
        }
        let res = eval(&graph);
        assert!(res.errors.is_empty(), "errors: {:?}", res.errors);
        assert!(res.outputs.contains_key(&last));
    }

    #[test]
    fn zero_sized_synthetic_is_a_parameter_error() {
        let mut graph = WorkflowGraph::new();
        let bad = graph.insert_node(
            NodePos::new(0.0, 0.0),
            NmrNode::Synthetic1D {
                preset: nmr_dsp::SyntheticPreset::TwoPeaks,
                points: 0,
                sf_mhz: 500.0,
                sw_ppm: 10.0,
                carrier_ppm: 5.0,
                noise_sigma: 0.0,
                seed: 3,
            },
        );
        let res = eval(&graph);
        assert!(err_of(&res, bad).contains("point count is 0"));
    }

    #[test]
    fn invalid_synthetic1d_parameters_are_rejected() {
        let cases = [
            (0.0, 10.0, 5.0, 0.0, "spectrometer frequency"),
            (-500.0, 10.0, 5.0, 0.0, "spectrometer frequency"),
            (f64::NAN, 10.0, 5.0, 0.0, "spectrometer frequency"),
            (500.0, 0.0, 5.0, 0.0, "sweep width"),
            (500.0, -10.0, 5.0, 0.0, "sweep width"),
            (500.0, f64::INFINITY, 5.0, 0.0, "sweep width"),
            (500.0, 10.0, f64::NAN, 0.0, "carrier"),
            (500.0, 10.0, 5.0, -0.1, "noise sigma"),
            (500.0, 10.0, 5.0, f64::INFINITY, "noise sigma"),
        ];
        for (sf_mhz, sw_ppm, carrier_ppm, noise_sigma, expected_substr) in cases {
            let mut graph = WorkflowGraph::new();
            let bad = graph.insert_node(
                NodePos::new(0.0, 0.0),
                NmrNode::Synthetic1D {
                    preset: nmr_dsp::SyntheticPreset::TwoPeaks,
                    points: 128,
                    sf_mhz,
                    sw_ppm,
                    carrier_ppm,
                    noise_sigma,
                    seed: 3,
                },
            );
            let cadzow = graph.insert_node(
                NodePos::new(0.0, 0.0),
                NmrNode::CadzowDenoise {
                    config: nmr_dsp::CadzowConfig::default(),
                },
            );
            graph.connect(
                OutPinId {
                    node: bad,
                    output: 0,
                },
                InPinId {
                    node: cadzow,
                    input: 0,
                },
            );
            let res = eval(&graph);
            let err = err_of(&res, bad);
            assert!(
                err.contains(expected_substr),
                "expected '{expected_substr}' in '{err}'"
            );
            assert!(!res.outputs.contains_key(&bad));
            assert!(err_of(&res, cadzow).contains("upstream node"));
        }
    }

    #[test]
    fn invalid_baseline_parameters_produce_error_and_block_downstream() {
        let invalid_nodes = [
            NmrNode::BaselineCorrect {
                method: nmr_dsp::BaselineMethod::ArPls,
                lambda_exp: 400.0,
                poly_degree: 2,
            },
            NmrNode::BaselineCorrect {
                method: nmr_dsp::BaselineMethod::ArPls,
                lambda_exp: f64::NAN,
                poly_degree: 2,
            },
            NmrNode::BaselineCorrect {
                method: nmr_dsp::BaselineMethod::ArPls,
                lambda_exp: -1.0,
                poly_degree: 2,
            },
            NmrNode::BaselineCorrect {
                method: nmr_dsp::BaselineMethod::Polynomial,
                lambda_exp: 5.0,
                poly_degree: 0,
            },
        ];

        for bad_node in invalid_nodes {
            let mut graph = WorkflowGraph::new();
            let src =
                graph.insert_node(NodePos::new(0.0, 0.0), NmrNode::default_synthetic_ethanol());
            let fft = graph.insert_node(
                NodePos::new(0.0, 0.0),
                NmrNode::Fft1D {
                    half_first_point: true,
                },
            );
            let bl = graph.insert_node(NodePos::new(0.0, 0.0), bad_node);
            let peaks = graph.insert_node(
                NodePos::new(0.0, 0.0),
                NmrNode::PeakPick {
                    snr_threshold: 5.0,
                    min_separation_pts: 4,
                    use_magnitude: false,
                },
            );
            for (from, to) in [(src, fft), (fft, bl), (bl, peaks)] {
                graph.connect(
                    OutPinId {
                        node: from,
                        output: 0,
                    },
                    InPinId { node: to, input: 0 },
                );
            }

            let res = eval(&graph);
            let bl_err = err_of(&res, bl);
            assert!(
                bl_err.contains("Invalid parameters"),
                "expected parameter error, got: {bl_err}"
            );
            assert!(!res.outputs.contains_key(&bl));
            let peaks_err = err_of(&res, peaks);
            assert!(
                peaks_err.contains("upstream node"),
                "downstream should be blocked by failed baseline node: {peaks_err}"
            );
            assert!(!res.outputs.contains_key(&peaks));
        }
    }

    #[test]
    fn workflow_document_roundtrips_layout_and_evaluates_saved_integrals() {
        let graph = build_preset_graph(WorkflowPreset::EthanolIntegration);
        let analysis = AnalysisSettings::ethanol(&graph);
        let doc = WorkflowDocument::from_graph(graph, analysis);
        let json = doc.to_json_pretty().unwrap();
        let restored = WorkflowDocument::from_json_str(&json).unwrap();
        assert_eq!(restored.nodes[&NodeId(0)].pos, NodePos::new(40.0, 100.0));
        assert!(restored.nodes[&NodeId(0)].open);
        assert_eq!(restored.analysis, doc.analysis);

        let eval = evaluate_document(&restored, &BTreeMap::new(), &BTreeMap::new());
        assert!(eval.errors.is_empty(), "{:?}", eval.errors);
        let integrals = evaluate_saved_integrals(&eval, &restored.analysis);
        assert_eq!(integrals.len(), 1);
        let rows = integrals.values().next().unwrap().as_ref().unwrap();
        assert_eq!(rows.len(), 3);
        assert_eq!(rows[0].label, "CH3");
        assert!((rows[0].relative.unwrap() - 3.0).abs() < 1e-6);
    }

    fn build_1d_peak_pipeline(points: usize) -> (WorkflowGraph, [NodeId; 7]) {
        let mut graph = WorkflowGraph::new();
        let src = graph.insert_node(
            NodePos::new(0.0, 0.0),
            NmrNode::Synthetic1D {
                preset: nmr_dsp::SyntheticPreset::Ethanol,
                points,
                sf_mhz: 500.0,
                sw_ppm: 10.0,
                carrier_ppm: 5.0,
                noise_sigma: 0.1,
                seed: 42,
            },
        );
        let dc = graph.insert_node(
            NodePos::new(100.0, 0.0),
            NmrNode::DcOffset { tail_fraction: 0.1 },
        );
        let apod = graph.insert_node(NodePos::new(200.0, 0.0), NmrNode::default_apodization());
        let fft = graph.insert_node(
            NodePos::new(300.0, 0.0),
            NmrNode::Fft1D {
                half_first_point: true,
            },
        );
        let baseline = graph.insert_node(
            NodePos::new(400.0, 0.0),
            NmrNode::BaselineCorrect {
                method: nmr_dsp::BaselineMethod::Polynomial,
                lambda_exp: 6.0,
                poly_degree: 2,
            },
        );
        let peaks = graph.insert_node(
            NodePos::new(500.0, 0.0),
            NmrNode::PeakPick {
                snr_threshold: 5.0,
                min_separation_pts: 4,
                use_magnitude: false,
            },
        );
        let plot = graph.insert_node(
            NodePos::new(600.0, 0.0),
            NmrNode::SpectrumPlot1D {
                label: "Ethanol".into(),
                visible: true,
                show_real: true,
                show_imag: false,
                show_magnitude: false,
                show_baseline: false,
            },
        );
        for (a, b, pin) in [
            (src, dc, 0),
            (dc, apod, 0),
            (apod, fft, 0),
            (fft, baseline, 0),
            (baseline, peaks, 0),
            (baseline, plot, 0),
            (peaks, plot, 1),
        ] {
            graph.connect(
                OutPinId { node: a, output: 0 },
                InPinId {
                    node: b,
                    input: pin,
                },
            );
        }
        (graph, [src, dc, apod, fft, baseline, peaks, plot])
    }

    #[test]
    fn editing_downstream_peak_pick_preserves_upstream_versions_and_arc_buffers() {
        let (mut graph, [src, dc, apod, fft, baseline, peaks, plot]) = build_1d_peak_pipeline(512);
        let d1 = BTreeMap::new();
        let d2 = BTreeMap::new();
        let mut results = EvalResults::default();
        evaluate_graph_incremental(&graph, &d1, &d2, &mut results);
        assert!(results.errors.is_empty(), "{:?}", results.errors);

        let upstream = [src, dc, apod, fft, baseline];
        let prev_versions: Vec<u64> = upstream
            .iter()
            .map(|id| results.output_versions[id])
            .collect();
        let prev_timings: Vec<f64> = upstream.iter().map(|id| results.timings_ms[id]).collect();
        let prev_peaks_ver = results.output_versions[&peaks];
        let prev_plot_ver = results.output_versions[&plot];
        let prev_baseline_arc = match &results.outputs[&baseline] {
            NodeOutput::D1(s) => Arc::clone(s),
            _ => panic!("expected D1"),
        };

        if let Some(NmrNode::PeakPick { snr_threshold, .. }) =
            graph.nodes.get_mut(&peaks).map(|n| &mut n.value)
        {
            *snr_threshold = 12.0;
        }
        evaluate_graph_incremental(&graph, &d1, &d2, &mut results);
        assert!(results.errors.is_empty(), "{:?}", results.errors);

        for (idx, id) in upstream.iter().enumerate() {
            assert_eq!(
                results.output_versions[id], prev_versions[idx],
                "upstream node #{} must not re-evaluate when PeakPick changes",
                id.0
            );
            assert_eq!(results.timings_ms[id], prev_timings[idx]);
            assert!(!results.changed_nodes.contains(id));
        }
        assert_ne!(results.output_versions[&peaks], prev_peaks_ver);
        assert_ne!(results.output_versions[&plot], prev_plot_ver);
        assert_eq!(results.changed_nodes, HashSet::from([peaks, plot]));

        let NodeOutput::D1(cur_baseline_arc) = &results.outputs[&baseline] else {
            panic!()
        };
        assert!(Arc::ptr_eq(&prev_baseline_arc, cur_baseline_arc));
        let NodeOutput::Plot1D { signal, .. } = &results.outputs[&plot] else {
            panic!()
        };
        assert!(Arc::ptr_eq(&prev_baseline_arc, signal));

        let fresh = eval(&graph);
        let (NodeOutput::Peaks(inc_pk), NodeOutput::Peaks(fresh_pk)) =
            (&results.outputs[&peaks], &fresh.outputs[&peaks])
        else {
            panic!()
        };
        assert_eq!(inc_pk.peaks.len(), fresh_pk.peaks.len());
        assert_eq!(inc_pk.noise_sigma, fresh_pk.noise_sigma);
    }

    #[test]
    fn spectrum_plot_display_toggles_execute_zero_upstream_dsp_nodes() {
        let (mut graph, [src, dc, apod, fft, baseline, peaks, plot]) = build_1d_peak_pipeline(256);
        let d1 = BTreeMap::new();
        let d2 = BTreeMap::new();
        let mut results = EvalResults::default();
        evaluate_graph_incremental(&graph, &d1, &d2, &mut results);

        let upstream = [src, dc, apod, fft, baseline, peaks];
        let prev_versions: Vec<u64> = upstream
            .iter()
            .map(|id| results.output_versions[id])
            .collect();

        for toggle in 0..5 {
            if let Some(NmrNode::SpectrumPlot1D {
                visible,
                show_real,
                show_imag,
                show_magnitude,
                show_baseline,
                ..
            }) = graph.nodes.get_mut(&plot).map(|n| &mut n.value)
            {
                match toggle {
                    0 => *show_real = !*show_real,
                    1 => *show_imag = !*show_imag,
                    2 => *show_magnitude = !*show_magnitude,
                    3 => *show_baseline = !*show_baseline,
                    _ => *visible = !*visible,
                }
            }
            evaluate_graph_incremental(&graph, &d1, &d2, &mut results);
            assert_eq!(results.changed_nodes, HashSet::from([plot]));
            assert!(results.invalidated_textures_2d.is_empty());
            for (idx, id) in upstream.iter().enumerate() {
                assert_eq!(results.output_versions[id], prev_versions[idx]);
            }
        }
    }

    #[test]
    fn heatmap_texture_invalidation_ignores_visible_and_label_changes() {
        use nmr_dsp::plane::Axis;
        let mut graph = build_preset_graph(WorkflowPreset::Cosy2D);
        let src = graph
            .node_ids()
            .find(|(_, n)| matches!(n, NmrNode::Synthetic2DCosy { .. }))
            .unwrap()
            .0;
        let fft = graph
            .node_ids()
            .find(|(_, n)| matches!(n, NmrNode::Fft2D { .. }))
            .unwrap()
            .0;
        let heatmap = graph
            .node_ids()
            .find(|(_, n)| matches!(n, NmrNode::HeatmapPlot2D { .. }))
            .unwrap()
            .0;
        let trace = graph.insert_node(
            NodePos::new(400.0, 200.0),
            NmrNode::Trace2D {
                axis: Axis::F2,
                fixed_ppm: 2.0,
                projection: None,
            },
        );
        graph.connect(
            OutPinId {
                node: fft,
                output: 0,
            },
            InPinId {
                node: trace,
                input: 0,
            },
        );

        let d1 = BTreeMap::new();
        let d2 = BTreeMap::new();
        let mut results = EvalResults::default();
        evaluate_graph_incremental(&graph, &d1, &d2, &mut results);
        assert!(results.invalidated_textures_2d.contains(&heatmap));

        let fft_arc = match &results.outputs[&fft] {
            NodeOutput::D2(m) => Arc::clone(m),
            _ => panic!(),
        };
        let heatmap_arc = match &results.outputs[&heatmap] {
            NodeOutput::Plot2D { matrix, .. } => Arc::clone(matrix),
            _ => panic!(),
        };
        assert!(Arc::ptr_eq(&fft_arc, &heatmap_arc));

        if let Some(NmrNode::Trace2D { fixed_ppm, .. }) =
            graph.nodes.get_mut(&trace).map(|n| &mut n.value)
        {
            *fixed_ppm = 3.5;
        }
        evaluate_graph_incremental(&graph, &d1, &d2, &mut results);
        assert_eq!(results.changed_nodes, HashSet::from([trace]));
        assert!(results.invalidated_textures_2d.is_empty());

        if let Some(NmrNode::HeatmapPlot2D { visible, label, .. }) =
            graph.nodes.get_mut(&heatmap).map(|n| &mut n.value)
        {
            *visible = false;
            *label = "Renamed".into();
        }
        evaluate_graph_incremental(&graph, &d1, &d2, &mut results);
        assert_eq!(results.changed_nodes, HashSet::from([heatmap]));
        assert!(results.invalidated_textures_2d.is_empty());

        if let Some(NmrNode::HeatmapPlot2D { floor_pct, .. }) =
            graph.nodes.get_mut(&heatmap).map(|n| &mut n.value)
        {
            *floor_pct = 12.5;
        }
        evaluate_graph_incremental(&graph, &d1, &d2, &mut results);
        assert!(results.invalidated_textures_2d.contains(&heatmap));

        if let Some(NmrNode::HeatmapPlot2D { use_magnitude, .. }) =
            graph.nodes.get_mut(&heatmap).map(|n| &mut n.value)
        {
            *use_magnitude = !*use_magnitude;
        }
        evaluate_graph_incremental(&graph, &d1, &d2, &mut results);
        assert!(results.invalidated_textures_2d.contains(&heatmap));

        if let Some(NmrNode::Synthetic2DCosy { seed, .. }) =
            graph.nodes.get_mut(&src).map(|n| &mut n.value)
        {
            *seed += 1;
        }
        evaluate_graph_incremental(&graph, &d1, &d2, &mut results);
        assert!(results.changed_nodes.contains(&src));
        assert!(results.changed_nodes.contains(&fft));
        assert!(results.changed_nodes.contains(&trace));
        assert!(results.invalidated_textures_2d.contains(&heatmap));
    }

    #[test]
    fn cache_invalidates_on_wire_changes_cycles_and_dataset_reloads() {
        let mut graph = WorkflowGraph::new();
        let loaded = graph.insert_node(
            NodePos::new(0.0, 0.0),
            NmrNode::LoadedDataset1D {
                dataset_key: "sample.fid".into(),
            },
        );
        let fft = graph.insert_node(
            NodePos::new(100.0, 0.0),
            NmrNode::Fft1D {
                half_first_point: true,
            },
        );
        let independent = graph.insert_node(
            NodePos::new(0.0, 200.0),
            NmrNode::default_synthetic_ethanol(),
        );
        graph.connect(
            OutPinId {
                node: loaded,
                output: 0,
            },
            InPinId {
                node: fft,
                input: 0,
            },
        );

        let mut d1: BTreeMap<String, Arc<Signal1D>> = BTreeMap::new();
        let d2: BTreeMap<String, Arc<Signal2D>> = BTreeMap::new();
        let mut results = EvalResults::default();

        evaluate_graph_incremental(&graph, &d1, &d2, &mut results);
        assert!(err_of(&results, loaded).contains("not loaded"));
        let indep_ver = results.output_versions[&independent];

        let sig1 = Arc::new(nmr_dsp::generate_synthetic_fid(
            nmr_dsp::SyntheticPreset::TwoPeaks,
            128,
            500.0,
            10.0,
            5.0,
            0.0,
            1,
        ));
        d1.insert("sample.fid".into(), Arc::clone(&sig1));
        evaluate_graph_incremental(&graph, &d1, &d2, &mut results);
        assert!(results.errors.is_empty(), "{:?}", results.errors);
        assert_eq!(results.output_versions[&independent], indep_ver);
        assert!(results.changed_nodes.contains(&loaded));
        assert!(results.changed_nodes.contains(&fft));
        let fft_ver_1 = results.output_versions[&fft];

        let sig2 = Arc::new(nmr_dsp::generate_synthetic_fid(
            nmr_dsp::SyntheticPreset::Ethanol,
            128,
            500.0,
            10.0,
            5.0,
            0.0,
            2,
        ));
        d1.insert("sample.fid".into(), Arc::clone(&sig2));
        evaluate_graph_incremental(&graph, &d1, &d2, &mut results);
        assert_ne!(results.output_versions[&fft], fft_ver_1);
        assert_eq!(results.output_versions[&independent], indep_ver);

        let loaded_ver = results.output_versions[&loaded];
        graph.disconnect(
            OutPinId {
                node: loaded,
                output: 0,
            },
            InPinId {
                node: fft,
                input: 0,
            },
        );
        evaluate_graph_incremental(&graph, &d1, &d2, &mut results);
        assert!(err_of(&results, fft).contains("Missing required input"));
        assert_eq!(results.output_versions[&loaded], loaded_ver);
        assert_eq!(results.output_versions[&independent], indep_ver);

        graph.connect(
            OutPinId {
                node: fft,
                output: 0,
            },
            InPinId {
                node: fft,
                input: 0,
            },
        );
        evaluate_graph_incremental(&graph, &d1, &d2, &mut results);
        assert!(err_of(&results, fft).contains("Cycle or blocked by cyclic input"));
        assert_eq!(results.output_versions[&independent], indep_ver);

        graph.disconnect(
            OutPinId {
                node: fft,
                output: 0,
            },
            InPinId {
                node: fft,
                input: 0,
            },
        );
        graph.connect(
            OutPinId {
                node: loaded,
                output: 0,
            },
            InPinId {
                node: fft,
                input: 0,
            },
        );
        evaluate_graph_incremental(&graph, &d1, &d2, &mut results);
        assert!(results.errors.is_empty(), "{:?}", results.errors);
        assert!(results.outputs.contains_key(&fft));

        graph.nodes.remove(&independent);
        evaluate_graph_incremental(&graph, &d1, &d2, &mut results);
        assert!(!results.outputs.contains_key(&independent));
        assert!(!results.output_versions.contains_key(&independent));
        assert!(!results.fingerprints.contains_key(&independent));

        let prev_loaded_ver = results.output_versions[&loaded];
        results.clear_cache();
        evaluate_graph_incremental(&graph, &d1, &d2, &mut results);
        assert_ne!(results.output_versions[&loaded], prev_loaded_ver);
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "Existing integration fixture spanning the complete workflow"
    )]
    fn wave3_new_1d_and_2d_nodes_execute_and_memoize_cleanly() {
        use crate::nodes::SyntheticPseudo2DKind;
        use nmr_core::{
            AcquisitionParams, AxisMeta, Domain, DynamicsModel, JournalFormat, JournalStyle,
            LineshapeKind,
        };
        use nmr_dsp::compare::NormMode;
        use nmr_dsp::{
            ApodizationConfig, BaselineMethod, LpDirection, LpMethod, NusAlgorithm, RootFixMode,
            SolventSuppressMethod, SyntheticPreset, WindowType,
        };

        // 1D chain: Synthetic1D -> Apodization(Traficante) -> LP(Burg) -> SolventSuppress
        // -> ZeroFill(target_len) -> FFT -> Hilbert -> Baseline(AirPls) -> Baseline(Bernstein)
        // -> Deconvolve1D + MultipletAnalyze + CompareSpectra
        let mut g = WorkflowGraph::new();
        let src = g.insert_node(
            NodePos::new(0.0, 0.0),
            NmrNode::Synthetic1D {
                preset: SyntheticPreset::Ethanol,
                points: 512,
                sf_mhz: 500.0,
                sw_ppm: 10.0,
                carrier_ppm: 4.5,
                noise_sigma: 0.0,
                seed: 1,
            },
        );
        let traf = g.insert_node(
            NodePos::new(100.0, 0.0),
            NmrNode::Apodization {
                config: ApodizationConfig {
                    window: WindowType::TraficanteSnr,
                    lb_hz: 1.0,
                    ..Default::default()
                },
            },
        );
        let lp = g.insert_node(
            NodePos::new(200.0, 0.0),
            NmrNode::LinearPrediction {
                method: LpMethod::Burg,
                direction: LpDirection::Forward,
                order: 12,
                predict_points: 32,
                root_fix: RootFixMode::Reflect,
                replace_initial: true,
            },
        );
        let sol_sup = g.insert_node(
            NodePos::new(300.0, 0.0),
            NmrNode::SolventSuppress {
                method: SolventSuppressMethod::default(),
            },
        );
        let zf = g.insert_node(
            NodePos::new(400.0, 0.0),
            NmrNode::ZeroFill {
                multiplier: 1,
                target_len: Some(1024),
            },
        );
        let fft = g.insert_node(NodePos::new(500.0, 0.0), NmrNode::default_fft_1d());
        let hilb = g.insert_node(
            NodePos::new(600.0, 0.0),
            NmrNode::HilbertTransform { exact: false },
        );
        let airpls = g.insert_node(
            NodePos::new(700.0, 0.0),
            NmrNode::BaselineCorrect {
                method: BaselineMethod::AirPls,
                lambda_exp: 5.0,
                poly_degree: 3,
            },
        );
        let bern = g.insert_node(
            NodePos::new(800.0, 0.0),
            NmrNode::BaselineCorrect {
                method: BaselineMethod::Bernstein,
                lambda_exp: 5.0,
                poly_degree: 4,
            },
        );
        let deconv = g.insert_node(
            NodePos::new(900.0, 0.0),
            NmrNode::Deconvolve1D {
                lineshape: LineshapeKind::PseudoVoigt,
                snr_threshold: 5.0,
                detect_shoulders: true,
                max_peaks: 32,
            },
        );
        let mult = g.insert_node(
            NodePos::new(900.0, 120.0),
            NmrNode::MultipletAnalyze {
                max_j_hz: 18.0,
                style: JournalStyle::Acs,
                format: JournalFormat::PlainText,
                solvent: Some("CDCl3".into()),
            },
        );
        let cmp = g.insert_node(
            NodePos::new(900.0, 240.0),
            NmrNode::CompareSpectra {
                norm_mode: NormMode::MaxAbs,
                difference: true,
            },
        );

        let chain = [src, traf, lp, sol_sup, zf, fft, hilb, airpls, bern];
        for w in chain.windows(2) {
            g.connect(
                OutPinId {
                    node: w[0],
                    output: 0,
                },
                InPinId {
                    node: w[1],
                    input: 0,
                },
            );
        }
        g.connect(
            OutPinId {
                node: bern,
                output: 0,
            },
            InPinId {
                node: deconv,
                input: 0,
            },
        );
        g.connect(
            OutPinId {
                node: bern,
                output: 0,
            },
            InPinId {
                node: mult,
                input: 0,
            },
        );
        g.connect(
            OutPinId {
                node: bern,
                output: 0,
            },
            InPinId {
                node: cmp,
                input: 0,
            },
        );
        g.connect(
            OutPinId {
                node: hilb,
                output: 0,
            },
            InPinId {
                node: cmp,
                input: 1,
            },
        );

        let mut results = EvalResults::default();
        let d1 = BTreeMap::new();
        let d2 = BTreeMap::new();
        evaluate_graph_incremental(&g, &d1, &d2, &mut results);
        assert!(results.errors.is_empty(), "errors: {:?}", results.errors);
        assert!(matches!(results.outputs[&zf], NodeOutput::D1(ref s) if s.len() == 1024));
        assert!(matches!(
            results.outputs[&deconv],
            NodeOutput::Deconvolution(ref d) if !d.peaks.is_empty()
        ));
        assert!(matches!(
            results.outputs[&mult],
            NodeOutput::Multiplets(ref m) if !m.text.is_empty()
        ));
        assert!(matches!(results.outputs[&cmp], NodeOutput::D1(_)));

        // Editing MultipletAnalyze style must not re-evaluate upstream bern or deconv.
        let prev_bern_ver = results.output_versions[&bern];
        let prev_deconv_arc = match &results.outputs[&deconv] {
            NodeOutput::Deconvolution(d) => Arc::clone(d),
            _ => panic!(),
        };
        if let Some(NmrNode::MultipletAnalyze { style, .. }) =
            g.nodes.get_mut(&mult).map(|n| &mut n.value)
        {
            *style = JournalStyle::Rsc;
        }
        evaluate_graph_incremental(&g, &d1, &d2, &mut results);
        assert!(results.errors.is_empty());
        assert_eq!(results.output_versions[&bern], prev_bern_ver);
        assert_eq!(results.changed_nodes, HashSet::from([mult]));
        let NodeOutput::Deconvolution(cur_deconv_arc) = &results.outputs[&deconv] else {
            panic!()
        };
        assert!(Arc::ptr_eq(&prev_deconv_arc, cur_deconv_arc));

        // AutoReference1D on a spectrum with a CDCl3 peak near 7.35 ppm.
        let mut ref_g = WorkflowGraph::new();
        let mut meta = AcquisitionParams {
            axis: AxisMeta {
                nucleus: "1H".into(),
                spectrometer_freq_mhz: 500.0,
                spectral_width_hz: 5000.0,
                offset_ppm: Some(10.0),
                carrier_ppm: 5.0,
            },
            ..Default::default()
        };
        meta.solvent = Some("CDCl3".into());
        let n = 512;
        let mut cdcl3_sig = Signal1D::new(vec![Default::default(); n], Domain::Frequency, meta);
        for i in 0..n {
            let ppm = cdcl3_sig.meta.axis.index_to_ppm(i, n);
            let d = (ppm - 7.35) / 0.02;
            cdcl3_sig.data[i].re = 100.0 / (1.0 + d * d);
        }
        let mut ref_d1 = BTreeMap::new();
        ref_d1.insert("cdcl3.spec".into(), Arc::new(cdcl3_sig));
        let ds_node = ref_g.insert_node(
            NodePos::new(0.0, 0.0),
            NmrNode::LoadedDataset1D {
                dataset_key: "cdcl3.spec".into(),
            },
        );
        let autoref = ref_g.insert_node(
            NodePos::new(200.0, 0.0),
            NmrNode::default_auto_reference_1d(),
        );
        ref_g.connect(
            OutPinId {
                node: ds_node,
                output: 0,
            },
            InPinId {
                node: autoref,
                input: 0,
            },
        );
        let ref_res = evaluate_graph(&ref_g, &ref_d1, &BTreeMap::new());
        assert!(ref_res.errors.is_empty(), "{:?}", ref_res.errors);
        assert!(matches!(ref_res.outputs[&autoref], NodeOutput::D1(_)));

        // NUS reconstruction on a small 2D matrix with schedule metadata.
        let nus_meta = AcquisitionParams {
            nus_schedule: Some(vec![0, 1, 3, 5, 7, 9, 12, 15]),
            nus_full_points: Some(16),
            ..Default::default()
        };
        let mut nus_d2 = BTreeMap::new();
        let mut nus_sig = Signal2D::new(
            8,
            16,
            vec![Default::default(); 8 * 16],
            Domain::Time,
            Domain::Time,
            nus_meta,
        );
        for slot in &mut nus_sig.data {
            slot.re = 1.0;
        }
        nus_d2.insert("nus.ser".into(), Arc::new(nus_sig));
        let mut nus_g = WorkflowGraph::new();
        let nus_src = nus_g.insert_node(
            NodePos::new(0.0, 0.0),
            NmrNode::LoadedDataset2D {
                dataset_key: "nus.ser".into(),
            },
        );
        let nus_node = nus_g.insert_node(
            NodePos::new(200.0, 0.0),
            NmrNode::NusReconstruct {
                algorithm: NusAlgorithm::IstS,
                full_points: 16,
                max_iter: 20,
                threshold_factor: 0.95,
                zero_fill_factor: 2,
                half_first_point: true,
            },
        );
        nus_g.connect(
            OutPinId {
                node: nus_src,
                output: 0,
            },
            InPinId {
                node: nus_node,
                input: 0,
            },
        );
        let nus_res = evaluate_graph(&nus_g, &BTreeMap::new(), &nus_d2);
        assert!(nus_res.errors.is_empty(), "{:?}", nus_res.errors);
        assert!(matches!(
            nus_res.outputs[&nus_node],
            NodeOutput::D2(ref m) if m.rows == 16 && m.cols == 16
        ));

        // SyntheticPseudo2D (DOSY) -> DynamicsFit
        let mut dyn_g = WorkflowGraph::new();
        let dyn_src = dyn_g.insert_node(
            NodePos::new(0.0, 0.0),
            NmrNode::SyntheticPseudo2D {
                model: SyntheticPseudo2DKind::Dosy,
            },
        );
        let dyn_fit = dyn_g.insert_node(
            NodePos::new(200.0, 0.0),
            NmrNode::DynamicsFit {
                model: DynamicsModel::DosyMonopolar,
                peak_ppms: Vec::new(),
                half_window_bins: 2,
            },
        );
        dyn_g.connect(
            OutPinId {
                node: dyn_src,
                output: 0,
            },
            InPinId {
                node: dyn_fit,
                input: 0,
            },
        );
        let dyn_res = eval(&dyn_g);
        assert!(dyn_res.errors.is_empty(), "{:?}", dyn_res.errors);
        assert!(matches!(
            dyn_res.outputs[&dyn_fit],
            NodeOutput::Dynamics(ref f) if !f.curves.is_empty()
        ));
    }

    #[test]
    fn wave3_node_validation_rejects_invalid_parameters() {
        let bad_nodes = [
            NmrNode::LinearPrediction {
                method: nmr_dsp::LpMethod::Burg,
                direction: nmr_dsp::LpDirection::Forward,
                order: 0,
                predict_points: 16,
                root_fix: nmr_dsp::RootFixMode::Reflect,
                replace_initial: true,
            },
            NmrNode::NusReconstruct {
                algorithm: nmr_dsp::NusAlgorithm::IstS,
                full_points: 0,
                max_iter: 100,
                threshold_factor: 1.5,
                zero_fill_factor: 2,
                half_first_point: true,
            },
            NmrNode::AutoReference1D {
                solvent: "UnknownSolventXYZ".into(),
                search_window_ppm: 0.5,
            },
            NmrNode::Deconvolve1D {
                lineshape: nmr_core::LineshapeKind::Lorentzian,
                snr_threshold: -1.0,
                detect_shoulders: true,
                max_peaks: 10,
            },
            NmrNode::MultipletAnalyze {
                max_j_hz: 0.0,
                style: nmr_core::JournalStyle::Acs,
                format: nmr_core::JournalFormat::PlainText,
                solvent: None,
            },
            NmrNode::BaselineCorrect {
                method: nmr_dsp::BaselineMethod::Bernstein,
                lambda_exp: 5.0,
                poly_degree: 0,
            },
        ];
        for node in bad_nodes {
            assert!(
                node.validate_params().is_some(),
                "expected parameter validation error for {}",
                node.title()
            );
        }
    }

    #[test]
    fn legacy_v02_workflow_json_deserializes_with_v03_defaults() {
        let legacy_json = r#"{
            "nodes": {
                "0": { "value": { "ZeroFill": { "multiplier": 2 } }, "pos": [0.0, 0.0] },
                "1": { "value": { "Fft2D": { "transform_f1": true } }, "pos": [100.0, 0.0] },
                "2": { "value": { "Synthetic2DCosy": { "rows": 32, "cols": 32, "noise_sigma": 0.0, "seed": 1 } }, "pos": [0.0, 100.0] },
                "3": { "value": { "HeatmapPlot2D": { "label": "Old", "visible": true, "use_magnitude": true, "floor_pct": 5.0 } }, "pos": [200.0, 100.0] }
            },
            "wires": [
                { "out_pin": { "node": 2, "output": 0 }, "in_pin": { "node": 1, "input": 0 } },
                { "out_pin": { "node": 1, "output": 0 }, "in_pin": { "node": 3, "input": 0 } }
            ],
            "analysis": {
                "page": "Explorer",
                "spectrum": null,
                "plane": 3,
                "areas": {},
                "maps": {
                    "3": { "floor": 5.0, "markers": true }
                }
            }
        }"#;
        let doc = WorkflowDocument::from_json_bytes(legacy_json.as_bytes())
            .expect("legacy v0.2 .nmrflow.json must deserialize cleanly");
        assert_eq!(doc.analysis.page, crate::analysis::AnalysisPage::Explorer);
        let map_cfg = &doc.analysis.maps[&3];
        assert_eq!(map_cfg.view_mode, crate::nodes::Plot2DMode::Heatmap);
        assert_eq!(map_cfg.contour_levels, 12);
        assert!(map_cfg.show_projections);

        let res = evaluate_document(&doc, &BTreeMap::new(), &BTreeMap::new());
        assert!(matches!(
            res.outputs.get(&NodeId(3)),
            Some(NodeOutput::Plot2D {
                view_mode: crate::nodes::Plot2DMode::Heatmap,
                contour_levels: 12,
                show_projections: true,
                ..
            })
        ));
    }

    #[test]
    fn fft_2d_hilbert_rephases_frequency_domain_and_partial_time_planes() {
        use nmr_dsp::{
            fft_2d, generate_synthetic_2d_cosy, hilbert_reconstruct_2d, phase_correct_4quad,
        };

        let raw = generate_synthetic_2d_cosy(16, 16, 0.0, 7);
        let freq2d = fft_2d(&raw, true);
        let expected_freq = phase_correct_4quad(
            &hilbert_reconstruct_2d(&freq2d).unwrap(),
            25.0,
            -10.0,
            0.5,
            15.0,
            -5.0,
            0.5,
        );

        let mut g = WorkflowGraph::new();
        let src = g.insert_node(
            NodePos::new(0.0, 0.0),
            NmrNode::LoadedDataset2D {
                dataset_key: "plane.ft2".into(),
            },
        );
        let fft = g.insert_node(
            NodePos::new(200.0, 0.0),
            NmrNode::Fft2D {
                transform_f1: true,
                quadrature_mode: None,
                f2_p0_deg: 25.0,
                f2_p1_deg: -10.0,
                f1_p0_deg: 15.0,
                f1_p1_deg: -5.0,
                f2_zero_fill: 0,
                f1_zero_fill: 0,
                remove_df_f2: false,
            },
        );
        g.connect(
            OutPinId {
                node: src,
                output: 0,
            },
            InPinId {
                node: fft,
                input: 0,
            },
        );

        // 1. Frequency-domain 2D Hilbert re-phasing
        let mut d2 = BTreeMap::new();
        d2.insert("plane.ft2".into(), Arc::new(freq2d));
        let res = evaluate_graph(&g, &BTreeMap::new(), &d2);
        assert!(res.errors.is_empty(), "{:?}", res.errors);
        let NodeOutput::D2(out_freq) = &res.outputs[&fft] else {
            panic!("expected 2D output")
        };
        assert_eq!(out_freq.data.len(), expected_freq.data.len());
        for (a, b) in out_freq.data.iter().zip(&expected_freq.data) {
            assert!((a - b).norm() < 1e-12);
        }

        // 2. Partial-time (F2 Frequency, F1 Time) 2D FFT + Hilbert re-phasing
        let partial = fft_2d(&raw, false);
        let expected_partial = phase_correct_4quad(
            &hilbert_reconstruct_2d(&fft_2d(&partial, true)).unwrap(),
            25.0,
            -10.0,
            0.5,
            15.0,
            -5.0,
            0.5,
        );
        d2.insert("plane.ft2".into(), Arc::new(partial));
        let res_partial = evaluate_graph(&g, &BTreeMap::new(), &d2);
        assert!(res_partial.errors.is_empty(), "{:?}", res_partial.errors);
        let NodeOutput::D2(out_partial) = &res_partial.outputs[&fft] else {
            panic!("expected 2D output")
        };
        for (a, b) in out_partial.data.iter().zip(&expected_partial.data) {
            assert!((a - b).norm() < 1e-12);
        }
    }

    #[test]
    fn reference_1d_carrier_ppm_override_and_legacy_deserialization() {
        // Legacy JSON without carrier_ppm must still deserialize.
        let legacy: NmrNode =
            serde_json::from_str(r#"{"Reference1D":{"observed":1.0,"target":0.0,"sf_mhz":500.0}}"#)
                .expect("legacy Reference1D without carrier_ppm");
        assert!(matches!(
            legacy,
            NmrNode::Reference1D {
                carrier_ppm: None,
                sf_mhz: Some(500.0),
                ..
            }
        ));

        let mut g = WorkflowGraph::new();
        let fid = g.insert_node(NodePos::new(0.0, 0.0), NmrNode::default_synthetic_ethanol());
        let cal = g.insert_node(
            NodePos::new(200.0, 0.0),
            NmrNode::Reference1D {
                observed: 0.0,
                target: 0.0,
                sf_mhz: Some(400.0),
                carrier_ppm: Some(4.7),
            },
        );
        g.connect(
            OutPinId {
                node: fid,
                output: 0,
            },
            InPinId {
                node: cal,
                input: 0,
            },
        );
        let res = eval(&g);
        assert!(res.errors.is_empty(), "{:?}", res.errors);
        let NodeOutput::D1(out) = &res.outputs[&cal] else {
            panic!("expected 1D output")
        };
        assert_eq!(out.meta.axis.spectrometer_freq_mhz, 400.0);
        assert_eq!(out.meta.axis.carrier_ppm, 4.7);
        assert!(out.meta.axis.offset_ppm.is_none());
    }

    #[test]
    fn auto_phase_and_auto_ref_diagnostics_recorded_and_preserved_on_cache_hit() {
        let mut g = WorkflowGraph::new();
        let fid = g.insert_node(NodePos::new(0.0, 0.0), NmrNode::default_synthetic_ethanol());
        let fft = g.insert_node(NodePos::new(200.0, 0.0), NmrNode::default_fft_1d());
        let phase = g.insert_node(NodePos::new(400.0, 0.0), NmrNode::default_phase_correct());
        g.connect(
            OutPinId {
                node: fid,
                output: 0,
            },
            InPinId {
                node: fft,
                input: 0,
            },
        );
        g.connect(
            OutPinId {
                node: fft,
                output: 0,
            },
            InPinId {
                node: phase,
                input: 0,
            },
        );

        let mut results = EvalResults::default();
        evaluate_graph_incremental(&g, &BTreeMap::new(), &BTreeMap::new(), &mut results);
        assert!(results.errors.is_empty(), "{:?}", results.errors);
        let first_diag = results.diagnostics.get(&phase).cloned();
        assert!(matches!(
            first_diag,
            Some(NodeDiagnostic::AutoPhase { phi0_deg, phi1_deg })
                if phi0_deg.is_finite() && phi1_deg.is_finite()
        ));

        // Second incremental evaluation should hit cache and preserve diagnostics.
        evaluate_graph_incremental(&g, &BTreeMap::new(), &BTreeMap::new(), &mut results);
        assert!(results.changed_nodes.is_empty());
        assert_eq!(results.diagnostics.get(&phase), first_diag.as_ref());
    }
}

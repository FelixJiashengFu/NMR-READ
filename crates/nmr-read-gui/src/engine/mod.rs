mod exec;
mod topo;
mod validate;

use crate::nodes::{NmrNode, NodeOutput};
use egui_snarl::{NodeId, Snarl};
use nmr_core::{Signal1D, Signal2D};
use nmr_io::LoadedDataset;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

use exec::{ExecContext, execute_node};
use topo::{IncomingWires, build_incoming_wires, topological_sort};
use validate::validate_node_inputs;

/// Cross-platform elapsed timer compatible with both native and `wasm32-unknown-unknown`.
#[cfg(not(target_arch = "wasm32"))]
fn now_ms() -> f64 {
    use std::time::{SystemTime, UNIX_EPOCH};
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64() * 1000.0)
        .unwrap_or(0.0)
}

#[cfg(target_arch = "wasm32")]
fn now_ms() -> f64 {
    web_sys::window()
        .and_then(|w| w.performance())
        .map(|p| p.now())
        .unwrap_or(0.0)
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

/// Evaluation results and memoization cache for the node graph.
#[derive(Default)]
pub struct EvalResults {
    pub outputs: HashMap<NodeId, NodeOutput>,
    pub timings_ms: HashMap<NodeId, f64>,
    pub errors: HashMap<NodeId, String>,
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
    /// Clear all cached node outputs, errors, timings, and fingerprints so the
    /// next incremental evaluation re-runs the entire graph from scratch.
    pub fn clear_cache(&mut self) {
        self.outputs.clear();
        self.timings_ms.clear();
        self.errors.clear();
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
                ..
            }),
            Some(NodeOutput::Plot2D {
                matrix: next_m,
                use_magnitude: next_mag,
                floor_pct: next_floor,
                ..
            }),
        ) if Arc::ptr_eq(prev_m, next_m)
            && prev_mag == next_mag
            && prev_floor.to_bits() == next_floor.to_bits()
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

/// Evaluate all nodes in topological order, iteratively (no recursion, so long
/// chains cannot overflow the stack) and without panicking on cycles.
///
/// Nodes in a cycle and nodes downstream of a cycle never evaluate; each gets
/// an explicit error instead of silently producing no output. Independent
/// branches still evaluate. Missing required inputs, wrong-kind wires (only
/// possible via a hand-edited workflow file, since the UI rejects them) and
/// failed upstreams likewise produce per-node errors that name the cause.
pub fn evaluate_graph(
    snarl: &Snarl<NmrNode>,
    datasets_1d: &BTreeMap<String, Arc<Signal1D>>,
    datasets_2d: &BTreeMap<String, Arc<Signal2D>>,
) -> EvalResults {
    let mut results = EvalResults::default();
    evaluate_graph_incremental(snarl, datasets_1d, datasets_2d, &mut results);
    results
}

/// Incrementally evaluate `snarl` in topological order, reusing cached outputs
/// and timings from `results` for every node whose input fingerprint is unchanged.
pub fn evaluate_graph_incremental(
    snarl: &Snarl<NmrNode>,
    datasets_1d: &BTreeMap<String, Arc<Signal1D>>,
    datasets_2d: &BTreeMap<String, Arc<Signal2D>>,
    results: &mut EvalResults,
) {
    let t_start = now_ms();
    let incoming = build_incoming_wires(snarl);
    let topo = topological_sort(snarl, &incoming);

    let mut prev_outputs = std::mem::take(&mut results.outputs);
    let mut prev_errors = std::mem::take(&mut results.errors);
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
        let Some(node) = snarl.get_node(node_id) else {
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
    use crate::nodes::WorkflowPreset;
    use egui::pos2;
    use egui_snarl::{InPinId, OutPinId};

    fn eval(snarl: &Snarl<NmrNode>) -> EvalResults {
        evaluate_graph(snarl, &BTreeMap::new(), &BTreeMap::new())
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
        let mut g = crate::nodes::build_preset_snarl(WorkflowPreset::Cosy2D);
        let fft = g
            .node_ids()
            .find(|(_, n)| matches!(n, NmrNode::Fft2D { .. }))
            .unwrap()
            .0;
        let trace = g.insert_node(
            pos2(0., 0.),
            NmrNode::Trace2D {
                axis: Axis::F2,
                fixed_ppm: 0.,
                projection: Some(Projection::MaxMagnitude),
            },
        );
        let cal = g.insert_node(
            pos2(0., 0.),
            NmrNode::Reference1D {
                observed: 1.2,
                target: 1.1,
                sf_mhz: Some(400.),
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
        let graph = serde_json::from_slice(&serde_json::to_vec(&g).unwrap()).unwrap();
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
            WorkflowPreset::EthanolDenoiseCompare,
            WorkflowPreset::PhaseAndBaseline,
            WorkflowPreset::Cosy2D,
        ] {
            let snarl = crate::nodes::build_preset_snarl(preset);
            let res = eval(&snarl);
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
        let mut snarl = Snarl::new();
        let fid = snarl.insert_node(pos2(0.0, 0.0), NmrNode::default_synthetic_ethanol());
        let fft = snarl.insert_node(
            pos2(0.0, 0.0),
            NmrNode::Fft1D {
                half_first_point: true,
            },
        );
        let peaks = snarl.insert_node(
            pos2(0.0, 0.0),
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
        snarl.connect(out, fft_input);
        snarl.connect(out, peaks_input);

        let res = eval(&snarl);
        assert!(err_of(&res, peaks).contains("Connect a 1D FFT"));
        assert!(!res.outputs.contains_key(&peaks));

        snarl.disconnect(out, peaks_input);
        snarl.connect(
            OutPinId {
                node: fft,
                output: 0,
            },
            peaks_input,
        );
        let res = eval(&snarl);
        assert!(!res.errors.contains_key(&peaks));
        assert!(matches!(
            res.outputs.get(&peaks),
            Some(NodeOutput::Peaks(_))
        ));
    }

    #[test]
    fn cycle_members_and_downstream_report_errors_independent_branch_survives() {
        let mut snarl = Snarl::new();
        let a = snarl.insert_node(pos2(0.0, 0.0), NmrNode::DcOffset { tail_fraction: 0.1 });
        let b = snarl.insert_node(pos2(0.0, 0.0), NmrNode::DcOffset { tail_fraction: 0.1 });
        let downstream = snarl.insert_node(
            pos2(0.0, 0.0),
            NmrNode::Fft1D {
                half_first_point: true,
            },
        );
        let src = snarl.insert_node(pos2(0.0, 0.0), NmrNode::default_synthetic_ethanol());
        let independent = snarl.insert_node(
            pos2(0.0, 0.0),
            NmrNode::Fft1D {
                half_first_point: true,
            },
        );
        snarl.connect(
            OutPinId { node: a, output: 0 },
            InPinId { node: b, input: 0 },
        );
        snarl.connect(
            OutPinId { node: b, output: 0 },
            InPinId { node: a, input: 0 },
        );
        snarl.connect(
            OutPinId { node: a, output: 0 },
            InPinId {
                node: downstream,
                input: 0,
            },
        );
        snarl.connect(
            OutPinId {
                node: src,
                output: 0,
            },
            InPinId {
                node: independent,
                input: 0,
            },
        );

        let res = eval(&snarl);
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
        let mut snarl = Snarl::new();
        let a = snarl.insert_node(pos2(0.0, 0.0), NmrNode::DcOffset { tail_fraction: 0.1 });
        snarl.connect(
            OutPinId { node: a, output: 0 },
            InPinId { node: a, input: 0 },
        );
        let res = eval(&snarl);
        assert!(err_of(&res, a).contains("Cycle or blocked by cyclic input"));
        assert!(!res.outputs.contains_key(&a));
    }

    #[test]
    fn bridge_between_two_cycles_is_blocked_not_labelled_a_cycle_member() {
        // Regression test: sink-stripping used to leave the acyclic bridge
        // node X (A -> X -> C, with A/B and C/D each cyclic) in the
        // "cycle" remainder and blamed it as a cycle member. Kahn alone
        // must report every unresolved node with the same honest
        // "cycle or blocked" wording and no invented member list.
        let mut snarl = Snarl::new();
        let mk = |snarl: &mut Snarl<NmrNode>| {
            snarl.insert_node(pos2(0.0, 0.0), NmrNode::DcOffset { tail_fraction: 0.1 })
        };
        let (a, b, x) = (mk(&mut snarl), mk(&mut snarl), mk(&mut snarl));
        // C has two inputs: pin 0 takes the bridge from X, pin 1 closes
        // the C/D cycle.
        let c = snarl.insert_node(
            pos2(0.0, 0.0),
            NmrNode::CompareMetrics { label: "c".into() },
        );
        let d = mk(&mut snarl);
        let wire = |snarl: &mut Snarl<NmrNode>, from: NodeId, to: NodeId| {
            snarl.connect(
                OutPinId {
                    node: from,
                    output: 0,
                },
                InPinId { node: to, input: 0 },
            );
        };
        wire(&mut snarl, a, b);
        wire(&mut snarl, b, a);
        wire(&mut snarl, c, d);
        snarl.connect(
            OutPinId { node: d, output: 0 },
            InPinId { node: c, input: 1 },
        );
        wire(&mut snarl, a, x);
        wire(&mut snarl, x, c);

        let res = eval(&snarl);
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
        // 300-node ring: the old code cloned one giant "nodes [...]" string
        // per member. Each error must now be a short per-node message.
        let mut snarl = Snarl::new();
        let mut ids = Vec::new();
        for _ in 0..300 {
            ids.push(snarl.insert_node(pos2(0.0, 0.0), NmrNode::DcOffset { tail_fraction: 0.1 }));
        }
        for w in ids.windows(2) {
            snarl.connect(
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
        snarl.connect(
            OutPinId {
                node: last,
                output: 0,
            },
            InPinId {
                node: first,
                input: 0,
            },
        );

        let res = eval(&snarl);
        assert_eq!(res.errors.len(), ids.len());
        for e in res.errors.values() {
            assert!(e.contains("Cycle or blocked by cyclic input"), "got: {e}");
            assert!(e.len() < 200, "error must not grow with cycle size: {e}");
        }
    }

    #[test]
    fn missing_required_input_is_an_error_not_silence() {
        let mut snarl = Snarl::new();
        let fft = snarl.insert_node(
            pos2(0.0, 0.0),
            NmrNode::Fft1D {
                half_first_point: true,
            },
        );
        let res = eval(&snarl);
        let e = err_of(&res, fft);
        assert!(e.contains("Missing required input 'Signal'"), "got: {e}");
        assert!(!res.outputs.contains_key(&fft));
    }

    #[test]
    fn wrong_kind_wire_and_failed_upstream_surface_errors() {
        // Snarl::connect does not check pin kinds (the UI does), so a
        // hand-edited workflow can wire a 2D output into a 1D pin.
        let mut snarl = Snarl::new();
        let src2d = snarl.insert_node(
            pos2(0.0, 0.0),
            NmrNode::Synthetic2DCosy {
                rows: 32,
                cols: 32,
                noise_sigma: 0.0,
                seed: 1,
            },
        );
        let fft = snarl.insert_node(
            pos2(0.0, 0.0),
            NmrNode::Fft1D {
                half_first_point: true,
            },
        );
        let plot = snarl.insert_node(
            pos2(0.0, 0.0),
            NmrNode::SpectrumPlot1D {
                label: "x".into(),
                visible: true,
                show_real: true,
                show_imag: false,
                show_magnitude: false,
                show_baseline: false,
            },
        );
        snarl.connect(
            OutPinId {
                node: src2d,
                output: 0,
            },
            InPinId {
                node: fft,
                input: 0,
            },
        );
        snarl.connect(
            OutPinId {
                node: fft,
                output: 0,
            },
            InPinId {
                node: plot,
                input: 0,
            },
        );

        let res = eval(&snarl);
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
        let mut snarl = Snarl::new();
        let loaded = snarl.insert_node(
            pos2(0.0, 0.0),
            NmrNode::LoadedDataset1D {
                dataset_key: "nope.fid".into(),
            },
        );
        let fft = snarl.insert_node(
            pos2(0.0, 0.0),
            NmrNode::Fft1D {
                half_first_point: true,
            },
        );
        snarl.connect(
            OutPinId {
                node: loaded,
                output: 0,
            },
            InPinId {
                node: fft,
                input: 0,
            },
        );
        let res = eval(&snarl);
        assert!(err_of(&res, loaded).contains("'nope.fid' not loaded"));
        assert!(err_of(&res, fft).contains("upstream node"));
    }

    #[test]
    fn very_long_chain_evaluates_without_recursion() {
        // 5000-deep chain: the old recursive DFS overflowed the stack here.
        let mut snarl = Snarl::new();
        let src = snarl.insert_node(
            pos2(0.0, 0.0),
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
            last = snarl.insert_node(pos2(0.0, 0.0), NmrNode::ZeroFill { multiplier: 1 });
            snarl.connect(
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
        let res = eval(&snarl);
        assert!(res.errors.is_empty(), "errors: {:?}", res.errors);
        assert!(res.outputs.contains_key(&last));
    }

    #[test]
    fn zero_sized_synthetic_is_a_parameter_error() {
        let mut snarl = Snarl::new();
        let bad = snarl.insert_node(
            pos2(0.0, 0.0),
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
        let res = eval(&snarl);
        assert!(err_of(&res, bad).contains("point count is 0"));
    }

    fn build_1d_peak_pipeline(points: usize) -> (Snarl<NmrNode>, [NodeId; 7]) {
        let mut snarl = Snarl::new();
        let src = snarl.insert_node(
            pos2(0.0, 0.0),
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
        let dc = snarl.insert_node(pos2(100.0, 0.0), NmrNode::DcOffset { tail_fraction: 0.1 });
        let apod = snarl.insert_node(pos2(200.0, 0.0), NmrNode::default_apodization());
        let fft = snarl.insert_node(
            pos2(300.0, 0.0),
            NmrNode::Fft1D {
                half_first_point: true,
            },
        );
        let baseline = snarl.insert_node(
            pos2(400.0, 0.0),
            NmrNode::BaselineCorrect {
                method: nmr_dsp::BaselineMethod::Polynomial,
                lambda_exp: 6.0,
                poly_degree: 2,
            },
        );
        let peaks = snarl.insert_node(
            pos2(500.0, 0.0),
            NmrNode::PeakPick {
                snr_threshold: 5.0,
                min_separation_pts: 4,
                use_magnitude: false,
            },
        );
        let plot = snarl.insert_node(
            pos2(600.0, 0.0),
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
            snarl.connect(
                OutPinId { node: a, output: 0 },
                InPinId {
                    node: b,
                    input: pin,
                },
            );
        }
        (snarl, [src, dc, apod, fft, baseline, peaks, plot])
    }

    #[test]
    fn editing_downstream_peak_pick_preserves_upstream_versions_and_arc_buffers() {
        let (mut snarl, [src, dc, apod, fft, baseline, peaks, plot]) = build_1d_peak_pipeline(512);
        let d1 = BTreeMap::new();
        let d2 = BTreeMap::new();
        let mut results = EvalResults::default();
        evaluate_graph_incremental(&snarl, &d1, &d2, &mut results);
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

        if let Some(NmrNode::PeakPick { snr_threshold, .. }) = snarl.get_node_mut(peaks) {
            *snr_threshold = 12.0;
        }
        evaluate_graph_incremental(&snarl, &d1, &d2, &mut results);
        assert!(results.errors.is_empty(), "{:?}", results.errors);

        // Regression assertion: upstream version IDs and timings stay untouched.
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

        // Zero-copy Arc sharing across node boundaries.
        let NodeOutput::D1(cur_baseline_arc) = &results.outputs[&baseline] else {
            panic!()
        };
        assert!(Arc::ptr_eq(&prev_baseline_arc, cur_baseline_arc));
        let NodeOutput::Plot1D { signal, .. } = &results.outputs[&plot] else {
            panic!()
        };
        assert!(Arc::ptr_eq(&prev_baseline_arc, signal));

        // Exact numerical equivalence against a fresh full evaluation.
        let fresh = eval(&snarl);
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
        let (mut snarl, [src, dc, apod, fft, baseline, peaks, plot]) = build_1d_peak_pipeline(256);
        let d1 = BTreeMap::new();
        let d2 = BTreeMap::new();
        let mut results = EvalResults::default();
        evaluate_graph_incremental(&snarl, &d1, &d2, &mut results);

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
            }) = snarl.get_node_mut(plot)
            {
                match toggle {
                    0 => *show_real = !*show_real,
                    1 => *show_imag = !*show_imag,
                    2 => *show_magnitude = !*show_magnitude,
                    3 => *show_baseline = !*show_baseline,
                    _ => *visible = !*visible,
                }
            }
            evaluate_graph_incremental(&snarl, &d1, &d2, &mut results);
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
        let mut snarl = crate::nodes::build_preset_snarl(WorkflowPreset::Cosy2D);
        let src = snarl
            .node_ids()
            .find(|(_, n)| matches!(n, NmrNode::Synthetic2DCosy { .. }))
            .unwrap()
            .0;
        let fft = snarl
            .node_ids()
            .find(|(_, n)| matches!(n, NmrNode::Fft2D { .. }))
            .unwrap()
            .0;
        let heatmap = snarl
            .node_ids()
            .find(|(_, n)| matches!(n, NmrNode::HeatmapPlot2D { .. }))
            .unwrap()
            .0;
        let trace = snarl.insert_node(
            pos2(400.0, 200.0),
            NmrNode::Trace2D {
                axis: Axis::F2,
                fixed_ppm: 2.0,
                projection: None,
            },
        );
        snarl.connect(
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
        evaluate_graph_incremental(&snarl, &d1, &d2, &mut results);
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

        // Editing Trace2D reuses Synthetic2DCosy + Fft2D and leaves HeatmapPlot2D texture untouched.
        if let Some(NmrNode::Trace2D { fixed_ppm, .. }) = snarl.get_node_mut(trace) {
            *fixed_ppm = 3.5;
        }
        evaluate_graph_incremental(&snarl, &d1, &d2, &mut results);
        assert_eq!(results.changed_nodes, HashSet::from([trace]));
        assert!(results.invalidated_textures_2d.is_empty());

        // Changing HeatmapPlot2D visible or label must NOT invalidate textures_2d.
        if let Some(NmrNode::HeatmapPlot2D { visible, label, .. }) = snarl.get_node_mut(heatmap) {
            *visible = false;
            *label = "Renamed".into();
        }
        evaluate_graph_incremental(&snarl, &d1, &d2, &mut results);
        assert_eq!(results.changed_nodes, HashSet::from([heatmap]));
        assert!(results.invalidated_textures_2d.is_empty());

        // Changing floor_pct or use_magnitude MUST invalidate textures_2d.
        if let Some(NmrNode::HeatmapPlot2D { floor_pct, .. }) = snarl.get_node_mut(heatmap) {
            *floor_pct = 12.5;
        }
        evaluate_graph_incremental(&snarl, &d1, &d2, &mut results);
        assert!(results.invalidated_textures_2d.contains(&heatmap));

        if let Some(NmrNode::HeatmapPlot2D { use_magnitude, .. }) = snarl.get_node_mut(heatmap) {
            *use_magnitude = !*use_magnitude;
        }
        evaluate_graph_incremental(&snarl, &d1, &d2, &mut results);
        assert!(results.invalidated_textures_2d.contains(&heatmap));

        // Changing upstream 2D source invalidates Fft2D, Trace2D, and HeatmapPlot2D texture.
        if let Some(NmrNode::Synthetic2DCosy { seed, .. }) = snarl.get_node_mut(src) {
            *seed += 1;
        }
        evaluate_graph_incremental(&snarl, &d1, &d2, &mut results);
        assert!(results.changed_nodes.contains(&src));
        assert!(results.changed_nodes.contains(&fft));
        assert!(results.changed_nodes.contains(&trace));
        assert!(results.invalidated_textures_2d.contains(&heatmap));
    }

    #[test]
    fn cache_invalidates_on_wire_changes_cycles_and_dataset_reloads() {
        let mut snarl = Snarl::new();
        let loaded = snarl.insert_node(
            pos2(0.0, 0.0),
            NmrNode::LoadedDataset1D {
                dataset_key: "sample.fid".into(),
            },
        );
        let fft = snarl.insert_node(
            pos2(100.0, 0.0),
            NmrNode::Fft1D {
                half_first_point: true,
            },
        );
        let independent = snarl.insert_node(pos2(0.0, 200.0), NmrNode::default_synthetic_ethanol());
        snarl.connect(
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

        // 1. Initially dataset is missing.
        evaluate_graph_incremental(&snarl, &d1, &d2, &mut results);
        assert!(err_of(&results, loaded).contains("not loaded"));
        let indep_ver = results.output_versions[&independent];

        // 2. Loading the dataset invalidates loaded + fft, preserves independent.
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
        evaluate_graph_incremental(&snarl, &d1, &d2, &mut results);
        assert!(results.errors.is_empty(), "{:?}", results.errors);
        assert_eq!(results.output_versions[&independent], indep_ver);
        assert!(results.changed_nodes.contains(&loaded));
        assert!(results.changed_nodes.contains(&fft));
        let fft_ver_1 = results.output_versions[&fft];

        // 3. Reloading the same key with a new Arc invalidates loaded + fft.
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
        evaluate_graph_incremental(&snarl, &d1, &d2, &mut results);
        assert_ne!(results.output_versions[&fft], fft_ver_1);
        assert_eq!(results.output_versions[&independent], indep_ver);

        // 4. Disconnecting wire invalidates fft, preserves loaded and independent.
        let loaded_ver = results.output_versions[&loaded];
        snarl.disconnect(
            OutPinId {
                node: loaded,
                output: 0,
            },
            InPinId {
                node: fft,
                input: 0,
            },
        );
        evaluate_graph_incremental(&snarl, &d1, &d2, &mut results);
        assert!(err_of(&results, fft).contains("Missing required input"));
        assert_eq!(results.output_versions[&loaded], loaded_ver);
        assert_eq!(results.output_versions[&independent], indep_ver);

        // 5. Creating a cycle on fft marks cycle error, breaking it recovers.
        snarl.connect(
            OutPinId {
                node: fft,
                output: 0,
            },
            InPinId {
                node: fft,
                input: 0,
            },
        );
        evaluate_graph_incremental(&snarl, &d1, &d2, &mut results);
        assert!(err_of(&results, fft).contains("Cycle or blocked by cyclic input"));
        assert_eq!(results.output_versions[&independent], indep_ver);

        snarl.disconnect(
            OutPinId {
                node: fft,
                output: 0,
            },
            InPinId {
                node: fft,
                input: 0,
            },
        );
        snarl.connect(
            OutPinId {
                node: loaded,
                output: 0,
            },
            InPinId {
                node: fft,
                input: 0,
            },
        );
        evaluate_graph_incremental(&snarl, &d1, &d2, &mut results);
        assert!(results.errors.is_empty(), "{:?}", results.errors);
        assert!(results.outputs.contains_key(&fft));

        // 6. Deleting a node prunes its outputs, versions, and fingerprints.
        snarl.remove_node(independent);
        evaluate_graph_incremental(&snarl, &d1, &d2, &mut results);
        assert!(!results.outputs.contains_key(&independent));
        assert!(!results.output_versions.contains_key(&independent));
        assert!(!results.fingerprints.contains_key(&independent));

        // 7. clear_cache forces full re-evaluation and bumps versions.
        let prev_loaded_ver = results.output_versions[&loaded];
        results.clear_cache();
        evaluate_graph_incremental(&snarl, &d1, &d2, &mut results);
        assert_ne!(results.output_versions[&loaded], prev_loaded_ver);
    }

    #[test]
    #[ignore = "release-mode performance benchmark; run with `cargo test --release -p nmr-read-gui -- --ignored --nocapture`"]
    fn bench_incremental_1d_65536_and_2d_1024() {
        use std::time::Instant;

        // --- 1D 65,536-point pipeline (Synthetic1D -> Apod -> FFT -> Phase -> Baseline -> PeakPick -> SpectrumPlot1D) ---
        let mut snarl_1d = Snarl::new();
        let src = snarl_1d.insert_node(
            pos2(0.0, 0.0),
            NmrNode::Synthetic1D {
                preset: nmr_dsp::SyntheticPreset::Ethanol,
                points: 65_536,
                sf_mhz: 500.0,
                sw_ppm: 10.0,
                carrier_ppm: 5.0,
                noise_sigma: 0.15,
                seed: 42,
            },
        );
        let apod = snarl_1d.insert_node(pos2(100.0, 0.0), NmrNode::default_apodization());
        let fft = snarl_1d.insert_node(
            pos2(200.0, 0.0),
            NmrNode::Fft1D {
                half_first_point: true,
            },
        );
        let phase = snarl_1d.insert_node(
            pos2(300.0, 0.0),
            NmrNode::PhaseCorrect {
                phi0_deg: 0.0,
                phi1_deg: 0.0,
                pivot_frac: 0.5,
                auto_entropy: true,
                allow_first_order: false,
            },
        );
        let baseline = snarl_1d.insert_node(
            pos2(400.0, 0.0),
            NmrNode::BaselineCorrect {
                method: nmr_dsp::BaselineMethod::ArPls,
                lambda_exp: 6.0,
                poly_degree: 3,
            },
        );
        let peaks = snarl_1d.insert_node(
            pos2(500.0, 0.0),
            NmrNode::PeakPick {
                snr_threshold: 6.0,
                min_separation_pts: 4,
                use_magnitude: false,
            },
        );
        let plot = snarl_1d.insert_node(
            pos2(600.0, 0.0),
            NmrNode::SpectrumPlot1D {
                label: "65k".into(),
                visible: true,
                show_real: true,
                show_imag: false,
                show_magnitude: false,
                show_baseline: false,
            },
        );
        for (a, b, pin) in [
            (src, apod, 0),
            (apod, fft, 0),
            (fft, phase, 0),
            (phase, baseline, 0),
            (baseline, peaks, 0),
            (baseline, plot, 0),
            (peaks, plot, 1),
        ] {
            snarl_1d.connect(
                OutPinId { node: a, output: 0 },
                InPinId {
                    node: b,
                    input: pin,
                },
            );
        }

        let d1 = BTreeMap::new();
        let d2 = BTreeMap::new();
        let mut res_1d = EvalResults::default();

        let t_full = Instant::now();
        evaluate_graph_incremental(&snarl_1d, &d1, &d2, &mut res_1d);
        let full_1d_ms = t_full.elapsed().as_secs_f64() * 1000.0;
        assert!(res_1d.errors.is_empty(), "{:?}", res_1d.errors);

        if let Some(NmrNode::PeakPick { snr_threshold, .. }) = snarl_1d.get_node_mut(peaks) {
            *snr_threshold = 8.0;
        }
        let t_peak = Instant::now();
        evaluate_graph_incremental(&snarl_1d, &d1, &d2, &mut res_1d);
        let peak_edit_ms = t_peak.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(res_1d.changed_nodes, HashSet::from([peaks, plot]));

        if let Some(NmrNode::SpectrumPlot1D { show_imag, .. }) = snarl_1d.get_node_mut(plot) {
            *show_imag = true;
        }
        let t_toggle = Instant::now();
        evaluate_graph_incremental(&snarl_1d, &d1, &d2, &mut res_1d);
        let toggle_ms = t_toggle.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(res_1d.changed_nodes, HashSet::from([plot]));

        // --- 2D 1024x1024 pipeline (Synthetic2DCosy -> Fft2D -> HeatmapPlot2D + Trace2D) ---
        let mut snarl_2d = Snarl::new();
        let src2 = snarl_2d.insert_node(
            pos2(0.0, 0.0),
            NmrNode::Synthetic2DCosy {
                rows: 1024,
                cols: 1024,
                noise_sigma: 0.05,
                seed: 7,
            },
        );
        let fft2 = snarl_2d.insert_node(pos2(100.0, 0.0), NmrNode::Fft2D { transform_f1: true });
        let heatmap = snarl_2d.insert_node(
            pos2(200.0, 0.0),
            NmrNode::HeatmapPlot2D {
                label: "COSY 1024".into(),
                visible: true,
                use_magnitude: true,
                floor_pct: 5.0,
            },
        );
        let trace = snarl_2d.insert_node(
            pos2(200.0, 150.0),
            NmrNode::Trace2D {
                axis: nmr_dsp::plane::Axis::F2,
                fixed_ppm: 2.0,
                projection: None,
            },
        );
        for (a, b) in [(src2, fft2), (fft2, heatmap), (fft2, trace)] {
            snarl_2d.connect(
                OutPinId { node: a, output: 0 },
                InPinId { node: b, input: 0 },
            );
        }

        let mut res_2d = EvalResults::default();
        let t_full_2d = Instant::now();
        evaluate_graph_incremental(&snarl_2d, &d1, &d2, &mut res_2d);
        let full_2d_ms = t_full_2d.elapsed().as_secs_f64() * 1000.0;
        assert!(res_2d.errors.is_empty(), "{:?}", res_2d.errors);

        let NodeOutput::D2(fft2_arc) = &res_2d.outputs[&fft2] else {
            panic!()
        };
        let NodeOutput::Plot2D {
            matrix: heatmap_arc,
            ..
        } = &res_2d.outputs[&heatmap]
        else {
            panic!()
        };
        assert!(Arc::ptr_eq(fft2_arc, heatmap_arc));

        if let Some(NmrNode::Trace2D { fixed_ppm, .. }) = snarl_2d.get_node_mut(trace) {
            *fixed_ppm = 3.2;
        }
        let t_trace_2d = Instant::now();
        evaluate_graph_incremental(&snarl_2d, &d1, &d2, &mut res_2d);
        let trace_edit_ms = t_trace_2d.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(res_2d.changed_nodes, HashSet::from([trace]));
        assert!(res_2d.invalidated_textures_2d.is_empty());

        eprintln!(
            "BENCH 1D 65536: full={full_1d_ms:.2} ms | peak_edit={peak_edit_ms:.3} ms | plot_toggle={toggle_ms:.3} ms"
        );
        eprintln!(
            "BENCH 2D 1024x1024: full={full_2d_ms:.2} ms | trace_edit={trace_edit_ms:.3} ms | zero_copy_arc=true"
        );
        assert!(
            peak_edit_ms < 15.0,
            "1D 65536 PeakPick edit took {peak_edit_ms:.2} ms (limit: 15 ms)"
        );
        assert!(
            toggle_ms < 2.0,
            "1D 65536 SpectrumPlot1D toggle took {toggle_ms:.2} ms (limit: 2 ms)"
        );
    }
}

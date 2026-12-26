mod exec;
mod topo;
mod validate;

use crate::nodes::{NmrNode, NodeOutput};
use egui_snarl::{NodeId, Snarl};
use nmr_core::{Signal1D, Signal2D};
use nmr_io::LoadedDataset;
use std::collections::{BTreeMap, HashMap};

use exec::{ExecContext, execute_node};
use topo::{build_incoming_wires, topological_sort};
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

/// Evaluation results for the entire node graph.
#[derive(Default)]
pub struct EvalResults {
    pub outputs: HashMap<NodeId, NodeOutput>,
    pub timings_ms: HashMap<NodeId, f64>,
    pub errors: HashMap<NodeId, String>,
    pub total_ms: f64,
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
    datasets_1d: &BTreeMap<String, Signal1D>,
    datasets_2d: &BTreeMap<String, Signal2D>,
) -> EvalResults {
    let t_start = now_ms();
    let incoming = build_incoming_wires(snarl);
    let topo = topological_sort(snarl, &incoming);

    let mut results = EvalResults {
        errors: topo.cycle_errors,
        ..Default::default()
    };

    for node_id in topo.order {
        let Some(node) = snarl.get_node(node_id) else {
            continue;
        };
        let t0 = now_ms();
        let validation = validate_node_inputs(node_id, node, &incoming, &results);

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
                results: &mut results,
            };
            execute_node(node_id, node, &mut ctx)
        };

        if let Some(val) = produced {
            results.outputs.insert(node_id, val);
        }
        results.timings_ms.insert(node_id, (now_ms() - t0).max(0.0));
    }

    results.total_ms = (now_ms() - t_start).max(0.0);
    results
}

pub fn register_loaded_dataset(
    name: String,
    ds: LoadedDataset,
    datasets_1d: &mut BTreeMap<String, Signal1D>,
    datasets_2d: &mut BTreeMap<String, Signal2D>,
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
            datasets_1d.insert(name.clone(), s);
            (false, name)
        }
        LoadedDataset::D2(s2) => {
            datasets_2d.insert(name.clone(), s2);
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
            let mut snarl = Snarl::new();
            let bad = snarl.insert_node(
                pos2(0.0, 0.0),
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
            let cadzow = snarl.insert_node(
                pos2(0.0, 0.0),
                NmrNode::CadzowDenoise {
                    config: nmr_dsp::CadzowConfig::default(),
                },
            );
            snarl.connect(
                OutPinId {
                    node: bad,
                    output: 0,
                },
                InPinId {
                    node: cadzow,
                    input: 0,
                },
            );
            let res = eval(&snarl);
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
            let mut snarl = Snarl::new();
            let src = snarl.insert_node(pos2(0.0, 0.0), NmrNode::default_synthetic_ethanol());
            let fft = snarl.insert_node(
                pos2(0.0, 0.0),
                NmrNode::Fft1D {
                    half_first_point: true,
                },
            );
            let bl = snarl.insert_node(pos2(0.0, 0.0), bad_node);
            let peaks = snarl.insert_node(
                pos2(0.0, 0.0),
                NmrNode::PeakPick {
                    snr_threshold: 5.0,
                    min_separation_pts: 4,
                    use_magnitude: false,
                },
            );
            for (from, to) in [(src, fft), (fft, bl), (bl, peaks)] {
                snarl.connect(
                    OutPinId {
                        node: from,
                        output: 0,
                    },
                    InPinId { node: to, input: 0 },
                );
            }

            let res = eval(&snarl);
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
}

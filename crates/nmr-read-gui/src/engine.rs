use crate::nodes::{NmrNode, NodeOutput, PinKind};
use egui_snarl::{NodeId, Snarl};
use nmr_core::{Domain, Signal1D, Signal2D, compute_metrics};
use nmr_dsp::{
    apply_apodization, auto_phase_entropy, cadzow_denoise, dc_offset_correction, fft_1d, fft_2d,
    generate_synthetic_2d_cosy, generate_synthetic_fid, ifft_1d, phase_correct, pick_peaks,
    remove_digital_filter, savitzky_golay_smooth, subtract_baseline, wavelet_denoise, zero_fill,
};
use nmr_io::LoadedDataset;
use std::collections::{BTreeMap, HashMap, HashSet};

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
        NmrNode::Synthetic1D { points, .. } if *points == 0 => {
            Some("Invalid parameters: point count is 0".into())
        }
        NmrNode::Synthetic2DCosy { rows, cols, .. } if *rows == 0 || *cols == 0 => Some(format!(
            "Invalid parameters: 2D size is {rows}x{cols} (rows and cols must be > 0)"
        )),
        _ => None,
    }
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
    let mut results = EvalResults::default();

    // Build incoming wire lookup: (target_node, input_idx) -> source_node
    let mut incoming: HashMap<(NodeId, usize), NodeId> = HashMap::new();
    for (out_pin, in_pin) in snarl.wires() {
        incoming.insert((in_pin.node, in_pin.input), out_pin.node);
    }

    let all_ids: Vec<NodeId> = snarl.node_ids().map(|(id, _)| id).collect();
    let known: HashSet<NodeId> = all_ids.iter().copied().collect();

    // Predecessor sets (distinct source nodes) and successor lists for Kahn.
    let mut preds: HashMap<NodeId, HashSet<NodeId>> = HashMap::new();
    let mut succs: HashMap<NodeId, Vec<NodeId>> = HashMap::new();
    for (&(dst, _input), &src) in &incoming {
        if known.contains(&src) && known.contains(&dst) && preds.entry(dst).or_default().insert(src)
        {
            succs.entry(src).or_default().push(dst);
        }
    }
    let mut indegree: HashMap<NodeId, usize> = all_ids
        .iter()
        .map(|id| (*id, preds.get(id).map_or(0, HashSet::len)))
        .collect();

    // Iterative Kahn topological sort (deterministic: seed in snarl order).
    let mut queue: std::collections::VecDeque<NodeId> = all_ids
        .iter()
        .copied()
        .filter(|id| indegree[id] == 0)
        .collect();
    let mut order: Vec<NodeId> = Vec::with_capacity(all_ids.len());
    while let Some(id) = queue.pop_front() {
        order.push(id);
        if let Some(succs) = succs.get(&id) {
            for &dst in succs {
                let d = indegree.get_mut(&dst).expect("known successor");
                *d -= 1;
                if *d == 0 {
                    queue.push_back(dst);
                }
            }
        }
    }

    // Whatever Kahn could not schedule is in a cycle or downstream of one.
    // Kahn alone cannot soundly pinpoint exact cycle members (that needs
    // SCCs; a sink-stripping pass falsely implicates acyclic nodes on a
    // path between two cycles), so every unresolved node gets the same
    // short diagnostic naming one unresolved predecessor. This is linear
    // work and each message stays small regardless of graph size.
    if order.len() < all_ids.len() {
        for &id in all_ids.iter().filter(|id| indegree[*id] > 0) {
            let blocker = preds
                .get(&id)
                .and_then(|p| p.iter().filter(|p| indegree[*p] > 0).min_by_key(|p| p.0))
                .copied();
            let msg = match blocker {
                Some(b) => format!(
                    "Cycle or blocked by cyclic input: node #{} depends on unresolved node #{}; remove or rewire a connection in the cycle",
                    id.0, b.0
                ),
                None => format!(
                    "Cycle or blocked by cyclic input: node #{} could not be evaluated; remove or rewire a connection in the cycle",
                    id.0
                ),
            };
            results.errors.insert(id, msg);
        }
    }

    for node_id in order {
        let Some(node) = snarl.get_node(node_id) else {
            continue;
        };
        let t0 = now_ms();

        let get_in_d1 = |pin_idx: usize, outs: &HashMap<NodeId, NodeOutput>| -> Option<Signal1D> {
            let src = incoming.get(&(node_id, pin_idx))?;
            match outs.get(src)? {
                NodeOutput::D1(s) => Some(s.clone()),
                _ => None,
            }
        };
        let get_in_d2 = |pin_idx: usize, outs: &HashMap<NodeId, NodeOutput>| -> Option<Signal2D> {
            let src = incoming.get(&(node_id, pin_idx))?;
            match outs.get(src)? {
                NodeOutput::D2(s) => Some(s.clone()),
                _ => None,
            }
        };
        let get_in_peaks =
            |pin_idx: usize, outs: &HashMap<NodeId, NodeOutput>| -> Option<nmr_core::PeakList> {
                let src = incoming.get(&(node_id, pin_idx))?;
                match outs.get(src)? {
                    NodeOutput::Peaks(p) => Some(p.clone()),
                    _ => None,
                }
            };

        // Validate required pins before evaluating: a missing wire, a
        // wrong-kind wire (hand-edited workflow), or a failed upstream must
        // surface as this node's error, not as silently missing output.
        // Optional pins (CompareMetrics reference, SpectrumPlot peaks) that
        // are wired but invalid are noted while still evaluating without them.
        let (blocked_error, note_error) = {
            let kind_name = |k: PinKind| match k {
                PinKind::Signal1D => "1D signal",
                PinKind::Signal2D => "2D signal",
                PinKind::PeakList => "peak list",
            };
            let check_pin = |pin_idx: usize, expected: PinKind| -> Option<String> {
                let label = node
                    .input_pins()
                    .get(pin_idx)
                    .map(|(l, _)| *l)
                    .unwrap_or("input");
                let Some(&src) = incoming.get(&(node_id, pin_idx)) else {
                    return Some(format!(
                        "Missing required input '{label}': connect a {} output to this pin",
                        kind_name(expected)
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
                        kind_name(expected),
                        src.0,
                        output_kind_name(out)
                    )),
                    None => Some(format!(
                        "Input '{label}' unavailable: upstream node #{} produced no output",
                        src.0
                    )),
                }
            };
            let required: &[(usize, PinKind)] = match node {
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
            };
            let optional: Option<(usize, PinKind)> = match node {
                NmrNode::CompareMetrics { .. } => Some((1, PinKind::Signal1D)),
                NmrNode::SpectrumPlot1D { .. } => Some((1, PinKind::PeakList)),
                _ => None,
            };
            let blocked = validation_error(node).or_else(|| {
                required
                    .iter()
                    .find_map(|&(idx, kind)| check_pin(idx, kind))
            });
            let note = if blocked.is_none() {
                optional.and_then(|(idx, kind)| {
                    incoming.get(&(node_id, idx))?;
                    check_pin(idx, kind)
                        .map(|e| format!("{e}; continuing without this optional input"))
                })
            } else {
                None
            };
            (blocked, note)
        };

        let produced: Option<NodeOutput> = if let Some(err) = blocked_error {
            results.errors.insert(node_id, err);
            None
        } else {
            if let Some(note) = note_error {
                results.errors.insert(node_id, note);
            }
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
                if let Some(s) = datasets_1d.get(dataset_key) {
                    Some(NodeOutput::D1(s.clone()))
                } else {
                    results
                        .errors
                        .insert(node_id, format!("Dataset '{dataset_key}' not loaded"));
                    None
                }
            }
            NmrNode::LoadedDataset2D { dataset_key } => {
                if let Some(s) = datasets_2d.get(dataset_key) {
                    Some(NodeOutput::D2(s.clone()))
                } else {
                    results
                        .errors
                        .insert(node_id, format!("2D dataset '{dataset_key}' not loaded"));
                    None
                }
            }
            NmrNode::RemoveDigitalFilter {
                use_override,
                grpdly_override,
            } => get_in_d1(0, &results.outputs).map(|s| {
                NodeOutput::D1(remove_digital_filter(
                    &s,
                    if *use_override {
                        Some(*grpdly_override)
                    } else {
                        None
                    },
                ))
            }),
            NmrNode::DcOffset { tail_fraction } => {
                get_in_d1(0, &results.outputs).map(|s| NodeOutput::D1(dc_offset_correction(&s, *tail_fraction)))
            }
            NmrNode::Apodization { config } => get_in_d1(0, &results.outputs).map(|s| {
                let (out, _env) = apply_apodization(&s, config);
                NodeOutput::D1(out)
            }),
            NmrNode::ZeroFill { multiplier } => {
                get_in_d1(0, &results.outputs).map(|s| NodeOutput::D1(zero_fill(&s, 0, *multiplier)))
            }
            NmrNode::WaveletDenoise { config } => {
                get_in_d1(0, &results.outputs).map(|s| NodeOutput::D1(wavelet_denoise(&s, config)))
            }
            NmrNode::CadzowDenoise { config } => {
                get_in_d1(0, &results.outputs).map(|s| NodeOutput::D1(cadzow_denoise(&s, config)))
            }
            NmrNode::SavitzkyGolay {
                half_window,
                poly_order,
            } => get_in_d1(0, &results.outputs)
                .map(|s| NodeOutput::D1(savitzky_golay_smooth(&s, *half_window, *poly_order))),
            NmrNode::Fft1D { half_first_point } => {
                get_in_d1(0, &results.outputs).map(|s| NodeOutput::D1(fft_1d(&s, *half_first_point)))
            }
            NmrNode::Ifft1D => get_in_d1(0, &results.outputs).map(|s| NodeOutput::D1(ifft_1d(&s))),
            NmrNode::PhaseCorrect {
                phi0_deg,
                phi1_deg,
                pivot_frac,
                auto_entropy,
                allow_first_order,
            } => get_in_d1(0, &results.outputs).map(|s| {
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
            } => get_in_d1(0, &results.outputs).map(|s| {
                let param = match method {
                    nmr_dsp::BaselineMethod::ArPls => 10.0_f64.powf(*lambda_exp),
                    nmr_dsp::BaselineMethod::Polynomial => *poly_degree as f64,
                };
                NodeOutput::D1(subtract_baseline(&s, *method, param))
            }),
            NmrNode::Fft2D { transform_f1 } => {
                get_in_d2(0, &results.outputs).map(|s| NodeOutput::D2(fft_2d(&s, *transform_f1)))
            }
            NmrNode::Reference1D { observed, target, sf_mhz } => {
                get_in_d1(0, &results.outputs).and_then(|mut signal| {
                    let result = sf_mhz.map_or(Ok(()), |sf| signal.set_observe_frequency(sf))
                        .and_then(|()| {
                            if observed == target && signal.domain == Domain::Frequency { Ok(()) }
                            else { signal.reference_ppm(*observed, *target) }
                        });
                    match result {
                        Ok(()) => Some(NodeOutput::D1(signal)),
                        Err(e) => {
                            results.errors.insert(node_id, e.into());
                            None
                        }
                    }
                })
            }
            NmrNode::Trace2D { axis, fixed_ppm, projection } => {
                // Borrow the plane. A row extraction should never copy the matrix.
                let src = incoming[&(node_id, 0)];
                let Some(NodeOutput::D2(matrix)) = results.outputs.get(&src) else { unreachable!() };
                let trace = match projection {
                    Some(mode) => nmr_dsp::plane::projection(matrix, *axis, *mode),
                    None => nmr_dsp::plane::slice(matrix, *axis, *fixed_ppm),
                };
                match trace {
                    Ok(s) => Some(NodeOutput::D1(s)),
                    Err(e) => {
                        results.errors.insert(node_id, e.into());
                        None
                    }
                }
            }
            NmrNode::PeakPick {
                snr_threshold,
                min_separation_pts,
                use_magnitude,
            } => get_in_d1(0, &results.outputs).and_then(|s| {
                if s.domain != Domain::Frequency {
                    results.errors.insert(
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
                let test = get_in_d1(0, &results.outputs);
                let reference = get_in_d1(1, &results.outputs);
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
            } => get_in_d1(0, &results.outputs).map(|signal| {
                let peaks = if signal.domain == Domain::Frequency {
                    get_in_peaks(1, &results.outputs)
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
            } => get_in_d2(0, &results.outputs).map(|matrix| NodeOutput::Plot2D {
                label: label.clone(),
                matrix,
                visible: *visible,
                use_magnitude: *use_magnitude,
                floor_pct: *floor_pct,
            }),
            }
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
}

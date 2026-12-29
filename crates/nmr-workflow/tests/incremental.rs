//! Timings for the shared evaluator. Assert reuse independently of machine speed.
//! cargo test --release -p nmr-workflow --test incremental -- --ignored --nocapture
use nmr_workflow::{
    EvalResults, InPinId, NmrNode, NodeOutput, NodePos, OutPinId, WorkflowGraph,
    evaluate_graph_incremental,
};
use std::{
    collections::{BTreeMap, HashSet},
    sync::Arc,
    time::Instant,
};

#[test]
#[ignore = "manual timing benchmark, run in release mode"]
fn bench_incremental_1d_65536() {
    // --- 1D 65,536-point pipeline (Synthetic1D -> Apod -> FFT -> Phase -> Baseline -> PeakPick -> SpectrumPlot1D) ---
    let mut graph_1d = WorkflowGraph::new();
    let src = graph_1d.insert_node(
        NodePos::new(0.0, 0.0),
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
    let apod = graph_1d.insert_node(NodePos::new(100.0, 0.0), NmrNode::default_apodization());
    let fft = graph_1d.insert_node(
        NodePos::new(200.0, 0.0),
        NmrNode::Fft1D {
            half_first_point: true,
        },
    );
    let phase = graph_1d.insert_node(
        NodePos::new(300.0, 0.0),
        NmrNode::PhaseCorrect {
            phi0_deg: 0.0,
            phi1_deg: 0.0,
            pivot_frac: 0.5,
            auto_entropy: true,
            allow_first_order: false,
        },
    );
    let baseline = graph_1d.insert_node(
        NodePos::new(400.0, 0.0),
        NmrNode::BaselineCorrect {
            method: nmr_dsp::BaselineMethod::ArPls,
            lambda_exp: 6.0,
            poly_degree: 3,
        },
    );
    let peaks = graph_1d.insert_node(
        NodePos::new(500.0, 0.0),
        NmrNode::PeakPick {
            snr_threshold: 6.0,
            min_separation_pts: 4,
            use_magnitude: false,
        },
    );
    let plot = graph_1d.insert_node(
        NodePos::new(600.0, 0.0),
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
        graph_1d.connect(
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
    evaluate_graph_incremental(&graph_1d, &d1, &d2, &mut res_1d);
    let full_1d_ms = t_full.elapsed().as_secs_f64() * 1000.0;
    assert!(res_1d.errors.is_empty(), "{:?}", res_1d.errors);

    if let Some(NmrNode::PeakPick { snr_threshold, .. }) =
        graph_1d.nodes.get_mut(&peaks).map(|n| &mut n.value)
    {
        *snr_threshold = 8.0;
    }
    let t_peak = Instant::now();
    evaluate_graph_incremental(&graph_1d, &d1, &d2, &mut res_1d);
    let peak_edit_ms = t_peak.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(res_1d.changed_nodes, HashSet::from([peaks, plot]));

    if let Some(NmrNode::SpectrumPlot1D { show_imag, .. }) =
        graph_1d.nodes.get_mut(&plot).map(|n| &mut n.value)
    {
        *show_imag = true;
    }
    let t_toggle = Instant::now();
    evaluate_graph_incremental(&graph_1d, &d1, &d2, &mut res_1d);
    let toggle_ms = t_toggle.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(res_1d.changed_nodes, HashSet::from([plot]));

    eprintln!(
        "BENCH 1D 65536: full={full_1d_ms:.2} ms | peak_edit={peak_edit_ms:.3} ms | plot_toggle={toggle_ms:.3} ms"
    );
}

#[test]
#[ignore = "manual timing benchmark, run in release mode"]
fn bench_incremental_2d_1024() {
    let d1 = BTreeMap::new();
    let d2 = BTreeMap::new();
    // --- 2D 1024x1024 pipeline (Synthetic2DCosy -> Fft2D -> HeatmapPlot2D + Trace2D) ---
    let mut graph_2d = WorkflowGraph::new();
    let src2 = graph_2d.insert_node(
        NodePos::new(0.0, 0.0),
        NmrNode::Synthetic2DCosy {
            rows: 1024,
            cols: 1024,
            noise_sigma: 0.05,
            seed: 7,
            quadrature_mode: None,
        },
    );
    let fft2 = graph_2d.insert_node(NodePos::new(100.0, 0.0), NmrNode::default_fft_2d());
    let heatmap =
        graph_2d.insert_node(NodePos::new(200.0, 0.0), NmrNode::default_heatmap_plot_2d());
    let trace = graph_2d.insert_node(
        NodePos::new(200.0, 150.0),
        NmrNode::Trace2D {
            axis: nmr_dsp::plane::Axis::F2,
            fixed_ppm: 2.0,
            projection: None,
        },
    );
    for (a, b) in [(src2, fft2), (fft2, heatmap), (fft2, trace)] {
        graph_2d.connect(
            OutPinId { node: a, output: 0 },
            InPinId { node: b, input: 0 },
        );
    }

    let mut res_2d = EvalResults::default();
    let t_full_2d = Instant::now();
    evaluate_graph_incremental(&graph_2d, &d1, &d2, &mut res_2d);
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

    if let Some(NmrNode::Trace2D { fixed_ppm, .. }) =
        graph_2d.nodes.get_mut(&trace).map(|n| &mut n.value)
    {
        *fixed_ppm = 3.2;
    }
    let t_trace_2d = Instant::now();
    evaluate_graph_incremental(&graph_2d, &d1, &d2, &mut res_2d);
    let trace_edit_ms = t_trace_2d.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(res_2d.changed_nodes, HashSet::from([trace]));
    assert!(res_2d.invalidated_textures_2d.is_empty());

    eprintln!(
        "BENCH 2D 1024x1024: full={full_2d_ms:.2} ms | trace_edit={trace_edit_ms:.3} ms | zero_copy_arc=true"
    );
}

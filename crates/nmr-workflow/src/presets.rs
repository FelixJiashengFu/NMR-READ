use crate::graph::{InPinId, NodeId, NodePos, OutPinId, WorkflowGraph};
use crate::nodes::{IntensityScale, NmrNode, Plot2DMode, SyntheticPseudo2DKind, WorkflowPreset};
use nmr_core::{DynamicsModel, QuadratureMode};
use nmr_dsp::{BaselineMethod, SyntheticPreset};

/// Build ready-to-run workflow presets for immediate exploration.
pub fn build_preset_graph(preset: WorkflowPreset) -> WorkflowGraph {
    let mut graph = WorkflowGraph::new();
    match preset {
        WorkflowPreset::EthanolIntegration => {
            build_integration(&mut graph, SyntheticPreset::Ethanol);
            add_cosy(&mut graph, 385.0);
        }
        WorkflowPreset::QnmrMixture => build_integration(&mut graph, SyntheticPreset::QnmrMixture),
        WorkflowPreset::EthanolDenoiseCompare => build_ethanol_denoise_compare(&mut graph),
        WorkflowPreset::PhaseAndBaseline => build_phase_and_baseline(&mut graph),
        WorkflowPreset::Cosy2D => add_cosy(&mut graph, 140.0),
        WorkflowPreset::StatesTppi2D => build_states_tppi_2d(&mut graph),
        WorkflowPreset::DynamicsPseudo2D => build_dynamics_pseudo_2d(&mut graph),
    }
    graph
}

fn connect(graph: &mut WorkflowGraph, from: NodeId, output: usize, to: NodeId, input: usize) {
    graph.connect(OutPinId { node: from, output }, InPinId { node: to, input });
}

fn build_integration(graph: &mut WorkflowGraph, preset: SyntheticPreset) {
    let qnmr = preset == SyntheticPreset::QnmrMixture;
    let source = graph.insert_node(
        NodePos::new(40.0, 100.0),
        NmrNode::Synthetic1D {
            preset,
            points: 16384,
            sf_mhz: 500.0,
            sw_ppm: 10.0,
            carrier_ppm: if qnmr { 5.0 } else { 4.5 },
            noise_sigma: if qnmr { 0.0005 } else { 0.0 },
            seed: 42,
        },
    );
    let fft = graph.insert_node(
        NodePos::new(340.0, 100.0),
        NmrNode::Fft1D {
            half_first_point: true,
        },
    );
    let plot = graph.insert_node(
        NodePos::new(570.0, 100.0),
        NmrNode::SpectrumPlot1D {
            label: if qnmr {
                "Synthetic qNMR / 500 MHz"
            } else {
                "Ethanol / 500 MHz"
            }
            .into(),
            visible: true,
            show_real: true,
            show_imag: false,
            show_magnitude: false,
            show_baseline: false,
        },
    );
    connect(graph, source, 0, fft, 0);
    connect(graph, fft, 0, plot, 0);
}

fn build_ethanol_denoise_compare(graph: &mut WorkflowGraph) {
    let clean_src = graph.insert_node(
        NodePos::new(40.0, 40.0),
        NmrNode::Synthetic1D {
            preset: SyntheticPreset::Ethanol,
            points: 1024,
            sf_mhz: 500.0,
            sw_ppm: 10.0,
            carrier_ppm: 5.0,
            noise_sigma: 0.0,
            seed: 42,
        },
    );
    let noisy_src = graph.insert_node(
        NodePos::new(40.0, 260.0),
        NmrNode::default_synthetic_ethanol(),
    );

    let clean_fft = graph.insert_node(
        NodePos::new(300.0, 40.0),
        NmrNode::Fft1D {
            half_first_point: true,
        },
    );
    let noisy_fft = graph.insert_node(
        NodePos::new(300.0, 210.0),
        NmrNode::Fft1D {
            half_first_point: true,
        },
    );
    let swt = graph.insert_node(NodePos::new(600.0, 390.0), NmrNode::default_wavelet());

    let cadzow = graph.insert_node(NodePos::new(300.0, 630.0), NmrNode::default_cadzow());
    let cadzow_fft = graph.insert_node(
        NodePos::new(600.0, 680.0),
        NmrNode::Fft1D {
            half_first_point: true,
        },
    );

    let peaks = graph.insert_node(
        NodePos::new(900.0, 630.0),
        NmrNode::PeakPick {
            snr_threshold: 6.0,
            min_separation_pts: 4,
            use_magnitude: false,
        },
    );
    let cmp = graph.insert_node(
        NodePos::new(900.0, 30.0),
        NmrNode::CompareMetrics {
            label: "Cadzow vs Clean".into(),
        },
    );

    let plot_noisy = graph.insert_node(
        NodePos::new(900.0, 230.0),
        NmrNode::SpectrumPlot1D {
            label: "Noisy Ethanol".into(),
            visible: true,
            show_real: true,
            show_imag: false,
            show_magnitude: false,
            show_baseline: false,
        },
    );
    let plot_cadzow = graph.insert_node(
        NodePos::new(1200.0, 650.0),
        NmrNode::SpectrumPlot1D {
            label: "Cadzow SVD".into(),
            visible: true,
            show_real: true,
            show_imag: false,
            show_magnitude: false,
            show_baseline: false,
        },
    );
    let plot_swt = graph.insert_node(
        NodePos::new(900.0, 425.0),
        NmrNode::SpectrumPlot1D {
            label: "Wavelet (Sym4)".into(),
            visible: false,
            show_real: true,
            show_imag: false,
            show_magnitude: false,
            show_baseline: false,
        },
    );

    for (from, to, input) in [
        (clean_src, clean_fft, 0),
        (noisy_src, noisy_fft, 0),
        (noisy_fft, swt, 0),
        (noisy_src, cadzow, 0),
        (cadzow, cadzow_fft, 0),
        (cadzow_fft, peaks, 0),
        (cadzow_fft, cmp, 0),
        (clean_fft, cmp, 1),
        (noisy_fft, plot_noisy, 0),
        (cadzow_fft, plot_cadzow, 0),
        (peaks, plot_cadzow, 1),
        (swt, plot_swt, 0),
    ] {
        connect(graph, from, 0, to, input);
    }
}

fn build_phase_and_baseline(graph: &mut WorkflowGraph) {
    let src = graph.insert_node(
        NodePos::new(40.0, 120.0),
        NmrNode::Synthetic1D {
            preset: SyntheticPreset::Ethylbenzene,
            points: 2048,
            sf_mhz: 500.0,
            sw_ppm: 10.0,
            carrier_ppm: 5.0,
            noise_sigma: 0.08,
            seed: 7,
        },
    );
    let apod = graph.insert_node(NodePos::new(280.0, 120.0), NmrNode::default_apodization());
    let zf = graph.insert_node(
        NodePos::new(550.0, 120.0),
        NmrNode::ZeroFill {
            multiplier: 2,
            target_len: None,
        },
    );
    let fft = graph.insert_node(
        NodePos::new(830.0, 120.0),
        NmrNode::Fft1D {
            half_first_point: true,
        },
    );
    let phase = graph.insert_node(
        NodePos::new(1020.0, 120.0),
        NmrNode::PhaseCorrect {
            phi0_deg: 0.0,
            phi1_deg: 0.0,
            pivot_frac: 0.5,
            auto_entropy: true,
            allow_first_order: false,
        },
    );
    let bl = graph.insert_node(
        NodePos::new(1250.0, 120.0),
        NmrNode::BaselineCorrect {
            method: BaselineMethod::ArPls,
            lambda_exp: 6.0,
            poly_degree: 3,
        },
    );
    let peaks = graph.insert_node(
        NodePos::new(1250.0, 384.0),
        NmrNode::PeakPick {
            snr_threshold: 8.0,
            min_separation_pts: 4,
            use_magnitude: false,
        },
    );
    let plot = graph.insert_node(
        NodePos::new(1525.0, 180.0),
        NmrNode::SpectrumPlot1D {
            label: "Ethylbenzene (Phased + arPLS)".into(),
            visible: true,
            show_real: true,
            show_imag: false,
            show_magnitude: false,
            show_baseline: true,
        },
    );

    for (from, to, input) in [
        (src, apod, 0),
        (apod, zf, 0),
        (zf, fft, 0),
        (fft, phase, 0),
        (phase, bl, 0),
        (bl, peaks, 0),
        (bl, plot, 0),
        (peaks, plot, 1),
    ] {
        connect(graph, from, 0, to, input);
    }
}

fn add_cosy(graph: &mut WorkflowGraph, y: f32) {
    let src = graph.insert_node(
        NodePos::new(40.0, y),
        NmrNode::Synthetic2DCosy {
            rows: 128,
            cols: 128,
            noise_sigma: 0.05,
            seed: 12,
            quadrature_mode: None,
        },
    );
    let fft2 = graph.insert_node(NodePos::new(340.0, y), NmrNode::default_fft_2d());
    let heat = graph.insert_node(
        NodePos::new(570.0, y),
        NmrNode::HeatmapPlot2D {
            label: "2D COSY Magnitude".into(),
            visible: true,
            use_magnitude: true,
            floor_pct: 2.0,
            ceil_pct: 100.0,
            scale: IntensityScale::Linear,
            opacity: 1.0,
            view_mode: Plot2DMode::Heatmap,
            contour_levels: 12,
            contour_factor: 1.4,
            contour_floor_pct: 5.0,
            show_projections: true,
        },
    );
    connect(graph, src, 0, fft2, 0);
    connect(graph, fft2, 0, heat, 0);
}

fn build_states_tppi_2d(graph: &mut WorkflowGraph) {
    let src = graph.insert_node(
        NodePos::new(40.0, 140.0),
        NmrNode::Synthetic2DCosy {
            rows: 64,
            cols: 128,
            noise_sigma: 0.0,
            seed: 12,
            quadrature_mode: Some(QuadratureMode::StatesTppi),
        },
    );
    let fft2 = graph.insert_node(
        NodePos::new(340.0, 140.0),
        NmrNode::Fft2D {
            transform_f1: true,
            quadrature_mode: Some(QuadratureMode::StatesTppi),
            f2_p0_deg: 0.0,
            f2_p1_deg: 0.0,
            f1_p0_deg: 0.0,
            f1_p1_deg: 0.0,
            f2_zero_fill: 2,
            f1_zero_fill: 2,
            remove_df_f2: false,
        },
    );
    let plot = graph.insert_node(
        NodePos::new(660.0, 140.0),
        NmrNode::HeatmapPlot2D {
            label: "2D States-TPPI Contours".into(),
            visible: true,
            use_magnitude: false,
            floor_pct: 2.0,
            ceil_pct: 100.0,
            scale: IntensityScale::Linear,
            opacity: 1.0,
            view_mode: Plot2DMode::Contour,
            contour_levels: 12,
            contour_factor: 1.4,
            contour_floor_pct: 5.0,
            show_projections: true,
        },
    );
    connect(graph, src, 0, fft2, 0);
    connect(graph, fft2, 0, plot, 0);
}

fn build_dynamics_pseudo_2d(graph: &mut WorkflowGraph) {
    let src = graph.insert_node(
        NodePos::new(40.0, 140.0),
        NmrNode::SyntheticPseudo2D {
            model: SyntheticPseudo2DKind::T1InversionRecovery,
        },
    );
    let fit = graph.insert_node(
        NodePos::new(360.0, 140.0),
        NmrNode::DynamicsFit {
            model: DynamicsModel::T1InversionRecovery,
            peak_ppms: Vec::new(),
            half_window_bins: 2,
        },
    );
    connect(graph, src, 0, fit, 0);
}

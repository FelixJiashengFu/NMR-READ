use nmr_dsp::measure::{MeasureOptions, Region};
use nmr_dsp::plane::{Axis, Projection};
use nmr_dsp::{
    ApodizationConfig, BaselineMethod, SyntheticPreset, WindowType, generate_synthetic_fid,
};
use nmr_io::export::export_axis_csv;
use nmr_workflow::{
    AnalysisPage, AnalysisSettings, InPinId, IntegralSettings, NmrNode, NodeId, NodeOutput,
    NodePos, OutPinId, WorkflowDocument, WorkflowGraph, WorkflowPreset, build_preset_graph,
    evaluate_document,
};
use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::process::{Command, Output};

struct Fixture(PathBuf);

impl Fixture {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("nmr-run-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn run(&self, args: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_nmr-read"))
            .args(args)
            .current_dir(&self.0)
            .output()
            .unwrap()
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn wire(g: &mut WorkflowGraph, src: NodeId, dst: NodeId, input: usize) {
    g.connect(
        OutPinId {
            node: src,
            output: 0,
        },
        InPinId { node: dst, input },
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "Existing integration fixture spanning the complete workflow"
)]
fn run_1d_conditioning_manual_phase_and_poly_baseline_matches_studio() {
    let f = Fixture::new("1d_conditioning");

    // Generate a realistic 1D ethanol FID and save as axis-CSV.
    let fid = generate_synthetic_fid(SyntheticPreset::Ethanol, 512, 500.0, 10.0, 5.0, 0.05, 11);
    fs::write(f.0.join("sample.csv"), export_axis_csv(&fid)).unwrap();

    // Build a Studio graph exercising nodes previously absent from CLI:
    // RemoveDigitalFilter (GRPDLY override) -> DcOffset -> Apodization (Gaussian)
    // -> ZeroFill -> Fft1D -> Ifft1D -> Fft1D -> PhaseCorrect (manual)
    // -> BaselineCorrect (Polynomial) -> SavitzkyGolay -> PeakPick + SpectrumPlot1D.
    let mut g = WorkflowGraph::new();
    let src = g.insert_node(
        NodePos::new(10.0, 20.0),
        NmrNode::LoadedDataset1D {
            dataset_key: "sample.csv".into(),
        },
    );
    let rdf = g.insert_node(
        NodePos::new(100.0, 20.0),
        NmrNode::RemoveDigitalFilter {
            use_override: true,
            grpdly_override: 0.0,
        },
    );
    let dc = g.insert_node(
        NodePos::new(200.0, 20.0),
        NmrNode::DcOffset {
            tail_fraction: 0.12,
        },
    );
    let apod = g.insert_node(
        NodePos::new(300.0, 20.0),
        NmrNode::Apodization {
            config: ApodizationConfig {
                window: WindowType::LorentzToGauss,
                lb_hz: 0.5,
                gb_frac: 0.2,
                ..Default::default()
            },
        },
    );
    let zf = g.insert_node(
        NodePos::new(400.0, 20.0),
        NmrNode::ZeroFill {
            multiplier: 2,
            target_len: None,
        },
    );
    let fft1 = g.insert_node(
        NodePos::new(500.0, 20.0),
        NmrNode::Fft1D {
            half_first_point: true,
        },
    );
    let ifft = g.insert_node(NodePos::new(600.0, 20.0), NmrNode::Ifft1D);
    let fft2 = g.insert_node(
        NodePos::new(700.0, 20.0),
        NmrNode::Fft1D {
            half_first_point: false,
        },
    );
    let phase = g.insert_node(
        NodePos::new(800.0, 20.0),
        NmrNode::PhaseCorrect {
            phi0_deg: 15.0,
            phi1_deg: -5.0,
            pivot_frac: 0.5,
            auto_entropy: false,
            allow_first_order: false,
        },
    );
    let bl = g.insert_node(
        NodePos::new(900.0, 20.0),
        NmrNode::BaselineCorrect {
            method: BaselineMethod::Polynomial,
            lambda_exp: 6.0,
            poly_degree: 3,
        },
    );
    let sg = g.insert_node(
        NodePos::new(1000.0, 20.0),
        NmrNode::SavitzkyGolay {
            half_window: 3,
            poly_order: 2,
        },
    );
    let peaks = g.insert_node(
        NodePos::new(1100.0, 120.0),
        NmrNode::PeakPick {
            snr_threshold: 5.0,
            min_separation_pts: 4,
            use_magnitude: false,
        },
    );
    let plot = g.insert_node(
        NodePos::new(1200.0, 20.0),
        NmrNode::SpectrumPlot1D {
            label: "Conditioned".into(),
            visible: true,
            show_real: true,
            show_imag: false,
            show_magnitude: false,
            show_baseline: true,
        },
    );

    for (a, b, pin) in [
        (src, rdf, 0),
        (rdf, dc, 0),
        (dc, apod, 0),
        (apod, zf, 0),
        (zf, fft1, 0),
        (fft1, ifft, 0),
        (ifft, fft2, 0),
        (fft2, phase, 0),
        (phase, bl, 0),
        (bl, sg, 0),
        (sg, peaks, 0),
        (sg, plot, 0),
        (peaks, plot, 1),
    ] {
        wire(&mut g, a, b, pin);
    }

    let doc = WorkflowDocument::from_graph(g, AnalysisSettings::default());
    fs::write(
        f.0.join("pipeline.nmrflow.json"),
        doc.to_json_pretty().unwrap(),
    )
    .unwrap();

    // Evaluate directly through nmr_workflow (Studio's engine) for reference parity.
    let loaded_fid = nmr_io::load_from_path(f.0.join("sample.csv"))
        .unwrap()
        .into_1d()
        .unwrap();
    let mut ds_1d = BTreeMap::new();
    ds_1d.insert("sample.csv".into(), std::sync::Arc::new(loaded_fid));
    let studio_eval = evaluate_document(&doc, &ds_1d, &BTreeMap::new());
    assert!(studio_eval.errors.is_empty(), "{:?}", studio_eval.errors);
    let NodeOutput::Plot1D {
        signal: expected_sig,
        ..
    } = &studio_eval.outputs[&plot]
    else {
        panic!("expected Plot1D output");
    };
    let NodeOutput::Peaks(expected_peaks) = &studio_eval.outputs[&peaks] else {
        panic!("expected Peaks output");
    };

    // Execute via CLI `nmr-read run` with axis-csv export and --json summary.
    let out = f.run(&[
        "run",
        "pipeline.nmrflow.json",
        "sample.csv",
        "--out-dir",
        "out",
        "--format",
        "axis-csv",
        "--json",
    ]);
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let summary: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(summary["succeeded"], 1);
    assert_eq!(summary["failed"], 0);
    assert_eq!(
        summary["samples"][0]["peaks"][0]["count"],
        expected_peaks.peaks.len()
    );

    // Reload exported spectrum and compare point-by-point against Studio output.
    let exported = nmr_io::load_from_path(f.0.join("out/sample.csv"))
        .unwrap()
        .into_1d()
        .unwrap();
    assert_eq!(exported.len(), expected_sig.len());
    for (a, b) in exported.data.iter().zip(expected_sig.data.iter()) {
        assert!(
            (a.re - b.re).abs() < 1e-9,
            "re mismatch: {} vs {}",
            a.re,
            b.re
        );
        assert!(
            (a.im - b.im).abs() < 1e-9,
            "im mismatch: {} vs {}",
            a.im,
            b.im
        );
    }
    assert!(f.0.join("out/sample_peaks.csv").exists());
    assert!(f.0.join("out/summary.json").exists());
}

#[test]
fn run_2d_trace_extraction_and_reference_headlessly() {
    let f = Fixture::new("2d_trace");

    let mut g = build_preset_graph(WorkflowPreset::Cosy2D);
    let fft2 = g
        .node_ids()
        .find(|(_, n)| matches!(n, NmrNode::Fft2D { .. }))
        .unwrap()
        .0;
    let trace = g.insert_node(
        NodePos::new(600.0, 300.0),
        NmrNode::Trace2D {
            axis: Axis::F2,
            fixed_ppm: 0.0,
            projection: Some(Projection::MaxMagnitude),
        },
    );
    let ref1d = g.insert_node(
        NodePos::new(900.0, 300.0),
        NmrNode::Reference1D {
            observed: 1.2,
            target: 1.1,
            sf_mhz: Some(400.0),
            carrier_ppm: None,
        },
    );
    let peaks = g.insert_node(
        NodePos::new(1200.0, 300.0),
        NmrNode::PeakPick {
            snr_threshold: 5.0,
            min_separation_pts: 2,
            use_magnitude: true,
        },
    );
    wire(&mut g, fft2, trace, 0);
    wire(&mut g, trace, ref1d, 0);
    wire(&mut g, ref1d, peaks, 0);

    let doc = WorkflowDocument::from_graph(g, AnalysisSettings::default());
    fs::write(f.0.join("cosy.nmrflow.json"), doc.to_json_pretty().unwrap()).unwrap();

    let out = f.run(&[
        "run",
        "cosy.nmrflow.json",
        "--out-dir",
        "out",
        "--format",
        "pipe",
        "--json",
    ]);
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let summary: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(summary["succeeded"], 1);
    assert!(summary["samples"][0]["peaks"][0]["count"].as_u64().unwrap() > 0);
    assert!(f.0.join("out/cosy_nmrflow_peaks.csv").exists());
}

#[test]
fn run_saved_integrals_and_batch_disambiguates_identical_basenames() {
    let f = Fixture::new("batch_integrals");

    // Two subdirectories containing files with identical basenames.
    fs::create_dir_all(f.0.join("batch_a")).unwrap();
    fs::create_dir_all(f.0.join("batch_b")).unwrap();
    let fid_a = generate_synthetic_fid(SyntheticPreset::Ethanol, 4096, 500.0, 10.0, 4.5, 0.0, 1);
    let fid_b = generate_synthetic_fid(SyntheticPreset::Ethanol, 4096, 500.0, 10.0, 4.5, 0.02, 2);
    fs::write(f.0.join("batch_a/sample.csv"), export_axis_csv(&fid_a)).unwrap();
    fs::write(f.0.join("batch_b/sample.csv"), export_axis_csv(&fid_b)).unwrap();

    // Build workflow with LoadedDataset1D -> Fft1D -> SpectrumPlot1D + saved Ethanol integral regions.
    let mut g = WorkflowGraph::new();
    let src = g.insert_node(
        NodePos::new(40.0, 100.0),
        NmrNode::LoadedDataset1D {
            dataset_key: "template.csv".into(),
        },
    );
    let fft = g.insert_node(
        NodePos::new(340.0, 100.0),
        NmrNode::Fft1D {
            half_first_point: true,
        },
    );
    let plot = g.insert_node(
        NodePos::new(570.0, 100.0),
        NmrNode::SpectrumPlot1D {
            label: "Ethanol".into(),
            visible: true,
            show_real: true,
            show_imag: false,
            show_magnitude: false,
            show_baseline: false,
        },
    );
    wire(&mut g, src, fft, 0);
    wire(&mut g, fft, plot, 0);

    let mut analysis = AnalysisSettings {
        page: AnalysisPage::Integrals,
        spectrum: Some(plot.0),
        ..Default::default()
    };
    analysis.areas.insert(
        plot.0,
        IntegralSettings {
            regions: vec![
                Region {
                    label: "CH3".into(),
                    from_ppm: 1.25,
                    to_ppm: 1.11,
                },
                Region {
                    label: "CH2".into(),
                    from_ppm: 3.73,
                    to_ppm: 3.57,
                },
                Region {
                    label: "OH".into(),
                    from_ppm: 4.92,
                    to_ppm: 4.72,
                },
            ],
            opts: MeasureOptions {
                reference: Some((0, 3.0)),
                ..Default::default()
            },
            padding: 0.04,
            qnmr: None,
        },
    );
    let doc = WorkflowDocument::from_graph(g, analysis);
    fs::write(
        f.0.join("ethanol.nmrflow.json"),
        doc.to_json_pretty().unwrap(),
    )
    .unwrap();

    let out = f.run(&[
        "run",
        "ethanol.nmrflow.json",
        "batch_a/sample.csv",
        "batch_b/sample.csv",
        "--out-dir",
        "out",
        "--format",
        "jdx",
        "--json",
    ]);
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let summary: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(summary["total"], 2);
    assert_eq!(summary["succeeded"], 2);
    assert_eq!(summary["samples"][0]["sample"], "sample_1");
    assert_eq!(summary["samples"][1]["sample"], "sample_2");

    // Verify collision-free per-sample JDX + integral CSV + combined summary CSV.
    assert!(f.0.join("out/sample_1.jdx").exists());
    assert!(f.0.join("out/sample_2.jdx").exists());
    assert!(f.0.join("out/sample_1_integrals.csv").exists());
    assert!(f.0.join("out/sample_2_integrals.csv").exists());
    let combined = fs::read_to_string(f.0.join("out/integrals_summary.csv")).unwrap();
    assert!(combined.starts_with("sample,source,node_id,"));
    assert!(combined.contains("sample_1"));
    assert!(combined.contains("sample_2"));

    // Verify CH3 relative integral == 3.0 and CH2 ~= 2.0.
    let plot_key = plot.0.to_string();
    let rows_a = &summary["samples"][0]["integrals"][&plot_key];
    assert!((rows_a[0]["relative"].as_f64().unwrap() - 3.0).abs() < 1e-6);
    assert!((rows_a[1]["relative"].as_f64().unwrap() - 2.0).abs() < 0.2);
}

#[test]
fn run_multi_source_bind_source_key_and_ambiguous_rejection() {
    let f = Fixture::new("multi_source");

    let clean = generate_synthetic_fid(SyntheticPreset::TwoPeaks, 256, 500.0, 10.0, 5.0, 0.0, 1);
    let noisy = generate_synthetic_fid(SyntheticPreset::TwoPeaks, 256, 500.0, 10.0, 5.0, 0.1, 2);
    fs::write(f.0.join("ref.csv"), export_axis_csv(&clean)).unwrap();
    fs::write(f.0.join("s1.csv"), export_axis_csv(&noisy)).unwrap();
    fs::write(f.0.join("s2.csv"), export_axis_csv(&clean)).unwrap();

    let mut g = WorkflowGraph::new();
    let sample_node = g.insert_node(
        NodePos::new(0.0, 0.0),
        NmrNode::LoadedDataset1D {
            dataset_key: "sample_key".into(),
        },
    );
    let ref_node = g.insert_node(
        NodePos::new(0.0, 120.0),
        NmrNode::LoadedDataset1D {
            dataset_key: "ref_key".into(),
        },
    );
    let fft_s = g.insert_node(
        NodePos::new(200.0, 0.0),
        NmrNode::Fft1D {
            half_first_point: true,
        },
    );
    let fft_r = g.insert_node(
        NodePos::new(200.0, 120.0),
        NmrNode::Fft1D {
            half_first_point: true,
        },
    );
    let cmp = g.insert_node(
        NodePos::new(400.0, 60.0),
        NmrNode::CompareMetrics {
            label: "Sample vs Ref".into(),
        },
    );
    wire(&mut g, sample_node, fft_s, 0);
    wire(&mut g, ref_node, fft_r, 0);
    wire(&mut g, fft_s, cmp, 0);
    wire(&mut g, fft_r, cmp, 1);

    let doc = WorkflowDocument::from_graph(g, AnalysisSettings::default());
    fs::write(
        f.0.join("compare.nmrflow.json"),
        doc.to_json_pretty().unwrap(),
    )
    .unwrap();

    // Ambiguous batch binding must fail naming both expected dataset keys.
    let ambig = f.run(&["run", "compare.nmrflow.json", "s1.csv", "s2.csv"]);
    assert!(!ambig.status.success());
    let stderr = String::from_utf8_lossy(&ambig.stderr);
    assert!(stderr.contains("sample_key"), "stderr: {stderr}");
    assert!(stderr.contains("ref_key"), "stderr: {stderr}");

    // Explicit --bind for ref_key + batch inputs with --source-key sample_key succeeds.
    let ok = f.run(&[
        "run",
        "compare.nmrflow.json",
        "s1.csv",
        "s2.csv",
        "--bind",
        "ref_key=ref.csv",
        "--source-key",
        "sample_key",
        "--json",
    ]);
    assert!(
        ok.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&ok.stderr)
    );
    let summary: serde_json::Value = serde_json::from_slice(&ok.stdout).unwrap();
    assert_eq!(summary["succeeded"], 2);
    assert!(summary["samples"][0]["metrics"][0]["metrics"]["ssim"].is_number());
    // s2 == ref so RMSE should be ~0.
    assert!(
        summary["samples"][1]["metrics"][0]["metrics"]["rmse"]
            .as_f64()
            .unwrap()
            < 1e-9
    );
}

#[test]
fn run_continue_on_error_and_overwrite_protection() {
    let f = Fixture::new("errors_and_safety");

    let fid = generate_synthetic_fid(SyntheticPreset::TwoPeaks, 128, 500.0, 10.0, 5.0, 0.0, 1);
    let good_bytes = export_axis_csv(&fid);
    fs::write(f.0.join("good.csv"), &good_bytes).unwrap();
    fs::write(f.0.join("broken.csv"), "not,valid,nmr\nfoo,bar,baz\n").unwrap();

    let mut g = WorkflowGraph::new();
    let src = g.insert_node(
        NodePos::new(0.0, 0.0),
        NmrNode::LoadedDataset1D {
            dataset_key: "input.csv".into(),
        },
    );
    let fft = g.insert_node(
        NodePos::new(200.0, 0.0),
        NmrNode::Fft1D {
            half_first_point: true,
        },
    );
    wire(&mut g, src, fft, 0);
    let doc = WorkflowDocument::from_graph(g, AnalysisSettings::default());
    fs::write(
        f.0.join("simple.nmrflow.json"),
        doc.to_json_pretty().unwrap(),
    )
    .unwrap();

    // --continue-on-error processes good.csv, records broken.csv failure, and exits non-zero.
    let res = f.run(&[
        "run",
        "simple.nmrflow.json",
        "good.csv",
        "broken.csv",
        "--out-dir",
        "out",
        "--continue-on-error",
        "--json",
    ]);
    assert!(!res.status.success());
    let summary: serde_json::Value = serde_json::from_slice(&res.stdout).unwrap();
    assert_eq!(summary["total"], 2);
    assert_eq!(summary["succeeded"], 1);
    assert_eq!(summary["failed"], 1);
    assert_eq!(summary["samples"][0]["status"], "ok");
    assert_eq!(summary["samples"][1]["status"], "error");
    assert!(f.0.join("out/good.csv").exists());
    assert!(f.0.join("out/summary.json").exists());

    // Attempting to write into `.` where `good.csv` would overwrite the input must fail safely.
    let overwrite = f.run(&["run", "simple.nmrflow.json", "good.csv", "--out-dir", "."]);
    assert!(!overwrite.status.success());
    let stderr = String::from_utf8_lossy(&overwrite.stderr);
    assert!(stderr.contains("overwrite"), "stderr: {stderr}");
    assert_eq!(
        fs::read_to_string(f.0.join("good.csv")).unwrap(),
        good_bytes
    );
}

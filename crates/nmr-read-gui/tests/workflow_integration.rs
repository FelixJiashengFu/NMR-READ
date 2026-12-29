use egui::pos2;
use egui_snarl::{InPinId, OutPinId, Snarl};
use nmr_core::{AcquisitionParams, Domain, Signal1D, Signal2D};
use nmr_io::{LoadedDataset, load_from_virtual_tree};
use nmr_read_gui::app::take_vendor_bundle;
use nmr_read_gui::engine::{evaluate_graph, register_loaded_dataset};
use nmr_read_gui::nodes::{NmrNode, NodeOutput, WorkflowPreset, build_preset_snarl};
use num_complex::Complex64;
use std::collections::BTreeMap;
use std::path::Path;

fn eval_empty(snarl: &Snarl<NmrNode>) -> nmr_read_gui::engine::EvalResults {
    evaluate_graph(snarl, &BTreeMap::new(), &BTreeMap::new())
}

#[test]
fn all_workflow_presets_construct_evaluate_and_roundtrip_json() {
    let presets = [
        (WorkflowPreset::EthanolIntegration, 6, 4),
        (WorkflowPreset::QnmrMixture, 3, 2),
        (WorkflowPreset::EthanolDenoiseCompare, 12, 12),
        (WorkflowPreset::PhaseAndBaseline, 8, 8),
        (WorkflowPreset::Cosy2D, 3, 2),
        (WorkflowPreset::StatesTppi2D, 3, 2),
        (WorkflowPreset::DynamicsPseudo2D, 2, 1),
    ];

    for (preset, expected_nodes, expected_wires) in presets {
        let snarl = build_preset_snarl(preset);
        assert_eq!(
            snarl.node_ids().count(),
            expected_nodes,
            "{preset:?} node count mismatch"
        );
        assert_eq!(
            snarl.wires().count(),
            expected_wires,
            "{preset:?} wire count mismatch"
        );

        let res = eval_empty(&snarl);
        assert!(
            res.errors.is_empty(),
            "{preset:?} evaluated with errors: {:?}",
            res.errors
        );
        assert_eq!(
            res.outputs.len(),
            expected_nodes,
            "{preset:?} should produce an output for every node"
        );

        // Verify .nmrflow.json compatibility via Snarl serialization round-trip.
        let json = serde_json::to_string_pretty(&snarl).expect("serialize preset");
        let restored: Snarl<NmrNode> = serde_json::from_str(&json).expect("deserialize preset");
        let res2 = eval_empty(&restored);
        assert!(
            res2.errors.is_empty(),
            "{preset:?} round-trip evaluated with errors: {:?}",
            res2.errors
        );
        assert_eq!(res2.outputs.len(), expected_nodes);
    }
}

#[test]
fn ethanol_denoise_compare_produces_metrics_peaks_and_plots() {
    let snarl = build_preset_snarl(WorkflowPreset::EthanolDenoiseCompare);
    let res = eval_empty(&snarl);
    assert!(res.errors.is_empty(), "{:?}", res.errors);

    let has_metrics = res
        .outputs
        .values()
        .any(|o| matches!(o, NodeOutput::Metrics(m) if m.ssim.is_some()));
    let has_peaks = res
        .outputs
        .values()
        .any(|o| matches!(o, NodeOutput::Peaks(p) if !p.peaks.is_empty()));
    let plot_count = res
        .outputs
        .values()
        .filter(|o| matches!(o, NodeOutput::Plot1D { .. }))
        .count();

    assert!(has_metrics, "expected CompareMetrics output with SSIM");
    assert!(has_peaks, "expected non-empty PeakList output");
    assert_eq!(plot_count, 3, "expected 3 1D spectrum plots");
}

#[test]
fn cycle_detection_blocks_cycle_and_downstream_without_affecting_independent_branch() {
    let mut snarl = Snarl::new();
    let a = snarl.insert_node(pos2(0.0, 0.0), NmrNode::DcOffset { tail_fraction: 0.1 });
    let b = snarl.insert_node(pos2(100.0, 0.0), NmrNode::DcOffset { tail_fraction: 0.1 });
    let downstream = snarl.insert_node(
        pos2(200.0, 0.0),
        NmrNode::Fft1D {
            half_first_point: true,
        },
    );
    let self_loop = snarl.insert_node(
        pos2(0.0, 100.0),
        NmrNode::ZeroFill {
            multiplier: 2,
            target_len: None,
        },
    );

    let src = snarl.insert_node(pos2(0.0, 200.0), NmrNode::default_synthetic_ethanol());
    let ok_fft = snarl.insert_node(
        pos2(100.0, 200.0),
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
        OutPinId { node: b, output: 0 },
        InPinId {
            node: downstream,
            input: 0,
        },
    );
    snarl.connect(
        OutPinId {
            node: self_loop,
            output: 0,
        },
        InPinId {
            node: self_loop,
            input: 0,
        },
    );
    snarl.connect(
        OutPinId {
            node: src,
            output: 0,
        },
        InPinId {
            node: ok_fft,
            input: 0,
        },
    );

    let res = eval_empty(&snarl);
    for id in [a, b, downstream, self_loop] {
        let err = res
            .errors
            .get(&id)
            .unwrap_or_else(|| panic!("expected cycle error on node #{}", id.0));
        assert!(
            err.contains("Cycle or blocked by cyclic input"),
            "got: {err}"
        );
        assert!(!res.outputs.contains_key(&id));
    }
    assert!(!res.errors.contains_key(&src));
    assert!(!res.errors.contains_key(&ok_fft));
    assert!(matches!(res.outputs.get(&ok_fft), Some(NodeOutput::D1(_))));
}

#[test]
fn missing_inputs_and_invalid_wires_surface_per_node_errors() {
    let mut snarl = Snarl::new();
    let missing_1d = snarl.insert_node(
        pos2(0.0, 0.0),
        NmrNode::Fft1D {
            half_first_point: true,
        },
    );
    let missing_2d = snarl.insert_node(pos2(0.0, 50.0), NmrNode::default_fft_2d());
    let missing_ds = snarl.insert_node(
        pos2(0.0, 100.0),
        NmrNode::LoadedDataset1D {
            dataset_key: "missing.jdx".into(),
        },
    );
    let bad_src = snarl.insert_node(
        pos2(0.0, 150.0),
        NmrNode::Synthetic2DCosy {
            rows: 0,
            cols: 16,
            noise_sigma: 0.0,
            seed: 1,
            quadrature_mode: None,
        },
    );
    let valid_2d = snarl.insert_node(
        pos2(0.0, 200.0),
        NmrNode::Synthetic2DCosy {
            rows: 16,
            cols: 16,
            noise_sigma: 0.0,
            seed: 1,
            quadrature_mode: None,
        },
    );
    let wrong_kind = snarl.insert_node(
        pos2(100.0, 200.0),
        NmrNode::Fft1D {
            half_first_point: true,
        },
    );
    snarl.connect(
        OutPinId {
            node: valid_2d,
            output: 0,
        },
        InPinId {
            node: wrong_kind,
            input: 0,
        },
    );

    let res = eval_empty(&snarl);
    assert!(res.errors[&missing_1d].contains("Missing required input 'Signal'"));
    assert!(res.errors[&missing_2d].contains("Missing required input '2D Matrix'"));
    assert!(res.errors[&missing_ds].contains("'missing.jdx' not loaded"));
    assert!(res.errors[&bad_src].contains("Invalid parameters: 2D size is 0x16"));
    assert!(res.errors[&wrong_kind].contains("type mismatch"));
    assert!(res.outputs.contains_key(&valid_2d));
}

#[test]
fn register_loaded_dataset_disambiguates_keys_and_evaluates_in_graph() {
    let mut datasets_1d = BTreeMap::new();
    let mut datasets_2d = BTreeMap::new();

    let sig_a = Signal1D::new(
        vec![Complex64::new(1.0, 0.0), Complex64::new(2.0, 0.0)],
        Domain::Frequency,
        AcquisitionParams::default(),
    );
    let sig_b = Signal1D::new(
        vec![Complex64::new(9.0, 0.0), Complex64::new(8.0, 0.0)],
        Domain::Frequency,
        AcquisitionParams::default(),
    );
    let mat_2d = Signal2D::new(
        2,
        2,
        vec![Complex64::new(3.0, 0.0); 4],
        Domain::Frequency,
        Domain::Frequency,
        AcquisitionParams::default(),
    );

    let (is_2d_a, key_a) = register_loaded_dataset(
        "sample.csv".into(),
        LoadedDataset::D1(sig_a),
        &mut datasets_1d,
        &mut datasets_2d,
    );
    let (is_2d_b, key_b) = register_loaded_dataset(
        "sample.csv".into(),
        LoadedDataset::D1(sig_b),
        &mut datasets_1d,
        &mut datasets_2d,
    );
    let (is_2d_c, key_c) = register_loaded_dataset(
        "sample.csv".into(),
        LoadedDataset::D2(mat_2d),
        &mut datasets_1d,
        &mut datasets_2d,
    );

    assert!(!is_2d_a && key_a == "sample.csv");
    assert!(!is_2d_b && key_b == "sample.csv (2)");
    assert!(is_2d_c && key_c == "sample.csv (3)");
    assert_eq!(datasets_1d["sample.csv"].data[0].re, 1.0);
    assert_eq!(datasets_1d["sample.csv (2)"].data[0].re, 9.0);
    assert_eq!(datasets_2d["sample.csv (3)"].rows, 2);

    let mut snarl = Snarl::new();
    let n1 = snarl.insert_node(
        pos2(0.0, 0.0),
        NmrNode::LoadedDataset1D { dataset_key: key_b },
    );
    let n2 = snarl.insert_node(
        pos2(0.0, 100.0),
        NmrNode::LoadedDataset2D { dataset_key: key_c },
    );
    let res = evaluate_graph(&snarl, &datasets_1d, &datasets_2d);
    assert!(res.errors.is_empty(), "{:?}", res.errors);
    assert!(matches!(res.outputs.get(&n1), Some(NodeOutput::D1(s)) if s.data[0].re == 9.0));
    assert!(matches!(res.outputs.get(&n2), Some(NodeOutput::D2(m)) if m.rows == 2 && m.cols == 2));
}

#[test]
fn vendor_bundle_loading_extracts_bruker_and_leaves_unrelated_files() {
    let acqus = "\
##TITLE= Test Bruker
##$BYTORDA= 0
##$DTYPA= 0
##$TD= 8
##$BF1= 500.0
##$SFO1= 500.0025
##$O1= 2500.0
##$SW_h= 6000.0
##$GRPDLY= 0.0
##$NS= 1
##$NUC1= <1H>
##END=
";
    let mut fid = Vec::new();
    for i in 1i32..=4 {
        fid.extend_from_slice(&(i * 100).to_le_bytes());
        fid.extend_from_slice(&(-i * 50).to_le_bytes());
    }

    let mut files = vec![
        ("ACQUS".to_string(), acqus.as_bytes().to_vec()),
        ("FID".to_string(), fid),
        ("notes.csv".to_string(), b"ppm,real\n1,2\n".to_vec()),
    ];

    let tree = take_vendor_bundle(Path::new("bruker_exp"), &mut files)
        .expect("should recognize Bruker acquisition bundle");
    assert_eq!(tree.root_name, "bruker_exp");
    assert!(tree.contains("acqus"));
    assert!(tree.contains("fid"));
    assert_eq!(files.len(), 1);
    assert_eq!(files[0].0, "notes.csv");

    let loaded = load_from_virtual_tree(&tree)
        .expect("virtual tree should parse as Bruker 1D FID")
        .into_1d()
        .expect("expected 1D dataset");
    assert_eq!(loaded.len(), 4);
    assert_eq!(loaded.domain, Domain::Time);
}

#[test]
fn vendor_bundle_rejects_ambiguous_multi_vendor_drop() {
    let mut files = vec![
        ("acqus".to_string(), Vec::new()),
        ("procpar".to_string(), Vec::new()),
        ("fid".to_string(), Vec::new()),
    ];
    assert!(
        take_vendor_bundle(Path::new("mixed"), &mut files).is_none(),
        "ambiguous Bruker + Varian drop must not be merged into one bundle"
    );
    assert_eq!(files.len(), 3, "files must remain untouched on ambiguity");
}

#[test]
fn vendor_bundle_captures_bruker_pseudo2d_and_nus_sidecar_lists() {
    let mut files = vec![
        ("acqus".to_string(), b"##$TD= 8\n".to_vec()),
        ("ser".to_string(), vec![0u8; 32]),
        ("vdlist".to_string(), b"0.01\n0.1\n1.0\n".to_vec()),
        ("vclist".to_string(), b"1\n2\n4\n".to_vec()),
        ("difflist".to_string(), b"2.0\n10.0\n40.0\n".to_vec()),
        ("nuslist".to_string(), b"0\n2\n5\n".to_vec()),
        ("unrelated.csv".to_string(), b"ppm,real\n1,2\n".to_vec()),
    ];
    let tree = take_vendor_bundle(Path::new("bruker_dosy"), &mut files)
        .expect("should group Bruker ser with pseudo-2D/NUS sidecars");
    for name in ["acqus", "ser", "vdlist", "vclist", "difflist", "nuslist"] {
        assert!(tree.contains(name), "missing sidecar '{name}'");
    }
    assert_eq!(files.len(), 1);
    assert_eq!(files[0].0, "unrelated.csv");
}

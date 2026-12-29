use egui::{Rect, pos2, vec2};
use egui_snarl::{InPinId, NodeId, OutPinId, Snarl};
use nmr_core::ReportFormat;
use nmr_dsp::plane::{Axis, Polarity, Projection};
use nmr_io::export::export_csv;
use nmr_read_gui::NmrReadApp;
use nmr_read_gui::analysis::{Action, Analysis, Page, explorer::Explorer};
use nmr_read_gui::app::viewer::{
    connect_pins, disconnect_pins, drop_input_wires, drop_output_wires, fit_transform_for_snarl,
    remove_node,
};
use nmr_read_gui::engine::evaluate_graph;
use nmr_read_gui::nodes::{NmrNode, NodeOutput, WorkflowPreset};
use std::collections::BTreeMap;

#[test]
fn end_to_end_1d_integration_auto_regions_undo_exports_and_workflow_roundtrip() {
    let mut app = NmrReadApp::default();
    let choices = Analysis::frequency_1d_choices(&app.snarl, &app.eval);
    assert!(!choices.is_empty());
    assert_eq!(choices[0].rank, 0, "visible 1D plot should rank first");

    let selected_id = app
        .analysis_mut()
        .resolve_1d_selection(&choices)
        .expect("default 1D selection should resolve");
    let signal = match app.eval.outputs.get(&NodeId(selected_id)) {
        Some(NodeOutput::D1(s) | NodeOutput::Plot1D { signal: s, .. }) => s.as_ref().clone(),
        other => panic!("expected 1D frequency signal, got {other:?}"),
    };

    let integ = app.analysis_mut().integrals_mut(selected_id);
    integ.trigger_auto_regions(&signal);
    let auto_count = integ.regions().len();
    assert!(auto_count >= 2, "expected multiple ethanol regions");
    assert!(integ.select_reference(0));

    let rows = integ
        .ensure_measurements(&signal)
        .expect("quantification should succeed");
    assert_eq!(rows.len(), auto_count);
    assert!((rows[0].relative.unwrap() - 1.0).abs() < 1e-6);

    let Action::Export(csv_name, csv_bytes) = integ.build_integrals_csv_export("Ethanol", &rows)
    else {
        panic!("expected integrals CSV export");
    };
    assert_eq!(csv_name, "integrals.csv");
    assert!(!csv_bytes.is_empty());

    let Action::Export(json_name, json_bytes) =
        integ.build_integrals_json_export(selected_id, "Ethanol", &signal, &rows)
    else {
        panic!("expected integrals JSON export");
    };
    assert_eq!(json_name, "integrals.json");
    let parsed: serde_json::Value = serde_json::from_slice(&json_bytes).unwrap();
    assert_eq!(parsed["measurements"].as_array().unwrap().len(), auto_count);

    // Invalid observe frequency override records notice and blocks spectrum CSV export.
    integ.set_observe_frequency_override(Some(-50.0));
    assert!(integ.export_spectrum_csv(&signal).is_none());
    assert!(!integ.notice().is_empty());
    integ.set_observe_frequency_override(None);
    assert!(integ.export_spectrum_csv(&signal).is_some());

    // Clear and undo restore regions and reference.
    integ.clear_regions();
    assert!(integ.regions().is_empty());
    assert!(integ.undo_list_edit());
    assert_eq!(integ.regions().len(), auto_count);
    assert_eq!(integ.opts.reference, Some((0, 1.0)));

    // Workflow JSON round-trip preserves analysis state with zero schema changes.
    let (wf_name, wf_bytes) = app.prepare_workflow_export().expect("workflow export");
    assert_eq!(wf_name, "workflow.nmrflow.json");
    let mut restored = NmrReadApp::default();
    restored.preset(WorkflowPreset::Cosy2D);
    assert!(restored.apply_workflow_bytes(&wf_name, &wf_bytes));
    restored.refresh_graph_headless();
    assert!(restored.eval.errors.is_empty());
    let restored_integ = restored
        .analysis()
        .integrals(selected_id)
        .expect("restored integrals state");
    assert_eq!(restored_integ.regions().len(), auto_count);
    assert_eq!(restored_integ.opts.reference, Some((0, 1.0)));
}

#[test]
fn end_to_end_2d_exploration_config_cursor_trace_extraction_and_exports() {
    let mut app = NmrReadApp::default();
    app.preset(WorkflowPreset::Cosy2D);
    app.refresh_graph_headless();
    app.analysis_mut().page = Page::Explorer;

    let choices = Analysis::frequency_2d_choices(&app.snarl, &app.eval);
    assert!(!choices.is_empty());
    let plane_id = app
        .analysis_mut()
        .resolve_2d_selection(&choices)
        .expect("default 2D plane should resolve");
    let matrix = match app.eval.outputs.get(&NodeId(plane_id)) {
        Some(NodeOutput::D2(m) | NodeOutput::Plot2D { matrix: m, .. }) => m.as_ref().clone(),
        other => panic!("expected 2D frequency plane, got {other:?}"),
    };
    let a1 = matrix
        .meta
        .indirect_axis
        .as_ref()
        .expect("COSY has F1 axis");
    let a2 = &matrix.meta.axis;

    let (extract_action, csv_name, json_name, trace_csv_name, pipe_name) = {
        let expl = app.analysis_mut().explorer_mut(plane_id);
        let mut cfg = expl.config();
        cfg.polarity = Polarity::Magnitude;
        cfg.exclude_diagonal_ppm = 0.25;
        expl.apply_plane_config(&matrix, cfg);
        assert_eq!(expl.config().exclude_diagonal_ppm, 0.25);

        let report = expl.ensure_report(&matrix).expect("2D peak picking");
        let cursor = expl.resolved_cursor(&matrix, &report);
        assert!(cursor.0 < matrix.rows && cursor.1 < matrix.cols);
        expl.select_cursor(cursor);

        let slice_ppm = a1.index_to_ppm(cursor.0, matrix.rows);
        let slice = expl
            .ensure_trace(&matrix, slice_ppm)
            .expect("2D slice")
            .clone();

        let Action::Export(csv_name, csv_bytes) = Explorer::build_peaks_csv_export(&report) else {
            panic!("expected peaks CSV export");
        };
        assert!(!csv_bytes.is_empty());
        let Action::Export(json_name, json_bytes) =
            expl.build_plane_json_export(plane_id, &matrix, a1, a2, &report, &[])
        else {
            panic!("expected plane JSON export");
        };
        assert!(!json_bytes.is_empty());
        let Action::Export(trace_csv_name, trace_csv_bytes) =
            Explorer::build_trace_csv_export(&slice)
        else {
            panic!("expected trace CSV export");
        };
        assert!(!trace_csv_bytes.is_empty());
        let Action::Export(pipe_name, pipe_bytes) = Explorer::build_trace_nmrpipe_export(&slice)
        else {
            panic!("expected trace NMRPipe export");
        };
        assert!(pipe_bytes.len() > 2048);

        assert!(expl.set_trace_controls(Axis::F2, Some(Projection::MaxMagnitude)));
        let action = expl.extract_action(plane_id, slice_ppm);
        (action, csv_name, json_name, trace_csv_name, pipe_name)
    };
    assert_eq!(csv_name, "peaks-2d.csv");
    assert_eq!(json_name, "plane.json");
    assert_eq!(trace_csv_name, "trace.csv");
    assert_eq!(pipe_name, "trace.ft1");

    // Dispatch Action::Extract through NmrReadApp and verify linked Trace2D node evaluates cleanly.
    let outcome = app.handle_analysis_action(extract_action);
    assert!(outcome.request_repaint);
    assert_eq!(app.analysis().page, Page::Integrals);
    assert!(app.dirty);

    app.refresh_graph_headless();
    assert!(app.eval.errors.is_empty(), "{:?}", app.eval.errors);
    let trace_id = app.analysis().spectrum.expect("extracted trace selected");
    assert!(matches!(
        app.snarl.get_node(NodeId(trace_id)),
        Some(NmrNode::Trace2D {
            axis: Axis::F2,
            projection: Some(Projection::MaxMagnitude),
            ..
        })
    ));
}

#[test]
fn export_error_messages_cover_empty_1d_2d_and_peak_graphs() {
    let mut app = NmrReadApp::default();
    app.analysis_mut().page = Page::Workflow;
    app.snarl = Snarl::new();
    app.refresh_graph_headless();

    assert!(
        app.prepare_active_1d_export("spectrum.csv", |s| export_csv(s).into_bytes())
            .is_none()
    );
    assert_eq!(
        app.status_msg,
        "Nothing to export: no visible 1D spectrum (connect a signal to a visible 1D Spectrum Plot node)"
    );

    assert!(app.prepare_active_1d_svg_export().is_none());
    assert_eq!(app.status_msg, "Error: No visible 1D spectrum to export.");

    assert!(
        app.prepare_active_1d_report_export(ReportFormat::Html)
            .is_none()
    );
    assert_eq!(app.status_msg, "Error: No visible 1D spectrum to report.");

    assert!(app.prepare_peaks_csv_export().is_none());
    assert_eq!(
        app.status_msg,
        "Nothing to export: no peak picking output in the graph"
    );

    app.analysis_mut().page = Page::Explorer;
    assert!(app.prepare_active_2d_svg_export().is_none());
    assert_eq!(
        app.status_msg,
        "Nothing to export: no visible 2D frequency plane"
    );
}

#[test]
fn graph_wiring_flows_enforce_validation_replacement_and_dirty_state() {
    let mut snarl = Snarl::new();
    let src_a = snarl.insert_node(pos2(0.0, 0.0), NmrNode::default_synthetic_ethanol());
    let src_b = snarl.insert_node(pos2(0.0, 200.0), NmrNode::default_synthetic_ethanol());
    let src_2d = snarl.insert_node(
        pos2(0.0, 400.0),
        NmrNode::Synthetic2DCosy {
            rows: 16,
            cols: 16,
            noise_sigma: 0.0,
            seed: 1,
            quadrature_mode: None,
        },
    );
    let fft = snarl.insert_node(
        pos2(300.0, 0.0),
        NmrNode::Fft1D {
            half_first_point: true,
        },
    );
    let plot = snarl.insert_node(
        pos2(600.0, 0.0),
        NmrNode::SpectrumPlot1D {
            label: "Wired 1D".into(),
            visible: true,
            show_real: true,
            show_imag: false,
            show_magnitude: false,
            show_baseline: false,
        },
    );

    let mut status = String::new();
    // Self-loop and mismatched pin kinds fail with clear status messages.
    assert!(!connect_pins(
        &mut snarl,
        OutPinId {
            node: fft,
            output: 0,
        },
        InPinId {
            node: fft,
            input: 0,
        },
        &mut status,
    ));
    assert!(status.contains("Cannot connect a node to itself"));

    assert!(!connect_pins(
        &mut snarl,
        OutPinId {
            node: src_2d,
            output: 0,
        },
        InPinId {
            node: fft,
            input: 0,
        },
        &mut status,
    ));
    assert!(status.contains("pin kinds differ"));

    // Wire src_a -> fft -> plot, then replace src_a with src_b on fft's input.
    assert!(connect_pins(
        &mut snarl,
        OutPinId {
            node: src_a,
            output: 0,
        },
        InPinId {
            node: fft,
            input: 0,
        },
        &mut status,
    ));
    assert!(connect_pins(
        &mut snarl,
        OutPinId {
            node: src_b,
            output: 0,
        },
        InPinId {
            node: fft,
            input: 0,
        },
        &mut status,
    ));
    assert!(connect_pins(
        &mut snarl,
        OutPinId {
            node: fft,
            output: 0,
        },
        InPinId {
            node: plot,
            input: 0,
        },
        &mut status,
    ));

    let eval = evaluate_graph(&snarl, &BTreeMap::new(), &BTreeMap::new());
    assert!(eval.errors.is_empty(), "{:?}", eval.errors);
    assert!(matches!(
        eval.outputs.get(&plot),
        Some(NodeOutput::Plot1D { .. })
    ));

    let fit = fit_transform_for_snarl(
        &snarl,
        Rect::from_min_size(pos2(0.0, 0.0), vec2(1280.0, 720.0)),
    )
    .expect("populated graph should compute fit transform");
    assert!((0.2..=1.1).contains(&fit.scaling));

    let mut dirty = false;
    disconnect_pins(
        &mut snarl,
        OutPinId {
            node: fft,
            output: 0,
        },
        InPinId {
            node: plot,
            input: 0,
        },
        &mut dirty,
    );
    assert!(dirty);

    dirty = false;
    drop_input_wires(
        &mut snarl,
        InPinId {
            node: fft,
            input: 0,
        },
        &mut dirty,
    );
    assert!(dirty);

    dirty = false;
    drop_output_wires(
        &mut snarl,
        OutPinId {
            node: src_b,
            output: 0,
        },
        &mut dirty,
    );
    assert!(dirty);

    dirty = false;
    remove_node(&mut snarl, src_2d, &mut dirty);
    assert!(dirty);
    assert!(snarl.get_node(src_2d).is_none());
}

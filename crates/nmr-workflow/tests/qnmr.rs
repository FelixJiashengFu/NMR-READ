//! Verify the same synthetic method used by the GUI, including JSON round trips.
use nmr_workflow::{
    AnalysisSettings, IntegralSettings, WorkflowDocument, WorkflowPreset, build_preset_graph,
    evaluate_document, evaluate_saved_qnmr,
};

#[test]
fn synthetic_mixture_matches_preparation_and_recomputes_after_edit() {
    let g = build_preset_graph(WorkflowPreset::QnmrMixture);
    let settings = AnalysisSettings::integration_preset(&g, IntegralSettings::qnmr_mixture());
    let doc = WorkflowDocument::from_graph(g, settings);
    let json = doc.to_json_pretty().unwrap();
    let packaged = include_str!("../../../docs/examples/qnmr.nmrflow.json");
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(packaged).unwrap(),
        serde_json::to_value(&doc).unwrap()
    );
    assert!(!json.contains("per_region_purity_percent"));
    let mut restored = WorkflowDocument::from_json_str(&json).unwrap();
    let eval = evaluate_document(&restored, &Default::default(), &Default::default());
    let node = restored.analysis.spectrum.unwrap();
    let report = evaluate_saved_qnmr(&eval, &restored.analysis)
        .remove(&node)
        .unwrap()
        .unwrap();
    let p = report.purity_percent.unwrap();
    let c = report.concentration_mm.unwrap();
    eprintln!("qNMR mixture: purity={p:.6}% concentration={c:.6} mM");
    assert!((p - 98.0).abs() < 0.12);
    assert!((c - 140.0).abs() < 0.2);
    assert!(report.budget.unwrap().region_rsd_percent.unwrap() < 0.15);
    let s = restored.analysis.areas.get_mut(&node).unwrap();
    s.regions.reverse();
    s.qnmr.as_mut().unwrap().sample_mass_mg = Some(30.0);
    let edited = evaluate_saved_qnmr(&eval, &restored.analysis)
        .remove(&node)
        .unwrap()
        .unwrap();
    assert_eq!(edited.purity_percent.unwrap(), p * 0.5);
    assert_eq!(edited.concentration_mm.unwrap(), c);
    restored
        .analysis
        .areas
        .get_mut(&node)
        .unwrap()
        .regions
        .pop();
    let err = evaluate_saved_qnmr(&eval, &restored.analysis)
        .remove(&node)
        .unwrap()
        .unwrap_err();
    assert!(err.contains("Missing qNMR region"));
}

#[test]
fn legacy_workflow_has_no_implicit_assay() {
    let settings: IntegralSettings =
        serde_json::from_str(r#"{"regions":[],"padding":0.05}"#).unwrap();
    assert!(settings.qnmr.is_none());
    assert!(!serde_json::to_string(&settings).unwrap().contains("qnmr"));
}

use crate::engine::EvalResults;
use crate::graph::{NodeId, WorkflowGraph};
use crate::nodes::{IntensityScale, NmrNode, NodeOutput, Plot2DMode};
use nmr_core::Domain;
use nmr_dsp::measure::{MeasureOptions, Measurement, Region, quantify};
use nmr_dsp::plane::{self, Axis, PlaneConfig, PlaneReport, Projection};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Active workspace page saved in `.nmrflow.json`.
#[derive(Default, Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum AnalysisPage {
    #[default]
    Workflow,
    Integrals,
    Explorer,
    Dynamics,
}

/// Serializable 1D integral region and quantification settings saved per node.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct IntegralSettings {
    pub regions: Vec<Region>,
    pub opts: MeasureOptions,
    pub padding: f64,
    /// Optional per-spectrum method. Never serialize calculated qNMR results.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub qnmr: Option<nmr_core::QnmrMethod>,
}

impl Default for IntegralSettings {
    fn default() -> Self {
        Self {
            regions: Vec::new(),
            opts: MeasureOptions::default(),
            padding: 0.04,
            qnmr: None,
        }
    }
}

impl IntegralSettings {
    /// Synthetic target: 0.100 mmol standard, 0.098 mmol analyte in 0.700 mL.
    pub fn qnmr_mixture() -> Self {
        use nmr_core::{QnmrMethod, QnmrSignal};
        let signal = |name: &str, protons: f64| QnmrSignal {
            region: name.into(),
            protons,
        };
        Self {
            regions: [("S", 6.25), ("A1", 3.75), ("A2", 1.25)]
                .into_iter()
                .map(|(label, center)| Region {
                    label: label.into(),
                    from_ppm: center + 0.15,
                    to_ppm: center - 0.15,
                })
                .collect(),
            opts: MeasureOptions {
                local_baseline: false,
                reference: Some((0, 2.0)),
                ..Default::default()
            },
            qnmr: Some(QnmrMethod {
                standard: signal("S", 2.0),
                standard_name: "Standard".into(),
                standard_mw_g_mol: 100.0,
                standard_mass_mg: 10.0,
                standard_purity_fraction: 1.0,
                standard_mass_rel: 0.002,
                standard_purity_rel: 0.001,
                analyte_name: "Analyte".into(),
                analyte_mw_g_mol: 150.0,
                sample_mass_mg: Some(15.0),
                volume_ml: Some(0.7),
                analyte_regions: vec![signal("A1", 2.0), signal("A2", 3.0)],
                noise_ppm: Some([9.5, 8.5]),
                solvent: None,
                options: Default::default(),
            }),
            ..Default::default()
        }
    }

    pub fn ethanol() -> Self {
        Self {
            regions: [("CH3", 1.25, 1.11), ("CH2", 3.73, 3.57), ("OH", 4.92, 4.72)]
                .into_iter()
                .map(|(name, a, b)| Region {
                    label: name.into(),
                    from_ppm: a,
                    to_ppm: b,
                })
                .collect(),
            opts: MeasureOptions {
                reference: Some((0, 3.0)),
                ..Default::default()
            },
            ..Default::default()
        }
    }
}

/// Serializable overlay plane configuration saved inside [`ExplorerSettings`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct OverlayLayer {
    pub node_id: usize,
    pub enabled: bool,
    pub floor: f64,
    pub opacity: f64,
}

impl Default for OverlayLayer {
    fn default() -> Self {
        Self {
            node_id: 0,
            enabled: true,
            floor: 2.0,
            opacity: 0.7,
        }
    }
}

/// Serializable 2D explorer peak-picking and slice settings saved per node.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ExplorerSettings {
    pub cfg: PlaneConfig,
    pub cursor: Option<(usize, usize)>,
    pub output: Axis,
    pub mode: Option<Projection>,
    pub floor: f64,
    pub ceil: f64,
    pub scale: IntensityScale,
    pub markers: bool,
    pub overlays: Vec<OverlayLayer>,
    pub view_mode: Plot2DMode,
    pub contour_levels: usize,
    pub contour_factor: f64,
    pub contour_floor_pct: f64,
    pub show_projections: bool,
}

impl Default for ExplorerSettings {
    fn default() -> Self {
        Self {
            cfg: PlaneConfig::default(),
            cursor: None,
            output: Axis::F2,
            mode: None,
            floor: 2.0,
            ceil: 100.0,
            scale: IntensityScale::Linear,
            markers: true,
            overlays: Vec::new(),
            view_mode: Plot2DMode::Heatmap,
            contour_levels: 12,
            contour_factor: 1.4,
            contour_floor_pct: 5.0,
            show_projections: true,
        }
    }
}

/// Serializable Studio analysis configuration persisted under `"analysis"` in `.nmrflow.json`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AnalysisSettings {
    pub page: AnalysisPage,
    pub spectrum: Option<usize>,
    pub compare_spectra: Vec<usize>,
    pub plane: Option<usize>,
    pub areas: BTreeMap<usize, IntegralSettings>,
    pub maps: BTreeMap<usize, ExplorerSettings>,
}

impl AnalysisSettings {
    pub fn ethanol(graph: &WorkflowGraph) -> Self {
        Self::integration_preset(graph, IntegralSettings::ethanol())
    }

    pub fn integration_preset(graph: &WorkflowGraph, settings: IntegralSettings) -> Self {
        let plot_id = graph
            .node_ids()
            .find(|(_, n)| matches!(n, NmrNode::SpectrumPlot1D { .. }))
            .expect("Integration presets include a 1D plot")
            .0
            .0;
        let mut s = Self {
            page: AnalysisPage::Integrals,
            spectrum: Some(plot_id),
            ..Self::default()
        };
        s.areas.insert(plot_id, settings);
        s
    }
}

/// Evaluate all saved 1D integral configurations that have at least one region.
pub fn evaluate_saved_integrals(
    eval: &EvalResults,
    analysis: &AnalysisSettings,
) -> BTreeMap<usize, Result<Vec<Measurement>, String>> {
    let mut out = BTreeMap::new();
    for (&node_id, settings) in &analysis.areas {
        if settings.regions.is_empty() {
            continue;
        }
        let res = match eval.outputs.get(&NodeId(node_id)) {
            Some(NodeOutput::D1(s) | NodeOutput::Plot1D { signal: s, .. }) => {
                quantify(s, &settings.regions, &settings.opts)
            }
            Some(_) => Err(format!(
                "Node #{node_id} did not produce a 1D spectrum for saved integral regions."
            )),
            None => Err(format!(
                "Node #{node_id} has no evaluated output for saved integral regions."
            )),
        };
        out.insert(node_id, res);
    }
    out
}

/// Re-evaluate enabled internal-standard methods for each bound sample.
pub fn evaluate_saved_qnmr(
    eval: &EvalResults,
    analysis: &AnalysisSettings,
) -> BTreeMap<usize, Result<nmr_core::QnmrResult, String>> {
    let mut results = BTreeMap::new();
    for (&id, settings) in &analysis.areas {
        let Some(method) = &settings.qnmr else {
            continue;
        };
        let result = match eval.outputs.get(&NodeId(id)) {
            Some(NodeOutput::D1(sig) | NodeOutput::Plot1D { signal: sig, .. }) => {
                nmr_dsp::qnmr::evaluate_qnmr(
                    sig,
                    &settings.regions,
                    settings.opts.local_baseline,
                    method,
                )
            }
            _ => Err(format!("Node #{id} has no 1D spectrum for qNMR.")),
        };
        results.insert(id, result);
    }
    results
}

/// Evaluate all saved 2D explorer peak-picking configurations.
pub fn evaluate_saved_explorers(
    eval: &EvalResults,
    analysis: &AnalysisSettings,
) -> BTreeMap<usize, Result<PlaneReport, String>> {
    let mut out = BTreeMap::new();
    for (&node_id, settings) in &analysis.maps {
        let res = match eval.outputs.get(&NodeId(node_id)) {
            Some(NodeOutput::D2(m) | NodeOutput::Plot2D { matrix: m, .. }) => {
                if m.f1_domain == Domain::Frequency && m.f2_domain == Domain::Frequency {
                    plane::pick_peaks_2d(m, &settings.cfg).map_err(str::to_owned)
                } else {
                    Err(format!(
                        "Node #{node_id} 2D plane is not in the frequency domain on both axes."
                    ))
                }
            }
            Some(_) => Err(format!(
                "Node #{node_id} did not produce a 2D plane for saved explorer settings."
            )),
            None => Err(format!(
                "Node #{node_id} has no evaluated output for saved explorer settings."
            )),
        };
        out.insert(node_id, res);
    }
    out
}

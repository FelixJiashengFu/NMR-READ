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
}

impl Default for IntegralSettings {
    fn default() -> Self {
        Self {
            regions: Vec::new(),
            opts: MeasureOptions::default(),
            padding: 0.04,
        }
    }
}

impl IntegralSettings {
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
        let plot_id = graph
            .node_ids()
            .find(|(_, n)| matches!(n, NmrNode::SpectrumPlot1D { .. }))
            .expect("Ethanol integration includes a 1D plot")
            .0
            .0;
        let mut s = Self {
            page: AnalysisPage::Integrals,
            spectrum: Some(plot_id),
            ..Self::default()
        };
        s.areas.insert(plot_id, IntegralSettings::ethanol());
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

//! Interactive measurement tools. Keep the settings in workflow JSON and
//! rebuild reports from the current graph output after each evaluation.
mod explorer;
mod integrals;

use crate::{
    engine::EvalResults,
    nodes::{NmrNode, NodeOutput},
};
use egui::{Color32, Ui};
use egui_plot::{HoverPosition, Line, Plot, PlotPoint, PlotPoints};
use egui_snarl::{NodeId, Snarl};
use nmr_core::Domain;
use nmr_dsp::plane::{Axis, Projection};
use nmr_workflow::AnalysisSettings;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};

pub use nmr_workflow::AnalysisPage as Page;

const CYAN: Color32 = Color32::from_rgb(91, 203, 247);
const GOLD: Color32 = Color32::from_rgb(255, 193, 97);
const MINT: Color32 = Color32::from_rgb(105, 221, 186);

#[derive(Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Analysis {
    pub page: Page,
    pub spectrum: Option<usize>,
    pub plane: Option<usize>,
    areas: BTreeMap<usize, integrals::Integrals>,
    maps: BTreeMap<usize, explorer::Explorer>,
}

pub enum Action {
    Export(&'static str, Vec<u8>),
    Extract {
        plane: usize,
        axis: Axis,
        fixed_ppm: f64,
        projection: Option<Projection>,
    },
}

impl Analysis {
    pub fn from_settings(settings: AnalysisSettings) -> Self {
        Self {
            page: settings.page,
            spectrum: settings.spectrum,
            plane: settings.plane,
            areas: settings
                .areas
                .into_iter()
                .map(|(id, s)| (id, integrals::Integrals::from_settings(s)))
                .collect(),
            maps: settings
                .maps
                .into_iter()
                .map(|(id, s)| (id, explorer::Explorer::from_settings(s)))
                .collect(),
        }
    }

    pub fn to_settings(&self) -> AnalysisSettings {
        AnalysisSettings {
            page: self.page,
            spectrum: self.spectrum,
            plane: self.plane,
            areas: self
                .areas
                .iter()
                .map(|(&id, s)| (id, s.to_settings()))
                .collect(),
            maps: self
                .maps
                .iter()
                .map(|(&id, s)| (id, s.to_settings()))
                .collect(),
        }
    }

    pub fn selected_mhz(&self) -> Option<f64> {
        self.areas.get(&self.spectrum?)?.opts.sf_mhz
    }

    pub fn navigation(&mut self, ui: &mut Ui) {
        ui.selectable_value(&mut self.page, Page::Workflow, "Workflow");
        ui.selectable_value(&mut self.page, Page::Integrals, "1D Integrals");
        ui.selectable_value(&mut self.page, Page::Explorer, "2D Explorer");
    }

    pub fn ethanol(graph: &Snarl<NmrNode>) -> Self {
        let plot_id = graph
            .node_ids()
            .find(|(_, n)| matches!(n, NmrNode::SpectrumPlot1D { .. }))
            .expect("Ethanol integration includes a 1D plot")
            .0
            .0;
        let mut s = Self {
            page: Page::Integrals,
            spectrum: Some(plot_id),
            ..Self::default()
        };
        s.areas.insert(plot_id, integrals::Integrals::ethanol());
        s
    }

    pub fn invalidate(&mut self, graph: &Snarl<NmrNode>) {
        self.areas.retain(|id, state| {
            state.invalidate();
            graph.get_node(NodeId(*id)).is_some()
        });
        self.maps.retain(|id, state| {
            state.invalidate();
            graph.get_node(NodeId(*id)).is_some()
        });
        for id in [&mut self.spectrum, &mut self.plane] {
            if id.is_some_and(|i| graph.get_node(NodeId(i)).is_none()) {
                *id = None;
            }
        }
    }

    pub fn invalidate_changed(&mut self, graph: &Snarl<NmrNode>, changed: &HashSet<NodeId>) {
        self.areas.retain(|id, state| {
            let node_id = NodeId(*id);
            if changed.contains(&node_id) {
                state.invalidate();
            }
            graph.get_node(node_id).is_some()
        });
        self.maps.retain(|id, state| {
            let node_id = NodeId(*id);
            if changed.contains(&node_id) {
                state.invalidate();
            }
            graph.get_node(node_id).is_some()
        });
        for id in [&mut self.spectrum, &mut self.plane] {
            if id.is_some_and(|i| graph.get_node(NodeId(i)).is_none()) {
                *id = None;
            }
        }
    }

    pub fn show(
        &mut self,
        ui: &mut Ui,
        graph: &Snarl<NmrNode>,
        eval: &EvalResults,
    ) -> Option<Action> {
        let two = self.page == Page::Explorer;
        let selected = if two {
            &mut self.plane
        } else {
            &mut self.spectrum
        };
        let mut choices = vec![];
        for (id, output) in &eval.outputs {
            let (rank, label) = match (two, output) {
                (
                    false,
                    NodeOutput::Plot1D {
                        label,
                        visible,
                        signal,
                        ..
                    },
                ) if signal.domain == Domain::Frequency => (u8::from(!visible), label.as_str()),
                (
                    true,
                    NodeOutput::Plot2D {
                        label,
                        visible,
                        matrix,
                        ..
                    },
                ) if matrix.f1_domain == Domain::Frequency
                    && matrix.f2_domain == Domain::Frequency =>
                {
                    (u8::from(!visible), label.as_str())
                }
                (false, NodeOutput::D1(s)) if s.domain == Domain::Frequency => {
                    (2, s.meta.title.as_str())
                }
                (true, NodeOutput::D2(s))
                    if s.f1_domain == Domain::Frequency && s.f2_domain == Domain::Frequency =>
                {
                    (2, s.meta.title.as_str())
                }
                _ => continue,
            };
            if let Some(node) = graph.get_node(*id) {
                let name = match node {
                    NmrNode::LoadedDataset1D { dataset_key }
                    | NmrNode::LoadedDataset2D { dataset_key } => dataset_key.clone(),
                    _ if rank == 2 => format!("{} / {label}", node.title()),
                    _ => label.to_owned(),
                };
                choices.push((rank, id.0, format!("#{}   {name}", id.0)));
            }
        }
        choices.sort_unstable();
        if choices.is_empty() {
            ui.add_space(18.);
            ui.heading(if two {
                "No frequency plane"
            } else {
                "No frequency spectrum"
            });
            ui.label(if two {
                "Open a processed 2D spectrum, transform both axes with 2D FFT, or choose Presets > 2D COSY."
            } else {
                "Open a spectrum, transform your FID with 1D FFT, or choose Presets > Ethanol integration."
            });
            if ui.button("Back to workflow").clicked() {
                self.page = Page::Workflow;
            }
            return None;
        }
        if selected.is_none() {
            *selected = Some(choices[0].1);
        }
        ui.add_space(4.);
        ui.horizontal_wrapped(|ui| {
            ui.heading(if two { "2D Explorer" } else { "1D Integrals" });
            ui.separator();
            let label = choices
                .iter()
                .find(|c| Some(c.1) == *selected)
                .map_or("Select a spectrum", |c| c.2.as_str());
            egui::ComboBox::from_id_salt(("analysis_source", two))
                .width(278.0)
                .selected_text(label)
                .show_ui(ui, |ui| {
                    for (_, id, name) in &choices {
                        ui.selectable_value(selected, Some(*id), name);
                    }
                });
            if let Some(id) = *selected {
                match eval.outputs.get(&NodeId(id)) {
                    Some(NodeOutput::D1(s) | NodeOutput::Plot1D { signal: s, .. }) => {
                        let sf = s
                            .known_sf_mhz()
                            .map_or_else(|| "MHz unconfirmed".into(), |v| format!("{v:.3} MHz"));
                        ui.weak(format!(
                            "{}   /   {} points   /   {sf}",
                            s.meta.axis.nucleus,
                            s.len()
                        ));
                    }
                    Some(NodeOutput::D2(s) | NodeOutput::Plot2D { matrix: s, .. }) => {
                        let f1 = s.meta.indirect_axis.as_ref().map_or("?", |a| &a.nucleus);
                        ui.weak(format!(
                            "F1 {f1}  ×  F2 {}   /   {} × {} points",
                            s.meta.axis.nucleus, s.rows, s.cols
                        ));
                    }
                    _ => {}
                }
            }
        });
        ui.separator();
        let id = (*selected)?;
        if !choices.iter().any(|c| c.1 == id) {
            ui.colored_label(
                GOLD,
                "Selected output unavailable. Check missing files or choose another source.",
            );
            return None;
        }
        ui.push_id(("analysis", two, id), |ui| {
            match eval.outputs.get(&NodeId(id))? {
                NodeOutput::D1(s) | NodeOutput::Plot1D { signal: s, .. } => {
                    self.areas.entry(id).or_default().show(ui, id, s)
                }
                NodeOutput::D2(s) | NodeOutput::Plot2D { matrix: s, .. } => {
                    self.maps.entry(id).or_default().show(ui, id, s)
                }
                _ => None,
            }
        })
        .inner
    }
}

pub fn observe_frequency(ui: &mut Ui, freq: &mut Option<f64>) -> bool {
    let mut enabled = freq.is_some();
    let mut changed = ui.checkbox(&mut enabled, "Set MHz").changed();
    if enabled {
        changed |= ui
            .add(
                egui::DragValue::new(freq.get_or_insert(500.0))
                    .speed(0.1)
                    .range(0.0001..=100000.)
                    .suffix(" MHz"),
            )
            .changed();
    } else {
        *freq = None;
    }
    changed
}

pub fn trace_controls(ui: &mut Ui, axis: &mut Axis, mode: &mut Option<Projection>) -> bool {
    let old = (*axis, *mode);
    ui.horizontal(|ui| {
        ui.selectable_value(axis, Axis::F2, "F2 row");
        ui.selectable_value(axis, Axis::F1, "F1 column");
    });
    let choices = [
        (None, "Slice"),
        (Some(Projection::MaxAbs), "Largest |Re|, signed"),
        (Some(Projection::MaxMagnitude), "Max magnitude"),
        (Some(Projection::Sum), "Complex sum"),
    ];
    egui::ComboBox::from_id_salt("projection")
        .selected_text(choices.iter().find(|x| x.0 == *mode).unwrap().1)
        .show_ui(ui, |ui| {
            for (v, label) in choices {
                ui.selectable_value(mode, v, label);
            }
        });
    old != (*axis, *mode)
}

fn spectrum_plot(id: impl egui::AsId, height: f32) -> Plot<'static> {
    Plot::new(id)
        .height(height)
        .x_axis_label("Chemical shift (ppm)")
        .x_axis_formatter(|m, _| format!("{:.3}", -m.value))
        .label_formatter(|p| {
            let (HoverPosition::NearDataPoint { position, .. }
            | HoverPosition::Elsewhere { position }) = p;
            Some(format!("{:.5} ppm\n{:.5}", -position.x, position.y))
        })
}

fn trace<'a>(points: &'a [PlotPoint]) -> Line<'a> {
    Line::new("Intensity", PlotPoints::Borrowed(points))
        .width(1.35)
        .color(CYAN)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trace_cache::TraceChannel;
    use nmr_core::{AcquisitionParams, Signal1D};
    use num_complex::Complex64;

    #[test]
    fn invalidate_clears_integrals_and_explorer_trace_caches() {
        let mut graph = Snarl::new();
        let id = graph.insert_node(
            egui::pos2(0.0, 0.0),
            NmrNode::SpectrumPlot1D {
                label: "Spec".into(),
                visible: true,
                show_real: true,
                show_imag: false,
                show_magnitude: false,
                show_baseline: false,
            },
        );
        let sig = Signal1D::new(
            vec![Complex64::new(3.5, 0.0); 1024],
            Domain::Frequency,
            AcquisitionParams::default(),
        );

        let mut analysis = Analysis::default();
        let mut integ = integrals::Integrals::default();
        integ.populate_cache_for_test(id.0, &sig);
        assert!(integ.has_cached_display_data());
        analysis.areas.insert(id.0, integ);

        let mut expl = explorer::Explorer::default();
        expl.populate_cache_for_test(id.0, TraceChannel::Real, &sig);
        assert!(expl.has_cached_display_data());
        analysis.maps.insert(id.0, expl);

        analysis.invalidate(&graph);
        assert!(!analysis.areas[&id.0].has_cached_display_data());
        assert!(!analysis.maps[&id.0].has_cached_display_data());
    }
}

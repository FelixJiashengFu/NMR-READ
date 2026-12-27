//! Interactive measurement tools. Keep the settings in workflow JSON and
//! rebuild reports from the current graph output after each evaluation.
mod explorer;
mod integrals;

use crate::{
    a11y,
    engine::EvalResults,
    nodes::{NmrNode, NodeOutput},
};
use egui::{Color32, Ui};
use egui_plot::{HoverPosition, Line, Plot, PlotPoint, PlotPoints};
use egui_snarl::{NodeId, Snarl};
use nmr_core::{Domain, Signal1D};
use nmr_dsp::plane::{Axis, Projection};
use nmr_workflow::AnalysisSettings;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};

pub use nmr_workflow::AnalysisPage as Page;

const CYAN: Color32 = Color32::from_rgb(91, 203, 247);
const GOLD: Color32 = Color32::from_rgb(255, 193, 97);
const MINT: Color32 = Color32::from_rgb(105, 221, 186);

const COMPARE_PALETTE: &[Color32] = &[
    Color32::from_rgb(255, 138, 101),
    Color32::from_rgb(186, 134, 252),
    Color32::from_rgb(240, 98, 146),
    Color32::from_rgb(156, 204, 101),
    Color32::from_rgb(255, 213, 79),
];

pub(super) struct CompareSpectrum<'a> {
    pub id: usize,
    pub name: String,
    pub signal: Option<&'a Signal1D>,
    pub color: Color32,
}
#[derive(Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Analysis {
    pub page: Page,
    pub spectrum: Option<usize>,
    pub compare_spectra: Vec<usize>,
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
    Inspect(usize),
}

impl Analysis {
    pub fn from_settings(settings: AnalysisSettings) -> Self {
        Self {
            page: settings.page,
            spectrum: settings.spectrum,
            compare_spectra: settings.compare_spectra,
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
            compare_spectra: self.compare_spectra.clone(),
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
        ui.selectable_value(&mut self.page, Page::Dynamics, "Dynamics");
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
            state.prune_overlays(|ov_id| graph.get_node(NodeId(ov_id)).is_some());
            graph.get_node(NodeId(*id)).is_some()
        });
        for id in [&mut self.spectrum, &mut self.plane] {
            if id.is_some_and(|i| graph.get_node(NodeId(i)).is_none()) {
                *id = None;
            }
        }
        let primary = self.spectrum;
        let mut seen = std::collections::HashSet::new();
        self.compare_spectra.retain(|id| {
            graph.get_node(NodeId(*id)).is_some() && Some(*id) != primary && seen.insert(*id)
        });
    }

    pub fn invalidate_changed(&mut self, graph: &Snarl<NmrNode>, changed: &HashSet<NodeId>) {
        let any_compare_changed = self
            .compare_spectra
            .iter()
            .any(|id| changed.contains(&NodeId(*id)));
        self.areas.retain(|id, state| {
            let node_id = NodeId(*id);
            if changed.contains(&node_id) || any_compare_changed {
                state.invalidate();
            }
            graph.get_node(node_id).is_some()
        });
        self.maps.retain(|id, state| {
            let node_id = NodeId(*id);
            if changed.contains(&node_id) {
                state.invalidate();
            } else {
                state.invalidate_changed_overlays(changed);
            }
            state.prune_overlays(|ov_id| graph.get_node(NodeId(ov_id)).is_some());
            graph.get_node(node_id).is_some()
        });
        for id in [&mut self.spectrum, &mut self.plane] {
            if id.is_some_and(|i| graph.get_node(NodeId(i)).is_none()) {
                *id = None;
            }
        }
        let primary = self.spectrum;
        let mut seen = HashSet::new();
        self.compare_spectra.retain(|id| {
            graph.get_node(NodeId(*id)).is_some() && Some(*id) != primary && seen.insert(*id)
        });
    }

    pub fn show(
        &mut self,
        ui: &mut Ui,
        graph: &Snarl<NmrNode>,
        eval: &EvalResults,
    ) -> Option<Action> {
        if self.page == Page::Dynamics {
            ui.add_space(12.0);
            ui.heading("Dynamics (T1 / T2 / DOSY)");
            let mut fits: Vec<_> = eval
                .outputs
                .iter()
                .filter_map(|(id, out)| match out {
                    NodeOutput::Dynamics(fit) => Some((id.0, fit)),
                    _ => None,
                })
                .collect();
            fits.sort_by_key(|(id, _)| *id);
            if fits.is_empty() {
                ui.label(
                    "Add a 'Synthetic Pseudo-2D' or pseudo-2D dataset connected to 'Dynamics Fit (T1/T2/DOSY)', or choose Presets > Pseudo-2D T1 / DOSY Dynamics.",
                );
                if ui.button("Back to workflow").clicked() {
                    self.page = Page::Workflow;
                }
            } else {
                for (id, fit) in fits {
                    ui.group(|ui| {
                        ui.strong(format!(
                            "Node #{id} — {:?} ({} fitted curves)",
                            fit.model,
                            fit.curves.len()
                        ));
                        for curve in &fit.curves {
                            ui.monospace(format!(
                                "{:.3} ppm: {:.4e} ± {:.2e} {} (R² = {:.5})",
                                curve.ppm,
                                curve.primary_value,
                                curve.primary_error,
                                fit.primary_unit,
                                curve.r_squared
                            ));
                        }
                    });
                }
            }
            return None;
        }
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
                choices.push((rank, id.0, format!("#{}   {name}", id.0), name));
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
        let mut header_action = None;
        ui.add_space(4.);
        let prev_primary = *selected;
        ui.horizontal_wrapped(|ui| {
            ui.heading(if two { "2D Explorer" } else { "1D Integrals" });
            ui.separator();
            let label = choices
                .iter()
                .find(|c| Some(c.1) == *selected)
                .map_or("Select a spectrum", |c| c.2.as_str());
            a11y::labeled_combo_box(
                ui,
                ("analysis_source", two),
                if two {
                    "2D spectrum source"
                } else {
                    "1D spectrum source"
                },
                label,
                Some(278.0),
                |ui| {
                    for (_, id, name, _) in &choices {
                        ui.selectable_value(selected, Some(*id), name);
                    }
                },
            );
            if let Some(id) = *selected {
                match eval.outputs.get(&NodeId(id)) {
                    Some(NodeOutput::D1(s) | NodeOutput::Plot1D { signal: s, .. }) => {
                        let sf = s
                            .known_sf_mhz()
                            .map_or_else(|| "MHz unconfirmed".into(), |v| format!("{v:.3} MHz"));
                        let scans = if s.meta.num_scans == 1 {
                            "1 scan".to_owned()
                        } else {
                            format!("{} scans", s.meta.num_scans)
                        };
                        ui.weak(format!(
                            "{}   /   {} points   /   {sf}   /   SW {:.1} Hz ({:.2} ppm)   /   {scans}",
                            s.meta.axis.nucleus,
                            s.len(),
                            s.meta.axis.spectral_width_hz,
                            s.meta.axis.sw_ppm(),
                        ));
                        if ui
                            .small_button("Metadata")
                            .on_hover_text("Inspect acquisition & vendor parameters")
                            .clicked()
                        {
                            header_action = Some(Action::Inspect(id));
                        }
                    }
                    Some(NodeOutput::D2(s) | NodeOutput::Plot2D { matrix: s, .. }) => {
                        let f1_nuc = s.meta.indirect_axis.as_ref().map_or("?", |a| &a.nucleus);
                        let sw_text = match &s.meta.indirect_axis {
                            Some(f1) => format!(
                                "SW F1 {:.2} ppm × F2 {:.2} ppm",
                                f1.sw_ppm(),
                                s.meta.axis.sw_ppm()
                            ),
                            None => format!("SW F2 {:.2} ppm", s.meta.axis.sw_ppm()),
                        };
                        let scans = if s.meta.num_scans == 1 {
                            "1 scan".to_owned()
                        } else {
                            format!("{} scans", s.meta.num_scans)
                        };
                        ui.weak(format!(
                            "F1 {f1_nuc}  ×  F2 {}   /   {} × {} points   /   {sw_text}   /   {scans}",
                            s.meta.axis.nucleus, s.rows, s.cols
                        ));
                        if ui
                            .small_button("Metadata")
                            .on_hover_text("Inspect acquisition & vendor parameters")
                            .clicked()
                        {
                            header_action = Some(Action::Inspect(id));
                        }
                    }
                    _ => {}
                }
            }
        });
        if !two
            && *selected != prev_primary
            && let Some(new_primary) = *selected
        {
            self.compare_spectra.retain(|&cid| cid != new_primary);
        }
        let id = (*selected)?;
        if !two {
            self.show_compare_bar(ui, id, &choices);
        }
        ui.separator();
        if !choices.iter().any(|c| c.1 == id) {
            a11y::status_banner(
                ui,
                ("analysis_unavailable", two),
                GOLD,
                "Selected output unavailable. Check missing files or choose another source.",
            );
            return header_action;
        }
        a11y::clear_live_region(ui, ("analysis_unavailable", two));
        let primary_name = choices
            .iter()
            .find(|c| c.1 == id)
            .map_or_else(|| format!("#{id}"), |c| c.3.clone());
        let comparisons: Vec<CompareSpectrum<'_>> = if two {
            Vec::new()
        } else {
            self.compare_spectra
                .iter()
                .enumerate()
                .map(|(idx, &cid)| {
                    let name = choices
                        .iter()
                        .find(|c| c.1 == cid)
                        .map_or_else(|| format!("#{cid}"), |c| c.3.clone());
                    let signal = match eval.outputs.get(&NodeId(cid)) {
                        Some(NodeOutput::D1(s) | NodeOutput::Plot1D { signal: s, .. }) => {
                            Some(s.as_ref())
                        }
                        _ => None,
                    };
                    CompareSpectrum {
                        id: cid,
                        name,
                        signal,
                        color: COMPARE_PALETTE[idx % COMPARE_PALETTE.len()],
                    }
                })
                .collect()
        };
        let body_action = ui
            .push_id(("analysis", two, id), |ui| {
                match eval.outputs.get(&NodeId(id))? {
                    NodeOutput::D1(s) | NodeOutput::Plot1D { signal: s, .. } => self
                        .areas
                        .entry(id)
                        .or_default()
                        .show(ui, id, &primary_name, s, &comparisons),
                    NodeOutput::D2(s) | NodeOutput::Plot2D { matrix: s, .. } => {
                        let primary_label = choices
                            .iter()
                            .find(|c| c.1 == id)
                            .map_or("Primary", |c| c.2.as_str());
                        let overlay_candidates: Vec<explorer::OverlayCandidate<'_>> = choices
                            .iter()
                            .filter(|c| c.1 != id)
                            .filter_map(|(_, oid, name, _)| match eval.outputs.get(&NodeId(*oid)) {
                                Some(NodeOutput::D2(m) | NodeOutput::Plot2D { matrix: m, .. }) => {
                                    Some(explorer::OverlayCandidate {
                                        id: *oid,
                                        label: name.as_str(),
                                        matrix: m.as_ref(),
                                    })
                                }
                                _ => None,
                            })
                            .collect();
                        self.maps.entry(id).or_default().show(
                            ui,
                            id,
                            primary_label,
                            s,
                            &overlay_candidates,
                        )
                    }
                    _ => None,
                }
            })
            .inner;
        header_action.or(body_action)
    }

    fn show_compare_bar(
        &mut self,
        ui: &mut Ui,
        primary_id: usize,
        choices: &[(u8, usize, String, String)],
    ) {
        let addable: Vec<_> = choices
            .iter()
            .filter(|c| c.1 != primary_id && !self.compare_spectra.contains(&c.1))
            .collect();
        if addable.is_empty() && self.compare_spectra.is_empty() {
            return;
        }
        let mut to_remove: Option<usize> = None;
        ui.horizontal_wrapped(|ui| {
            ui.weak("Compare:");
            if !addable.is_empty() {
                a11y::labeled_combo_box(
                    ui,
                    ("compare_add", primary_id),
                    "Add comparison spectrum",
                    "+ Add spectrum...",
                    Some(200.0),
                    |ui| {
                        for (_, cid, display, _) in &addable {
                            if ui.selectable_label(false, display).clicked() {
                                self.compare_spectra.push(*cid);
                            }
                        }
                    },
                );
            }
            for (idx, &cid) in self.compare_spectra.iter().enumerate() {
                let color = COMPARE_PALETTE[idx % COMPARE_PALETTE.len()];
                let label = choices
                    .iter()
                    .find(|c| c.1 == cid)
                    .map_or_else(|| format!("#{cid} (unavailable)"), |c| c.2.clone());
                ui.group(|ui| {
                    ui.horizontal(|ui| {
                        ui.colored_label(color, "●");
                        ui.label(label);
                        if ui
                            .small_button("×")
                            .on_hover_text("Remove comparison")
                            .clicked()
                        {
                            to_remove = Some(cid);
                        }
                    });
                });
            }
        });
        if let Some(cid) = to_remove {
            self.compare_spectra.retain(|&id| id != cid);
        }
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
    a11y::labeled_combo_box(
        ui,
        "projection",
        "Trace projection mode",
        choices.iter().find(|x| x.0 == *mode).unwrap().1,
        None,
        |ui| {
            for (v, label) in choices {
                ui.selectable_value(mode, v, label);
            }
        },
    );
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
    trace_styled(points, "Intensity", CYAN)
}

fn trace_styled<'a>(points: &'a [PlotPoint], name: impl Into<String>, color: Color32) -> Line<'a> {
    Line::new(name.into(), PlotPoints::Borrowed(points))
        .width(1.35)
        .color(color)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nodes::{WorkflowPreset, build_preset_snarl};
    use crate::trace_cache::TraceChannel;
    use nmr_core::AcquisitionParams;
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

    #[test]
    fn analysis_deserializes_legacy_json_without_compare_spectra() {
        let legacy = r#"{"page":"Integrals","spectrum":3,"plane":null,"areas":{},"maps":{}}"#;
        let parsed: Analysis = serde_json::from_str(legacy).unwrap();
        assert_eq!(parsed.page, Page::Integrals);
        assert_eq!(parsed.spectrum, Some(3));
        assert!(parsed.compare_spectra.is_empty());
    }

    #[test]
    fn invalidate_prunes_stale_duplicate_and_primary_compare_spectra() {
        let mut graph = build_preset_snarl(WorkflowPreset::EthanolIntegration);
        let ids: Vec<usize> = graph.node_ids().map(|(id, _)| id.0).collect();
        assert!(ids.len() >= 3);
        let primary = ids[0];
        let keep = ids[1];
        let removed = ids[2];

        let mut analysis = Analysis {
            page: Page::Integrals,
            spectrum: Some(primary),
            compare_spectra: vec![primary, keep, keep, removed, 99_999],
            ..Analysis::default()
        };
        graph.remove_node(NodeId(removed));
        analysis.invalidate(&graph);

        assert_eq!(analysis.spectrum, Some(primary));
        assert_eq!(analysis.compare_spectra, vec![keep]);

        // Removing the primary clears `spectrum` while keeping valid comparisons.
        graph.remove_node(NodeId(primary));
        analysis.invalidate(&graph);
        assert_eq!(analysis.spectrum, None);
        assert_eq!(analysis.compare_spectra, vec![keep]);
    }
}

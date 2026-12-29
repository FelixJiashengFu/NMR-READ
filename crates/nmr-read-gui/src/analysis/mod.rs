//! Interactive Studio analysis pages (`1D Studio`, `2D Explorer`, `Dynamics`).
//! Persists core measurement settings in `.nmrflow.json` via `AnalysisSettings`
//! while rebuilding derived visual artifacts lazily after graph evaluations.

mod dynamics;
mod explorer;
mod integrals;
mod studio1d;
mod studio1d_compare;
mod studio1d_deconv;
mod studio1d_phase;
mod studio1d_qnmr;
mod studio1d_screen;

use crate::{
    a11y,
    app::export_helpers::{ReportBundle, build_1d_report_bytes, build_1d_svg_bytes},
    engine::EvalResults,
    nodes::{NmrNode, NodeOutput, SyntheticPseudo2DKind},
};
use egui::{Color32, Ui};
use egui_plot::{HoverPosition, Line, Plot, PlotPoint, PlotPoints};
use egui_snarl::{NodeId, Snarl};
use nmr_core::{Domain, ReportFormat, Signal1D, SvgOptions};
use nmr_dsp::plane::{Axis, Projection};
use nmr_workflow::AnalysisSettings;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};

pub use nmr_workflow::AnalysisPage as Page;
pub use studio1d::Studio1DMode;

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
    #[serde(skip)]
    studio1d: studio1d::Studio1DState,
    #[serde(skip)]
    dynamics: dynamics::DynamicsState,
}

pub enum Action {
    Export(String, Vec<u8>),
    Error(String),
    EditRegions,
    QnmrDemo,
    Extract {
        plane: usize,
        axis: Axis,
        fixed_ppm: f64,
        projection: Option<Projection>,
    },
    Inspect(usize),
    ApplyPhase {
        node_id: usize,
        phi0_deg: f64,
        phi1_deg: f64,
        pivot_frac: f64,
    },
    ApplyHilbert {
        node_id: usize,
    },
    ApplyAutoRef {
        node_id: usize,
        solvent: String,
        search_window_ppm: f64,
    },
    LoadDynamicsDemo(SyntheticPseudo2DKind),
}

impl Analysis {
    pub fn from_settings(settings: AnalysisSettings) -> Self {
        let mut studio1d = studio1d::Studio1DState::default();
        if settings
            .spectrum
            .and_then(|id| settings.areas.get(&id))
            .is_some_and(|s| s.qnmr.is_some())
        {
            studio1d.mode = Studio1DMode::Qnmr;
        }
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
            studio1d,
            dynamics: dynamics::DynamicsState::default(),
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

    pub fn set_studio_mode(&mut self, mode: Studio1DMode) {
        self.studio1d.mode = mode;
    }

    pub fn queue_auto_regions(&mut self) {
        self.studio1d.pending_auto_regions = true;
    }

    pub fn queue_gsd_run(&mut self) {
        self.studio1d.pending_gsd_run = true;
    }

    pub fn select_dynamics_demo(&mut self, kind: SyntheticPseudo2DKind, node_id: usize) {
        self.page = Page::Dynamics;
        self.dynamics.select_demo_model(kind, node_id);
    }

    pub fn navigation(&mut self, ui: &mut Ui) {
        ui.selectable_value(&mut self.page, Page::Workflow, "Workflow");
        ui.selectable_value(&mut self.page, Page::Integrals, "1D Studio");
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
        self.studio1d.invalidate();
        self.dynamics.invalidate();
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
        if self
            .spectrum
            .is_some_and(|id| changed.contains(&NodeId(id)))
        {
            self.studio1d.invalidate();
        }
        if self
            .dynamics
            .selected_node
            .is_some_and(|id| changed.contains(&NodeId(id)))
        {
            self.dynamics.invalidate();
        }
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
        match self.page {
            Page::Dynamics => self.show_dynamics_page(ui, graph, eval),
            Page::Explorer => self.show_2d_explorer_page(ui, graph, eval),
            Page::Integrals | Page::Workflow => self.show_1d_studio_page(ui, graph, eval),
        }
    }

    fn show_dynamics_page(
        &mut self,
        ui: &mut Ui,
        graph: &Snarl<NmrNode>,
        eval: &EvalResults,
    ) -> Option<Action> {
        let mut candidates = Vec::new();
        let mut precomputed = Vec::new();
        for (id, output) in &eval.outputs {
            match output {
                NodeOutput::D2(m) | NodeOutput::Plot2D { matrix: m, .. } => {
                    let is_pseudo = m.meta.pseudo_2d.is_some();
                    let title = graph.get_node(*id).map_or_else(
                        || m.meta.title.clone(),
                        |n| format!("{} / {}", n.title(), m.meta.title),
                    );
                    candidates.push(dynamics::DynamicsCandidate {
                        id: id.0,
                        label: format!("#{}  {title}", id.0),
                        matrix: m.as_ref(),
                        is_pseudo_2d: is_pseudo,
                    });
                }
                NodeOutput::Dynamics(fit) => {
                    precomputed.push((id.0, fit.as_ref()));
                }
                _ => {}
            }
        }
        candidates.sort_by_key(|c| (!c.is_pseudo_2d, c.id));
        precomputed.sort_by_key(|(id, _)| *id);
        self.dynamics.show(ui, &candidates, &precomputed)
    }

    fn show_1d_studio_page(
        &mut self,
        ui: &mut Ui,
        graph: &Snarl<NmrNode>,
        eval: &EvalResults,
    ) -> Option<Action> {
        let choices = collect_1d_choices(graph, eval);
        if choices.is_empty() {
            ui.add_space(18.);
            ui.heading("No frequency spectrum");
            ui.label(
                "Open a spectrum, transform your FID with 1D FFT, or choose Presets > Ethanol integration.",
            );
            if ui.button("Back to workflow").clicked() {
                self.page = Page::Workflow;
            }
            return None;
        }
        let prev_primary = self.spectrum;
        let (id, sig) = self.active_studio_signal(ui, &choices, eval)?;
        let calibrated = self
            .selected_mhz()
            .filter(|&mhz| sig.known_sf_mhz() != Some(mhz))
            .map(|mhz| {
                let mut s = sig.clone();
                s.set_observe_frequency(mhz).map(|_| s)
            })
            .transpose();
        let sig = match &calibrated {
            Ok(Some(s)) => s,
            Ok(None) => sig,
            Err(e) => {
                a11y::error_label(ui, e);
                return None;
            }
        };
        let revision = eval
            .output_versions
            .get(&NodeId(id))
            .copied()
            .unwrap_or_default();
        self.studio1d.sync_source(id, revision, sig);

        let mut header_action = self.show_1d_studio_header(ui, id, sig, &choices);
        if self.spectrum != prev_primary
            && let Some(new_primary) = self.spectrum
        {
            self.compare_spectra.retain(|&cid| cid != new_primary);
            ui.ctx().request_repaint();
            return None;
        }

        self.show_1d_modes(ui, id, &choices);

        let primary_name = choices
            .iter()
            .find(|c| c.1 == id)
            .map_or_else(|| format!("#{id}"), |c| c.3.clone());
        let overlay_solvent = self
            .studio1d
            .overlay_enabled
            .then_some(self.studio1d.solvent);

        let body_action = ui
            .push_id(("studio1d", id, self.studio1d.mode), |ui| {
                match self.studio1d.mode {
                    Studio1DMode::PhaseRef => self.studio1d.phase.show(
                        ui,
                        id,
                        sig,
                        &mut self.studio1d.solvent,
                        self.studio1d.overlay_enabled,
                    ),
                    Studio1DMode::IntegralsQnmr => {
                        let comparisons =
                            build_compare_spectra(eval, &choices, &self.compare_spectra);
                        let entry = self.areas.entry(id).or_default();
                        if std::mem::take(&mut self.studio1d.pending_auto_regions) {
                            entry.trigger_auto_regions(sig);
                        }
                        let bounds = entry.region_bounds();
                        let overlaps = if overlay_solvent.is_some() {
                            self.studio1d.region_overlaps(sig, &bounds)
                        } else {
                            Vec::new()
                        };
                        entry.show(
                            ui,
                            id,
                            &primary_name,
                            sig,
                            &comparisons,
                            overlay_solvent,
                            &overlaps,
                        )
                    }
                    Studio1DMode::Qnmr => {
                        let areas = self.areas.entry(id).or_default();
                        egui::ScrollArea::vertical()
                            .id_salt(("qnmr", id))
                            .auto_shrink([false, false])
                            .show(ui, |ui| areas.show_qnmr(ui, sig))
                            .inner
                    }
                    Studio1DMode::MultipletsGsd => {
                        let auto_run = std::mem::take(&mut self.studio1d.pending_gsd_run);
                        self.studio1d.deconv.show(
                            ui,
                            id,
                            sig,
                            self.studio1d.solvent,
                            self.studio1d.overlay_enabled,
                            auto_run,
                        )
                    }
                    Studio1DMode::Compare => {
                        let all_candidates: Vec<studio1d_compare::SpectrumCandidate<'_>> = choices
                            .iter()
                            .filter_map(|(_, cid, _, name)| {
                                extract_1d_signal(eval, *cid).map(|s| {
                                    studio1d_compare::SpectrumCandidate {
                                        id: *cid,
                                        label: format!("#{cid} {name}"),
                                        signal: s,
                                    }
                                })
                            })
                            .collect();
                        self.studio1d.compare.show(
                            ui,
                            id,
                            &all_candidates,
                            self.studio1d.solvent,
                            self.studio1d.overlay_enabled,
                        );
                        None
                    }
                    Studio1DMode::Screen => {
                        let bounds = self
                            .areas
                            .get(&id)
                            .map_or_else(Vec::new, |a| a.region_bounds());
                        self.studio1d.screen.show(
                            ui,
                            id,
                            sig,
                            &mut self.studio1d.solvent,
                            self.studio1d.overlay_enabled,
                            &bounds,
                        );
                        None
                    }
                }
            })
            .inner;

        if header_action.is_none() {
            header_action = body_action;
        }
        header_action
    }

    fn active_studio_signal<'a>(
        &mut self,
        ui: &mut Ui,
        choices: &[(u8, usize, String, String)],
        eval: &'a EvalResults,
    ) -> Option<(usize, &'a Signal1D)> {
        let id = self
            .spectrum
            .filter(|id| choices.iter().any(|c| c.1 == *id))
            .unwrap_or(choices.first()?.1);
        self.spectrum = Some(id);
        let Some(sig) = extract_1d_signal(eval, id) else {
            a11y::status_banner(
                ui,
                ("analysis_unavailable", false),
                GOLD,
                "Selected output unavailable. Check missing files or choose another source.",
            );
            return None;
        };
        a11y::clear_live_region(ui, ("analysis_unavailable", false));
        Some((id, sig))
    }

    fn show_1d_modes(&mut self, ui: &mut Ui, id: usize, choices: &[(u8, usize, String, String)]) {
        // Sub-mode segmented bar
        ui.horizontal_wrapped(|ui| {
            for mode in Studio1DMode::ALL {
                ui.selectable_value(&mut self.studio1d.mode, mode, mode.label());
            }
            if self.studio1d.mode == Studio1DMode::IntegralsQnmr {
                ui.separator();
                self.show_compare_bar_inline(ui, id, choices);
            }
        });
        ui.separator();
    }

    fn show_1d_studio_header(
        &mut self,
        ui: &mut Ui,
        id: usize,
        sig: &Signal1D,
        choices: &[(u8, usize, String, String)],
    ) -> Option<Action> {
        let mut action = None;
        ui.add_space(4.0);
        ui.horizontal_wrapped(|ui| {
            ui.heading("1D Studio");
            ui.separator();
            let label = choices
                .iter()
                .find(|c| Some(c.1) == self.spectrum)
                .map_or("Select a spectrum", |c| c.2.as_str());
            a11y::labeled_combo_box(
                ui,
                ("analysis_source", false),
                "1D spectrum source",
                label,
                Some(245.0),
                |ui| {
                    for (_, cid, name, _) in choices {
                        ui.selectable_value(&mut self.spectrum, Some(*cid), name);
                    }
                },
            );
            let sf = sig
                .known_sf_mhz()
                .map_or_else(|| "MHz?".into(), |v| format!("{v:.1} MHz"));
            ui.weak(format!(
                "{} · {} pts · {sf}",
                sig.meta.axis.nucleus,
                sig.len()
            ));
            if ui
                .small_button("Metadata")
                .on_hover_text("Inspect acquisition & vendor parameters")
                .clicked()
            {
                action = Some(Action::Inspect(id));
            }
            if self.studio1d.mode != Studio1DMode::Qnmr {
                ui.separator();
                ui.checkbox(&mut self.studio1d.overlay_enabled, "Solvent/Impurity");
                studio1d::solvent_combo(
                    ui,
                    ("studio1d_overlay_solvent", id),
                    &mut self.studio1d.solvent,
                    false,
                );
            }
            self.studio1d.sync_solvent(sig);
            ui.separator();
            if a11y::action_button(ui, "Export SVG").clicked() {
                let bytes = self.build_studio_svg(id, sig);
                action = Some(Action::Export("spectrum-1d.svg".into(), bytes));
            }
            ui.menu_button("Export Report", |ui| {
                for (fmt, label) in [
                    (ReportFormat::Html, "Self-contained HTML (.html)"),
                    (ReportFormat::Markdown, "Markdown (.md)"),
                    (ReportFormat::Json, "Structured JSON (.json)"),
                ] {
                    if ui.button(label).clicked() {
                        action = Some(match self.build_studio_report(id, sig, fmt) {
                            Ok((name, bytes)) => Action::Export(name, bytes),
                            Err(e) => {
                                Action::Error(format!("Check qNMR settings before exporting: {e}"))
                            }
                        });
                        ui.close();
                    }
                }
            });
        });
        action
    }

    pub(crate) fn build_studio_svg(&self, id: usize, sig: &Signal1D) -> Vec<u8> {
        let current = self.studio1d.owns_source(id);
        let regions = self
            .areas
            .get(&id)
            .map(|a| a.integral_regions_for_report(sig))
            .unwrap_or_default();
        let deconv = self
            .studio1d
            .deconv
            .deconv
            .as_ref()
            .and_then(|r| r.as_ref().ok())
            .filter(|_| current);
        let multiplets = (current && !self.studio1d.deconv.multiplets.is_empty())
            .then_some(self.studio1d.deconv.multiplets.as_slice());
        let opts = SvgOptions {
            theme: self.studio1d.svg_theme,
            title: Some(sig.meta.title.clone()),
            show_integrals: !regions.is_empty(),
            show_multiplets: multiplets.is_some(),
            show_impurities: self.studio1d.overlay_enabled,
            ..Default::default()
        };
        build_1d_svg_bytes(
            sig,
            &opts,
            None,
            (!regions.is_empty()).then_some(regions.as_slice()),
            multiplets,
            deconv,
        )
    }

    pub(crate) fn build_studio_report(
        &self,
        id: usize,
        sig: &Signal1D,
        fmt: ReportFormat,
    ) -> Result<(String, Vec<u8>), String> {
        let qnmr = self
            .areas
            .get(&id)
            .map(|a| a.qnmr_for_report(sig))
            .transpose()?
            .flatten();
        let integrals = self
            .areas
            .get(&id)
            .map(|a| a.integral_regions_for_report(sig))
            .unwrap_or_default();
        let bounds = self
            .areas
            .get(&id)
            .map_or_else(Vec::new, |a| a.region_bounds());
        let current = self.studio1d.owns_source(id);
        let assay = qnmr.as_ref().and_then(|r| r.audit.as_ref());
        let solvent = if let Some(a) = assay {
            a.method.solvent.map(|s| s.display_name().to_owned())
        } else if current && self.studio1d.overlay_enabled {
            Some(self.studio1d.solvent.display_name().to_owned())
        } else {
            sig.meta.solvent.clone()
        };
        // The qNMR audit already scopes warnings to the selected regions
        // and the recorded assay solvent. Never attach the display default.
        let use_screen =
            current && assay.is_none_or(|a| a.method.solvent == Some(self.studio1d.solvent));
        let overlaps = if use_screen && self.studio1d.overlay_enabled && assay.is_none() {
            self.studio1d.region_overlaps(sig, &bounds)
        } else {
            Vec::new()
        };
        let bundle = ReportBundle {
            solvent,
            integrals,
            deconv: self
                .studio1d
                .deconv
                .deconv
                .as_ref()
                .and_then(|r| r.as_ref().ok())
                .filter(|_| current)
                .cloned(),
            multiplets: self
                .studio1d
                .deconv
                .report
                .as_ref()
                .filter(|_| use_screen)
                .cloned(),
            qnmr,
            screen_matches: if use_screen {
                self.studio1d.screen.matches.clone()
            } else {
                Vec::new()
            },
            overlap_warnings: overlaps,
            peaks: None,
            theme: self.studio1d.svg_theme,
        };
        Ok(build_1d_report_bytes(sig, bundle, fmt))
    }

    fn show_2d_explorer_page(
        &mut self,
        ui: &mut Ui,
        graph: &Snarl<NmrNode>,
        eval: &EvalResults,
    ) -> Option<Action> {
        let choices = collect_2d_choices(graph, eval);
        if choices.is_empty() {
            ui.add_space(18.);
            ui.heading("No frequency plane");
            ui.label(
                "Open a processed 2D spectrum, transform both axes with 2D FFT, or choose Presets > 2D COSY / States-TPPI.",
            );
            if ui.button("Back to workflow").clicked() {
                self.page = Page::Workflow;
            }
            return None;
        }
        if self.plane.is_none() {
            self.plane = Some(choices[0].1);
        }
        let mut header_action = None;
        ui.add_space(4.0);
        ui.horizontal_wrapped(|ui| {
            ui.heading("2D Explorer");
            ui.separator();
            let label = choices
                .iter()
                .find(|c| Some(c.1) == self.plane)
                .map_or("Select a spectrum", |c| c.2.as_str());
            a11y::labeled_combo_box(
                ui,
                ("analysis_source", true),
                "2D spectrum source",
                label,
                Some(278.0),
                |ui| {
                    for (_, id, name, _) in &choices {
                        ui.selectable_value(&mut self.plane, Some(*id), name);
                    }
                },
            );
            if let Some(id) = self.plane
                && let Some(NodeOutput::D2(s) | NodeOutput::Plot2D { matrix: s, .. }) =
                    eval.outputs.get(&NodeId(id))
            {
                let f1_nuc = s.meta.indirect_axis.as_ref().map_or("?", |a| &a.nucleus);
                ui.weak(format!(
                    "F1 {f1_nuc} × F2 {} · {} × {} pts",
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
        });
        ui.separator();
        let id = self.plane?;
        if !choices.iter().any(|c| c.1 == id) {
            a11y::status_banner(
                ui,
                ("analysis_unavailable", true),
                GOLD,
                "Selected output unavailable. Check missing files or choose another source.",
            );
            return header_action;
        }
        a11y::clear_live_region(ui, ("analysis_unavailable", true));
        let body_action = ui
            .push_id(("analysis", true, id), |ui| {
                let (NodeOutput::D2(s) | NodeOutput::Plot2D { matrix: s, .. }) =
                    eval.outputs.get(&NodeId(id))?
                else {
                    return None;
                };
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
                self.maps
                    .entry(id)
                    .or_default()
                    .show(ui, id, primary_label, s, &overlay_candidates)
            })
            .inner;
        header_action.or(body_action)
    }

    fn show_compare_bar_inline(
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
        ui.weak("Overlay:");
        if !addable.is_empty() {
            a11y::labeled_combo_box(
                ui,
                ("compare_add", primary_id),
                "Add comparison spectrum",
                "+ Add...",
                Some(140.0),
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
                .map_or_else(|| format!("#{cid}"), |c| c.3.clone());
            ui.colored_label(color, "●");
            ui.small(label);
            if ui
                .small_button("×")
                .on_hover_text("Remove comparison")
                .clicked()
            {
                to_remove = Some(cid);
            }
        }
        if let Some(cid) = to_remove {
            self.compare_spectra.retain(|&id| id != cid);
        }
    }
}

fn extract_1d_signal(eval: &EvalResults, id: usize) -> Option<&Signal1D> {
    match eval.outputs.get(&NodeId(id)) {
        Some(NodeOutput::D1(s) | NodeOutput::Plot1D { signal: s, .. })
            if s.domain == Domain::Frequency =>
        {
            Some(s.as_ref())
        }
        _ => None,
    }
}

fn collect_1d_choices(
    graph: &Snarl<NmrNode>,
    eval: &EvalResults,
) -> Vec<(u8, usize, String, String)> {
    let mut choices = Vec::new();
    for (id, output) in &eval.outputs {
        let (rank, label) = match output {
            NodeOutput::Plot1D {
                label,
                visible,
                signal,
                ..
            } if signal.domain == Domain::Frequency => (u8::from(!visible), label.as_str()),
            NodeOutput::D1(s) if s.domain == Domain::Frequency => (2, s.meta.title.as_str()),
            _ => continue,
        };
        if let Some(node) = graph.get_node(*id) {
            let name = match node {
                NmrNode::LoadedDataset1D { dataset_key } => dataset_key.clone(),
                _ if rank == 2 => format!("{} / {label}", node.title()),
                _ => label.to_owned(),
            };
            choices.push((rank, id.0, format!("#{}   {name}", id.0), name));
        }
    }
    choices.sort_unstable();
    choices
}

fn collect_2d_choices(
    graph: &Snarl<NmrNode>,
    eval: &EvalResults,
) -> Vec<(u8, usize, String, String)> {
    let mut choices = Vec::new();
    for (id, output) in &eval.outputs {
        let (rank, label) = match output {
            NodeOutput::Plot2D {
                label,
                visible,
                matrix,
                ..
            } if matrix.f1_domain == Domain::Frequency && matrix.f2_domain == Domain::Frequency => {
                (u8::from(!visible), label.as_str())
            }
            NodeOutput::D2(s)
                if s.f1_domain == Domain::Frequency && s.f2_domain == Domain::Frequency =>
            {
                (2, s.meta.title.as_str())
            }
            _ => continue,
        };
        if let Some(node) = graph.get_node(*id) {
            let name = match node {
                NmrNode::LoadedDataset2D { dataset_key } => dataset_key.clone(),
                _ if rank == 2 => format!("{} / {label}", node.title()),
                _ => label.to_owned(),
            };
            choices.push((rank, id.0, format!("#{}   {name}", id.0), name));
        }
    }
    choices.sort_unstable();
    choices
}

fn build_compare_spectra<'a>(
    eval: &'a EvalResults,
    choices: &[(u8, usize, String, String)],
    compare_ids: &[usize],
) -> Vec<CompareSpectrum<'a>> {
    compare_ids
        .iter()
        .enumerate()
        .map(|(idx, &cid)| {
            let name = choices
                .iter()
                .find(|c| c.1 == cid)
                .map_or_else(|| format!("#{cid}"), |c| c.3.clone());
            CompareSpectrum {
                id: cid,
                name,
                signal: extract_1d_signal(eval, cid),
                color: COMPARE_PALETTE[idx % COMPARE_PALETTE.len()],
            }
        })
        .collect()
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
    fn changing_source_or_revision_drops_other_samples_before_export() {
        use nmr_dsp::{SyntheticPreset, fft_1d, generate_synthetic_fid};
        let sig = fft_1d(
            &generate_synthetic_fid(SyntheticPreset::Ethanol, 2048, 500.0, 10.0, 4.5, 0.0, 7),
            true,
        );
        for (id, rev) in [(3, 42), (2, 43)] {
            let mut view = Analysis::default();
            view.studio1d.sync_source(2, 42, &sig);
            let solvent = view.studio1d.solvent;
            view.studio1d.deconv.run_fit(2, &sig, solvent);
            assert!(view.studio1d.deconv.report.is_some());
            view.studio1d.screen.ensure_screened(2, &sig, solvent);
            view.studio1d.sync_source(2, 42, &sig);
            assert!(view.studio1d.deconv.report.is_some());
            view.studio1d.sync_source(id, rev, &sig);
            let (_, bytes) = view
                .build_studio_report(id, &sig, ReportFormat::Json)
                .unwrap();
            let report: nmr_core::AnalyticalReport = serde_json::from_slice(&bytes).unwrap();
            assert!(report.multiplets.is_none() && report.deconv.is_none());
            assert!(report.screen_matches.is_empty() && report.qnmr.is_none());
            assert!(view.studio1d.deconv.multiplets.is_empty());
            assert_eq!(
                view.build_studio_svg(id, &sig),
                Analysis::default().build_studio_svg(id, &sig)
            );
        }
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

        graph.remove_node(NodeId(primary));
        analysis.invalidate(&graph);
        assert_eq!(analysis.spectrum, None);
        assert_eq!(analysis.compare_spectra, vec![keep]);
    }
}

//! Chenomx / ACD-style Spectral Signature Library & Compound/Impurity Screening
//! sub-mode for `1D Studio > Screen`.

use super::studio1d::{draw_solvent_impurity_markers, impurity_tooltip_suffix, solvent_combo};
use super::{CYAN, GOLD, MINT};
use crate::a11y;
use egui::{Color32, DragValue, Ui};
use egui_plot::{HoverPosition, Line, LineStyle, Plot, PlotPoint, PlotPoints, Text, VLine};
use nmr_core::{OverlapWarning, ScreenMatch, Signal1D, SolventId, default_compound_library};
use nmr_dsp::screen::{ScreenOptions, screen_compounds, screen_region_overlaps};
use std::collections::BTreeSet;

const MATCH_COLORS: &[Color32] = &[
    Color32::from_rgb(255, 193, 97),
    Color32::from_rgb(105, 221, 186),
    Color32::from_rgb(240, 98, 146),
    Color32::from_rgb(186, 134, 252),
    Color32::from_rgb(255, 138, 101),
];

/// Interactive compound/impurity spectral signature screening state.
pub(super) struct ScreenStudioState {
    pub ppm_tolerance: f64,
    pub min_coverage: f64,
    pub snr_threshold: f64,
    pub enabled_compounds: BTreeSet<String>,
    cached_key: Option<(usize, SolventId, u64, u64, u64)>,
    pub matches: Vec<ScreenMatch>,
}

impl Default for ScreenStudioState {
    fn default() -> Self {
        Self {
            ppm_tolerance: 0.05,
            min_coverage: 0.5,
            snr_threshold: 5.0,
            enabled_compounds: BTreeSet::new(),
            cached_key: None,
            matches: Vec::new(),
        }
    }
}

impl ScreenStudioState {
    pub fn invalidate(&mut self) {
        self.cached_key = None;
        self.matches.clear();
    }

    pub fn ensure_screened(&mut self, node_id: usize, sig: &Signal1D, solvent: SolventId) {
        let key = (
            node_id,
            solvent,
            self.ppm_tolerance.to_bits(),
            self.min_coverage.to_bits(),
            self.snr_threshold.to_bits(),
        );
        if self.cached_key == Some(key) {
            return;
        }
        let opts = ScreenOptions {
            solvent,
            ppm_tolerance: self.ppm_tolerance,
            min_coverage: self.min_coverage,
            snr_threshold: self.snr_threshold,
        };
        self.matches = screen_compounds(sig, &opts);
        if self.enabled_compounds.is_empty()
            && let Some(top) = self.matches.first()
        {
            self.enabled_compounds.insert(top.compound_id.clone());
        }
        self.cached_key = Some(key);
    }

    pub fn region_overlaps(
        &self,
        regions: &[(f64, f64)],
        solvent: SolventId,
    ) -> Vec<OverlapWarning> {
        if self.matches.is_empty() || regions.is_empty() {
            return Vec::new();
        }
        let library = default_compound_library(solvent);
        screen_region_overlaps(regions, &self.matches, &library, self.ppm_tolerance)
    }

    pub fn show(
        &mut self,
        ui: &mut Ui,
        node_id: usize,
        sig: &Signal1D,
        solvent: &mut SolventId,
        overlay_enabled: bool,
        regions: &[(f64, f64)],
    ) {
        ui.horizontal_wrapped(|ui| {
            ui.strong("Signature Library Screen:");
            solvent_combo(ui, ("screen_solvent", node_id), solvent, false);
            ui.add(
                DragValue::new(&mut self.ppm_tolerance)
                    .range(0.005..=0.5)
                    .speed(0.005)
                    .prefix("Tol ±")
                    .suffix(" ppm"),
            );
            let mut cov_pct = self.min_coverage * 100.0;
            if ui
                .add(
                    DragValue::new(&mut cov_pct)
                        .range(10.0..=100.0)
                        .speed(1.0)
                        .prefix("Min cov ")
                        .suffix("%"),
                )
                .changed()
            {
                self.min_coverage = (cov_pct / 100.0).clamp(0.1, 1.0);
            }
            ui.add(
                DragValue::new(&mut self.snr_threshold)
                    .range(1.0..=100.0)
                    .speed(0.5)
                    .prefix("SNR ≥ "),
            );
            if a11y::action_button(ui, "Rescan").clicked() {
                self.cached_key = None;
            }
        });

        self.ensure_screened(node_id, sig, *solvent);
        let overlaps = self.region_overlaps(regions, *solvent);

        self.show_plot(ui, node_id, sig, *solvent, overlay_enabled);

        if !overlaps.is_empty() {
            ui.horizontal_wrapped(|ui| {
                ui.colored_label(
                    GOLD,
                    format!(
                        "⚠ {} integral-region overlap warning(s) detected against screened library signatures",
                        overlaps.len()
                    ),
                );
            });
        }
        self.show_table(ui, node_id);
    }

    fn show_plot(
        &self,
        ui: &mut Ui,
        node_id: usize,
        sig: &Signal1D,
        solvent: SolventId,
        overlay_enabled: bool,
    ) {
        let n = sig.len();
        if n < 2 {
            return;
        }
        let stride = (n / 4096).max(1);
        let ax = &sig.meta.axis;
        let pts: PlotPoints = (0..n)
            .step_by(stride)
            .map(|i| [-ax.index_to_ppm(i, n), sig.data[i].re])
            .collect();
        let top_y = sig.data.iter().map(|c| c.re).fold(0.0_f64, f64::max);
        let library = default_compound_library(solvent);
        let height = (ui.available_height() * 0.48).clamp(150.0, 320.0);

        let resp = Plot::new(("studio1d_screen_plot", node_id))
            .height(height)
            .x_axis_label("Chemical shift (ppm)")
            .x_axis_formatter(|m, _| format!("{:.3}", -m.value))
            .label_formatter(move |pos| {
                let (HoverPosition::NearDataPoint { position, .. }
                | HoverPosition::Elsewhere { position }) = pos;
                let ppm = -position.x;
                let suffix = impurity_tooltip_suffix(sig, solvent, ppm);
                Some(format!("{ppm:.5} ppm\n{:.5}{suffix}", position.y))
            })
            .show(ui, |p| {
                if overlay_enabled {
                    draw_solvent_impurity_markers(p, sig, solvent, top_y);
                }
                p.line(Line::new("Spectrum", pts).color(CYAN).width(1.45));
                for (rank, m) in self.matches.iter().enumerate() {
                    if !self.enabled_compounds.contains(&m.compound_id) {
                        continue;
                    }
                    let color = MATCH_COLORS[rank % MATCH_COLORS.len()];
                    if let Some(comp) = library.iter().find(|c| c.id == m.compound_id) {
                        for (p_idx, pk) in comp.peaks.iter().enumerate() {
                            p.vline(
                                VLine::new(
                                    format!(
                                        "{} ({:.2} ppm, {})",
                                        comp.name, pk.ppm, pk.multiplicity
                                    ),
                                    -pk.ppm,
                                )
                                .color(color)
                                .style(LineStyle::dashed_dense())
                                .width(1.4),
                            );
                            let y_lbl = top_y * (0.94 - 0.08 * (rank % 4) as f64);
                            p.text(
                                Text::new(
                                    format!("scr_{}_{p_idx}", comp.id),
                                    PlotPoint::new(-pk.ppm, y_lbl),
                                    format!("{} ({})", comp.name, pk.multiplicity),
                                )
                                .color(color),
                            );
                        }
                    }
                }
            });
        a11y::draw_focus_ring(ui, resp.response.rect, resp.response.has_focus());
    }

    fn show_table(&mut self, ui: &mut Ui, node_id: usize) {
        if self.matches.is_empty() {
            ui.weak("No library compounds met the coverage and tolerance criteria.");
            return;
        }
        ui.strong(format!(
            "{} Matched Signatures (ranked by score)",
            self.matches.len()
        ));
        egui::ScrollArea::both()
            .auto_shrink([false, false])
            .show(ui, |ui| {
                egui::Grid::new(("screen_table", node_id))
                    .striped(true)
                    .spacing([14.0, 5.0])
                    .show(ui, |ui| {
                        for h in [
                            "Overlay",
                            "Compound",
                            "Category",
                            "Score",
                            "Coverage",
                            "Matched",
                            "Mean |Δδ|",
                            "Matched Shifts (ppm)",
                        ] {
                            ui.strong(h);
                        }
                        ui.end_row();
                        for (rank, m) in self.matches.iter().enumerate() {
                            let color = MATCH_COLORS[rank % MATCH_COLORS.len()];
                            let mut shown = self.enabled_compounds.contains(&m.compound_id);
                            if a11y::checkbox_with_accessible_name(
                                ui,
                                &mut shown,
                                "",
                                format!("Overlay {} markers", m.compound_name),
                            )
                            .changed()
                            {
                                if shown {
                                    self.enabled_compounds.insert(m.compound_id.clone());
                                } else {
                                    self.enabled_compounds.remove(&m.compound_id);
                                }
                            }
                            ui.colored_label(color, egui::RichText::new(&m.compound_name).strong());
                            ui.weak(&m.category);
                            ui.colored_label(MINT, format!("{:.2}", m.score));
                            ui.monospace(format!("{:.0}%", m.coverage * 100.0));
                            ui.monospace(format!("{}/{}", m.matched_peaks, m.total_peaks));
                            ui.monospace(format!("{:.4}", m.mean_abs_delta_ppm));
                            let shifts = m
                                .matched_shifts
                                .iter()
                                .map(|(exp, obs)| format!("{obs:.3} ({exp:.2})"))
                                .collect::<Vec<_>>()
                                .join(", ");
                            ui.monospace(shifts);
                            ui.end_row();
                        }
                    });
            });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nmr_dsp::{SyntheticPreset, fft_1d, generate_synthetic_fid};

    #[test]
    fn screen_state_detects_ethanol_in_cdcl3_library() {
        let fid = generate_synthetic_fid(SyntheticPreset::Ethanol, 8192, 500.0, 10.0, 4.5, 0.0, 42);
        let spec = fft_1d(&fid, true);
        let mut state = ScreenStudioState {
            ppm_tolerance: 0.12,
            min_coverage: 0.5,
            ..Default::default()
        };
        state.ensure_screened(1, &spec, SolventId::CdCl3);
        assert!(
            state
                .matches
                .iter()
                .any(|m| m.compound_name.to_ascii_lowercase().contains("ethanol")),
            "expected Ethanol signature match, got: {:?}",
            state
                .matches
                .iter()
                .map(|m| &m.compound_name)
                .collect::<Vec<_>>()
        );
    }
}

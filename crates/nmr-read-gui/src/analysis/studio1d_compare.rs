//! Multi-Spectrum Stacked, Overlaid & Slant-Waterfall 1D Comparison sub-mode
//! with normalization modes, `A - B` difference trace, and similarity metrics.

use super::studio1d::{draw_solvent_impurity_markers, impurity_tooltip_suffix};
use super::{CYAN, GOLD, MINT};
use crate::a11y;
use egui::{Color32, Ui};
use egui_plot::{HLine, HoverPosition, Legend, Line, LineStyle, Plot, PlotPoints};
use nmr_core::{Signal1D, SolventId};
use nmr_dsp::compare::{NormMode, difference_spectrum, normalize_signal, spectral_similarity};
use std::collections::BTreeSet;

const STACK_COLORS: &[Color32] = &[
    CYAN,
    Color32::from_rgb(255, 138, 101),
    MINT,
    Color32::from_rgb(186, 134, 252),
    Color32::from_rgb(240, 98, 146),
    GOLD,
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(super) enum CompareDisplayMode {
    Overlaid,
    #[default]
    Stacked,
    SlantWaterfall,
}

impl CompareDisplayMode {
    pub const ALL: [Self; 3] = [Self::Overlaid, Self::Stacked, Self::SlantWaterfall];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Overlaid => "Overlaid",
            Self::Stacked => "Stacked",
            Self::SlantWaterfall => "Slant / Waterfall",
        }
    }
}

/// Interactive multi-spectrum 1D comparison workspace state.
pub(super) struct CompareStudioState {
    pub selected_ids: BTreeSet<usize>,
    pub display_mode: CompareDisplayMode,
    pub norm_mode: NormMode,
    pub stack_offset_pct: f64,
    pub slant_ppm: f64,
    pub show_difference: bool,
    pub diff_a: Option<usize>,
    pub diff_b: Option<usize>,
}

impl Default for CompareStudioState {
    fn default() -> Self {
        Self {
            selected_ids: BTreeSet::new(),
            display_mode: CompareDisplayMode::Stacked,
            norm_mode: NormMode::MaxAbs,
            stack_offset_pct: 85.0,
            slant_ppm: 0.25,
            show_difference: false,
            diff_a: None,
            diff_b: None,
        }
    }
}

/// Candidate 1D frequency spectrum available for comparison.
pub(super) struct SpectrumCandidate<'a> {
    pub id: usize,
    pub label: String,
    pub signal: &'a Signal1D,
}

/// Normalized 1D spectrum trace ready for overlaid, stacked, or waterfall plotting.
pub(crate) struct NormalizedTrace {
    pub id: usize,
    pub label: String,
    pub signal: Signal1D,
    pub color: Color32,
}

impl CompareStudioState {
    pub fn show(
        &mut self,
        ui: &mut Ui,
        primary_id: usize,
        candidates: &[SpectrumCandidate<'_>],
        solvent: SolventId,
        overlay_enabled: bool,
    ) {
        if candidates.is_empty() {
            ui.label("No 1D frequency spectra available to compare.");
            return;
        }
        // Keep selection valid and auto-seed with primary + first secondary spectrum.
        let valid: BTreeSet<usize> = candidates.iter().map(|c| c.id).collect();
        self.selected_ids.retain(|id| valid.contains(id));
        if self.selected_ids.is_empty() {
            self.selected_ids.insert(primary_id);
            if let Some(second) = candidates.iter().find(|c| c.id != primary_id) {
                self.selected_ids.insert(second.id);
            }
        }

        self.show_controls(ui, candidates);

        let active: Vec<&SpectrumCandidate<'_>> = candidates
            .iter()
            .filter(|c| self.selected_ids.contains(&c.id))
            .collect();
        if active.is_empty() {
            ui.label("Select at least one spectrum above to compare.");
            return;
        }

        let normalized = build_normalized_traces(&active, self.norm_mode);
        let diff_pair = self.resolve_diff_pair(&normalized);
        self.show_plots(
            ui,
            primary_id,
            &normalized,
            diff_pair,
            solvent,
            overlay_enabled,
        );
    }

    fn show_controls(&mut self, ui: &mut Ui, candidates: &[SpectrumCandidate<'_>]) {
        ui.horizontal_wrapped(|ui| {
            ui.strong("Display:");
            for mode in CompareDisplayMode::ALL {
                ui.selectable_value(&mut self.display_mode, mode, mode.label());
            }
            ui.separator();
            ui.strong("Norm:");
            for (nm, label) in [
                (NormMode::Raw, "Raw"),
                (NormMode::MaxAbs, "Max = 1"),
                (NormMode::TotalArea, "Area"),
                (NormMode::NoiseSigma, "Noise σ"),
            ] {
                ui.selectable_value(&mut self.norm_mode, nm, label);
            }
            if self.display_mode != CompareDisplayMode::Overlaid {
                ui.add(
                    egui::Slider::new(&mut self.stack_offset_pct, 5.0..=200.0)
                        .suffix("%")
                        .text("Offset"),
                );
            }
            if self.display_mode == CompareDisplayMode::SlantWaterfall {
                ui.add(
                    egui::Slider::new(&mut self.slant_ppm, -1.5..=1.5)
                        .suffix(" ppm")
                        .text("Slant"),
                );
            }
        });
        ui.horizontal_wrapped(|ui| {
            ui.strong("Spectra:");
            for (idx, c) in candidates.iter().enumerate() {
                let mut on = self.selected_ids.contains(&c.id);
                let color = STACK_COLORS[idx % STACK_COLORS.len()];
                ui.colored_label(color, "●");
                if ui.checkbox(&mut on, &c.label).changed() {
                    if on {
                        self.selected_ids.insert(c.id);
                    } else {
                        self.selected_ids.remove(&c.id);
                    }
                }
            }
            ui.separator();
            ui.checkbox(&mut self.show_difference, "Show A − B Difference");
        });
    }

    fn resolve_diff_pair<'a>(
        &mut self,
        normalized: &'a [NormalizedTrace],
    ) -> Option<(&'a NormalizedTrace, &'a NormalizedTrace)> {
        if normalized.len() < 2 {
            return None;
        }
        let a_id = self
            .diff_a
            .filter(|id| normalized.iter().any(|x| x.id == *id))
            .unwrap_or(normalized[0].id);
        let b_id = self
            .diff_b
            .filter(|id| *id != a_id && normalized.iter().any(|x| x.id == *id))
            .unwrap_or_else(|| {
                normalized
                    .iter()
                    .find(|x| x.id != a_id)
                    .map_or(a_id, |x| x.id)
            });
        self.diff_a = Some(a_id);
        self.diff_b = Some(b_id);
        let a = normalized.iter().find(|x| x.id == a_id)?;
        let b = normalized.iter().find(|x| x.id == b_id)?;
        Some((a, b))
    }

    fn show_plots(
        &mut self,
        ui: &mut Ui,
        primary_id: usize,
        normalized: &[NormalizedTrace],
        diff_pair: Option<(&NormalizedTrace, &NormalizedTrace)>,
        solvent: SolventId,
        overlay_enabled: bool,
    ) {
        let mut diff_signal: Option<Result<Signal1D, String>> = None;
        if let Some((a, b)) = diff_pair {
            if let Ok(sim) = spectral_similarity(&a.signal, &b.signal) {
                ui.horizontal_wrapped(|ui| {
                    ui.colored_label(
                        MINT,
                        format!(
                            "Similarity ({} vs {}): Pearson r = {:.5}  ·  Cosine = {:.5}  ·  RMSE = {:.4e}",
                            a.label, b.label, sim.pearson_r, sim.cosine_sim, sim.rmse
                        ),
                    );
                });
            }
            if self.show_difference {
                diff_signal = Some(difference_spectrum(&a.signal, &b.signal));
            }
        }

        let max_amp = normalized
            .iter()
            .flat_map(|t| t.signal.data.iter().map(|c| c.re.abs()))
            .fold(0.0_f64, f64::max)
            .max(1e-12);
        let step_y = match self.display_mode {
            CompareDisplayMode::Overlaid => 0.0,
            CompareDisplayMode::Stacked | CompareDisplayMode::SlantWaterfall => {
                max_amp * (self.stack_offset_pct / 100.0)
            }
        };
        let step_x = if self.display_mode == CompareDisplayMode::SlantWaterfall {
            self.slant_ppm
        } else {
            0.0
        };

        let avail = ui.available_height();
        let has_diff = diff_signal.is_some();
        let main_h = if has_diff {
            (avail * 0.66).max(160.0)
        } else {
            avail.max(200.0)
        };
        let link_id = egui::Id::new(("compare_link_x", primary_id));
        let first_sig = &normalized[0].signal;

        let resp = Plot::new(("studio1d_compare_plot", primary_id))
            .height(main_h)
            .link_axis(link_id, [true, false])
            .link_cursor(link_id, [true, false])
            .legend(Legend::default())
            .x_axis_label(if has_diff { "" } else { "Chemical shift (ppm)" })
            .x_axis_formatter(|m, _| format!("{:.3}", -m.value))
            .label_formatter(move |pos| {
                let (HoverPosition::NearDataPoint { position, .. }
                | HoverPosition::Elsewhere { position }) = pos;
                let ppm = -position.x;
                let suffix = if overlay_enabled {
                    impurity_tooltip_suffix(first_sig, solvent, ppm)
                } else {
                    String::new()
                };
                Some(format!("{ppm:.5} ppm\n{:.5}{suffix}", position.y))
            })
            .show(ui, |p| {
                if overlay_enabled && self.display_mode != CompareDisplayMode::SlantWaterfall {
                    let top_total = max_amp + step_y * normalized.len().saturating_sub(1) as f64;
                    draw_solvent_impurity_markers(p, first_sig, solvent, top_total);
                }
                for (idx, trace) in normalized.iter().enumerate() {
                    let y_off = idx as f64 * step_y;
                    let x_shift = idx as f64 * step_x;
                    let n = trace.signal.len();
                    let stride = (n / 4096).max(1);
                    let ax = &trace.signal.meta.axis;
                    let pts: PlotPoints = (0..n)
                        .step_by(stride)
                        .map(|i| {
                            [
                                -(ax.index_to_ppm(i, n) + x_shift),
                                trace.signal.data[i].re + y_off,
                            ]
                        })
                        .collect();
                    p.line(Line::new(&trace.label, pts).color(trace.color).width(1.45));
                }
            });
        a11y::draw_focus_ring(ui, resp.response.rect, resp.response.has_focus());

        if let Some(res) = diff_signal {
            match res {
                Ok(diff) => {
                    let n = diff.len();
                    let stride = (n / 4096).max(1);
                    let ax = &diff.meta.axis;
                    let pts: PlotPoints = (0..n)
                        .step_by(stride)
                        .map(|i| [-ax.index_to_ppm(i, n), diff.data[i].re])
                        .collect();
                    let diff_h = ui.available_height().max(90.0);
                    let diff_resp = Plot::new(("studio1d_diff_plot", primary_id))
                        .height(diff_h)
                        .link_axis(link_id, [true, false])
                        .link_cursor(link_id, [true, false])
                        .x_axis_label("Chemical shift (ppm)")
                        .y_axis_label("A − B")
                        .x_axis_formatter(|m, _| format!("{:.3}", -m.value))
                        .show(ui, |p| {
                            p.hline(
                                HLine::new("Zero", 0.0)
                                    .color(Color32::from_gray(110))
                                    .style(LineStyle::dashed_dense()),
                            );
                            p.line(
                                Line::new("Difference (A − B)", pts)
                                    .color(Color32::from_rgb(239, 83, 80))
                                    .width(1.35),
                            );
                        });
                    a11y::draw_focus_ring(
                        ui,
                        diff_resp.response.rect,
                        diff_resp.response.has_focus(),
                    );
                }
                Err(e) => {
                    a11y::error_label(ui, &e);
                }
            }
        }
    }
}

pub(crate) fn build_normalized_traces(
    candidates: &[&SpectrumCandidate<'_>],
    norm_mode: NormMode,
) -> Vec<NormalizedTrace> {
    candidates
        .iter()
        .enumerate()
        .map(|(idx, c)| {
            let signal = normalize_signal(c.signal, norm_mode).unwrap_or_else(|_| c.signal.clone());
            NormalizedTrace {
                id: c.id,
                label: c.label.clone(),
                signal,
                color: STACK_COLORS[idx % STACK_COLORS.len()],
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use nmr_dsp::{SyntheticPreset, fft_1d, generate_synthetic_fid};

    #[test]
    fn compare_traces_normalize_and_compute_similarity() {
        let f1 = generate_synthetic_fid(SyntheticPreset::Ethanol, 1024, 500.0, 10.0, 5.0, 0.0, 1);
        let s1 = fft_1d(&f1, true);
        let mut s2 = s1.clone();
        for c in &mut s2.data {
            *c *= 3.5;
        }
        let c1 = SpectrumCandidate {
            id: 1,
            label: "A".into(),
            signal: &s1,
        };
        let c2 = SpectrumCandidate {
            id: 2,
            label: "B".into(),
            signal: &s2,
        };
        let norm = build_normalized_traces(&[&c1, &c2], NormMode::MaxAbs);
        let sim = spectral_similarity(&norm[0].signal, &norm[1].signal).unwrap();
        assert!((sim.pearson_r - 1.0).abs() < 1e-9);
        assert!(sim.rmse < 1e-9);
    }
}

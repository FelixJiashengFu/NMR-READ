//! Interactive Pivot & Drag Phasing + Hilbert Transform (`ht`) + Smart Solvent
//! Auto-Referencing (`sref`) sub-mode for `1D Studio`.

use super::studio1d::{draw_solvent_impurity_markers, impurity_tooltip_suffix, solvent_combo};
use super::{Action, CYAN, GOLD, MINT};
use crate::a11y;
use egui::{Color32, DragValue, Ui};
use egui_plot::{HoverPosition, Line, LineStyle, Plot, PlotPoints, VLine};
use nmr_core::{Signal1D, SolventId};
use nmr_dsp::solvents::detect_solvent_shift;
use nmr_dsp::{auto_phase_entropy, phase_correct};

/// Interactive phasing and solvent referencing workspace state.
pub(super) struct PhaseRefState {
    synced_node: Option<usize>,
    pub phi0_deg: f64,
    pub phi1_deg: f64,
    pub pivot_frac: f64,
    pub drag_phasing: bool,
    pub show_imag: bool,
    pub allow_ph1_auto: bool,
    pub ref_window_ppm: f64,
    pub status: String,
}

impl Default for PhaseRefState {
    fn default() -> Self {
        Self {
            synced_node: None,
            phi0_deg: 0.0,
            phi1_deg: 0.0,
            pivot_frac: 0.5,
            drag_phasing: false,
            show_imag: false,
            allow_ph1_auto: true,
            ref_window_ppm: 0.35,
            status: String::new(),
        }
    }
}

impl PhaseRefState {
    pub fn invalidate(&mut self) {
        self.status.clear();
    }

    pub fn sync_node(&mut self, node_id: usize) {
        if self.synced_node != Some(node_id) {
            self.synced_node = Some(node_id);
            self.phi0_deg = 0.0;
            self.phi1_deg = 0.0;
            self.pivot_frac = 0.5;
            self.status.clear();
        }
    }

    pub fn show(
        &mut self,
        ui: &mut Ui,
        node_id: usize,
        sig: &Signal1D,
        solvent: &mut SolventId,
        overlay_enabled: bool,
    ) -> Option<Action> {
        self.sync_node(node_id);
        let mut action = None;

        if sig.is_real_only() {
            ui.horizontal_wrapped(|ui| {
                a11y::status_banner(
                    ui,
                    ("phase_real_only", node_id),
                    GOLD,
                    "Real-only spectrum detected (imaginary channel is zero). Apply Hilbert transform (ht) before phasing.",
                );
                if a11y::action_button(ui, "Apply Hilbert (ht)").clicked() {
                    action = Some(Action::ApplyHilbert { node_id });
                }
            });
        } else {
            a11y::clear_live_region(ui, ("phase_real_only", node_id));
        }

        if let Some(a) = self.show_phase_controls(ui, node_id, sig) {
            action = Some(a);
        }
        if let Some(a) = self.show_sref_bar(ui, node_id, sig, solvent) {
            action = Some(a);
        }

        let preview = phase_correct(sig, self.phi0_deg, self.phi1_deg, self.pivot_frac);
        self.show_interactive_plot(ui, node_id, &preview, *solvent, overlay_enabled);

        if !self.status.is_empty() {
            a11y::status_banner(ui, ("phase_status", node_id), MINT, &self.status);
        }
        action
    }

    fn show_phase_controls(
        &mut self,
        ui: &mut Ui,
        node_id: usize,
        sig: &Signal1D,
    ) -> Option<Action> {
        let mut action = None;
        let pivot_ppm = pivot_frac_to_ppm(sig, self.pivot_frac);
        ui.horizontal_wrapped(|ui| {
            ui.strong("Live Phase:");
            ui.add(
                egui::Slider::new(&mut self.phi0_deg, -180.0..=180.0)
                    .suffix("°")
                    .text("PH0"),
            );
            ui.add(
                egui::Slider::new(&mut self.phi1_deg, -360.0..=360.0)
                    .suffix("°")
                    .text("PH1"),
            );
            ui.label(format!("Pivot {pivot_ppm:.3} ppm"));
            let drag_resp = ui.toggle_value(&mut self.drag_phasing, "Drag Phasing");
            a11y::accessible_tooltip(
                &drag_resp,
                "Drag horizontally on plot for PH0; hold Shift + drag for PH1. Click spectrum to move pivot.",
            );
            ui.checkbox(&mut self.show_imag, "Imag");
        });
        ui.horizontal_wrapped(|ui| {
            if a11y::action_button(ui, "Auto-Phase (Entropy)").clicked() {
                let (_, p0, p1) = auto_phase_entropy(sig, self.allow_ph1_auto);
                self.phi0_deg = p0;
                self.phi1_deg = p1;
                self.pivot_frac = 0.5;
                self.status = format!("Auto-phase estimate: PH0={p0:.2}°, PH1={p1:.2}°");
            }
            ui.checkbox(&mut self.allow_ph1_auto, "Allow PH1");
            if a11y::action_button(ui, "Reset 0/0").clicked() {
                self.phi0_deg = 0.0;
                self.phi1_deg = 0.0;
                self.status.clear();
            }
            let apply_resp = a11y::action_button(ui, "Apply to Workflow");
            a11y::accessible_tooltip(
                &apply_resp,
                "Add the preview as a new phase step on this output. Earlier processing stays intact.",
            );
            if apply_resp.clicked() {
                action = Some(Action::ApplyPhase {
                    node_id,
                    phi0_deg: self.phi0_deg,
                    phi1_deg: self.phi1_deg,
                    pivot_frac: self.pivot_frac,
                });
                self.phi0_deg = 0.0;
                self.phi1_deg = 0.0;
            }
        });
        action
    }

    fn show_sref_bar(
        &mut self,
        ui: &mut Ui,
        node_id: usize,
        sig: &Signal1D,
        solvent: &mut SolventId,
    ) -> Option<Action> {
        let mut action = None;
        let detected = detect_solvent_shift(sig, *solvent, self.ref_window_ppm);
        ui.horizontal_wrapped(|ui| {
            ui.strong("Smart Solvent Ref (sref):");
            solvent_combo(ui, ("phase_sref_solvent", node_id), solvent, true);
            ui.add(
                DragValue::new(&mut self.ref_window_ppm)
                    .range(0.05..=2.5)
                    .speed(0.01)
                    .prefix("±")
                    .suffix(" ppm"),
            );
            match &detected {
                Some(res) => {
                    ui.colored_label(
                        MINT,
                        format!(
                            "Found {:.4} → {:.3} ppm (Δ {:+.4} ppm, SNR {:.1})",
                            res.observed_ppm, res.target_ppm, res.delta_ppm, res.snr
                        ),
                    );
                }
                None => {
                    ui.weak("No solvent peak detected in window");
                }
            }
            if ui
                .add_enabled(detected.is_some(), egui::Button::new("Apply Solvent Ref"))
                .clicked()
            {
                action = Some(Action::ApplyAutoRef {
                    node_id,
                    solvent: solvent.display_name().to_string(),
                    search_window_ppm: self.ref_window_ppm,
                });
            }
        });
        action
    }

    fn show_interactive_plot(
        &mut self,
        ui: &mut Ui,
        node_id: usize,
        preview: &Signal1D,
        solvent: SolventId,
        overlay_enabled: bool,
    ) {
        let n = preview.len();
        if n < 2 {
            return;
        }
        let step = (n / 4096).max(1);
        let ax = &preview.meta.axis;
        let re_pts: PlotPoints = (0..n)
            .step_by(step)
            .map(|i| [-ax.index_to_ppm(i, n), preview.data[i].re])
            .collect();
        let im_pts: Option<PlotPoints> = self.show_imag.then(|| {
            (0..n)
                .step_by(step)
                .map(|i| [-ax.index_to_ppm(i, n), preview.data[i].im])
                .collect()
        });
        let top_y = preview.data.iter().map(|c| c.re).fold(0.0_f64, f64::max);
        let pivot_ppm = pivot_frac_to_ppm(preview, self.pivot_frac);
        let height = ui.available_height().max(220.0);

        let plot_resp = Plot::new(("studio1d_phase_plot", node_id))
            .height(height)
            .allow_drag(!self.drag_phasing)
            .x_axis_label("Chemical shift (ppm)")
            .x_axis_formatter(|m, _| format!("{:.3}", -m.value))
            .label_formatter(move |pos| {
                let (HoverPosition::NearDataPoint { position, .. }
                | HoverPosition::Elsewhere { position }) = pos;
                let ppm = -position.x;
                let suffix = if overlay_enabled {
                    impurity_tooltip_suffix(preview, solvent, ppm)
                } else {
                    String::new()
                };
                Some(format!("{ppm:.5} ppm\n{:.5}{suffix}", position.y))
            })
            .show(ui, |p| {
                if overlay_enabled {
                    draw_solvent_impurity_markers(p, preview, solvent, top_y);
                }
                p.line(Line::new("Phased Real", re_pts).color(CYAN).width(1.5));
                if let Some(im) = im_pts {
                    p.line(
                        Line::new("Phased Imag", im)
                            .color(Color32::from_rgb(0x81, 0xd4, 0xfa))
                            .style(LineStyle::dashed_dense())
                            .width(1.2),
                    );
                }
                p.vline(
                    VLine::new("Phase Pivot", -pivot_ppm)
                        .color(GOLD)
                        .style(LineStyle::dashed_dense())
                        .width(1.5),
                );
                let resp = p.response();
                if self.drag_phasing && resp.dragged() {
                    let (delta, shift) = p.ctx().input(|i| (i.pointer.delta(), i.modifiers.shift));
                    if shift {
                        self.phi1_deg =
                            (self.phi1_deg + f64::from(delta.x) * 0.6).clamp(-360.0, 360.0);
                    } else {
                        self.phi0_deg = ((self.phi0_deg + f64::from(delta.x) * 0.4 + 180.0)
                            .rem_euclid(360.0))
                            - 180.0;
                    }
                    p.ctx().request_repaint();
                } else if resp.clicked()
                    && let Some(coord) = p.pointer_coordinate()
                {
                    let clicked_ppm = -coord.x;
                    self.pivot_frac = ppm_to_pivot_frac(preview, clicked_ppm);
                }
            });
        a11y::draw_focus_ring(ui, plot_resp.response.rect, plot_resp.response.has_focus());
    }
}

pub(crate) fn pivot_frac_to_ppm(sig: &Signal1D, frac: f64) -> f64 {
    let n = sig.len().max(1);
    let idx = frac.clamp(0.0, 1.0) * (n - 1) as f64;
    sig.meta.axis.ppm_at(idx, n)
}

pub(crate) fn ppm_to_pivot_frac(sig: &Signal1D, ppm: f64) -> f64 {
    let n = sig.len();
    if n < 2 {
        return 0.5;
    }
    let first = sig.meta.axis.index_to_ppm(0, n);
    let step = sig.meta.axis.bin_width_ppm(n);
    if !step.is_finite() || step <= 0.0 {
        return 0.5;
    }
    (((first - ppm) / step) / (n - 1) as f64).clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use nmr_dsp::{SyntheticPreset, fft_1d, generate_synthetic_fid};

    #[test]
    fn pivot_ppm_and_fraction_roundtrip() {
        let fid = generate_synthetic_fid(SyntheticPreset::Ethanol, 512, 500.0, 10.0, 5.0, 0.0, 1);
        let spec = fft_1d(&fid, true);
        let ppm = pivot_frac_to_ppm(&spec, 0.25);
        let back = ppm_to_pivot_frac(&spec, ppm);
        assert!((back - 0.25).abs() < 1e-6);
    }
}

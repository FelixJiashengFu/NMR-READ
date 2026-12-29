//! Pseudo-2D Dynamics & Diffusion Studio (`Page::Dynamics`):
//! T1 Inversion/Saturation Recovery, T2 CPMG, DOSY Stejskal-Tanner curve fitting,
//! arrayed 1D trace preview, residual analysis, and 2D HR-DOSY pseudo-spectrum view.

use super::{Action, CYAN, GOLD, MINT};
use crate::a11y;
use crate::contours::{ContourCache, draw_cached_contours};
use crate::nodes::SyntheticPseudo2DKind;
use egui::{Color32, DragValue, Ui};
use egui_plot::{HLine, HoverPosition, Legend, Line, LineStyle, Plot, PlotPoints, Points, VLine};
use nmr_core::{
    AcquisitionParams, AxisMeta, Domain, DosySpectrum2D, DynamicsFitResult, DynamicsModel, Signal2D,
};
use nmr_dsp::contour::ContourOptions;
use nmr_dsp::relaxation::{analyze_pseudo_2d, build_dosy_2d_pseudo_spectrum};
use num_complex::Complex64;
use std::fmt::Write as _;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum DynamicsViewTab {
    #[default]
    CurvesAndSlices,
    Dosy2D,
}

/// Interactive state for `Page::Dynamics`.
pub(super) struct DynamicsState {
    pub selected_node: Option<usize>,
    pub model: DynamicsModel,
    pub half_window_bins: usize,
    pub manual_peaks: String,
    loop_time_s: String,
    pub selected_curve: usize,
    view_tab: DynamicsViewTab,
    pub log_d_min: f64,
    pub log_d_max: f64,
    cached_key: Option<(usize, DynamicsModel, usize, String, String)>,
    pub fit: Option<Result<DynamicsFitResult, String>>,
    dosy_cache_key: Option<(usize, u64, u64)>,
    pub dosy_2d: Option<Result<DosySpectrum2D, String>>,
    dosy_contours: ContourCache,
}

impl Default for DynamicsState {
    fn default() -> Self {
        Self {
            selected_node: None,
            model: DynamicsModel::T1InversionRecovery,
            half_window_bins: 2,
            manual_peaks: String::new(),
            loop_time_s: String::new(),
            selected_curve: 0,
            view_tab: DynamicsViewTab::CurvesAndSlices,
            log_d_min: -10.5,
            log_d_max: -8.0,
            cached_key: None,
            fit: None,
            dosy_cache_key: None,
            dosy_2d: None,
            dosy_contours: ContourCache::default(),
        }
    }
}

/// Candidate pseudo-2D source matrix available for dynamics fitting.
pub(super) struct DynamicsCandidate<'a> {
    pub id: usize,
    pub label: String,
    pub matrix: &'a Signal2D,
    pub is_pseudo_2d: bool,
}

impl DynamicsState {
    pub fn invalidate(&mut self) {
        self.cached_key = None;
        self.fit = None;
        self.dosy_cache_key = None;
        self.dosy_2d = None;
        self.dosy_contours.clear();
    }

    pub fn select_demo_model(&mut self, kind: SyntheticPseudo2DKind, node_id: usize) {
        self.selected_node = Some(node_id);
        self.model = match kind {
            SyntheticPseudo2DKind::T1InversionRecovery => DynamicsModel::T1InversionRecovery,
            SyntheticPseudo2DKind::T2Cpmg => DynamicsModel::T2Cpmg,
            SyntheticPseudo2DKind::Dosy => DynamicsModel::DosyBipolarLed,
        };
        self.view_tab = DynamicsViewTab::CurvesAndSlices;
        self.selected_curve = 0;
        self.invalidate();
    }

    pub fn show(
        &mut self,
        ui: &mut Ui,
        candidates: &[DynamicsCandidate<'_>],
        precomputed_fits: &[(usize, &DynamicsFitResult)],
    ) -> Option<Action> {
        let mut action = self.show_header_bar(ui, candidates);
        ui.separator();

        if candidates.is_empty() {
            ui.add_space(12.0);
            ui.heading("No pseudo-2D array loaded");
            ui.label(
                "Load a Bruker T1/T2/DOSY dataset (with vdlist/vclist/difflist) or click one of the built-in synthetic demos above.",
            );
            if !precomputed_fits.is_empty() {
                ui.add_space(8.0);
                for (id, fit) in precomputed_fits {
                    show_precomputed_summary(ui, *id, fit);
                }
            }
            return action;
        }

        if self
            .selected_node
            .is_none_or(|id| !candidates.iter().any(|c| c.id == id))
        {
            let preferred = candidates
                .iter()
                .find(|c| c.is_pseudo_2d)
                .unwrap_or(&candidates[0]);
            self.selected_node = Some(preferred.id);
            self.infer_model_from_matrix(preferred.matrix);
        }
        let sel_id = self.selected_node?;
        let active = candidates.iter().find(|c| c.id == sel_id)?;

        let model_action = self.show_fit_controls(ui, active);
        if model_action.is_some() {
            action = model_action;
        }

        match &self.fit {
            Some(Ok(fit)) => {
                a11y::clear_live_region(ui, ("dynamics_err", sel_id));
                let is_dosy = is_dosy_model(fit.model);
                if is_dosy {
                    ui.horizontal(|ui| {
                        ui.selectable_value(
                            &mut self.view_tab,
                            DynamicsViewTab::CurvesAndSlices,
                            "Decay Curves & Array",
                        );
                        ui.selectable_value(
                            &mut self.view_tab,
                            DynamicsViewTab::Dosy2D,
                            "2D HR-DOSY Pseudo-Spectrum",
                        );
                    });
                } else {
                    self.view_tab = DynamicsViewTab::CurvesAndSlices;
                }
                match self.view_tab {
                    DynamicsViewTab::CurvesAndSlices => {
                        let fit_clone = fit.clone();
                        self.show_curves_and_array(ui, sel_id, active.matrix, &fit_clone);
                    }
                    DynamicsViewTab::Dosy2D => {
                        let fit_clone = fit.clone();
                        self.show_dosy_2d_view(ui, sel_id, active.matrix, &fit_clone);
                    }
                }
            }
            Some(Err(err)) => {
                a11y::error_alert_banner(ui, ("dynamics_err", sel_id), err);
            }
            None => {}
        }

        action
    }

    fn show_header_bar(
        &mut self,
        ui: &mut Ui,
        candidates: &[DynamicsCandidate<'_>],
    ) -> Option<Action> {
        let mut action = None;
        ui.horizontal_wrapped(|ui| {
            ui.heading("Dynamics & DOSY Studio");
            ui.separator();
            if !candidates.is_empty() {
                let current_label = candidates
                    .iter()
                    .find(|c| Some(c.id) == self.selected_node)
                    .map_or("Select array...", |c| c.label.as_str());
                let prev = self.selected_node;
                a11y::labeled_combo_box(
                    ui,
                    "dynamics_source",
                    "Pseudo-2D dataset source",
                    current_label,
                    Some(240.0),
                    |ui| {
                        for c in candidates {
                            ui.selectable_value(&mut self.selected_node, Some(c.id), &c.label);
                        }
                    },
                );
                if self.selected_node != prev
                    && let Some(c) = candidates.iter().find(|c| Some(c.id) == self.selected_node)
                {
                    self.infer_model_from_matrix(c.matrix);
                    self.invalidate();
                }
            }
            ui.separator();
            ui.weak("Load Demo:");
            for (kind, label) in [
                (SyntheticPseudo2DKind::T1InversionRecovery, "T1 IR"),
                (SyntheticPseudo2DKind::T2Cpmg, "T2 CPMG"),
                (SyntheticPseudo2DKind::Dosy, "DOSY"),
            ] {
                if a11y::action_button(ui, label).clicked() {
                    action = Some(Action::LoadDynamicsDemo(kind));
                }
            }
        });
        action
    }

    fn show_fit_controls(&mut self, ui: &mut Ui, active: &DynamicsCandidate<'_>) -> Option<Action> {
        let mut download = None;
        ui.horizontal_wrapped(|ui| {
            ui.strong("Model:");
            for (m, label) in [
                (DynamicsModel::T1InversionRecovery, "T1-IR"),
                (DynamicsModel::T1SaturationRecovery, "T1-SR"),
                (DynamicsModel::T2Cpmg, "T2-CPMG"),
                (DynamicsModel::DosyMonopolar, "DOSY Mono"),
                (DynamicsModel::DosyBipolarLed, "DOSY LED"),
                (DynamicsModel::DosyDstebpgp3s, "DOSY DSTE"),
            ] {
                ui.selectable_value(&mut self.model, m, label);
            }
            ui.separator();
            ui.add(
                DragValue::new(&mut self.half_window_bins)
                    .range(0..=16)
                    .prefix("±")
                    .suffix(" bins"),
            );
            a11y::labeled_text_edit(
                ui,
                egui::TextEdit::singleline(&mut self.manual_peaks)
                    .desired_width(150.0)
                    .hint_text("Auto peaks (or ppm, ...)"),
                "Manual peak shifts in ppm",
            );
            if active
                .matrix
                .meta
                .pseudo_2d
                .as_ref()
                .is_some_and(|a| a.kind == nmr_core::Pseudo2DAxisKind::LoopCount)
            {
                ui.label("Seconds per loop");
                a11y::labeled_text_edit(
                    ui,
                    egui::TextEdit::singleline(&mut self.loop_time_s)
                        .desired_width(90.0)
                        .hint_text("required"),
                    "Calibrated duration per loop in seconds",
                );
            }
            self.ensure_fit(active.id, active.matrix);
            if let Some(Ok(fit)) = &self.fit
                && a11y::action_button(ui, "Export CSV").clicked()
            {
                download = Some(Action::Export(
                    "dynamics-fit.csv".into(),
                    dynamics_fit_to_csv(fit).into_bytes(),
                ));
            }
            if let Some(p2d) = &active.matrix.meta.pseudo_2d {
                ui.weak(format!("{} increments ({:?})", p2d.values.len(), p2d.kind));
            }
        });
        download
    }

    fn infer_model_from_matrix(&mut self, sig: &Signal2D) {
        self.loop_time_s.clear();
        if let Some(p2d) = &sig.meta.pseudo_2d {
            if let Some(seq) = p2d.dosy_sequence {
                self.model = match seq {
                    nmr_core::DosySequence::Monopolar => DynamicsModel::DosyMonopolar,
                    nmr_core::DosySequence::BipolarLed => DynamicsModel::DosyBipolarLed,
                    nmr_core::DosySequence::Dstebpgp3s => DynamicsModel::DosyDstebpgp3s,
                };
            } else if p2d.kind == nmr_core::Pseudo2DAxisKind::LoopCount {
                self.loop_time_s = p2d.tau_s.map(|v| v.to_string()).unwrap_or_default();
                self.model = DynamicsModel::T2Cpmg;
            } else if sig.meta.title.to_ascii_lowercase().contains("t2") {
                self.model = DynamicsModel::T2Cpmg;
            } else {
                self.model = DynamicsModel::T1InversionRecovery;
            }
        }
    }

    fn ensure_fit(&mut self, node_id: usize, sig: &Signal2D) {
        let key = (
            node_id,
            self.model,
            self.half_window_bins,
            self.manual_peaks.clone(),
            self.loop_time_s.clone(),
        );
        if self.cached_key.as_ref() == Some(&key) {
            return;
        }
        self.fit = Some(parse_ppm_list(&self.manual_peaks).and_then(|peaks| {
            let mut calibrated;
            let array = if sig
                .meta
                .pseudo_2d
                .as_ref()
                .is_some_and(|a| a.kind == nmr_core::Pseudo2DAxisKind::LoopCount)
            {
                let seconds =
                    self.loop_time_s.trim().parse::<f64>().map_err(|_| {
                        "Enter the measured number of seconds per loop.".to_string()
                    })?;
                calibrated = sig.clone();
                calibrated.meta.pseudo_2d.as_mut().unwrap().tau_s = Some(seconds);
                &calibrated
            } else {
                sig
            };
            analyze_pseudo_2d(array, self.model, &peaks, self.half_window_bins)
        }));
        self.cached_key = Some(key);
        self.dosy_cache_key = None;
        self.dosy_2d = None;
        self.dosy_contours.clear();
    }

    #[expect(
        clippy::too_many_lines,
        reason = "Existing Studio view couples drawing, interaction and accessibility"
    )]
    fn show_curves_and_array(
        &mut self,
        ui: &mut Ui,
        node_id: usize,
        sig: &Signal2D,
        fit: &DynamicsFitResult,
    ) {
        if fit.curves.is_empty() {
            ui.weak("No peaks fitted.");
            return;
        }
        self.selected_curve = self.selected_curve.min(fit.curves.len() - 1);
        let curve = &fit.curves[self.selected_curve];
        let avail_h = ui.available_height();
        let plot_h = (avail_h * 0.56).clamp(180.0, 360.0);

        ui.columns(2, |cols| {
            // Left: stacked arrayed 1D F2 slices
            cols[0].strong("Arrayed 1D Slices (click peak markers to inspect)");
            let n = sig.cols;
            let stride = (n / 1024).max(1);
            let ax = &sig.meta.axis;
            let max_amp = sig
                .data
                .iter()
                .map(|c| c.re.abs())
                .fold(0.0_f64, f64::max)
                .max(1e-12);
            let row_step = (sig.rows / 16).max(1);
            let offset_step = max_amp * 0.16;

            Plot::new(("dyn_array_plot", node_id))
                .height(plot_h)
                .x_axis_label("F2 Chemical shift (ppm)")
                .x_axis_formatter(|m, _| format!("{:.2}", -m.value))
                .show(&mut cols[0], |p| {
                    for (draw_idx, r) in (0..sig.rows).step_by(row_step).enumerate() {
                        let y_off = draw_idx as f64 * offset_step;
                        let t = r as f32 / sig.rows.max(1) as f32;
                        let color = Color32::from_rgb(
                            (80.0 + 165.0 * t) as u8,
                            (205.0 - 80.0 * t) as u8,
                            (245.0 - 110.0 * t) as u8,
                        );
                        let row = sig.row(r);
                        let pts: PlotPoints = (0..n)
                            .step_by(stride)
                            .map(|c| [-ax.index_to_ppm(c, n), row[c].re + y_off])
                            .collect();
                        p.line(
                            Line::new(format!("Slice {}", r + 1), pts)
                                .color(color)
                                .width(1.2),
                        );
                    }
                    for (idx, c) in fit.curves.iter().enumerate() {
                        let color = if idx == self.selected_curve {
                            GOLD
                        } else {
                            MINT
                        };
                        p.vline(
                            VLine::new(format!("{:.3} ppm", c.ppm), -c.ppm)
                                .color(color)
                                .style(LineStyle::dashed_dense()),
                        );
                    }
                });

            // Right: decay curve + residual
            let param_name = if is_dosy_model(fit.model) {
                "D"
            } else if fit.model == DynamicsModel::T2Cpmg {
                "T2"
            } else {
                "T1"
            };
            cols[1].horizontal_wrapped(|ui| {
                ui.colored_label(
                    MINT,
                    egui::RichText::new(format!(
                        "{:.3} ppm · {param_name} = {:.4e} ± {:.2e} {} (R² = {:.5})",
                        curve.ppm,
                        curve.primary_value,
                        curve.primary_error,
                        fit.primary_unit,
                        curve.r_squared
                    ))
                    .strong(),
                );
            });
            let obs: PlotPoints = curve
                .x_values
                .iter()
                .zip(curve.y_observed.iter())
                .map(|(&x, &y)| [x, y])
                .collect();
            let fitted: PlotPoints = curve
                .x_values
                .iter()
                .zip(curve.y_fitted.iter())
                .map(|(&x, &y)| [x, y])
                .collect();
            let resid: PlotPoints = curve
                .x_values
                .iter()
                .zip(curve.y_observed.iter().zip(curve.y_fitted.iter()))
                .map(|(&x, (&yo, &yf))| [x, yo - yf])
                .collect();
            let x_label = if is_dosy_model(fit.model) {
                "Stejskal-Tanner b-factor (s/m²)"
            } else {
                "Delay time (s)"
            };
            let fit_h = plot_h * 0.72;
            let res_h = (plot_h * 0.25).max(52.0);
            let link_id = egui::Id::new(("dyn_fit_link", node_id));

            Plot::new(("dyn_curve_plot", node_id))
                .height(fit_h)
                .link_axis(link_id, [true, false])
                .legend(Legend::default())
                .y_axis_label("Intensity")
                .show(&mut cols[1], |p| {
                    p.points(Points::new("Observed", obs).color(GOLD).radius(4.5));
                    p.line(Line::new("Fitted", fitted).color(CYAN).width(1.8));
                });
            Plot::new(("dyn_resid_plot", node_id))
                .height(res_h)
                .link_axis(link_id, [true, false])
                .x_axis_label(x_label)
                .y_axis_label("Res")
                .show(&mut cols[1], |p| {
                    p.hline(HLine::new("0", 0.0).color(Color32::from_gray(110)));
                    p.line(
                        Line::new("Residual", resid)
                            .color(Color32::from_rgb(239, 83, 80))
                            .width(1.3),
                    );
                });
        });

        ui.separator();
        egui::ScrollArea::both()
            .auto_shrink([false, false])
            .show(ui, |ui| {
                egui::Grid::new(("dyn_table", node_id))
                    .striped(true)
                    .spacing([14.0, 5.0])
                    .show(ui, |ui| {
                        for h in [
                            "Peak (ppm)",
                            "Label",
                            &format!("Value ({})", fit.primary_unit),
                            "± 1σ Error",
                            "Amplitude",
                            "Secondary",
                            "R²",
                            "RMSE",
                        ] {
                            ui.strong(h);
                        }
                        ui.end_row();
                        for (idx, c) in fit.curves.iter().enumerate() {
                            if ui
                                .selectable_label(
                                    idx == self.selected_curve,
                                    format!("{:.4}", c.ppm),
                                )
                                .clicked()
                            {
                                self.selected_curve = idx;
                            }
                            ui.label(c.label.as_deref().unwrap_or("—"));
                            ui.monospace(format!("{:.4e}", c.primary_value));
                            ui.monospace(format!("{:.2e}", c.primary_error));
                            ui.monospace(format!("{:.4e}", c.amplitude));
                            ui.monospace(
                                c.secondary_param
                                    .map_or_else(|| "—".into(), |v| format!("{v:.4}")),
                            );
                            ui.colored_label(MINT, format!("{:.5}", c.r_squared));
                            ui.monospace(format!("{:.3e}", c.rmse));
                            ui.end_row();
                        }
                    });
            });
    }

    fn show_dosy_2d_view(
        &mut self,
        ui: &mut Ui,
        node_id: usize,
        sig: &Signal2D,
        fit: &DynamicsFitResult,
    ) {
        ui.horizontal_wrapped(|ui| {
            ui.strong("log10(D [m²/s]) Range:");
            ui.add(
                DragValue::new(&mut self.log_d_min)
                    .range(-13.0..=-6.0)
                    .speed(0.1)
                    .prefix("Min "),
            );
            ui.add(
                DragValue::new(&mut self.log_d_max)
                    .range(-12.0..=-5.0)
                    .speed(0.1)
                    .prefix("Max "),
            );
            if self.log_d_max <= self.log_d_min + 0.2 {
                self.log_d_max = self.log_d_min + 1.0;
            }
        });
        let key = (node_id, self.log_d_min.to_bits(), self.log_d_max.to_bits());
        if self.dosy_cache_key != Some(key) {
            self.dosy_2d = Some(build_dosy_2d_pseudo_spectrum(
                sig,
                fit,
                self.log_d_min,
                self.log_d_max,
                80,
            ));
            self.dosy_cache_key = Some(key);
            self.dosy_contours.clear();
        }
        match &self.dosy_2d {
            Some(Ok(dosy)) => {
                let pseudo_sig = dosy_to_signal2d(dosy, sig);
                let opts = ContourOptions {
                    base_fraction: 0.06,
                    level_factor: 1.45,
                    num_levels: 10,
                    positive: true,
                    negative: false,
                    use_magnitude: true,
                };
                let height = ui.available_height().max(240.0);
                let res = self.dosy_contours.get_or_build(node_id, &pseudo_sig, opts);
                match res {
                    Ok(cached) => {
                        Plot::new(("dosy_2d_pseudo", node_id))
                            .height(height)
                            .x_axis_label(format!("F2 {} (ppm)", sig.meta.axis.nucleus))
                            .y_axis_label("log10(D [m²/s])")
                            .x_axis_formatter(|m, _| format!("{:.2}", -m.value))
                            .y_axis_formatter(|m, _| format!("{:.2}", -m.value))
                            .label_formatter(|pos| {
                                let (HoverPosition::NearDataPoint { position, .. }
                                | HoverPosition::Elsewhere { position }) = pos;
                                let log_d = -position.y;
                                Some(format!(
                                    "F2  {:.3} ppm\nlog10(D)  {log_d:.2}  (D = {:.2e} m²/s)",
                                    -position.x,
                                    10.0_f64.powf(log_d)
                                ))
                            })
                            .show(ui, |p| {
                                draw_cached_contours(p, cached, "DOSY");
                            });
                    }
                    Err(e) => {
                        a11y::error_label(ui, e);
                    }
                }
            }
            Some(Err(e)) => {
                a11y::error_label(ui, e);
            }
            None => {}
        }
    }
}

fn is_dosy_model(model: DynamicsModel) -> bool {
    matches!(
        model,
        DynamicsModel::DosyMonopolar
            | DynamicsModel::DosyBipolarLed
            | DynamicsModel::DosyDstebpgp3s
    )
}

fn parse_ppm_list(text: &str) -> Result<Vec<f64>, String> {
    let peaks: Vec<f64> = text
        .split([',', ';', ' '])
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| {
            s.parse::<f64>()
                .ok()
                .filter(|x| x.is_finite())
                .ok_or_else(|| {
                    format!("Invalid ppm value '{s}'. Clear the field for automatic picking.")
                })
        })
        .collect::<Result<_, _>>()?;
    if peaks.is_empty() && !text.trim().is_empty() {
        return Err("Enter a peak shift or clear the field for automatic picking.".into());
    }
    Ok(peaks)
}

/// Wrap a [`DosySpectrum2D`] into a [`Signal2D`] so it can reuse the shared Marching Squares contour renderer.
pub(crate) fn dosy_to_signal2d(dosy: &DosySpectrum2D, source: &Signal2D) -> Signal2D {
    let rows = dosy.rows.max(1);
    let cols = dosy.cols.max(1);
    let log_lo = dosy.log10_d_axis.first().copied().unwrap_or(-10.5);
    let log_hi = dosy.log10_d_axis.last().copied().unwrap_or(-8.0);
    let span = (log_hi - log_lo).abs();
    // Reverse rows so index 0 sits at the top (high log10(D)) matching AxisMeta descending order.
    let mut data = vec![Complex64::new(0.0, 0.0); rows * cols];
    for r in 0..rows {
        let src_r = rows - 1 - r;
        for c in 0..cols {
            let v = dosy.matrix.get(src_r * cols + c).copied().unwrap_or(0.0);
            data[r * cols + c] = Complex64::new(v, 0.0);
        }
    }
    let f1_axis = AxisMeta {
        nucleus: "log10(D)".into(),
        spectrometer_freq_mhz: 1.0,
        spectral_width_hz: span * rows as f64 / (rows.saturating_sub(1).max(1)) as f64,
        offset_ppm: Some(log_hi),
        carrier_ppm: 0.5 * (log_lo + log_hi),
    };
    let meta = AcquisitionParams {
        title: format!("{} · 2D DOSY", source.meta.title),
        axis: source.meta.axis.clone(),
        indirect_axis: Some(f1_axis),
        ..Default::default()
    };
    Signal2D::new(rows, cols, data, Domain::Frequency, Domain::Frequency, meta)
}

pub(crate) fn dynamics_fit_to_csv(fit: &DynamicsFitResult) -> String {
    let mut out = format!(
        "ppm,label,primary_{},primary_error,amplitude,secondary,r_squared,rmse\n",
        fit.primary_unit.replace('/', "_")
    );
    for c in &fit.curves {
        let lbl = c.label.as_deref().unwrap_or("");
        let sec = c
            .secondary_param
            .map_or(String::new(), |v| format!("{v:.6}"));
        let _ = writeln!(
            out,
            "{:.6},{lbl},{:.6e},{:.6e},{:.6e},{sec},{:.6},{:.6e}",
            c.ppm, c.primary_value, c.primary_error, c.amplitude, c.r_squared, c.rmse
        );
    }
    out
}

fn show_precomputed_summary(ui: &mut Ui, id: usize, fit: &DynamicsFitResult) {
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

#[cfg(test)]
mod tests {
    use super::*;
    use nmr_dsp::relaxation::{generate_synthetic_dosy_array, generate_synthetic_t1_array};

    #[test]
    fn dynamics_state_fits_t1_and_builds_2d_dosy_contours() {
        let t1 = generate_synthetic_t1_array();
        let mut state = DynamicsState::default();
        state.ensure_fit(1, &t1);
        let fit = state.fit.as_ref().unwrap().as_ref().unwrap();
        assert!(!fit.curves.is_empty());
        assert!(fit.curves[0].r_squared > 0.98);
        assert!(dynamics_fit_to_csv(fit).contains("r_squared"));

        let dosy_arr = generate_synthetic_dosy_array();
        state.select_demo_model(SyntheticPseudo2DKind::Dosy, 2);
        state.ensure_fit(2, &dosy_arr);
        let dosy_fit = state.fit.as_ref().unwrap().as_ref().unwrap();
        let spec_2d = build_dosy_2d_pseudo_spectrum(&dosy_arr, dosy_fit, -10.5, -8.0, 32).unwrap();
        let wrapped = dosy_to_signal2d(&spec_2d, &dosy_arr);
        assert_eq!(wrapped.rows, 32);
        assert_eq!(wrapped.cols, dosy_arr.cols);
    }
}

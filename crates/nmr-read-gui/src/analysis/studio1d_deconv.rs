//! Global Spectral Deconvolution (GSD) + Lorentzian/Gaussian/Pseudo-Voigt line fitting
//! and Automated Multiplet Analysis (brackets, J-coupling tree, ACS/RSC/Angewandte copy)
//! for `1D Studio > Multiplets & GSD`.

use super::studio1d::{draw_solvent_impurity_markers, impurity_tooltip_suffix};
use super::{Action, CYAN, GOLD, MINT};
use crate::a11y;
use egui::{Color32, DragValue, Ui};
use egui_plot::{HLine, HoverPosition, Legend, Line, LineStyle, Plot, PlotPoint, PlotPoints, Text};
use nmr_core::{
    DeconvResult, FittedPeak, JournalFormat, JournalStyle, LineshapeKind, Multiplet,
    MultipletReport, Signal1D, SolventId,
};
use nmr_dsp::deconv::{GsdOptions, deconvolve_1d};
use nmr_dsp::multiplet::{MultipletOptions, analyze_multiplets, format_multiplet_report};
use nmr_io::{export_deconv_csv, export_multiplets_csv};

const COMP_PALETTE: &[Color32] = &[
    Color32::from_rgb(102, 187, 106),
    Color32::from_rgb(186, 104, 200),
    Color32::from_rgb(255, 138, 101),
    Color32::from_rgb(240, 98, 146),
    Color32::from_rgb(77, 208, 225),
    Color32::from_rgb(255, 213, 79),
];

/// Interactive GSD line-fitting and multiplet characterization state.
pub(super) struct DeconvMultipletState {
    pub gsd_opts: GsdOptions,
    pub mult_opts: MultipletOptions,
    pub journal_style: JournalStyle,
    pub journal_format: JournalFormat,
    pub show_sum: bool,
    pub show_components: bool,
    pub show_brackets: bool,
    cached_node: Option<usize>,
    pub deconv: Option<Result<DeconvResult, String>>,
    pub multiplets: Vec<Multiplet>,
    pub report: Option<MultipletReport>,
    pub copy_notice: String,
}

impl Default for DeconvMultipletState {
    fn default() -> Self {
        Self {
            gsd_opts: GsdOptions::default(),
            mult_opts: MultipletOptions::default(),
            journal_style: JournalStyle::Acs,
            journal_format: JournalFormat::PlainText,
            show_sum: true,
            show_components: true,
            show_brackets: true,
            cached_node: None,
            deconv: None,
            multiplets: Vec::new(),
            report: None,
            copy_notice: String::new(),
        }
    }
}

impl DeconvMultipletState {
    pub fn invalidate(&mut self) {
        self.deconv = None;
        self.multiplets.clear();
        self.report = None;
        self.copy_notice.clear();
    }

    pub fn run_fit(&mut self, node_id: usize, sig: &Signal1D, solvent: SolventId) {
        self.cached_node = Some(node_id);
        let res = deconvolve_1d(sig, &self.gsd_opts);
        match &res {
            Ok(d) => {
                self.multiplets = analyze_multiplets(sig, &d.peaks, None, &self.mult_opts);
                self.rebuild_report(sig, solvent);
            }
            Err(_) => {
                self.multiplets.clear();
                self.report = None;
            }
        }
        self.deconv = Some(res);
    }

    pub fn rebuild_report(&mut self, sig: &Signal1D, solvent: SolventId) {
        self.report = Some(format_multiplet_report(
            &self.multiplets,
            &sig.meta.axis.nucleus,
            sig.meta.axis.spectrometer_freq_mhz,
            Some(solvent.display_name()),
            self.journal_style,
            self.journal_format,
        ));
    }

    pub fn show(
        &mut self,
        ui: &mut Ui,
        node_id: usize,
        sig: &Signal1D,
        solvent: SolventId,
        overlay_enabled: bool,
        auto_run: bool,
    ) -> Option<Action> {
        if self.cached_node != Some(node_id) {
            self.invalidate();
            self.cached_node = Some(node_id);
        }
        if (self.deconv.is_none() && sig.len() <= 32768) || auto_run {
            self.run_fit(node_id, sig, solvent);
        }

        let mut action = self.show_controls(ui, node_id, sig, solvent);

        match &self.deconv {
            Some(Ok(result)) => {
                a11y::clear_live_region(ui, ("gsd_err", node_id));
                self.show_fit_plots(ui, node_id, sig, result, solvent, overlay_enabled);
                if let Some(a) = self.show_multiplet_section(ui, node_id, sig, solvent) {
                    action = Some(a);
                }
            }
            Some(Err(err)) => {
                a11y::error_alert_banner(ui, ("gsd_err", node_id), err);
            }
            None => {
                ui.label("Click 'Run GSD Fit' to deconvolve peaks and extract J-couplings.");
            }
        }
        action
    }

    fn show_controls(
        &mut self,
        ui: &mut Ui,
        node_id: usize,
        sig: &Signal1D,
        solvent: SolventId,
    ) -> Option<Action> {
        let mut download = None;
        let mut rerun = false;
        ui.horizontal_wrapped(|ui| {
            if a11y::action_button(ui, "Run GSD Fit").clicked() {
                rerun = true;
            }
            for (kind, name) in [
                (LineshapeKind::PseudoVoigt, "Pseudo-Voigt"),
                (LineshapeKind::Lorentzian, "Lorentzian"),
                (LineshapeKind::Gaussian, "Gaussian"),
            ] {
                if ui
                    .selectable_value(&mut self.gsd_opts.lineshape, kind, name)
                    .changed()
                {
                    rerun = true;
                }
            }
            ui.add(
                DragValue::new(&mut self.gsd_opts.snr_threshold)
                    .range(1.0..=500.0)
                    .speed(0.2)
                    .prefix("SNR ≥ "),
            );
            ui.checkbox(&mut self.gsd_opts.detect_shoulders, "Shoulders");
            ui.add(
                DragValue::new(&mut self.gsd_opts.max_peaks)
                    .range(4..=512)
                    .prefix("Max "),
            );
            ui.separator();
            ui.checkbox(&mut self.show_sum, "Sum");
            ui.checkbox(&mut self.show_components, "Components");
            ui.checkbox(&mut self.show_brackets, "Brackets");
        });
        if rerun {
            self.run_fit(node_id, sig, solvent);
        }
        if let Some(Ok(d)) = &self.deconv {
            ui.horizontal_wrapped(|ui| {
                ui.colored_label(
                    MINT,
                    format!(
                        "{} fitted peaks  ·  R² = {:.5}  ·  RMSE = {:.4e}  ·  χ²ν = {:.2}  ·  {} LM iters",
                        d.peaks.len(),
                        d.r_squared,
                        d.rmse,
                        d.reduced_chi2,
                        d.iterations
                    ),
                );
                if a11y::action_button(ui, "Export Deconv CSV").clicked() {
                    download = Some(Action::Export(
                        "deconvolution.csv".into(),
                        export_deconv_csv(d).into_bytes(),
                    ));
                }
            });
        }
        download
    }

    fn show_fit_plots(
        &self,
        ui: &mut Ui,
        node_id: usize,
        sig: &Signal1D,
        deconv: &DeconvResult,
        solvent: SolventId,
        overlay_enabled: bool,
    ) {
        let n = sig.len();
        if n < 2 {
            return;
        }
        let step = (n / 4096).max(1);
        let ax = &sig.meta.axis;
        let obs_pts: PlotPoints = (0..n)
            .step_by(step)
            .map(|i| [-ax.index_to_ppm(i, n), sig.data[i].re])
            .collect();
        let sum_pts: PlotPoints = (0..deconv.sum_curve.len().min(n))
            .step_by(step)
            .map(|i| [-ax.index_to_ppm(i, n), deconv.sum_curve[i]])
            .collect();
        let res_pts: PlotPoints = (0..deconv.residual.len().min(n))
            .step_by(step)
            .map(|i| [-ax.index_to_ppm(i, n), deconv.residual[i]])
            .collect();

        let top_y = sig.data.iter().map(|c| c.re).fold(0.0_f64, f64::max);
        let avail_h = ui.available_height();
        let main_h = (avail_h * 0.40).clamp(150.0, 320.0);
        let resid_h = (avail_h * 0.14).clamp(64.0, 110.0);
        let link_id = egui::Id::new(("gsd_link_axis", node_id));

        let main_resp = Plot::new(("gsd_main_plot", node_id))
            .height(main_h)
            .link_axis(link_id, [true, false])
            .link_cursor(link_id, [true, false])
            .legend(Legend::default())
            .x_axis_label("")
            .x_axis_formatter(|m, _| format!("{:.3}", -m.value))
            .label_formatter(move |pos| {
                let (HoverPosition::NearDataPoint { position, .. }
                | HoverPosition::Elsewhere { position }) = pos;
                let ppm = -position.x;
                let suffix = if overlay_enabled {
                    impurity_tooltip_suffix(sig, solvent, ppm)
                } else {
                    String::new()
                };
                Some(format!("{ppm:.5} ppm\n{:.5}{suffix}", position.y))
            })
            .show(ui, |p| {
                if overlay_enabled {
                    draw_solvent_impurity_markers(p, sig, solvent, top_y);
                }
                p.line(Line::new("Observed", obs_pts).color(CYAN).width(1.5));
                if self.show_components {
                    draw_component_curves(p, &deconv.peaks);
                }
                if self.show_sum && deconv.sum_curve.len() == n {
                    p.line(
                        Line::new("Fitted Sum", sum_pts)
                            .color(GOLD)
                            .style(LineStyle::dashed_dense())
                            .width(1.6),
                    );
                }
                if self.show_brackets {
                    draw_multiplet_brackets(p, &self.multiplets, top_y);
                }
            });
        a11y::draw_focus_ring(ui, main_resp.response.rect, main_resp.response.has_focus());

        let resid_resp = Plot::new(("gsd_residual_plot", node_id))
            .height(resid_h)
            .link_axis(link_id, [true, false])
            .link_cursor(link_id, [true, false])
            .x_axis_label("Chemical shift (ppm)")
            .y_axis_label("Residual")
            .x_axis_formatter(|m, _| format!("{:.3}", -m.value))
            .label_formatter(|pos| {
                let (HoverPosition::NearDataPoint { position, .. }
                | HoverPosition::Elsewhere { position }) = pos;
                Some(format!("{:.5} ppm\nRes {:.4e}", -position.x, position.y))
            })
            .show(ui, |p| {
                p.hline(
                    HLine::new("Zero", 0.0)
                        .color(Color32::from_gray(110))
                        .style(LineStyle::dashed_dense()),
                );
                p.line(
                    Line::new("Residual (Obs − Fit)", res_pts)
                        .color(Color32::from_rgb(239, 83, 80))
                        .width(1.2),
                );
            });
        a11y::draw_focus_ring(
            ui,
            resid_resp.response.rect,
            resid_resp.response.has_focus(),
        );
    }

    fn show_multiplet_section(
        &mut self,
        ui: &mut Ui,
        node_id: usize,
        sig: &Signal1D,
        solvent: SolventId,
    ) -> Option<Action> {
        let mut download = None;
        let mut reanalyze = false;
        let mut reformat = false;

        ui.separator();
        ui.horizontal_wrapped(|ui| {
            ui.strong(format!("Multiplets ({})", self.multiplets.len()));
            if ui
                .add(
                    DragValue::new(&mut self.mult_opts.max_j_hz)
                        .range(2.0..=40.0)
                        .speed(0.2)
                        .prefix("Max J ")
                        .suffix(" Hz"),
                )
                .changed()
            {
                reanalyze = true;
            }
            ui.separator();
            for (st, name) in [
                (JournalStyle::Acs, "ACS"),
                (JournalStyle::Rsc, "RSC"),
                (JournalStyle::Angewandte, "Angewandte"),
                (JournalStyle::Nature, "Nature"),
            ] {
                if ui
                    .selectable_value(&mut self.journal_style, st, name)
                    .changed()
                {
                    reformat = true;
                }
            }
            ui.separator();
            for (fmt, name) in [
                (JournalFormat::PlainText, "Text"),
                (JournalFormat::Markdown, "Markdown"),
                (JournalFormat::Latex, "LaTeX"),
            ] {
                if ui
                    .selectable_value(&mut self.journal_format, fmt, name)
                    .changed()
                {
                    reformat = true;
                }
            }
            if let Some(rep) = &self.report
                && a11y::action_button(ui, "Copy Journal String").clicked()
            {
                ui.ctx().copy_text(rep.text.clone());
                self.copy_notice = format!(
                    "Copied {:?} multiplet string to clipboard",
                    self.journal_style
                );
            }
            if !self.multiplets.is_empty() && a11y::action_button(ui, "Export CSV").clicked() {
                download = Some(Action::Export(
                    "multiplets.csv".into(),
                    export_multiplets_csv(&self.multiplets).into_bytes(),
                ));
            }
        });

        if reanalyze && let Some(Ok(d)) = &self.deconv {
            self.multiplets = analyze_multiplets(sig, &d.peaks, None, &self.mult_opts);
            reformat = true;
        }
        if reformat {
            self.rebuild_report(sig, solvent);
        }

        if !self.copy_notice.is_empty() {
            a11y::status_banner(ui, ("mult_copy", node_id), MINT, &self.copy_notice);
        }
        if let Some(rep) = &self.report {
            let mut preview = rep.text.clone();
            a11y::labeled_text_edit(
                ui,
                egui::TextEdit::multiline(&mut preview)
                    .desired_rows(2)
                    .desired_width(f32::INFINITY)
                    .font(egui::TextStyle::Monospace),
                "Formatted journal multiplet text",
            );
        }

        if self.multiplets.is_empty() {
            return download;
        }
        let mut label_edited = false;
        egui::ScrollArea::both()
            .auto_shrink([false, false])
            .show(ui, |ui| {
                egui::Grid::new(("multiplet_table", node_id))
                    .striped(true)
                    .spacing([14.0, 5.0])
                    .show(ui, |ui| {
                        for h in [
                            "Label",
                            "δ (ppm)",
                            "Range (ppm)",
                            "Mult",
                            "J-Coupling Tree (Hz)",
                            "Rel H",
                            "Lines",
                        ] {
                            ui.strong(h);
                        }
                        ui.end_row();
                        for (idx, m) in self.multiplets.iter_mut().enumerate() {
                            let lbl = m.label.get_or_insert_with(|| format!("M{}", idx + 1));
                            label_edited |= a11y::labeled_text_edit(
                                ui,
                                egui::TextEdit::singleline(lbl).desired_width(72.0),
                                format!("Multiplet label {}", idx + 1),
                            )
                            .changed();
                            ui.monospace(format!("{:.3}", m.center_ppm));
                            ui.monospace(format!("{:.3}–{:.3}", m.ppm_high, m.ppm_low));
                            ui.colored_label(MINT, egui::RichText::new(&m.multiplicity).strong());
                            let j_tree = if m.couplings.is_empty() {
                                "—".into()
                            } else {
                                m.couplings
                                    .iter()
                                    .map(|c| format!("{} ({:.2} Hz)", c.multiplicity, c.j_hz))
                                    .collect::<Vec<_>>()
                                    .join(" × ")
                            };
                            ui.monospace(j_tree);
                            ui.monospace(format!("{:.2}", m.normalized_integral));
                            ui.label(m.peak_ppms.len().to_string());
                            ui.end_row();
                        }
                    });
            });
        if label_edited {
            self.rebuild_report(sig, solvent);
        }
        download
    }
}

/// Evaluate and draw up to 32 strongest fitted peak bell curves on the GSD plot.
fn draw_component_curves(p: &mut egui_plot::PlotUi<'_>, peaks: &[FittedPeak]) {
    let mut ranked: Vec<(usize, &FittedPeak)> = peaks.iter().enumerate().collect();
    ranked.sort_by(|a, b| b.1.height.abs().total_cmp(&a.1.height.abs()));
    for (rank, (idx, pk)) in ranked.into_iter().take(32).enumerate() {
        let half_span = (pk.fwhm_ppm.abs() * 6.0).max(0.015);
        let samples = 48usize;
        let pts: PlotPoints = (0..=samples)
            .map(|k| {
                let t = (k as f64 / samples as f64) * 2.0 - 1.0;
                let ppm = pk.ppm + t * half_span;
                [-ppm, pk.evaluate_at_ppm(ppm)]
            })
            .collect();
        let color = COMP_PALETTE[rank % COMP_PALETTE.len()].gamma_multiply(0.8);
        let name = pk
            .label
            .clone()
            .unwrap_or_else(|| format!("Peak {} ({:.3} ppm)", idx + 1, pk.ppm));
        p.line(Line::new(name, pts).color(color).width(1.15));
    }
}

/// Render interactive horizontal multiplet brackets with end-ticks and J-coupling captions.
fn draw_multiplet_brackets(p: &mut egui_plot::PlotUi<'_>, multiplets: &[Multiplet], top_y: f64) {
    let y_bar = if top_y > 0.0 { top_y * 1.05 } else { 1.0 };
    let tick = (top_y.abs() * 0.03).max(0.02);
    for (idx, m) in multiplets.iter().enumerate() {
        let hi = m.ppm_high.max(m.ppm_low);
        let lo = m.ppm_high.min(m.ppm_low);
        let bracket = vec![
            [-hi, y_bar - tick],
            [-hi, y_bar],
            [-lo, y_bar],
            [-lo, y_bar - tick],
        ];
        p.line(
            Line::new(format!("Bracket {}", idx + 1), bracket)
                .color(MINT)
                .width(1.5),
        );
        let j_summary = m
            .couplings
            .first()
            .map_or(String::new(), |c| format!(" {:.1}Hz", c.j_hz));
        let caption = format!("{}{j_summary}", m.multiplicity);
        p.text(
            Text::new(
                format!("mult_cap_{idx}"),
                PlotPoint::new(-0.5 * (hi + lo), y_bar + tick * 1.4),
                caption,
            )
            .color(MINT),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nmr_dsp::{SyntheticPreset, fft_1d, generate_synthetic_fid};

    #[test]
    fn gsd_and_multiplet_state_fits_ethanol_and_formats_journal_text() {
        let fid = generate_synthetic_fid(SyntheticPreset::Ethanol, 8192, 500.0, 10.0, 4.5, 0.0, 42);
        let spec = fft_1d(&fid, true);
        let mut state = DeconvMultipletState::default();
        state.run_fit(1, &spec, SolventId::CdCl3);
        let deconv = state.deconv.as_ref().unwrap().as_ref().unwrap();
        assert!(!deconv.peaks.is_empty());
        assert!(deconv.r_squared > 0.90, "R2={}", deconv.r_squared);
        assert!(!state.multiplets.is_empty());
        let rep = state.report.as_ref().expect("multiplet report built");
        assert!(rep.text.contains("CDCl"));
    }
}

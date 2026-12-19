use super::{Action, CYAN, GOLD, MINT, observe_frequency, spectrum_plot, trace};
use crate::a11y;
use egui::{DragValue, Ui};
use egui_plot::{Line, LineStyle, PlotPoint, PlotPoints, Span, Text, VLine};
use nmr_core::Signal1D;
use nmr_dsp::measure::{
    MeasureOptions, Measurement, Region, auto_regions, measurements_csv, quantify,
};
use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize)]
#[serde(default)]
pub(super) struct Integrals {
    regions: Vec<Region>,
    pub(super) opts: MeasureOptions,
    padding: f64,
    #[serde(skip)]
    new_from_ppm: f64,
    #[serde(skip)]
    new_to_ppm: f64,
    #[serde(skip)]
    start: Option<f64>,
    #[serde(skip)]
    zoom: Option<(f64, f64)>,
    #[serde(skip)]
    cached: Option<Result<Vec<Measurement>, String>>,
    #[serde(skip)]
    undo: Option<(Vec<Region>, MeasureOptions)>,
    #[serde(skip)]
    notice: String,
}

impl Default for Integrals {
    fn default() -> Self {
        Self {
            regions: Vec::new(),
            opts: MeasureOptions::default(),
            padding: 0.04,
            new_from_ppm: 2.0,
            new_to_ppm: 1.0,
            start: None,
            zoom: None,
            cached: None,
            undo: None,
            notice: String::new(),
        }
    }
}

impl Integrals {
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

    pub fn invalidate(&mut self) {
        self.cached = None;
        self.start = None;
        self.zoom = None;
        self.notice.clear();
    }

    fn remember(&mut self) {
        self.undo = Some((self.regions.clone(), self.opts));
        self.invalidate();
    }

    fn remove(&mut self, index: usize) {
        self.remember();
        self.regions.remove(index);
        self.opts.reference = self.opts.reference.and_then(|(i, n)| match i.cmp(&index) {
            std::cmp::Ordering::Equal => None,
            std::cmp::Ordering::Greater => Some((i - 1, n)),
            std::cmp::Ordering::Less => Some((i, n)),
        });
    }

    fn add_region(&mut self, from_ppm: f64, to_ppm: f64) -> bool {
        if !from_ppm.is_finite() || !to_ppm.is_finite() || (from_ppm - to_ppm).abs() < 1e-10 {
            self.notice = "From ppm and To ppm must be distinct finite values.".into();
            return false;
        }
        self.remember();
        let mut n = self.regions.len() + 1;
        while self.regions.iter().any(|r| r.label == format!("R{n}")) {
            n += 1;
        }
        self.regions.push(Region {
            label: format!("R{n}"),
            from_ppm: from_ppm.max(to_ppm),
            to_ppm: from_ppm.min(to_ppm),
        });
        true
    }

    fn click(&mut self, ppm: f64) {
        if let Some(a) = self.start.take() {
            if (ppm - a).abs() < 1e-10 {
                return;
            }
            self.add_region(a, ppm);
        } else {
            self.start = Some(ppm);
        }
    }

    pub fn show(&mut self, ui: &mut Ui, id: usize, s: &Signal1D) -> Option<Action> {
        if s.len() < 2 {
            ui.label("Integration requires at least two samples.");
            return None;
        }
        let mut download = None;
        let mut reset = false;
        let old = self.opts;
        ui.horizontal_wrapped(|ui| {
            let auto_resp = a11y::action_button(ui, "Auto regions");
            a11y::accessible_tooltip(
                &auto_resp,
                "Replace regions with merged windows around positive lines. Undo restores the previous list.",
            );
            if auto_resp.clicked() {
                match auto_regions(s, self.opts.snr, self.padding) {
                    Ok(v) if !v.is_empty() => {
                        self.remember();
                        self.regions = v;
                        self.opts.reference = None;
                    }
                    Ok(_) => {
                        self.notice =
                            "No lines detected. Lower the threshold or check phasing.".into()
                    }
                    Err(e) => self.notice = e,
                }
            }
            ui.add(
                DragValue::new(&mut self.opts.snr)
                    .speed(0.1)
                    .range(0.1..=100000.)
                    .prefix("SNR ≥ "),
            );
            ui.add(
                DragValue::new(&mut self.padding)
                    .speed(0.001)
                    .range(0.00001..=1000.)
                    .prefix("Padding ")
                    .suffix(" ppm"),
            );
            ui.separator();
            let bl_resp = ui.checkbox(&mut self.opts.local_baseline, "Local baseline");
            a11y::accessible_tooltip(
                &bl_resp,
                "Subtract the straight line through the two endpoint intensities of each interval.",
            );
            observe_frequency(ui, &mut self.opts.sf_mhz);
            ui.separator();
            if let Some((_, value)) = &mut self.opts.reference {
                ui.add(
                    DragValue::new(value)
                        .speed(0.1)
                        .range(0.00001..=1e9)
                        .prefix("Ref = "),
                );
                if a11y::action_button(ui, "Unlink").clicked() {
                    self.opts.reference = None;
                }
            } else {
                ui.weak("Select a Ref row to normalize");
            }
        });
        ui.horizontal_wrapped(|ui| {
            if let Some(a) = self.start {
                ui.colored_label(
                    GOLD,
                    format!("Start {a:.5} ppm   ·   Click the other boundary"),
                );
                if a11y::action_button(ui, "Cancel").clicked()
                    || ui.input(|i| i.key_pressed(egui::Key::Escape))
                {
                    self.start = None;
                }
            } else {
                ui.colored_label(
                    CYAN,
                    "Click two boundaries on the real spectrum or enter From/To ppm to add a region.",
                );
            }
            ui.add(
                DragValue::new(&mut self.new_from_ppm)
                    .speed(0.01)
                    .min_decimals(2)
                    .max_decimals(5)
                    .prefix("From ")
                    .suffix(" ppm"),
            );
            ui.add(
                DragValue::new(&mut self.new_to_ppm)
                    .speed(0.01)
                    .min_decimals(2)
                    .max_decimals(5)
                    .prefix("To ")
                    .suffix(" ppm"),
            );
            if a11y::action_button(ui, "Add region").clicked()
                && self.add_region(self.new_from_ppm, self.new_to_ppm)
            {
                ui.ctx().request_repaint();
            }
            reset = a11y::action_button(ui, "Full range").clicked();
            if ui
                .add_enabled(!self.regions.is_empty(), egui::Button::new("Clear"))
                .clicked()
            {
                self.remember();
                self.regions.clear();
                self.opts.reference = None;
            }
            if ui
                .add_enabled(self.undo.is_some(), egui::Button::new("Undo list edit"))
                .clicked()
                && let Some((prior, opts)) = self.undo.take()
            {
                self.regions = prior;
                self.opts = opts;
                self.invalidate();
            }
            if ui.button("Spectrum + axis CSV").clicked() {
                let mut copy = s.clone();
                if let Some(sf) = self.opts.sf_mhz
                    && let Err(e) = copy.set_observe_frequency(sf)
                {
                    self.notice = e.into();
                    return;
                }
                download = Some(Action::Export(
                    "spectrum.csv",
                    nmr_io::export::export_axis_csv(&copy).into_bytes(),
                ));
            }
        });
        if old != self.opts {
            self.cached = None;
        }
        if !self.notice.is_empty() {
            ui.colored_label(GOLD, &self.notice);
        }
        let height = (ui.available_height() * 0.53).max(120.);
        let top = s.data.iter().map(|c| c.re).fold(0.0, f64::max);
        let mut plot = spectrum_plot(("integrate", id), height);
        if reset {
            plot = plot.reset();
        }
        let plot_resp = plot.show(ui, |p| {
            for (i, r) in self.regions.iter().enumerate() {
                let is_ref = self.opts.reference.is_some_and(|(idx, _)| idx == i);
                let color = if is_ref { GOLD } else { MINT };
                let (a, b) = (r.from_ppm, r.to_ppm);
                if self.regions.len() <= 12 {
                    let base_caption = self
                        .cached
                        .as_ref()
                        .and_then(|v| v.as_ref().ok())
                        .and_then(|v| v.get(i))
                        .and_then(|v| v.relative)
                        .map_or_else(|| r.label.clone(), |v| format!("{}   {v:.2}", r.label));
                    let caption = if is_ref {
                        format!("[Ref] {base_caption}")
                    } else {
                        base_caption
                    };
                    p.text(
                        Text::new(
                            format!("region {i}"),
                            PlotPoint::new(-0.5 * (a + b), top * 1.08),
                            caption,
                        )
                        .color(color),
                    );
                }
                let span = Span::new(&r.label, -a.max(b)..=-a.min(b))
                    .fill(color.gamma_multiply(if is_ref { 0.20 } else { 0.14 }));
                let span = if is_ref {
                    span.border((2.0, GOLD)).border_style(LineStyle::Solid)
                } else {
                    span.border((1.2, MINT))
                        .border_style(LineStyle::dashed_dense())
                };
                p.span(span);
            }
            p.line(trace(s, false));
            if let Some(x) = self.start {
                p.vline(VLine::new("First limit", -x).color(GOLD));
            }
            if let Some((a, b)) = self.zoom.take() {
                let margin = 0.15 * (a - b).abs();
                if margin > 0.0 {
                    p.set_plot_bounds_x(-a.max(b) - margin..=-a.min(b) + margin);
                }
            }
            if p.response().clicked() {
                p.pointer_coordinate().map(|v| -v.x)
            } else {
                None
            }
        });
        a11y::draw_focus_ring(ui, plot_resp.response.rect, plot_resp.response.has_focus());
        let hit = plot_resp.inner;
        if let Some(x) = hit
            && (s.meta.axis.index_to_ppm(s.len() - 1, s.len())
                ..=s.meta.axis.index_to_ppm(0, s.len()))
                .contains(&x)
        {
            self.click(x);
            ui.ctx().request_repaint();
        }
        if self.regions.is_empty() {
            ui.add_space(8.);
            ui.heading("No regions yet");
            ui.label("Use Auto regions or select a range above. Adjust the exact boundaries in the table.");
            ui.weak("For a worked example open Presets > Ethanol integration.");
            return download;
        }
        if self.cached.is_none() {
            ui.ctx().request_repaint();
        }
        let result = self
            .cached
            .get_or_insert_with(|| quantify(s, &self.regions, &self.opts));
        ui.horizontal_wrapped(|ui| {
            ui.strong(format!("{} regions",self.regions.len()));
            if let Ok(rows) = result {
                if ui.button("Export CSV").clicked() {
                    download = Some(Action::Export("integrals.csv",measurements_csv(rows).into_bytes()));
                }
                if ui.button("Export JSON").clicked() {
                    let report = serde_json::json!({"source":s.meta.title, "node":id,"settings":self.opts,"measurements":rows});
                    download = Some(Action::Export("integrals.json",serde_json::to_vec_pretty(&report).unwrap()));
                }
                ui.weak("Signed area in intensity × ppm. Patterns and line spacings are estimates.");
            } else if let Err(e) = result {
                a11y::error_label(ui, e.as_str());
            }
        });
        // Separate, independently scaled close-ups reveal splittings that
        // are only a pixel or two wide on the full spectrum.
        let row_count = ui.available_height();
        if let Ok(rows) = result
            && row_count > 235.
            && rows.len() <= 4
            && ui.available_width() > 670.
        {
            ui.columns(rows.len(), |cols| {
                for (i, (row, col)) in rows.iter().zip(cols.iter_mut()).enumerate() {
                    let color = if row.is_reference { GOLD } else { MINT };
                    col.horizontal(|ui| {
                        let heading = if row.is_reference {
                            format!("[Ref] {}", row.label)
                        } else {
                            row.label.clone()
                        };
                        ui.colored_label(color, egui::RichText::new(heading).strong());
                        let pattern = match row.suggestion.as_str() {
                            "s" => "Singlet",
                            "d" => "Doublet",
                            "t" => "Triplet",
                            "q" => "Quartet",
                            "m" => "Multiplet",
                            _ => "No lines",
                        };
                        ui.weak(pattern);
                        if let Some(hz) = row.spacing_hz {
                            ui.monospace(format!("{hz:.2} Hz"));
                        }
                    });
                    let ax = &s.meta.axis;
                    let ppm = |j| ax.index_to_ppm(j, s.len());
                    let start = s.data.len().min(
                        ((ppm(0) - row.from_ppm) / ax.bin_width_ppm(s.len())).floor() as usize,
                    );
                    let stop = s.data.len().min(
                        (((ppm(0) - row.to_ppm) / ax.bin_width_ppm(s.len())).ceil() as usize)
                            .saturating_add(1),
                    );
                    let pts: PlotPoints = (start..stop).map(|j| [-ppm(j), s.data[j].re]).collect();
                    spectrum_plot(("detail", id, i), (row_count * 0.42).clamp(86., 160.))
                        .x_axis_label("")
                        .show_axes([true, false])
                        .allow_zoom(false)
                        .allow_drag(false)
                        .allow_scroll(false)
                        .show(col, |p| {
                            p.line(Line::new("Real", pts).color(color).width(1.6));
                        });
                }
            });
        }
        let mut changed = false;
        let mut remove = None;
        egui::ScrollArea::both()
            .auto_shrink([false, false])
            .show(ui, |ui| {
                egui::Grid::new("integral_table")
                    .striped(true)
                    .min_col_width(26.)
                    .spacing([16., 6.])
                    .show(ui, |ui| {
                        for h in [
                            "Ref",
                            "Region",
                            "From / ppm",
                            "To / ppm",
                            "Area",
                            "Relative",
                            "Lines",
                            "Pattern",
                            "Δ / Hz",
                            "",
                            "",
                        ] {
                            ui.strong(h);
                        }
                        ui.end_row();
                        for (i, r) in self.regions.iter_mut().enumerate() {
                            ui.push_id(i, |ui| {
                                let is_ref = self.opts.reference.is_some_and(|(idx, _)| idx == i);
                                let ref_btn = ui.add(
                                    egui::Button::selectable(
                                        is_ref,
                                        if is_ref { "● Ref" } else { "○ Set" },
                                    )
                                    .min_size(a11y::MIN_TARGET_SIZE),
                                );
                                if ref_btn.clicked() {
                                    self.opts.reference =
                                        Some((i, self.opts.reference.map_or(1., |(_, n)| n)));
                                    changed = true;
                                }
                            });
                            changed |= ui
                                .add(egui::TextEdit::singleline(&mut r.label).desired_width(94.))
                                .changed();
                            for v in [&mut r.from_ppm, &mut r.to_ppm] {
                                changed |= ui
                                    .add(
                                        DragValue::new(v)
                                            .speed(0.0005)
                                            .min_decimals(4)
                                            .max_decimals(7),
                                    )
                                    .changed();
                            }
                            if let Some(row) = result.as_ref().ok().and_then(|v| v.get(i)) {
                                let area_resp = a11y::focusable_label(
                                    ui,
                                    egui::RichText::new(format!("{:.5e}", row.area)).monospace(),
                                    false,
                                );
                                a11y::accessible_tooltip(
                                    &area_resp,
                                    format!(
                                        "Integrated {:.6} to {:.6} ppm",
                                        row.from_ppm, row.to_ppm
                                    ),
                                );
                                let rel_text = match (row.is_reference, row.relative) {
                                    (true, Some(v)) => format!("[Ref] {v:.3}"),
                                    (true, None) => "[Ref] —".into(),
                                    (false, Some(v)) => format!("{v:.3}"),
                                    (false, None) => "—".into(),
                                };
                                ui.colored_label(
                                    if row.is_reference { GOLD } else { MINT },
                                    rel_text,
                                );
                                let lines_resp = a11y::focusable_label(
                                    ui,
                                    row.lines_ppm.len().to_string(),
                                    false,
                                );
                                a11y::accessible_tooltip(
                                    &lines_resp,
                                    row.lines_ppm
                                        .iter()
                                        .take(50)
                                        .map(|v| format!("{v:.5}"))
                                        .collect::<Vec<_>>()
                                        .join(", "),
                                );
                                ui.label(&row.suggestion);
                                ui.label(
                                    row.spacing_hz
                                        .map_or_else(|| "—".into(), |v| format!("{v:.2}")),
                                );
                            } else {
                                for _ in 0..5 {
                                    ui.weak("—");
                                }
                            }
                            if a11y::action_button(ui, "Zoom").clicked() {
                                self.zoom = Some((r.from_ppm, r.to_ppm));
                            }
                            if a11y::action_button(ui, "Remove").clicked() {
                                remove = Some(i);
                            }
                            ui.end_row();
                        }
                    });
            });
        if changed {
            self.cached = None;
        }
        if let Some(i) = remove {
            self.remove(i);
        }
        download
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn two_click_regions_and_reference_survive_edits() {
        let mut a = Integrals::default();
        a.click(1.1);
        a.click(1.3);
        a.click(4.1);
        a.click(3.9);
        assert_eq!(a.regions[0].from_ppm, 1.3);
        assert_eq!(a.regions[1].to_ppm, 3.9);
        a.opts.reference = Some((1, 3.0));
        a.remove(0);
        assert_eq!(a.opts.reference, Some((0, 3.0)));
        a.remove(0);
        assert_eq!(a.opts.reference, None);
    }

    #[test]
    fn keyboard_add_region_normalizes_bounds_and_rejects_empty() {
        let mut a = Integrals::default();
        assert!(!a.add_region(1.5, 1.5));
        assert!(a.regions.is_empty());

        assert!(a.add_region(1.1, 1.35));
        assert_eq!(a.regions.len(), 1);
        assert_eq!(a.regions[0].label, "R1");
        assert_eq!(a.regions[0].from_ppm, 1.35);
        assert_eq!(a.regions[0].to_ppm, 1.1);
    }
}

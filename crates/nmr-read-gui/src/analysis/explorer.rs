use super::{Action, CYAN, GOLD, MINT, spectrum_plot, trace, trace_controls};
use crate::a11y;
use crate::plot::{build_2d_color_image, image_axis};
use egui::{DragValue, TextureHandle, TextureOptions, Ui};
use egui_plot::{HLine, HoverPosition, Plot, PlotImage, PlotPoint, PlotPoints, Points, VLine};
use nmr_core::{Signal1D, Signal2D};
use nmr_dsp::plane::{self, Axis, PlaneConfig, PlaneReport, Polarity, Projection};
use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize)]
#[serde(default)]
pub(super) struct Explorer {
    cfg: PlaneConfig,
    cursor: Option<(usize, usize)>,
    output: Axis,
    mode: Option<Projection>,
    floor: f64,
    markers: bool,
    #[serde(skip)]
    map: Option<TextureHandle>,
    #[serde(skip)]
    report: Option<Result<PlaneReport, &'static str>>,
    #[serde(skip)]
    line: Option<Result<Signal1D, &'static str>>,
}

impl Default for Explorer {
    fn default() -> Self {
        Self {
            cfg: PlaneConfig::default(),
            cursor: None,
            output: Axis::F2,
            mode: None,
            floor: 5.0,
            markers: true,
            map: None,
            report: None,
            line: None,
        }
    }
}

fn nearest(first: f64, width: f64, n: usize, ppm: f64) -> Option<usize> {
    let i = (first - ppm) / width;
    (-0.5..=n as f64 - 0.5)
        .contains(&i)
        .then(|| (i.round() as usize).min(n - 1))
}

fn nearest_clamped(first: f64, width: f64, n: usize, ppm: f64) -> usize {
    if n <= 1 || width == 0.0 {
        return 0;
    }
    let i = ((first - ppm) / width).round();
    (i.clamp(0.0, (n - 1) as f64)) as usize
}

fn step_cursor(
    current: (usize, usize),
    rows: usize,
    cols: usize,
    d_row: isize,
    d_col: isize,
) -> (usize, usize) {
    let r = (current.0 as isize + d_row).clamp(0, rows.saturating_sub(1) as isize) as usize;
    let c = (current.1 as isize + d_col).clamp(0, cols.saturating_sub(1) as isize) as usize;
    (r, c)
}

impl Explorer {
    pub fn invalidate(&mut self) {
        self.map = None;
        self.report = None;
        self.line = None;
    }

    pub fn show(&mut self, ui: &mut Ui, id: usize, s: &Signal2D) -> Option<Action> {
        let mut download = None;
        let Some(a1) = &s.meta.indirect_axis else {
            ui.colored_label(GOLD, "Missing F1 axis. Cannot position peaks.");
            return None;
        };
        let a2 = &s.meta.axis;
        let old = self.cfg;
        let mut reset = false;
        ui.horizontal_wrapped(|ui| {
            ui.strong("Peaks");
            for (k, name) in [
                (Polarity::Magnitude, "Magnitude"),
                (Polarity::Both, "± Real"),
                (Polarity::Positive, "Positive"),
                (Polarity::Negative, "Negative"),
            ] {
                ui.selectable_value(&mut self.cfg.polarity, k, name);
            }
            ui.separator();
            ui.add(
                DragValue::new(&mut self.cfg.min_snr)
                    .range(0.0..=1.0e6)
                    .speed(0.2)
                    .prefix("SNR ≥ "),
            );
            ui.add(
                DragValue::new(&mut self.cfg.min_percent)
                    .range(0.0..=100.)
                    .speed(0.1)
                    .prefix("Min ")
                    .suffix("%"),
            );
            ui.add(
                DragValue::new(&mut self.cfg.max_peaks)
                    .range(1..=10000)
                    .prefix("Top "),
            );
            if plane::comparable_axes(s) {
                let mask_resp = ui.add(
                    DragValue::new(&mut self.cfg.exclude_diagonal_ppm)
                        .range(0.0..=1000.)
                        .speed(0.005)
                        .prefix("Mask ±")
                        .suffix(" ppm"),
                );
                a11y::accessible_tooltip(
                    &mask_resp,
                    "Ignore candidate centres close to the diagonal. Zero keeps diagonal peaks.",
                );
            } else {
                self.cfg.exclude_diagonal_ppm = 0.;
            }
        });
        if old != self.cfg {
            self.report = None;
        }
        if old.polarity != self.cfg.polarity {
            self.map = None;
        }
        let report = match self
            .report
            .get_or_insert_with(|| plane::pick_peaks_2d(s, &self.cfg))
        {
            Ok(v) => v,
            Err(e) => {
                a11y::error_label(ui, e);
                return None;
            }
        };
        ui.horizontal_wrapped(|ui| {
            ui.colored_label(
                MINT,
                format!(
                    "{} / {} candidates",
                    report.peaks.len(),
                    report.total_candidates
                ),
            );
            ui.weak(format!("Threshold {:.3e}", report.threshold));
            ui.checkbox(&mut self.markers, "Markers");
            if ui
                .add(
                    DragValue::new(&mut self.floor)
                        .range(0.0..=80.)
                        .speed(0.05)
                        .prefix("Display floor ")
                        .suffix("%"),
                )
                .changed()
            {
                self.map = None;
            }
            reset = ui.button("Full range").clicked();
            if ui.button("Peaks CSV").clicked() {
                download = Some(Action::Export("peaks-2d.csv", report.to_csv().into_bytes()));
            }
            if ui.button("JSON").clicked() {
                let obj = serde_json::json!({"node":id,"source":s.meta.title,"settings":self.cfg,
                    "f1":a1,"f2":a2,"report":report});
                download = Some(Action::Export(
                    "plane.json",
                    serde_json::to_vec_pretty(&obj).unwrap(),
                ));
            }
        });
        let is_mag = self.cfg.polarity == Polarity::Magnitude;
        let tex = self.map.get_or_insert_with(|| {
            ui.ctx().load_texture(
                format!("analysis_2d_{id}"),
                build_2d_color_image(s, is_mag, self.floor),
                TextureOptions::LINEAR,
            )
        });
        let f1 = image_axis(s.f1_domain, a1, s.rows);
        let f2 = image_axis(s.f2_domain, a2, s.cols);
        let current = self
            .cursor
            .filter(|&(r, c)| r < s.rows && c < s.cols)
            .or_else(|| report.peaks.first().map(|p| (p.row, p.col)))
            .unwrap_or((s.rows / 2, s.cols / 2));
        let mut selected = current;
        let x = a2.index_to_ppm(current.1, s.cols);
        let y = a1.index_to_ppm(current.0, s.rows);
        let height = (ui.available_height() * 0.61).max(150.);
        let width = ui.available_width();
        let table_w = (width * 0.31).clamp(240., 425.).min(width * 0.46);
        ui.horizontal_top(|ui| {
            let mut plot = Plot::new(("plane_view", id))
                .width((width - table_w - 16.).max(100.))
                .height(height)
                .x_axis_label(format!("F2  {} (ppm)", a2.nucleus))
                .y_axis_label(format!("F1  {} (ppm)", a1.nucleus))
                .x_axis_formatter(|m, _| format!("{:.2}", -m.value))
                .y_axis_formatter(|m, _| format!("{:.2}", -m.value))
                .label_formatter(|p| {
                    let (HoverPosition::NearDataPoint { position, .. }
                    | HoverPosition::Elsewhere { position }) = p;
                    Some(format!(
                        "F1  {:.4} ppm\nF2  {:.4} ppm",
                        -position.y, -position.x
                    ))
                });
            if reset {
                plot = plot.reset();
            }
            let plane_resp = plot.show(ui, |p| {
                p.image(PlotImage::new(
                    "Plane",
                    tex.id(),
                    PlotPoint::new(f2.center, f1.center),
                    egui::vec2(f2.size as f32, f1.size as f32),
                ));
                if self.markers {
                    let points: PlotPoints = report
                        .peaks
                        .iter()
                        .map(|p| [-p.f2_ppm, -p.f1_ppm])
                        .collect();
                    p.points(
                        Points::new("Candidates", points)
                            .filled(false)
                            .radius(5.0)
                            .color(MINT),
                    );
                }
                p.vline(VLine::new("F2", -x).color(GOLD));
                p.hline(HLine::new("F1", -y).color(GOLD));
                if p.response().clicked()
                    && let Some(hit) = p.pointer_coordinate()
                    && let Some(r) = nearest(
                        a1.index_to_ppm(0, s.rows),
                        a1.bin_width_ppm(s.rows),
                        s.rows,
                        -hit.y,
                    )
                    && let Some(c) = nearest(
                        a2.index_to_ppm(0, s.cols),
                        a2.bin_width_ppm(s.cols),
                        s.cols,
                        -hit.x,
                    )
                {
                    selected = (r, c);
                }
            });
            if plane_resp.response.has_focus() {
                ui.input(|i| {
                    let step: isize = if i.modifiers.shift { 5 } else { 1 };
                    let mut d_row = 0;
                    let mut d_col = 0;
                    if i.key_pressed(egui::Key::ArrowUp) {
                        d_row += step;
                    }
                    if i.key_pressed(egui::Key::ArrowDown) {
                        d_row -= step;
                    }
                    if i.key_pressed(egui::Key::ArrowRight) {
                        d_col += step;
                    }
                    if i.key_pressed(egui::Key::ArrowLeft) {
                        d_col -= step;
                    }
                    if d_row != 0 || d_col != 0 {
                        selected = step_cursor(selected, s.rows, s.cols, d_row, d_col);
                    }
                });
            }
            a11y::draw_focus_ring(
                ui,
                plane_resp.response.rect,
                plane_resp.response.has_focus(),
            );
            ui.vertical(|ui| {
                ui.set_width(table_w);
                ui.colored_label(
                    CYAN,
                    "Click the map, use arrow keys when focused, or edit F1/F2 ppm",
                );
                egui::ScrollArea::both()
                    .max_height((height - 30.).max(70.))
                    .show(ui, |ui| {
                        egui::Grid::new("plane_table")
                            .striped(true)
                            .spacing([13., 5.])
                            .show(ui, |ui| {
                                for head in ["F1 ppm", "F2 ppm", "Intensity", "SNR"] {
                                    ui.strong(head);
                                }
                                ui.end_row();
                                for point in &report.peaks {
                                    let index = (point.row, point.col);
                                    if ui
                                        .selectable_label(
                                            index == current,
                                            format!("{:.4}", point.f1_ppm),
                                        )
                                        .clicked()
                                    {
                                        selected = index;
                                    }
                                    ui.monospace(format!("{:.4}", point.f2_ppm));
                                    ui.monospace(format!("{:.3e}", point.intensity));
                                    ui.monospace(
                                        point.snr.map_or_else(|| "—".into(), |v| format!("{v:.1}")),
                                    );
                                    ui.end_row();
                                }
                            });
                    });
            });
        });
        if self.cursor != Some(selected) {
            self.cursor = Some(selected);
            if self.mode.is_none() {
                self.line = None;
            }
            ui.ctx().request_repaint();
        }
        let mut f1_ppm = a1.index_to_ppm(selected.0, s.rows);
        let mut f2_ppm = a2.index_to_ppm(selected.1, s.cols);
        let f1_min = a1.index_to_ppm(s.rows.saturating_sub(1), s.rows);
        let f1_max = a1.index_to_ppm(0, s.rows);
        let f2_min = a2.index_to_ppm(s.cols.saturating_sub(1), s.cols);
        let f2_max = a2.index_to_ppm(0, s.cols);
        ui.separator();
        ui.horizontal_wrapped(|ui| {
            let f1_step = a1.bin_width_ppm(s.rows).abs().max(1e-4);
            let f2_step = a2.bin_width_ppm(s.cols).abs().max(1e-4);
            if ui
                .add(
                    DragValue::new(&mut f1_ppm)
                        .speed(f1_step)
                        .range(f1_min.min(f1_max)..=f1_min.max(f1_max))
                        .min_decimals(3)
                        .max_decimals(5)
                        .prefix("F1 ")
                        .suffix(" ppm"),
                )
                .changed()
            {
                let r = nearest_clamped(
                    a1.index_to_ppm(0, s.rows),
                    a1.bin_width_ppm(s.rows),
                    s.rows,
                    f1_ppm,
                );
                selected.0 = r;
                self.cursor = Some(selected);
                if self.mode.is_none() {
                    self.line = None;
                }
                f1_ppm = a1.index_to_ppm(selected.0, s.rows);
                ui.ctx().request_repaint();
            }
            if ui
                .add(
                    DragValue::new(&mut f2_ppm)
                        .speed(f2_step)
                        .range(f2_min.min(f2_max)..=f2_min.max(f2_max))
                        .min_decimals(3)
                        .max_decimals(5)
                        .prefix("F2 ")
                        .suffix(" ppm"),
                )
                .changed()
            {
                let c = nearest_clamped(
                    a2.index_to_ppm(0, s.cols),
                    a2.bin_width_ppm(s.cols),
                    s.cols,
                    f2_ppm,
                );
                selected.1 = c;
                self.cursor = Some(selected);
                if self.mode.is_none() {
                    self.line = None;
                }
                f2_ppm = a2.index_to_ppm(selected.1, s.cols);
                ui.ctx().request_repaint();
            }
            ui.separator();
            if trace_controls(ui, &mut self.output, &mut self.mode) {
                self.line = None;
            }
            let at = if self.output == Axis::F2 {
                f1_ppm
            } else {
                f2_ppm
            };
            let result = self.line.get_or_insert_with(|| match self.mode {
                Some(kind) => plane::projection(s, self.output, kind),
                None => plane::slice(s, self.output, at),
            });
            match result {
                Ok(signal) => {
                    let analyze_resp = a11y::action_button(ui, "Analyze trace");
                    a11y::accessible_tooltip(
                        &analyze_resp,
                        "Add a linked 1D node and open it in Integrals. Measurements use its real channel.",
                    );
                    if analyze_resp.clicked() {
                        download = Some(Action::Extract {
                            plane: id,
                            axis: self.output,
                            fixed_ppm: at,
                            projection: self.mode,
                        });
                    }
                    if a11y::action_button(ui, "Trace + axis CSV").clicked() {
                        download = Some(Action::Export(
                            "trace.csv",
                            nmr_io::export::export_axis_csv(signal).into_bytes(),
                        ));
                    }
                    if a11y::action_button(ui, "NMRPipe").clicked() {
                        download = Some(Action::Export(
                            "trace.ft1",
                            nmr_io::pipe::write_nmrpipe_1d(signal),
                        ));
                    }
                    ui.weak(if is_mag && self.mode != Some(Projection::MaxAbs) {
                        "Magnitude preview"
                    } else {
                        "Real preview"
                    });
                }
                Err(e) => {
                    a11y::error_label(ui, e);
                }
            }
        });
        if let Some(Ok(signal)) = &self.line {
            let trace_resp = spectrum_plot(
                ("plane_trace", id, self.output == Axis::F1),
                ui.available_height().max(80.),
            )
            .show(ui, |p| {
                p.line(trace(
                    signal,
                    is_mag && self.mode != Some(Projection::MaxAbs),
                ))
            });
            a11y::draw_focus_ring(
                ui,
                trace_resp.response.rect,
                trace_resp.response.has_focus(),
            );
        }
        download
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn crosshair_uses_bin_centres_and_rejects_margin() {
        assert_eq!(nearest(10., 0.25, 8, 9.49), Some(2));
        assert_eq!(nearest(10., 0.25, 8, 8.14), Some(7));
        assert_eq!(nearest(10., 0.25, 8, 10.13), None);
    }

    #[test]
    fn keyboard_crosshair_stepping_and_ppm_clamping() {
        assert_eq!(step_cursor((0, 0), 8, 8, -1, -1), (0, 0));
        assert_eq!(step_cursor((2, 3), 8, 8, 1, -2), (3, 1));
        assert_eq!(step_cursor((6, 7), 8, 8, 5, 5), (7, 7));

        assert_eq!(nearest_clamped(10., 0.25, 8, 9.5), 2);
        assert_eq!(nearest_clamped(10., 0.25, 8, 12.0), 0);
        assert_eq!(nearest_clamped(10., 0.25, 8, 0.0), 7);
    }
}

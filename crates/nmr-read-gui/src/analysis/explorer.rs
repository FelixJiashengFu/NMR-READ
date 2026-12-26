use super::{Action, CYAN, GOLD, MINT, spectrum_plot, trace, trace_controls};
use crate::plot::{build_2d_color_image, image_axis};
use crate::trace_cache::{TraceCache, TraceChannel, viewport_from_plot_memory};
use egui::{Color32, DragValue, TextureHandle, TextureOptions, Ui};
use egui_plot::{HLine, HoverPosition, Plot, PlotImage, PlotPoint, PlotPoints, Points, VLine};
use nmr_core::{Signal1D, Signal2D};
use nmr_dsp::plane::{self, Axis, PlaneConfig, PlaneReport, Polarity, Projection};
use nmr_workflow::ExplorerSettings;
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
    #[serde(skip)]
    trace_cache: TraceCache,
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
            trace_cache: TraceCache::default(),
        }
    }
}

fn nearest(first: f64, width: f64, n: usize, ppm: f64) -> Option<usize> {
    let i = (first - ppm) / width;
    (-0.5..=n as f64 - 0.5)
        .contains(&i)
        .then(|| (i.round() as usize).min(n - 1))
}

impl Explorer {
    pub fn from_settings(settings: ExplorerSettings) -> Self {
        Self {
            cfg: settings.cfg,
            cursor: settings.cursor,
            output: settings.output,
            mode: settings.mode,
            floor: settings.floor,
            markers: settings.markers,
            ..Default::default()
        }
    }

    pub fn to_settings(&self) -> ExplorerSettings {
        ExplorerSettings {
            cfg: self.cfg,
            cursor: self.cursor,
            output: self.output,
            mode: self.mode,
            floor: self.floor,
            markers: self.markers,
        }
    }

    pub fn invalidate(&mut self) {
        self.map = None;
        self.report = None;
        self.line = None;
        self.trace_cache.clear();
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
                ui.add(
                    DragValue::new(&mut self.cfg.exclude_diagonal_ppm)
                        .range(0.0..=1000.)
                        .speed(0.005)
                        .prefix("Mask ±")
                        .suffix(" ppm"),
                )
                .on_hover_text(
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
                ui.colored_label(Color32::LIGHT_RED, *e);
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
            plot.show(ui, |p| {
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
            ui.vertical(|ui| {
                ui.set_width(table_w);
                ui.colored_label(CYAN, "Click the map or an F1 value to slice");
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
                self.trace_cache.clear();
            }
            ui.ctx().request_repaint();
        }
        let f1_ppm = a1.index_to_ppm(selected.0, s.rows);
        let f2_ppm = a2.index_to_ppm(selected.1, s.cols);
        ui.separator();
        ui.horizontal_wrapped(|ui| {
            ui.colored_label(GOLD,format!("F1  {f1_ppm:.5}    F2  {f2_ppm:.5} ppm"));
            ui.separator();
            if trace_controls(ui,&mut self.output,&mut self.mode) {
                self.line = None;
                self.trace_cache.clear();
            }
            let at = if self.output == Axis::F2 { f1_ppm } else { f2_ppm };
            let result = self.line.get_or_insert_with(|| match self.mode {
                Some(kind) => plane::projection(s,self.output,kind),
                None => plane::slice(s,self.output,at),
            });
            match result {
                Ok(signal) => {
                    if ui.button("Analyze trace").on_hover_text("Add a linked 1D node and open it in Integrals. Measurements use its real channel.").clicked() {
                        download = Some(Action::Extract { plane: id, axis:self.output, fixed_ppm:at, projection:self.mode });
                    }
                    if ui.button("Trace + axis CSV").clicked() {
                        download = Some(Action::Export("trace.csv", nmr_io::export::export_axis_csv(signal).into_bytes()));
                    }
                    if ui.button("NMRPipe").clicked() {
                        download = Some(Action::Export("trace.ft1",nmr_io::pipe::write_nmrpipe_1d(signal)));
                    }
                    ui.weak(if is_mag && self.mode != Some(Projection::MaxAbs) {
                        "Magnitude preview"
                    } else { "Real preview" });
                },
                Err(e) => { ui.colored_label(Color32::LIGHT_RED,*e); }
            }
        });
        if let Some(Ok(signal)) = &self.line {
            let plot_id_source = ("plane_trace", id, self.output == Axis::F1);
            let plot_id = ui.make_persistent_id(plot_id_source);
            let (x_range, buckets) = viewport_from_plot_memory(
                ui.ctx(),
                plot_id,
                ui.available_width(),
                ui.pixels_per_point(),
                false,
            );
            let channel = if is_mag && self.mode != Some(Projection::MaxAbs) {
                TraceChannel::Magnitude
            } else {
                TraceChannel::Real
            };
            self.trace_cache
                .prepare(id, channel, signal, x_range, buckets);
            let pts = self.trace_cache.get(id, channel).unwrap_or(&[]);
            spectrum_plot(plot_id_source, ui.available_height().max(80.))
                .id(plot_id)
                .show(ui, |p| {
                    p.line(trace(pts));
                    if p.response().double_clicked() {
                        p.ctx().request_repaint();
                    }
                });
        }
        download
    }
    #[cfg(test)]
    pub(super) fn populate_cache_for_test(
        &mut self,
        id: usize,
        channel: TraceChannel,
        s: &Signal1D,
    ) {
        self.trace_cache.prepare(id, channel, s, None, 512);
    }

    #[cfg(test)]
    pub(super) fn has_cached_display_data(&self) -> bool {
        !self.trace_cache.is_empty()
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
}

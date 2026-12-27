use super::{Action, CYAN, GOLD, MINT, spectrum_plot, trace, trace_controls};
use crate::a11y;
use crate::plot::{
    HeatmapStyle, HoverLayer, IntensityScale, TextureCacheKey, build_2d_color_image,
    format_2d_hover, image_axis, layer_swatch_color,
};
use crate::trace_cache::{TraceCache, TraceChannel, viewport_from_plot_memory};
use egui::{DragValue, TextureHandle, TextureOptions, Ui};
use egui_plot::{HLine, HoverPosition, Plot, PlotImage, PlotPoint, PlotPoints, Points, VLine};
use egui_snarl::NodeId;
use nmr_core::{Signal1D, Signal2D};
use nmr_dsp::plane::{self, Axis, PlaneConfig, PlaneReport, Polarity, Projection};
use nmr_workflow::{ExplorerSettings, OverlayLayer, Plot2DMode};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

pub(super) struct OverlayCandidate<'a> {
    pub id: usize,
    pub label: &'a str,
    pub matrix: &'a Signal2D,
}

#[derive(Serialize, Deserialize)]
#[serde(default)]
pub(super) struct Explorer {
    cfg: PlaneConfig,
    cursor: Option<(usize, usize)>,
    output: Axis,
    mode: Option<Projection>,
    floor: f64,
    ceil: f64,
    scale: IntensityScale,
    markers: bool,
    overlays: Vec<OverlayLayer>,
    view_mode: Plot2DMode,
    contour_levels: usize,
    contour_factor: f64,
    contour_floor_pct: f64,
    show_projections: bool,
    #[serde(skip)]
    map: Option<(TextureCacheKey, TextureHandle)>,
    #[serde(skip)]
    overlay_maps: HashMap<usize, (TextureCacheKey, TextureHandle)>,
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
            floor: 2.0,
            ceil: 100.0,
            scale: IntensityScale::Linear,
            markers: true,
            overlays: Vec::new(),
            view_mode: Plot2DMode::Heatmap,
            contour_levels: 12,
            contour_factor: 1.4,
            contour_floor_pct: 5.0,
            show_projections: true,
            map: None,
            overlay_maps: HashMap::new(),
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
    pub fn from_settings(settings: ExplorerSettings) -> Self {
        Self {
            cfg: settings.cfg,
            cursor: settings.cursor,
            output: settings.output,
            mode: settings.mode,
            floor: settings.floor,
            ceil: settings.ceil,
            scale: settings.scale,
            markers: settings.markers,
            overlays: settings.overlays,
            view_mode: settings.view_mode,
            contour_levels: settings.contour_levels,
            contour_factor: settings.contour_factor,
            contour_floor_pct: settings.contour_floor_pct,
            show_projections: settings.show_projections,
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
            ceil: self.ceil,
            scale: self.scale,
            markers: self.markers,
            overlays: self.overlays.clone(),
            view_mode: self.view_mode,
            contour_levels: self.contour_levels,
            contour_factor: self.contour_factor,
            contour_floor_pct: self.contour_floor_pct,
            show_projections: self.show_projections,
        }
    }

    pub fn invalidate(&mut self) {
        self.map = None;
        self.overlay_maps.clear();
        self.report = None;
        self.line = None;
        self.trace_cache.clear();
    }

    pub fn invalidate_changed_overlays(&mut self, changed: &HashSet<NodeId>) {
        self.overlay_maps
            .retain(|ov_id, _| !changed.contains(&NodeId(*ov_id)));
    }

    pub fn prune_overlays(&mut self, keep: impl Fn(usize) -> bool) {
        self.overlays.retain(|ov| keep(ov.node_id));
        self.overlay_maps.retain(|&ov_id, _| keep(ov_id));
    }

    pub fn show(
        &mut self,
        ui: &mut Ui,
        id: usize,
        primary_label: &str,
        s: &Signal2D,
        candidates: &[OverlayCandidate<'_>],
    ) -> Option<Action> {
        let mut download = None;
        let Some(a1) = &s.meta.indirect_axis else {
            a11y::status_banner(
                ui,
                ("explorer_missing_f1", id),
                GOLD,
                "Missing F1 axis. Cannot position peaks.",
            );
            return None;
        };
        a11y::clear_live_region(ui, ("explorer_missing_f1", id));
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
            Ok(v) => {
                a11y::clear_live_region(ui, ("explorer_report_error", id));
                v
            }
            Err(e) => {
                a11y::error_alert_banner(ui, ("explorer_report_error", id), e);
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
            ui.separator();
            for sc in IntensityScale::ALL {
                ui.selectable_value(&mut self.scale, sc, sc.label());
            }
            ui.add(
                DragValue::new(&mut self.floor)
                    .range(0.0..=80.)
                    .speed(0.05)
                    .prefix("Floor ")
                    .suffix("%"),
            );
            ui.add(
                DragValue::new(&mut self.ceil)
                    .range(0.5..=100.)
                    .speed(0.5)
                    .prefix("Ceil ")
                    .suffix("%"),
            );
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

        let addable: Vec<&OverlayCandidate<'_>> = candidates
            .iter()
            .filter(|c| !self.overlays.iter().any(|ov| ov.node_id == c.id))
            .collect();
        if !candidates.is_empty() || !self.overlays.is_empty() {
            ui.horizontal_wrapped(|ui| {
                ui.strong("Overlays");
                if !addable.is_empty() {
                    egui::ComboBox::from_id_salt(("add_overlay", id))
                        .width(180.0)
                        .selected_text("+ Add overlay...")
                        .show_ui(ui, |ui| {
                            for c in &addable {
                                if ui.selectable_label(false, c.label).clicked() {
                                    self.overlays.push(OverlayLayer {
                                        node_id: c.id,
                                        enabled: true,
                                        floor: self.floor,
                                        opacity: 0.7,
                                    });
                                }
                            }
                        });
                }
                let mut remove_idx = None;
                for (idx, ov) in self.overlays.iter_mut().enumerate() {
                    let Some(cand) = candidates.iter().find(|c| c.id == ov.node_id) else {
                        continue;
                    };
                    let swatch = layer_swatch_color(idx + 1);
                    ui.separator();
                    ui.colored_label(swatch, "■");
                    ui.checkbox(&mut ov.enabled, cand.label);
                    ui.add(
                        DragValue::new(&mut ov.floor)
                            .range(0.0..=80.)
                            .speed(0.05)
                            .prefix("Floor ")
                            .suffix("%"),
                    );
                    let mut op_pct = ov.opacity * 100.0;
                    if ui
                        .add(
                            DragValue::new(&mut op_pct)
                                .range(5.0..=100.0)
                                .speed(1.0)
                                .prefix("Opacity ")
                                .suffix("%"),
                        )
                        .changed()
                    {
                        ov.opacity = (op_pct / 100.0).clamp(0.05, 1.0);
                    }
                    if ui
                        .small_button("×")
                        .on_hover_text("Remove overlay")
                        .clicked()
                    {
                        remove_idx = Some(idx);
                    }
                }
                if let Some(idx) = remove_idx {
                    let removed = self.overlays.remove(idx);
                    self.overlay_maps.remove(&removed.node_id);
                }
            });
        }

        let is_mag = self.cfg.polarity == Polarity::Magnitude;
        let primary_style = HeatmapStyle {
            use_magnitude: is_mag,
            floor_pct: self.floor,
            ceil_pct: self.ceil,
            scale: self.scale,
            opacity: 1.0,
            palette_idx: 0,
        };
        let primary_key = primary_style.cache_key();
        let tex_id = match &self.map {
            Some((k, handle)) if *k == primary_key => handle.id(),
            _ => {
                let handle = ui.ctx().load_texture(
                    format!("analysis_2d_{id}"),
                    build_2d_color_image(s, primary_style),
                    TextureOptions::LINEAR,
                );
                let tid = handle.id();
                self.map = Some((primary_key, handle));
                tid
            }
        };

        let mut active_overlay_images = Vec::new();
        let mut active_overlay_hover = Vec::new();
        for (idx, ov) in self.overlays.iter().enumerate() {
            if !ov.enabled || ov.node_id == id {
                continue;
            }
            let Some(cand) = candidates.iter().find(|c| c.id == ov.node_id) else {
                continue;
            };
            if cand.matrix.rows == 0 || cand.matrix.cols == 0 || cand.matrix.data.is_empty() {
                continue;
            }
            let ov_style = HeatmapStyle {
                use_magnitude: is_mag,
                floor_pct: ov.floor,
                ceil_pct: self.ceil,
                scale: self.scale,
                opacity: ov.opacity,
                palette_idx: idx + 1,
            };
            let ov_key = ov_style.cache_key();
            let ov_tex_id = match self.overlay_maps.get(&ov.node_id) {
                Some((k, handle)) if *k == ov_key => handle.id(),
                _ => {
                    let handle = ui.ctx().load_texture(
                        format!("analysis_2d_{id}_ov_{}", ov.node_id),
                        build_2d_color_image(cand.matrix, ov_style),
                        TextureOptions::LINEAR,
                    );
                    let tid = handle.id();
                    self.overlay_maps.insert(ov.node_id, (ov_key, handle));
                    tid
                }
            };
            let ov_a1 = cand
                .matrix
                .meta
                .indirect_axis
                .as_ref()
                .unwrap_or(&cand.matrix.meta.axis);
            let ov_f1 = image_axis(cand.matrix.f1_domain, ov_a1, cand.matrix.rows);
            let ov_f2 = image_axis(
                cand.matrix.f2_domain,
                &cand.matrix.meta.axis,
                cand.matrix.cols,
            );
            active_overlay_images.push((
                cand.label,
                ov_tex_id,
                PlotPoint::new(ov_f2.center, ov_f1.center),
                egui::vec2(ov_f2.size as f32, ov_f1.size as f32),
            ));
            active_overlay_hover.push(HoverLayer {
                label: cand.label,
                matrix: cand.matrix,
                use_magnitude: is_mag,
                noise_sigma: None,
            });
        }

        let primary_hover = HoverLayer {
            label: primary_label,
            matrix: s,
            use_magnitude: is_mag,
            noise_sigma: (report.noise_sigma.is_finite() && report.noise_sigma > 0.0)
                .then_some(report.noise_sigma),
        };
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
                    Some(format_2d_hover(
                        *position,
                        true,
                        true,
                        &primary_hover,
                        &active_overlay_hover,
                    ))
                });
            if reset {
                plot = plot.reset();
            }
            let plane_resp = plot.show(ui, |p| {
                p.image(PlotImage::new(
                    "Plane",
                    tex_id,
                    PlotPoint::new(f2.center, f1.center),
                    egui::vec2(f2.size as f32, f1.size as f32),
                ));
                for &(ov_label, ov_tex_id, ov_center, ov_size) in &active_overlay_images {
                    p.image(PlotImage::new(ov_label, ov_tex_id, ov_center, ov_size));
                }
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
                self.trace_cache.clear();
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
            if a11y::labeled_drag_value(
                ui,
                DragValue::new(&mut f1_ppm)
                    .speed(f1_step)
                    .range(f1_min.min(f1_max)..=f1_min.max(f1_max))
                    .min_decimals(3)
                    .max_decimals(5)
                    .prefix("F1 ")
                    .suffix(" ppm"),
                "Crosshair F1 chemical shift ppm",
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
                    self.trace_cache.clear();
                }
                f1_ppm = a1.index_to_ppm(selected.0, s.rows);
                ui.ctx().request_repaint();
            }
            if a11y::labeled_drag_value(
                ui,
                DragValue::new(&mut f2_ppm)
                    .speed(f2_step)
                    .range(f2_min.min(f2_max)..=f2_min.max(f2_max))
                    .min_decimals(3)
                    .max_decimals(5)
                    .prefix("F2 ")
                    .suffix(" ppm"),
                "Crosshair F2 chemical shift ppm",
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
                    self.trace_cache.clear();
                }
                f2_ppm = a2.index_to_ppm(selected.1, s.cols);
                ui.ctx().request_repaint();
            }
            ui.separator();
            if trace_controls(ui, &mut self.output, &mut self.mode) {
                self.line = None;
                self.trace_cache.clear();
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
                    a11y::clear_live_region(ui, ("explorer_trace_error", id));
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
                    a11y::error_alert_banner(ui, ("explorer_trace_error", id), e);
                }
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
            let trace_resp = spectrum_plot(plot_id_source, ui.available_height().max(80.))
                .id(plot_id)
                .show(ui, |p| {
                    p.line(trace(pts));
                    if p.response().double_clicked() {
                        p.ctx().request_repaint();
                    }
                });
            a11y::draw_focus_ring(
                ui,
                trace_resp.response.rect,
                trace_resp.response.has_focus(),
            );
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

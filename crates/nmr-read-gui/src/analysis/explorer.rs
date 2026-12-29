//! TopSpin-class 2D Explorer: dual-polarity Marching Squares contours, heatmap/hybrid
//! modes, linked top F2 & left F1 projections, refined 2D cross-peak volume integration,
//! multi-plane overlays, interactive crosshairs/slices, and publication 2D SVG export.

use super::{Action, CYAN, GOLD, MINT, spectrum_plot, trace, trace_controls};
use crate::a11y;
use crate::app::export_helpers::build_2d_svg_bytes;
use crate::contours::{ContourCache, draw_cached_contours};
use crate::plot::{
    HeatmapStyle, HoverLayer, IntensityScale, TextureCacheKey, build_2d_color_image,
    format_2d_hover, image_axis, layer_swatch_color,
};
use crate::trace_cache::{TraceCache, TraceChannel, viewport_from_plot_memory};
use egui::{DragValue, TextureHandle, TextureOptions, Ui};
use egui_plot::{
    HLine, HoverPosition, Line, Plot, PlotImage, PlotPoint, PlotPoints, Points, VLine,
};
use egui_snarl::NodeId;
use nmr_core::{Peak2D as CorePeak2D, Signal1D, Signal2D, SvgOptions};
use nmr_dsp::contour::{ContourOptions, pick_peaks_2d_refined};
use nmr_dsp::plane::{self, Axis, PlaneConfig, PlaneReport, Polarity, Projection};
use nmr_workflow::{ExplorerSettings, OverlayLayer, Plot2DMode};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet};

pub(super) struct OverlayCandidate<'a> {
    pub id: usize,
    pub label: &'a str,
    pub matrix: &'a Signal2D,
}

struct ProjectionCache {
    is_mag: bool,
    f2: Vec<[f64; 2]>,
    f1: Vec<[f64; 2]>,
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
    contours: ContourCache,
    #[serde(skip)]
    proj_cache: Option<ProjectionCache>,
    #[serde(skip)]
    refined_peaks: Option<Vec<CorePeak2D>>,
    #[serde(skip)]
    peak_labels: BTreeMap<(usize, usize), String>,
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
            view_mode: Plot2DMode::Contour,
            contour_levels: 12,
            contour_factor: 1.4,
            contour_floor_pct: 5.0,
            show_projections: true,
            map: None,
            overlay_maps: HashMap::new(),
            contours: ContourCache::default(),
            proj_cache: None,
            refined_peaks: None,
            peak_labels: BTreeMap::new(),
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
        self.contours.clear();
        self.proj_cache = None;
        self.refined_peaks = None;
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

    fn contour_options(&self) -> ContourOptions {
        let is_mag = self.cfg.polarity == Polarity::Magnitude;
        ContourOptions {
            base_fraction: (self.contour_floor_pct / 100.0).clamp(0.001, 0.8),
            level_factor: self.contour_factor.clamp(1.05, 3.0),
            num_levels: self.contour_levels.clamp(2, 32),
            positive: !matches!(self.cfg.polarity, Polarity::Negative),
            negative: !is_mag && matches!(self.cfg.polarity, Polarity::Both | Polarity::Negative),
            use_magnitude: is_mag,
        }
    }

    pub fn show(
        &mut self,
        ui: &mut Ui,
        id: usize,
        primary_label: &str,
        s: &Signal2D,
        candidates: &[OverlayCandidate<'_>],
    ) -> Option<Action> {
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

        let old_cfg = self.cfg;
        self.show_peak_filter_bar(ui, s);
        if old_cfg != self.cfg {
            self.report = None;
            self.refined_peaks = None;
        }
        if old_cfg.polarity != self.cfg.polarity {
            self.map = None;
            self.proj_cache = None;
        }

        let report = match self
            .report
            .get_or_insert_with(|| plane::pick_peaks_2d(s, &self.cfg))
        {
            Ok(v) => {
                a11y::clear_live_region(ui, ("explorer_report_error", id));
                v.clone()
            }
            Err(e) => {
                a11y::error_alert_banner(ui, ("explorer_report_error", id), e);
                return None;
            }
        };

        let is_mag = self.cfg.polarity == Polarity::Magnitude;
        let refined = self.ensure_refined_peaks(s, is_mag).clone();

        let (mut download, reset) = self.show_display_bar(ui, id, s, a1, a2, &report, &refined);
        self.show_overlay_bar(ui, id, candidates);

        let selected = self.show_2d_viewport_and_table(
            ui,
            id,
            primary_label,
            s,
            a1,
            a2,
            candidates,
            &report,
            &refined,
            reset,
        );

        let trace_action = self.show_bottom_trace(ui, id, s, a1, a2, selected, is_mag);
        if trace_action.is_some() {
            download = trace_action;
        }
        download
    }

    fn show_peak_filter_bar(&mut self, ui: &mut Ui, s: &Signal2D) {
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
    }

    #[allow(clippy::too_many_arguments)]
    fn show_display_bar(
        &mut self,
        ui: &mut Ui,
        id: usize,
        s: &Signal2D,
        a1: &nmr_core::AxisMeta,
        a2: &nmr_core::AxisMeta,
        report: &PlaneReport,
        refined: &[CorePeak2D],
    ) -> (Option<Action>, bool) {
        let mut download = None;
        let mut reset = false;
        ui.horizontal_wrapped(|ui| {
            ui.colored_label(
                MINT,
                format!("{} / {} peaks", report.peaks.len(), report.total_candidates),
            );
            ui.checkbox(&mut self.markers, "Markers");
            ui.checkbox(&mut self.show_projections, "Projections");
            ui.separator();
            for mode in Plot2DMode::ALL {
                ui.selectable_value(&mut self.view_mode, mode, mode.label());
            }
            if self.view_mode != Plot2DMode::Heatmap {
                ui.add(
                    DragValue::new(&mut self.contour_floor_pct)
                        .range(0.1..=80.0)
                        .speed(0.1)
                        .prefix("Base ")
                        .suffix("%"),
                );
                if a11y::labeled_small_button(ui, "*2", "Raise contour threshold by 2x").clicked() {
                    self.contour_floor_pct = (self.contour_floor_pct * 2.0).min(80.0);
                }
                if a11y::labeled_small_button(ui, "/2", "Lower contour threshold by 2x").clicked() {
                    self.contour_floor_pct = (self.contour_floor_pct * 0.5).max(0.1);
                }
                ui.add(
                    DragValue::new(&mut self.contour_levels)
                        .range(2..=24)
                        .prefix("Levels "),
                );
                ui.add(
                    DragValue::new(&mut self.contour_factor)
                        .range(1.1..=2.5)
                        .speed(0.02)
                        .prefix("×"),
                );
            }
            if self.view_mode != Plot2DMode::Contour {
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
            }
            reset = a11y::action_button(ui, "Full range").clicked();
            if a11y::action_button(ui, "Export 2D SVG").clicked() {
                let c_opts = self.contour_options();
                let svg_opts = SvgOptions {
                    title: Some(s.meta.title.clone()),
                    show_peaks: self.markers,
                    ..Default::default()
                };
                let pks = (!refined.is_empty()).then_some(refined);
                let cached_raw = self.contours.get(id).map(|c| &c.raw);
                if let Ok(bytes) =
                    build_2d_svg_bytes(s, cached_raw, c_opts, &svg_opts, pks, self.show_projections)
                {
                    download = Some(Action::Export("spectrum-2d.svg".into(), bytes));
                }
            }
            if a11y::action_button(ui, "Peaks CSV").clicked() {
                download = Some(Action::Export(
                    "peaks-2d.csv".into(),
                    report.to_csv().into_bytes(),
                ));
            }
            if a11y::action_button(ui, "JSON").clicked() {
                let obj = serde_json::json!({
                    "node": id,
                    "source": s.meta.title,
                    "settings": self.cfg,
                    "f1": a1,
                    "f2": a2,
                    "report": report,
                    "refined_peaks": refined,
                });
                download = Some(Action::Export(
                    "plane.json".into(),
                    serde_json::to_vec_pretty(&obj).unwrap_or_default(),
                ));
            }
        });
        (download, reset)
    }

    fn show_overlay_bar(&mut self, ui: &mut Ui, id: usize, candidates: &[OverlayCandidate<'_>]) {
        let addable: Vec<&OverlayCandidate<'_>> = candidates
            .iter()
            .filter(|c| !self.overlays.iter().any(|ov| ov.node_id == c.id))
            .collect();
        if candidates.is_empty() && self.overlays.is_empty() {
            return;
        }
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
                ui.separator();
                ui.colored_label(layer_swatch_color(idx + 1), "■");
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

    fn ensure_refined_peaks(&mut self, s: &Signal2D, is_mag: bool) -> &Vec<CorePeak2D> {
        let cfg = self.cfg;
        self.refined_peaks.get_or_insert_with(|| {
            let mask = (cfg.exclude_diagonal_ppm > 0.0 && plane::comparable_axes(s))
                .then_some(cfg.exclude_diagonal_ppm);
            pick_peaks_2d_refined(
                s,
                (cfg.min_percent / 100.0).clamp(0.0, 1.0),
                cfg.min_snr,
                2,
                3,
                is_mag,
                mask,
            )
            .unwrap_or_default()
        })
    }

    fn ensure_projections(&mut self, s: &Signal2D, is_mag: bool) -> (&[[f64; 2]], &[[f64; 2]]) {
        let needs = !matches!(&self.proj_cache, Some(c) if c.is_mag == is_mag);
        if needs {
            let kind = if is_mag {
                Projection::MaxMagnitude
            } else {
                Projection::MaxAbs
            };
            let f2 = plane::projection(s, Axis::F2, kind)
                .map(|p| {
                    let n = p.len();
                    let stride = (n / 1024).max(1);
                    (0..n)
                        .step_by(stride)
                        .map(|i| [-p.meta.axis.index_to_ppm(i, n), p.data[i].re])
                        .collect()
                })
                .unwrap_or_default();
            let f1 = plane::projection(s, Axis::F1, kind)
                .map(|p| {
                    let n = p.len();
                    let stride = (n / 1024).max(1);
                    (0..n)
                        .step_by(stride)
                        .map(|i| [p.data[i].re, -p.meta.axis.index_to_ppm(i, n)])
                        .collect()
                })
                .unwrap_or_default();
            self.proj_cache = Some(ProjectionCache { is_mag, f2, f1 });
        }
        let c = self.proj_cache.as_ref().unwrap();
        (c.f2.as_slice(), c.f1.as_slice())
    }

    #[allow(clippy::too_many_arguments)]
    #[expect(
        clippy::too_many_lines,
        reason = "Existing Studio view couples drawing, interaction and accessibility"
    )]
    fn show_2d_viewport_and_table(
        &mut self,
        ui: &mut Ui,
        id: usize,
        primary_label: &str,
        s: &Signal2D,
        a1: &nmr_core::AxisMeta,
        a2: &nmr_core::AxisMeta,
        candidates: &[OverlayCandidate<'_>],
        report: &PlaneReport,
        refined: &[CorePeak2D],
        reset: bool,
    ) -> (usize, usize) {
        let is_mag = self.cfg.polarity == Polarity::Magnitude;
        let show_heatmap = self.view_mode != Plot2DMode::Contour;
        let show_contours = self.view_mode != Plot2DMode::Heatmap;

        let tex_id = show_heatmap.then(|| {
            let style = HeatmapStyle {
                use_magnitude: is_mag,
                floor_pct: self.floor,
                ceil_pct: self.ceil,
                scale: self.scale,
                opacity: if self.view_mode == Plot2DMode::Hybrid {
                    0.55
                } else {
                    1.0
                },
                palette_idx: 0,
            };
            let key = style.cache_key();
            match &self.map {
                Some((k, handle)) if *k == key => handle.id(),
                _ => {
                    let handle = ui.ctx().load_texture(
                        format!("analysis_2d_{id}"),
                        build_2d_color_image(s, style),
                        TextureOptions::LINEAR,
                    );
                    let tid = handle.id();
                    self.map = Some((key, handle));
                    tid
                }
            }
        });

        let (overlay_imgs, overlay_hovers) = self.prepare_overlays(ui, id, candidates, is_mag);
        let contour_opts = self.contour_options();
        if show_contours {
            let _ = self.contours.get_or_build(id, s, contour_opts);
        }
        let (f2_proj_pts, f1_proj_pts) = if self.show_projections {
            let (f2, f1) = self.ensure_projections(s, is_mag);
            (f2.to_vec(), f1.to_vec())
        } else {
            (Vec::new(), Vec::new())
        };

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

        let total_h = (ui.available_height() * 0.60).max(180.0);
        let width = ui.available_width();
        let table_w = (width * 0.32).clamp(260.0, 440.0).min(width * 0.45);
        let canvas_total_w = (width - table_w - 16.0).max(160.0);
        let proj_top_h = if self.show_projections { 56.0 } else { 0.0 };
        let proj_left_w = if self.show_projections { 68.0 } else { 0.0 };
        let map_w = (canvas_total_w - proj_left_w - 6.0).max(100.0);
        let map_h = (total_h - proj_top_h - 6.0).max(120.0);
        let link_f2 = egui::Id::new(("exp2d_link_f2", id));
        let link_f1 = egui::Id::new(("exp2d_link_f1", id));

        ui.horizontal_top(|ui| {
            ui.vertical(|ui| {
                if self.show_projections {
                    ui.horizontal(|ui| {
                        ui.add_space(proj_left_w + 4.0);
                        Plot::new(("exp2d_top_f2", id))
                            .width(map_w)
                            .height(proj_top_h)
                            .link_axis(link_f2, [true, false])
                            .show_axes([false, false])
                            .allow_drag(false)
                            .allow_zoom(false)
                            .allow_scroll(false)
                            .show(ui, |p| {
                                p.line(
                                    Line::new("F2 Proj", PlotPoints::from(f2_proj_pts.clone()))
                                        .color(CYAN)
                                        .width(1.2),
                                );
                            });
                    });
                }
                ui.horizontal_top(|ui| {
                    if self.show_projections {
                        Plot::new(("exp2d_left_f1", id))
                            .width(proj_left_w)
                            .height(map_h)
                            .link_axis(link_f1, [false, true])
                            .show_axes([false, false])
                            .allow_drag(false)
                            .allow_zoom(false)
                            .allow_scroll(false)
                            .show(ui, |p| {
                                p.line(
                                    Line::new("F1 Proj", PlotPoints::from(f1_proj_pts.clone()))
                                        .color(MINT)
                                        .width(1.2),
                                );
                            });
                    }
                    let mut plot = Plot::new(("plane_view", id))
                        .width(map_w)
                        .height(map_h)
                        .link_axis(link_f2, [true, false])
                        .link_axis(link_f1, [false, true])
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
                                &overlay_hovers,
                            ))
                        });
                    if reset {
                        plot = plot.reset();
                    }
                    let contours_ref = show_contours.then(|| self.contours.get(id)).flatten();
                    let plane_resp = plot.show(ui, |p| {
                        if let Some(tid) = tex_id {
                            p.image(PlotImage::new(
                                "Plane",
                                tid,
                                PlotPoint::new(f2.center, f1.center),
                                egui::vec2(f2.size as f32, f1.size as f32),
                            ));
                        }
                        for &(ov_label, ov_tid, ov_center, ov_size) in &overlay_imgs {
                            p.image(PlotImage::new(ov_label, ov_tid, ov_center, ov_size));
                        }
                        if let Some(cached) = contours_ref {
                            draw_cached_contours(p, cached, "2D");
                        }
                        if self.markers {
                            let points: PlotPoints = report
                                .peaks
                                .iter()
                                .map(|pk| [-pk.f2_ppm, -pk.f1_ppm])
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
                    handle_2d_keyboard_step(
                        ui,
                        &plane_resp.response,
                        &mut selected,
                        s.rows,
                        s.cols,
                    );
                    a11y::draw_focus_ring(
                        ui,
                        plane_resp.response.rect,
                        plane_resp.response.has_focus(),
                    );
                });
            });

            self.show_peak_table(
                ui,
                table_w,
                total_h,
                report,
                refined,
                current,
                &mut selected,
            );
        });

        if self.cursor != Some(selected) {
            self.cursor = Some(selected);
            if self.mode.is_none() {
                self.line = None;
                self.trace_cache.clear();
            }
            ui.ctx().request_repaint();
        }
        selected
    }

    #[allow(clippy::type_complexity)]
    fn prepare_overlays<'a>(
        &mut self,
        ui: &Ui,
        id: usize,
        candidates: &'a [OverlayCandidate<'a>],
        is_mag: bool,
    ) -> (
        Vec<(&'a str, egui::TextureId, PlotPoint, egui::Vec2)>,
        Vec<HoverLayer<'a>>,
    ) {
        let mut imgs = Vec::new();
        let mut hovers = Vec::new();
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
            let style = HeatmapStyle {
                use_magnitude: is_mag,
                floor_pct: ov.floor,
                ceil_pct: self.ceil,
                scale: self.scale,
                opacity: ov.opacity,
                palette_idx: idx + 1,
            };
            let key = style.cache_key();
            let tid = match self.overlay_maps.get(&ov.node_id) {
                Some((k, handle)) if *k == key => handle.id(),
                _ => {
                    let handle = ui.ctx().load_texture(
                        format!("analysis_2d_{id}_ov_{}", ov.node_id),
                        build_2d_color_image(cand.matrix, style),
                        TextureOptions::LINEAR,
                    );
                    let tid = handle.id();
                    self.overlay_maps.insert(ov.node_id, (key, handle));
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
            imgs.push((
                cand.label,
                tid,
                PlotPoint::new(ov_f2.center, ov_f1.center),
                egui::vec2(ov_f2.size as f32, ov_f1.size as f32),
            ));
            hovers.push(HoverLayer {
                label: cand.label,
                matrix: cand.matrix,
                use_magnitude: is_mag,
                noise_sigma: None,
            });
        }
        (imgs, hovers)
    }

    #[allow(clippy::too_many_arguments)]
    fn show_peak_table(
        &mut self,
        ui: &mut Ui,
        table_w: f32,
        total_h: f32,
        report: &PlaneReport,
        refined: &[CorePeak2D],
        current: (usize, usize),
        selected: &mut (usize, usize),
    ) {
        ui.vertical(|ui| {
            ui.set_width(table_w);
            ui.colored_label(
                CYAN,
                "Click map, arrow keys when focused, or pick cross-peak",
            );
            egui::ScrollArea::both()
                .max_height((total_h - 30.0).max(70.0))
                .show(ui, |ui| {
                    egui::Grid::new("plane_table")
                        .striped(true)
                        .spacing([10.0, 5.0])
                        .show(ui, |ui| {
                            for head in ["F1 ppm", "F2 ppm", "Volume", "SNR", "Label"] {
                                ui.strong(head);
                            }
                            ui.end_row();
                            for point in &report.peaks {
                                let index = (point.row, point.col);
                                if ui
                                    .selectable_label(
                                        index == current,
                                        format!("{:.3}", point.f1_ppm),
                                    )
                                    .clicked()
                                {
                                    *selected = index;
                                }
                                ui.monospace(format!("{:.3}", point.f2_ppm));
                                let vol = find_refined_volume(refined, point.row, point.col);
                                ui.monospace(
                                    vol.map_or_else(|| "—".into(), |v| format!("{v:.2e}")),
                                );
                                ui.monospace(
                                    point.snr.map_or_else(|| "—".into(), |v| format!("{v:.1}")),
                                );
                                let lbl = self.peak_labels.entry(index).or_default();
                                a11y::labeled_text_edit(
                                    ui,
                                    egui::TextEdit::singleline(lbl).desired_width(58.0),
                                    format!(
                                        "Cross-peak label at {:.2}, {:.2}",
                                        point.f1_ppm, point.f2_ppm
                                    ),
                                );
                                ui.end_row();
                            }
                        });
                });
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn show_bottom_trace(
        &mut self,
        ui: &mut Ui,
        id: usize,
        s: &Signal2D,
        a1: &nmr_core::AxisMeta,
        a2: &nmr_core::AxisMeta,
        mut selected: (usize, usize),
        is_mag: bool,
    ) -> Option<Action> {
        let mut download = None;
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
                selected.0 = nearest_clamped(
                    a1.index_to_ppm(0, s.rows),
                    a1.bin_width_ppm(s.rows),
                    s.rows,
                    f1_ppm,
                );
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
                selected.1 = nearest_clamped(
                    a2.index_to_ppm(0, s.cols),
                    a2.bin_width_ppm(s.cols),
                    s.cols,
                    f2_ppm,
                );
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
                        "Add a linked 1D node and open it in 1D Studio.",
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
                            "trace.csv".into(),
                            nmr_io::export::export_axis_csv(signal).into_bytes(),
                        ));
                    }
                    if a11y::action_button(ui, "NMRPipe").clicked() {
                        download = Some(Action::Export(
                            "trace.ft1".into(),
                            nmr_io::pipe::write_nmrpipe_1d(signal),
                        ));
                    }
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

fn find_refined_volume(refined: &[CorePeak2D], row: usize, col: usize) -> Option<f64> {
    refined
        .iter()
        .find(|p| (p.f1_index - row as f64).abs() <= 1.5 && (p.f2_index - col as f64).abs() <= 1.5)
        .and_then(|p| p.volume)
}

fn handle_2d_keyboard_step(
    ui: &Ui,
    resp: &egui::Response,
    selected: &mut (usize, usize),
    rows: usize,
    cols: usize,
) {
    if !resp.has_focus() {
        return;
    }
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
            *selected = step_cursor(*selected, rows, cols, d_row, d_col);
        }
    });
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

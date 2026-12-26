use crate::engine::EvalResults;
use crate::nodes::NodeOutput;
use crate::trace_cache::{TraceCache, TraceChannel, viewport_from_plot_memory};
use egui::{Color32, ColorImage, TextureHandle, TextureOptions, Ui};
use egui_plot::{
    HoverPosition, Legend, Line, MarkerShape, Plot, PlotBounds, PlotImage, PlotPoint, PlotPoints,
    Points, Text,
};
use nmr_core::{AxisMeta, Domain, Peak, Signal1D, Signal2D};
use std::collections::HashMap;

const PALETTE: &[Color32] = &[
    Color32::from_rgb(0x4f, 0xc3, 0xf7),
    Color32::from_rgb(0xff, 0x8a, 0x65),
    Color32::from_rgb(0x81, 0xc7, 0x84),
    Color32::from_rgb(0xf0, 0x62, 0x92),
    Color32::from_rgb(0xff, 0xd5, 0x4f),
];

/// Active picked peak synchronized between the Peaks table and the 1D plot.
#[derive(Debug, Clone, PartialEq)]
pub struct FocusedPeak {
    pub node_id: usize,
    pub peak_index: usize,
    pub sample_index: usize,
    pub ppm: f64,
    pub intensity: f64,
    pub fwhm_hz: Option<f64>,
    pub pending_zoom: bool,
}

/// Cached display artifacts and interactive selection state for the plot dock.
#[derive(Default)]
pub struct PlotViewState {
    pub(crate) textures_2d: HashMap<usize, TextureHandle>,
    pub(crate) traces_1d: TraceCache,
    pub active_tab: PlotTab,
    pub focused_peak: Option<FocusedPeak>,
}

impl PlotViewState {
    /// Focus a picked peak. When `zoom` is true, switches to the 1D spectrum
    /// tab and queues a one-shot X+Y zoom around the peak.
    pub fn focus_peak(&mut self, node_id: usize, peak_index: usize, peak: &Peak, zoom: bool) {
        self.focused_peak = Some(FocusedPeak {
            node_id,
            peak_index,
            sample_index: peak.index,
            ppm: peak.ppm,
            intensity: peak.intensity,
            fwhm_hz: peak.fwhm_hz,
            pending_zoom: zoom,
        });
        if zoom {
            self.active_tab = PlotTab::Spectrum1D;
        }
    }

    pub fn take_pending_zoom(&mut self) -> Option<FocusedPeak> {
        let focused = self.focused_peak.as_mut()?;
        if focused.pending_zoom {
            focused.pending_zoom = false;
            Some(focused.clone())
        } else {
            None
        }
    }

    pub fn is_peak_focused(&self, node_id: usize, peak_index: usize, peak: &Peak) -> bool {
        let Some(focused) = &self.focused_peak else {
            return false;
        };
        (focused.node_id == node_id && focused.peak_index == peak_index)
            || peak_matches(focused, peak)
    }

    pub fn clear_stale_focus(&mut self, eval: &EvalResults) {
        let Some(focused) = &self.focused_peak else {
            return;
        };
        let still_present = eval.outputs.iter().any(|(id, out)| match out {
            NodeOutput::Peaks(pk_list) => {
                (id.0 == focused.node_id && focused.peak_index < pk_list.peaks.len())
                    || pk_list.peaks.iter().any(|p| peak_matches(focused, p))
            }
            NodeOutput::Plot1D {
                peaks: Some(pk_list),
                ..
            } => {
                (id.0 == focused.node_id && focused.peak_index < pk_list.peaks.len())
                    || pk_list.peaks.iter().any(|p| peak_matches(focused, p))
            }
            _ => false,
        });
        if !still_present {
            self.focused_peak = None;
        }
    }
}

fn peak_matches(focused: &FocusedPeak, peak: &Peak) -> bool {
    focused.sample_index == peak.index
        && (focused.ppm - peak.ppm).abs() < 1e-6
        && (focused.intensity - peak.intensity).abs() < 1e-6
}

fn peak_zoom_bounds(
    sig: &Signal1D,
    focused: &FocusedPeak,
    use_magnitude: bool,
) -> Option<([f64; 2], [f64; 2])> {
    let n = sig.len();
    if n < 2 {
        return None;
    }
    let y_of = |c: num_complex::Complex64| if use_magnitude { c.norm() } else { c.re };
    match sig.domain {
        Domain::Frequency => {
            let ax = &sig.meta.axis;
            let sw = ax.sw_ppm().abs();
            let half_ppm = focused
                .fwhm_hz
                .filter(|&w| w.is_finite() && w > 0.0 && ax.spectrometer_freq_mhz > 0.0)
                .map(|w| (w / ax.spectrometer_freq_mhz * 8.0).clamp(0.05, (sw * 0.1).max(0.05)))
                .unwrap_or_else(|| (sw * 0.03).clamp(0.05, 0.25));
            let hi = focused.ppm + half_ppm;
            let lo = focused.ppm - half_ppm;
            let first = ax.index_to_ppm(0, n);
            let step = ax.bin_width_ppm(n);
            let mut y_min = focused.intensity;
            let mut y_max = focused.intensity;
            if step.is_finite() && step > 0.0 {
                let start = (((first - hi) / step).floor().max(0.0) as usize).min(n);
                let stop =
                    ((((first - lo) / step).ceil().max(0.0) as usize).saturating_add(1)).min(n);
                for &c in &sig.data[start..stop] {
                    let y = y_of(c);
                    if y.is_finite() {
                        y_min = y_min.min(y);
                        y_max = y_max.max(y);
                    }
                }
            }
            let y_span = (y_max - y_min).abs();
            let y_pad = if y_span > 0.0 {
                0.15 * y_span
            } else {
                y_max.abs().max(1.0) * 0.15
            };
            Some(([-hi, y_min - y_pad], [-lo, y_max + y_pad]))
        }
        Domain::Time => {
            let dwell = sig.meta.axis.dwell_time_s();
            if !dwell.is_finite() || dwell <= 0.0 {
                return None;
            }
            let center_t = focused.sample_index as f64 * dwell;
            let half_t = ((n as f64 * dwell) * 0.03).max(dwell * 5.0);
            let start = (((center_t - half_t) / dwell).floor().max(0.0) as usize).min(n);
            let stop =
                ((((center_t + half_t) / dwell).ceil().max(0.0) as usize).saturating_add(1)).min(n);
            let mut y_min = focused.intensity;
            let mut y_max = focused.intensity;
            for &c in &sig.data[start..stop] {
                let y = y_of(c);
                if y.is_finite() {
                    y_min = y_min.min(y);
                    y_max = y_max.max(y);
                }
            }
            let y_span = (y_max - y_min).abs();
            let y_pad = if y_span > 0.0 {
                0.15 * y_span
            } else {
                y_max.abs().max(1.0) * 0.15
            };
            Some((
                [center_t - half_t, y_min - y_pad],
                [center_t + half_t, y_max + y_pad],
            ))
        }
    }
}

fn resolve_peak_source(
    eval: &EvalResults,
    fallback_node_id: usize,
    fallback_idx: usize,
    peak: &Peak,
) -> (usize, usize) {
    let mut sorted: Vec<_> = eval.outputs.iter().collect();
    sorted.sort_by_key(|(id, _)| id.0);
    for (id, out) in sorted {
        if let NodeOutput::Peaks(pk_list) = out
            && let Some(idx) = pk_list.peaks.iter().position(|p| {
                p.index == peak.index
                    && (p.ppm - peak.ppm).abs() < 1e-6
                    && (p.intensity - peak.intensity).abs() < 1e-6
            })
        {
            return (id.0, idx);
        }
    }
    (fallback_node_id, fallback_idx)
}

impl PlotViewState {
    pub(crate) fn clear_caches(&mut self) {
        self.textures_2d.clear();
        self.traces_1d.clear();
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PlotTab {
    #[default]
    Spectrum1D,
    Matrix2D,
    PeaksAndMetrics,
}

/// Render the interactive 1D / 2D NMR visualization dock and peak/metrics inspection tables.
pub fn show_plot_dock(ui: &mut Ui, eval: &EvalResults, state: &mut PlotViewState) {
    let has_1d = eval
        .outputs
        .values()
        .any(|v| matches!(v, NodeOutput::Plot1D { visible: true, .. }));
    let has_2d = eval
        .outputs
        .values()
        .any(|v| matches!(v, NodeOutput::Plot2D { visible: true, .. }));

    if has_2d && !has_1d && state.active_tab == PlotTab::Spectrum1D {
        state.active_tab = PlotTab::Matrix2D;
    } else if has_1d && !has_2d && state.active_tab == PlotTab::Matrix2D {
        state.active_tab = PlotTab::Spectrum1D;
    }

    ui.horizontal(|ui| {
        ui.selectable_value(
            &mut state.active_tab,
            PlotTab::Spectrum1D,
            "📈 1D Spectrum / FID",
        );
        ui.selectable_value(&mut state.active_tab, PlotTab::Matrix2D, "🟦 2D Heatmap");
        ui.selectable_value(
            &mut state.active_tab,
            PlotTab::PeaksAndMetrics,
            "📊 Peaks & SNR Metrics",
        );
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.weak(format!("Eval: {:.2} ms", eval.total_ms));
        });
    });
    ui.separator();

    state.clear_stale_focus(eval);

    match state.active_tab {
        PlotTab::Spectrum1D => show_1d_plot(ui, eval, state),
        PlotTab::Matrix2D => show_2d_plot(ui, eval, state),
        PlotTab::PeaksAndMetrics => show_peaks_and_metrics(ui, eval, state),
    }
}

fn show_1d_plot(ui: &mut Ui, eval: &EvalResults, state: &mut PlotViewState) {
    let mut plots_1d: Vec<_> = eval
        .outputs
        .iter()
        .filter_map(|(id, v)| match v {
            NodeOutput::Plot1D {
                label,
                signal,
                peaks,
                visible: true,
                show_real,
                show_imag,
                show_magnitude,
                show_baseline,
            } => Some((
                id.0,
                label,
                signal,
                peaks,
                *show_real,
                *show_imag,
                *show_magnitude,
                *show_baseline,
            )),
            _ => None,
        })
        .collect();
    plots_1d.sort_by_key(|(id, ..)| *id);

    if plots_1d.is_empty() {
        ui.centered_and_justified(|ui| {
            ui.label("Connect a signal to a '1D Spectrum Plot' node (and enable Visible) to view spectra.");
        });
        return;
    }

    // One plot has one x-axis: traces from the other domain (time FID vs
    // frequency spectrum) cannot share it, so only the first (lowest-id)
    // trace's domain is shown and the rest are named, not silently drawn
    // on a meaningless axis.
    let plot_domain = plots_1d.first().map(|(_, _, s, ..)| s.domain);
    let is_freq = plot_domain == Some(Domain::Frequency);
    let shown: Vec<_> = plots_1d
        .iter()
        .copied()
        .filter(|(_, _, s, ..)| Some(s.domain) == plot_domain)
        .collect();
    let skipped = plots_1d.len() - shown.len();
    if skipped > 0 {
        ui.weak(format!(
            "Skipping {skipped} visible 1D plot(s) from the other domain: time traces and frequency spectra cannot share one axis"
        ));
    }

    if let Some(focused) = state.focused_peak.clone() {
        ui.horizontal_wrapped(|ui| {
            ui.colored_label(
                Color32::from_rgb(0xff, 0xd5, 0x4f),
                format!(
                    "Focused peak: {:.4} ppm (intensity {:.4})",
                    focused.ppm, focused.intensity
                ),
            );
            if ui.small_button("Zoom").clicked()
                && let Some(fp) = &mut state.focused_peak
            {
                fp.pending_zoom = true;
            }
            if ui.small_button("Clear").clicked() {
                state.focused_peak = None;
            }
        });
    }

    let plot_id = ui.make_persistent_id("nmr_1d_plot");
    let (mut x_range, buckets) = viewport_from_plot_memory(
        ui.ctx(),
        plot_id,
        ui.available_width(),
        ui.pixels_per_point(),
        false,
    );

    let pending_bounds = state.take_pending_zoom().and_then(|pending| {
        let target = shown
            .iter()
            .find(|(nid, _, _, peaks, ..)| {
                peaks.as_ref().is_some_and(|pl| {
                    (*nid == pending.node_id && pending.peak_index < pl.peaks.len())
                        || pl.peaks.iter().any(|p| peak_matches(&pending, p))
                })
            })
            .or_else(|| shown.first());
        target.and_then(|(_, _, sig, _, show_re, _, show_mag, _)| {
            peak_zoom_bounds(sig, &pending, !*show_re && *show_mag)
        })
    });
    if let Some((min, max)) = pending_bounds {
        x_range = Some((min[0], max[0]));
    }

    for (id, _label, sig, _peaks, show_re, show_im, show_mag, show_bl) in &shown {
        if *show_re {
            state
                .traces_1d
                .prepare(*id, TraceChannel::Real, sig, x_range, buckets);
        }
        if *show_im {
            state
                .traces_1d
                .prepare(*id, TraceChannel::Imag, sig, x_range, buckets);
        }
        if *show_mag {
            state
                .traces_1d
                .prepare(*id, TraceChannel::Magnitude, sig, x_range, buckets);
        }
        if *show_bl
            && let Some(bl) = &sig.baseline
            && bl.len() == sig.len()
        {
            state
                .traces_1d
                .prepare(*id, TraceChannel::Baseline, sig, x_range, buckets);
        }
    }

    let plot = Plot::new("nmr_1d_plot")
        .id(plot_id)
        .legend(Legend::default())
        .label_formatter(move |pos| {
            let (HoverPosition::NearDataPoint { position, .. }
            | HoverPosition::Elsewhere { position }) = pos;
            let x = if is_freq {
                format!("{:.5} ppm", -position.x)
            } else {
                format!("{:.6} s", position.x)
            };
            Some(format!("{x}\n{:.5}", position.y))
        })
        .x_axis_label(if is_freq {
            "Chemical Shift (ppm)"
        } else {
            "Time (s)"
        })
        .y_axis_label("Intensity")
        .x_axis_formatter(move |mark, _range| {
            if is_freq {
                format!("{:.2}", -mark.value)
            } else {
                format!("{:.3}", mark.value)
            }
        });

    let traces = &state.traces_1d;
    let focused_peak = state.focused_peak.as_ref();
    let mut clicked_peak: Option<(usize, usize, Peak)> = None;
    plot.show(ui, |plot_ui| {
        let mut rendered_peaks: Vec<(usize, usize, &Peak, f64)> = Vec::new();
        for (idx, (node_id, label, sig, peaks, show_re, show_im, show_mag, show_bl)) in
            shown.iter().enumerate()
        {
            let base_color = PALETTE[idx % PALETTE.len()];

            if *show_re
                && let Some(pts) = traces.get(*node_id, TraceChannel::Real)
            {
                plot_ui.line(
                    Line::new(format!("{label} (Re)"), PlotPoints::Borrowed(pts))
                        .color(base_color)
                        .width(1.6),
                );
            }
            if *show_im
                && let Some(pts) = traces.get(*node_id, TraceChannel::Imag)
            {
                plot_ui.line(
                    Line::new(format!("{label} (Im)"), PlotPoints::Borrowed(pts))
                        .color(base_color.gamma_multiply(0.6))
                        .width(1.0),
                );
            }
            if *show_mag
                && let Some(pts) = traces.get(*node_id, TraceChannel::Magnitude)
            {
                plot_ui.line(
                    Line::new(format!("{label} (|Mag|)"), PlotPoints::Borrowed(pts))
                        .color(Color32::from_rgb(0xba, 0x68, 0xc8))
                        .width(1.4),
                );
            }
            if *show_bl
                && let Some(bl) = &sig.baseline
                && bl.len() == sig.len()
                && let Some(pts) = traces.get(*node_id, TraceChannel::Baseline)
            {
                plot_ui.line(
                    Line::new(format!("{label} (Baseline)"), PlotPoints::Borrowed(pts))
                        .color(Color32::from_rgb(0xef, 0x53, 0x50))
                        .width(1.2),
                );
            }
            if let Some(pk_list) = peaks {
                let pk_pts: PlotPoints = pk_list
                    .peaks
                    .iter()
                    .enumerate()
                    .map(|(p_idx, p)| {
                        let x = if sig.domain == Domain::Frequency {
                            -p.ppm
                        } else {
                            p.index as f64 * sig.meta.axis.dwell_time_s()
                        };
                        rendered_peaks.push((*node_id, p_idx, p, x));
                        [x, p.intensity]
                    })
                    .collect();
                plot_ui.points(
                    Points::new(format!("{label} Peaks"), pk_pts)
                        .color(Color32::from_rgb(0xff, 0xd5, 0x4f))
                        .radius(4.0),
                );
            }
        }

        if let Some(focused) = focused_peak {
            let fx = if is_freq {
                -focused.ppm
            } else {
                shown.first().map_or(0.0, |(_, _, s, ..)| {
                    focused.sample_index as f64 * s.meta.axis.dwell_time_s()
                })
            };
            plot_ui.points(
                Points::new("Focused Peak", vec![[fx, focused.intensity]])
                    .shape(MarkerShape::Diamond)
                    .color(Color32::from_rgb(0xff, 0x52, 0x52))
                    .radius(7.0),
            );
            let caption = if is_freq {
                format!("{:.4} ppm", focused.ppm)
            } else {
                format!("{fx:.5} s")
            };
            plot_ui.text(
                Text::new(
                    "focused_peak_label",
                    PlotPoint::new(fx, focused.intensity),
                    caption,
                )
                .color(Color32::from_rgb(0xff, 0xd5, 0x4f)),
            );
        }

        if let Some((min, max)) = pending_bounds {
            plot_ui.set_plot_bounds(PlotBounds::from_min_max(min, max));
            plot_ui.ctx().request_repaint();
        }
        if plot_ui.response().double_clicked() {
            plot_ui.ctx().request_repaint();
        }

        if plot_ui.response().clicked()
            && let Some(ptr) = plot_ui.pointer_coordinate()
        {
            let ptr_screen = plot_ui.screen_from_plot(ptr);
            let mut best: Option<(f32, usize, usize, &Peak)> = None;
            for &(nid, p_idx, peak, x) in &rendered_peaks {
                let p_screen = plot_ui.screen_from_plot(PlotPoint::new(x, peak.intensity));
                let dist = ptr_screen.distance(p_screen);
                if dist <= 14.0 && best.as_ref().is_none_or(|b| dist < b.0) {
                    best = Some((dist, nid, p_idx, peak));
                }
            }
            if let Some((_, nid, p_idx, peak)) = best {
                let (resolved_node, resolved_idx) = resolve_peak_source(eval, nid, p_idx, peak);
                clicked_peak = Some((resolved_node, resolved_idx, peak.clone()));
            }
        }
    });
    if let Some((nid, p_idx, peak)) = clicked_peak {
        state.focus_peak(nid, p_idx, &peak, false);
    }
}

fn show_2d_plot(ui: &mut Ui, eval: &EvalResults, state: &mut PlotViewState) {
    // Deterministic choice (lowest node id) when several heatmaps are
    // visible; HashMap iteration previously picked one at random per frame.
    let mut plots_2d: Vec<_> = eval
        .outputs
        .iter()
        .filter_map(|(id, v)| match v {
            NodeOutput::Plot2D {
                label,
                matrix,
                visible: true,
                use_magnitude,
                floor_pct,
            } => Some((id.0, label, matrix, *use_magnitude, *floor_pct)),
            _ => None,
        })
        .collect();
    plots_2d.sort_by_key(|(id, ..)| *id);

    let Some((id, label, matrix, use_mag, floor_pct)) = plots_2d.first().copied() else {
        ui.centered_and_justified(|ui| {
            ui.label("Connect a 2D dataset or Synthetic 2D COSY -> 2D FFT -> 2D Heatmap Plot.");
        });
        return;
    };
    if plots_2d.len() > 1 {
        ui.weak(format!(
            "Showing '{label}' ({} visible 2D plots; lowest node id wins — hide the others to switch)",
            plots_2d.len()
        ));
    }
    if matrix.rows == 0 || matrix.cols == 0 || matrix.data.is_empty() {
        ui.centered_and_justified(|ui| {
            ui.label("2D matrix is empty — nothing to display.");
        });
        return;
    }

    let tex_handle = state.textures_2d.entry(id).or_insert_with(|| {
        let img = build_2d_color_image(matrix, use_mag, floor_pct);
        ui.ctx()
            .load_texture(format!("nmr_matrix_{id}"), img, TextureOptions::LINEAR)
    });

    let f1_axis = matrix
        .meta
        .indirect_axis
        .as_ref()
        .unwrap_or(&matrix.meta.axis);
    let f2 = image_axis(matrix.f2_domain, &matrix.meta.axis, matrix.cols);
    let f1 = image_axis(matrix.f1_domain, f1_axis, matrix.rows);

    let center = PlotPoint::new(f2.center, f1.center);
    let size = egui::vec2(f2.size as f32, f1.size as f32);
    let (f2_freq, f1_freq) = (f2.is_freq, f1.is_freq);

    Plot::new("nmr_2d_heatmap")
        .label_formatter(move |pos| {
            let (HoverPosition::NearDataPoint { position, .. }
            | HoverPosition::Elsewhere { position }) = pos;
            let label = |v: f64, freq| {
                if freq {
                    format!("{:.5} ppm", -v)
                } else {
                    format!("{v:.6} s")
                }
            };
            Some(format!(
                "F1  {}\nF2  {}",
                label(position.y, f1_freq),
                label(position.x, f2_freq)
            ))
        })
        .x_axis_label(if f2_freq { "F2 (ppm)" } else { "F2 (time, s)" })
        .y_axis_label(if f1_freq { "F1 (ppm)" } else { "F1 (time, s)" })
        .x_axis_formatter(move |mark, _| {
            if f2_freq {
                format!("{:.2}", -mark.value)
            } else {
                format!("{:.3}", mark.value)
            }
        })
        .y_axis_formatter(move |mark, _| {
            if f1_freq {
                format!("{:.2}", -mark.value)
            } else {
                format!("{:.3}", mark.value)
            }
        })
        .show(ui, |plot_ui| {
            plot_ui.image(PlotImage::new(label, tex_handle.id(), center, size));
        });
}

/// Plot-space placement (center + extent) for one heatmap axis.
///
/// Frequency: derived from the TRUE first/last bin centers via
/// `AxisMeta::index_to_ppm`, whose spacing is SW/N, extended by half a bin
/// beyond each outer center so every pixel covers its bin (total extent
/// SW). The old code stretched the image between `left_ppm` and
/// `right_ppm` as if those were pixel edges, shifting peaks by up to half
/// a bin. Plot coordinates are negated ppm so downfield increases
/// leftwards, as in conventional NMR plots.
///
/// Time: centers are `0, dwell, ..., (N-1)*dwell` with `dwell = 1/SW`, same
/// half-bin extension; labels/formatters then show seconds, not ppm.
pub(crate) struct ImageAxis {
    pub(crate) center: f64,
    pub(crate) size: f64,
    is_freq: bool,
}

pub(crate) fn image_axis(domain: Domain, axis: &AxisMeta, n: usize) -> ImageAxis {
    match domain {
        Domain::Frequency => {
            if n == 0 {
                return ImageAxis {
                    center: -axis.carrier_ppm,
                    size: axis.sw_ppm().abs().max(1e-12),
                    is_freq: true,
                };
            }
            let first = axis.index_to_ppm(0, n);
            let last = axis.index_to_ppm(n - 1, n);
            let span = (first - last).abs();
            // Bin spacing from the true centers (SW/N on corrected axes);
            // a single bin spans the whole spectral width.
            let spacing = if n > 1 {
                span / (n - 1) as f64
            } else {
                axis.sw_ppm().abs()
            };
            ImageAxis {
                center: -0.5 * (first + last),
                size: (span + spacing).max(1e-12),
                is_freq: true,
            }
        }
        Domain::Time => {
            let dwell = axis.dwell_time_s();
            if n == 0 {
                return ImageAxis {
                    center: 0.0,
                    size: dwell.abs().max(1e-12),
                    is_freq: false,
                };
            }
            let last = (n - 1) as f64 * dwell;
            ImageAxis {
                center: 0.5 * last,
                size: (last + dwell).abs().max(1e-12),
                is_freq: false,
            }
        }
    }
}

pub(crate) fn build_2d_color_image(
    matrix: &Signal2D,
    use_magnitude: bool,
    floor_pct: f64,
) -> ColorImage {
    // Pool large planes by absolute maximum for display only. Preserve
    // narrow lines without exceeding common WebGL texture limits, and
    // always use the original bins for measurements and exports.
    let width = matrix.cols.min(4096);
    let height = matrix.rows.min(4096);
    if width == 0 || height == 0 {
        return ColorImage {
            size: [1, 1],
            source_size: egui::vec2(1.0, 1.0),
            pixels: vec![Color32::TRANSPARENT],
        };
    }
    let mut values = vec![0.0_f32; width * height];
    let mut max_val = 0.0f64;
    let value = |c: &num_complex::Complex64| if use_magnitude { c.norm() } else { c.re };
    for c in &matrix.data {
        let v = value(c);
        if v.is_finite() {
            max_val = max_val.max(v.abs());
        }
    }
    if max_val > 0.0 {
        for (r, row) in matrix
            .data
            .chunks(matrix.cols)
            .take(matrix.rows)
            .enumerate()
        {
            let y = height - 1 - ((r as u64 * height as u64) / matrix.rows as u64) as usize;
            for (c, z) in row.iter().enumerate() {
                let x = ((c as u64 * width as u64) / matrix.cols as u64) as usize;
                let v = (value(z) / max_val) as f32;
                let bin = &mut values[y * width + x];
                if v.is_finite() && v.abs() > bin.abs() {
                    *bin = v;
                }
            }
        }
    }
    let floor = floor_pct.clamp(0.0, 80.0) / 100.0;
    let mut pixels = Vec::with_capacity(values.len());
    for v in values {
        let v = f64::from(v);
        let norm = ((v.abs() - floor) / (1.0 - floor)).clamp(0.0, 1.0);
        let alpha = if norm <= 0.005 { 30 } else { 255 };
        let (r, g, b) = if !use_magnitude && v < 0.0 {
            // Signed display: negative peaks must not look like positive
            // ones (the old code plotted |v| for both). Blue ramp for
            // negative, warm ramp below for positive.
            (
                (60.0 * norm.powf(0.7)) as u8,
                (140.0 * norm.powf(1.2)) as u8,
                (255.0 * norm.powf(0.55)) as u8,
            )
        } else {
            // Inferno-inspired perceptual ramp on dark background
            (
                (255.0 * (norm.powf(0.55))) as u8,
                (255.0 * (norm.powf(1.35) * 0.9)) as u8,
                (255.0 * ((1.0 - (norm - 0.35).abs() * 1.6).max(0.06))) as u8,
            )
        };
        pixels.push(Color32::from_rgba_unmultiplied(r, g, b, alpha));
    }
    ColorImage {
        size: [width, height],
        source_size: egui::vec2(matrix.cols as f32, matrix.rows as f32),
        pixels,
    }
}

fn show_peaks_and_metrics(ui: &mut Ui, eval: &EvalResults, state: &mut PlotViewState) {
    let mut clicked_focus: Option<(usize, usize, Peak)> = None;
    egui::ScrollArea::vertical().show(ui, |ui| {
        ui.heading("Denoising & Quality Comparison");
        // Sorted by node id so tables do not reshuffle between frames
        // (HashMap iteration order is arbitrary).
        let mut sorted: Vec<_> = eval.outputs.iter().collect();
        sorted.sort_by_key(|(id, _)| id.0);
        let mut any_metric = false;
        for (id, out) in &sorted {
            if let NodeOutput::Metrics(m) = out {
                any_metric = true;
                ui.group(|ui| {
                    ui.strong(format!("Node #{} Metrics", id.0));
                    ui.label(format!(
                        "SNR: {:.2} dB (linear {:.1}) | Noise sigma: {:.4e}",
                        m.snr_db, m.snr_linear, m.noise_sigma
                    ));
                    if let Some(rmse) = m.rmse {
                        ui.label(format!(
                            "RMSE: {:.5} | PSNR: {:.2} dB | SSIM: {:.4}",
                            rmse,
                            m.psnr_db.unwrap_or(0.0),
                            m.ssim.unwrap_or(0.0)
                        ));
                    }
                });
            }
        }
        if !any_metric {
            ui.weak("Add or connect a 'Compare SNR / SSIM' node to evaluate denoising metrics.");
        }

        ui.add_space(10.0);
        ui.heading("Picked Resonance Peaks");
        ui.weak("Click any peak row to focus and zoom on the 1D spectrum.");
        for (id, out) in &sorted {
            if let NodeOutput::Peaks(pk_list) = out {
                ui.strong(format!(
                    "Node #{} — {} peaks (noise sigma = {:.3e})",
                    id.0,
                    pk_list.peaks.len(),
                    pk_list.noise_sigma
                ));
                egui::Grid::new(format!("peaks_grid_{}", id.0))
                    .striped(true)
                    .show(ui, |ui| {
                        ui.strong("#");
                        ui.strong("Shift (ppm)");
                        ui.strong("Freq (Hz)");
                        ui.strong("Intensity");
                        ui.strong("FWHM (Hz)");
                        ui.strong("SNR");
                        ui.end_row();
                        for (idx, p) in pk_list.peaks.iter().enumerate() {
                            let selected = state.is_peak_focused(id.0, idx, p);
                            let mut row_clicked = false;
                            let cells = [
                                format!("{}", idx + 1),
                                format!("{:.4}", p.ppm),
                                format!("{:.2}", p.hz),
                                format!("{:.4}", p.intensity),
                                p.fwhm_hz
                                    .map(|w| format!("{w:.2}"))
                                    .unwrap_or_else(|| "-".into()),
                                format!("{:.1}", p.snr),
                            ];
                            for text in cells {
                                if ui.selectable_label(selected, text).clicked() {
                                    row_clicked = true;
                                }
                            }
                            if row_clicked {
                                clicked_focus = Some((id.0, idx, p.clone()));
                            }
                            ui.end_row();
                        }
                    });
                ui.add_space(8.0);
            }
        }
    });
    if let Some((node_id, idx, peak)) = clicked_focus {
        state.focus_peak(node_id, idx, &peak, true);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nmr_core::AcquisitionParams;
    use num_complex::Complex64;

    fn matrix(rows: usize, cols: usize, vals: &[f64]) -> Signal2D {
        Signal2D::new(
            rows,
            cols,
            vals.iter().map(|&v| Complex64::new(v, 0.0)).collect(),
            Domain::Frequency,
            Domain::Frequency,
            AcquisitionParams::default(),
        )
    }

    #[test]
    fn first_matrix_row_maps_to_the_bottom_of_the_texture() {
        let horizontal = build_2d_color_image(&matrix(1, 2, &[3.0, 12.0]), true, 0.0);
        let vertical = build_2d_color_image(&matrix(2, 1, &[3.0, 12.0]), true, 0.0);
        assert_eq!(
            vertical.pixels,
            [horizontal.pixels[1], horizontal.pixels[0]]
        );
    }

    #[test]
    fn display_pooling_keeps_small_peaks_and_the_original_samples() {
        let mut v = vec![0.; 8192];
        v[2001] = -4.;
        let s = matrix(1, 8192, &v);
        let img = build_2d_color_image(&s, false, 10.);
        assert_eq!(img.size, [4096, 1]);
        assert_ne!(img.pixels[1000], img.pixels[0]);
        assert_eq!(s.data[2001].re, -4.);
    }

    #[test]
    fn signed_display_distinguishes_negative_peaks() {
        let m = matrix(1, 2, &[1.0, -1.0]);
        let signed = build_2d_color_image(&m, false, 0.0);
        assert_eq!(signed.size, [2, 1]);
        assert_ne!(
            signed.pixels[0], signed.pixels[1],
            "negative peak must not render as positive"
        );
        let mag = build_2d_color_image(&m, true, 0.0);
        assert_eq!(
            mag.pixels[0], mag.pixels[1],
            "magnitude display treats +/- alike"
        );
    }

    #[test]
    fn empty_and_malformed_matrices_do_not_panic() {
        let empty = matrix(0, 0, &[]);
        let img = build_2d_color_image(&empty, true, 5.0);
        assert_eq!(img.size, [1, 1]);
        assert_eq!(img.pixels.len(), 1);

        // Data length disagreeing with rows*cols (hand-edited JSON path):
        // pixels are padded so count always matches the declared size.
        let malformed = Signal2D {
            rows: 2,
            cols: 2,
            data: vec![Complex64::new(1.0, 0.0)],
            f2_domain: Domain::Frequency,
            f1_domain: Domain::Frequency,
            meta: AcquisitionParams::default(),
        };
        let img = build_2d_color_image(&malformed, true, 5.0);
        assert_eq!(img.size, [2, 2]);
        assert_eq!(img.pixels.len(), 4);
    }

    fn freq_axis() -> AxisMeta {
        AxisMeta {
            spectrometer_freq_mhz: 500.0,
            spectral_width_hz: 6000.0,
            offset_ppm: Some(11.0),
            carrier_ppm: 5.0,
            ..Default::default()
        }
    }

    #[test]
    fn freq_image_axis_uses_true_first_last_bin_centers() {
        // Regression test: the image must be centered on the midpoint of
        // the true first/last bin centers (AxisMeta SW/N spacing via
        // index_to_ppm) and extend half a bin beyond each outer center,
        // not stretch edge-to-edge between left_ppm and right_ppm.
        let axis = freq_axis();
        let n = 5usize;
        let first = axis.index_to_ppm(0, n);
        let last = axis.index_to_ppm(n - 1, n);
        let span = (first - last).abs();
        let ia = image_axis(Domain::Frequency, &axis, n);
        assert!(ia.is_freq);
        assert!(
            (-ia.center - 0.5 * (first + last)).abs() < 1e-9,
            "center ppm {} != midpoint of centers {}..{}",
            -ia.center,
            first,
            last
        );
        let spacing = span / (n - 1) as f64;
        assert!(
            (ia.size - (span + spacing)).abs() < 1e-9,
            "size {} != span {span} + one bin {spacing}",
            ia.size
        );
        assert!(
            ia.size > span,
            "half-bin padding beyond outer centers required"
        );
    }

    #[test]
    fn freq_image_axis_single_and_zero_bins() {
        let axis = freq_axis();
        let one = image_axis(Domain::Frequency, &axis, 1);
        assert!(one.is_freq);
        assert_eq!(one.size, axis.sw_ppm());
        assert!((one.center + axis.index_to_ppm(0, 1)).abs() < 1e-9);
        let zero = image_axis(Domain::Frequency, &axis, 0);
        assert!(zero.is_freq);
        assert_eq!(zero.size, axis.sw_ppm());
        assert!(zero.size > 0.0 && zero.center.is_finite());
    }

    #[test]
    fn time_image_axis_uses_seconds_not_ppm() {
        // Time-domain axes must be placed in seconds (0..(N-1)/SW) so the
        // F1/F2 labels can say "time, s" instead of mislabelling as ppm.
        let axis = AxisMeta {
            spectral_width_hz: 1000.0,
            ..Default::default()
        };
        let dwell = axis.dwell_time_s();
        let ia = image_axis(Domain::Time, &axis, 4);
        assert!(!ia.is_freq);
        assert!(
            (ia.center - 1.5 * dwell).abs() < 1e-12,
            "center {}",
            ia.center
        );
        assert!((ia.size - 4.0 * dwell).abs() < 1e-12, "size {}", ia.size);

        let one = image_axis(Domain::Time, &axis, 1);
        assert!(!one.is_freq);
        assert_eq!(one.center, 0.0);
        assert_eq!(one.size, dwell);
    }

    #[test]
    fn peak_focus_state_switches_tab_queues_zoom_and_prunes_stale_focus() {
        use egui_snarl::NodeId;
        use nmr_core::PeakList;

        let peak = Peak {
            index: 120,
            ppm: 3.65,
            hz: 1825.0,
            intensity: 4.5,
            fwhm_hz: Some(3.0),
            snr: 25.0,
        };
        let mut state = PlotViewState {
            active_tab: PlotTab::PeaksAndMetrics,
            ..Default::default()
        };

        // Clicking a table row focuses the peak, switches to 1D plot, and queues a zoom.
        state.focus_peak(7, 2, &peak, true);
        assert_eq!(state.active_tab, PlotTab::Spectrum1D);
        assert!(state.is_peak_focused(7, 2, &peak));
        let zoom = state.take_pending_zoom().unwrap();
        assert_eq!(zoom.node_id, 7);
        assert_eq!(zoom.peak_index, 2);
        assert!(state.take_pending_zoom().is_none());

        // Stale focus is retained while a matching PeakList exists, and cleared when absent.
        let mut eval = EvalResults::default();
        eval.outputs.insert(
            NodeId(7),
            NodeOutput::Peaks(std::sync::Arc::new(PeakList {
                peaks: vec![peak.clone(), peak.clone(), peak.clone()],
                integrals: Vec::new(),
                noise_sigma: 0.1,
            })),
        );
        state.clear_stale_focus(&eval);
        assert!(state.focused_peak.is_some());

        eval.outputs.clear();
        state.clear_stale_focus(&eval);
        assert!(state.focused_peak.is_none());
    }

    #[test]
    fn peak_zoom_bounds_centers_on_peak_with_local_y_scaling() {
        let mut meta = AcquisitionParams::default();
        meta.axis.spectrometer_freq_mhz = 500.0;
        meta.axis.offset_ppm = Some(10.0);
        meta.axis.carrier_ppm = 5.0;
        meta.axis.spectral_width_hz = 5000.0;
        let mut data = vec![Complex64::new(0.0, 0.0); 1001];
        data[100] = Complex64::new(500.0, 0.0); // Distant huge peak at ~9.0 ppm
        data[800] = Complex64::new(3.0, 0.0); // Target weak peak at ~2.0 ppm
        let sig = Signal1D::new(data, Domain::Frequency, meta);
        let focused = FocusedPeak {
            node_id: 1,
            peak_index: 0,
            sample_index: 800,
            ppm: 2.0,
            intensity: 3.0,
            fwhm_hz: Some(4.0),
            pending_zoom: true,
        };
        let (min, max) = peak_zoom_bounds(&sig, &focused, false).unwrap();
        assert!(min[0] < -2.0 && max[0] > -2.0);
        assert!(min[1] < 0.0 && max[1] > 3.0 && max[1] < 10.0);
    }
}

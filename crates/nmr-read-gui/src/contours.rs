//! Batched dual-polarity 2D Marching Squares contour extraction and O(levels)
//! `egui_plot` rendering for smooth Desktop and WebAssembly (60 FPS) interactivity.

use egui::{Color32, Shape, Stroke, Ui};
use egui_plot::{
    PlotBounds, PlotGeometry, PlotItem, PlotItemBase, PlotPoint, PlotTransform, PlotUi,
};
use nmr_core::{ContourSet, Signal2D};
use nmr_dsp::contour::{ContourOptions, extract_contours_2d, stitch_contour_polylines};
use std::collections::HashMap;

/// Cache key capturing all parameters that affect extracted 2D contour geometry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct ContourCacheKey {
    pub base_bits: u64,
    pub factor_bits: u64,
    pub num_levels: usize,
    pub positive: bool,
    pub negative: bool,
    pub use_magnitude: bool,
}

impl ContourCacheKey {
    pub fn from_options(opts: ContourOptions) -> Self {
        Self {
            base_bits: opts.base_fraction.to_bits(),
            factor_bits: opts.level_factor.to_bits(),
            num_levels: opts.num_levels,
            positive: opts.positive,
            negative: opts.negative,
            use_magnitude: opts.use_magnitude,
        }
    }
}

/// Pre-stitched, NaN-separated polylines for one iso-contour level in plot space (`[-f2, -f1]`).
#[derive(Debug, Clone)]
pub(crate) struct CachedContourLevel {
    pub positive: bool,
    pub rank: usize,
    pub total_same_sign: usize,
    /// Polylines in negated NMR plot coordinates `[-f2_ppm, -f1_ppm]`, separated by `[NaN, NaN]`.
    pub batched_pts: Vec<[f64; 2]>,
}

/// Cached Marching Squares contour extraction for a 2D spectrum.
#[derive(Debug, Clone)]
pub(crate) struct CachedContours {
    pub raw: ContourSet,
    pub levels: Vec<CachedContourLevel>,
    pub bounds: PlotBounds,
}

/// Per-node cache of extracted 2D contour geometry.
#[derive(Default)]
pub(crate) struct ContourCache {
    entries: HashMap<usize, (ContourCacheKey, Result<CachedContours, String>)>,
}

impl ContourCache {
    pub fn clear(&mut self) {
        self.entries.clear();
    }

    pub fn retain(&mut self, keep: impl Fn(usize) -> bool) {
        self.entries.retain(|&id, _| keep(id));
    }

    pub fn get(&self, node_id: usize) -> Option<&CachedContours> {
        self.entries
            .get(&node_id)
            .and_then(|(_, res)| res.as_ref().ok())
    }

    pub fn get_or_build(
        &mut self,
        node_id: usize,
        sig: &Signal2D,
        opts: ContourOptions,
    ) -> &Result<CachedContours, String> {
        let key = ContourCacheKey::from_options(opts);
        let needs_rebuild = !matches!(self.entries.get(&node_id), Some((k, _)) if *k == key);
        if needs_rebuild {
            let built = build_batched_contours(sig, opts);
            self.entries.insert(node_id, (key, built));
        }
        &self.entries[&node_id].1
    }
}

/// Extract Marching Squares contours and stitch segments into NaN-separated polylines per level.
pub(crate) fn build_batched_contours(
    sig: &Signal2D,
    opts: ContourOptions,
) -> Result<CachedContours, String> {
    let raw = extract_contours_2d(sig, &opts)?;
    let f2_ax = &sig.meta.axis;
    let f1_ax = sig.meta.indirect_axis.as_ref().unwrap_or(f2_ax);
    let tol = f2_ax
        .bin_width_ppm(sig.cols)
        .abs()
        .min(f1_ax.bin_width_ppm(sig.rows).abs())
        .max(1e-9)
        * 0.05;

    let pos_count = raw.levels.iter().filter(|l| l.positive).count().max(1);
    let neg_count = raw.levels.iter().filter(|l| !l.positive).count().max(1);
    let mut pos_rank = 0usize;
    let mut neg_rank = 0usize;

    let mut bounds = PlotBounds::NOTHING;
    let mut levels = Vec::with_capacity(raw.levels.len());

    for lvl in &raw.levels {
        let (rank, total_same_sign) = if lvl.positive {
            let r = pos_rank;
            pos_rank += 1;
            (r, pos_count)
        } else {
            let r = neg_rank;
            neg_rank += 1;
            (r, neg_count)
        };
        let polylines = stitch_contour_polylines(&lvl.segments, tol);
        let batched_pts = batch_polylines_negated(&polylines, &mut bounds);
        if !batched_pts.is_empty() {
            levels.push(CachedContourLevel {
                positive: lvl.positive,
                rank,
                total_same_sign,
                batched_pts,
            });
        }
    }

    // Ensure valid axis bounds even if all contours fell below threshold.
    if !bounds.is_valid() && sig.rows > 0 && sig.cols > 0 {
        let x0 = -f2_ax.index_to_ppm(0, sig.cols);
        let x1 = -f2_ax.index_to_ppm(sig.cols - 1, sig.cols);
        let y0 = -f1_ax.index_to_ppm(0, sig.rows);
        let y1 = -f1_ax.index_to_ppm(sig.rows - 1, sig.rows);
        bounds.extend_with(&PlotPoint::new(x0.min(x1), y0.min(y1)));
        bounds.extend_with(&PlotPoint::new(x0.max(x1), y0.max(y1)));
    }

    Ok(CachedContours {
        raw,
        levels,
        bounds,
    })
}

/// Concatenate stitched polylines into a single slice with `[NaN, NaN]` run breaks
/// and negated `(f2, f1)` coordinates for conventional downfield-left NMR plots.
pub(crate) fn batch_polylines_negated(
    polylines: &[Vec<[f64; 2]>],
    bounds: &mut PlotBounds,
) -> Vec<[f64; 2]> {
    let total_pts: usize = polylines.iter().map(|p| p.len() + 1).sum();
    let mut out = Vec::with_capacity(total_pts);
    for poly in polylines {
        if poly.len() < 2 {
            continue;
        }
        if !out.is_empty() {
            out.push([f64::NAN, f64::NAN]);
        }
        for &[f2_ppm, f1_ppm] in poly {
            if f2_ppm.is_finite() && f1_ppm.is_finite() {
                let x = -f2_ppm;
                let y = -f1_ppm;
                bounds.extend_with(&PlotPoint::new(x, y));
                out.push([x, y]);
            }
        }
    }
    out
}

/// High-contrast WCAG-friendly dual-polarity contour ramp on dark backgrounds.
pub(crate) fn contour_level_color(positive: bool, rank: usize, total: usize) -> Color32 {
    let t = if total <= 1 {
        0.5
    } else {
        (rank as f32 / (total - 1) as f32).clamp(0.0, 1.0)
    };
    if positive {
        // Deep cyan -> bright sky-gold for high-intensity positive peaks
        let r = (56.0 + 185.0 * t * t) as u8;
        let g = (182.0 + 60.0 * t) as u8;
        let b = (242.0 - 40.0 * t * t) as u8;
        Color32::from_rgb(r, g, b)
    } else {
        // Vivid magenta -> warm coral for negative peaks
        let r = (232.0 + 23.0 * t) as u8;
        let g = (84.0 + 82.0 * t) as u8;
        let b = (164.0 - 46.0 * t) as u8;
        Color32::from_rgb(r, g, b)
    }
}

/// Custom `egui_plot::PlotItem` rendering an entire contour level's NaN-separated
/// polylines in a single plot item without passing `NaN` vertices to `epaint`.
struct ContourLevelItem<'a> {
    base: PlotItemBase,
    points: &'a [[f64; 2]],
    bounds: PlotBounds,
    stroke: Stroke,
}

impl<'a> ContourLevelItem<'a> {
    fn new(name: String, points: &'a [[f64; 2]], bounds: PlotBounds, stroke: Stroke) -> Self {
        Self {
            base: PlotItemBase::new(name),
            points,
            bounds,
            stroke,
        }
    }
}

impl PlotItem for ContourLevelItem<'_> {
    fn allow_hover(&self) -> bool {
        false
    }
    fn shapes(&self, _ui: &Ui, transform: &PlotTransform, shapes: &mut Vec<Shape>) {
        let mut run = Vec::new();
        for &[x, y] in self.points {
            if x.is_finite() && y.is_finite() {
                run.push(transform.position_from_point(&PlotPoint::new(x, y)));
            } else {
                if run.len() >= 2 {
                    shapes.push(Shape::line(std::mem::take(&mut run), self.stroke));
                } else {
                    run.clear();
                }
            }
        }
        if run.len() >= 2 {
            shapes.push(Shape::line(run, self.stroke));
        }
    }

    fn initialize(&mut self, _x_range: std::ops::RangeInclusive<f64>) {}

    fn color(&self) -> Color32 {
        self.stroke.color
    }

    fn geometry(&self) -> PlotGeometry<'_> {
        PlotGeometry::None
    }

    fn bounds(&self) -> PlotBounds {
        self.bounds
    }

    fn base(&self) -> &PlotItemBase {
        &self.base
    }

    fn base_mut(&mut self) -> &mut PlotItemBase {
        &mut self.base
    }
}

/// Draw all cached dual-polarity contour levels into an active `PlotUi` in `O(levels)` items.
pub(crate) fn draw_cached_contours<'a>(
    plot_ui: &mut PlotUi<'a>,
    contours: &'a CachedContours,
    name_prefix: &str,
) {
    for (idx, lvl) in contours.levels.iter().enumerate() {
        let color = contour_level_color(lvl.positive, lvl.rank, lvl.total_same_sign);
        let width = if lvl.rank == 0 { 1.0 } else { 1.25 };
        let sign = if lvl.positive { "+" } else { "-" };
        let item = ContourLevelItem::new(
            format!("{name_prefix} {sign}L{idx}"),
            &lvl.batched_pts,
            contours.bounds,
            Stroke::new(width, color),
        );
        plot_ui.add(item);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nmr_core::{AcquisitionParams, AxisMeta, Domain};
    use num_complex::Complex64;

    fn dual_polarity_plane() -> Signal2D {
        let rows = 16;
        let cols = 16;
        let mut data = vec![Complex64::new(0.0, 0.0); rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                let dp = (r as f64 - 5.0).powi(2) + (c as f64 - 5.0).powi(2);
                let dn = (r as f64 - 11.0).powi(2) + (c as f64 - 11.0).powi(2);
                let val = 10.0 * (-dp / 3.0).exp() - 8.0 * (-dn / 3.0).exp();
                data[r * cols + c] = Complex64::new(val, 0.0);
            }
        }
        let axis = AxisMeta {
            nucleus: "1H".into(),
            spectrometer_freq_mhz: 500.0,
            spectral_width_hz: 5000.0,
            offset_ppm: Some(10.0),
            carrier_ppm: 5.0,
        };
        let meta = AcquisitionParams {
            axis: axis.clone(),
            indirect_axis: Some(axis),
            ..Default::default()
        };
        Signal2D::new(rows, cols, data, Domain::Frequency, Domain::Frequency, meta)
    }

    #[test]
    fn batched_contours_emit_dual_polarity_levels_with_finite_bounds() {
        let plane = dual_polarity_plane();
        let opts = ContourOptions {
            base_fraction: 0.10,
            level_factor: 1.5,
            num_levels: 5,
            positive: true,
            negative: true,
            use_magnitude: false,
        };
        let cached = build_batched_contours(&plane, opts).expect("contours should build");
        assert!(cached.levels.iter().any(|l| l.positive));
        assert!(cached.levels.iter().any(|l| !l.positive));
        assert!(cached.bounds.is_valid());
        assert!(cached.bounds.min()[0].is_finite());
        assert!(cached.bounds.max()[0].is_finite());
        // Downfield-left plot coordinates are negated positive ppm values -> negative X/Y.
        assert!(cached.bounds.min()[0] < 0.0);
        assert!(cached.bounds.min()[1] < 0.0);
    }

    #[test]
    fn batch_polylines_inserts_nan_separators_between_disjoint_runs() {
        let polys = vec![
            vec![[3.0, 2.0], [3.1, 2.1]],
            vec![[6.0, 5.0], [6.2, 5.2], [6.3, 5.1]],
        ];
        let mut bounds = PlotBounds::NOTHING;
        let pts = batch_polylines_negated(&polys, &mut bounds);
        assert_eq!(pts.len(), 6);
        assert_eq!(pts[0], [-3.0, -2.0]);
        assert!(pts[2][0].is_nan() && pts[2][1].is_nan());
        assert_eq!(pts[3], [-6.0, -5.0]);
        assert!((bounds.min()[0] - (-6.3)).abs() < 1e-12);
        assert!((bounds.max()[0] - (-3.0)).abs() < 1e-12);
    }

    #[test]
    fn positive_and_negative_contour_colors_are_distinct() {
        let pos = contour_level_color(true, 0, 8);
        let neg = contour_level_color(false, 0, 8);
        assert_ne!(pos, neg);
    }
}

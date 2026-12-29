//! Pure-Rust, zero-dependency publication-grade vector SVG exporter for 1D and 2D NMR spectra.

use nmr_core::{
    ContourSet, DeconvResult, Domain, IntegralRegion, Multiplet, Nucleus, Peak, Peak2D, Signal1D,
    Signal2D, SvgOptions, SvgTheme, impurity_peaks, parse_solvent_id, residual_solvent_peaks,
};
use std::fmt::Write;

const PT_TO_MM: f64 = 25.4 / 72.0;

#[derive(Clone, Copy)]
struct SvgPalette {
    bg: &'static str,
    frame: &'static str,
    text: &'static str,
    muted: &'static str,
    grid: &'static str,
    trace: &'static str,
    peak: &'static str,
    integral: &'static str,
    multiplet: &'static str,
    deconv_sum: &'static str,
    deconv_comp: &'static [&'static str],
    impurity: &'static str,
    pos_contour: &'static str,
    neg_contour: &'static str,
    projection: &'static str,
}

fn palette(theme: SvgTheme) -> SvgPalette {
    match theme {
        SvgTheme::Light => SvgPalette {
            bg: "#ffffff",
            frame: "#1e293b",
            text: "#0f172a",
            muted: "#475569",
            grid: "#e2e8f0",
            trace: "#0f172a",
            peak: "#b91c1c",
            integral: "#1d4ed8",
            multiplet: "#047857",
            deconv_sum: "#d97706",
            deconv_comp: &[
                "#2563eb", "#7c3aed", "#059669", "#db2777", "#0891b2", "#ea580c",
            ],
            impurity: "#94a3b8",
            pos_contour: "#1d4ed8",
            neg_contour: "#dc2626",
            projection: "#0f172a",
        },
        SvgTheme::Dark => SvgPalette {
            bg: "#0f172a",
            frame: "#cbd5e1",
            text: "#f8fafc",
            muted: "#94a3b8",
            grid: "#1e293b",
            trace: "#38bdf8",
            peak: "#fbbf24",
            integral: "#34d399",
            multiplet: "#a78bfa",
            deconv_sum: "#fb7185",
            deconv_comp: &[
                "#60a5fa", "#c084fc", "#4ade80", "#f472b6", "#22d3ee", "#fb923c",
            ],
            impurity: "#64748b",
            pos_contour: "#38bdf8",
            neg_contour: "#f472b6",
            projection: "#e2e8f0",
        },
    }
}

/// Strictly escape text for XML 1.0 attribute and element bodies.
pub(crate) fn escape_xml(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            '\t' | '\n' | '\r' => out.push(ch),
            c if (c as u32) < 0x20 || c == '\u{FFFE}' || c == '\u{FFFF}' => {}
            c => out.push(c),
        }
    }
    out
}

#[derive(Clone, Copy)]
struct PlotRect {
    left: f64,
    top: f64,
    width: f64,
    height: f64,
}

impl PlotRect {
    fn right(self) -> f64 {
        self.left + self.width
    }

    fn bottom(self) -> f64 {
        self.top + self.height
    }

    /// Map a descending-ppm coordinate (`hi` at left, `lo` at right) into SVG X (mm).
    fn map_x_desc(self, val: f64, hi: f64, lo: f64) -> f64 {
        let span = (hi - lo).abs().max(1e-12);
        self.left + ((hi - val) / span) * self.width
    }

    /// Map an ascending coordinate (`lo` at left, `hi` at right) into SVG X (mm).
    fn map_x_asc(self, val: f64, lo: f64, hi: f64) -> f64 {
        let span = (hi - lo).abs().max(1e-12);
        self.left + ((val - lo) / span) * self.width
    }

    /// Map a 1D intensity value (`y_min` at bottom, `y_max` at top) into SVG Y (mm).
    fn map_y(self, val: f64, y_min: f64, y_max: f64) -> f64 {
        let span = (y_max - y_min).abs().max(1e-12);
        self.bottom() - ((val - y_min) / span) * self.height
    }

    /// Map a 2D indirect F1 ppm coordinate (`f1_low` at top, `f1_high` at bottom) into SVG Y (mm).
    fn map_y_f1_ppm(self, ppm: f64, f1_low: f64, f1_high: f64) -> f64 {
        let span = (f1_high - f1_low).abs().max(1e-12);
        self.top + ((ppm - f1_low) / span) * self.height
    }
}

fn sanitize_dim(v: f64, fallback: f64, min_v: f64) -> f64 {
    if v.is_finite() && v >= min_v {
        v
    } else if v.is_finite() && v > 0.0 {
        min_v
    } else {
        fallback
    }
}

/// Generate clean human-readable major and minor tick locations within `[min_v, max_v]`.
fn nice_ticks(min_v: f64, max_v: f64, target_major: usize) -> (Vec<f64>, Vec<f64>, usize) {
    if !min_v.is_finite() || !max_v.is_finite() || (max_v - min_v).abs() <= 1e-12 {
        return (Vec::new(), Vec::new(), 1);
    }
    let (lo, hi) = if min_v < max_v {
        (min_v, max_v)
    } else {
        (max_v, min_v)
    };
    let span = hi - lo;
    let raw = span / target_major.max(2) as f64;
    let exp = raw.log10().floor();
    let mag = 10f64.powf(exp);
    let frac = raw / mag;
    let (nice, subdiv) = if frac <= 1.5 {
        (1.0, 5)
    } else if frac <= 3.0 {
        (2.0, 4)
    } else if frac <= 7.0 {
        (5.0, 5)
    } else {
        (10.0, 5)
    };
    let step = nice * mag;
    let minor_step = step / subdiv as f64;
    let decimals = if step >= 1.0 {
        0
    } else {
        ((-step.log10()).ceil().max(0.0) as usize).min(4)
    };

    let eps = step * 1e-6;
    let start_k = ((lo - eps) / step).ceil() as i64;
    let end_k = ((hi + eps) / step).floor() as i64;
    let mut majors = Vec::new();
    for k in start_k..=end_k.min(start_k + 200) {
        let mut v = k as f64 * step;
        if v.abs() < eps {
            v = 0.0;
        }
        if v >= lo - eps && v <= hi + eps {
            majors.push(v);
        }
    }

    let mut minors = Vec::new();
    let start_m = ((lo - eps) / minor_step).ceil() as i64;
    let end_m = ((hi + eps) / minor_step).floor() as i64;
    for m in start_m..=end_m.min(start_m + 600) {
        if m % subdiv == 0 {
            continue;
        }
        let v = m as f64 * minor_step;
        if v >= lo - eps && v <= hi + eps {
            minors.push(v);
        }
    }
    (majors, minors, decimals)
}

/// Min-max bucket decimation preserving exact narrow peak extrema in index order.
fn decimate_min_max(pts: &[(f64, f64)], max_buckets: usize) -> Vec<(f64, f64)> {
    if pts.len() <= max_buckets.saturating_mul(2) || max_buckets == 0 {
        return pts
            .iter()
            .copied()
            .filter(|(x, y)| x.is_finite() && y.is_finite())
            .collect();
    }
    let mut out = Vec::with_capacity(max_buckets * 2);
    let n = pts.len();
    for b in 0..max_buckets {
        let start = b * n / max_buckets;
        let end = ((b + 1) * n / max_buckets).min(n);
        if start >= end {
            continue;
        }
        let mut min_i = None;
        let mut max_i = None;
        let mut min_y = f64::INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        for (idx, &(x, y)) in pts.iter().enumerate().take(end).skip(start) {
            if !x.is_finite() || !y.is_finite() {
                continue;
            }
            if y < min_y {
                min_y = y;
                min_i = Some(idx);
            }
            if y > max_y {
                max_y = y;
                max_i = Some(idx);
            }
        }
        match (min_i, max_i) {
            (Some(lo), Some(hi)) if lo == hi => out.push(pts[lo]),
            (Some(lo), Some(hi)) if lo < hi => {
                out.push(pts[lo]);
                out.push(pts[hi]);
            }
            (Some(lo), Some(hi)) => {
                out.push(pts[hi]);
                out.push(pts[lo]);
            }
            _ => {}
        }
    }
    out
}

fn svg_path_from_points(pts: &[(f64, f64)]) -> String {
    let mut d = String::with_capacity(pts.len() * 14);
    let mut first = true;
    for &(x, y) in pts {
        if !x.is_finite() || !y.is_finite() {
            continue;
        }
        let cmd = if first { 'M' } else { 'L' };
        first = false;
        let _ = write!(d, "{cmd}{x:.2} {y:.2}");
    }
    d
}

fn write_svg_preamble(out: &mut String, w_mm: f64, h_mm: f64, pal: SvgPalette, font_mm: f64) {
    let _ = writeln!(
        out,
        r#"<svg xmlns="http://www.w3.org/2000/svg" version="1.1" width="{w_mm:.2}mm" height="{h_mm:.2}mm" viewBox="0 0 {w_mm:.2} {h_mm:.2}">"#
    );
    let _ = writeln!(
        out,
        r#"<style>text {{ font-family: "Helvetica Neue", Helvetica, Arial, sans-serif; font-size: {font_mm:.2}px; fill: {}; }}</style>"#,
        pal.text
    );
    let _ = writeln!(
        out,
        r#"<rect x="0" y="0" width="{w_mm:.2}" height="{h_mm:.2}" fill="{}"/>"#,
        pal.bg
    );
}

fn resolve_1d_x_bounds(sig: &Signal1D, opts: &SvgOptions) -> (Vec<f64>, f64, f64, bool) {
    let is_desc = sig.domain == Domain::Frequency;
    let x_vals = if is_desc {
        sig.x_axis_ppm()
    } else {
        sig.x_axis_time_s()
    };
    if is_desc
        && let Some((a, b)) = opts.ppm_range
        && a.is_finite()
        && b.is_finite()
        && (a - b).abs() > 1e-12
    {
        return (x_vals, a.max(b), a.min(b), true);
    }
    let finite_min = x_vals
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(f64::INFINITY, f64::min);
    let finite_max = x_vals
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(f64::NEG_INFINITY, f64::max);
    if !finite_min.is_finite() || !finite_max.is_finite() {
        return if is_desc {
            (x_vals, 10.0, 0.0, true)
        } else {
            (x_vals, 0.0, 1.0, false)
        };
    }
    let (lo, hi) = if (finite_max - finite_min).abs() < 1e-12 {
        (finite_min - 0.5, finite_max + 0.5)
    } else {
        (finite_min, finite_max)
    };
    if is_desc {
        (x_vals, hi, lo, true)
    } else {
        (x_vals, lo, hi, false)
    }
}

fn render_1d_header(
    out: &mut String,
    sig: &Signal1D,
    opts: &SvgOptions,
    rect: PlotRect,
    pal: SvgPalette,
    font_mm: f64,
) {
    let title = opts
        .title
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| (!sig.meta.title.trim().is_empty()).then_some(sig.meta.title.as_str()));
    let y_hdr = (rect.top - 2.2).max(font_mm + 1.0);
    if let Some(t) = title {
        let _ = writeln!(
            out,
            r#"<text x="{:.2}" y="{y_hdr:.2}" font-weight="600">{}</text>"#,
            rect.left,
            escape_xml(t)
        );
    }
    let freq = sig
        .known_sf_mhz()
        .map_or_else(|| "frequency unknown".to_owned(), |v| format!("{v:.1} MHz"));
    let mut sub = format!("{} NMR ({freq}", sig.meta.axis.nucleus);
    if let Some(solv) = sig.meta.solvent.as_deref().filter(|s| !s.trim().is_empty()) {
        let _ = write!(sub, ", {solv}");
    }
    sub.push(')');
    let sub_size = font_mm * 0.85;
    let _ = writeln!(
        out,
        r#"<text x="{:.2}" y="{y_hdr:.2}" text-anchor="end" style="font-size:{sub_size:.2}px;fill:{}">{}</text>"#,
        rect.right(),
        pal.muted,
        escape_xml(&sub)
    );
}

#[allow(clippy::too_many_arguments)]
fn render_1d_axes(
    out: &mut String,
    sig: &Signal1D,
    opts: &SvgOptions,
    rect: PlotRect,
    x_left: f64,
    x_right: f64,
    is_desc: bool,
    pal: SvgPalette,
    font_mm: f64,
    has_integral_labels: bool,
) {
    let map_x = |v: f64| {
        if is_desc {
            rect.map_x_desc(v, x_left, x_right)
        } else {
            rect.map_x_asc(v, x_left, x_right)
        }
    };
    let target_ticks = (rect.width / 18.0).round().clamp(4.0, 12.0) as usize;
    let (majors, minors, dec) = nice_ticks(x_left.min(x_right), x_left.max(x_right), target_ticks);

    if opts.show_grid {
        let _ = writeln!(
            out,
            r#"<g stroke="{}" stroke-width="0.18" stroke-dasharray="1.0,1.0">"#,
            pal.grid
        );
        for &v in &majors {
            let x = map_x(v);
            let _ = writeln!(
                out,
                r#"<line x1="{x:.2}" y1="{:.2}" x2="{x:.2}" y2="{:.2}"/>"#,
                rect.top,
                rect.bottom()
            );
        }
        let _ = writeln!(out, "</g>");
    }

    let axis_y = rect.bottom();
    let _ = writeln!(
        out,
        r#"<line x1="{:.2}" y1="{axis_y:.2}" x2="{:.2}" y2="{axis_y:.2}" stroke="{}" stroke-width="0.30"/>"#,
        rect.left,
        rect.right(),
        pal.frame
    );
    let _ = writeln!(out, r#"<g stroke="{}" stroke-width="0.25">"#, pal.frame);
    for &v in &majors {
        let x = map_x(v);
        let _ = writeln!(
            out,
            r#"<line x1="{x:.2}" y1="{axis_y:.2}" x2="{x:.2}" y2="{:.2}"/>"#,
            axis_y + 1.8
        );
    }
    for &v in &minors {
        let x = map_x(v);
        let _ = writeln!(
            out,
            r#"<line x1="{x:.2}" y1="{axis_y:.2}" x2="{x:.2}" y2="{:.2}"/>"#,
            axis_y + 0.9
        );
    }
    let _ = writeln!(out, "</g>");

    let label_y = axis_y + 2.0 + font_mm;
    let tick_size = font_mm * 0.9;
    for &v in &majors {
        let x = map_x(v);
        let _ = writeln!(
            out,
            r#"<text x="{x:.2}" y="{label_y:.2}" text-anchor="middle" style="font-size:{tick_size:.2}px">{v:.dec$}</text>"#
        );
    }
    let axis_caption = if is_desc {
        format!("δ ({}, ppm)", sig.meta.axis.nucleus)
    } else {
        "Time (s)".to_string()
    };
    let caption_y = label_y + font_mm * if has_integral_labels { 2.3 } else { 1.45 };
    let _ = writeln!(
        out,
        r#"<text x="{:.2}" y="{caption_y:.2}" text-anchor="middle" font-weight="500">{}</text>"#,
        rect.left + 0.5 * rect.width,
        escape_xml(&axis_caption)
    );
}

fn render_1d_impurities(
    out: &mut String,
    sig: &Signal1D,
    rect: PlotRect,
    ppm_hi: f64,
    ppm_lo: f64,
    pal: SvgPalette,
    font_mm: f64,
) {
    let Some(solv_str) = sig.meta.solvent.as_deref() else {
        return;
    };
    let Some(solv) = parse_solvent_id(solv_str) else {
        return;
    };
    let nuc = Nucleus::parse(&sig.meta.axis.nucleus);
    let mut markers: Vec<(f64, String)> = residual_solvent_peaks(solv, &nuc)
        .into_iter()
        .filter(|p| p.ppm >= ppm_lo && p.ppm <= ppm_hi)
        .map(|p| (p.ppm, format!("*{}", p.group)))
        .collect();
    for imp in impurity_peaks(solv, &nuc) {
        if imp.ppm >= ppm_lo && imp.ppm <= ppm_hi {
            markers.push((imp.ppm, imp.compound));
        }
    }
    if markers.is_empty() {
        return;
    }
    markers.sort_by(|a, b| b.0.total_cmp(&a.0));
    let _ = writeln!(out, r#"<g class="impurity-markers">"#);
    let mut last_x = f64::NEG_INFINITY;
    let min_gap = font_mm * 1.1;
    let small_font = font_mm * 0.72;
    for (ppm, name) in markers {
        let x = rect.map_x_desc(ppm, ppm_hi, ppm_lo);
        let _ = writeln!(
            out,
            r#"<line x1="{x:.2}" y1="{:.2}" x2="{x:.2}" y2="{:.2}" stroke="{}" stroke-width="0.18" stroke-dasharray="1.2,1.2"/>"#,
            rect.top,
            rect.bottom(),
            pal.impurity
        );
        if x - last_x >= min_gap {
            let ty = rect.top + 1.2;
            let _ = writeln!(
                out,
                r#"<text transform="translate({:.2},{ty:.2}) rotate(-90)" text-anchor="end" style="font-size:{small_font:.2}px;fill:{}">{}</text>"#,
                x + small_font * 0.3,
                pal.muted,
                escape_xml(&name)
            );
            last_x = x;
        }
    }
    let _ = writeln!(out, "</g>");
}

#[allow(clippy::too_many_arguments)]
fn render_1d_deconv(
    out: &mut String,
    deconv: &DeconvResult,
    x_vals: &[f64],
    rect: PlotRect,
    x_left: f64,
    x_right: f64,
    is_desc: bool,
    y_min: f64,
    y_max: f64,
    pal: SvgPalette,
    stroke_mm: f64,
    font_mm: f64,
) {
    let (vis_lo, vis_hi) = (x_left.min(x_right), x_left.max(x_right));
    let map_x = |v: f64| {
        if is_desc {
            rect.map_x_desc(v, x_left, x_right)
        } else {
            rect.map_x_asc(v, x_left, x_right)
        }
    };
    let _ = writeln!(
        out,
        r#"<g class="deconvolution" clip-path="url(#plot-clip)">"#
    );
    if is_desc {
        for (idx, fp) in deconv.peaks.iter().enumerate() {
            let fwhm = fp.fwhm_ppm.abs();
            if !fp.ppm.is_finite() || !fwhm.is_finite() || fwhm <= 0.0 {
                continue;
            }
            let span_lo = (fp.ppm - 10.0 * fwhm).max(vis_lo);
            let span_hi = (fp.ppm + 10.0 * fwhm).min(vis_hi);
            if span_hi <= span_lo {
                continue;
            }
            let samples = 160usize;
            let mut pts = Vec::with_capacity(samples + 1);
            for k in 0..=samples {
                let ppm = span_hi - (span_hi - span_lo) * (k as f64 / samples as f64);
                let y = fp.evaluate_at_ppm(ppm);
                pts.push((map_x(ppm), rect.map_y(y, y_min, y_max)));
            }
            let color = pal.deconv_comp[idx % pal.deconv_comp.len()];
            let d = svg_path_from_points(&pts);
            let _ = writeln!(
                out,
                r#"<path d="{d}" fill="none" stroke="{color}" stroke-width="{:.2}" stroke-opacity="0.65" stroke-dasharray="1.4,0.8"/>"#,
                (stroke_mm * 0.85).max(0.16)
            );
        }
    }
    if deconv.sum_curve.len() == x_vals.len() {
        let mut raw_pts = Vec::new();
        for (&x, &y) in x_vals.iter().zip(&deconv.sum_curve) {
            if x >= vis_lo && x <= vis_hi && y.is_finite() {
                raw_pts.push((map_x(x), rect.map_y(y, y_min, y_max)));
            }
        }
        let max_buckets = (rect.width * 10.0).round() as usize;
        let dec = decimate_min_max(&raw_pts, max_buckets);
        let d = svg_path_from_points(&dec);
        if !d.is_empty() {
            let _ = writeln!(
                out,
                r#"<path d="{d}" fill="none" stroke="{}" stroke-width="{:.2}" stroke-opacity="0.88"/>"#,
                pal.deconv_sum,
                (stroke_mm * 1.1).max(0.22)
            );
        }
    }
    let _ = writeln!(out, "</g>");
    if deconv.r_squared.is_finite() {
        let badge_font = font_mm * 0.8;
        let _ = writeln!(
            out,
            r#"<text x="{:.2}" y="{:.2}" text-anchor="end" style="font-size:{badge_font:.2}px;fill:{}">GSD R² = {:.4} ({} peaks)</text>"#,
            rect.right() - 1.5,
            rect.top + badge_font + 1.0,
            pal.deconv_sum,
            deconv.r_squared,
            deconv.peaks.len()
        );
    }
}

struct IntegralCurve<'a> {
    region: &'a IntegralRegion,
    points: Vec<(f64, f64)>,
    min_cum: f64,
}

#[allow(clippy::too_many_arguments)]
fn render_1d_integrals(
    out: &mut String,
    regions: &[IntegralRegion],
    x_vals: &[f64],
    reals: &[f64],
    rect: PlotRect,
    ppm_hi: f64,
    ppm_lo: f64,
    pal: SvgPalette,
    stroke_mm: f64,
    font_mm: f64,
) {
    let mut curves: Vec<IntegralCurve<'_>> = Vec::new();
    let mut max_span = 0.0_f64;

    for reg in regions {
        let r_hi = reg.ppm_high.max(reg.ppm_low);
        let r_lo = reg.ppm_high.min(reg.ppm_low);
        if r_hi < ppm_lo || r_lo > ppm_hi {
            continue;
        }
        let mut pts_in_reg: Vec<(f64, f64)> = x_vals
            .iter()
            .zip(reals)
            .filter(|&(&ppm, &y)| {
                ppm >= r_lo && ppm <= r_hi && ppm >= ppm_lo && ppm <= ppm_hi && y.is_finite()
            })
            .map(|(&ppm, &y)| (ppm, y))
            .collect();
        if pts_in_reg.len() < 2 {
            continue;
        }
        // Accumulate from downfield (left) to upfield (right) for classic Mnova S-curve.
        pts_in_reg.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut cum = 0.0_f64;
        let mut curve = Vec::with_capacity(pts_in_reg.len());
        let mut min_c = 0.0_f64;
        let mut max_c = 0.0_f64;
        for &(ppm, y) in &pts_in_reg {
            cum += y;
            min_c = min_c.min(cum);
            max_c = max_c.max(cum);
            curve.push((ppm, cum));
        }
        let span = (max_c - min_c).abs();
        max_span = max_span.max(span);
        curves.push(IntegralCurve {
            region: reg,
            points: curve,
            min_cum: min_c,
        });
    }
    if curves.is_empty() || max_span <= 0.0 {
        return;
    }

    let base_y = rect.bottom() - rect.height * 0.08;
    let curve_h = rect.height * 0.24;
    let _ = writeln!(out, r#"<g class="integrals" clip-path="url(#plot-clip)">"#);
    for c in &curves {
        let mapped: Vec<(f64, f64)> = c
            .points
            .iter()
            .map(|&(ppm, val)| {
                let x = rect.map_x_desc(ppm, ppm_hi, ppm_lo);
                let y = base_y - ((val - c.min_cum) / max_span) * curve_h;
                (x, y)
            })
            .collect();
        let dec = decimate_min_max(&mapped, 200);
        let d = svg_path_from_points(&dec);
        let _ = writeln!(
            out,
            r#"<path d="{d}" fill="none" stroke="{}" stroke-width="{:.2}" stroke-opacity="0.85"/>"#,
            pal.integral,
            (stroke_mm * 0.9).max(0.20)
        );
        if let (Some(&(x0, y0)), Some(&(x1, y1))) = (dec.first(), dec.last()) {
            let _ = writeln!(
                out,
                r#"<line x1="{x0:.2}" y1="{:.2}" x2="{x0:.2}" y2="{:.2}" stroke="{}" stroke-width="0.22"/>"#,
                y0 - 0.9,
                y0 + 0.9,
                pal.integral
            );
            let _ = writeln!(
                out,
                r#"<line x1="{x1:.2}" y1="{:.2}" x2="{x1:.2}" y2="{:.2}" stroke="{}" stroke-width="0.22"/>"#,
                y1 - 0.9,
                y1 + 0.9,
                pal.integral
            );
        }
    }
    let _ = writeln!(out, "</g>");

    // Relative area labels neatly aligned below the tick labels
    let area_y = rect.bottom() + 2.0 + font_mm * 2.1;
    let area_font = font_mm * 0.82;
    let _ = writeln!(out, r#"<g class="integral-labels">"#);
    for c in &curves {
        let mid_ppm = 0.5 * (c.region.ppm_high + c.region.ppm_low);
        let x = rect
            .map_x_desc(mid_ppm, ppm_hi, ppm_lo)
            .clamp(rect.left + 2.0, rect.right() - 2.0);
        let _ = writeln!(
            out,
            r#"<text x="{x:.2}" y="{area_y:.2}" text-anchor="middle" style="font-size:{area_font:.2}px;fill:{}">{:.2}</text>"#,
            pal.integral, c.region.normalized_integral
        );
    }
    let _ = writeln!(out, "</g>");
}

#[allow(clippy::too_many_arguments)]
fn render_1d_multiplets(
    out: &mut String,
    multiplets: &[Multiplet],
    x_vals: &[f64],
    reals: &[f64],
    rect: PlotRect,
    ppm_hi: f64,
    ppm_lo: f64,
    y_min: f64,
    y_max: f64,
    pal: SvgPalette,
    font_mm: f64,
) {
    let mut visible: Vec<&Multiplet> = multiplets
        .iter()
        .filter(|m| {
            let hi = m.ppm_high.max(m.ppm_low);
            let lo = m.ppm_high.min(m.ppm_low);
            hi >= ppm_lo && lo <= ppm_hi
        })
        .collect();
    if visible.is_empty() {
        return;
    }
    visible.sort_by(|a, b| b.center_ppm.total_cmp(&a.center_ppm));

    let label_font = font_mm * 0.78;
    let mut placed: Vec<(f64, f64, f64)> = Vec::new();
    let _ = writeln!(out, r#"<g class="multiplets">"#);
    for m in visible {
        let r_hi = m.ppm_high.max(m.ppm_low).min(ppm_hi);
        let r_lo = m.ppm_high.min(m.ppm_low).max(ppm_lo);
        let x0 = rect.map_x_desc(r_hi, ppm_hi, ppm_lo);
        let x1 = rect.map_x_desc(r_lo, ppm_hi, ppm_lo);
        let (x_l, x_r) = (x0.min(x1), x0.max(x1).max(x0.min(x1) + 0.8));

        let local_max = x_vals
            .iter()
            .zip(reals)
            .filter(|&(&ppm, &y)| ppm >= r_lo && ppm <= r_hi && y.is_finite())
            .map(|(_, &y)| y)
            .fold(y_min, f64::max);
        let mut y_br =
            (rect.map_y(local_max, y_min, y_max) - 2.2).clamp(rect.top + 3.0, rect.bottom() - 2.0);
        // Stagger upward if colliding horizontally with a previous bracket at similar height
        for &(px0, px1, py) in &placed {
            if x_l <= px1 + 1.5 && x_r >= px0 - 1.5 && (y_br - py).abs() < font_mm * 1.4 {
                y_br = (py - font_mm * 1.45).max(rect.top + 2.5);
            }
        }
        placed.push((x_l, x_r, y_br));

        let _ = writeln!(
            out,
            r#"<path d="M{x_l:.2} {:.2}L{x_l:.2} {y_br:.2}L{x_r:.2} {y_br:.2}L{x_r:.2} {:.2}" fill="none" stroke="{}" stroke-width="0.24"/>"#,
            y_br + 1.1,
            y_br + 1.1,
            pal.multiplet
        );
        let mid_x = 0.5 * (x_l + x_r);
        let text_label = match m.couplings.as_slice() {
            [c] if (x_r - x_l) >= 6.0 => format!("{} ({:.1} Hz)", m.multiplicity, c.j_hz),
            _ => m.multiplicity.clone(),
        };
        let _ = writeln!(
            out,
            r#"<text x="{mid_x:.2}" y="{:.2}" text-anchor="middle" style="font-size:{label_font:.2}px;fill:{}">{}</text>"#,
            y_br - 0.7,
            pal.multiplet,
            escape_xml(&text_label)
        );
    }
    let _ = writeln!(out, "</g>");
}

#[allow(clippy::too_many_arguments)]
fn render_1d_peaks(
    out: &mut String,
    peaks: &[Peak],
    rect: PlotRect,
    ppm_hi: f64,
    ppm_lo: f64,
    y_min: f64,
    y_max: f64,
    pal: SvgPalette,
    font_mm: f64,
) {
    let mut visible: Vec<&Peak> = peaks
        .iter()
        .filter(|p| {
            p.ppm.is_finite() && p.intensity.is_finite() && p.ppm >= ppm_lo && p.ppm <= ppm_hi
        })
        .collect();
    if visible.is_empty() {
        return;
    }
    const MAX_PEAK_LABELS: usize = 60;
    if visible.len() > MAX_PEAK_LABELS {
        visible.sort_by(|a, b| b.intensity.abs().total_cmp(&a.intensity.abs()));
        visible.truncate(MAX_PEAK_LABELS);
    }
    visible.sort_by(|a, b| b.ppm.total_cmp(&a.ppm));

    let label_font = font_mm * 0.80;
    let min_dx = (label_font * 1.25).max(2.2);
    let mut xs: Vec<f64> = visible
        .iter()
        .map(|p| rect.map_x_desc(p.ppm, ppm_hi, ppm_lo))
        .collect();
    // Forward + backward collision repulsion to guarantee strictly non-overlapping labels.
    for i in 1..xs.len() {
        if xs[i] < xs[i - 1] + min_dx {
            xs[i] = xs[i - 1] + min_dx;
        }
    }
    let max_x = rect.right() - 1.0;
    if let Some(last) = xs.last_mut()
        && *last > max_x
    {
        *last = max_x;
        for i in (0..xs.len() - 1).rev() {
            if xs[i] > xs[i + 1] - min_dx {
                xs[i] = (xs[i + 1] - min_dx).max(rect.left + 1.0);
            }
        }
    }

    let label_y = rect.top + label_font * 3.4;
    let _ = writeln!(out, r#"<g class="peak-labels">"#);
    for (p, &lx) in visible.iter().zip(&xs) {
        let px = rect.map_x_desc(p.ppm, ppm_hi, ppm_lo);
        let py = rect
            .map_y(p.intensity, y_min, y_max)
            .clamp(rect.top + 1.0, rect.bottom());
        let tick_top = (py - 1.6).max(label_y + 1.2);
        let elbow_y = (label_y + 1.8).min(tick_top);
        let _ = writeln!(
            out,
            r#"<path d="M{px:.2} {:.2}L{px:.2} {elbow_y:.2}L{lx:.2} {:.2}" fill="none" stroke="{}" stroke-width="0.18" stroke-opacity="0.75"/>"#,
            (py - 0.6).max(rect.top),
            label_y + 0.4,
            pal.peak
        );
        let _ = writeln!(
            out,
            r#"<text transform="translate({:.2},{label_y:.2}) rotate(-90)" text-anchor="start" style="font-size:{label_font:.2}px;fill:{}">{:.2}</text>"#,
            lx + label_font * 0.32,
            pal.peak,
            p.ppm
        );
    }
    let _ = writeln!(out, "</g>");
}

/// Export a 1D NMR spectrum as a publication-grade vector SVG string.
pub fn export_svg_1d(
    sig: &Signal1D,
    opts: &SvgOptions,
    peaks: Option<&[Peak]>,
    regions: Option<&[IntegralRegion]>,
    multiplets: Option<&[Multiplet]>,
    deconv: Option<&DeconvResult>,
) -> String {
    let w_mm = sanitize_dim(opts.width_mm, 178.0, 40.0);
    let h_mm = sanitize_dim(opts.height_mm, 100.0, 30.0);
    let font_mm = opts.font_size_pt.clamp(4.0, 24.0) * PT_TO_MM;
    let stroke_mm = opts.line_width_pt.clamp(0.1, 5.0) * PT_TO_MM;
    let pal = palette(opts.theme);

    let (x_vals, x_left, x_right, is_desc) = resolve_1d_x_bounds(sig, opts);
    let (vis_lo, vis_hi) = (x_left.min(x_right), x_left.max(x_right));
    let reals = sig.real();

    let has_integrals = is_desc && opts.show_integrals && regions.is_some_and(|r| !r.is_empty());
    let has_peaks = is_desc && opts.show_peaks && peaks.is_some_and(|p| !p.is_empty());
    let has_multiplets =
        is_desc && opts.show_multiplets && multiplets.is_some_and(|m| !m.is_empty());

    let margin_left = 7.0;
    let margin_right = 5.0;
    let margin_top = 8.5;
    let margin_bottom = if has_integrals { 17.5 } else { 13.5 };
    let rect = PlotRect {
        left: margin_left,
        top: margin_top,
        width: (w_mm - margin_left - margin_right).max(15.0),
        height: (h_mm - margin_top - margin_bottom).max(12.0),
    };

    let mut y_lo = f64::INFINITY;
    let mut y_hi = f64::NEG_INFINITY;
    for (&x, &y) in x_vals.iter().zip(&reals) {
        if x >= vis_lo && x <= vis_hi && y.is_finite() {
            y_lo = y_lo.min(y);
            y_hi = y_hi.max(y);
        }
    }
    if let Some(dc) = deconv
        && dc.sum_curve.len() == x_vals.len()
    {
        for (&x, &y) in x_vals.iter().zip(&dc.sum_curve) {
            if x >= vis_lo && x <= vis_hi && y.is_finite() {
                y_lo = y_lo.min(y);
                y_hi = y_hi.max(y);
            }
        }
    }
    if !y_lo.is_finite() || !y_hi.is_finite() {
        y_lo = 0.0;
        y_hi = 1.0;
    }
    let y_span = (y_hi - y_lo).abs().max(1e-12);
    let top_pad = if has_peaks || has_multiplets {
        0.28
    } else {
        0.10
    };
    let y_min = y_lo - 0.06 * y_span;
    let y_max = y_hi + top_pad * y_span;

    let mut out = String::with_capacity(8192);
    write_svg_preamble(&mut out, w_mm, h_mm, pal, font_mm);
    let _ = writeln!(
        out,
        r#"<defs><clipPath id="plot-clip"><rect x="{:.2}" y="{:.2}" width="{:.2}" height="{:.2}"/></clipPath></defs>"#,
        rect.left, rect.top, rect.width, rect.height
    );

    render_1d_header(&mut out, sig, opts, rect, pal, font_mm);
    render_1d_axes(
        &mut out,
        sig,
        opts,
        rect,
        x_left,
        x_right,
        is_desc,
        pal,
        font_mm,
        has_integrals,
    );
    if is_desc && opts.show_impurities {
        render_1d_impurities(&mut out, sig, rect, x_left, x_right, pal, font_mm);
    }

    // Main decimated 1D trace
    let raw_pts: Vec<(f64, f64)> = x_vals
        .iter()
        .zip(&reals)
        .filter(|&(&x, &y)| x >= vis_lo && x <= vis_hi && y.is_finite())
        .map(|(&x, &y)| {
            let sx = if is_desc {
                rect.map_x_desc(x, x_left, x_right)
            } else {
                rect.map_x_asc(x, x_left, x_right)
            };
            (sx, rect.map_y(y, y_min, y_max))
        })
        .collect();
    let max_buckets = (rect.width * 12.0).round() as usize;
    let dec = decimate_min_max(&raw_pts, max_buckets);
    let d = svg_path_from_points(&dec);
    if !d.is_empty() {
        let _ = writeln!(
            out,
            r#"<g class="spectrum-trace" clip-path="url(#plot-clip)"><path d="{d}" fill="none" stroke="{}" stroke-width="{stroke_mm:.2}" stroke-linejoin="round"/></g>"#,
            pal.trace
        );
    }

    if let Some(dc) = deconv {
        render_1d_deconv(
            &mut out, dc, &x_vals, rect, x_left, x_right, is_desc, y_min, y_max, pal, stroke_mm,
            font_mm,
        );
    }
    if has_integrals && let Some(regs) = regions {
        render_1d_integrals(
            &mut out, regs, &x_vals, &reals, rect, x_left, x_right, pal, stroke_mm, font_mm,
        );
    }
    if has_multiplets && let Some(mults) = multiplets {
        render_1d_multiplets(
            &mut out, mults, &x_vals, &reals, rect, x_left, x_right, y_min, y_max, pal, font_mm,
        );
    }
    if has_peaks && let Some(pks) = peaks {
        render_1d_peaks(
            &mut out, pks, rect, x_left, x_right, y_min, y_max, pal, font_mm,
        );
    }

    out.push_str("</svg>\n");
    out
}

fn resolve_2d_axis_bounds(sig: &Signal2D, opts: &SvgOptions) -> (f64, f64, f64, f64) {
    let f2 = &sig.meta.axis;
    let (f2_hi, f2_lo) = if let Some((a, b)) = opts.ppm_range
        && a.is_finite()
        && b.is_finite()
        && (a - b).abs() > 1e-12
    {
        (a.max(b), a.min(b))
    } else if sig.cols > 0 {
        let a = f2.index_to_ppm(0, sig.cols);
        let b = f2.index_to_ppm(sig.cols - 1, sig.cols);
        (a.max(b), a.min(b))
    } else {
        (f2.left_ppm(), f2.right_ppm())
    };
    let f1 = sig.meta.indirect_axis.as_ref().unwrap_or(&sig.meta.axis);
    let (f1_hi, f1_lo) = if sig.rows > 0 {
        let a = f1.index_to_ppm(0, sig.rows);
        let b = f1.index_to_ppm(sig.rows - 1, sig.rows);
        (a.max(b), a.min(b))
    } else {
        (f1.left_ppm(), f1.right_ppm())
    };
    let f2_hi = if (f2_hi - f2_lo).abs() < 1e-12 {
        f2_lo + 1.0
    } else {
        f2_hi
    };
    let f1_hi = if (f1_hi - f1_lo).abs() < 1e-12 {
        f1_lo + 1.0
    } else {
        f1_hi
    };
    (f2_hi, f2_lo, f1_hi, f1_lo)
}

#[allow(clippy::too_many_arguments)]
fn render_2d_axes(
    out: &mut String,
    sig: &Signal2D,
    opts: &SvgOptions,
    rect: PlotRect,
    f2_hi: f64,
    f2_lo: f64,
    f1_hi: f64,
    f1_lo: f64,
    f1_on_right: bool,
    pal: SvgPalette,
    font_mm: f64,
) {
    let f2_ticks_n = (rect.width / 20.0).round().clamp(4.0, 10.0) as usize;
    let f1_ticks_n = (rect.height / 16.0).round().clamp(4.0, 10.0) as usize;
    let (f2_maj, f2_min, f2_dec) = nice_ticks(f2_lo, f2_hi, f2_ticks_n);
    let (f1_maj, f1_min, f1_dec) = nice_ticks(f1_lo, f1_hi, f1_ticks_n);

    if opts.show_grid {
        let _ = writeln!(
            out,
            r#"<g stroke="{}" stroke-width="0.16" stroke-dasharray="1.0,1.0">"#,
            pal.grid
        );
        for &v in &f2_maj {
            let x = rect.map_x_desc(v, f2_hi, f2_lo);
            let _ = writeln!(
                out,
                r#"<line x1="{x:.2}" y1="{:.2}" x2="{x:.2}" y2="{:.2}"/>"#,
                rect.top,
                rect.bottom()
            );
        }
        for &v in &f1_maj {
            let y = rect.map_y_f1_ppm(v, f1_lo, f1_hi);
            let _ = writeln!(
                out,
                r#"<line x1="{:.2}" y1="{y:.2}" x2="{:.2}" y2="{y:.2}"/>"#,
                rect.left,
                rect.right()
            );
        }
        let _ = writeln!(out, "</g>");
    }

    // 4-sided 2D plot box
    let _ = writeln!(
        out,
        r#"<rect x="{:.2}" y="{:.2}" width="{:.2}" height="{:.2}" fill="none" stroke="{}" stroke-width="0.30"/>"#,
        rect.left, rect.top, rect.width, rect.height, pal.frame
    );

    let tick_size = font_mm * 0.88;
    let _ = writeln!(out, r#"<g stroke="{}" stroke-width="0.24">"#, pal.frame);
    for &v in &f2_maj {
        let x = rect.map_x_desc(v, f2_hi, f2_lo);
        let _ = writeln!(
            out,
            r#"<line x1="{x:.2}" y1="{:.2}" x2="{x:.2}" y2="{:.2}"/>"#,
            rect.bottom(),
            rect.bottom() + 1.6
        );
    }
    for &v in &f2_min {
        let x = rect.map_x_desc(v, f2_hi, f2_lo);
        let _ = writeln!(
            out,
            r#"<line x1="{x:.2}" y1="{:.2}" x2="{x:.2}" y2="{:.2}"/>"#,
            rect.bottom(),
            rect.bottom() + 0.8
        );
    }
    let f1_edge = if f1_on_right { rect.right() } else { rect.left };
    let f1_dir = if f1_on_right { 1.0 } else { -1.0 };
    for &v in &f1_maj {
        let y = rect.map_y_f1_ppm(v, f1_lo, f1_hi);
        let _ = writeln!(
            out,
            r#"<line x1="{f1_edge:.2}" y1="{y:.2}" x2="{:.2}" y2="{y:.2}"/>"#,
            f1_edge + f1_dir * 1.6
        );
    }
    for &v in &f1_min {
        let y = rect.map_y_f1_ppm(v, f1_lo, f1_hi);
        let _ = writeln!(
            out,
            r#"<line x1="{f1_edge:.2}" y1="{y:.2}" x2="{:.2}" y2="{y:.2}"/>"#,
            f1_edge + f1_dir * 0.8
        );
    }
    let _ = writeln!(out, "</g>");

    // F2 tick labels & caption
    let f2_ly = rect.bottom() + 1.8 + font_mm;
    for &v in &f2_maj {
        let x = rect.map_x_desc(v, f2_hi, f2_lo);
        let _ = writeln!(
            out,
            r#"<text x="{x:.2}" y="{f2_ly:.2}" text-anchor="middle" style="font-size:{tick_size:.2}px">{v:.f2_dec$}</text>"#
        );
    }
    let f2_cap = format!("F2 — δ ({}, ppm)", sig.meta.axis.nucleus);
    let _ = writeln!(
        out,
        r#"<text x="{:.2}" y="{:.2}" text-anchor="middle" font-weight="500">{}</text>"#,
        rect.left + 0.5 * rect.width,
        f2_ly + font_mm * 1.4,
        escape_xml(&f2_cap)
    );

    // F1 tick labels & rotated caption
    let f1_anchor = if f1_on_right { "start" } else { "end" };
    let f1_lx = f1_edge + f1_dir * 2.2;
    for &v in &f1_maj {
        let y = rect.map_y_f1_ppm(v, f1_lo, f1_hi) + tick_size * 0.35;
        let _ = writeln!(
            out,
            r#"<text x="{f1_lx:.2}" y="{y:.2}" text-anchor="{f1_anchor}" style="font-size:{tick_size:.2}px">{v:.f1_dec$}</text>"#
        );
    }
    let f1_nuc = sig
        .meta
        .indirect_axis
        .as_ref()
        .map(|a| a.nucleus.as_str())
        .unwrap_or(&sig.meta.axis.nucleus);
    let f1_cap = format!("F1 — δ ({f1_nuc}, ppm)");
    let cap_x = if f1_on_right {
        rect.right() + 11.5
    } else {
        (rect.left - 11.5).max(font_mm + 1.0)
    };
    let cap_y = rect.top + 0.5 * rect.height;
    let rot = if f1_on_right { 90 } else { -90 };
    let _ = writeln!(
        out,
        r#"<text transform="translate({cap_x:.2},{cap_y:.2}) rotate({rot})" text-anchor="middle" font-weight="500">{}</text>"#,
        escape_xml(&f1_cap)
    );
}

#[allow(clippy::too_many_arguments)]
fn render_2d_contours(
    out: &mut String,
    contours: &ContourSet,
    rect: PlotRect,
    f2_hi: f64,
    f2_lo: f64,
    f1_hi: f64,
    f1_lo: f64,
    pal: SvgPalette,
    stroke_mm: f64,
) {
    let lw = (stroke_mm * 0.85).max(0.16);
    for (positive, class_name, color) in [
        (true, "contours-positive", pal.pos_contour),
        (false, "contours-negative", pal.neg_contour),
    ] {
        let matching: Vec<_> = contours
            .levels
            .iter()
            .filter(|l| l.positive == positive && !l.segments.is_empty())
            .collect();
        if matching.is_empty() {
            continue;
        }
        let _ = writeln!(
            out,
            r#"<g class="{class_name}" clip-path="url(#plot-2d-clip)" fill="none" stroke="{color}" stroke-width="{lw:.2}">"#
        );
        let n_lvl = matching.len().max(1) as f64;
        for (idx, level) in matching.iter().enumerate() {
            let mut d = String::with_capacity(level.segments.len() * 24);
            for &(p0, p1) in &level.segments {
                if !p0[0].is_finite()
                    || !p0[1].is_finite()
                    || !p1[0].is_finite()
                    || !p1[1].is_finite()
                {
                    continue;
                }
                let x0 = rect.map_x_desc(p0[0], f2_hi, f2_lo);
                let y0 = rect.map_y_f1_ppm(p0[1], f1_lo, f1_hi);
                let x1 = rect.map_x_desc(p1[0], f2_hi, f2_lo);
                let y1 = rect.map_y_f1_ppm(p1[1], f1_lo, f1_hi);
                let _ = write!(d, "M{x0:.2} {y0:.2}L{x1:.2} {y1:.2}");
            }
            if !d.is_empty() {
                let opacity = 0.55 + 0.40 * ((idx + 1) as f64 / n_lvl);
                let _ = writeln!(out, r#"<path d="{d}" stroke-opacity="{opacity:.2}"/>"#);
            }
        }
        let _ = writeln!(out, "</g>");
    }
}

#[allow(clippy::too_many_arguments)]
fn render_2d_projections(
    out: &mut String,
    sig: &Signal2D,
    f2_proj: Option<&[f64]>,
    f1_proj: Option<&[f64]>,
    top_rect: Option<PlotRect>,
    left_rect: Option<PlotRect>,
    f2_hi: f64,
    f2_lo: f64,
    f1_hi: f64,
    f1_lo: f64,
    pal: SvgPalette,
    stroke_mm: f64,
) {
    let lw = (stroke_mm * 0.85).max(0.18);
    if let (Some(proj), Some(tr)) = (f2_proj, top_rect)
        && !proj.is_empty()
    {
        let n = proj.len();
        let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
        let mut pts = Vec::with_capacity(n);
        for (i, &v) in proj.iter().enumerate() {
            let ppm = sig.meta.axis.index_to_ppm(i, n);
            if ppm >= f2_lo && ppm <= f2_hi && v.is_finite() {
                lo = lo.min(v);
                hi = hi.max(v);
                pts.push((ppm, v));
            }
        }
        if lo.is_finite() && hi.is_finite() {
            let span = (hi - lo).abs().max(1e-12);
            let mapped: Vec<(f64, f64)> = pts
                .into_iter()
                .map(|(ppm, v)| {
                    (
                        tr.map_x_desc(ppm, f2_hi, f2_lo),
                        tr.map_y(v, lo, lo + span * 1.08),
                    )
                })
                .collect();
            let dec = decimate_min_max(&mapped, (tr.width * 8.0).round() as usize);
            let d = svg_path_from_points(&dec);
            if !d.is_empty() {
                let _ = writeln!(
                    out,
                    r#"<g class="f2-projection" clip-path="url(#top-proj-clip)"><path d="{d}" fill="none" stroke="{}" stroke-width="{lw:.2}"/></g>"#,
                    pal.projection
                );
            }
        }
    }

    if let (Some(proj), Some(lr)) = (f1_proj, left_rect)
        && !proj.is_empty()
    {
        let f1_axis = sig.meta.indirect_axis.as_ref().unwrap_or(&sig.meta.axis);
        let n = proj.len();
        let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
        let mut pts = Vec::with_capacity(n);
        for (i, &v) in proj.iter().enumerate() {
            let ppm = f1_axis.index_to_ppm(i, n);
            if ppm >= f1_lo && ppm <= f1_hi && v.is_finite() {
                lo = lo.min(v);
                hi = hi.max(v);
                pts.push((ppm, v));
            }
        }
        if lo.is_finite() && hi.is_finite() {
            let span = (hi - lo).abs().max(1e-12);
            // Intensity grows leftward away from the 2D box edge.
            let mapped: Vec<(f64, f64)> = pts
                .into_iter()
                .map(|(ppm, v)| {
                    let frac = (v - lo) / (span * 1.08);
                    let x = lr.right() - frac * lr.width;
                    let y = lr.map_y_f1_ppm(ppm, f1_lo, f1_hi);
                    (x, y)
                })
                .collect();
            let dec = decimate_min_max(&mapped, (lr.height * 8.0).round() as usize);
            let d = svg_path_from_points(&dec);
            if !d.is_empty() {
                let _ = writeln!(
                    out,
                    r#"<g class="f1-projection" clip-path="url(#left-proj-clip)"><path d="{d}" fill="none" stroke="{}" stroke-width="{lw:.2}"/></g>"#,
                    pal.projection
                );
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn render_2d_peaks(
    out: &mut String,
    peaks: &[Peak2D],
    rect: PlotRect,
    f2_hi: f64,
    f2_lo: f64,
    f1_hi: f64,
    f1_lo: f64,
    pal: SvgPalette,
    font_mm: f64,
) {
    let label_font = font_mm * 0.76;
    let mut placed: Vec<(f64, f64)> = Vec::new();
    let _ = writeln!(
        out,
        r#"<g class="peaks-2d" clip-path="url(#plot-2d-clip)">"#
    );
    for pk in peaks {
        if !pk.f2_ppm.is_finite()
            || !pk.f1_ppm.is_finite()
            || pk.f2_ppm < f2_lo
            || pk.f2_ppm > f2_hi
            || pk.f1_ppm < f1_lo
            || pk.f1_ppm > f1_hi
        {
            continue;
        }
        let x = rect.map_x_desc(pk.f2_ppm, f2_hi, f2_lo);
        let y = rect.map_y_f1_ppm(pk.f1_ppm, f1_lo, f1_hi);
        let r = 1.1;
        let _ = writeln!(
            out,
            r#"<path d="M{:.2} {y:.2}L{:.2} {y:.2}M{x:.2} {:.2}L{x:.2} {:.2}" stroke="{}" stroke-width="0.25"/>"#,
            x - r,
            x + r,
            y - r,
            y + r,
            pal.peak
        );
        if let Some(lbl) = pk.label.as_deref().filter(|s| !s.trim().is_empty()) {
            let collides = placed
                .iter()
                .any(|&(px, py)| (px - x).abs() < 6.0 && (py - y).abs() < label_font * 1.4);
            if !collides {
                let _ = writeln!(
                    out,
                    r#"<text x="{:.2}" y="{:.2}" style="font-size:{label_font:.2}px;fill:{}">{}</text>"#,
                    x + 1.5,
                    y - 1.0,
                    pal.peak,
                    escape_xml(lbl)
                );
                placed.push((x, y));
            }
        }
    }
    let _ = writeln!(out, "</g>");
}

/// Export a 2D NMR contour plot (with optional top F2 & left F1 margin projections and cross-peaks)
/// as a publication-grade vector SVG string.
pub fn export_svg_2d(
    sig: &Signal2D,
    contours: &ContourSet,
    opts: &SvgOptions,
    peaks: Option<&[Peak2D]>,
    f2_proj: Option<&[f64]>,
    f1_proj: Option<&[f64]>,
) -> String {
    let w_mm = sanitize_dim(opts.width_mm, 178.0, 50.0);
    let h_mm = sanitize_dim(opts.height_mm, 140.0, 50.0);
    let font_mm = opts.font_size_pt.clamp(4.0, 24.0) * PT_TO_MM;
    let stroke_mm = opts.line_width_pt.clamp(0.1, 5.0) * PT_TO_MM;
    let pal = palette(opts.theme);

    let (f2_hi, f2_lo, f1_hi, f1_lo) = resolve_2d_axis_bounds(sig, opts);
    let has_f2_proj = f2_proj.is_some_and(|p| !p.is_empty());
    let has_f1_proj = f1_proj.is_some_and(|p| !p.is_empty());

    let top_header = 8.0;
    let top_proj_h = if has_f2_proj {
        (h_mm * 0.14).clamp(10.0, 22.0)
    } else {
        0.0
    };
    let left_proj_w = if has_f1_proj {
        (w_mm * 0.14).clamp(12.0, 26.0)
    } else {
        0.0
    };
    let gap = 1.5;
    let left_margin = if has_f1_proj { 4.0 } else { 15.5 };
    let right_margin = if has_f1_proj { 16.0 } else { 5.0 };
    let bottom_margin = 13.5;

    let plot_left = left_margin + if has_f1_proj { left_proj_w + gap } else { 0.0 };
    let plot_top = top_header + if has_f2_proj { top_proj_h + gap } else { 0.0 };
    let rect = PlotRect {
        left: plot_left,
        top: plot_top,
        width: (w_mm - plot_left - right_margin).max(20.0),
        height: (h_mm - plot_top - bottom_margin).max(20.0),
    };
    let top_rect = has_f2_proj.then_some(PlotRect {
        left: rect.left,
        top: top_header,
        width: rect.width,
        height: top_proj_h,
    });
    let left_rect = has_f1_proj.then_some(PlotRect {
        left: left_margin,
        top: rect.top,
        width: left_proj_w,
        height: rect.height,
    });

    let mut out = String::with_capacity(16384);
    write_svg_preamble(&mut out, w_mm, h_mm, pal, font_mm);
    let _ = writeln!(out, "<defs>");
    let _ = writeln!(
        out,
        r#"<clipPath id="plot-2d-clip"><rect x="{:.2}" y="{:.2}" width="{:.2}" height="{:.2}"/></clipPath>"#,
        rect.left, rect.top, rect.width, rect.height
    );
    if let Some(tr) = top_rect {
        let _ = writeln!(
            out,
            r#"<clipPath id="top-proj-clip"><rect x="{:.2}" y="{:.2}" width="{:.2}" height="{:.2}"/></clipPath>"#,
            tr.left, tr.top, tr.width, tr.height
        );
    }
    if let Some(lr) = left_rect {
        let _ = writeln!(
            out,
            r#"<clipPath id="left-proj-clip"><rect x="{:.2}" y="{:.2}" width="{:.2}" height="{:.2}"/></clipPath>"#,
            lr.left, lr.top, lr.width, lr.height
        );
    }
    let _ = writeln!(out, "</defs>");

    // Title
    let title = opts
        .title
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| (!sig.meta.title.trim().is_empty()).then_some(sig.meta.title.as_str()));
    if let Some(t) = title {
        let _ = writeln!(
            out,
            r#"<text x="{:.2}" y="{:.2}" font-weight="600">{}</text>"#,
            rect.left,
            (top_header - 2.0).max(font_mm + 1.0),
            escape_xml(t)
        );
    }

    render_2d_axes(
        &mut out,
        sig,
        opts,
        rect,
        f2_hi,
        f2_lo,
        f1_hi,
        f1_lo,
        has_f1_proj,
        pal,
        font_mm,
    );
    render_2d_contours(
        &mut out, contours, rect, f2_hi, f2_lo, f1_hi, f1_lo, pal, stroke_mm,
    );
    render_2d_projections(
        &mut out, sig, f2_proj, f1_proj, top_rect, left_rect, f2_hi, f2_lo, f1_hi, f1_lo, pal,
        stroke_mm,
    );
    if opts.show_peaks
        && let Some(pks) = peaks
    {
        render_2d_peaks(
            &mut out, pks, rect, f2_hi, f2_lo, f1_hi, f1_lo, pal, font_mm,
        );
    }

    out.push_str("</svg>\n");
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use nmr_core::{
        AcquisitionParams, AxisMeta, ContourLevel, FittedPeak, JCoupling, LineshapeKind,
    };
    use num_complex::Complex64;

    fn sample_1d() -> Signal1D {
        let n = 4096;
        let mut meta = AcquisitionParams {
            title: "Ethanol <1H> & \"Test\" 'A'".into(),
            solvent: Some("CDCl3".into()),
            axis: AxisMeta {
                nucleus: "1H".into(),
                spectrometer_freq_mhz: 500.0,
                spectral_width_hz: 5000.0,
                offset_ppm: Some(10.0),
                carrier_ppm: 5.0,
            },
            ..Default::default()
        };
        meta.axis.offset_ppm = Some(10.0);
        let x = meta.axis.ppm_axis(n);
        let data = x
            .iter()
            .map(|&ppm| {
                let p1 = 100.0 / (1.0 + ((ppm - 3.72) / 0.02).powi(2));
                let p2 = 140.0 / (1.0 + ((ppm - 1.25) / 0.02).powi(2));
                Complex64::new(p1 + p2, 0.0)
            })
            .collect();
        Signal1D::new(data, Domain::Frequency, meta)
    }

    fn assert_valid_xml(svg: &str) {
        let mut reader = quick_xml::Reader::from_str(svg);
        let mut buf = Vec::new();
        let mut depth = 0usize;
        let mut saw_svg = false;
        loop {
            match reader.read_event_into(&mut buf) {
                Ok(quick_xml::events::Event::Start(e)) => {
                    if e.name().as_ref() == "svg" {
                        saw_svg = true;
                    }
                    depth += 1;
                }
                Ok(quick_xml::events::Event::End(_)) => {
                    depth = depth.checked_sub(1).expect("unbalanced XML end tag");
                }
                Ok(quick_xml::events::Event::Eof) => break,
                Ok(_) => {}
                Err(e) => panic!("SVG is not well-formed XML: {e}"),
            }
            buf.clear();
        }
        assert!(saw_svg, "missing <svg> root");
        assert_eq!(depth, 0, "unclosed XML tags");
    }

    #[test]
    fn svg_1d_light_and_dark_are_well_formed_and_escape_xml() {
        let sig = sample_1d();
        let peaks = vec![
            Peak {
                index: 100,
                ppm: 3.72,
                hz: 1860.0,
                intensity: 100.0,
                fwhm_hz: Some(2.0),
                snr: 250.0,
            },
            Peak {
                index: 102,
                ppm: 3.70,
                hz: 1850.0,
                intensity: 95.0,
                fwhm_hz: Some(2.0),
                snr: 240.0,
            },
            Peak {
                index: 500,
                ppm: 1.25,
                hz: 625.0,
                intensity: 140.0,
                fwhm_hz: Some(2.0),
                snr: 310.0,
            },
        ];
        let regions = vec![IntegralRegion {
            ppm_high: 3.9,
            ppm_low: 3.5,
            raw_integral: 500.0,
            normalized_integral: 2.0,
        }];
        let multiplets = vec![Multiplet {
            center_ppm: 3.72,
            ppm_high: 3.78,
            ppm_low: 3.66,
            multiplicity: "q".into(),
            couplings: vec![JCoupling {
                j_hz: 7.0,
                multiplicity: "q".into(),
                count: 3,
            }],
            raw_integral: 500.0,
            normalized_integral: 2.0,
            peak_ppms: vec![3.74, 3.72, 3.70],
            label: Some("CH2 <a&b>".into()),
        }];
        let deconv = DeconvResult {
            peaks: vec![FittedPeak {
                ppm: 3.72,
                hz: 1860.0,
                height: 100.0,
                fwhm_ppm: 0.04,
                fwhm_hz: 20.0,
                lorentzian_fraction: 1.0,
                area: FittedPeak::analytical_area(100.0, 0.04, 1.0),
                kind: LineshapeKind::Lorentzian,
                is_shoulder: false,
                is_broad: false,
                label: None,
            }],
            sum_curve: sig.real(),
            residual: vec![0.0; sig.len()],
            r_squared: 0.9995,
            rmse: 0.01,
            reduced_chi2: 1.0,
            iterations: 5,
        };

        for theme in [SvgTheme::Light, SvgTheme::Dark] {
            let opts = SvgOptions {
                theme,
                show_impurities: true,
                show_grid: true,
                ..Default::default()
            };
            let svg = export_svg_1d(
                &sig,
                &opts,
                Some(&peaks),
                Some(&regions),
                Some(&multiplets),
                Some(&deconv),
            );
            assert_valid_xml(&svg);
            assert!(svg.contains("width=\"178.00mm\" height=\"100.00mm\""));
            assert!(svg.contains("Ethanol &lt;1H&gt; &amp; &quot;Test&quot; &#39;A&#39;"));
            assert!(svg.contains("class=\"integrals\""));
            assert!(svg.contains("class=\"multiplets\""));
            assert!(svg.contains("class=\"peak-labels\""));
            assert!(svg.contains("class=\"deconvolution\""));
            assert!(svg.contains("class=\"impurity-markers\""));
        }
    }

    #[test]
    fn svg_2d_dual_polarity_contours_and_projections_are_well_formed() {
        let mut meta = AcquisitionParams {
            title: "HSQC <1H-13C> & Lab".into(),
            axis: AxisMeta {
                nucleus: "1H".into(),
                spectrometer_freq_mhz: 500.0,
                spectral_width_hz: 5000.0,
                offset_ppm: Some(10.0),
                carrier_ppm: 5.0,
            },
            indirect_axis: Some(AxisMeta {
                nucleus: "13C".into(),
                spectrometer_freq_mhz: 125.0,
                spectral_width_hz: 20000.0,
                offset_ppm: Some(160.0),
                carrier_ppm: 80.0,
            }),
            ..Default::default()
        };
        meta.title = "HSQC <1H-13C> & Lab".into();
        let sig = Signal2D::new(
            16,
            16,
            vec![Complex64::new(0.0, 0.0); 256],
            Domain::Frequency,
            Domain::Frequency,
            meta,
        );
        let contours = ContourSet {
            levels: vec![
                ContourLevel {
                    value: 10.0,
                    positive: true,
                    segments: vec![([3.7, 58.0], [3.8, 59.0]), ([3.8, 59.0], [3.7, 60.0])],
                },
                ContourLevel {
                    value: -10.0,
                    positive: false,
                    segments: vec![([1.2, 18.0], [1.3, 19.0])],
                },
            ],
            base_level: 10.0,
            level_factor: 1.4,
            max_abs: 100.0,
        };
        let pks = vec![Peak2D {
            f1_index: 5.0,
            f2_index: 7.0,
            f1_ppm: 58.5,
            f2_ppm: 3.72,
            intensity: 90.0,
            snr: 80.0,
            volume: Some(1200.0),
            label: Some("CH2 & <α>".into()),
        }];
        let f2_proj: Vec<f64> = (0..16).map(|i| (i as f64).sin().abs()).collect();
        let f1_proj: Vec<f64> = (0..16).map(|i| (i as f64).cos().abs()).collect();
        let opts = SvgOptions {
            show_grid: true,
            ..Default::default()
        };
        let svg = export_svg_2d(
            &sig,
            &contours,
            &opts,
            Some(&pks),
            Some(&f2_proj),
            Some(&f1_proj),
        );
        assert_valid_xml(&svg);
        assert!(svg.contains("class=\"contours-positive\""));
        assert!(svg.contains("class=\"contours-negative\""));
        assert!(svg.contains("class=\"f2-projection\""));
        assert!(svg.contains("class=\"f1-projection\""));
        assert!(svg.contains("CH2 &amp; &lt;α&gt;"));
    }

    #[test]
    fn decimation_preserves_sharp_narrow_peak_apex_and_caps_vertices() {
        let n = 32_768usize;
        let pts: Vec<(f64, f64)> = (0..n)
            .map(|i| {
                let y = if i == 12_345 {
                    1000.0
                } else {
                    (i as f64 * 0.01).sin()
                };
                (i as f64, y)
            })
            .collect();
        let dec = decimate_min_max(&pts, 500);
        assert!(dec.len() <= 1000);
        assert!(
            dec.iter()
                .any(|&(x, y)| (x - 12_345.0).abs() < 1e-9 && (y - 1000.0).abs() < 1e-9)
        );
    }

    #[test]
    fn svg_handles_empty_signals_and_separates_crowded_peak_labels() {
        let empty = Signal1D::new(vec![], Domain::Frequency, AcquisitionParams::default());
        let svg_empty = export_svg_1d(&empty, &SvgOptions::default(), None, None, None, None);
        assert_valid_xml(&svg_empty);
        assert!(!svg_empty.contains("NaN"));
        assert!(!svg_empty.contains("inf"));

        let sig = sample_1d();
        let crowded = vec![
            Peak {
                index: 100,
                ppm: 3.720,
                hz: 1860.0,
                intensity: 100.0,
                fwhm_hz: None,
                snr: 100.0,
            },
            Peak {
                index: 101,
                ppm: 3.719,
                hz: 1859.5,
                intensity: 98.0,
                fwhm_hz: None,
                snr: 98.0,
            },
        ];
        let svg = export_svg_1d(
            &sig,
            &SvgOptions::default(),
            Some(&crowded),
            None,
            None,
            None,
        );
        assert_valid_xml(&svg);
        let peak_sec = svg.split("class=\"peak-labels\"").nth(1).unwrap();
        let xs: Vec<f64> = peak_sec
            .match_indices("translate(")
            .map(|(idx, _)| {
                let rest = &peak_sec[idx + 10..];
                rest.split(',').next().unwrap().parse::<f64>().unwrap()
            })
            .collect();
        assert_eq!(xs.len(), 2);
        assert!((xs[1] - xs[0]).abs() >= 2.0, "peak labels collided: {xs:?}");
    }
}

//! Peak candidates, slices and projections of a calibrated frequency plane.
//! F1 is always the row (indirect) dimension, F2 the column (direct) dimension.

use nmr_core::{AxisMeta, Domain, Signal1D, Signal2D};
use num_complex::Complex64;
use serde::{Deserialize, Serialize};
use std::fmt::Write;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Polarity {
    Positive,
    Negative,
    /// Positive local maxima and negative local minima of the real channel.
    Both,
    /// Local maxima of |Re + i Im|. No sign or phase interpretation.
    Magnitude,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PlaneConfig {
    pub polarity: Polarity,
    pub min_snr: f64,
    /// Percentage of the strongest eligible bin, after polarity and diagonal filtering.
    pub min_percent: f64,
    /// Reject centres within this many ppm of F1 = F2. Zero disables the mask.
    pub exclude_diagonal_ppm: f64,
    pub max_peaks: usize,
}

impl Default for PlaneConfig {
    fn default() -> Self {
        Self {
            polarity: Polarity::Magnitude,
            min_snr: 6.0,
            min_percent: 3.0,
            exclude_diagonal_ppm: 0.0,
            max_peaks: 100,
        }
    }
}

/// Coordinates refer to the actual sampled bin, without subpixel interpolation.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Peak2D {
    pub row: usize,
    pub col: usize,
    pub f1_ppm: f64,
    pub f2_ppm: f64,
    pub intensity: f64,
    /// Absolute peak height / noise estimate, absent when the ratio is undefined.
    pub snr: Option<f64>,
}

impl From<Peak2D> for nmr_core::Peak2D {
    fn from(p: Peak2D) -> Self {
        Self {
            f1_index: p.row as f64,
            f2_index: p.col as f64,
            f1_ppm: p.f1_ppm,
            f2_ppm: p.f2_ppm,
            intensity: p.intensity,
            snr: p.snr.unwrap_or(0.0),
            volume: None,
            label: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlaneReport {
    pub noise_sigma: f64,
    pub threshold: f64,
    pub peaks: Vec<Peak2D>,
    /// Number above both thresholds before the output limit.
    pub total_candidates: usize,
}

impl PlaneReport {
    pub fn to_csv(&self) -> String {
        let mut text = String::from("row,col,f1_ppm,f2_ppm,intensity,snr\n");
        for p in &self.peaks {
            let snr = p.snr.map(|x| x.to_string()).unwrap_or_default();
            let _ = writeln!(
                text,
                "{},{},{},{},{},{}",
                p.row, p.col, p.f1_ppm, p.f2_ppm, p.intensity, snr
            );
        }
        text
    }
}

/// Output axis retained by [slice] and [projection].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Axis {
    F1,
    F2,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Projection {
    /// Signed real value with the largest absolute real amplitude. First tie wins.
    MaxAbs,
    /// Complex sum without normalization or multiplication by bin width.
    Sum,
    /// Largest complex modulus, stored in the real channel.
    MaxMagnitude,
}

fn axes(plane: &Signal2D) -> Result<(&AxisMeta, &AxisMeta), &'static str> {
    if plane.rows == 0
        || plane.cols == 0
        || plane.rows.checked_mul(plane.cols) != Some(plane.data.len())
    {
        return Err("Invalid or empty 2D matrix.");
    }
    if plane.f1_domain != Domain::Frequency || plane.f2_domain != Domain::Frequency {
        return Err("2D analysis requires a spectrum. Transform both axes with 2D FFT first.");
    }
    let f1 = plane
        .meta
        .indirect_axis
        .as_ref()
        .ok_or("Missing F1 calibration.")?;
    let f2 = &plane.meta.axis;
    for (axis, n) in [(f1, plane.rows), (f2, plane.cols)] {
        let step = axis.bin_width_ppm(n);
        let first = axis.index_to_ppm(0, n);
        let last = axis.index_to_ppm(n - 1, n);
        if !axis.spectrometer_freq_mhz.is_finite()
            || axis.spectrometer_freq_mhz <= 0.0
            || !step.is_finite()
            || step <= 0.0
            || !first.is_finite()
            || !last.is_finite()
            || (n > 1 && first <= last)
        {
            return Err("Invalid 2D frequency calibration.");
        }
    }
    Ok((f1, f2))
}

/// Require matching nucleus labels and similar observe frequencies. This second
/// check also guards against a missing label being defaulted by a file reader.
pub fn comparable_axes(plane: &Signal2D) -> bool {
    let Some(f1) = plane.meta.indirect_axis.as_ref() else {
        return false;
    };
    let f2 = &plane.meta.axis;
    let a = f1.spectrometer_freq_mhz;
    let b = f2.spectrometer_freq_mhz;
    a.is_finite()
        && b.is_finite()
        && a > 0.0
        && b > 0.0
        && (a - b).abs() <= 0.01 * a.max(b)
        && !f1.nucleus.trim().is_empty()
        && f1.nucleus.trim().eq_ignore_ascii_case(f2.nucleus.trim())
}

impl Polarity {
    fn value(self, z: Complex64) -> f64 {
        if self == Self::Magnitude {
            z.norm()
        } else {
            z.re
        }
    }

    fn eligible(self, value: f64) -> bool {
        match self {
            Self::Positive | Self::Magnitude => value > 0.0,
            Self::Negative => value < 0.0,
            Self::Both => value != 0.0,
        }
    }
}

/// Estimate the 2D plane noise standard deviation from row-wise first differences.
///
/// For `Polarity::Magnitude`, this describes fluctuations in `|z|`, not quadrature noise.
pub fn estimate_noise_sigma(plane: &Signal2D, mode: Polarity) -> f64 {
    if plane.rows == 0
        || plane.cols < 2
        || plane.rows.checked_mul(plane.cols) != Some(plane.data.len())
    {
        return 0.0;
    }
    noise_proxy(plane, mode)
}

// Match nmr_core's first-difference noise proxy without differencing across
// row boundaries. Bound scratch space on large planes, particularly in Wasm.
// For magnitude data this describes fluctuations in |z|, not quadrature noise.
fn noise_proxy(plane: &Signal2D, mode: Polarity) -> f64 {
    let pairs = plane.rows * (plane.cols - 1);
    if pairs < 3 {
        return 0.0;
    }
    let sample_count = pairs.min(65_536);
    let mut diffs = Vec::with_capacity(sample_count);
    // One reproducible pair from each stratum. A fixed stride can alias
    // columns when both dimensions are powers of two.
    let mut rng = crate::multiscan::SplitMix64::new(42);
    let boundary = |i| i * (pairs / sample_count) + i * (pairs % sample_count) / sample_count;
    for i in 0..sample_count {
        let k = if pairs == sample_count {
            i
        } else {
            let start = boundary(i);
            start + (rng.next_u64() % (boundary(i + 1) - start) as u64) as usize
        };
        let left = k + k / (plane.cols - 1);
        diffs.push((mode.value(plane.data[left + 1]) - mode.value(plane.data[left])).abs());
    }
    let (_, median, _) = diffs.select_nth_unstable_by(sample_count / 2, f64::total_cmp);
    *median / (0.67448975 * std::f64::consts::SQRT_2)
}

fn is_apex(plane: &Signal2D, mode: Polarity, row: usize, col: usize, height: f64) -> bool {
    let mut distinct = false;
    for r in row.saturating_sub(1)..=(row + 1).min(plane.rows - 1) {
        for c in col.saturating_sub(1)..=(col + 1).min(plane.cols - 1) {
            let neighbor = mode.value(plane.data[r * plane.cols + c]) * height.signum();
            // Compare each sign independently, using row-major order on ties.
            if neighbor > height.abs() || (neighbor == height.abs() && (r, c) < (row, col)) {
                return false;
            }
            distinct |= neighbor < height.abs();
        }
    }
    distinct
}

/// Find 8-neighbour extrema, including edges. Sort by absolute intensity and
/// then by row and column. A diagonal mask only rejects candidate centres, so
/// it cannot turn the flanks of a masked peak into artificial local maxima.
pub fn pick_peaks_2d(plane: &Signal2D, cfg: &PlaneConfig) -> Result<PlaneReport, &'static str> {
    let (f1, f2) = axes(plane)?;
    if !cfg.min_snr.is_finite()
        || cfg.min_snr < 0.0
        || !(0.0..=100.0).contains(&cfg.min_percent)
        || !cfg.exclude_diagonal_ppm.is_finite()
        || cfg.exclude_diagonal_ppm < 0.0
        || cfg.max_peaks == 0
    {
        return Err(
            "Use finite nonnegative SNR and diagonal width, 0–100 percent and a positive peak limit.",
        );
    }
    if cfg.exclude_diagonal_ppm > 0.0 && !comparable_axes(plane) {
        return Err("Diagonal exclusion requires matching F1/F2 nuclei and observe frequencies.");
    }
    let mode = cfg.polarity;
    let masked = |r, c| {
        cfg.exclude_diagonal_ppm > 0.0
            && (f1.index_to_ppm(r, plane.rows) - f2.index_to_ppm(c, plane.cols)).abs()
                <= cfg.exclude_diagonal_ppm
    };
    let mut maximum = 0.0_f64;
    for (i, &z) in plane.data.iter().enumerate() {
        let v = mode.value(z);
        if !z.is_finite() || !v.is_finite() {
            return Err("2D spectrum contains a non-finite intensity.");
        }
        if mode.eligible(v) && v.abs() > maximum && !masked(i / plane.cols, i % plane.cols) {
            maximum = v.abs();
        }
    }
    let noise_sigma = noise_proxy(plane, mode);
    let threshold = (noise_sigma * cfg.min_snr).max(maximum * (cfg.min_percent / 100.0));
    if !noise_sigma.is_finite() || !threshold.is_finite() {
        return Err("2D noise or threshold overflow.");
    }
    let strongest_first = |a: &Peak2D, b: &Peak2D| {
        b.intensity
            .abs()
            .total_cmp(&a.intensity.abs())
            .then_with(|| (a.row, a.col).cmp(&(b.row, b.col)))
    };
    let mut total_candidates = 0;
    let mut peaks = Vec::new();
    for (row, line) in plane.data.chunks_exact(plane.cols).enumerate() {
        for (col, &z) in line.iter().enumerate() {
            let intensity = mode.value(z);
            if intensity.abs() < threshold
                || !mode.eligible(intensity)
                || masked(row, col)
                || !is_apex(plane, mode, row, col, intensity)
            {
                continue;
            }
            total_candidates += 1;
            let ratio = intensity.abs() / noise_sigma;
            peaks.push(Peak2D {
                row,
                col,
                f1_ppm: f1.index_to_ppm(row, plane.rows),
                f2_ppm: f2.index_to_ppm(col, plane.cols),
                intensity,
                snr: ratio.is_finite().then_some(ratio),
            });
            // Keep scratch space proportional to the requested table size.
            if peaks.len() >= cfg.max_peaks.saturating_mul(2) {
                peaks.select_nth_unstable_by(cfg.max_peaks, strongest_first);
                peaks.truncate(cfg.max_peaks);
            }
        }
    }
    peaks.sort_unstable_by(strongest_first);
    peaks.truncate(cfg.max_peaks);
    Ok(PlaneReport {
        noise_sigma,
        threshold,
        peaks,
        total_candidates,
    })
}

fn trace(
    plane: &Signal2D,
    axis: &AxisMeta,
    data: Vec<Complex64>,
    title: String,
) -> Result<Signal1D, &'static str> {
    if data.iter().any(|v| !v.is_finite()) {
        return Err("Non-finite 2D trace. Check the samples or projection scale.");
    }
    let mut meta = plane.meta.clone();
    meta.title = format!("{} · {title}", plane.meta.title);
    meta.axis = axis.clone();
    meta.indirect_axis = None;
    meta.group_delay = None;
    Ok(Signal1D::new(data, Domain::Frequency, meta))
}

/// Extract a complex 1D trace. `axis` is the output dimension. The other
/// coordinate is rounded to the nearest bin, within the outer pixel edges.
pub fn slice(plane: &Signal2D, axis: Axis, fixed_ppm: f64) -> Result<Signal1D, &'static str> {
    let (f1, f2) = axes(plane)?;
    let (out, fixed, n) = match axis {
        Axis::F2 => (f2, f1, plane.rows),
        Axis::F1 => (f1, f2, plane.cols),
    };
    let pos = (fixed.index_to_ppm(0, n) - fixed_ppm) / fixed.bin_width_ppm(n);
    if !(-0.5..=n as f64 - 0.5).contains(&pos) {
        return Err("Slice coordinate is outside the sampled ppm range.");
    }
    let index = (pos.round() as usize).min(n - 1);
    let data = match axis {
        Axis::F2 => plane.row(index).to_vec(),
        Axis::F1 => plane
            .data
            .chunks_exact(plane.cols)
            .map(|line| line[index])
            .collect(),
    };
    let ppm = fixed.index_to_ppm(index, n);
    trace(
        plane,
        out,
        data,
        format!("{axis:?} slice at {ppm:.6} ppm ({})", fixed.nucleus),
    )
}

/// Collapse the other dimension into a 1D trace along `axis`.
pub fn projection(
    plane: &Signal2D,
    axis: Axis,
    kind: Projection,
) -> Result<Signal1D, &'static str> {
    let (f1, f2) = axes(plane)?;
    let (out, n) = match axis {
        Axis::F1 => (f1, plane.rows),
        Axis::F2 => (f2, plane.cols),
    };
    let mut data = vec![Complex64::default(); n];
    for (row, line) in plane.data.chunks_exact(plane.cols).enumerate() {
        for (col, &z) in line.iter().enumerate() {
            if !z.is_finite() {
                return Err("2D spectrum contains a non-finite intensity.");
            }
            let value = &mut data[if axis == Axis::F1 { row } else { col }];
            match kind {
                Projection::Sum => *value += z,
                Projection::MaxMagnitude => value.re = value.re.max(z.norm()),
                Projection::MaxAbs if z.re.abs() > value.re.abs() => value.re = z.re,
                Projection::MaxAbs => {}
            }
        }
    }
    trace(plane, out, data, format!("{axis:?} {kind:?} projection"))
}

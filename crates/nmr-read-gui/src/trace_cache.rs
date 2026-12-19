use egui::Id;
use egui_plot::{PlotMemory, PlotPoint};
use nmr_core::{Domain, Signal1D};
use std::collections::HashMap;
use std::ops::Range;

/// Maximum horizontal display buckets, matching the 4,096-pixel display pooling
/// cap used by `build_2d_color_image` so cache memory stays bounded on native
/// and `wasm32` builds.
pub const MAX_BUCKETS: usize = 4096;

/// Which 1D channel is being displayed from a `Signal1D`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TraceChannel {
    Real,
    Imag,
    Magnitude,
    Baseline,
}

/// Cache key identifying a decimated 1D display trace for a specific viewport.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TraceCacheKey {
    pub trace_id: usize,
    pub channel: TraceChannel,
    pub start: usize,
    pub end: usize,
    pub buckets: usize,
}

#[derive(Debug, Clone)]
struct CachedTrace {
    key: TraceCacheKey,
    points: Vec<PlotPoint>,
}

/// Per-view cache of viewport-decimated 1D display traces.
///
/// Stores at most one screen-sized `Vec<PlotPoint>` per active
/// `(trace_id, channel)` pair. On cache hits the existing buffer is returned
/// without allocation or recomputation; on viewport changes the existing
/// `Vec<PlotPoint>` allocation is cleared and refilled in place.
#[derive(Debug, Default)]
pub struct TraceCache {
    entries: HashMap<(usize, TraceChannel), CachedTrace>,
}

impl TraceCache {
    pub fn clear(&mut self) {
        self.entries.clear();
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Ensure the cached display points for `(trace_id, channel)` match the
    /// requested viewport and bucket count, returning the active cache key.
    pub fn prepare(
        &mut self,
        trace_id: usize,
        channel: TraceChannel,
        signal: &Signal1D,
        x_range: Option<(f64, f64)>,
        buckets: usize,
    ) -> TraceCacheKey {
        let range = visible_index_range(signal, x_range);
        self.prepare_range(trace_id, channel, signal, range, buckets)
    }

    /// Ensure the cached display points for `(trace_id, channel)` match an
    /// explicit sample index slice and bucket count.
    pub fn prepare_range(
        &mut self,
        trace_id: usize,
        channel: TraceChannel,
        signal: &Signal1D,
        range: Range<usize>,
        buckets: usize,
    ) -> TraceCacheKey {
        let n = signal.len();
        let start = range.start.min(n);
        let end = range.end.min(n).max(start);
        let clamped_buckets = buckets.clamp(1, MAX_BUCKETS);
        let key = TraceCacheKey {
            trace_id,
            channel,
            start,
            end,
            buckets: clamped_buckets,
        };

        let entry = self
            .entries
            .entry((trace_id, channel))
            .or_insert_with(|| CachedTrace {
                key: TraceCacheKey {
                    trace_id,
                    channel,
                    start: usize::MAX,
                    end: usize::MAX,
                    buckets: 0,
                },
                points: Vec::new(),
            });

        if entry.key != key {
            entry.key = key;
            decimate_signal_into(
                signal,
                channel,
                start..end,
                clamped_buckets,
                &mut entry.points,
            );
        }

        key
    }

    /// Borrow the previously prepared display points for `(trace_id, channel)`.
    pub fn get(&self, trace_id: usize, channel: TraceChannel) -> Option<&[PlotPoint]> {
        self.entries
            .get(&(trace_id, channel))
            .map(|entry| entry.points.as_slice())
    }

    /// Convenience method that prepares and immediately borrows the cached
    /// display points for a single trace.
    pub fn get_or_build(
        &mut self,
        trace_id: usize,
        channel: TraceChannel,
        signal: &Signal1D,
        x_range: Option<(f64, f64)>,
        buckets: usize,
    ) -> &[PlotPoint] {
        self.prepare(trace_id, channel, signal, x_range, buckets);
        self.get(trace_id, channel).unwrap_or(&[])
    }
}

/// Read the visible X range and pixel bucket budget for an `egui_plot::Plot`
/// from persisted `PlotMemory` before entering `Plot::show`.
///
/// Returns `x_range = None` on the first frame, after a plot reset, or while
/// X auto-bounds are active so callers decimate across the full `0..N` range.
pub fn viewport_from_plot_memory(
    ctx: &egui::Context,
    plot_id: Id,
    fallback_width_pts: f32,
    pixels_per_point: f32,
    reset: bool,
) -> (Option<(f64, f64)>, usize) {
    let mem = if reset {
        None
    } else {
        PlotMemory::load(ctx, plot_id)
    };
    let x_range = mem.as_ref().and_then(|m| {
        let bounds = m.bounds();
        if m.auto_bounds.x || !bounds.is_valid_x() {
            None
        } else {
            Some((bounds.min()[0], bounds.max()[0]))
        }
    });
    let width_pts = mem
        .as_ref()
        .map(|m| m.transform().frame().width())
        .filter(|&w| w.is_finite() && w > 1.0)
        .unwrap_or_else(|| fallback_width_pts.max(1.0));
    let scale = if pixels_per_point.is_finite() && pixels_per_point > 0.0 {
        pixels_per_point
    } else {
        1.0
    };
    let buckets = (width_pts * scale).round().clamp(1.0, MAX_BUCKETS as f32) as usize;
    (x_range, buckets)
}

/// Plot X coordinate for sample index `i` of `signal`.
///
/// Frequency spectra use negated ppm so downfield increases to the left;
/// time-domain FIDs use seconds.
#[inline]
pub fn signal_plot_x(signal: &Signal1D, i: usize) -> f64 {
    match signal.domain {
        Domain::Frequency => -signal.meta.axis.index_to_ppm(i, signal.len()),
        Domain::Time => signal.meta.axis.index_to_time_s(i),
    }
}

/// Map a visible plot X range `[x_min, x_max]` to a sample index slice
/// `start..end` with a one-sample margin on each side.
///
/// When `x_range` is `None` (first frame or plot reset) or non-finite, returns
/// the full `0..N` range so auto-bounds match the true global X and Y extents.
pub fn visible_index_range(signal: &Signal1D, x_range: Option<(f64, f64)>) -> Range<usize> {
    let n = signal.len();
    if n == 0 {
        return 0..0;
    }
    let Some((a, b)) = x_range else {
        return 0..n;
    };
    if !a.is_finite() || !b.is_finite() {
        return 0..n;
    }
    if n == 1 {
        return 0..1;
    }
    let (x_min, x_max) = if a <= b { (a, b) } else { (b, a) };

    let (x0, step) = match signal.domain {
        Domain::Frequency => (
            -signal.meta.axis.index_to_ppm(0, n),
            signal.meta.axis.bin_width_ppm(n),
        ),
        Domain::Time => (0.0, signal.meta.axis.dwell_time_s()),
    };

    if !x0.is_finite() || !step.is_finite() || step <= 0.0 {
        return 0..n;
    }

    let raw_start = ((x_min - x0) / step).floor() - 1.0;
    let raw_end = ((x_max - x0) / step).ceil() + 1.0;

    if raw_end < 0.0 || raw_start >= n as f64 {
        return 0..0;
    }

    let start = raw_start.max(0.0).min((n - 1) as f64) as usize;
    let end_incl = raw_end.max(0.0).min((n - 1) as f64) as usize;
    start..(end_incl + 1)
}

#[inline]
fn channel_value(signal: &Signal1D, channel: TraceChannel, i: usize) -> f64 {
    match channel {
        TraceChannel::Real => signal.data[i].re,
        TraceChannel::Imag => signal.data[i].im,
        TraceChannel::Magnitude => signal.data[i].norm(),
        TraceChannel::Baseline => signal.baseline.as_deref().map_or(0.0, |bl| bl[i]),
    }
}

#[inline]
fn find_bucket_extrema<F>(
    slice: &[num_complex::Complex64],
    b_start: usize,
    mut f: F,
) -> (usize, usize)
where
    F: FnMut(&num_complex::Complex64) -> f64,
{
    let mut min_idx = b_start;
    let mut max_idx = b_start;
    let mut min_val = f64::INFINITY;
    let mut max_val = f64::NEG_INFINITY;

    for (offset, c) in slice.iter().enumerate() {
        let y = f(c);
        if y.is_finite() {
            if y < min_val {
                min_val = y;
                min_idx = b_start + offset;
            }
            if y > max_val {
                max_val = y;
                max_idx = b_start + offset;
            }
        }
    }
    (min_idx, max_idx)
}

#[inline]
fn find_bucket_extrema_f64(slice: &[f64], b_start: usize) -> (usize, usize) {
    let mut min_idx = b_start;
    let mut max_idx = b_start;
    let mut min_val = f64::INFINITY;
    let mut max_val = f64::NEG_INFINITY;

    for (offset, &y) in slice.iter().enumerate() {
        if y.is_finite() {
            if y < min_val {
                min_val = y;
                min_idx = b_start + offset;
            }
            if y > max_val {
                max_val = y;
                max_idx = b_start + offset;
            }
        }
    }
    (min_idx, max_idx)
}

/// Populate `out` with display `PlotPoint`s for `signal[range]` on `channel`.
///
/// - When `range.len() <= 2 * buckets`, emits exact un-decimated samples.
/// - When `range.len() > 2 * buckets`, partitions `range` into `buckets`
///   contiguous buckets and emits each bucket's minimum and maximum sample in
///   original index order, while retaining exact `range.start` and
///   `range.end - 1` endpoints so auto-bounds match the raw signal.
pub fn decimate_signal_into(
    signal: &Signal1D,
    channel: TraceChannel,
    range: Range<usize>,
    buckets: usize,
    out: &mut Vec<PlotPoint>,
) {
    out.clear();
    let n = signal.len();
    if n == 0 {
        return;
    }
    if channel == TraceChannel::Baseline && signal.baseline.as_ref().is_none_or(|bl| bl.len() != n)
    {
        return;
    }

    let start = range.start.min(n);
    let end = range.end.min(n);
    if start >= end {
        return;
    }

    let len = end - start;
    let buckets = buckets.clamp(1, MAX_BUCKETS);

    if len <= 2 * buckets {
        out.reserve(len);
        for i in start..end {
            out.push(PlotPoint::new(
                signal_plot_x(signal, i),
                channel_value(signal, channel, i),
            ));
        }
        return;
    }

    out.reserve(2 * buckets + 2);
    let mut last_pushed: Option<usize> = None;
    let mut push_idx = |i: usize| {
        if last_pushed != Some(i) {
            out.push(PlotPoint::new(
                signal_plot_x(signal, i),
                channel_value(signal, channel, i),
            ));
            last_pushed = Some(i);
        }
    };

    // Always retain the exact left endpoint for accurate X auto-bounds.
    push_idx(start);

    let data = signal.data.as_slice();
    let baseline = signal.baseline.as_deref();

    for b in 0..buckets {
        let b_start = start + ((b as u64 * len as u64) / buckets as u64) as usize;
        let b_end = start + (((b + 1) as u64 * len as u64) / buckets as u64) as usize;
        if b_start >= b_end {
            continue;
        }

        let (min_idx, max_idx) = match channel {
            TraceChannel::Real => find_bucket_extrema(&data[b_start..b_end], b_start, |c| c.re),
            TraceChannel::Imag => find_bucket_extrema(&data[b_start..b_end], b_start, |c| c.im),
            TraceChannel::Magnitude => {
                // `norm_sqr` is strictly monotonic with `norm`, avoiding per-sample `hypot`/`sqrt`.
                find_bucket_extrema(&data[b_start..b_end], b_start, |c| c.norm_sqr())
            }
            TraceChannel::Baseline => {
                find_bucket_extrema_f64(&baseline.unwrap()[b_start..b_end], b_start)
            }
        };

        if min_idx <= max_idx {
            push_idx(min_idx);
            if max_idx != min_idx {
                push_idx(max_idx);
            }
        } else {
            push_idx(max_idx);
            push_idx(min_idx);
        }
    }

    // Always retain the exact right endpoint for accurate X auto-bounds.
    push_idx(end - 1);
}

#[cfg(test)]
mod tests {
    use super::*;
    use nmr_core::AcquisitionParams;
    use num_complex::Complex64;

    fn synthetic_freq_signal(n: usize) -> Signal1D {
        let mut data = vec![Complex64::new(0.0, 0.0); n];
        for (i, c) in data.iter_mut().enumerate() {
            let t = i as f64 / n.max(1) as f64;
            let re = (t * 37.0).sin() * 0.25;
            let im = (t * 23.0).cos() * 0.15;
            *c = Complex64::new(re, im);
        }
        Signal1D::new(data, Domain::Frequency, AcquisitionParams::default())
    }

    #[test]
    fn decimation_preserves_global_and_per_bucket_extrema_and_endpoints() {
        let n = 16_384;
        let mut sig = synthetic_freq_signal(n);
        // Inject narrow single-sample positive and negative spikes in interior buckets.
        sig.data[1234] = Complex64::new(42.5, 0.0);
        sig.data[7777] = Complex64::new(-31.25, 0.0);
        sig.data[14_001] = Complex64::new(19.75, 0.0);

        let buckets = 256;
        let mut pts = Vec::new();
        decimate_signal_into(&sig, TraceChannel::Real, 0..n, buckets, &mut pts);

        assert!(
            pts.len() <= 2 * buckets + 2,
            "expected <= {}, got {}",
            2 * buckets + 2,
            pts.len()
        );

        // Exact endpoints retained for auto-bounds.
        assert_eq!(pts.first().unwrap().x, signal_plot_x(&sig, 0));
        assert_eq!(pts.first().unwrap().y, sig.data[0].re);
        assert_eq!(pts.last().unwrap().x, signal_plot_x(&sig, n - 1));
        assert_eq!(pts.last().unwrap().y, sig.data[n - 1].re);

        // Monotonically increasing X (original index order preserved).
        for w in pts.windows(2) {
            assert!(w[0].x < w[1].x, "non-monotonic X: {} >= {}", w[0].x, w[1].x);
        }

        // Global min and max match raw signal exactly.
        let raw_min = sig.data.iter().map(|c| c.re).fold(f64::INFINITY, f64::min);
        let raw_max = sig
            .data
            .iter()
            .map(|c| c.re)
            .fold(f64::NEG_INFINITY, f64::max);
        let dec_min = pts.iter().map(|p| p.y).fold(f64::INFINITY, f64::min);
        let dec_max = pts.iter().map(|p| p.y).fold(f64::NEG_INFINITY, f64::max);
        assert_eq!(dec_min, raw_min);
        assert_eq!(dec_max, raw_max);

        // Every bucket's exact min and max appear in the decimated output.
        for b in 0..buckets {
            let b_start = (b as u64 * n as u64 / buckets as u64) as usize;
            let b_end = ((b + 1) as u64 * n as u64 / buckets as u64) as usize;
            let b_min = sig.data[b_start..b_end]
                .iter()
                .map(|c| c.re)
                .fold(f64::INFINITY, f64::min);
            let b_max = sig.data[b_start..b_end]
                .iter()
                .map(|c| c.re)
                .fold(f64::NEG_INFINITY, f64::max);
            let x_lo = signal_plot_x(&sig, b_start);
            let x_hi = signal_plot_x(&sig, b_end - 1);
            let bucket_ys: Vec<f64> = pts
                .iter()
                .filter(|p| p.x >= x_lo && p.x <= x_hi)
                .map(|p| p.y)
                .collect();
            assert!(bucket_ys.contains(&b_min), "bucket {b} missing min {b_min}");
            assert!(bucket_ys.contains(&b_max), "bucket {b} missing max {b_max}");
        }
    }

    #[test]
    fn zoomed_in_below_threshold_returns_exact_samples_with_one_sample_margin() {
        let sig = synthetic_freq_signal(4096);
        let x_left = signal_plot_x(&sig, 500);
        let x_right = signal_plot_x(&sig, 560);
        let range = visible_index_range(&sig, Some((x_left, x_right)));
        assert_eq!(range, 499..562);

        let mut pts = Vec::new();
        decimate_signal_into(&sig, TraceChannel::Real, range.clone(), 1200, &mut pts);
        assert_eq!(pts.len(), range.len());
        for (p, i) in pts.iter().zip(range) {
            assert_eq!(p.x, signal_plot_x(&sig, i));
            assert_eq!(p.y, sig.data[i].re);
        }
    }

    #[test]
    fn time_domain_visible_range_maps_seconds_with_margin() {
        let mut sig = synthetic_freq_signal(2048);
        sig.domain = Domain::Time;
        let x_left = signal_plot_x(&sig, 100);
        let x_right = signal_plot_x(&sig, 150);
        let range = visible_index_range(&sig, Some((x_left, x_right)));
        assert_eq!(range, 99..152);
    }

    #[test]
    fn cache_reuses_existing_buffer_when_viewport_is_unchanged() {
        let sig = synthetic_freq_signal(65_536);
        let mut cache = TraceCache::default();

        let first = cache.get_or_build(1, TraceChannel::Real, &sig, None, 1280);
        let first_ptr = first.as_ptr();
        let first_len = first.len();

        let second = cache.get_or_build(1, TraceChannel::Real, &sig, None, 1280);
        assert_eq!(second.as_ptr(), first_ptr);
        assert_eq!(second.len(), first_len);

        // Changing viewport updates points while keeping cache size bounded to 1 entry.
        let zoomed_x = (signal_plot_x(&sig, 10_000), signal_plot_x(&sig, 10_200));
        let third_len = cache
            .get_or_build(1, TraceChannel::Real, &sig, Some(zoomed_x), 1280)
            .len();
        assert_eq!(cache.len(), 1);
        assert_eq!(third_len, 203); // 10_000..=10_200 + 1-sample margin on each side
    }

    #[test]
    fn regression_262k_spectrum_never_returns_full_length_at_standard_viewport() {
        let sig = synthetic_freq_signal(262_144);
        let mut cache = TraceCache::default();
        let buckets = 1280;
        let pts = cache.get_or_build(0, TraceChannel::Real, &sig, None, buckets);
        assert!(
            pts.len() <= 2 * buckets + 2,
            "regression: returned {} points for 262,144-point spectrum at {buckets}px viewport",
            pts.len()
        );
        assert!(pts.len() < sig.len() / 50);
    }
}

use egui_plot::PlotPoints;
use nmr_core::{AcquisitionParams, Domain, Signal1D};
use nmr_read_gui::trace_cache::{TraceCache, TraceChannel, signal_plot_x};
use num_complex::Complex64;
use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

struct CountingAlloc;

static ALLOC_BYTES: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOC_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if new_size > layout.size() {
            ALLOC_BYTES.fetch_add(new_size - layout.size(), Ordering::Relaxed);
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn reset_alloc_bytes() {
    ALLOC_BYTES.store(0, Ordering::SeqCst);
}

fn alloc_bytes() -> usize {
    ALLOC_BYTES.load(Ordering::SeqCst)
}

fn make_signal(n: usize) -> Signal1D {
    let mut data = Vec::with_capacity(n);
    let mut baseline = Vec::with_capacity(n);
    for i in 0..n {
        let t = i as f64 / n as f64;
        let peak = if i == n / 3 {
            100.0
        } else if i == (2 * n) / 3 {
            -60.0
        } else {
            (t * 200.0).sin() * 0.5
        };
        data.push(Complex64::new(peak, (t * 150.0).cos() * 0.25));
        baseline.push(0.05 * t);
    }
    let mut sig = Signal1D::new(data, Domain::Frequency, AcquisitionParams::default());
    sig.baseline = Some(baseline);
    sig
}

fn baseline_frame(sig: &Signal1D, channels: &[TraceChannel]) -> usize {
    let x_vals: Vec<f64> = sig.x_axis_ppm().into_iter().map(|p| -p).collect();
    let mut total_pts = 0usize;
    for &ch in channels {
        let pts: PlotPoints = match ch {
            TraceChannel::Real => x_vals
                .iter()
                .zip(sig.data.iter())
                .map(|(&x, c)| [x, c.re])
                .collect(),
            TraceChannel::Imag => x_vals
                .iter()
                .zip(sig.data.iter())
                .map(|(&x, c)| [x, c.im])
                .collect(),
            TraceChannel::Magnitude => x_vals
                .iter()
                .zip(sig.data.iter())
                .map(|(&x, c)| [x, c.norm()])
                .collect(),
            TraceChannel::Baseline => {
                let bl = sig.baseline.as_ref().unwrap();
                x_vals
                    .iter()
                    .zip(bl.iter())
                    .map(|(&x, &b)| [x, b])
                    .collect()
            }
        };
        total_pts += black_box(pts.points().len());
    }
    total_pts
}

fn run_case(n: usize, channels: &[TraceChannel], buckets: usize, iters: usize) {
    let sig = make_signal(n);

    // 1. Baseline full-array construction per frame.
    let _ = baseline_frame(&sig, channels);
    reset_alloc_bytes();
    let t0 = Instant::now();
    let mut sink = 0usize;
    for _ in 0..iters {
        sink += baseline_frame(&sig, channels);
    }
    let base_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
    let base_bytes = alloc_bytes() as f64 / iters as f64;
    black_box(sink);

    // 2. Zoomed-out decimated build (pan/zoom miss with warmed buffer reuse).
    let mut cache = TraceCache::default();
    for &ch in channels {
        cache.prepare(0, ch, &sig, None, buckets);
    }
    let x_lo = signal_plot_x(&sig, 0);
    let x_hi = signal_plot_x(&sig, n - 1);
    let span = x_hi - x_lo;
    reset_alloc_bytes();
    let t1 = Instant::now();
    let mut dec_pts = 0usize;
    for i in 0..iters {
        let shift = (i % 17) as f64 * (span / n as f64) * 3.0;
        let range = Some((x_lo + shift, x_hi - shift));
        for &ch in channels {
            cache.prepare(0, ch, &sig, range, buckets);
            dec_pts += black_box(cache.get(0, ch).unwrap().len());
        }
    }
    let pan_ms = t1.elapsed().as_secs_f64() * 1000.0 / iters as f64;
    let pan_bytes = alloc_bytes() as f64 / iters as f64;
    black_box(dec_pts);

    // 3. Steady-state hover repaint (cache hit, zero allocations).
    for &ch in channels {
        cache.prepare(0, ch, &sig, None, buckets);
    }
    reset_alloc_bytes();
    let t2 = Instant::now();
    let mut hit_pts = 0usize;
    for _ in 0..iters {
        for &ch in channels {
            cache.prepare(0, ch, &sig, None, buckets);
            let pts = PlotPoints::Borrowed(cache.get(0, ch).unwrap());
            hit_pts += black_box(pts.points().len());
        }
    }
    let steady_ms = t2.elapsed().as_secs_f64() * 1000.0 / iters as f64;
    let steady_bytes = alloc_bytes() as f64 / iters as f64;
    black_box(hit_pts);

    println!(
        "N={n:>7} traces={} | baseline: {:6.3} ms ({:5.2} MB) | pan/zoom: {:6.3} ms ({:6.0} B, {:5.1}x faster) | steady: {:6.4} ms ({:4.0} B, {:6.0}x faster)",
        channels.len(),
        base_ms,
        base_bytes / (1024.0 * 1024.0),
        pan_ms,
        pan_bytes,
        base_ms / pan_ms.max(1e-9),
        steady_ms,
        steady_bytes,
        base_ms / steady_ms.max(1e-9),
    );
}

fn main() {
    let one = [TraceChannel::Real];
    let four = [
        TraceChannel::Real,
        TraceChannel::Imag,
        TraceChannel::Magnitude,
        TraceChannel::Baseline,
    ];
    let buckets = 1280;
    println!("1D plot trace benchmark (viewport = {buckets} px):");
    run_case(65_536, &one, buckets, 30);
    run_case(65_536, &four, buckets, 30);
    run_case(262_144, &one, buckets, 20);
    run_case(262_144, &four, buckets, 20);
}

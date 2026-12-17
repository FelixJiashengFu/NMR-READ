//! Black-box analytical tests for mixed-domain 2D FFT (`fft_2d`).
//!
//! Expected contract under test: an axis already in [`Domain`] frequency state is
//! never re-transformed (no second DFT, no reordering, no first-sample
//! half-weighting), an axis in [`Domain::Time`] is transformed only when
//! requested (F2 always; F1 only when `transform_f1` is set), and the
//! half-dwell first-sample factor of 0.5 applies only along transformed axes.
//!
//! All references are independent of the production code: expectations come
//! from direct DFT summation (`exp(-2*pi*i*k*n/N)` per sample, `1/sqrt(N)`
//! normalisation) in the documented NMR display ordering (display index 0 is
//! the `+SW/2` bin at DFT bin `N/2`, display index `N/2` is the carrier at DFT
//! bin 0), from closed forms for separable pure tones, and from closed forms
//! for a corner impulse. No production helper is used to build expectations.

use nmr_core::{AcquisitionParams, Domain, Signal2D};
use nmr_dsp::fft_2d;
use num_complex::Complex64;
use std::f64::consts::TAU;

const TOL: f64 = 1e-9;

fn cis(angle: f64) -> Complex64 {
    Complex64::new(angle.cos(), angle.sin())
}

fn make2d(rows: usize, cols: usize, data: Vec<Complex64>, f2: Domain, f1: Domain) -> Signal2D {
    Signal2D::new(rows, cols, data, f2, f1, AcquisitionParams::default())
}

/// Deterministic non-trivial complex data (not a pure tone, not separable
/// in a way that would hide an axis swap).
fn generic_matrix(rows: usize, cols: usize) -> Vec<Complex64> {
    let mut data = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        for c in 0..cols {
            let (r, c) = (r as f64, c as f64);
            data.push(Complex64::new(
                (0.7 * r + 1.3 * c + 0.4).sin() + 0.5 * (1.7 * r - 0.9 * c).cos(),
                (0.9 * r + 2.1 * c).cos() - 0.4 * (2.3 * r + 0.5 * c).sin(),
            ));
        }
    }
    data
}

/// DFT bin index placed at display (plotting) index `i` for length `n`.
fn dft_bin_for_display(i: usize, n: usize) -> usize {
    (n / 2 + n - i) % n
}

/// Display index at which signed bin `bin` (cycles per window) is plotted.
fn display_index_for_signed_bin(bin: i32, n: usize) -> usize {
    let k = bin.rem_euclid(n as i32) as usize;
    (n / 2 + n - k) % n
}

/// Independent forward DFT of one line segment, returned in display ordering.
fn dft_display_ordered(line: &[Complex64], half_first: bool) -> Vec<Complex64> {
    let n = line.len();
    let norm = 1.0 / (n as f64).sqrt();
    (0..n)
        .map(|i| {
            let k = dft_bin_for_display(i, n);
            let mut sum = Complex64::new(0.0, 0.0);
            for (idx, &x) in line.iter().enumerate() {
                let w = if idx == 0 && half_first { 0.5 } else { 1.0 };
                sum += x * w * cis(-TAU * (k * idx) as f64 / n as f64);
            }
            sum * norm
        })
        .collect()
}

fn apply_row_dft(grid: &[Complex64], rows: usize, cols: usize, half_first: bool) -> Vec<Complex64> {
    let mut out = vec![Complex64::new(0.0, 0.0); rows * cols];
    for r in 0..rows {
        let transformed = dft_display_ordered(&grid[r * cols..(r + 1) * cols], half_first);
        out[r * cols..(r + 1) * cols].copy_from_slice(&transformed);
    }
    out
}

fn apply_col_dft(grid: &[Complex64], rows: usize, cols: usize, half_first: bool) -> Vec<Complex64> {
    let mut out = vec![Complex64::new(0.0, 0.0); rows * cols];
    for c in 0..cols {
        let line: Vec<Complex64> = (0..rows).map(|r| grid[r * cols + c]).collect();
        let transformed = dft_display_ordered(&line, half_first);
        for r in 0..rows {
            out[r * cols + c] = transformed[r];
        }
    }
    out
}

/// Mechanical reference: apply row/column DFTs exactly as flagged, with
/// independent first-sample half-weighting flags per axis.
fn reference_transform(
    input: &[Complex64],
    rows: usize,
    cols: usize,
    transform_f2: bool,
    transform_f1: bool,
    half_f2: bool,
    half_f1: bool,
) -> Vec<Complex64> {
    let mut grid = input.to_vec();
    if transform_f2 {
        grid = apply_row_dft(&grid, rows, cols, half_f2);
    }
    if transform_f1 {
        grid = apply_col_dft(&grid, rows, cols, half_f1);
    }
    grid
}

/// Domain-respecting expectation: transform F2 iff it is time-domain,
/// transform F1 iff requested and it is time-domain; half-weight the first
/// sample only along axes that are actually transformed.
fn expected_mixed(
    input: &[Complex64],
    rows: usize,
    cols: usize,
    f2: Domain,
    f1: Domain,
    transform_f1: bool,
) -> Vec<Complex64> {
    reference_transform(
        input,
        rows,
        cols,
        f2 == Domain::Time,
        transform_f1 && f1 == Domain::Time,
        true,
        true,
    )
}

fn max_diff(a: &[Complex64], b: &[Complex64]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (*x - *y).norm())
        .fold(0.0_f64, f64::max)
}

fn assert_grid_close(actual: &[Complex64], expected: &[Complex64], cols: usize, ctx: &str) {
    assert_eq!(actual.len(), expected.len(), "{ctx}: length mismatch");
    for (idx, (&got, &want)) in actual.iter().zip(expected.iter()).enumerate() {
        let diff = (got - want).norm();
        assert!(
            diff < TOL,
            "{ctx}: mismatch at row {} col {}: got {got}, expected {want} (|diff|={diff})",
            idx / cols,
            idx % cols
        );
    }
}

fn assert_grid_differs(actual: &[Complex64], other: &[Complex64], ctx: &str) {
    let diff = max_diff(actual, other);
    assert!(
        diff > 1e-3,
        "{ctx}: outputs should differ clearly, max |diff|={diff}"
    );
}

#[test]
fn both_time_full_transform_matches_independent_dft_on_rectangles() {
    // Even/odd and transposed rectangles pin down which length normalises
    // and reorders each axis.
    for (rows, cols) in [(6usize, 5usize), (5, 6), (7, 4), (4, 7)] {
        let input = generic_matrix(rows, cols);
        let sig = make2d(rows, cols, input.clone(), Domain::Time, Domain::Time);
        let out = fft_2d(&sig, true);
        assert_eq!(out.f2_domain, Domain::Frequency, "{rows}x{cols} F2 domain");
        assert_eq!(out.f1_domain, Domain::Frequency, "{rows}x{cols} F1 domain");
        let expected = expected_mixed(&input, rows, cols, Domain::Time, Domain::Time, true);
        assert_grid_close(
            &out.data,
            &expected,
            cols,
            &format!("both-time full {rows}x{cols}"),
        );
    }
}

#[test]
fn decaying_separable_tone_matches_independent_dft() {
    // Realistic NMR-like signal: separable decaying envelope times a
    // separable complex exponential at signed bins (-2, +3) on a 6x5 grid.
    let (rows, cols) = (6usize, 5usize);
    let (mr, mc) = (-2.0_f64, 3.0_f64);
    let mut input = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        for c in 0..cols {
            let envelope =
                1.3 * (-0.55 * r as f64 / rows as f64 - 0.4 * c as f64 / cols as f64).exp();
            let phase = 0.4 + TAU * (mr * r as f64 / rows as f64 + mc * c as f64 / cols as f64);
            input.push(cis(phase) * envelope);
        }
    }
    let sig = make2d(rows, cols, input.clone(), Domain::Time, Domain::Time);
    let out = fft_2d(&sig, true);
    let expected = expected_mixed(&input, rows, cols, Domain::Time, Domain::Time, true);
    assert_grid_close(&out.data, &expected, cols, "decaying separable tone");
}

#[test]
fn all_domain_and_flag_combinations_follow_mixed_contract() {
    // 4 domain combinations x both values of transform_f1 on an odd x even
    // rectangle. F1 must end in Frequency only when it was time-domain and
    // transformation was requested; F2 must never be re-transformed.
    let (rows, cols) = (5usize, 6usize);
    for f2 in [Domain::Time, Domain::Frequency] {
        for f1 in [Domain::Time, Domain::Frequency] {
            for transform_f1 in [true, false] {
                let input = generic_matrix(rows, cols);
                let sig = make2d(rows, cols, input.clone(), f2, f1);
                let out = fft_2d(&sig, transform_f1);
                let ctx = format!("f2={f2:?} f1={f1:?} transform_f1={transform_f1}");
                assert_eq!(out.f2_domain, Domain::Frequency, "{ctx}: F2 domain");
                let expected_f1 = if transform_f1 && f1 == Domain::Time {
                    Domain::Frequency
                } else {
                    f1
                };
                assert_eq!(out.f1_domain, expected_f1, "{ctx}: F1 domain");
                let expected = expected_mixed(&input, rows, cols, f2, f1, transform_f1);
                assert_grid_close(&out.data, &expected, cols, &ctx);
            }
        }
    }
}

#[test]
fn f2_already_frequency_only_f1_is_transformed() {
    let (rows, cols) = (5usize, 6usize);
    let input = generic_matrix(rows, cols);
    let sig = make2d(rows, cols, input.clone(), Domain::Frequency, Domain::Time);
    let out = fft_2d(&sig, true);
    assert_eq!(out.f2_domain, Domain::Frequency);
    assert_eq!(out.f1_domain, Domain::Frequency);

    // Only the column transform (with first-row half-weighting) may be applied.
    let expected = reference_transform(&input, rows, cols, false, true, true, true);
    assert_grid_close(&out.data, &expected, cols, "F2=frequency, F1=time");
    // F1 really was transformed, not left as a copy of the input.
    assert_grid_differs(&out.data, &input, "F1 must be transformed");
    // Re-transforming F2 would give a clearly different matrix.
    let retransformed = reference_transform(&input, rows, cols, true, true, true, true);
    assert_grid_differs(&out.data, &retransformed, "F2 must not be re-transformed");
    // Dropping the first-row half-weighting would also differ.
    let no_half = reference_transform(&input, rows, cols, false, true, true, false);
    assert_grid_differs(&out.data, &no_half, "F1 first sample must be half-weighted");
}

#[test]
fn f1_already_frequency_flag_true_does_not_retransform_f1() {
    let (rows, cols) = (6usize, 5usize);
    let input = generic_matrix(rows, cols);
    let sig = make2d(rows, cols, input.clone(), Domain::Time, Domain::Frequency);
    let out = fft_2d(&sig, true);
    assert_eq!(out.f2_domain, Domain::Frequency);
    assert_eq!(out.f1_domain, Domain::Frequency);

    // Only the row transform (with first-column half-weighting) may be applied,
    // even though transform_f1 was requested.
    let expected = reference_transform(&input, rows, cols, true, false, true, true);
    assert_grid_close(&out.data, &expected, cols, "F2=time, F1=frequency");
    assert_grid_differs(&out.data, &input, "F2 must be transformed");
    let retransformed = reference_transform(&input, rows, cols, true, true, true, true);
    assert_grid_differs(&out.data, &retransformed, "F1 must not be re-transformed");
    let no_half = reference_transform(&input, rows, cols, true, false, false, true);
    assert_grid_differs(&out.data, &no_half, "F2 first sample must be half-weighted");
}

#[test]
fn partial_transform_without_f1_request_leaves_f1_in_time() {
    let (rows, cols) = (7usize, 4usize);
    let input = generic_matrix(rows, cols);
    let sig = make2d(rows, cols, input.clone(), Domain::Time, Domain::Time);
    let out = fft_2d(&sig, false);
    assert_eq!(out.f2_domain, Domain::Frequency);
    assert_eq!(
        out.f1_domain,
        Domain::Time,
        "unrequested F1 must stay in time domain"
    );

    let expected = reference_transform(&input, rows, cols, true, false, true, true);
    assert_grid_close(&out.data, &expected, cols, "partial F2-only transform");
    let full = reference_transform(&input, rows, cols, true, true, true, true);
    assert_grid_differs(
        &out.data,
        &full,
        "F1 must not be transformed when not requested",
    );
}

#[test]
fn both_axes_already_frequency_is_exact_noop() {
    let (rows, cols) = (4usize, 7usize);
    let input = generic_matrix(rows, cols);
    for transform_f1 in [true, false] {
        let sig = make2d(
            rows,
            cols,
            input.clone(),
            Domain::Frequency,
            Domain::Frequency,
        );
        let out = fft_2d(&sig, transform_f1);
        assert_eq!(out.f2_domain, Domain::Frequency);
        assert_eq!(out.f1_domain, Domain::Frequency);
        assert_eq!(
            out.data, input,
            "transform_f1={transform_f1}: already-frequency input must be returned unchanged"
        );
    }
}

#[test]
fn separable_pure_tones_land_on_expected_bins_with_closed_form_values() {
    // (rows, signed F1 bin, cols, signed F2 bin) covering even, odd, and
    // carrier-bin (0) cases.
    let cases = [(8usize, -2i32, 6usize, 2i32), (7, 3, 5, -1), (5, 0, 6, -2)];
    for (case_idx, &(rows, mr, cols, mc)) in cases.iter().enumerate() {
        let amp = 1.3 + 0.2 * case_idx as f64;
        let phase = -0.4 + 0.5 * case_idx as f64;
        let mut input = Vec::with_capacity(rows * cols);
        for r in 0..rows {
            for c in 0..cols {
                let angle = phase
                    + TAU
                        * (mr as f64 * r as f64 / rows as f64 + mc as f64 * c as f64 / cols as f64);
                input.push(cis(angle) * amp);
            }
        }
        let sig = make2d(rows, cols, input, Domain::Time, Domain::Time);
        let out = fft_2d(&sig, true);
        let ctx = format!("tone case {case_idx}: {rows}x{cols} bins ({mr},{mc})");

        let peak_r = display_index_for_signed_bin(mr, rows);
        let peak_c = display_index_for_signed_bin(mc, cols);
        // Sign convention: positive bins sit downfield of the carrier index
        // (smaller display index), negative bins upfield of it.
        match mr.cmp(&0) {
            std::cmp::Ordering::Less => {
                assert!(peak_r > rows / 2, "{ctx}: negative F1 bin upfield")
            }
            std::cmp::Ordering::Greater => {
                assert!(peak_r < rows / 2, "{ctx}: positive F1 bin downfield")
            }
            std::cmp::Ordering::Equal => assert_eq!(peak_r, rows / 2, "{ctx}: carrier F1 bin"),
        }
        match mc.cmp(&0) {
            std::cmp::Ordering::Less => {
                assert!(peak_c > cols / 2, "{ctx}: negative F2 bin upfield")
            }
            std::cmp::Ordering::Greater => {
                assert!(peak_c < cols / 2, "{ctx}: positive F2 bin downfield")
            }
            std::cmp::Ordering::Equal => assert_eq!(peak_c, cols / 2, "{ctx}: carrier F2 bin"),
        }

        let peak_idx = out
            .data
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.norm().total_cmp(&b.norm()))
            .map(|(idx, _)| idx)
            .expect("non-empty grid");
        assert_eq!(
            peak_idx,
            peak_r * cols + peak_c,
            "{ctx}: global maximum must be at the expected peak bin"
        );

        // Closed form of the half-weighted separable DFT:
        //   F(N, m, k) = (N * [k == m mod N] - 0.5) / sqrt(N)
        // per axis, times amp * exp(i*phase). Off-peak values are therefore
        // -0.5/sqrt(N) per mismatched axis (a phase flip), not zero.
        let factor = |n: usize, m: i32, out_idx: usize| -> f64 {
            let on_peak = dft_bin_for_display(out_idx, n) == m.rem_euclid(n as i32) as usize;
            ((if on_peak { n as f64 } else { 0.0 }) - 0.5) / (n as f64).sqrt()
        };
        let closed_form = |out_r: usize, out_c: usize| -> Complex64 {
            Complex64::from_polar(amp, phase) * factor(rows, mr, out_r) * factor(cols, mc, out_c)
        };
        let probe_r = (peak_r + 1) % rows;
        let probe_c = (peak_c + 1) % cols;
        for (out_r, out_c) in [
            (peak_r, peak_c),
            (peak_r, probe_c),
            (probe_r, peak_c),
            (0, 0),
        ] {
            let got = out.data[out_r * cols + out_c];
            let want = closed_form(out_r, out_c);
            assert!(
                (got - want).norm() < TOL,
                "{ctx}: at row {out_r} col {out_c}: got {got}, closed form {want}"
            );
        }
        let peak_want = amp * (rows as f64 - 0.5) / (rows as f64).sqrt() * (cols as f64 - 0.5)
            / (cols as f64).sqrt();
        assert!(
            (out.data[peak_idx].norm() - peak_want).abs() < TOL,
            "{ctx}: peak magnitude {} vs closed form {peak_want}",
            out.data[peak_idx].norm()
        );
    }
}

#[test]
fn corner_impulse_half_weighting_follows_transformed_axes_only() {
    // Impulse of amplitude A at (0,0). Closed form per case: the value
    // A * (0.5 if F2 transformed) * (0.5 if F1 transformed), divided by
    // sqrt(cols) and/or sqrt(rows) for each transformed axis, spread over
    // the transformed axis/axes and zero elsewhere; untouched axes keep the
    // impulse localised.
    let (rows, cols) = (4usize, 5usize);
    let amp = 2.0_f64;
    let mut input = vec![Complex64::new(0.0, 0.0); rows * cols];
    input[0] = Complex64::new(amp, 0.0);

    let cases = [
        (Domain::Time, Domain::Time, true),
        (Domain::Time, Domain::Time, false),
        (Domain::Time, Domain::Frequency, true),
        (Domain::Frequency, Domain::Time, true),
        (Domain::Frequency, Domain::Time, false),
        (Domain::Frequency, Domain::Frequency, true),
        (Domain::Frequency, Domain::Frequency, false),
    ];
    for (f2, f1, transform_f1) in cases {
        let sig = make2d(rows, cols, input.clone(), f2, f1);
        let out = fft_2d(&sig, transform_f1);
        let ctx = format!("impulse f2={f2:?} f1={f1:?} transform_f1={transform_f1}");
        let eff_f2 = f2 == Domain::Time;
        let eff_f1 = transform_f1 && f1 == Domain::Time;
        assert_eq!(out.f2_domain, Domain::Frequency, "{ctx}");
        assert_eq!(
            out.f1_domain,
            if eff_f1 { Domain::Frequency } else { f1 },
            "{ctx}"
        );

        let mut value = amp;
        if eff_f2 {
            value *= 0.5 / (cols as f64).sqrt();
        }
        if eff_f1 {
            value *= 0.5 / (rows as f64).sqrt();
        }
        for r in 0..rows {
            for c in 0..cols {
                let want = if (eff_f2 || c == 0) && (eff_f1 || r == 0) {
                    Complex64::new(value, 0.0)
                } else {
                    Complex64::new(0.0, 0.0)
                };
                let got = out.data[r * cols + c];
                assert!(
                    (got - want).norm() < TOL,
                    "{ctx}: at row {r} col {c}: got {got}, expected {want}"
                );
            }
        }
    }
}

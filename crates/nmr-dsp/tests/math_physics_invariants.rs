use nmr_core::{AcquisitionParams, Domain, Signal1D, compute_metrics, estimate_noise_sigma};
use nmr_dsp::multiscan::generate_noisy_scans;
use nmr_dsp::synthetic::preset_multiplets;
use nmr_dsp::wavelet::{iswt_1d, swt_1d};
use nmr_dsp::{
    ApodizationConfig, CadzowConfig, SyntheticPreset, WaveletFamily, WindowType, add_complex_noise,
    apply_apodization, arpls_baseline, auto_phase_entropy, average_scans, cadzow_denoise, fft_1d,
    generate_synthetic_fid, ifft_1d, phase_correct, pick_peaks, remove_digital_filter,
    savitzky_golay_smooth,
};
use num_complex::Complex64;
use std::f64::consts::TAU;

#[test]
fn test_bloch_pascal_multiplet_exact_pole_counts_and_weights() {
    let eth_mults = preset_multiplets(SyntheticPreset::Ethanol);
    let eth_poles: usize = eth_mults.iter().map(|m| m.multiplicity_n + 1).sum();
    assert_eq!(
        eth_poles, 9,
        "Ethanol has 1 + 3 + 4 + 1 = 9 multiplet lines"
    );

    let eb_mults = preset_multiplets(SyntheticPreset::Ethylbenzene);
    let eb_poles: usize = eb_mults.iter().map(|m| m.multiplicity_n + 1).sum();
    assert_eq!(
        eb_poles, 13,
        "Ethylbenzene has 1 + 3 + 4 + 3 + 2 = 13 lines"
    );

    let eth_fid = generate_synthetic_fid(SyntheticPreset::Ethanol, 512, 500.0, 10.0, 5.0, 0.0, 1);
    let expected_eth_t0: f64 = eth_mults.iter().map(|m| m.amplitude).sum();
    assert!((eth_fid.data[0].re - expected_eth_t0).abs() < 1e-12);
    assert!(eth_fid.data[0].im.abs() < 1e-12);

    let eb_fid =
        generate_synthetic_fid(SyntheticPreset::Ethylbenzene, 512, 500.0, 10.0, 5.0, 0.0, 1);
    let expected_eb_t0: f64 = eb_mults.iter().map(|m| m.amplitude).sum();
    assert!((eb_fid.data[0].re - expected_eb_t0).abs() < 1e-12);
    assert!(eb_fid.data[0].im.abs() < 1e-12);
}

#[test]
fn test_fft_unitarity_parseval_and_half_dwell_baseline_elimination() {
    let fid = generate_synthetic_fid(SyntheticPreset::Ethanol, 512, 500.0, 10.0, 5.0, 0.1, 7);
    let energy_time: f64 = fid.data.iter().map(|c| c.norm_sqr()).sum();
    let spec = fft_1d(&fid, false);
    let energy_freq: f64 = spec.data.iter().map(|c| c.norm_sqr()).sum();
    assert!(
        (energy_time - energy_freq).abs() / energy_time < 1e-12,
        "Parseval identity mismatch: {energy_time} vs {energy_freq}"
    );

    let rec = ifft_1d(&spec);
    let max_rt_err = fid
        .data
        .iter()
        .zip(rec.data.iter())
        .map(|(a, b)| (*a - *b).norm())
        .fold(0.0_f64, f64::max);
    assert!(max_rt_err < 1e-12, "FFT-IFFT roundtrip error {max_rt_err}");

    // Half-dwell first-point rule (Otting et al. 1986):
    // For on-resonance decay s[n] = exp(-n*dt/T2*), halving s[0] eliminates the +0.5*s[0]/sqrt(N)
    // DC baseline pedestal in the absorption spectrum.
    let n = 4096;
    let sw_hz = 5000.0;
    let dt = 1.0 / sw_hz;
    let t2 = 0.05;
    let mut meta = AcquisitionParams::default();
    meta.axis.spectral_width_hz = sw_hz;
    let exp_data: Vec<Complex64> = (0..n)
        .map(|i| Complex64::new((-((i as f64) * dt) / t2).exp(), 0.0))
        .collect();
    let exp_fid = Signal1D::new(exp_data, Domain::Time, meta);

    let spec_uncorrected = fft_1d(&exp_fid, false);
    let spec_half_dwell = fft_1d(&exp_fid, true);
    let expected_pedestal = 0.5 / (n as f64).sqrt();

    // Index 0 corresponds to Nyquist k = N/2, far from the carrier resonance.
    let edge_uncorr = spec_uncorrected.data[0].re;
    let edge_half = spec_half_dwell.data[0].re;
    assert!(
        (edge_uncorr - expected_pedestal).abs() < 1e-4,
        "Expected pedestal {expected_pedestal}, got {edge_uncorr}"
    );
    assert!(
        edge_uncorr.abs() / edge_half.abs().max(1e-15) > 100.0,
        "Half-dwell failed to suppress DC pedestal: {edge_uncorr} vs {edge_half}"
    );
}

#[test]
fn test_bruker_fractional_group_delay_shift_exact() {
    use rustfft::FftPlanner;

    // Smooth bandlimited waveform shifted right by fractional Bruker delay 67.98
    let n = 512;
    let delay = 67.98_f64;
    let clean: Vec<Complex64> = (0..n)
        .map(|i| {
            let x = (i as f64 - 160.0) / 20.0;
            let env = (-0.5 * x * x).exp();
            Complex64::from_polar(env, 0.25 * (i as f64))
        })
        .collect();

    let mut delayed = clean.clone();
    let mut planner = FftPlanner::<f64>::new();
    let fft = planner.plan_fft_forward(n);
    let ifft = planner.plan_fft_inverse(n);
    fft.process(&mut delayed);
    let half = n / 2;
    for (k, val) in delayed.iter_mut().enumerate() {
        let k_signed = if k <= half {
            k as f64
        } else {
            (k as isize - n as isize) as f64
        };
        let angle = -TAU * k_signed * delay / (n as f64);
        *val *= Complex64::from_polar(1.0, angle);
    }
    ifft.process(&mut delayed);
    for val in &mut delayed {
        *val /= n as f64;
    }

    let meta = AcquisitionParams {
        group_delay: Some(delay),
        ..Default::default()
    };
    let sig = Signal1D::new(delayed, Domain::Time, meta);
    let recovered = remove_digital_filter(&sig, None);
    assert!(recovered.digital_filter_removed);
    assert_eq!(recovered.len(), n - delay.ceil() as usize);

    let max_err = recovered
        .data
        .iter()
        .zip(clean.iter())
        .map(|(a, b)| (*a - *b).norm())
        .fold(0.0_f64, f64::max);
    assert!(
        max_err < 1e-11,
        "Fractional group delay removal residual {max_err}"
    );
}

#[test]
fn test_ernst_matched_filter_maximizes_snr() {
    let n = 2048;
    let sw_hz = 500.0;
    let dt = 1.0 / sw_hz;
    let t2 = 0.2;
    let lb_opt = 1.0 / (std::f64::consts::PI * t2); // ~1.59155 Hz

    let mut meta = AcquisitionParams::default();
    meta.axis.spectral_width_hz = sw_hz;
    meta.axis.spectrometer_freq_mhz = 500.0;
    let clean_data: Vec<Complex64> = (0..n)
        .map(|i| Complex64::new((-((i as f64) * dt) / t2).exp(), 0.0))
        .collect();
    let clean_fid = Signal1D::new(clean_data, Domain::Time, meta);

    let avg_snr = |lb: f64| -> f64 {
        // Measure true pointwise frequency-bin noise standard deviation across noise-only
        // realizations passed through the identical apodization + FFT pipeline, because
        // exponential apodization correlates adjacent spectral bins (making diff-based MAD shrink).
        let trials = 32u64;
        let mut clean_apod_fid = clean_fid.clone();
        let (apod_clean, _) = apply_apodization(
            &clean_apod_fid,
            &ApodizationConfig {
                window: WindowType::Exponential,
                lb_hz: lb,
                ..Default::default()
            },
        );
        clean_apod_fid = apod_clean;
        let clean_spec = fft_1d(&clean_apod_fid, true).real();
        let peak = clean_spec.iter().copied().fold(f64::NEG_INFINITY, f64::max);

        let zero_fid = Signal1D::new(
            vec![Complex64::new(0.0, 0.0); n],
            Domain::Time,
            clean_fid.meta.clone(),
        );
        let mut sum_sq_noise = 0.0;
        let mut count = 0usize;
        for seed in 100..(100 + trials) {
            let noise_only = add_complex_noise(&zero_fid, 0.35, seed);
            let (apod_noise, _) = apply_apodization(
                &noise_only,
                &ApodizationConfig {
                    window: WindowType::Exponential,
                    lb_hz: lb,
                    ..Default::default()
                },
            );
            let noise_spec = fft_1d(&apod_noise, true).real();
            for &v in &noise_spec {
                sum_sq_noise += v * v;
                count += 1;
            }
        }
        let noise_rms = (sum_sq_noise / count as f64).sqrt();
        peak / noise_rms
    };

    let snr_0 = avg_snr(0.0);
    let snr_opt = avg_snr(lb_opt);
    let snr_wide = avg_snr(10.0);
    assert!(
        snr_opt > snr_0 * 1.4 && snr_opt > snr_wide * 1.2,
        "Matched filter LB_opt={lb_opt:.3} Hz failed: snr_0={snr_0:.2}, snr_opt={snr_opt:.2}, snr_wide={snr_wide:.2}"
    );

    // Verify Lorentz-to-Gauss window peaks at t_max = gb_frac * AQ
    let (_, env) = apply_apodization(
        &clean_fid,
        &ApodizationConfig {
            window: WindowType::LorentzToGauss,
            lb_hz: -1.5,
            gb_frac: 0.25,
            ..Default::default()
        },
    );
    let (max_idx, _) = env
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap();
    let expected_idx = (0.25 * (n - 1) as f64).round() as usize;
    assert!(max_idx.abs_diff(expected_idx) <= 1);
}

#[test]
fn test_savitzky_golay_moment_preservation() {
    for order in [2usize, 4usize] {
        let data: Vec<Complex64> = (0..64)
            .map(|i| {
                let x = (i as f64 - 32.0) / 16.0;
                let y = if order == 2 {
                    1.5 * x * x - 2.3 * x + 4.1
                } else {
                    0.8 * x.powi(4) - 1.2 * x.powi(3) + 2.0 * x * x - 0.5 * x + 3.0
                };
                Complex64::new(y, 0.0)
            })
            .collect();
        let sig = Signal1D::new(data, Domain::Frequency, AcquisitionParams::default());
        let sm = savitzky_golay_smooth(&sig, 5, order);
        for i in 6..58 {
            assert!(
                (sm.data[i].re - sig.data[i].re).abs() < 1e-9,
                "SG order {order} failed polynomial preservation at {i}"
            );
        }
    }
}

#[test]
fn test_acme_auto_phase_recovers_zero_and_first_order() {
    // Ethylbenzene has multiplets spanning 0.0..7.28 ppm across both sides of the 5.0 ppm
    // carrier, uniquely constraining both phi0 and phi1 under ACME entropy minimization.
    let fid = generate_synthetic_fid(
        SyntheticPreset::Ethylbenzene,
        1024,
        500.0,
        10.0,
        5.0,
        0.0,
        1,
    );
    let spec = fft_1d(&fid, true);
    let distorted = phase_correct(&spec, 75.0, -90.0, 0.5);

    let neg_ratio = |s: &Signal1D| -> f64 {
        let total: f64 = s.data.iter().map(|c| c.re * c.re).sum();
        let neg: f64 = s
            .data
            .iter()
            .filter(|c| c.re < 0.0)
            .map(|c| c.re * c.re)
            .sum();
        neg / total.max(1e-18)
    };

    let ratio_before = neg_ratio(&distorted);
    let (fixed, p0, p1) = auto_phase_entropy(&distorted, true);
    let ratio_after = neg_ratio(&fixed);

    assert!(
        ratio_before > 0.25,
        "Expected large distorted negative lobes, got {ratio_before}"
    );
    assert!(
        ratio_after < 0.01,
        "ACME failed to clear negative lobes: {ratio_after}"
    );
    assert!((p0 + 75.0).abs() < 3.0, "phi0={p0}");
    assert!((p1 - 90.0).abs() < 5.0, "phi1={p1}");
}

#[test]
fn test_arpls_pentadiagonal_vs_dense_whittaker_exact() {
    use faer::linalg::solvers::Solve;

    // 1. Verify O(N) banded LDL^T Whittaker output matches dense matrix solution identically
    let n_dense = 128;
    let lam = 1e4_f64;
    let y_dense: Vec<f64> = (0..n_dense)
        .map(|i| {
            let x = i as f64 / n_dense as f64;
            let d = (i as f64 - 64.0) / 3.0;
            0.6 * x * x + 0.2 * (TAU * x).sin() + 12.0 / (1.0 + d * d)
        })
        .collect();
    let mut a = faer::Mat::<f64>::zeros(n_dense, n_dense);
    let mut b = faer::Mat::<f64>::zeros(n_dense, 1);
    for i in 0..n_dense {
        a[(i, i)] += 1.0;
        b[(i, 0)] = y_dense[i];
    }
    for r in 0..(n_dense - 2) {
        let stencil = [1.0, -2.0, 1.0];
        for p in 0..3 {
            for q in 0..3 {
                a[(r + p, r + q)] += lam * stencil[p] * stencil[q];
            }
        }
    }
    let z_dense = a.llt(faer::Side::Lower).unwrap().solve(&b);
    let z_arpls_iter1 = arpls_baseline(&y_dense, lam, 1);
    let max_dense_diff = (0..n_dense)
        .map(|i| (z_arpls_iter1[i] - z_dense[(i, 0)]).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_dense_diff < 1e-10,
        "Banded LDL^T Whittaker vs dense Cholesky diff={max_dense_diff}"
    );

    // 2. Verify full arPLS recovers curved baseline with symmetric baseline noise under sharp peaks
    let n = 512;
    let true_bl: Vec<f64> = (0..n)
        .map(|i| {
            let x = i as f64 / n as f64;
            0.8 * x * x - 0.5 * x + 1.0
        })
        .collect();
    let zero_sig = Signal1D::new(
        vec![Complex64::new(0.0, 0.0); n],
        Domain::Frequency,
        AcquisitionParams::default(),
    );
    let noise_sig = add_complex_noise(&zero_sig, 0.02, 77);
    let mut y = true_bl.clone();
    for (i, slot) in y.iter_mut().enumerate() {
        let d1 = (i as f64 - 160.0) / 3.5;
        let d2 = (i as f64 - 330.0) / 4.0;
        *slot += 18.0 / (1.0 + d1 * d1) + 12.0 / (1.0 + d2 * d2) + noise_sig.data[i].re;
    }

    let est = arpls_baseline(&y, 1e5, 30);
    let mut max_bg_err = 0.0_f64;
    let mut sq_err = 0.0_f64;
    let mut count = 0usize;
    for i in 15..(n - 15) {
        if (i as isize - 160).abs() > 55 && (i as isize - 330).abs() > 55 {
            let e = (est[i] - true_bl[i]).abs();
            max_bg_err = max_bg_err.max(e);
            sq_err += e * e;
            count += 1;
        }
    }
    let rms_bg_err = (sq_err / count as f64).sqrt();
    assert!(
        rms_bg_err < 0.05 && max_bg_err < 0.12,
        "arPLS background error rms={rms_bg_err}, max={max_bg_err}"
    );
    assert!((est[160] - true_bl[160]).abs() < 0.15);
    assert!((est[330] - true_bl[330]).abs() < 0.15);
}

#[test]
fn test_swt_perfect_reconstruction_and_mirror_padding() {
    let n = 137; // non-power-of-two prime length
    let sig: Vec<f64> = (0..n)
        .map(|i| {
            let t = i as f64 * 0.08;
            1.4 * t.sin() + 0.6 * (2.3 * t).cos() - 0.2 * (-0.02 * i as f64).exp()
        })
        .collect();
    for fam in [
        WaveletFamily::Haar,
        WaveletFamily::Db2,
        WaveletFamily::Db4,
        WaveletFamily::Db6,
        WaveletFamily::Sym4,
    ] {
        let (a, d) = swt_1d(&sig, fam, 4);
        let rec = iswt_1d(&a, &d, fam);
        let max_err = sig
            .iter()
            .zip(rec.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_err < 1e-11,
            "SWT perfect reconstruction failed for {fam:?} (N={n}): {max_err}"
        );
    }
}

#[test]
fn test_cadzow_rank_recovery_ethanol_exact_rank9() {
    // Noiseless Ethanol FID has exactly 9 damped exponentials -> exact Hankel rank 9
    let clean_fid =
        generate_synthetic_fid(SyntheticPreset::Ethanol, 256, 500.0, 10.0, 5.0, 0.0, 42);
    let rec = cadzow_denoise(
        &clean_fid,
        &CadzowConfig {
            rank: 9,
            iterations: 2,
            pencil_fraction: 0.4,
        },
    );
    let max_err = clean_fid
        .data
        .iter()
        .zip(rec.data.iter())
        .map(|(a, b)| (*a - *b).norm())
        .fold(0.0_f64, f64::max);
    assert!(
        max_err < 1e-5,
        "Rank-9 Cadzow failed exact Ethanol reconstruction: max_err={max_err}"
    );

    // Noisy benchmark verification at N=1024, sigma=0.25
    let ref_fid = generate_synthetic_fid(SyntheticPreset::Ethanol, 1024, 500.0, 10.0, 5.0, 0.0, 42);
    let noisy_fid =
        generate_synthetic_fid(SyntheticPreset::Ethanol, 1024, 500.0, 10.0, 5.0, 0.25, 42);
    let ref_spec = fft_1d(&ref_fid, true).real();
    let cad_fid = cadzow_denoise(
        &noisy_fid,
        &CadzowConfig {
            rank: 16,
            iterations: 2,
            pencil_fraction: 0.4,
        },
    );
    let cad_spec = fft_1d(&cad_fid, true).real();
    let m = compute_metrics(&cad_spec, Some(&ref_spec));
    assert!(
        m.snr_db > 90.0,
        "Expected Cadzow SNR > 90 dB, got {}",
        m.snr_db
    );
    assert!(
        m.ssim.unwrap() > 0.99,
        "Expected Cadzow SSIM > 0.99, got {:?}",
        m.ssim
    );
}

#[test]
fn test_multiscan_sqrt_m_snr_scaling_and_parabolic_peak_subbin() {
    let base = generate_synthetic_fid(SyntheticPreset::Ethanol, 1024, 500.0, 10.0, 5.0, 0.0, 1);
    let sigma = 0.25;
    let scan1 = add_complex_noise(&base, sigma, 99);
    let spec1 = fft_1d(&scan1, true).real();
    let noise_1 = estimate_noise_sigma(&spec1);

    let set16 = generate_noisy_scans(&base, 16, sigma, 500);
    let avg16 = average_scans(&set16).unwrap();
    let spec16 = fft_1d(&avg16, true).real();
    let noise_16 = estimate_noise_sigma(&spec16);

    let ratio = noise_16 / noise_1; // Ideal = 1/sqrt(16) = 0.25
    assert!(
        (ratio - 0.25).abs() < 0.06,
        "Expected 1/sqrt(16)=0.25 scaling, got {ratio:.4}"
    );

    // Parabolic sub-bin vertex accuracy on a fractional peak center at 128.35
    let n = 256;
    let true_center = 128.35_f64;
    let data: Vec<Complex64> = (0..n)
        .map(|i| {
            let d = (i as f64 - true_center) / 3.0;
            Complex64::new(100.0 * (-0.5 * d * d).exp(), 0.0)
        })
        .collect();
    let sig = Signal1D::new(data, Domain::Frequency, AcquisitionParams::default());
    let peaks = pick_peaks(&sig, 5.0, 4, false);
    assert_eq!(peaks.peaks.len(), 1);
    let meta = &sig.meta.axis;
    let est_idx = (meta.index_to_ppm(0, n) - peaks.peaks[0].ppm) / (meta.sw_ppm() / n as f64);
    assert!(
        (est_idx - true_center).abs() < 0.03,
        "Sub-bin peak center {est_idx:.4} vs {true_center}"
    );
}

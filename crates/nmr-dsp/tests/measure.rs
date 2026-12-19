use nmr_core::{AcquisitionParams, Domain, NmrFormat, Signal1D};
use nmr_dsp::{
    SyntheticPreset, fft_1d, generate_synthetic_fid, integrated_area_ppm,
    measure::{
        MeasureOptions, Region, auto_regions, batch_measurements_csv, check_batch_axis,
        measurement_sf_mhz, measurements_csv, quantify,
    },
};
use num_complex::Complex64;

fn region(label: &str, from_ppm: f64, to_ppm: f64) -> Region {
    Region {
        label: label.into(),
        from_ppm,
        to_ppm,
    }
}

fn grid(n: usize, first: f64, step: f64) -> Signal1D {
    let mut meta = AcquisitionParams::default();
    meta.axis.offset_ppm = Some(first);
    meta.axis.carrier_ppm = first - (n / 2) as f64 * step;
    meta.axis.spectral_width_hz = n as f64 * step * meta.axis.spectrometer_freq_mhz;
    Signal1D::new(vec![Complex64::default(); n], Domain::Frequency, meta)
}

#[test]
fn analytic_linear_integrals_cover_fractional_single_bin_and_clipped_windows() {
    for n in [2, 3, 10, 101, 1024] {
        let mut sig = grid(n, 2.1, 0.0123);
        let x = sig.x_axis_ppm();
        for (z, p) in sig.data.iter_mut().zip(&x) {
            *z = Complex64::new(4.0 + 2.0 * p, 42.0);
        }
        let primitive = |x: f64| 4.0 * x + x * x;
        for (a, b) in [
            (2.09, 2.091),
            (-20.0, 4.0),
            (x[0], x[n - 1]),
            (x[n / 2], x[0]),
            (1.234, 0.999),
            (20.0, 42.0),
        ] {
            let hi = b.max(a).min(x[0]);
            let lo = b.min(a).max(x[n - 1]);
            let expected = if lo < hi {
                primitive(hi) - primitive(lo)
            } else {
                0.0
            };
            for (start, end) in [(a, b), (b, a)] {
                let got = integrated_area_ppm(&sig, start, end).unwrap();
                assert!(
                    (got - expected).abs() < 1e-10,
                    "{n}: {start}–{end}: {got} vs {expected}"
                );
                if lo < hi {
                    let opts = MeasureOptions {
                        local_baseline: true,
                        ..Default::default()
                    };
                    let row = &quantify(&sig, &[region("A", start, end)], &opts).unwrap()[0];
                    assert!(row.area.abs() < 1e-10);
                    assert_eq!(row.from_ppm, hi);
                    assert_eq!(row.to_ppm, lo);
                }
            }
        }
    }
}

#[test]
fn normalized_signed_areas_above_sloping_baseline_and_csv_escaping() {
    let mut sig = grid(101, 10.0, 0.1);
    for (i, z) in sig.data.iter_mut().enumerate() {
        z.re = -1.0 + i as f64 * 0.02;
    }
    sig.data[10].re += 3.0;
    sig.data[50].re += 2.0;
    sig.data[90].re -= 1.0;
    let opts = MeasureOptions {
        local_baseline: true,
        reference: Some((1, 3.0)),
        ..Default::default()
    };
    let regions = [
        region("CH2, \"β\"", 4.23, 5.45),
        region("CH3", 9.42, 8.45),
        region("=test", 1.5, 0.6),
    ];
    let rows = quantify(&sig, &regions, &opts).unwrap();
    for (row, target) in rows.iter().zip([2.0, 3.0, -1.0]) {
        assert!((row.area - 0.1 * target).abs() < 1e-12);
        assert!((row.relative.unwrap() - target).abs() < 1e-12);
        assert_eq!(row.is_reference, row.label == "CH3");
        assert!(row.local_baseline);
    }
    assert_eq!(rows[0].suggestion, "s");
    assert!(rows[2].lines_ppm.is_empty());
    let csv = measurements_csv(&rows);
    assert!(csv.contains("\"CH2, \"\"β\"\"\""));
    assert!(csv.contains("\"'=test\""));
}

#[test]
fn automatic_windows_merge_nearby_lines_and_do_not_invent_csv_frequency() {
    let mut sig = grid(2000, 2.0, 0.001);
    sig.meta.format = NmrFormat::Csv;
    for (idx, h) in [
        (100, 1.0),
        (114, 3.0),
        (128, 3.0),
        (142, 1.0),
        (1100, 1.0),
        (1114, 1.0),
    ] {
        sig.data[idx].re = h;
    }
    let regions = auto_regions(&sig, 6.0, 0.025).unwrap();
    assert_eq!(regions.len(), 2);
    assert_eq!(regions[0].label, "R1");
    assert!(regions[0].to_ppm > regions[1].from_ppm);
    let rows = quantify(&sig, &regions, &MeasureOptions::default()).unwrap();
    assert_eq!(
        (rows[0].suggestion.as_str(), rows[1].suggestion.as_str()),
        ("q", "d")
    );
    assert_eq!(rows[0].spacing_hz, None);
    assert_eq!(rows[0].sf_mhz, None);
    let opts = MeasureOptions {
        sf_mhz: Some(400.0),
        ..Default::default()
    };
    let rows = quantify(&sig, &regions, &opts).unwrap();
    assert!((rows[0].spacing_hz.unwrap() - 5.6).abs() < 1e-10);
    sig.set_observe_frequency(500.0).unwrap();
    let rows = quantify(&sig, &regions, &MeasureOptions::default()).unwrap();
    assert!((rows[1].spacing_hz.unwrap() - 7.0).abs() < 1e-10);
}

#[test]
fn irregular_or_unresolved_patterns_do_not_get_spacing_assignments() {
    let mut sig = grid(1200, 2.0, 0.001);
    for (idx, h) in [
        (100, 1.0),
        (114, 2.0),
        (145, 1.0),
        (500, 1.0),
        (514, 3.0),
        (800, 1.0),
        (802, 1.0),
    ] {
        sig.data[idx].re = h;
    }
    let regions = auto_regions(&sig, 6.0, 0.025).unwrap();
    let rows = quantify(&sig, &regions, &MeasureOptions::default()).unwrap();
    assert_eq!(rows.len(), 3);
    assert!(
        rows.iter()
            .all(|row| row.suggestion == "m" && row.spacing_hz.is_none())
    );
}

#[test]
fn reject_bad_limits_references_and_samples() {
    let mut sig = grid(50, 1.0, 0.1);
    let opts = MeasureOptions::default();
    let r = region("A", -1.0, 0.8);
    for limits in [
        region(" ", -1.0, 0.9),
        region("x", f64::NAN, 0.0),
        region("x", 0.0, 0.0),
        region("x", 4.0, 5.0),
    ] {
        assert!(quantify(&sig, &[limits], &opts).is_err());
    }
    assert!(quantify(&sig, &[r.clone(), r.clone()], &opts).is_err());
    let regions = &[r];
    for reference in [(1, 3.0), (0, f64::NAN), (0, 0.0), (0, 3.0)] {
        assert!(
            quantify(
                &sig,
                regions,
                &MeasureOptions {
                    reference: Some(reference),
                    ..opts
                }
            )
            .is_err()
        );
    }
    assert!(auto_regions(&sig, 6.0, 0.04).unwrap().is_empty());
    assert!(auto_regions(&sig, 0.0, 0.04).is_err());
    assert!(auto_regions(&sig, 6.0, f64::INFINITY).is_err());
    sig.domain = Domain::Time;
    assert!(quantify(&sig, regions, &opts).is_err());
    assert!(auto_regions(&sig, 6.0, 0.04).is_err());
    sig.domain = Domain::Frequency;
    sig.data[40].re = f64::NAN;
    assert!(quantify(&sig, regions, &opts).is_err());
}

#[test]
fn exact_500_mhz_fallback_needs_evidence() {
    let mut sig = grid(101, 1.0, 0.01);
    assert_eq!(measurement_sf_mhz(&sig), Some(500.0));
    sig.meta.format = NmrFormat::Bruker;
    assert_eq!(measurement_sf_mhz(&sig), None);
    sig.meta.vendor_params.insert("BF1".into(), "500.0".into());
    assert_eq!(measurement_sf_mhz(&sig), Some(500.0));
    sig.meta.format = NmrFormat::NmrPipe;
    assert_eq!(measurement_sf_mhz(&sig), None);
    sig.set_observe_frequency(500.0).unwrap();
    assert_eq!(measurement_sf_mhz(&sig), Some(500.0));
}

#[test]
fn resolved_synthetic_ethanol_returns_triplet_quartet_and_three_to_two_areas() {
    let fid = generate_synthetic_fid(SyntheticPreset::Ethanol, 32768, 500.0, 10.0, 4.5, 0.0, 42);
    let sig = fft_1d(&fid, true);
    let opts = MeasureOptions {
        reference: Some((0, 3.0)),
        ..Default::default()
    };
    let rows = quantify(
        &sig,
        &[region("CH3", 1.08, 1.28), region("CH2", 3.55, 3.75)],
        &opts,
    )
    .unwrap();
    assert_eq!(rows[0].suggestion, "t", "{:?}", rows[0]);
    assert_eq!(rows[1].suggestion, "q", "{:?}", rows[1]);
    for row in &rows {
        assert!((row.spacing_hz.unwrap() - 7.0).abs() < 0.05);
    }
    assert!((rows[1].relative.unwrap() - 2.0).abs() < 0.02);
}

#[test]
fn small_ripples_on_a_high_baseline_do_not_create_phantom_lines() {
    let mut sig = grid(1001, 5.0, 0.001);
    for (i, sample) in sig.data.iter_mut().enumerate() {
        sample.re = 8.0 + if i % 2 == 0 { 0.01 } else { -0.01 };
    }
    sig.data[500].re += 2.0;
    let regions = auto_regions(&sig, 6.0, 0.04).unwrap();
    assert_eq!(regions.len(), 1);
    let rows = quantify(&sig, &regions, &MeasureOptions::default()).unwrap();
    assert_eq!(rows[0].lines_ppm.len(), 1);
    assert!((rows[0].lines_ppm[0] - 4.5).abs() < 1e-10);
}

#[test]
fn auto_rejects_windows_too_narrow_to_resolve_a_slow_background() {
    let mut sig = grid(1001, 5.0, 0.001);
    for (i, sample) in sig.data.iter_mut().enumerate() {
        sample.re = 1.0 - ((i as f64 - 500.0) / 500.0).powi(2);
    }
    assert!(auto_regions(&sig, 6.0, 0.02).unwrap().is_empty());
    assert_eq!(auto_regions(&sig, 6.0, 0.4).unwrap().len(), 1);
}

#[test]
fn check_batch_axis_validates_domain_nucleus_normalization_and_ppm_coverage() {
    let mut primary = grid(101, 10.0, 0.1); // 10.0 .. 0.0 ppm
    primary.meta.axis.nucleus = " ^1H ".into();
    let mut compat = grid(201, 10.0, 0.05); // 10.0 .. 0.0 ppm
    compat.meta.axis.nucleus = "<1h>".into();
    let regions = [region("A", 8.0, 7.0), region("B", 2.0, 1.0)];

    let mut nucleus = None;
    assert!(check_batch_axis(&primary, &regions, &mut nucleus).is_ok());
    assert_eq!(nucleus.as_deref(), Some("1H"));
    assert!(check_batch_axis(&compat, &regions, &mut nucleus).is_ok());

    // Mismatched nucleus
    let mut carbon = compat.clone();
    carbon.meta.axis.nucleus = "13C".into();
    let err = check_batch_axis(&carbon, &regions, &mut nucleus).unwrap_err();
    assert!(err.contains("Incompatible nucleus 13C"), "{err}");

    // Missing nucleus
    let mut missing = compat.clone();
    missing.meta.axis.nucleus = "  ".into();
    let err = check_batch_axis(&missing, &regions, &mut None).unwrap_err();
    assert!(err.contains("Missing nucleus"), "{err}");

    // Time domain rejected
    let mut fid = compat.clone();
    fid.domain = Domain::Time;
    let err = check_batch_axis(&fid, &regions, &mut nucleus).unwrap_err();
    assert!(err.contains("frequency-domain"), "{err}");

    // Uncovered ppm region rejected
    let narrow = grid(51, 5.0, 0.1); // 5.0 .. 0.0 ppm (does not cover A: 8..7)
    let err = check_batch_axis(&narrow, &regions, &mut nucleus).unwrap_err();
    assert!(err.contains("does not fully cover region A"), "{err}");
}

#[test]
fn batch_measurements_csv_matches_single_and_multi_source_layouts() {
    let mut sig = grid(101, 10.0, 0.1);
    sig.data[20].re = 4.0;
    sig.data[80].re = 2.0;
    let regions = [region("A", 8.5, 7.5), region("B", 2.5, 1.5)];
    let opts = MeasureOptions {
        reference: Some((0, 2.0)),
        ..Default::default()
    };
    let rows_a = quantify(&sig, &regions, &opts).unwrap();
    let rows_b = quantify(&sig, &regions, &opts).unwrap();

    // Single source matches measurements_csv directly (no source column).
    let single = batch_measurements_csv(&[("raw", &rows_a)]);
    assert_eq!(single, measurements_csv(&rows_a));
    assert!(single.starts_with("label,from_ppm,"));

    // Multiple sources prepend source column with escaping & formula guard.
    let multi = batch_measurements_csv(&[("raw, \"1\"", &rows_a), ("=denoised", &rows_b)]);
    let lines: Vec<&str> = multi.lines().collect();
    assert_eq!(lines.len(), 5);
    assert!(lines[0].starts_with("source,label,from_ppm,"));
    assert!(lines[1].starts_with("\"raw, \"\"1\"\"\",\"A\","));
    assert!(lines[3].starts_with("\"'=denoised\",\"A\","));
}

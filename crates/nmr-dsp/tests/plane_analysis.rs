use nmr_core::{AcquisitionParams, AxisMeta, Domain, Signal2D};
use nmr_dsp::{
    fft_2d, generate_synthetic_2d_cosy,
    plane::{
        Axis, PlaneConfig, Polarity, Projection, comparable_axes, pick_peaks_2d, projection, slice,
    },
};
use num_complex::Complex64;

fn plane() -> Signal2D {
    // Deliberately rectangular, with odd, carrier-based F1 and explicit F2 offset.
    // ppm(F1) = [7, 6, 5, 4, 3]; ppm(F2) = [9, 8, 7, 6, 5, 4, 3, 2].
    let axis = AxisMeta {
        spectral_width_hz: 4000.,
        offset_ppm: Some(9.),
        ..AxisMeta::default()
    };
    let meta = AcquisitionParams {
        indirect_axis: Some(AxisMeta {
            spectral_width_hz: 2500.,
            ..AxisMeta::default()
        }),
        axis,
        ..AcquisitionParams::default()
    };
    let mut data = vec![Complex64::default(); 40];
    data[2].re = 1000.; // diagonal (7, 7)
    data[2 * 8 + 1].re = -8.;
    data[2 * 8 + 2].re = 6.;
    data[2 * 8 + 6].im = 10.;
    data[4 * 8 + 7].re = 6.;
    Signal2D::new(5, 8, data, Domain::Frequency, Domain::Frequency, meta)
}

#[test]
fn calibrated_extrema_are_ranked_after_masking_and_separated_by_polarity() {
    let plane = plane();
    let mut cfg = PlaneConfig {
        exclude_diagonal_ppm: 0.1,
        ..Default::default()
    };
    let report = pick_peaks_2d(&plane, &cfg).unwrap();
    assert_eq!(report.noise_sigma, 0.);
    assert_eq!(report.threshold, 0.3);
    assert_eq!(report.total_candidates, 3);
    assert_eq!(report.peaks[0].intensity, 10.);
    assert_eq!((report.peaks[0].f1_ppm, report.peaks[0].f2_ppm), (5., 3.));
    assert_eq!(report.peaks[0].snr, None);
    assert!(report.to_csv().contains("\n2,6,5,3,10,\n"));
    cfg.polarity = Polarity::Both;
    let report = pick_peaks_2d(&plane, &cfg).unwrap();
    assert_eq!(
        report.peaks.iter().map(|p| p.intensity).collect::<Vec<_>>(),
        [-8., 6., 6.]
    );
    assert_eq!(report.peaks[1].row, 2);
    cfg.polarity = Polarity::Positive;
    cfg.max_peaks = 1;
    let report = pick_peaks_2d(&plane, &cfg).unwrap();
    assert_eq!(report.total_candidates, 2);
    assert_eq!(report.peaks.len(), 1);
    assert_eq!(report.peaks[0].col, 2);
    cfg.polarity = Polarity::Negative;
    assert_eq!(pick_peaks_2d(&plane, &cfg).unwrap().peaks[0].intensity, -8.);
}

#[test]
fn complex_slices_and_projections_keep_the_output_axis() {
    let mut plane = plane();
    let f1 = plane.meta.indirect_axis.as_mut().unwrap();
    f1.nucleus = "13C".into();
    f1.spectrometer_freq_mhz = 125.;
    f1.spectral_width_hz = 625.;
    assert!(!comparable_axes(&plane));
    let row = slice(&plane, Axis::F2, 4.7).unwrap();
    assert_eq!(&row.data, plane.row(2));
    assert_eq!(row.meta.axis.nucleus, "1H");
    assert_eq!(row.x_axis_ppm()[0], 9.);
    let col = slice(&plane, Axis::F1, 3.).unwrap();
    assert_eq!(col.imag(), [0., 0., 10., 0., 0.]);
    assert_eq!(col.meta.axis.nucleus, "13C");
    assert!(col.meta.indirect_axis.is_none());
    assert_eq!(col.x_axis_ppm(), [7., 6., 5., 4., 3.]);
    let proj = |axis, mode| projection(&plane, axis, mode).unwrap();
    assert_eq!(
        proj(Axis::F1, Projection::MaxAbs).real(),
        [1000., 0., -8., 0., 6.]
    );
    assert_eq!(
        proj(Axis::F1, Projection::Sum).data[2],
        Complex64::new(-2., 10.)
    );
    assert_eq!(
        proj(Axis::F2, Projection::MaxMagnitude).real(),
        [0., 8., 1000., 0., 0., 0., 10., 6.]
    );
    assert!(pick_peaks_2d(&plane, &PlaneConfig::default()).is_ok());
    assert!(
        pick_peaks_2d(
            &plane,
            &PlaneConfig {
                exclude_diagonal_ppm: 0.1,
                ..Default::default()
            }
        )
        .is_err()
    );
}

#[test]
fn wrong_domains_bad_calibration_and_invalid_requests_fail_cleanly() {
    let mut p = plane();
    for v in [2.49, 7.51, f64::NAN, f64::INFINITY] {
        assert!(slice(&p, Axis::F2, v).is_err());
    }
    assert!(slice(&p, Axis::F2, 2.5).is_ok());
    for cfg in [
        PlaneConfig {
            max_peaks: 0,
            ..Default::default()
        },
        PlaneConfig {
            min_snr: f64::NAN,
            ..Default::default()
        },
        PlaneConfig {
            min_percent: 101.,
            ..Default::default()
        },
        PlaneConfig {
            exclude_diagonal_ppm: -1.,
            ..Default::default()
        },
    ] {
        assert!(pick_peaks_2d(&p, &cfg).is_err());
    }
    let invalid = |p: &Signal2D| {
        assert!(pick_peaks_2d(p, &PlaneConfig::default()).is_err());
        assert!(slice(p, Axis::F1, 6.).is_err());
        assert!(projection(p, Axis::F2, Projection::Sum).is_err());
    };
    p.f1_domain = Domain::Time;
    invalid(&p);
    p.f1_domain = Domain::Frequency;
    p.data[3].re = f64::NAN;
    invalid(&p);
    p.data[3].re = 0.;
    p.meta.axis.spectrometer_freq_mhz = 0.;
    invalid(&p);
    p.meta.axis.spectrometer_freq_mhz = 125.;
    assert!(!comparable_axes(&p));
    p.meta.indirect_axis = None;
    invalid(&p);
    p = plane();
    p.rows = usize::MAX;
    invalid(&p);
}

#[test]
fn row_boundaries_are_excluded_from_noise_and_plateaus_do_not_fill_the_table() {
    let mut p = plane();
    p.data.fill(Complex64::new(4., 0.));
    assert!(
        pick_peaks_2d(&p, &PlaneConfig::default())
            .unwrap()
            .peaks
            .is_empty()
    );
    for (i, line) in p.data.as_chunks_mut::<8>().0.iter_mut().enumerate() {
        for (j, z) in line.iter_mut().enumerate() {
            z.re = 1000. * i as f64 + [1., 2., 3., 4., 5., 7., 9., 11.][j];
        }
    }
    let report = pick_peaks_2d(&p, &PlaneConfig::default()).unwrap();
    let expected = 1. / (0.67448975 * std::f64::consts::SQRT_2);
    assert!((report.noise_sigma - expected).abs() < 1e-12);
    assert_eq!(report.peaks[0].snr, Some(4011. / expected));
}

#[test]
fn seeded_cosy_recovers_the_two_off_diagonal_coordinates() {
    let p = fft_2d(&generate_synthetic_2d_cosy(256, 512, 0.02, 77), true);
    let cfg = PlaneConfig {
        max_peaks: 2,
        exclude_diagonal_ppm: 0.15,
        ..Default::default()
    };
    let report = pick_peaks_2d(&p, &cfg).unwrap();
    assert_eq!(report, pick_peaks_2d(&p, &cfg).unwrap());
    for (f1, f2) in [(1.18, 3.65), (3.65, 1.18)] {
        assert!(
            report
                .peaks
                .iter()
                .any(|p| (p.f1_ppm - f1).abs() < 5. / 256. && (p.f2_ppm - f2).abs() < 5. / 512.)
        );
    }
}

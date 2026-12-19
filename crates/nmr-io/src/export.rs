use crate::error::{NmrIoError, Result};
use nmr_core::{AcquisitionParams, AxisMeta, Domain, NmrFormat, PeakList, Signal1D};
use num_complex::Complex64;
use std::fmt::Write;

/// Export a 1D NMR signal (with optional baseline column) to CSV.
pub fn export_csv(sig: &Signal1D) -> String {
    let mut out = String::new();
    let x_name = match sig.domain {
        Domain::Frequency => "ppm",
        Domain::Time => "time_s",
    };
    let has_baseline = sig.baseline.as_ref().is_some_and(|b| b.len() == sig.len());
    if has_baseline {
        let _ = writeln!(out, "{x_name},real,imag,magnitude,baseline");
    } else {
        let _ = writeln!(out, "{x_name},real,imag,magnitude");
    }

    let x_vals = match sig.domain {
        Domain::Frequency => sig.x_axis_ppm(),
        Domain::Time => sig.x_axis_time_s(),
    };

    for (i, c) in sig.data.iter().enumerate() {
        let x = x_vals.get(i).copied().unwrap_or(i as f64);
        if let Some(bl) = sig.baseline.as_ref().filter(|b| b.len() == sig.len()) {
            let _ = writeln!(out, "{x},{},{},{},{}", c.re, c.im, c.norm(), bl[i]);
        } else {
            let _ = writeln!(out, "{x},{},{},{}", c.re, c.im, c.norm());
        }
    }
    out
}

const AXIS_PREFIX: &str = "# NMR-READ axis ";

/// Keep the plain CSV schema available for spreadsheets. This variant adds
/// a single comment with the physical axis only (no filenames/vendor data).
pub fn export_axis_csv(sig: &Signal1D) -> String {
    let axis = &sig.meta.axis;
    let sf_known = sig.known_sf_mhz().is_some();
    let tag = serde_json::json!({"axis": axis, "sf_known": sf_known, "domain": sig.domain});
    format!("{AXIS_PREFIX}{tag}\n{}", export_csv(sig))
}

#[derive(serde::Deserialize)]
struct AxisHeader {
    axis: AxisMeta,
    sf_known: bool,
    domain: Domain,
}

/// Export detected peaks to CSV.
pub fn export_peaks_csv(peaks: &PeakList) -> String {
    let mut out = String::from("index,ppm,hz,intensity,fwhm_hz,snr\n");
    for p in &peaks.peaks {
        let fwhm = p.fwhm_hz.map(|v| format!("{v:.4}")).unwrap_or_default();
        let _ = writeln!(
            out,
            "{},{:.6},{:.4},{:.6},{},{:.2}",
            p.index, p.ppm, p.hz, p.intensity, fwhm, p.snr
        );
    }
    out
}

/// Load a CSV/TSV spectrum or FID file (`x, real [, imag]`).
#[expect(
    clippy::too_many_lines,
    reason = "Legacy CSV/TSV parser; remove once header and row parsing are split"
)]
pub fn load_csv_str(filename: &str, text: &str) -> Result<Signal1D> {
    let malformed = |detail: String| NmrIoError::Malformed {
        format: "CSV/TSV",
        detail,
    };
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    let mut baseline = Vec::new();
    let mut declared_domain = None;
    let mut header: Option<AxisHeader> = None;
    let mut imag_column = Some(2);
    let mut baseline_column = None;
    let mut first_row = true;
    for (line_index, line) in text.lines().enumerate() {
        let trimmed = line.trim().trim_start_matches('\u{feff}');
        if let Some(tag) = trimmed.strip_prefix(AXIS_PREFIX) {
            if !first_row || header.is_some() {
                return Err(malformed(
                    "Expected a single axis comment before the CSV header".into(),
                ));
            }
            header = Some(
                serde_json::from_str(tag)
                    .map_err(|e| malformed(format!("Invalid axis comment: {e}")))?,
            );
            continue;
        }
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let cols: Vec<_> = trimmed.split([',', '\t', ';']).map(str::trim).collect();
        if first_row {
            first_row = false;
            if cols[0].parse::<f64>().is_err() && cols.len() >= 2 && cols[1].parse::<f64>().is_err()
            {
                declared_domain = match cols[0].to_ascii_lowercase().as_str() {
                    "ppm" => Some(Domain::Frequency),
                    "time_s" => Some(Domain::Time),
                    _ => None,
                };
                baseline_column = cols.iter().position(|s| s.eq_ignore_ascii_case("baseline"));
                if cols.iter().any(|s| {
                    s.eq_ignore_ascii_case("magnitude") || s.eq_ignore_ascii_case("baseline")
                }) {
                    imag_column = cols.iter().position(|s| s.eq_ignore_ascii_case("imag"));
                }
                continue;
            }
        }
        let number = |column: usize| -> Result<f64> {
            cols.get(column)
                .and_then(|v| v.parse::<f64>().ok())
                .filter(|v| v.is_finite())
                .ok_or_else(|| {
                    malformed(format!(
                        "Invalid or missing number on line {}, column {}",
                        line_index + 1,
                        column + 1
                    ))
                })
        };
        xs.push(number(0)?);
        let re = number(1)?;
        let im = match imag_column {
            Some(col) if cols.get(col).is_some_and(|v| !v.is_empty()) => number(col)?,
            _ => 0.0,
        };
        ys.push(Complex64::new(re, im));
        if let Some(col) = baseline_column {
            baseline.push(number(col)?);
        }
    }
    if ys.is_empty() {
        return Err(malformed("No numeric rows".into()));
    }
    let last = xs[xs.len() - 1];
    let domain = declared_domain.unwrap_or(if xs[0] > last {
        Domain::Frequency
    } else {
        Domain::Time
    });
    if domain == Domain::Frequency && xs[0] < last {
        xs.reverse();
        ys.reverse();
        baseline.reverse();
    }
    let first = xs[0];
    let last = xs[xs.len() - 1];
    let step = (last - first) / xs.len().saturating_sub(1).max(1) as f64;
    if xs.len() > 1 {
        let tolerance = step.abs() * 1e-4 + f64::EPSILON * first.abs().max(last.abs()) * 8.0;
        if (domain == Domain::Time && step <= 0.0)
            || (domain == Domain::Frequency && step >= 0.0)
            || xs
                .windows(2)
                .any(|pair| ((pair[1] - pair[0]) - step).abs() > tolerance)
        {
            return Err(malformed(
                "Expected uniformly spaced sample coordinates".into(),
            ));
        }
    }
    if domain == Domain::Time && first != 0.0 {
        return Err(malformed("The time axis must start at zero seconds".into()));
    }
    let sf = 500.0;
    let axis = if domain == Domain::Frequency {
        let sw_ppm = if xs.len() > 1 {
            step.abs() * xs.len() as f64
        } else {
            AxisMeta::default().sw_ppm()
        };
        AxisMeta {
            nucleus: "1H".into(),
            spectrometer_freq_mhz: sf,
            spectral_width_hz: sw_ppm * sf,
            offset_ppm: Some(first),
            carrier_ppm: first - (xs.len() / 2) as f64 * step.abs(),
        }
    } else {
        let dt = if xs.len() > 1 {
            step
        } else {
            AxisMeta::default().dwell_time_s()
        };
        AxisMeta {
            nucleus: "1H".into(),
            spectrometer_freq_mhz: sf,
            spectral_width_hz: 1.0 / dt,
            offset_ppm: None,
            carrier_ppm: 5.0,
        }
    };

    let mut meta = AcquisitionParams {
        title: filename.to_string(),
        format: NmrFormat::Csv,
        axis,
        ..Default::default()
    };
    if let Some(h) = header {
        let a = h.axis;
        if h.domain != domain
            || a.spectrometer_freq_mhz <= 0.0
            || a.spectral_width_hz <= 0.0
            || !a.sw_ppm().is_finite()
            || !a.dwell_time_s().is_finite()
        {
            return Err(malformed("Invalid axis or mismatched domain".into()));
        }
        for (i, x) in xs.iter().enumerate() {
            let expected = match domain {
                Domain::Frequency => a.index_to_ppm(i, xs.len()),
                Domain::Time => a.index_to_time_s(i),
            };
            let tolerance = step.abs() * 1e-5 + x.abs().max(1.0) * 1e-12;
            if !expected.is_finite() || (expected - x).abs() > tolerance {
                return Err(malformed(format!(
                    "Axis metadata disagrees with sample {}",
                    i + 1
                )));
            }
        }
        if h.sf_known {
            meta.vendor_params.insert(
                "NMR_READ_SF_MHZ".into(),
                a.spectrometer_freq_mhz.to_string(),
            );
        }
        meta.axis = a;
    }
    let mut signal = Signal1D::new(ys, domain, meta);
    signal.baseline = baseline_column.map(|_| baseline);
    Ok(signal)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ascending_named_ppm_reorders_complex_samples_and_baseline_together() {
        let csv = "ppm,real,imag,magnitude,baseline\n1,10,-2,0,4\n2,20,3,0,5\n3,30,7,0,6";
        let sig = load_csv_str("s.csv", csv).unwrap();
        assert_eq!(sig.domain, Domain::Frequency);
        assert_eq!(sig.x_axis_ppm(), vec![3.0, 2.0, 1.0]);
        assert_eq!(sig.imag(), vec![7.0, 3.0, -2.0]);
        assert_eq!(sig.baseline.as_deref(), Some(&[6.0, 5.0, 4.0][..]));
        let again = load_csv_str("again.csv", &export_csv(&sig)).unwrap();
        assert_eq!(again.data, sig.data);
        assert_eq!(again.baseline, sig.baseline);
    }

    #[test]
    fn axis_comments_round_trip_but_never_override_inconsistent_samples() {
        for csv in ["ppm,real\n3,1\n2,2\n1,3", "time_s,real\n0,1\n0.2,2\n0.4,3"] {
            let mut sig = load_csv_str("test", csv).unwrap();
            let plain = load_csv_str("again", &export_axis_csv(&sig)).unwrap();
            assert!(!plain.meta.vendor_params.contains_key("NMR_READ_SF_MHZ"));
            sig.set_observe_frequency(100.6).unwrap();
            sig.meta.axis.nucleus = "13C".into();
            let text = export_axis_csv(&sig);
            let s = load_csv_str("again", &text).unwrap();
            assert_eq!(s.meta.axis.nucleus, "13C");
            assert_eq!(s.meta.axis.spectrometer_freq_mhz, 100.6);
            assert_eq!(s.meta.axis.carrier_ppm, sig.meta.axis.carrier_ppm);
            assert_eq!(s.data, sig.data);
            assert_eq!(s.meta.vendor_params["NMR_READ_SF_MHZ"], "100.6");
            let bad = text.replacen("\n", "\n# NMR-READ axis {}\n", 1);
            assert!(load_csv_str("bad", &bad).is_err());
        }
        let s = load_csv_str("s", "ppm,real\n3,1\n2,2").unwrap();
        assert!(
            load_csv_str(
                "different",
                &export_axis_csv(&s).replace("3,1,0,1", "4,1,0,1")
            )
            .is_err()
        );
    }

    #[test]
    fn refuses_missing_or_irregular_samples() {
        for csv in ["ppm,real\n1,3\n2,\n3,4", "time_s,real\n0,0\n0.1,1\n0.25,2"] {
            assert!(load_csv_str("bad.csv", csv).is_err());
        }
    }
}

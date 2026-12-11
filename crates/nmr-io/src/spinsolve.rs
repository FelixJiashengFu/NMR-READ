use crate::binread::{BinReader, Endian};
use crate::error::{NmrIoError, Result};
use crate::jcamp;
use crate::virtual_fs::{LoadedDataset, VirtualTree};
use nmr_core::{AcquisitionParams, Domain, NmrFormat, Signal1D};
use num_complex::Complex64;
use std::collections::BTreeMap;

/// Parse Magritek Spinsolve `acqu.par` / `proc.par` key-value text file.
pub fn parse_spinsolve_par(bytes: &[u8]) -> BTreeMap<String, String> {
    let text = String::from_utf8_lossy(bytes);
    let mut map = BTreeMap::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if let Some((k, v)) = trimmed.split_once('=') {
            let key = k.trim().to_string();
            let val = v.trim().trim_matches('"').to_string();
            map.insert(key, val);
        }
    }
    map
}

/// Load a Magritek Spinsolve experiment directory (`acqu.par` + `nmr_fid.dx` / `data.1d` / `spectrum.1d`).
pub fn load_spinsolve_tree(tree: &VirtualTree) -> Result<LoadedDataset> {
    let acqu = tree
        .get("acqu.par")
        .map(parse_spinsolve_par)
        .unwrap_or_default();

    if let Some(dx_bytes) = tree.get("nmr_fid.dx") {
        let text = String::from_utf8_lossy(dx_bytes);
        let mut sig = jcamp::load_jcamp_str("nmr_fid.dx", &text)?;
        apply_spinsolve_acqu(&mut sig.meta, &acqu);
        return Ok(LoadedDataset::D1(sig));
    }

    let (bin_name, bin_bytes, domain) = if let Some(b) = tree.get("data.1d") {
        ("data.1d", b, Domain::Time)
    } else if let Some(b) = tree.get("fid.1d") {
        ("fid.1d", b, Domain::Time)
    } else if let Some(b) = tree.get("spectrum.1d") {
        ("spectrum.1d", b, Domain::Frequency)
    } else if let Some(b) = tree.get("spectrum_processed.1d") {
        ("spectrum_processed.1d", b, Domain::Frequency)
    } else {
        return Err(NmrIoError::MissingFile(
            "nmr_fid.dx, data.1d, fid.1d, or spectrum.1d".into(),
        ));
    };

    if bin_bytes.len() < 32 {
        return Err(NmrIoError::Malformed {
            format: "Spinsolve .1d",
            detail: format!("{bin_name} shorter than 32-byte header"),
        });
    }

    // 32-byte little-endian header: 8 * u32 (owner, format, version, dataType, xDim, yDim, zDim, qDim)
    let mut r = BinReader::new(bin_bytes, Endian::Little, "Spinsolve .1d");
    r.skip(16)?;
    let n_pts = r.read_u32()? as usize;
    let y = r.read_u32()?;
    let z = r.read_u32()?;
    let q = r.read_u32()?;
    let payload_bytes = bin_bytes.len() - r.pos();
    if n_pts == 0
        || [y, z, q].into_iter().any(|n| n > 1)
        || n_pts.checked_mul(12) != Some(payload_bytes)
    {
        return Err(NmrIoError::Malformed {
            format: "Spinsolve .1d",
            detail: format!(
                "Expected {n_pts} x-axis values and {n_pts} complex samples in {bin_name}, got {payload_bytes} bytes (Y/Z/Q: {y}/{z}/{q})"
            ),
        });
    }
    let mut x = Vec::with_capacity(n_pts);
    for _ in 0..n_pts {
        x.push(r.read_f32()? as f64);
    }
    let mut data = Vec::with_capacity(n_pts);
    for _ in 0..n_pts {
        data.push(Complex64::new(r.read_f32()? as f64, r.read_f32()? as f64));
    }

    let mut meta = AcquisitionParams {
        title: tree.root_name.clone(),
        format: NmrFormat::Spinsolve,
        ..Default::default()
    };
    apply_spinsolve_acqu(&mut meta, &acqu);

    if domain == Domain::Frequency {
        let first = x[0];
        let last = x[n_pts - 1];
        if !first.is_finite() || !last.is_finite() {
            return Err(NmrIoError::Malformed {
                format: "Spinsolve .1d",
                detail: "Non-finite ppm coordinate".into(),
            });
        }
        if n_pts > 1 {
            let step = (last - first) / (n_pts - 1) as f64;
            // Axis values are float32. Allow roundoff across the stored ppm range.
            let tolerance = 8.0 * f32::EPSILON as f64 * first.abs().max(last.abs()).max(1.0);
            if !step.is_finite()
                || step == 0.0
                || x.iter().enumerate().any(|(i, v)| {
                    !v.is_finite() || (v - (first + i as f64 * step)).abs() > tolerance
                })
            {
                return Err(NmrIoError::Malformed {
                    format: "Spinsolve .1d",
                    detail: "Spectrum requires a finite, uniformly spaced ppm axis".into(),
                });
            }
            if step > 0.0 {
                data.reverse();
            }
            // The header stores bin centers; NMR-READ bins are spaced at SW / N.
            meta.axis.spectral_width_hz =
                step.abs() * n_pts as f64 * meta.axis.spectrometer_freq_mhz;
        }
        meta.axis.offset_ppm = Some(first.max(last));
    }

    Ok(LoadedDataset::D1(Signal1D::new(data, domain, meta)))
}

fn apply_spinsolve_acqu(meta: &mut AcquisitionParams, acqu: &BTreeMap<String, String>) {
    if acqu.is_empty() {
        return;
    }
    meta.format = NmrFormat::Spinsolve;
    if let Some(bw_khz) = acqu.get("bandwidth").and_then(|s| s.parse::<f64>().ok()) {
        meta.axis.spectral_width_hz = bw_khz * 1000.0;
    }
    if let Some(sf) = acqu.get("b1Freq").and_then(|s| s.parse::<f64>().ok()) {
        meta.axis.spectrometer_freq_mhz = sf;
    }
    if let Some(low_hz) = acqu
        .get("lowestFrequency")
        .and_then(|s| s.parse::<f64>().ok())
    {
        let car_hz = low_hz + 0.5 * meta.axis.spectral_width_hz;
        if meta.axis.spectrometer_freq_mhz > 0.0 {
            meta.axis.carrier_ppm = car_hz / meta.axis.spectrometer_freq_mhz;
        }
    }
    if let Some(nuc) = acqu.get("rxChannel") {
        meta.axis.nucleus = nuc.clone();
    }
    if let Some(ns) = acqu.get("nrScans").and_then(|s| s.parse::<usize>().ok()) {
        meta.num_scans = ns;
    }
    for (k, v) in acqu {
        meta.vendor_params.insert(k.clone(), v.clone());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loads_spinsolve_1d_binary() {
        let mut tree = VirtualTree::new("spinsolve_sample");
        let acqu = "bandwidth = 5.0\nb1Freq = 43.4\nlowestFrequency = -500.0\nrxChannel = \"1H\"\nnrScans = 4\n";
        let mut bin = vec![0u8; 32];
        bin[16..20].copy_from_slice(&4u32.to_le_bytes());
        // 4 points -> 4 xaxis floats + 4*2 complex floats = 12 floats
        for x in 0..4 {
            bin.extend_from_slice(&(x as f32 * 0.01).to_le_bytes());
        }
        for i in 0..4 {
            bin.extend_from_slice(&(i as f32 + 1.0).to_le_bytes());
            bin.extend_from_slice(&(-(i as f32)).to_le_bytes());
        }
        tree.insert("acqu.par", acqu.as_bytes().to_vec());
        tree.insert("data.1d", bin);

        let sig = load_spinsolve_tree(&tree).unwrap().into_1d().unwrap();
        assert_eq!(sig.len(), 4);
        assert_eq!(sig.meta.num_scans, 4);
        assert!((sig.meta.axis.spectral_width_hz - 5000.0).abs() < 1e-6);
        assert!((sig.data[2].re - 3.0).abs() < 1e-6);
        tree.files.get_mut("data.1d").unwrap().pop();
        assert!(load_spinsolve_tree(&tree).is_err());
        assert!((sig.data[2].im + 2.0).abs() < 1e-6);
    }

    #[test]
    fn processed_spectrum_keeps_axis_attached_to_complex_samples() {
        let mut bytes = vec![0; 32];
        bytes[16..20].copy_from_slice(&3u32.to_le_bytes());
        for value in [2f32, 3., 4., 10., -1., 20., -2., 30., -3.] {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        let mut tree = VirtualTree::new("spinsolve_processed");
        tree.insert("spectrum.1d", bytes);
        let sig = load_spinsolve_tree(&tree).unwrap().into_1d().unwrap();
        assert_eq!(sig.domain, Domain::Frequency);
        assert_eq!(sig.meta.axis.offset_ppm, Some(4.));
        assert_eq!(sig.meta.axis.sw_ppm(), 3.);
        assert_eq!(sig.x_axis_ppm(), [4., 3., 2.]);
        assert_eq!(sig.data[0], Complex64::new(30., -3.));
        assert_eq!(sig.data[2], Complex64::new(10., -1.));
    }
}

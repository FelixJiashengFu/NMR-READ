use crate::binread::{BinReader, Endian};
use crate::error::{NmrIoError, Result};
use nmr_core::{AcquisitionParams, AxisMeta, Domain, NmrFormat, Signal2D};
use num_complex::Complex64;
use std::collections::BTreeMap;

struct UcsfAxis {
    nucleus: String,
    npoints: usize,
    bsize: usize,
    sf: f64,
    sw: f64,
    xmtr_ppm: f64,
}

impl UcsfAxis {
    fn calibrated(&self) -> AxisMeta {
        // UCSF defines the first coordinate at xmtr_freq + SW/(2*SF).
        // NMR-READ instead centers bin floor(n/2). These differ by half
        // a bin on odd grids. Preserve the stored xmtr separately below.
        let width = self.sw / self.sf;
        let first = self.xmtr_ppm + 0.5 * width;
        AxisMeta {
            nucleus: self.nucleus.clone(),
            spectrometer_freq_mhz: self.sf,
            spectral_width_hz: self.sw,
            offset_ppm: Some(first),
            carrier_ppm: first - (self.npoints / 2) as f64 * width / self.npoints as f64,
        }
    }
}

/// Parse a 2D Sparky UCSF (`.ucsf`) tiled binary file in pure Rust.
///
/// Big-Endian layout: 180-byte file header + `naxis` × 128-byte axis headers + tiled `f32` matrix.
pub fn load_ucsf_bytes(filename: &str, bytes: &[u8]) -> Result<Signal2D> {
    if bytes.len() < 180 {
        return Err(NmrIoError::Malformed {
            format: "Sparky UCSF",
            detail: "File shorter than 180-byte header".to_string(),
        });
    }

    let mut r = BinReader::new(bytes, Endian::Big, "Sparky UCSF");
    let ident = r.read_ascii_trimmed(10)?;
    if !ident.starts_with("UCSF NMR") {
        return Err(NmrIoError::Malformed {
            format: "Sparky UCSF",
            detail: format!("Unexpected ident '{ident}'"),
        });
    }
    let naxis = r.read_u8()? as usize;
    let _ncomponents = r.read_u8()?;
    let _encoding = r.read_u8()?;
    let _version = r.read_u8()?;
    let _owner = r.read_ascii_trimmed(9)?;
    let _date = r.read_ascii_trimmed(26)?;
    let comment = r.read_ascii_trimmed(80)?;
    r.skip(3)?; // alignment pad before seek_pos
    let _seek_pos = r.read_i32()?;
    r.skip(44)?; // scratch(40) + pad(4)

    if naxis != 2 {
        return Err(NmrIoError::UnsupportedFormat(format!(
            "Sparky UCSF currently expects 2D (found {naxis} axes)"
        )));
    }

    let malformed = |detail: String| NmrIoError::Malformed {
        format: "Sparky UCSF",
        detail,
    };

    let mut axes = Vec::with_capacity(naxis);
    for _ in 0..naxis {
        let nucleus = r.read_ascii_trimmed(6)?;
        let _spectral_shift = r.read_i16()?;
        let npoints = r.read_u32()? as usize;
        let _size = r.read_u32()? as usize;
        let bsize = r.read_u32()? as usize;
        if npoints == 0 || bsize == 0 {
            return Err(malformed(format!(
                "axis declares npoints={npoints} bsize={bsize}; both must be positive"
            )));
        }
        let sf = r.read_f32()? as f64;
        let sw = r.read_f32()? as f64;
        let xmtr = r.read_f32()? as f64;
        if !sf.is_finite() || !sw.is_finite() || !xmtr.is_finite() {
            return Err(malformed(
                "Non-finite axis calibration value in Sparky UCSF header".to_string(),
            ));
        }
        let _p0 = r.read_f32()?;
        let _p1 = r.read_f32()?;
        let _first_pt_scale = r.read_f32()?;
        r.skip(84)?;
        axes.push(UcsfAxis {
            nucleus,
            npoints,
            bsize,
            sf: if sf > 0.0 { sf } else { 500.0 },
            sw: if sw > 0.0 { sw } else { 6000.0 },
            xmtr_ppm: xmtr,
        });
    }

    let rows = axes[0].npoints;
    let cols = axes[1].npoints;
    let brow = axes[0].bsize;
    let bcol = axes[1].bsize;
    let trows = rows.div_ceil(brow);
    let tcols = cols.div_ceil(bcol);

    // The file stores full tiles, including padding points past the edges
    // of incomplete border tiles, as big-endian f32. Require every stored
    // tile word up front: a truncated file is an error, never a zero-filled
    // matrix. (Padding words inside complete edge tiles are consumed and
    // discarded below; that is layout, not missing data.)
    let stored_values = trows
        .checked_mul(brow)
        .and_then(|v| v.checked_mul(tcols))
        .and_then(|v| v.checked_mul(bcol))
        .ok_or_else(|| malformed("tiled data size overflows".to_string()))?;
    let required_bytes = stored_values
        .checked_mul(4)
        .ok_or_else(|| malformed("tiled data size overflows".to_string()))?;
    let data_start = r.pos();
    let required_total = data_start
        .checked_add(required_bytes)
        .ok_or_else(|| malformed("tiled data size overflows".to_string()))?;
    if bytes.len() < required_total {
        return Err(malformed(format!(
            "truncated UCSF tile data: {rows}x{cols} matrix in {brow}x{bcol} tiles \
             needs {required_bytes} data bytes at offset {data_start}, have {}",
            bytes.len() - data_start
        )));
    }
    let matrix_len = rows
        .checked_mul(cols)
        .ok_or_else(|| malformed("matrix size overflows".to_string()))?;
    let mut matrix = vec![Complex64::new(0.0, 0.0); matrix_len];
    for tr in 0..trows {
        for tc in 0..tcols {
            for r_in_tile in 0..brow {
                for c_in_tile in 0..bcol {
                    let val = r.read_f32()? as f64;
                    let gr = tr * brow + r_in_tile;
                    let gc = tc * bcol + c_in_tile;
                    if gr < rows && gc < cols {
                        if !val.is_finite() {
                            return Err(malformed(
                                "Non-finite intensity value in Sparky UCSF matrix".to_string(),
                            ));
                        }
                        matrix[gr * cols + gc] = Complex64::new(val, 0.0);
                    }
                }
            }
        }
    }

    let meta = AcquisitionParams {
        title: if comment.is_empty() {
            filename.to_string()
        } else {
            comment
        },
        format: NmrFormat::SparkyUcsf,
        axis: axes[1].calibrated(),
        indirect_axis: Some(axes[0].calibrated()),
        group_delay: None,
        num_scans: 1,
        vendor_params: BTreeMap::from([
            ("w1.xmtr_freq".into(), axes[0].xmtr_ppm.to_string()),
            ("w2.xmtr_freq".into(), axes[1].xmtr_ppm.to_string()),
        ]),
        ..Default::default()
    };

    Ok(Signal2D::new(
        rows,
        cols,
        matrix,
        Domain::Frequency,
        Domain::Frequency,
        meta,
    ))
}

/// Serialize a 2D [`Signal2D`] (real part) into a standard big-endian Sparky UCSF (`.ucsf`) file.
///
/// Writes the 180-byte global header, two 128-byte axis headers (F1 indirect then F2 direct),
/// and the tiled big-endian `f32` matrix. Round-trips cleanly with [`load_ucsf_bytes`].
pub fn write_sparky_2d(sig: &Signal2D) -> Result<Vec<u8>> {
    let brow = sig.rows.clamp(1, 64);
    let bcol = sig.cols.clamp(1, 64);
    write_sparky_2d_with_tiles(sig, brow, bcol)
}

fn write_sparky_2d_with_tiles(sig: &Signal2D, brow: usize, bcol: usize) -> Result<Vec<u8>> {
    let malformed = |detail: String| NmrIoError::Malformed {
        format: "Sparky UCSF",
        detail,
    };
    if sig.f1_domain != Domain::Frequency || sig.f2_domain != Domain::Frequency {
        return Err(malformed(
            "UCSF requires frequency-domain F1 and F2. Transform both dimensions first.".into(),
        ));
    }
    if sig.rows == 0 || sig.cols == 0 || brow == 0 || bcol == 0 {
        return Err(malformed(
            "Cannot serialize empty 2D matrix or zero tile size".into(),
        ));
    }
    let expected = sig
        .rows
        .checked_mul(sig.cols)
        .ok_or_else(|| malformed("2D matrix dimensions overflow".into()))?;
    if sig.data.len() != expected {
        return Err(malformed(format!(
            "2D matrix length {} does not match {}x{}",
            sig.data.len(),
            sig.rows,
            sig.cols
        )));
    }
    if sig.rows > u32::MAX as usize || sig.cols > u32::MAX as usize {
        return Err(malformed(
            "2D matrix dimensions exceed UCSF u32 limit".into(),
        ));
    }

    let f2 = &sig.meta.axis;
    let f1 = sig.meta.indirect_axis.as_ref().unwrap_or(&sig.meta.axis);
    let trows = sig.rows.div_ceil(brow);
    let tcols = sig.cols.div_ceil(bcol);
    let tile_words = trows
        .checked_mul(brow)
        .and_then(|v| v.checked_mul(tcols))
        .and_then(|v| v.checked_mul(bcol))
        .ok_or_else(|| malformed("UCSF tiled output size overflows".into()))?;
    let total_bytes = 180usize
        .checked_add(2 * 128)
        .and_then(|v| v.checked_add(tile_words.checked_mul(4)?))
        .ok_or_else(|| malformed("UCSF output buffer size overflows".into()))?;

    let seek_pos = i32::try_from(total_bytes).map_err(|_| {
        malformed("UCSF byte count exceeds the signed 32-bit seek_pos field".into())
    })?;
    let mut out = vec![0u8; 180 + 2 * 128];
    out.try_reserve_exact(total_bytes - out.len())
        .map_err(|_| malformed("Cannot allocate the UCSF matrix".into()))?;

    // 180-byte big-endian global header
    out[0..8].copy_from_slice(b"UCSF NMR");
    out[10] = 2; // naxis
    out[11] = 1; // ncomponents (real)
    out[12] = 0; // encoding (IEEE float32)
    out[13] = 2; // version
    out[14..22].copy_from_slice(b"NMR-READ");
    write_fixed_ascii(&mut out[49..129], &sig.meta.title);
    out[132..136].copy_from_slice(&seek_pos.to_be_bytes());

    // Axis 0 (F1 indirect) at 180..308, Axis 1 (F2 direct) at 308..436
    write_ucsf_axis_header(&mut out[180..308], f1, sig.rows, brow)?;
    write_ucsf_axis_header(&mut out[308..436], f2, sig.cols, bcol)?;

    // Tiled big-endian f32 matrix
    for tr in 0..trows {
        for tc in 0..tcols {
            for r_in_tile in 0..brow {
                for c_in_tile in 0..bcol {
                    let gr = tr * brow + r_in_tile;
                    let gc = tc * bcol + c_in_tile;
                    let val = if gr < sig.rows && gc < sig.cols {
                        let re = sig.data[gr * sig.cols + gc].re;
                        let f = re as f32;
                        if !re.is_finite() || !f.is_finite() {
                            return Err(malformed(
                                "Cannot serialize non-finite intensity to Sparky UCSF".into(),
                            ));
                        }
                        f
                    } else {
                        0.0
                    };
                    out.extend_from_slice(&val.to_be_bytes());
                }
            }
        }
    }
    Ok(out)
}

fn write_fixed_ascii(dst: &mut [u8], text: &str) {
    let raw = text.as_bytes();
    let n = raw.len().min(dst.len());
    dst[..n].copy_from_slice(&raw[..n]);
}

fn write_ucsf_axis_header(
    dst: &mut [u8],
    axis: &AxisMeta,
    npoints: usize,
    bsize: usize,
) -> Result<()> {
    let xmtr = axis.index_to_ppm(0, npoints) - 0.5 * axis.sw_ppm();
    let sf = axis.spectrometer_freq_mhz as f32;
    let sw = axis.spectral_width_hz as f32;
    let xmtr_f32 = xmtr as f32;
    if !sf.is_finite() || sf <= 0.0 || !sw.is_finite() || sw <= 0.0 || !xmtr_f32.is_finite() {
        return Err(NmrIoError::Malformed {
            format: "Sparky UCSF",
            detail: "UCSF needs finite calibration with positive SF and SW".into(),
        });
    }
    write_fixed_ascii(&mut dst[0..6], &axis.nucleus);
    dst[8..12].copy_from_slice(&(npoints as u32).to_be_bytes());
    dst[12..16].copy_from_slice(&(npoints as u32).to_be_bytes());
    dst[16..20].copy_from_slice(&(bsize as u32).to_be_bytes());
    dst[20..24].copy_from_slice(&sf.to_be_bytes());
    dst[24..28].copy_from_slice(&sw.to_be_bytes());
    dst[28..32].copy_from_slice(&xmtr_f32.to_be_bytes());
    dst[40..44].copy_from_slice(&1.0f32.to_be_bytes()); // first_pt_scale
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loads_sparky_ucsf_2d() {
        let mut buf = vec![0u8; 180 + 2 * 128 + 4 * 4];
        buf[0..8].copy_from_slice(b"UCSF NMR");
        buf[10] = 2; // naxis
        buf[11] = 1; // ncomponents
        buf[12] = 0; // encoding
        buf[13] = 2; // version
        // Axis 0 at 180: 2x2 matrix with 2x2 tile
        buf[180..182].copy_from_slice(b"1H");
        buf[188..192].copy_from_slice(&2u32.to_be_bytes());
        buf[192..196].copy_from_slice(&2u32.to_be_bytes());
        buf[196..200].copy_from_slice(&2u32.to_be_bytes());
        buf[200..204].copy_from_slice(&500.0f32.to_be_bytes());
        buf[204..208].copy_from_slice(&5000.0f32.to_be_bytes());
        // Axis 1 at 308
        buf[308..310].copy_from_slice(b"1H");
        buf[316..320].copy_from_slice(&2u32.to_be_bytes());
        buf[320..324].copy_from_slice(&2u32.to_be_bytes());
        buf[324..328].copy_from_slice(&2u32.to_be_bytes());
        buf[328..332].copy_from_slice(&500.0f32.to_be_bytes());
        buf[332..336].copy_from_slice(&5000.0f32.to_be_bytes());
        // 4 floats at 436
        for (i, v) in [1.0f32, 2.0, 3.0, 4.0].iter().enumerate() {
            let p = 436 + i * 4;
            buf[p..p + 4].copy_from_slice(&v.to_be_bytes());
        }
        let s2 = load_ucsf_bytes("cosy.ucsf", &buf).unwrap();
        assert_eq!(s2.rows, 2);
        assert_eq!(s2.cols, 2);
        assert!((s2.data[3].re - 4.0).abs() < 1e-6);
    }

    fn make_ucsf(rows: u32, cols: u32, brow: u32, bcol: u32, vals: &[f32]) -> Vec<u8> {
        let mut buf = vec![0u8; 180 + 2 * 128 + vals.len() * 4];
        buf[0..8].copy_from_slice(b"UCSF NMR");
        buf[10] = 2;
        buf[11] = 1;
        for (base, npts, bs) in [(180usize, rows, brow), (308usize, cols, bcol)] {
            buf[base..base + 2].copy_from_slice(b"1H");
            buf[base + 8..base + 12].copy_from_slice(&npts.to_be_bytes());
            buf[base + 12..base + 16].copy_from_slice(&npts.to_be_bytes());
            buf[base + 16..base + 20].copy_from_slice(&bs.to_be_bytes());
            buf[base + 20..base + 24].copy_from_slice(&500.0f32.to_be_bytes());
            buf[base + 24..base + 28].copy_from_slice(&5000.0f32.to_be_bytes());
        }
        for (i, v) in vals.iter().enumerate() {
            let p = 436 + i * 4;
            buf[p..p + 4].copy_from_slice(&v.to_be_bytes());
        }
        buf
    }

    #[test]
    fn sparky_truncated_tile_data_is_error_not_zero_filled() {
        // 2x2 matrix in one 2x2 tile needs 4 floats; only 3 are present.
        let buf = make_ucsf(2, 2, 2, 2, &[1.0, 2.0, 3.0]);
        assert!(load_ucsf_bytes("cosy.ucsf", &buf).is_err());
    }

    #[test]
    fn sparky_edge_tiles_consume_padding_words() {
        // 3x3 matrix in 2x2 tiles stores 16 floats (border padding included).
        let vals: Vec<f32> = (1..=16).map(|v| v as f32).collect();
        let s2 = load_ucsf_bytes("cosy.ucsf", &make_ucsf(3, 3, 2, 2, &vals)).unwrap();
        assert_eq!((s2.rows, s2.cols), (3, 3));
        // (2,2) is the first word of tile (1,1): stored index 12 -> value 13.
        assert!((s2.data[2 * 3 + 2].re - 13.0).abs() < 1e-6);
        // (0,2) is the first word of tile (0,1): stored index 4 -> value 5.
        assert!((s2.data[2].re - 5.0).abs() < 1e-6);
        // Dropping the final padding word truncates the stored tiles.
        let buf = make_ucsf(3, 3, 2, 2, &vals[..15]);
        assert!(load_ucsf_bytes("cosy.ucsf", &buf).is_err());
    }

    #[test]
    fn sparky_rejects_non_finite_samples() {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let buf = make_ucsf(2, 2, 2, 2, &[1.0, bad, 3.0, 4.0]);
            assert!(load_ucsf_bytes("bad.ucsf", &buf).is_err());
        }
    }

    #[test]
    fn raw_or_mixed_domain_planes_cannot_be_relabelled_as_spectra() {
        use Domain::{Frequency, Time};
        for (f2, f1) in [(Time, Time), (Time, Frequency), (Frequency, Time)] {
            let plane = Signal2D::new(
                2,
                2,
                vec![Complex64::default(); 4],
                f2,
                f1,
                AcquisitionParams::default(),
            );
            let err = write_sparky_2d(&plane).unwrap_err();
            assert!(err.to_string().contains("frequency-domain F1 and F2"));
        }
    }

    #[test]
    fn write_sparky_2d_roundtrips_including_partial_edge_tiles() {
        let meta = AcquisitionParams {
            title: "HSQC RoundTrip".into(),
            format: NmrFormat::SparkyUcsf,
            axis: AxisMeta {
                nucleus: "1H".into(),
                spectrometer_freq_mhz: 500.0,
                spectral_width_hz: 5000.0,
                offset_ppm: None,
                carrier_ppm: 4.75,
            },
            indirect_axis: Some(AxisMeta {
                nucleus: "13C".into(),
                spectrometer_freq_mhz: 125.0,
                spectral_width_hz: 20000.0,
                offset_ppm: None,
                carrier_ppm: 80.0,
            }),
            ..Default::default()
        };
        let vals: Vec<Complex64> = (0..15)
            .map(|i| Complex64::new((i as f64) * 1.25 - 4.5, 0.0))
            .collect();
        let sig = Signal2D::new(
            3,
            5,
            vals.clone(),
            Domain::Frequency,
            Domain::Frequency,
            meta,
        );

        for bytes in [
            write_sparky_2d(&sig).unwrap(),
            write_sparky_2d_with_tiles(&sig, 2, 3).unwrap(),
        ] {
            assert_eq!(
                i32::from_be_bytes(bytes[132..136].try_into().unwrap()) as usize,
                bytes.len()
            );
            let loaded = load_ucsf_bytes("rt.ucsf", &bytes).unwrap();
            for (n, before, after) in [
                (sig.cols, &sig.meta.axis, &loaded.meta.axis),
                (
                    sig.rows,
                    sig.meta.indirect_axis.as_ref().unwrap(),
                    loaded.meta.indirect_axis.as_ref().unwrap(),
                ),
            ] {
                for i in 0..n {
                    assert!((before.index_to_ppm(i, n) - after.index_to_ppm(i, n)).abs() < 1e-5);
                }
            }
            assert_eq!((loaded.rows, loaded.cols), (3, 5));
            assert_eq!(loaded.meta.title, "HSQC RoundTrip");
            assert_eq!(loaded.meta.axis.nucleus, "1H");
            assert!((loaded.meta.axis.carrier_ppm - 4.75).abs() < 1e-5);
            let f1 = loaded.meta.indirect_axis.as_ref().unwrap();
            assert_eq!(f1.nucleus, "13C");
            assert!((f1.spectrometer_freq_mhz - 125.0).abs() < 1e-4);
            assert!((f1.carrier_ppm - 80.0).abs() < 1e-5);
            for (got, exp) in loaded.data.iter().zip(&vals) {
                assert!((got.re - exp.re).abs() < 1e-5);
            }
        }

        // Non-finite input must be rejected by writer
        let bad_sig = Signal2D::new(
            1,
            1,
            vec![Complex64::new(f64::NAN, 0.0)],
            Domain::Frequency,
            Domain::Frequency,
            AcquisitionParams::default(),
        );
        assert!(write_sparky_2d(&bad_sig).is_err());
    }
}

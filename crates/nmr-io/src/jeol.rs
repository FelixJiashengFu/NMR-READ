use crate::binread::{BinReader, Endian};
use crate::error::{NmrIoError, Result};
use crate::virtual_fs::LoadedDataset;
use nmr_core::{
    AcquisitionParams, AxisMeta, Domain, NmrFormat, Signal1D, Signal2D, parse_solvent_id,
};
use num_complex::Complex64;
use std::collections::BTreeMap;

/// Parse a JEOL Delta (`.jdf`) binary file in pure Rust.
///
/// The fixed header is big-endian. Its byte-order flag applies to parameters and sample data.
pub fn load_jdf_bytes(filename: &str, bytes: &[u8]) -> Result<LoadedDataset> {
    if bytes.len() < 1400 {
        return Err(malformed("File too short for JEOL header"));
    }
    let mut r = BinReader::new(bytes, Endian::Big, "JEOL .jdf");
    let hdr = parse_jdf_header(&mut r)?;
    let vendor_params = if hdr.param_start == 0 {
        BTreeMap::new()
    } else {
        parse_jeol_params(bytes, hdr.param_start, hdr.sample_endian)?
    };
    let (nsections, raw_floats) = read_jdf_samples(bytes, &mut r, &hdr)?;
    let (meta, domain, f1_domain) = build_jdf_metadata(filename, &hdr, vendor_params)?;

    if hdr.ndim >= 2 && (hdr.data_format_code == 2 || hdr.data_format_code == 12) {
        assemble_jdf_2d(&hdr, &raw_floats, nsections, domain, f1_domain, meta)
    } else {
        Ok(assemble_jdf_1d(&hdr, &raw_floats, nsections, domain, meta))
    }
}

struct JdfHeader {
    sample_endian: Endian,
    ndim: usize,
    dim_exist_byte: u8,
    data_type_code: u8,
    data_format_code: u8,
    axis_types: Vec<u8>,
    units: [u8; 16],
    title: String,
    data_points: [u32; 8],
    offset_start: [u32; 8],
    offset_stop: [u32; 8],
    axis_start: [f64; 8],
    axis_stop: [f64; 8],
    axis_titles: Vec<String>,
    base_freq: [f64; 8],
    param_start: usize,
    data_start: usize,
}

fn parse_jdf_header(r: &mut BinReader<'_>) -> Result<JdfHeader> {
    let ident = r.take(8)?;
    if ident != b"JEOL.NMR" && ident != b"RMN.LOEJ" {
        return Err(malformed("Missing JEOL.NMR/RMN.LOEJ magic bytes"));
    }

    // Header scalars before multi-byte endian-dependent fields:
    let endian_flag = r.read_i8()?;
    let sample_endian = match endian_flag {
        0 => Endian::Big,
        1 => Endian::Little,
        _ => return Err(malformed("Invalid sample byte order")),
    };
    let _major_ver = r.read_u8()?;
    let _minor_ver = r.read_u16()?;
    let ndim = usize::from(r.read_u8()?);
    let dim_exist_byte = r.read_u8()?;
    let type_fmt_byte = r.read_u8()?;
    let data_type_code = type_fmt_byte >> 6; // 0 = f64, 1 = f32
    let data_format_code = type_fmt_byte & 0x3f; // 1 = 1D, 2 = 2D, 12 = small_2D
    let _instrument = r.read_i8()?;
    let _translate = r.take(8)?;
    let axis_types = r.take(8)?.to_vec();
    let units: [u8; 16] = r.take(16)?.try_into().unwrap(); // 8 * (1 + 1) bytes
    let title = r.read_ascii_trimmed(124)?;
    let _axis_ranged = r.take(4)?;

    let mut data_points = [0u32; 8];
    for p in &mut data_points {
        *p = r.read_u32()?;
    }
    let mut offset_start = [0u32; 8];
    for p in &mut offset_start {
        *p = r.read_u32()?;
    }
    let mut offset_stop = [0u32; 8];
    for p in &mut offset_stop {
        *p = r.read_u32()?;
    }
    let mut axis_start = [0f64; 8];
    for p in &mut axis_start {
        *p = r.read_f64()?;
    }
    let mut axis_stop = [0f64; 8];
    for p in &mut axis_stop {
        *p = r.read_f64()?;
    }
    // creation_time (4B), revision_time (4B), node_name (16B), site (128B), author (128B), comment (128B)
    r.skip(4 + 4 + 16 + 128 + 128 + 128)?;
    // data_axis_titles (8 * 32B)
    let mut axis_titles = Vec::with_capacity(8);
    for _ in 0..8 {
        axis_titles.push(r.read_ascii_trimmed(32)?);
    }
    let mut base_freq = [0f64; 8];
    for p in &mut base_freq {
        *p = r.read_f64()?;
    }
    let mut _zero_point = [0f64; 8];
    for p in &mut _zero_point {
        *p = r.read_f64()?;
    }
    r.skip(8 + 3 + 1)?; // reversed (8B) + skip(3) + annotation_ok(1)
    let _history_used = r.read_u32()?;
    let _history_len = r.read_u32()?;
    let param_start = r.read_u32()? as usize;
    let _param_len = r.read_u32()?;
    r.skip(8 * 4 * 2)?; // list_start[8], list_length[8]
    let data_start = r.read_u32()? as usize;

    Ok(JdfHeader {
        sample_endian,
        ndim,
        dim_exist_byte,
        data_type_code,
        data_format_code,
        axis_types,
        units,
        title,
        data_points,
        offset_start,
        offset_stop,
        axis_start,
        axis_stop,
        axis_titles,
        base_freq,
        param_start,
        data_start,
    })
}

fn read_jdf_samples(
    bytes: &[u8],
    r: &mut BinReader<'_>,
    hdr: &JdfHeader,
) -> Result<(usize, Vec<f64>)> {
    let nsections = match (
        hdr.ndim,
        hdr.data_format_code,
        &hdr.axis_types[..hdr.ndim.min(8)],
    ) {
        (1, 1, [1]) | (2, 2 | 12, [1, 1]) => 1,
        (1, 1, [3]) | (2, 2 | 12, [3, 1] | [4, 4]) => 2,
        _ => {
            return Err(malformed(
                "Unsupported dimensions, submatrix format, or quadrature layout",
            ));
        }
    };
    if hdr.data_type_code > 1 {
        return Err(malformed("Unsupported sample type"));
    }
    let elem_count = hdr.data_points[..hdr.ndim]
        .iter()
        .try_fold(nsections, |count: usize, &n| count.checked_mul(n as usize))
        .filter(|&n| n > 0)
        .ok_or_else(|| malformed("Invalid sample dimensions"))?;
    let elem_bytes = if hdr.data_type_code == 1 { 4 } else { 8 };
    if hdr.data_start < r.pos()
        || elem_count > bytes.len().saturating_sub(hdr.data_start) / elem_bytes
    {
        return Err(malformed(
            "Data section is shorter than declared dimensions",
        ));
    }
    for i in 0..hdr.ndim {
        if hdr.offset_start[i] > hdr.offset_stop[i] || hdr.offset_stop[i] >= hdr.data_points[i] {
            return Err(malformed("Invalid sample offsets"));
        }
        if (hdr.ndim == 2 || hdr.units[i * 2 + 1] == 26)
            && (hdr.offset_start[i] != 0 || hdr.offset_stop[i] != hdr.data_points[i] - 1)
        {
            return Err(malformed(
                "Cropped 2D or frequency-domain JEOL axes are unsupported",
            ));
        }
    }

    r.set_pos(hdr.data_start)?;
    r.set_endian(hdr.sample_endian);
    let mut raw_floats = Vec::with_capacity(elem_count);
    for _ in 0..elem_count {
        let v = if hdr.data_type_code == 1 {
            r.read_f32()? as f64
        } else {
            r.read_f64()?
        };
        if !v.is_finite() {
            return Err(malformed("Non-finite intensity value in JEOL .jdf data"));
        }
        raw_floats.push(v);
    }
    Ok((nsections, raw_floats))
}

fn build_jdf_metadata(
    filename: &str,
    hdr: &JdfHeader,
    vendor_params: BTreeMap<String, String>,
) -> Result<(AcquisitionParams, Domain, Domain)> {
    let dim_names: Vec<char> = "xyzabcde"
        .chars()
        .enumerate()
        .filter(|(i, _)| (hdr.dim_exist_byte >> (7 - i)) & 1 == 1)
        .map(|(_, c)| c)
        .collect();
    let axis_metadata = |i: usize| -> Result<(AxisMeta, Domain)> {
        let d = dim_names.get(i).copied().unwrap_or(['x', 'y'][i]);
        let param = |key: &str| vendor_params.get(&format!("{d}_{key}"));
        let number = |key: &str| param(key).and_then(|v| v.parse::<f64>().ok());
        let sf = number("freq")
            .map(|hz| hz / 1e6)
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(if hdr.base_freq[i].is_finite() && hdr.base_freq[i] > 0.0 {
                hdr.base_freq[i]
            } else {
                500.0
            });
        let n = hdr.data_points[i] as f64;
        let (domain, sw, offset) = match hdr.units[i * 2 + 1] {
            0 | 28 => (
                Domain::Time,
                number("sweep")
                    .filter(|v| v.is_finite() && *v > 0.0)
                    .unwrap_or(6000.0),
                None,
            ),
            26 if hdr.axis_start[i].is_finite()
                && hdr.axis_stop[i].is_finite()
                && hdr.axis_start[i] >= hdr.axis_stop[i] =>
            {
                let sw = if n > 1.0 {
                    (hdr.axis_start[i] - hdr.axis_stop[i]) * n / (n - 1.0) * sf
                } else {
                    number("sweep")
                        .filter(|v| v.is_finite() && *v > 0.0)
                        .unwrap_or(6000.0)
                };
                if !sw.is_finite() || sw <= 0.0 {
                    return Err(malformed("Non-finite spectral width in JEOL .jdf axis"));
                }
                (Domain::Frequency, sw, Some(hdr.axis_start[i]))
            }
            _ => return Err(malformed("Unsupported spectral axis units or ordering")),
        };
        let axis = AxisMeta {
            nucleus: param("domain")
                .filter(|s| !s.is_empty())
                .cloned()
                .unwrap_or_else(|| hdr.axis_titles[i].clone()),
            spectrometer_freq_mhz: sf,
            spectral_width_hz: sw,
            offset_ppm: offset,
            carrier_ppm: number("offset").unwrap_or(5.0),
        };
        Ok((axis, domain))
    };

    let (axis, domain) = axis_metadata(0)?;
    let indirect = if hdr.ndim == 2 {
        Some(axis_metadata(1)?)
    } else {
        None
    };
    let f1_domain = indirect.as_ref().map(|(_, d)| *d).unwrap_or(Domain::Time);
    let solvent = vendor_params
        .get("solvent")
        .map(|s| s.trim())
        .filter(|s| {
            !s.is_empty() && !s.eq_ignore_ascii_case("none") && !s.eq_ignore_ascii_case("off")
        })
        .map(|raw| {
            parse_solvent_id(raw)
                .map(|id| id.display_name().to_string())
                .unwrap_or_else(|| raw.to_string())
        });
    let meta = AcquisitionParams {
        title: if hdr.title.is_empty() {
            filename.into()
        } else {
            hdr.title.clone()
        },
        format: NmrFormat::Jeol,
        axis,
        indirect_axis: indirect.map(|(axis, _)| axis),
        group_delay: None,
        num_scans: vendor_params
            .get("scans")
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(1),
        vendor_params,
        solvent,
        ..Default::default()
    };
    Ok((meta, domain, f1_domain))
}

fn assemble_jdf_2d(
    hdr: &JdfHeader,
    raw_floats: &[f64],
    nsections: usize,
    domain: Domain,
    f1_domain: Domain,
    meta: AcquisitionParams,
) -> Result<LoadedDataset> {
    let cols = (hdr.data_points[0] as usize).max(1);
    let rows = (hdr.data_points[1] as usize).max(1);
    let edge = if hdr.data_format_code == 12 { 4 } else { 32 };
    if !rows.is_multiple_of(edge) || !cols.is_multiple_of(edge) {
        return Err(malformed("Partial 2D tiles are unsupported"));
    }
    let sec_len = rows * cols;
    let re_reordered = reorder_submatrix_2d(
        &raw_floats[..sec_len.min(raw_floats.len())],
        rows,
        cols,
        edge,
    );
    let im_reordered = if nsections >= 2 && raw_floats.len() >= 2 * sec_len {
        reorder_submatrix_2d(&raw_floats[sec_len..2 * sec_len], rows, cols, edge)
    } else {
        vec![0.0; rows * cols]
    };
    let data: Vec<Complex64> = re_reordered
        .into_iter()
        .zip(im_reordered)
        .map(|(re, im)| Complex64::new(re, -im))
        .collect();
    Ok(LoadedDataset::D2(Signal2D::new(
        rows, cols, data, domain, f1_domain, meta,
    )))
}

fn assemble_jdf_1d(
    hdr: &JdfHeader,
    raw_floats: &[f64],
    nsections: usize,
    domain: Domain,
    meta: AcquisitionParams,
) -> LoadedDataset {
    let len = (hdr.data_points[0] as usize).min(raw_floats.len());
    let valid_start = hdr.offset_start[0] as usize;
    let slice_end = hdr.offset_stop[0] as usize + 1;
    let mut data = Vec::with_capacity(slice_end.saturating_sub(valid_start));
    for idx in valid_start..slice_end {
        let re = raw_floats[idx];
        let im = if nsections >= 2 && len + idx < raw_floats.len() {
            raw_floats[len + idx]
        } else {
            0.0
        };
        data.push(Complex64::new(re, -im));
    }
    LoadedDataset::D1(Signal1D::new(data, domain, meta))
}

fn malformed(detail: impl Into<String>) -> NmrIoError {
    NmrIoError::Malformed {
        format: "JEOL .jdf",
        detail: detail.into(),
    }
}

fn parse_jeol_params(
    bytes: &[u8],
    param_start: usize,
    endian: Endian,
) -> Result<BTreeMap<String, String>> {
    let mut r = BinReader::new(bytes, endian, "JEOL params");
    r.set_pos(param_start)?;
    let _param_size = r.read_u32()?;
    let _low_idx = r.read_u32()?;
    let high_idx = r.read_u32()? as usize;
    let _total_size = r.read_u32()?;

    let mut map = BTreeMap::new();
    for _ in 0..high_idx.min(2048) {
        if r.pos() + 64 > bytes.len() {
            break;
        }
        r.skip(4)?; // _class
        let unit_scaler = r.read_i16()?;
        r.skip(10)?; // unit[5] * 2B
        r.skip(16)?; // value bytes preview
        let val_type = r.read_i32()?;
        // rewind 20 bytes to read value properly
        r.set_pos(r.pos() - 20)?;
        let scale = 10.0_f64.powi(unit_scaler as i32);
        let val_str = match val_type {
            0 => r.read_ascii_trimmed(16)?,
            1 | 4 => {
                let v = r.read_i32()?;
                r.skip(12)?;
                ((v as f64) * scale).to_string()
            }
            2 => {
                let v = r.read_f64()?;
                r.skip(8)?;
                (v * scale).to_string()
            }
            3 => {
                let re = r.read_f64()?;
                let im = r.read_f64()?;
                format!("({},{})", re * scale, im * scale)
            }
            _ => {
                r.skip(16)?;
                String::new()
            }
        };
        r.skip(4)?; // val_type again
        let name = r.read_ascii_trimmed(28)?;
        let key = name.to_ascii_lowercase().replace(' ', "");
        if !key.is_empty() {
            map.insert(key, val_str);
        }
    }
    Ok(map)
}

/// Reorder 2D tiled JEOL submatrix data (`edge × edge` blocks) into row-major `rows × cols`.
fn reorder_submatrix_2d(src: &[f64], rows: usize, cols: usize, edge: usize) -> Vec<f64> {
    let mut out = vec![0.0; rows * cols];
    let blocks_r = rows.div_ceil(edge);
    let blocks_c = cols.div_ceil(edge);
    let mut idx = 0usize;
    for br in 0..blocks_r {
        for bc in 0..blocks_c {
            for r in 0..edge {
                for c in 0..edge {
                    if idx >= src.len() {
                        return out;
                    }
                    let gr = br * edge + r;
                    let gc = bc * edge + c;
                    if gr < rows && gc < cols {
                        out[gr * cols + gc] = src[idx];
                    }
                    idx += 1;
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loads_minimal_synthetic_jdf_1d() {
        let mut buf = vec![0u8; 1600];
        buf[0..8].copy_from_slice(b"JEOL.NMR");
        buf[8] = 1; // little endian
        buf[9] = 1; // major
        buf[12] = 1; // ndim
        buf[13] = 0b1000_0000; // x exists
        buf[14] = 1; // float64 (0 << 6), one_d (1)
        buf[24] = 3; // x axis complex
        // title at offset 48 (after 8+1+1+2+1+1+1+1+8+8+16 = 48)
        buf[48..57].copy_from_slice(b"Ethanol1H");
        // data_points[0] at offset 48 + 124 + 4 = 176
        buf[176..180].copy_from_slice(&4u32.to_be_bytes());
        // offset_stop[0] at 176 + 32 + 32 = 240
        buf[240..244].copy_from_slice(&3u32.to_be_bytes());
        // base_freq[0] at 176 + 32*3 + 64*2 + 4+4+16+128+128+128 + 256 = 176 + 96 + 128 + 408 + 256 = 1064
        buf[1064..1072].copy_from_slice(&500.0_f64.to_be_bytes());
        // data_start offset: 1064 + 64(base_freq) + 64(zero_point) + 12(rev/ann) + 8(hist) + 8(param) + 64(list) = 1284
        let data_start: usize = 1400;
        buf[1284..1288].copy_from_slice(&(data_start as u32).to_be_bytes());
        // Write 4 real + 4 imag f64 values
        for i in 0..4 {
            let off_re = data_start + i * 8;
            let off_im = data_start + (4 + i) * 8;
            buf[off_re..off_re + 8].copy_from_slice(&((i as f64) + 1.0).to_le_bytes());
            buf[off_im..off_im + 8].copy_from_slice(&(-((i as f64) + 0.5)).to_le_bytes());
        }

        let ds = load_jdf_bytes("sample.jdf", &buf)
            .unwrap()
            .into_1d()
            .unwrap();
        assert_eq!(ds.len(), 4);
        assert_eq!(ds.meta.title, "Ethanol1H");
        assert!((ds.data[1].re - 2.0).abs() < 1e-9);
        assert!((ds.data[1].im - 1.5).abs() < 1e-9);
    }

    #[test]
    fn jdf_rejects_non_finite_samples() {
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut buf = vec![0u8; 1600];
            buf[0..8].copy_from_slice(b"JEOL.NMR");
            buf[8] = 1;
            buf[12] = 1;
            buf[13] = 0b1000_0000;
            buf[14] = 1; // f64, 1D
            buf[24] = 1; // real
            buf[176..180].copy_from_slice(&2u32.to_be_bytes());
            buf[240..244].copy_from_slice(&1u32.to_be_bytes());
            buf[1064..1072].copy_from_slice(&500.0_f64.to_be_bytes());
            buf[1284..1288].copy_from_slice(&1400u32.to_be_bytes());
            buf[1400..1408].copy_from_slice(&1.0_f64.to_le_bytes());
            buf[1408..1416].copy_from_slice(&bad.to_le_bytes());
            assert!(load_jdf_bytes("bad.jdf", &buf).is_err());
        }
    }
}

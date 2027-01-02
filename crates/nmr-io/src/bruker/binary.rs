use crate::binread::{BinReader, Endian};
use crate::bruker::params::{bruker_dtypa, bruker_endian, parse_bruker_usize};
use crate::bruker::{Params, bruker_malformed};
use crate::error::{NmrIoError, Result};
use crate::virtual_fs::{LoadedDataset, VirtualTree};
use nmr_core::{AcquisitionParams, AxisMeta, Domain, Signal1D, Signal2D};
use num_complex::Complex64;
use std::collections::BTreeMap;

/// Bytes per stored Bruker value for a `DTYPA` code (0 = `i32`, 1 = `f32`, 2 = `f64`).
fn bruker_word_size(dtypa: i32) -> usize {
    match dtypa {
        2 => 8,
        _ => 4,
    }
}

fn read_bruker_numbers(bytes: &[u8], endian: Endian, dtypa: i32, nc_proc: i32) -> Result<Vec<f64>> {
    let word = bruker_word_size(dtypa);
    if !bytes.len().is_multiple_of(word) {
        return Err(bruker_malformed(format!(
            "{} bytes is not a multiple of the {word}-byte DTYPA word",
            bytes.len()
        )));
    }
    let scale = 2.0_f64.powi(nc_proc);
    let mut reader = BinReader::new(bytes, endian, "Bruker");
    let mut out = Vec::new();
    match dtypa {
        2 => {
            let n = bytes.len() / 8;
            out.reserve(n);
            for _ in 0..n {
                let v = reader.read_f64()? * scale;
                if !v.is_finite() {
                    return Err(bruker_malformed(
                        "Non-finite sample value in Bruker data".into(),
                    ));
                }
                out.push(v);
            }
        }
        1 => {
            let n = bytes.len() / 4;
            out.reserve(n);
            for _ in 0..n {
                let v = reader.read_f32()? as f64 * scale;
                if !v.is_finite() {
                    return Err(bruker_malformed(
                        "Non-finite sample value in Bruker data".into(),
                    ));
                }
                out.push(v);
            }
        }
        _ => {
            let n = bytes.len() / 4;
            out.reserve(n);
            for _ in 0..n {
                let v = reader.read_i32()? as f64 * scale;
                if !v.is_finite() {
                    return Err(bruker_malformed(
                        "Non-finite sample value in Bruker data".into(),
                    ));
                }
                out.push(v);
            }
        }
    }
    Ok(out)
}

/// Resolve the binary and all of its sidecars together. Plain basename lookup
/// can silently borrow calibration parameters from a different processing run.
pub(super) fn processed_files(tree: &VirtualTree) -> Result<BTreeMap<String, &[u8]>> {
    let mut candidates = Vec::new();
    for key in tree.files.keys() {
        let (dir, name) = key.rsplit_once('/').unwrap_or(("", key));
        if name.eq_ignore_ascii_case("2rr") || name.eq_ignore_ascii_case("1r") {
            let priority = match dir.to_ascii_lowercase().as_str() {
                "" => 0,
                d if d == "pdata/1" || d.ends_with("/pdata/1") => 1,
                _ => 2,
            };
            candidates.push((priority, dir));
        }
    }
    candidates.sort_unstable();
    let Some(&(priority, dir)) = candidates.first() else {
        return Err(NmrIoError::MissingFile("fid, ser, 1r or 2rr".into()));
    };
    if candidates.get(1).is_some_and(|c| c.0 == priority) {
        return Err(bruker_malformed(
            "Multiple processed datasets; open or ZIP one pdata/<procno> folder".into(),
        ));
    }
    let mut files = BTreeMap::new();
    for (key, bytes) in &tree.files {
        let (parent, name) = key.rsplit_once('/').unwrap_or(("", key));
        let name = name.to_ascii_lowercase();
        if dir == parent
            && matches!(
                name.as_str(),
                "1r" | "1i" | "2rr" | "procs" | "proc2s" | "title"
            )
            && files.insert(name, bytes.as_slice()).is_some()
        {
            return Err(bruker_malformed(format!("Ambiguous file '{key}'")));
        }
    }
    // Legacy drag-and-drop trees put only 1r and 1i under pdata/1.
    if dir == "pdata/1"
        && files.contains_key("1r")
        && !files.contains_key("procs")
        && let Some(p) = tree.files.get("procs")
    {
        files.insert("procs".into(), p.as_slice());
    }
    Ok(files)
}

fn processed_encoding(p: &Params) -> Result<(Endian, i32, i32)> {
    let code = |key: &str| -> Result<i32> {
        match p.get(key) {
            None => Ok(0),
            Some(s) => s
                .parse()
                .map_err(|_| bruker_malformed(format!("Invalid procs {key}={s}"))),
        }
    };
    let endian = match code("BYTORDP")? {
        0 => Endian::Little,
        1 => Endian::Big,
        v => return Err(bruker_malformed(format!("Invalid procs BYTORDP={v}"))),
    };
    // Preserve compatibility with files using the acquisition spelling DTYPA.
    let word_type = code(if p.contains_key("DTYPP") {
        "DTYPP"
    } else {
        "DTYPA"
    })?;
    if !(0..=2).contains(&word_type) {
        return Err(bruker_malformed(format!(
            "Unsupported procs DTYPP={word_type}"
        )));
    }
    let nc = code("NC_proc")?;
    if !2.0_f64.powi(nc).is_normal() {
        return Err(bruker_malformed(format!("Invalid procs NC_proc={nc}")));
    }
    Ok((endian, word_type, nc))
}

/// The status parameters describe the *stored* plane, including for strip
/// transforms. FTSIZE may differ from SI. A pseudo-2D series has no second
/// ppm axis and must not be presented as a frequency-frequency spectrum.
fn processed_dimension(
    file: &str,
    p: &Params,
    acqu: Option<&Params>,
) -> Result<(usize, usize, AxisMeta)> {
    let invalid = |key: &str| bruker_malformed(format!("Missing or invalid {file} {key} for 2rr"));
    let number = |key: &str| {
        p.get(key)
            .and_then(|s| s.parse::<f64>().ok())
            .filter(|v| v.is_finite())
            .ok_or_else(|| invalid(key))
    };
    if p.get("FT_mod").is_some_and(|v| v == "0")
        || p.get("AXUNIT").is_some_and(|v| {
            !v.is_empty() && !v.eq_ignore_ascii_case("ppm") && !v.eq_ignore_ascii_case("hz")
        })
    {
        return Err(bruker_malformed(format!(
            "{file} is not a frequency axis; pseudo-2D and partially processed 2rr are unsupported"
        )));
    }
    let size = parse_bruker_usize(p, "SI")
        .filter(|&n| n > 0)
        .ok_or_else(|| invalid("SI"))?;
    let tile = match parse_bruker_usize(p, "XDIM").ok_or_else(|| invalid("XDIM"))? {
        0 => size,
        tile => tile,
    };
    let sf = number("SF")?;
    let sw = number("SW_p")?;
    let offset = number("OFFSET")?;
    let width = sw / sf;
    if sf <= 0.0 || sw <= 0.0 || !width.is_normal() || !(offset - width).is_finite() {
        return Err(invalid("SF/SW_p"));
    }
    let nucleus = p
        .get("AXNUC")
        .filter(|s| !s.is_empty())
        .or_else(|| acqu?.get("NUC1"))
        .cloned()
        .unwrap_or_default();
    let axis = AxisMeta {
        nucleus,
        spectrometer_freq_mhz: sf,
        spectral_width_hz: sw,
        offset_ppm: Some(offset),
        carrier_ppm: offset - 0.5 * width,
    };
    Ok((size, tile, axis))
}

fn processed_pseudo_f1_shape(file: &str, p: &Params) -> Result<(usize, usize)> {
    let invalid = |key: &str| bruker_malformed(format!("Missing or invalid {file} {key} for 2rr"));
    let size = parse_bruker_usize(p, "SI")
        .filter(|&n| n > 0)
        .ok_or_else(|| invalid("SI"))?;
    let tile = match parse_bruker_usize(p, "XDIM").ok_or_else(|| invalid("XDIM"))? {
        0 => size,
        tile => tile,
    };
    Ok((size, tile))
}

fn is_non_frequency_axis(p: &Params) -> bool {
    p.get("FT_mod").is_some_and(|v| v == "0")
        || p.get("AXUNIT").is_some_and(|v| {
            !v.is_empty() && !v.eq_ignore_ascii_case("ppm") && !v.eq_ignore_ascii_case("hz")
        })
}

/// Both tiles and points inside a tile are ordered F1-major, F2-fastest.
/// Decode directly into complex storage to avoid a second complete plane.
pub(super) fn read_2rr(
    bytes: &[u8],
    p: &Params,
    p2: &Params,
    mut meta: AcquisitionParams,
    acqu2: Option<&Params>,
) -> Result<LoadedDataset> {
    let (cols, tile_cols, f2) = processed_dimension("procs", p, Some(&meta.vendor_params))?;
    let (rows, tile_rows, f1, f1_domain) = if meta.pseudo_2d.is_some() && is_non_frequency_axis(p2)
    {
        let (rows, tile_rows) = processed_pseudo_f1_shape("proc2s", p2)?;
        (rows, tile_rows, None, Domain::Time)
    } else if meta.pseudo_2d.is_some() {
        match processed_dimension("proc2s", p2, acqu2) {
            Ok((rows, tile_rows, axis)) => (rows, tile_rows, Some(axis), Domain::Frequency),
            Err(_) => {
                let (rows, tile_rows) = processed_pseudo_f1_shape("proc2s", p2)?;
                (rows, tile_rows, None, Domain::Time)
            }
        }
    } else {
        let (rows, tile_rows, axis) = processed_dimension("proc2s", p2, acqu2)?;
        (rows, tile_rows, Some(axis), Domain::Frequency)
    };
    let (endian, word_type, nc) = processed_encoding(p)?;
    let word = bruker_word_size(word_type);
    let expected = rows
        .checked_next_multiple_of(tile_rows)
        .and_then(|r| r.checked_mul(cols.checked_next_multiple_of(tile_cols)?))
        .and_then(|n| n.checked_mul(word))
        .ok_or_else(|| bruker_malformed("2rr padded shape overflows".into()))?;
    if bytes.len() != expected {
        return Err(bruker_malformed(format!(
            "2rr size mismatch: SI {rows}x{cols}, XDIM {tile_rows}x{tile_cols} requires {expected} bytes, have {}",
            bytes.len()
        )));
    }
    let scale = 2.0_f64.powi(nc);
    let mut data = Vec::new();
    data.try_reserve_exact(rows * cols)
        .map_err(|_| bruker_malformed("2rr matrix too large for memory".into()))?;
    data.resize(rows * cols, Complex64::default());
    let mut reader = BinReader::new(bytes, endian, "Bruker 2rr");
    for r0 in (0..rows).step_by(tile_rows) {
        for c0 in (0..cols).step_by(tile_cols) {
            let height = tile_rows.min(rows - r0);
            let width = tile_cols.min(cols - c0);
            for row in r0..r0 + height {
                let start = row * cols + c0;
                for z in &mut data[start..start + width] {
                    let v = match word_type {
                        2 => reader.read_f64()?,
                        1 => f64::from(reader.read_f32()?),
                        _ => f64::from(reader.read_i32()?),
                    };
                    z.re = v * scale;
                    if !z.re.is_finite() {
                        return Err(bruker_malformed("Non-finite intensity in 2rr".into()));
                    }
                }
                reader.skip((tile_cols - width) * word)?;
            }
            reader.skip((tile_rows - height) * tile_cols * word)?;
        }
    }
    meta.axis = f2;
    meta.indirect_axis = f1;
    for (k, v) in p2 {
        meta.vendor_params.insert(format!("proc2s.{k}"), v.clone());
    }
    Ok(LoadedDataset::D2(Signal2D::new(
        rows,
        cols,
        data,
        Domain::Frequency,
        f1_domain,
        meta,
    )))
}

pub(super) fn load_bruker_ser(
    ser_bytes: &[u8],
    acqus: &Params,
    acqu2s: Option<&Params>,
    meta: AcquisitionParams,
) -> Result<LoadedDataset> {
    let td_direct = parse_bruker_usize(acqus, "TD")
        .ok_or_else(|| NmrIoError::MissingParameter("TD in acqus".into()))?;
    if td_direct == 0 || td_direct % 2 != 0 {
        return Err(bruker_malformed(format!(
            "acqus TD={td_direct} is not a positive even real-value count"
        )));
    }
    let cols = td_direct / 2;
    let endian = bruker_endian(acqus, "BYTORDA");
    let dtypa = bruker_dtypa(acqus, "DTYPA");
    let word = bruker_word_size(dtypa);
    let row_bytes = td_direct
        .checked_mul(word)
        .ok_or_else(|| bruker_malformed("TD * word size overflows".to_string()))?;
    let padded_stride = row_bytes.div_ceil(1024) * 1024;
    let declared_rows = acqu2s
        .and_then(|m| parse_bruker_usize(m, "TD"))
        .filter(|&n| n > 0)
        .or_else(|| {
            meta.pseudo_2d
                .as_ref()
                .map(|p| p.values.len())
                .filter(|&n| n > 0)
        });
    let (rows, stride) = match declared_rows {
        Some(rows) => {
            let contig = rows
                .checked_mul(row_bytes)
                .ok_or_else(|| bruker_malformed("declared ser shape overflows".to_string()))?;
            let padded_min = (rows - 1)
                .checked_mul(padded_stride)
                .and_then(|v| v.checked_add(row_bytes))
                .ok_or_else(|| bruker_malformed("declared ser shape overflows".to_string()))?;
            let stride = if padded_stride == row_bytes {
                if ser_bytes.len() < contig {
                    return Err(bruker_malformed(format!(
                        "ser truncated: declared {rows} rows x {cols} complex points \
                         needs {contig} bytes, have {}",
                        ser_bytes.len()
                    )));
                }
                row_bytes
            } else if ser_bytes.len() == contig {
                row_bytes
            } else if ser_bytes.len() >= padded_min {
                padded_stride
            } else {
                return Err(bruker_malformed(format!(
                    "ser incomplete for declared {rows} rows x {cols} complex points: \
                     have {} bytes, contiguous needs {contig}, padded needs at least {padded_min}",
                    ser_bytes.len()
                )));
            };
            (rows, stride)
        }
        None => {
            if !ser_bytes.is_empty() && ser_bytes.len().is_multiple_of(padded_stride) {
                (ser_bytes.len() / padded_stride, padded_stride)
            } else if !ser_bytes.is_empty() && ser_bytes.len().is_multiple_of(row_bytes) {
                (ser_bytes.len() / row_bytes, row_bytes)
            } else {
                return Err(bruker_malformed(format!(
                    "ser size {} fits neither padded ({padded_stride}-byte) nor \
                     contiguous ({row_bytes}-byte) rows of TD={td_direct}",
                    ser_bytes.len()
                )));
            }
        }
    };
    let mut data = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        let start = r * stride;
        let row_slice = &ser_bytes[start..start + row_bytes];
        let reals = read_bruker_numbers(row_slice, endian, dtypa, 0)?;
        debug_assert_eq!(reals.len(), td_direct);
        for i in 0..cols {
            data.push(Complex64::new(reals[2 * i], reals[2 * i + 1]));
        }
    }
    Ok(LoadedDataset::D2(Signal2D::new(
        rows,
        cols,
        data,
        Domain::Time,
        Domain::Time,
        meta,
    )))
}

pub(super) fn load_bruker_fid(
    fid_bytes: &[u8],
    acqus: &Params,
    meta: AcquisitionParams,
) -> Result<LoadedDataset> {
    let endian = bruker_endian(acqus, "BYTORDA");
    let dtypa = bruker_dtypa(acqus, "DTYPA");
    let word = bruker_word_size(dtypa);
    let sample_bytes = match parse_bruker_usize(acqus, "TD") {
        Some(td) => {
            if td == 0 || td % 2 != 0 {
                return Err(bruker_malformed(format!(
                    "acqus TD={td} is not a positive even real-value count"
                )));
            }
            let needed = td
                .checked_mul(word)
                .ok_or_else(|| bruker_malformed("TD * word size overflows".to_string()))?;
            if fid_bytes.len() < needed {
                return Err(bruker_malformed(format!(
                    "fid truncated: TD={td} needs {needed} bytes, have {}",
                    fid_bytes.len()
                )));
            }
            needed
        }
        None => fid_bytes.len(),
    };
    let reals = read_bruker_numbers(&fid_bytes[..sample_bytes], endian, dtypa, 0)?;
    if reals.len() % 2 != 0 {
        return Err(bruker_malformed(format!(
            "fid has odd real-value count {} (unpaired last value)",
            reals.len()
        )));
    }
    let data: Vec<Complex64> = reals
        .as_chunks::<2>()
        .0
        .iter()
        .map(|p| Complex64::new(p[0], p[1]))
        .collect();
    Ok(LoadedDataset::D1(Signal1D::new(data, Domain::Time, meta)))
}

pub(super) fn load_bruker_1r(
    r_bytes: &[u8],
    i_bytes: Option<&[u8]>,
    p: &Params,
    meta: AcquisitionParams,
) -> Result<LoadedDataset> {
    let (endian, dtypa, nc_proc) = processed_encoding(p)?;
    let si = parse_bruker_usize(p, "SI").filter(|&n| n > 0);
    let mut real_vals = read_bruker_numbers(r_bytes, endian, dtypa, nc_proc)?;
    if let Some(n) = si {
        if real_vals.len() < n {
            return Err(bruker_malformed(format!(
                "1r truncated: SI={n} needs {n} values, have {}",
                real_vals.len()
            )));
        }
        real_vals.truncate(n);
    }
    let npts = real_vals.len();
    let imag_vals = if let Some(ib) = i_bytes {
        let mut v = read_bruker_numbers(ib, endian, dtypa, nc_proc)?;
        if v.len() < npts {
            return Err(bruker_malformed(format!(
                "1i truncated: {} values for {npts} processed points",
                v.len()
            )));
        }
        v.truncate(npts);
        v
    } else {
        vec![0.0; npts]
    };
    let data: Vec<Complex64> = real_vals
        .into_iter()
        .zip(imag_vals)
        .map(|(r, im)| Complex64::new(r, im))
        .collect();
    let mut sig = Signal1D::new(data, Domain::Frequency, meta);
    sig.digital_filter_removed = true;
    Ok(LoadedDataset::D1(sig))
}

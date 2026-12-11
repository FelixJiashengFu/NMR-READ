use crate::binread::{BinReader, Endian};
use crate::error::{NmrIoError, Result};
use crate::virtual_fs::{LoadedDataset, VirtualTree};
use nmr_core::{AcquisitionParams, AxisMeta, Domain, NmrFormat, Signal1D, Signal2D};
use num_complex::Complex64;
use std::collections::BTreeMap;

/// Parse Bruker JCAMP-DX style parameter files (`acqus`, `acqu2s`, `procs`, `proc2s`).
pub fn parse_bruker_params(bytes: &[u8]) -> BTreeMap<String, String> {
    let text = String::from_utf8_lossy(bytes);
    let mut map = BTreeMap::new();
    let mut current_key: Option<String> = None;
    let mut current_val = String::new();
    let mut in_array = false;

    for raw_line in text.lines() {
        let line = raw_line.trim();
        if line.starts_with("$$") || line.is_empty() {
            continue;
        }
        if let Some(rest) = line.strip_prefix("##") {
            if let Some(prev) = current_key.take() {
                map.insert(prev, clean_bruker_value(&current_val));
                current_val.clear();
            }
            in_array = false;

            if rest.eq_ignore_ascii_case("END=") {
                break;
            }
            if let Some((k_part, v_part)) = rest.split_once('=') {
                let key = k_part.trim().trim_start_matches('$').to_string();
                let val = v_part.trim();
                if val.starts_with('(') && val.contains("..") {
                    // Array header e.g. "(0..31)" -> values follow on subsequent lines
                    current_key = Some(key);
                    in_array = true;
                } else if val.starts_with('<') && !val.ends_with('>') {
                    current_key = Some(key);
                    current_val.push_str(val);
                } else {
                    map.insert(key, clean_bruker_value(val));
                }
            }
        } else if let Some(ref _k) = current_key {
            if !current_val.is_empty() {
                current_val.push(' ');
            }
            current_val.push_str(line);
            if !in_array && line.ends_with('>') {
                let prev = current_key.take().unwrap();
                map.insert(prev, clean_bruker_value(&current_val));
                current_val.clear();
            }
        }
    }

    if let Some(prev) = current_key {
        map.insert(prev, clean_bruker_value(&current_val));
    }
    map
}

fn clean_bruker_value(v: &str) -> String {
    let s = v.trim();
    if s.starts_with('<') && s.ends_with('>') && s.len() >= 2 {
        s[1..s.len() - 1].to_string()
    } else {
        s.to_string()
    }
}

/// Lookup standard Bruker digital filter group delay from `DSPFVS` and `DECIM`
/// when `GRPDLY` is absent or negative.
pub fn lookup_bruker_group_delay(dspfvs: i32, decim: i32) -> Option<f64> {
    // Standard Bruker Avance DSP firmware group-delay tables (points).
    let val = match (dspfvs, decim) {
        (10, 2) => 44.7500,
        (10, 3) => 33.5000,
        (10, 4) => 66.6250,
        (10, 6) => 59.0833,
        (10, 8) => 68.5625,
        (10, 12) => 60.3750,
        (10, 16) => 69.5313,
        (10, 24) => 61.0208,
        (10, 32) => 70.0156,
        (10, 48) => 61.3438,
        (10, 64) => 70.2578,
        (10, 96) => 61.5052,
        (10, 128) => 70.3789,
        (10, 192) => 61.5859,
        (10, 256) => 70.4395,
        (10, 384) => 61.6263,
        (10, 512) => 70.4697,
        (10, 768) => 61.6465,
        (10, 1024) => 70.4849,
        (10, 1536) => 61.6566,
        (10, 2048) => 70.4924,
        (11, 2) => 46.0000,
        (11, 3) => 36.5000,
        (11, 4) => 48.0000,
        (11, 6) => 50.1667,
        (11, 8) => 53.2500,
        (11, 12) => 69.5000,
        (11, 16) => 72.2500,
        (11, 24) => 70.1667,
        (11, 32) => 72.7500,
        (11, 48) => 70.5000,
        (11, 64) => 73.0000,
        (11, 96) => 70.6667,
        (11, 128) => 72.5000,
        (11, 192) => 71.3333,
        (11, 256) => 72.2500,
        (11, 384) => 71.6667,
        (11, 512) => 72.1250,
        (11, 768) => 71.8333,
        (11, 1024) => 72.0625,
        (11, 1536) => 71.9167,
        (11, 2048) => 72.0313,
        (12, 2) => 46.311,
        (12, 3) => 36.530,
        (12, 4) => 47.870,
        (12, 6) => 50.229,
        (12, 8) => 53.289,
        (12, 12) => 69.551,
        (12, 16) => 71.600,
        (12, 24) => 70.184,
        (12, 32) => 72.138,
        (12, 48) => 70.528,
        (12, 64) => 72.348,
        (12, 96) => 70.700,
        (12, 128) => 72.524,
        (12, 192) => 71.333,
        (12, 256) => 72.250,
        (12, 384) => 71.667,
        (12, 512) => 72.125,
        (12, 768) => 71.833,
        (12, 1024) => 72.063,
        (12, 1536) => 71.917,
        (12, 2048) => 72.031,
        (13, 2) => 2.750,
        (13, 3) => 2.833,
        (13, 4) => 2.875,
        (13, 6) => 2.917,
        (13, 8) => 2.938,
        (13, 12) => 2.958,
        (13, 16) => 2.969,
        (13, 24) => 2.979,
        (13, 32) => 2.984,
        (13, 48) => 2.989,
        (13, 64) => 2.992,
        (13, 96) => 2.995,
        _ => return None,
    };
    Some(val)
}

fn bruker_malformed(detail: String) -> NmrIoError {
    NmrIoError::Malformed { format: "Bruker", detail }
}

/// Bytes per stored Bruker value for a `DTYPA` code (0 = `i32`, 1 = `f32`, 2 = `f64`).
fn bruker_word_size(dtypa: i32) -> usize {
    match dtypa { 2 => 8, _ => 4 }
}

fn parse_bruker_usize(map: &BTreeMap<String, String>, key: &str) -> Option<usize> {
    map.get(key).and_then(|s| s.parse::<usize>().ok())
}

/// Load a Bruker TopSpin dataset (1D `fid`, 2D `ser`, or processed `pdata/1/1r`+`1i`).
///
/// Raw files (`fid`/`ser`) are decoded with acquisition parameters: byte order
/// from `BYTORDA` and type from `acqus.DTYPA`, and their axis metadata comes
/// from `acqus`/`acqu2s` only. Processed `1r`/`1i` files use `BYTORDP` and
/// `procs.DTYPA`/`NC_proc` from `procs`. `TD` counts stored real values
/// (real+imaginary), so a 1D FID has `TD/2` complex points; bytes beyond the
/// declared `TD` words are disk padding, not samples. A declared shape whose
/// bytes are missing is an error, never zero-filled.
pub fn load_bruker_tree(tree: &VirtualTree) -> Result<LoadedDataset> {
    let acqus = tree
        .get("acqus")
        .map(parse_bruker_params)
        .unwrap_or_default();
    let acqu2s = tree.get("acqu2s").map(parse_bruker_params);
    let procs = tree.get("procs").or_else(|| tree.get("pdata/1/procs")).map(parse_bruker_params);
    let proc2s = tree.get("proc2s").or_else(|| tree.get("pdata/1/proc2s")).map(parse_bruker_params);

    let title = tree
        .get("pdata/1/title")
        .map(|b| String::from_utf8_lossy(b).trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| tree.root_name.clone());

    // Raw axes come from acquisition parameters only; the processed axis is
    // built inside the `1r` branch from `procs`. Passing `procs` for raw data
    // would leak processed `SW_p`/`OFFSET`/`SF` into a time-domain dataset.
    let raw_axis = build_bruker_axis(&acqus, None);
    let indirect_axis = acqu2s
        .as_ref()
        .map(|a2| build_bruker_axis(a2, None));

    let group_delay = acqus
        .get("GRPDLY")
        .and_then(|s| s.parse::<f64>().ok())
        .filter(|&v| v > 0.0)
        .or_else(|| {
            let dspfvs = acqus.get("DSPFVS")?.parse::<i32>().ok()?;
            let decim = acqus.get("DECIM")?.parse::<i32>().ok()?;
            lookup_bruker_group_delay(dspfvs, decim)
        });

    let num_scans = acqus
        .get("NS")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(1);

    let mut vendor_params = acqus.clone();
    if let Some(p) = &procs {
        for (k, v) in p {
            vendor_params.insert(format!("procs.{k}"), v.clone());
        }
    }

    // `proc2s` is intentionally unused: `ser` is raw, so its axis comes from
    // `acqu2s`, never from processed parameters.
    let _ = proc2s;
    let make_meta = |axis: AxisMeta,
                     indirect_axis: Option<AxisMeta>,
                     group_delay: Option<f64>|
     -> AcquisitionParams {
        AcquisitionParams {
            title: title.clone(),
            format: NmrFormat::Bruker,
            axis,
            indirect_axis,
            group_delay,
            num_scans,
            vendor_params: vendor_params.clone(),
        }
    };

    // 2D raw `ser`. TopSpin pads each FID row to a whole number of 1024-byte
    // blocks; some producers write rows contiguously instead. When `acqu2s.TD`
    // declares the row count, the file length disambiguates the stride: an
    // exact contiguous size means contiguous, otherwise a size covering the
    // padded layout means padded. Anything shorter is incomplete.
    if let Some(ser_bytes) = tree.get("ser") {
        let td_direct = parse_bruker_usize(&acqus, "TD")
            .ok_or_else(|| NmrIoError::MissingParameter("TD in acqus".into()))?;
        if td_direct == 0 || td_direct % 2 != 0 {
            return Err(bruker_malformed(format!(
                "acqus TD={td_direct} is not a positive even real-value count"
            )));
        }
        let cols = td_direct / 2;
        // Raw data: BYTORDA from acqus, never the processed BYTORDP.
        let endian = bruker_endian(&acqus, "BYTORDA");
        let dtypa = bruker_dtypa(&acqus, "DTYPA");
        let word = bruker_word_size(dtypa);
        let row_bytes = td_direct.checked_mul(word).ok_or_else(|| {
            bruker_malformed("TD * word size overflows".to_string())
        })?;
        let padded_stride = row_bytes.div_ceil(1024) * 1024;
        let declared_rows = acqu2s
            .as_ref()
            .and_then(|m| parse_bruker_usize(m, "TD"))
            .filter(|&n| n > 0);
        let (rows, stride) = match declared_rows {
            Some(rows) => {
                let contig = rows.checked_mul(row_bytes).ok_or_else(|| {
                    bruker_malformed("declared ser shape overflows".to_string())
                })?;
                // Last row may omit its trailing block padding.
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
                // No indirect TD declared: infer only when the size fits one
                // layout exactly. TopSpin's padded layout wins when both fit.
                if !ser_bytes.is_empty() && ser_bytes.len() % padded_stride == 0 {
                    (ser_bytes.len() / padded_stride, padded_stride)
                } else if !ser_bytes.is_empty() && ser_bytes.len() % row_bytes == 0 {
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
        let meta = make_meta(raw_axis, indirect_axis, group_delay);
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
        return Ok(LoadedDataset::D2(Signal2D::new(
            rows,
            cols,
            data,
            Domain::Time,
            Domain::Time,
            meta,
        )));
    }

    // 1D raw FID. Only the first TD stored values are samples; trailing
    // bytes are 1024-byte-block disk padding and must not be read as data.
    if let Some(fid_bytes) = tree.get("fid") {
        // Raw data: BYTORDA from acqus, never the processed BYTORDP.
        let endian = bruker_endian(&acqus, "BYTORDA");
        let dtypa = bruker_dtypa(&acqus, "DTYPA");
        let word = bruker_word_size(dtypa);
        let sample_bytes = match parse_bruker_usize(&acqus, "TD") {
            Some(td) => {
                if td == 0 || td % 2 != 0 {
                    return Err(bruker_malformed(format!(
                        "acqus TD={td} is not a positive even real-value count"
                    )));
                }
                let needed = td.checked_mul(word).ok_or_else(|| {
                    bruker_malformed("TD * word size overflows".to_string())
                })?;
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
        let meta = make_meta(raw_axis, None, group_delay);
        let data: Vec<Complex64> = reals
            .chunks_exact(2)
            .map(|p| Complex64::new(p[0], p[1]))
            .collect();
        return Ok(LoadedDataset::D1(Signal1D::new(data, Domain::Time, meta)));
    }

    // 1D processed spectrum (`pdata/1/1r` + optional `1i`). Processed files
    // use BYTORDP/DTYPA/NC_proc from procs and the procs axis (SW_p, SF,
    // OFFSET = ppm of the first processed point; bin spacing is SW/SI,
    // applied by the core axis code). `SI` (when declared) is the number of
    // stored points: trailing words beyond SI are padding, and a short
    // 1r/1i is an error rather than zero-filled. A wholly absent 1i is a
    // legitimately real-only spectrum, so its imaginary part is zero.
    if let Some(r_bytes) = tree.get("pdata/1/1r") {
        let p = procs.as_ref().ok_or_else(|| NmrIoError::MissingFile("pdata/1/procs".into()))?;
        let endian = bruker_endian(p, "BYTORDP");
        let dtypa = bruker_dtypa(p, "DTYPA");
        let nc_proc = p
            .get("NC_proc")
            .and_then(|s| s.parse::<i32>().ok())
            .unwrap_or(0);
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
        let imag_vals = if let Some(i_bytes) = tree.get("pdata/1/1i") {
            let mut v = read_bruker_numbers(i_bytes, endian, dtypa, nc_proc)?;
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
        let proc_axis = build_bruker_axis(&acqus, procs.as_ref());
        let meta = make_meta(proc_axis, None, None);
        let data: Vec<Complex64> = real_vals
            .into_iter()
            .zip(imag_vals)
            .map(|(r, im)| Complex64::new(r, im))
            .collect();
        let mut sig = Signal1D::new(data, Domain::Frequency, meta);
        sig.digital_filter_removed = true;
        return Ok(LoadedDataset::D1(sig));
    }

    Err(NmrIoError::MissingFile("fid, ser, or pdata/1/1r".into()))
}

/// `offset_ppm` is procs `OFFSET` verbatim: the ppm of the first processed
/// point. Consumers derive the remaining points with the physical bin
/// spacing `SW/N` (core `AxisMeta`), not `SW/(N-1)`.
fn build_bruker_axis(acqu: &BTreeMap<String, String>, procs: Option<&BTreeMap<String, String>>) -> AxisMeta {
    let nucleus = acqu
        .get("NUC1")
        .cloned()
        .unwrap_or_else(|| "1H".to_string());
    let sf = procs
        .and_then(|p| p.get("SF"))
        .or_else(|| acqu.get("BF1"))
        .or_else(|| acqu.get("SFO1"))
        .and_then(|s| s.parse::<f64>().ok())
        .filter(|&v| v > 0.0)
        .unwrap_or(500.0);
    let sw_hz = procs
        .and_then(|p| p.get("SW_p"))
        .and_then(|s| s.parse::<f64>().ok())
        .or_else(|| acqu.get("SW_h").and_then(|s| s.parse::<f64>().ok()))
        .or_else(|| acqu.get("SW").and_then(|s| s.parse::<f64>().ok()).map(|ppm| ppm * sf))
        .unwrap_or(6000.0);
    let offset_ppm = procs
        .and_then(|p| p.get("OFFSET"))
        .and_then(|s| s.parse::<f64>().ok());
    let carrier_ppm = acqu
        .get("O1")
        .and_then(|s| s.parse::<f64>().ok())
        .map(|o1_hz| o1_hz / sf)
        .unwrap_or(5.0);
    AxisMeta {
        nucleus,
        spectrometer_freq_mhz: sf,
        spectral_width_hz: sw_hz,
        offset_ppm,
        carrier_ppm,
    }
}

fn bruker_endian(map: &BTreeMap<String, String>, key: &str) -> Endian {
    match map.get(key).and_then(|s| s.parse::<i32>().ok()).unwrap_or(0) {
        1 => Endian::Big,
        _ => Endian::Little,
    }
}

fn bruker_dtypa(map: &BTreeMap<String, String>, key: &str) -> i32 {
    map.get(key).and_then(|s| s.parse::<i32>().ok()).unwrap_or(0)
}

fn read_bruker_numbers(bytes: &[u8], endian: Endian, dtypa: i32, nc_proc: i32) -> Result<Vec<f64>> {
    let word = bruker_word_size(dtypa);
    if bytes.len() % word != 0 {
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
                out.push(reader.read_f64()? * scale);
            }
        }
        1 => {
            let n = bytes.len() / 4;
            out.reserve(n);
            for _ in 0..n {
                out.push(reader.read_f32()? as f64 * scale);
            }
        }
        _ => {
            let n = bytes.len() / 4;
            out.reserve(n);
            for _ in 0..n {
                out.push(reader.read_i32()? as f64 * scale);
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loads_synthetic_bruker_1d_fid_and_group_delay() {
        let mut tree = VirtualTree::new("ethanol_exp");
        let acqus = "\
##TITLE= Ethanol 1H
##$TD= 16
##$BYTORDP= 0
##$DTYPA= 0
##$BF1= 500.0
##$SFO1= 500.0025
##$O1= 2500.0
##$SW_h= 6000.0
##$GRPDLY= 67.98
##$NS= 16
##$NUC1= <1H>
##END=
";
        let mut fid = Vec::new();
        for i in 0..8 {
            fid.extend_from_slice(&((i as i32 + 1) * 100).to_le_bytes());
            fid.extend_from_slice(&((-((i as i32) + 1)) * 50).to_le_bytes());
        }
        tree.insert("acqus", acqus.as_bytes().to_vec());
        tree.insert("fid", fid);

        let ds = load_bruker_tree(&tree).unwrap().into_1d().unwrap();
        assert_eq!(ds.len(), 8);
        assert_eq!(ds.domain, Domain::Time);
        assert_eq!(ds.meta.num_scans, 16);
        assert!((ds.meta.group_delay.unwrap() - 67.98).abs() < 1e-6);
        assert!((ds.data[0].re - 100.0).abs() < 1e-9);
        assert!((ds.data[0].im + 50.0).abs() < 1e-9);
    }

    fn acqus(td: usize, bytorda: i32, bytordp: i32) -> Vec<u8> {
        format!(
            "##$TD= {td}\n##$BYTORDA= {bytorda}\n##$BYTORDP= {bytordp}\n\
             ##$DTYPA= 0\n##$BF1= 500.0\n##$SW_h= 6000.0\n##$NS= 1\n##END=\n"
        )
        .into_bytes()
    }

    fn i32s_be(vals: &[i32]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_be_bytes()).collect()
    }

    fn i32s_le(vals: &[i32]) -> Vec<u8> {
        vals.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    #[test]
    fn raw_fid_uses_bytorda_and_ignores_padding_beyond_td() {
        // BYTORDP says little-endian (0) but raw BYTORDA=1 means big-endian.
        let mut tree = VirtualTree::new("exp");
        tree.insert("acqus", acqus(4, 1, 0));
        // TD=4 real values = 2 complex points; extra words are disk padding.
        let mut fid = i32s_be(&[10, -20, 30, -40]);
        fid.extend_from_slice(&i32s_le(&[9999, 9999]));
        tree.insert("fid", fid);
        let ds = load_bruker_tree(&tree).unwrap().into_1d().unwrap();
        assert_eq!(ds.len(), 2);
        assert_eq!(ds.data[0], Complex64::new(10.0, -20.0));
        assert_eq!(ds.data[1], Complex64::new(30.0, -40.0));
    }

    #[test]
    fn raw_fid_shorter_than_td_is_error_not_truncated() {
        let mut tree = VirtualTree::new("exp");
        tree.insert("acqus", acqus(16, 0, 0));
        tree.insert("fid", i32s_le(&[1, 2, 3, 4]));
        assert!(load_bruker_tree(&tree).is_err());
    }

    fn ser_tree(ser: Vec<u8>, rows: usize) -> VirtualTree {
        let mut tree = VirtualTree::new("exp2d");
        tree.insert("acqus", acqus(4, 0, 1));
        tree.insert(
            "acqu2s",
            format!("##$TD= {rows}\n##$SW_h= 3000.0\n##END=\n").into_bytes(),
        );
        tree.insert("ser", ser);
        tree
    }

    #[test]
    fn ser_padded_to_1024_byte_blocks() {
        // Each row: TD=4 values (16 bytes) + padding with sentinel 777.
        let mut ser = Vec::new();
        for row in [1i32, 2i32] {
            ser.extend_from_slice(&i32s_le(&[row * 10, row * 20, row * 30, row * 40]));
            ser.resize(ser.len() + (1024 - 16), 0);
            // Overwrite first padding word with a sentinel that must be skipped.
            let p = ser.len() - (1024 - 16);
            ser[p..p + 4].copy_from_slice(&777i32.to_le_bytes());
        }
        let ds = match load_bruker_tree(&ser_tree(ser, 2)).unwrap() {
            LoadedDataset::D2(s) => s,
            LoadedDataset::D1(_) => panic!("expected 2D"),
        };
        assert_eq!((ds.rows, ds.cols), (2, 2));
        assert_eq!(ds.data[2], Complex64::new(20.0, 40.0));
    }

    #[test]
    fn ser_contiguous_when_size_is_exact() {
        let ser = i32s_le(&[1, 2, 3, 4, 5, 6, 7, 8]);
        let ds = match load_bruker_tree(&ser_tree(ser, 2)).unwrap() {
            LoadedDataset::D2(s) => s,
            LoadedDataset::D1(_) => panic!("expected 2D"),
        };
        assert_eq!((ds.rows, ds.cols), (2, 2));
        assert_eq!(ds.data[3], Complex64::new(7.0, 8.0));
    }

    #[test]
    fn ser_with_declared_rows_missing_is_error() {
        // Declares 3 rows but carries only 2 contiguous rows of bytes.
        let ser = i32s_le(&[1, 2, 3, 4, 5, 6, 7, 8]);
        assert!(load_bruker_tree(&ser_tree(ser, 3)).is_err());
    }

    #[test]
    fn processed_1r_uses_bytordp_and_short_1i_is_error() {
        let procs = "##$BYTORDP= 1\n##$DTYPA= 0\n##$NC_proc= 0\n\
                     ##$SI= 4\n##$SF= 500.0\n##$SW_p= 6000.0\n##$OFFSET= 12.0\n##END=\n";
        let mut tree = VirtualTree::new("exp");
        tree.insert("acqus", acqus(8, 0, 1));
        tree.insert("pdata/1/procs", procs.as_bytes().to_vec());
        tree.insert("pdata/1/1r", i32s_be(&[1, 2, 3, 4, 999])); // SI=4, extra is padding
        tree.insert("pdata/1/1i", i32s_be(&[10, 20])); // short: must error
        assert!(load_bruker_tree(&tree).is_err());

        tree.insert("pdata/1/1i", i32s_be(&[10, 20, 30, 40]));
        let ds = load_bruker_tree(&tree).unwrap().into_1d().unwrap();
        assert_eq!(ds.len(), 4);
        assert_eq!(ds.data[2], Complex64::new(3.0, 30.0));
        assert_eq!(ds.meta.axis.offset_ppm, Some(12.0));
        assert_eq!(ds.meta.group_delay, None);
    }
}

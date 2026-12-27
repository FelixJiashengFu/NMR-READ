use crate::binread::{BinReader, Endian};
use crate::error::{NmrIoError, Result};
use crate::virtual_fs::{LoadedDataset, VirtualTree};
use nmr_core::{
    AcquisitionParams, AxisMeta, Domain, NmrFormat, Nucleus, QuadratureMode, Signal1D, Signal2D,
    parse_solvent_id,
};
use num_complex::Complex64;
use std::collections::BTreeMap;

/// Status flags in Varian `fid` header.
const S_32: i16 = 0x04;
const S_FLOAT: i16 = 0x08;
const S_SPEC: i16 = 0x02;

fn consume_quoted_strings(
    lines: &[&str],
    mut idx: usize,
    first_rest: &str,
    count: usize,
) -> (Vec<String>, usize) {
    let mut out = Vec::with_capacity(count);
    let mut rest = first_rest;
    while out.len() < count {
        let Some(open) = rest.find('"') else {
            idx += 1;
            if idx >= lines.len() {
                break;
            }
            rest = lines[idx];
            continue;
        };
        let mut s = String::new();
        let mut cur = &rest[open + 1..];
        loop {
            if let Some(close) = find_unescaped_quote(cur) {
                s.push_str(&cur[..close]);
                out.push(s);
                rest = &cur[close + 1..];
                break;
            }
            s.push_str(cur);
            idx += 1;
            if idx >= lines.len() {
                out.push(s);
                rest = "";
                break;
            }
            s.push('\n');
            cur = lines[idx];
        }
    }
    (out, idx + 1)
}

fn find_unescaped_quote(s: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'\\' && i + 1 < bytes.len() {
            i += 2;
            continue;
        }
        if bytes[i] == b'"' {
            return Some(i);
        }
        i += 1;
    }
    None
}

fn consume_enum_section(lines: &[&str], idx: usize, basictype: i32) -> usize {
    if idx >= lines.len() {
        return idx;
    }
    let trimmed = lines[idx].trim();
    let mut parts = trimmed.splitn(2, char::is_whitespace);
    let count = parts
        .next()
        .and_then(|tok| tok.parse::<usize>().ok())
        .unwrap_or(0);
    if count == 0 {
        return idx + 1;
    }
    let rest = parts.next().unwrap_or("");
    if basictype == 2 {
        let (_, next_idx) = consume_quoted_strings(lines, idx, rest, count);
        next_idx
    } else {
        let mut seen = rest.split_whitespace().count();
        let mut cur = idx + 1;
        while seen < count && cur < lines.len() {
            seen += lines[cur].split_whitespace().count();
            cur += 1;
        }
        cur
    }
}

/// Parse Varian/Agilent `procpar` text file into a key-value map.
/// Properly consumes multi-line string arrays, embedded newlines, wrapped numeric arrays,
/// and allowable enum lists without losing synchronization.
pub fn parse_procpar(bytes: &[u8]) -> BTreeMap<String, String> {
    let text = String::from_utf8_lossy(bytes);
    let lines: Vec<&str> = text.lines().collect();
    let mut map = BTreeMap::new();
    let mut i = 0usize;

    while i < lines.len() {
        let header_parts: Vec<&str> = lines[i].split_whitespace().collect();
        // Parameter header lines start with parameter name followed by >= 10 numeric fields.
        if header_parts.len() >= 11 && header_parts[1].parse::<i32>().is_ok() {
            let name = header_parts[0].to_string();
            let basictype: i32 = header_parts[2].parse().unwrap_or(1);
            if i + 1 >= lines.len() {
                break;
            }
            let val_idx = i + 1;
            let val_line = lines[val_idx].trim();
            let mut val_split = val_line.splitn(2, char::is_whitespace);
            let count = val_split
                .next()
                .and_then(|tok| tok.parse::<usize>().ok())
                .unwrap_or(0);
            let rest = val_split.next().unwrap_or("");

            let (parsed_val, enum_idx) = if basictype == 2 {
                if count == 0 {
                    (String::new(), val_idx + 1)
                } else {
                    let (vals, next_idx) = consume_quoted_strings(&lines, val_idx, rest, count);
                    (vals.join(" "), next_idx)
                }
            } else {
                let mut toks: Vec<&str> = rest.split_whitespace().collect();
                let mut cur = val_idx + 1;
                while toks.len() < count && cur < lines.len() {
                    toks.extend(lines[cur].split_whitespace());
                    cur += 1;
                }
                if count > 0 && toks.len() > count {
                    toks.truncate(count);
                }
                (toks.join(" "), cur)
            };

            map.insert(name, parsed_val);
            i = consume_enum_section(&lines, enum_idx, basictype);
            continue;
        }
        i += 1;
    }
    map
}

fn procpar_first_f64(procpar: &BTreeMap<String, String>, key: &str) -> Option<f64> {
    procpar
        .get(key)
        .and_then(|s| s.split_whitespace().next())
        .and_then(|s| s.parse::<f64>().ok())
        .filter(|v| v.is_finite())
}

fn parse_varian_solvent(procpar: &BTreeMap<String, String>) -> Option<String> {
    let raw = procpar.get("solvent")?.trim();
    if raw.is_empty() || raw.eq_ignore_ascii_case("none") || raw.eq_ignore_ascii_case("off") {
        return None;
    }
    Some(
        parse_solvent_id(raw)
            .map(|id| id.display_name().to_string())
            .unwrap_or_else(|| raw.to_string()),
    )
}

fn parse_varian_f1_coef(procpar: &BTreeMap<String, String>) -> Option<[f64; 8]> {
    let raw = procpar.get("f1coef")?;
    let vals: Vec<f64> = raw
        .split(|c: char| c.is_whitespace() || c == ',')
        .filter(|s| !s.is_empty())
        .map(|s| s.parse::<f64>().ok())
        .collect::<Option<Vec<_>>>()?;
    if vals.len() == 8 && vals.iter().all(|v| v.is_finite()) {
        let mut out = [0.0; 8];
        out.copy_from_slice(&vals);
        Some(out)
    } else {
        None
    }
}

fn parse_varian_quadrature(
    procpar: &BTreeMap<String, String>,
) -> (QuadratureMode, Option<[f64; 8]>) {
    let f1_coef = parse_varian_f1_coef(procpar);
    let phase_vals: Vec<i32> = procpar
        .get("phase")
        .or_else(|| procpar.get("phase2"))
        .map(|s| {
            s.split_whitespace()
                .filter_map(|tok| tok.parse::<i32>().ok())
                .collect()
        })
        .unwrap_or_default();

    let mode = if let Some(c) = f1_coef {
        let is_ea = c[0].abs() > 0.0
            && c[1] == 0.0
            && c[2].abs() > 0.0
            && c[3] == 0.0
            && c[4] == 0.0
            && c[5].abs() > 0.0
            && c[6] == 0.0
            && c[7].abs() > 0.0;
        if is_ea {
            QuadratureMode::EchoAntiecho
        } else if c == [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0] {
            QuadratureMode::States
        } else {
            QuadratureMode::Custom(c)
        }
    } else if phase_vals.contains(&3) {
        QuadratureMode::Tppi
    } else if phase_vals.contains(&1) && phase_vals.contains(&2) {
        QuadratureMode::States
    } else if phase_vals == [0] {
        QuadratureMode::Qf
    } else {
        QuadratureMode::Undefined
    };
    (mode, f1_coef)
}

fn build_varian_indirect_axis(
    procpar: &BTreeMap<String, String>,
    sfrq: f64,
    tn: &str,
) -> Option<AxisMeta> {
    let sw1 = procpar_first_f64(procpar, "sw1").filter(|&v| v > 0.0)?;
    let dfrq = procpar_first_f64(procpar, "dfrq").filter(|&v| v > 0.0);
    let reffrq1 = procpar_first_f64(procpar, "reffrq1").filter(|&v| v > 0.0);
    let dn = procpar
        .get("dn")
        .map(|s| s.trim())
        .filter(|s| !s.is_empty());

    let (sf1, carrier_ref_mhz, nucleus) = match (reffrq1, dfrq, dn) {
        (Some(r1), _, _) if (r1 - sfrq).abs() / sfrq < 0.05 => (r1, Some(sfrq), tn.to_string()),
        (Some(r1), Some(df), Some(dn_str)) if (r1 - df).abs() / df < 0.05 => {
            (r1, Some(df), dn_str.to_string())
        }
        (Some(r1), df, dn_opt) => (r1, df, dn_opt.unwrap_or(tn).to_string()),
        (None, Some(df), Some(dn_str)) => (df, Some(df), dn_str.to_string()),
        (None, Some(df), None) => (df, Some(df), tn.to_string()),
        (None, None, dn_opt) => (sfrq, Some(sfrq), dn_opt.unwrap_or(tn).to_string()),
    };

    let rfl1 = procpar_first_f64(procpar, "rfl1");
    let rfp1 = procpar_first_f64(procpar, "rfp1");
    let tof1_or_dof =
        procpar_first_f64(procpar, "tof1").or_else(|| procpar_first_f64(procpar, "dof"));

    let car1_ppm = if rfl1.is_some() || rfp1.is_some() {
        ((sw1 / 2.0) - rfl1.unwrap_or(0.0) + rfp1.unwrap_or(0.0)) / sf1
    } else if let (Some(r1), Some(obs)) = (reffrq1, carrier_ref_mhz)
        && (obs - r1).abs() > 1e-9
    {
        (obs - r1) * 1e6 / r1
    } else if let Some(offset_hz) = tof1_or_dof {
        offset_hz / sf1
    } else if Nucleus::parse(&nucleus) == Nucleus::C13 {
        100.0
    } else {
        5.0
    };

    Some(AxisMeta {
        nucleus,
        spectrometer_freq_mhz: sf1,
        spectral_width_hz: sw1,
        offset_ppm: None,
        carrier_ppm: if car1_ppm.is_finite() { car1_ppm } else { 5.0 },
    })
}

/// When Varian `array = "phase,d2"` stores block-split `(cos[0..ni], sin[0..ni])` rows
/// instead of adjacent `(cos_k, sin_k)` pairs, re-interleave to `(row 2k, row 2k+1)` order.
fn needs_phase_deinterleave(
    procpar: &BTreeMap<String, String>,
    quad_mode: QuadratureMode,
    total_traces: usize,
) -> Option<usize> {
    if !quad_mode.is_hypercomplex_paired() {
        return None;
    }
    let ni = procpar_first_f64(procpar, "ni")
        .filter(|&v| v >= 1.0 && v.fract() == 0.0)
        .map(|v| v as usize)?;
    if total_traces != 2 * ni {
        return None;
    }
    let array = procpar.get("array")?;
    let dims: Vec<&str> = array
        .split(',')
        .map(|s| s.trim().trim_matches(|c| c == '(' || c == ')'))
        .filter(|s| !s.is_empty())
        .collect();
    let pos_phase = dims.iter().position(|&d| d == "phase" || d == "phase2")?;
    let pos_d2 = dims.iter().position(|&d| d == "d2" || d == "ni")?;
    // Rightmost varies fastest in Varian `array`, so `phase` before `d2` means block-split.
    (pos_phase < pos_d2).then_some(ni)
}

struct VarianHeader {
    nblocks: usize,
    ntraces: usize,
    complex_pts: usize,
    total_traces: usize,
    nbheaders: usize,
    status: i16,
}

fn parse_varian_header(fid_bytes: &[u8], r: &mut BinReader<'_>) -> Result<VarianHeader> {
    let malformed = |detail: String| NmrIoError::Malformed {
        format: "Varian",
        detail,
    };
    let nblocks_i = r.read_i32()?;
    let ntraces_i = r.read_i32()?;
    let np_i = r.read_i32()?;
    let ebytes = r.read_i32()?;
    let tbytes = r.read_i32()?;
    let bbytes = r.read_i32()?;
    let _vers_id = r.read_i16()?;
    let status = r.read_i16()?;
    let nbheaders_i = r.read_i32()?;

    if nblocks_i <= 0 || ntraces_i <= 0 {
        return Err(malformed(format!(
            "nblocks={nblocks_i} ntraces={ntraces_i} must be positive"
        )));
    }
    if np_i <= 0 || np_i % 2 != 0 {
        return Err(malformed(format!(
            "np={np_i} must be a positive even real-value count"
        )));
    }
    if ebytes < 0 || tbytes < 0 || bbytes < 0 || nbheaders_i < 0 {
        return Err(malformed(format!(
            "negative header field (ebytes={ebytes} tbytes={tbytes} bbytes={bbytes} nbheaders={nbheaders_i})"
        )));
    }
    let (nblocks, ntraces, np) = (nblocks_i as usize, ntraces_i as usize, np_i as usize);
    let nbheaders = (nbheaders_i as usize).max(1);
    let elem_size: usize = if (status & S_FLOAT) != 0 || (status & S_32) != 0 {
        4
    } else {
        2
    };
    if ebytes != 0 && ebytes as usize != elem_size {
        return Err(malformed(format!(
            "ebytes={ebytes} disagrees with status-derived element size {elem_size}"
        )));
    }
    let trace_bytes = np
        .checked_mul(elem_size)
        .ok_or_else(|| malformed("np * ebytes overflows".to_string()))?;
    if tbytes != 0 && tbytes as usize != trace_bytes {
        return Err(malformed(format!(
            "tbytes={tbytes} disagrees with np*ebytes={trace_bytes}"
        )));
    }
    let block_bytes = nbheaders
        .checked_mul(28)
        .and_then(|h| {
            ntraces
                .checked_mul(trace_bytes)
                .and_then(|t| h.checked_add(t))
        })
        .ok_or_else(|| malformed("block size overflows".to_string()))?;
    if bbytes != 0 && bbytes as usize != block_bytes {
        return Err(malformed(format!(
            "bbytes={bbytes} disagrees with computed block stride {block_bytes}"
        )));
    }
    let required = 32usize
        .checked_add(
            nblocks
                .checked_mul(block_bytes)
                .ok_or_else(|| malformed("declared data size overflows".to_string()))?,
        )
        .ok_or_else(|| malformed("declared data size overflows".to_string()))?;
    if fid_bytes.len() < required {
        return Err(malformed(format!(
            "fid truncated for declared shape: nblocks={nblocks} ntraces={ntraces} np={np} \
             needs {required} bytes, have {}",
            fid_bytes.len()
        )));
    }
    let total_traces = nblocks
        .checked_mul(ntraces)
        .ok_or_else(|| malformed("trace count overflows".to_string()))?;
    Ok(VarianHeader {
        nblocks,
        ntraces,
        complex_pts: np / 2,
        total_traces,
        nbheaders,
        status,
    })
}

/// Load a Varian/Agilent `.fid` directory (`fid` + `procpar`).
pub fn load_varian_tree(tree: &VirtualTree) -> Result<LoadedDataset> {
    let fid_bytes = tree
        .get("fid")
        .ok_or_else(|| NmrIoError::MissingFile("fid".into()))?;
    let procpar = tree.get("procpar").map(parse_procpar).unwrap_or_default();

    let malformed = |detail: String| NmrIoError::Malformed {
        format: "Varian",
        detail,
    };

    let mut r = BinReader::new(fid_bytes, Endian::Big, "Varian");
    let hdr = parse_varian_header(fid_bytes, &mut r)?;
    let (nblocks, ntraces, complex_pts, total_traces, nbheaders, status) = (
        hdr.nblocks,
        hdr.ntraces,
        hdr.complex_pts,
        hdr.total_traces,
        hdr.nbheaders,
        hdr.status,
    );
    let mut all_data = Vec::with_capacity(total_traces * complex_pts);

    for _ in 0..nblocks {
        // Skip block headers (28 bytes each)
        r.skip(nbheaders * 28)?;
        for _ in 0..ntraces {
            for _ in 0..complex_pts {
                let (re, im) = if (status & S_FLOAT) != 0 {
                    let re = r.read_f32()? as f64;
                    let im = r.read_f32()? as f64;
                    if !re.is_finite() || !im.is_finite() {
                        return Err(malformed(
                            "Non-finite float intensity in Varian fid".to_string(),
                        ));
                    }
                    (re, im)
                } else if (status & S_32) != 0 {
                    (r.read_i32()? as f64, r.read_i32()? as f64)
                } else {
                    (r.read_i16()? as f64, r.read_i16()? as f64)
                };
                all_data.push(Complex64::new(re, im));
            }
        }
    }

    let domain = if (status & S_SPEC) != 0 {
        Domain::Frequency
    } else {
        Domain::Time
    };

    let sf = procpar_first_f64(&procpar, "sfrq")
        .filter(|&v| v > 0.0)
        .unwrap_or(500.0);
    let sw = procpar_first_f64(&procpar, "sw").unwrap_or(6000.0);
    let rfp = procpar_first_f64(&procpar, "rfp").unwrap_or(0.0);
    let rfl = procpar_first_f64(&procpar, "rfl").unwrap_or(0.0);
    let car_ppm = ((sw / 2.0) - rfl + rfp) / sf;
    let nucleus = procpar
        .get("tn")
        .filter(|s| !s.is_empty())
        .cloned()
        .unwrap_or_else(|| "1H".to_string());
    let num_scans = procpar
        .get("nt")
        .and_then(|s| s.split_whitespace().next())
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(1);
    let solvent = parse_varian_solvent(&procpar);
    let (quadrature_mode, f1_coef) = if total_traces > 1 {
        parse_varian_quadrature(&procpar)
    } else {
        (QuadratureMode::Undefined, None)
    };
    let indirect_axis = if total_traces > 1 {
        build_varian_indirect_axis(&procpar, sf, &nucleus)
    } else {
        None
    };

    if let Some(ni) = needs_phase_deinterleave(&procpar, quadrature_mode, total_traces) {
        let mut reordered = Vec::with_capacity(all_data.len());
        for k in 0..ni {
            let cos_start = k * complex_pts;
            let sin_start = (ni + k) * complex_pts;
            reordered.extend_from_slice(&all_data[cos_start..cos_start + complex_pts]);
            reordered.extend_from_slice(&all_data[sin_start..sin_start + complex_pts]);
        }
        all_data = reordered;
    }

    let meta = AcquisitionParams {
        title: tree.root_name.clone(),
        format: NmrFormat::Varian,
        axis: AxisMeta {
            nucleus,
            spectrometer_freq_mhz: sf,
            spectral_width_hz: sw,
            offset_ppm: None,
            carrier_ppm: if car_ppm.is_finite() { car_ppm } else { 5.0 },
        },
        indirect_axis,
        group_delay: None,
        num_scans,
        vendor_params: procpar,
        solvent,
        quadrature_mode,
        f1_coef,
        ..Default::default()
    };

    if total_traces > 1 {
        Ok(LoadedDataset::D2(Signal2D::new(
            total_traces,
            complex_pts,
            all_data,
            domain,
            Domain::Time,
            meta,
        )))
    } else {
        Ok(LoadedDataset::D1(Signal1D::new(all_data, domain, meta)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loads_varian_big_endian_float_fid() {
        let mut tree = VirtualTree::new("varian_test.fid");
        let procpar = "\
sfrq 1 1 1e9 0 0 2 1 0 1 64
1 400.13
0
sw 1 1 1e9 0 0 2 1 0 1 64
1 4800.0
0
tn 2 2 0 0 0 2 1 0 1 64
1 \"H1\"
0
";
        let mut fid = Vec::new();
        // 32-byte big-endian file header: nblocks=1, ntraces=1, np=8 (4 complex), ebytes=4, tbytes=32, bbytes=60, vers=1, status=S_FLOAT|0x11, nbheaders=1
        for v in [1i32, 1, 8, 4, 32, 60] {
            fid.extend_from_slice(&v.to_be_bytes());
        }
        fid.extend_from_slice(&1i16.to_be_bytes());
        fid.extend_from_slice(&(S_FLOAT | 0x11).to_be_bytes());
        fid.extend_from_slice(&1i32.to_be_bytes());
        // 28-byte block header
        fid.extend_from_slice(&[0u8; 28]);
        // 4 complex floats
        for i in 0..4 {
            fid.extend_from_slice(&((i as f32) + 1.0).to_be_bytes());
            fid.extend_from_slice(&(-((i as f32) + 0.5)).to_be_bytes());
        }

        tree.insert("procpar", procpar.as_bytes().to_vec());
        tree.insert("fid", fid);

        let ds = load_varian_tree(&tree).unwrap().into_1d().unwrap();
        assert_eq!(ds.len(), 4);
        assert!((ds.meta.axis.spectrometer_freq_mhz - 400.13).abs() < 1e-6);
        assert!((ds.data[2].re - 3.0).abs() < 1e-6);
        assert!((ds.data[2].im + 2.5).abs() < 1e-6);
    }

    fn fid_bytes(nblocks: i32, ntraces: i32, np: i32, blocks_with_data: usize) -> Vec<u8> {
        let mut fid = Vec::new();
        let elem = 4i32; // S_FLOAT storage
        let tbytes = np * elem;
        let bbytes = 28 + ntraces * tbytes;
        for v in [nblocks, ntraces, np, elem, tbytes, bbytes] {
            fid.extend_from_slice(&v.to_be_bytes());
        }
        fid.extend_from_slice(&1i16.to_be_bytes());
        fid.extend_from_slice(&S_FLOAT.to_be_bytes());
        fid.extend_from_slice(&1i32.to_be_bytes()); // nbheaders
        for _ in 0..blocks_with_data {
            fid.extend_from_slice(&[0u8; 28]);
            for _ in 0..(ntraces * np) {
                fid.extend_from_slice(&1.0f32.to_be_bytes());
            }
        }
        fid
    }

    fn tree_with(fid: Vec<u8>) -> VirtualTree {
        let mut tree = VirtualTree::new("v.fid");
        tree.insert("fid", fid);
        tree
    }

    #[test]
    fn varian_truncated_declared_blocks_is_error() {
        // Declares 2 blocks but carries only 1 block of samples.
        assert!(load_varian_tree(&tree_with(fid_bytes(2, 1, 8, 1))).is_err());
        // Negative/zero declared counts must not wrap into huge allocations.
        assert!(load_varian_tree(&tree_with(fid_bytes(-1, 1, 8, 1))).is_err());
        assert!(load_varian_tree(&tree_with(fid_bytes(1, 1, 7, 1))).is_err());
    }

    #[test]
    fn varian_valid_two_blocks_loads_as_2d() {
        let ds = load_varian_tree(&tree_with(fid_bytes(2, 1, 8, 2))).unwrap();
        match ds {
            LoadedDataset::D2(s) => {
                assert_eq!((s.rows, s.cols), (2, 4));
            }
            LoadedDataset::D1(_) => panic!("expected 2D"),
        }
    }

    #[test]
    fn parse_procpar_handles_multiline_string_arrays_and_enums() {
        let procpar = "\
dg 2 2 0 0 0 2 1 0 1 64
3 \"1:ACQUISITION:sfrq:3,tn;\"
\"2:DEC:dfrq:3,dn;\"
\"3:FLAGS:dp,hs;\"
0
note 2 2 0 0 0 2 1 0 1 64
1 \"Line one
Line two\"
2 \"opt1\" \"opt2\"
sw1 1 1 1e9 0 0 2 1 0 1 64
1 25000.0
0
solvent 2 2 0 0 0 2 1 0 1 64
1 \"cdcl3\"
0
";
        let map = parse_procpar(procpar.as_bytes());
        assert!(map["dg"].contains("3:FLAGS:dp,hs;"));
        assert_eq!(map["note"], "Line one\nLine two");
        assert_eq!(map["sw1"], "25000.0");
        assert_eq!(map["solvent"], "cdcl3");
    }

    #[test]
    fn varian_2d_populates_indirect_axis_solvent_quadrature_and_deinterleaves_phase() {
        let procpar = "\
sfrq 1 1 1e9 0 0 2 1 0 1 64
1 500.13
0
sw 1 1 1e9 0 0 2 1 0 1 64
1 6000.0
0
tn 2 2 0 0 0 2 1 0 1 64
1 \"H1\"
0
dfrq 1 1 1e9 0 0 2 1 0 1 64
1 125.77
0
reffrq1 1 1 1e9 0 0 2 1 0 1 64
1 125.757789
0
dn 2 2 0 0 0 2 1 0 1 64
1 \"C13\"
0
sw1 1 1 1e9 0 0 2 1 0 1 64
1 25000.0
0
ni 1 1 1e9 0 0 2 1 0 1 64
1 2
0
phase 1 1 1e9 0 0 2 1 0 1 64
2 1 2
0
array 2 2 0 0 0 2 1 0 1 64
1 \"phase,d2\"
0
f1coef 2 2 0 0 0 2 1 0 1 64
1 \"1 0 -1 0 0 1 0 1\"
0
solvent 2 2 0 0 0 2 1 0 1 64
1 \"dmso\"
0
";
        // Build 4 blocks (ni=2, phase=[1,2] -> block-split: cos0=10, cos1=20, sin0=30, sin1=40)
        let mut fid = Vec::new();
        let (nblocks, ntraces, np) = (4i32, 1i32, 4i32); // 2 complex pts per row
        let tbytes = np * 4;
        let bbytes = 28 + tbytes;
        for v in [nblocks, ntraces, np, 4, tbytes, bbytes] {
            fid.extend_from_slice(&v.to_be_bytes());
        }
        fid.extend_from_slice(&1i16.to_be_bytes());
        fid.extend_from_slice(&S_FLOAT.to_be_bytes());
        fid.extend_from_slice(&1i32.to_be_bytes());
        for tag in [10.0f32, 20.0, 30.0, 40.0] {
            fid.extend_from_slice(&[0u8; 28]);
            for v in [tag, 0.0, tag + 1.0, 0.0] {
                fid.extend_from_slice(&v.to_be_bytes());
            }
        }
        let mut tree = VirtualTree::new("hsqc.fid");
        tree.insert("procpar", procpar.as_bytes().to_vec());
        tree.insert("fid", fid);

        let LoadedDataset::D2(s) = load_varian_tree(&tree).unwrap() else {
            panic!("expected 2D");
        };
        assert_eq!(s.meta.solvent.as_deref(), Some("DMSO-d6"));
        assert_eq!(s.meta.quadrature_mode, QuadratureMode::EchoAntiecho);
        assert_eq!(
            s.meta.f1_coef,
            Some([1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, 1.0])
        );
        let f1 = s.meta.indirect_axis.as_ref().unwrap();
        assert_eq!(f1.nucleus, "C13");
        assert!((f1.spectral_width_hz - 25000.0).abs() < 1e-6);
        assert!((f1.spectrometer_freq_mhz - 125.757789).abs() < 1e-6);
        assert!((f1.carrier_ppm - 97.10).abs() < 0.05);
        // Re-interleaved from [cos0, cos1, sin0, sin1] -> [cos0, sin0, cos1, sin1]
        assert_eq!(s.row(0)[0].re, 10.0);
        assert_eq!(s.row(1)[0].re, 30.0);
        assert_eq!(s.row(2)[0].re, 20.0);
        assert_eq!(s.row(3)[0].re, 40.0);

        // Adjacent array = "d2,phase" keeps row order intact; dof fallback & phase2 TPPI
        let procpar_adj = "\
sfrq 1 1 1e9 0 0 2 1 0 1 64
1 500.0
0
sw 1 1 1e9 0 0 2 1 0 1 64
1 6000.0
0
dfrq 1 1 1e9 0 0 2 1 0 1 64
1 125.0
0
dn 2 2 0 0 0 2 1 0 1 64
1 \"C13\"
0
dof 1 1 1e9 0 0 2 1 0 1 64
1 10000.0
0
sw1 1 1 1e9 0 0 2 1 0 1 64
1 20000.0
0
ni 1 1 1e9 0 0 2 1 0 1 64
1 2
0
phase 1 1 1e9 0 0 2 1 0 1 64
2 1 2
0
array 2 2 0 0 0 2 1 0 1 64
1 \"d2,phase\"
0
";
        let mut tree_adj = tree.clone();
        tree_adj.insert("procpar", procpar_adj.as_bytes().to_vec());
        let LoadedDataset::D2(s_adj) = load_varian_tree(&tree_adj).unwrap() else {
            panic!("expected 2D");
        };
        assert_eq!(s_adj.meta.quadrature_mode, QuadratureMode::States);
        assert!((s_adj.meta.indirect_axis.as_ref().unwrap().carrier_ppm - 80.0).abs() < 1e-6);
        assert_eq!(s_adj.row(0)[0].re, 10.0);
        assert_eq!(s_adj.row(1)[0].re, 20.0);
    }

    #[test]
    fn varian_rejects_non_finite_float_samples() {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut fid = fid_bytes(1, 1, 4, 1);
            let sample_offset = 32 + 28;
            fid[sample_offset..sample_offset + 4].copy_from_slice(&bad.to_be_bytes());
            assert!(load_varian_tree(&tree_with(fid)).is_err());
        }
    }
}

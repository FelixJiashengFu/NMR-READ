use crate::binread::Endian;
use crate::error::{NmrIoError, Result};
use crate::virtual_fs::LoadedDataset;
use nmr_core::{AcquisitionParams, AxisMeta, Domain, NmrFormat, Signal1D, Signal2D};
use num_complex::Complex64;
use std::collections::BTreeMap;

const FDATA_FLOATS: usize = 512;
const FDATA_BYTES: usize = FDATA_FLOATS * 4;

// Key NMRPipe fdata.h indices (verified against fdatap.h)
const IDX_FDMAGIC: usize = 0;
const IDX_FDFLTFORMAT: usize = 1;
const IDX_FDFLTORDER: usize = 2;
const IDX_FDDIMCOUNT: usize = 9;
const IDX_FDF2LABEL: usize = 16;
const IDX_FDF1LABEL: usize = 18;
const IDX_FDDIMORDER1: usize = 24;
const IDX_FDF2QUADFLAG: usize = 56;
const IDX_FDF1QUADFLAG: usize = 55;
const IDX_FDF2CAR: usize = 66;
const IDX_FDF1CAR: usize = 67;
const IDX_FDF2CENTER: usize = 79;
const IDX_FDF1CENTER: usize = 80;
const IDX_FDF2APOD: usize = 95;
const IDX_FDF2FTSIZE: usize = 96;
const IDX_FDREALSIZE: usize = 97;
const IDX_FDF1FTSIZE: usize = 98;
const IDX_FDF2TDSIZE: usize = 386;
const IDX_FDF1TDSIZE: usize = 387;
const IDX_FDF1APOD: usize = 428;
const IDX_FDSIZE: usize = 99;
const IDX_FDF2SW: usize = 100;
const IDX_FDF2ORIG: usize = 101;
const IDX_FDQUADFLAG: usize = 106;
const IDX_FDF2OBS: usize = 119;
const IDX_FDF1OBS: usize = 218;
const IDX_FDSPECNUM: usize = 219;
const IDX_FDF2FTFLAG: usize = 220;
const IDX_FDTRANSPOSED: usize = 221;
const IDX_FDF1FTFLAG: usize = 222;
const IDX_FDF1SW: usize = 229;
const IDX_FDF1ORIG: usize = 249;
const IDX_FDTITLE: usize = 297;

/// IEEE little-endian float marker written by NMRPipe into `FDFLTFORMAT`.
const PIPE_FLTFORMAT_BYTES: [u8; 4] = [0xef, 0xee, 0x6e, 0x4f];

/// Quick heuristic check to tell whether `bytes` starts with a 2048-byte NMRPipe `fdata` header.
pub fn looks_like_nmrpipe(bytes: &[u8]) -> bool {
    if bytes.len() < FDATA_BYTES {
        return false;
    }
    if let Some((endian, fdata)) = detect_pipe_endian(bytes) {
        let _ = endian;
        let ndim = fdata[IDX_FDDIMCOUNT];
        let size = fdata[IDX_FDSIZE];
        (1.0..=4.0).contains(&ndim) && size >= 1.0 && size.fract() == 0.0
    } else {
        false
    }
}

fn detect_pipe_endian(bytes: &[u8]) -> Option<(Endian, [f32; FDATA_FLOATS])> {
    if bytes.len() < FDATA_BYTES {
        return None;
    }
    for endian in [Endian::Little, Endian::Big] {
        let mut fdata = [0f32; FDATA_FLOATS];
        for (i, slot) in fdata.iter_mut().enumerate() {
            let b: [u8; 4] = bytes[i * 4..(i + 1) * 4].try_into().unwrap();
            *slot = match endian {
                Endian::Little => f32::from_le_bytes(b),
                Endian::Big => f32::from_be_bytes(b),
            };
        }
        // Standard NMRPipe magic check: FDMAGIC == 0.0 and FDFLTFORMAT matches magic or FDFLTORDER ~ 2.345
        let magic_ok = fdata[IDX_FDMAGIC] == 0.0
            && (fdata[IDX_FDFLTFORMAT].to_bits() == u32::from_le_bytes(PIPE_FLTFORMAT_BYTES)
                || fdata[IDX_FDFLTFORMAT].to_bits() == u32::from_be_bytes(PIPE_FLTFORMAT_BYTES)
                || fdata[IDX_FDFLTFORMAT] == 0.0
                || (fdata[IDX_FDFLTORDER] - 2.345).abs() < 0.01);
        let ndim = fdata[IDX_FDDIMCOUNT];
        let size = fdata[IDX_FDSIZE];
        if magic_ok && (1.0..=4.0).contains(&ndim) && ndim.fract() == 0.0 && size >= 1.0 {
            return Some((endian, fdata));
        }
    }
    None
}

/// First sampled ppm for an NMRPipe dimension. `ORIG` is the Hz value
/// (absolute, i.e. ppm * OBS) of the *last* sampled point, including a
/// legitimate ORIG of exactly 0. Bins are SW/N Hz wide and descend, so the
/// first sample sits (N-1) bins above ORIG.
fn pipe_first_sample_ppm(orig_hz: f64, sw_hz: f64, obs_mhz: f64, n: usize) -> f64 {
    let n = n.max(1) as f64;
    (orig_hz + sw_hz * (n - 1.0) / n) / obs_mhz
}

fn read_fdata_str(bytes: &[u8], start_idx: usize, count_floats: usize) -> String {
    let start = start_idx * 4;
    let end = (start + count_floats * 4).min(bytes.len());
    let slice = &bytes[start..end];
    let nul = slice.iter().position(|&b| b == 0).unwrap_or(slice.len());
    String::from_utf8_lossy(&slice[..nul]).trim().to_string()
}

/// Load a 1D or 2D NMRPipe binary buffer (`.fid`, `.ft1`, `.ft2`).
pub fn load_nmrpipe_bytes(filename: &str, bytes: &[u8]) -> Result<LoadedDataset> {
    let hdr = validate_pipe_header(bytes)?;
    let meta = build_pipe_meta(filename, bytes, &hdr)?;
    let vals = decode_pipe_payload(&bytes[FDATA_BYTES..], hdr.endian)?;
    if hdr.ndim == 1 {
        unpack_pipe_1d(vals, &hdr, meta)
    } else {
        unpack_pipe_2d(vals, &hdr, meta)
    }
}

struct PipeHeader {
    endian: Endian,
    fdata: [f32; FDATA_FLOATS],
    ndim: usize,
    size: usize,
    specnum: usize,
    f2_quad_real_only: bool,
    f1_quad_real_only: bool,
    transposed: bool,
    f2_ft: bool,
    f1_ft: bool,
}

fn pipe_malformed(detail: impl Into<String>) -> NmrIoError {
    NmrIoError::Malformed {
        format: "NMRPipe",
        detail: detail.into(),
    }
}

fn validate_pipe_header(bytes: &[u8]) -> Result<PipeHeader> {
    let (endian, fdata) = detect_pipe_endian(bytes)
        .ok_or_else(|| pipe_malformed("Invalid or unsupported 2048-byte fdata header"))?;

    let ndim = fdata[IDX_FDDIMCOUNT].round() as usize;
    if ndim > 2 || fdata[IDX_FDSIZE].fract() != 0.0 {
        return Err(pipe_malformed(
            "Expected a 1D or 2D dataset with an integer FDSIZE",
        ));
    }
    let size = fdata[IDX_FDSIZE] as usize;
    let f2_quad_real_only = fdata[IDX_FDF2QUADFLAG] == 1.0;
    let f1_quad_real_only = fdata[IDX_FDF1QUADFLAG] == 1.0;
    let transposed = fdata[IDX_FDTRANSPOSED] == 1.0;
    let f2_ft = fdata[IDX_FDF2FTFLAG] != 0.0;
    let f1_ft = fdata[IDX_FDF1FTFLAG] != 0.0;

    let specnum = fdata[IDX_FDSPECNUM] as usize;
    if ndim == 2 && (specnum == 0 || fdata[IDX_FDSPECNUM].fract() != 0.0) {
        return Err(pipe_malformed(
            "Expected positive integer FDSPECNUM for 2D data",
        ));
    }
    // Standard physical axis order is F2,F1; legacy writers left the order entries zero.
    let order = &fdata[IDX_FDDIMORDER1..IDX_FDDIMORDER1 + 2];
    let expected_order = if transposed { [1.0, 2.0] } else { [2.0, 1.0] };
    if (ndim == 1 && (transposed || (order[0] != 0.0 && order[0] != 2.0)))
        || (ndim == 2 && order != [0.0, 0.0] && order != expected_order)
    {
        return Err(pipe_malformed(
            "Unsupported dimension order in fdata header",
        ));
    }
    if ndim == 2
        && !(if transposed {
            f2_quad_real_only
        } else {
            f1_quad_real_only
        })
    {
        return Err(pipe_malformed(
            "Interleaved indirect quadrature cannot be represented by a single complex matrix",
        ));
    }

    Ok(PipeHeader {
        endian,
        fdata,
        ndim,
        size,
        specnum,
        f2_quad_real_only,
        f1_quad_real_only,
        transposed,
        f2_ft,
        f1_ft,
    })
}

fn build_pipe_meta(filename: &str, bytes: &[u8], hdr: &PipeHeader) -> Result<AcquisitionParams> {
    let fdata = &hdr.fdata;
    let sf2 = fdata[IDX_FDF2OBS] as f64;
    let sw2 = fdata[IDX_FDF2SW] as f64;
    if !sf2.is_finite()
        || sf2 <= 0.0
        || !sw2.is_finite()
        || sw2 <= 0.0
        || !fdata[IDX_FDF2CAR].is_finite()
        || !fdata[IDX_FDF2ORIG].is_finite()
    {
        return Err(pipe_malformed(
            "F2 requires finite OBS, SW, CAR and ORIG with positive OBS and SW.",
        ));
    }
    let car2 = fdata[IDX_FDF2CAR] as f64;
    let orig2 = fdata[IDX_FDF2ORIG] as f64;
    // ORIG is always a real coordinate (last sampled Hz); 0 is legitimate
    // (last sample at 0 ppm) and must not fall back to the carrier guess.
    let n2 = if hdr.transposed {
        hdr.specnum
    } else {
        hdr.size
    };
    let offset2_ppm = hdr
        .f2_ft
        .then(|| pipe_first_sample_ppm(orig2, sw2, sf2, n2));

    let f2_label = read_fdata_str(bytes, IDX_FDF2LABEL, 2);
    let f1_label = read_fdata_str(bytes, IDX_FDF1LABEL, 2);
    let title = read_fdata_str(bytes, IDX_FDTITLE, 15);

    let mut vendor_params = BTreeMap::new();
    vendor_params.insert("FDDIMCOUNT".into(), hdr.ndim.to_string());
    vendor_params.insert("FDSIZE".into(), hdr.size.to_string());
    vendor_params.insert("FDF2SW".into(), sw2.to_string());
    vendor_params.insert("FDF2OBS".into(), sf2.to_string());

    for (label, index) in [
        ("FDF2CENTER", IDX_FDF2CENTER),
        ("FDF2TDSIZE", IDX_FDF2TDSIZE),
        ("FDF2FTSIZE", IDX_FDF2FTSIZE),
        ("FDF2CAR", IDX_FDF2CAR),
        ("FDF2ORIG", IDX_FDF2ORIG),
    ] {
        vendor_params.insert(label.into(), fdata[index].to_string());
    }
    let indirect_axis = if hdr.ndim >= 2 {
        if !fdata[IDX_FDF1OBS].is_finite()
            || !fdata[IDX_FDF1SW].is_finite()
            || !fdata[IDX_FDF1ORIG].is_finite()
            || !fdata[IDX_FDF1CAR].is_finite()
            || ((hdr.transposed || hdr.f1_ft)
                && (fdata[IDX_FDF1SW] <= 0.0 || fdata[IDX_FDF1OBS] <= 0.0))
        {
            return Err(pipe_malformed("F1 has invalid frequency calibration."));
        }
        let sf1 = if fdata[IDX_FDF1OBS] > 0.0 {
            fdata[IDX_FDF1OBS] as f64
        } else {
            sf2
        };
        let sw1 = if fdata[IDX_FDF1SW] > 0.0 {
            fdata[IDX_FDF1SW] as f64
        } else {
            sw2
        };
        let orig1 = fdata[IDX_FDF1ORIG] as f64;
        // Indirect point count is the stored spectrum count for the common
        // real-F1 case; same ORIG = last sampled Hz convention as F2.
        let n1 = if hdr.transposed {
            hdr.size
        } else {
            hdr.specnum
        };
        let first1_ppm = pipe_first_sample_ppm(orig1, sw1, sf1, n1);
        let car1 = fdata[IDX_FDF1CAR] as f64;
        Some(AxisMeta {
            nucleus: if f1_label.is_empty() {
                "1H".into()
            } else {
                f1_label
            },
            spectrometer_freq_mhz: sf1,
            spectral_width_hz: sw1,
            offset_ppm: hdr.f1_ft.then_some(first1_ppm),
            carrier_ppm: car1,
        })
    } else {
        None
    };

    let mut meta = AcquisitionParams {
        title: if title.is_empty() {
            filename.to_string()
        } else {
            title
        },
        format: NmrFormat::NmrPipe,
        axis: AxisMeta {
            nucleus: if f2_label.is_empty() {
                "1H".into()
            } else {
                f2_label
            },
            spectrometer_freq_mhz: sf2,
            spectral_width_hz: sw2,
            offset_ppm: offset2_ppm,
            carrier_ppm: car2,
        },
        indirect_axis,
        group_delay: None,
        num_scans: 1,
        vendor_params,
        ..Default::default()
    };

    if hdr.transposed
        && let Some(indirect) = &mut meta.indirect_axis
    {
        std::mem::swap(&mut meta.axis, indirect);
    }

    Ok(meta)
}

fn decode_pipe_payload(payload: &[u8], endian: Endian) -> Result<Vec<f64>> {
    if !payload.len().is_multiple_of(4) {
        return Err(pipe_malformed(format!(
            "Data payload length {} is not a multiple of 4 bytes (truncated float32)",
            payload.len()
        )));
    }
    let n_floats = payload.len() / 4;
    let mut vals = Vec::with_capacity(n_floats);
    for i in 0..n_floats {
        let b: [u8; 4] = payload[i * 4..(i + 1) * 4].try_into().unwrap();
        let v = match endian {
            Endian::Little => f32::from_le_bytes(b),
            Endian::Big => f32::from_be_bytes(b),
        };
        if !v.is_finite() {
            return Err(pipe_malformed(
                "Non-finite intensity value in NMRPipe payload",
            ));
        }
        vals.push(v as f64);
    }
    Ok(vals)
}

fn unpack_pipe_1d(
    vals: Vec<f64>,
    hdr: &PipeHeader,
    meta: AcquisitionParams,
) -> Result<LoadedDataset> {
    let domain = if hdr.f2_ft {
        Domain::Frequency
    } else {
        Domain::Time
    };
    let multi = if hdr.f2_quad_real_only { 1 } else { 2 };
    let expected = hdr
        .size
        .checked_mul(multi)
        .ok_or_else(|| pipe_malformed("FDSIZE overflow computing expected 1D payload length"))?;
    if vals.len() != expected {
        return Err(pipe_malformed(format!(
            "1D payload has {} floats but header FDSIZE={} with {} float(s) per point requires {expected}; refusing to pad, truncate or reinterpret a partial block",
            vals.len(),
            hdr.size,
            multi
        )));
    }
    let data: Vec<Complex64> = if hdr.f2_quad_real_only {
        vals.into_iter().map(|r| Complex64::new(r, 0.0)).collect()
    } else {
        // NMRPipe unappended format: [Re_0..Re_{N-1}, Im_0..Im_{N-1}]
        (0..hdr.size)
            .map(|i| Complex64::new(vals[i], vals[hdr.size + i]))
            .collect()
    };
    Ok(LoadedDataset::D1(Signal1D::new(data, domain, meta)))
}

fn unpack_pipe_2d(
    vals: Vec<f64>,
    hdr: &PipeHeader,
    meta: AcquisitionParams,
) -> Result<LoadedDataset> {
    let is_real_only =
        (hdr.transposed && hdr.f1_quad_real_only) || (!hdr.transposed && hdr.f2_quad_real_only);
    let multi = if is_real_only { 1 } else { 2 };
    let stride = hdr
        .size
        .checked_mul(multi)
        .ok_or_else(|| pipe_malformed("FDSIZE overflow computing 2D row stride"))?;
    if stride == 0 || !vals.len().is_multiple_of(stride) {
        return Err(pipe_malformed(format!(
            "2D payload has {} floats, not a whole number of rows of {stride} floats (FDSIZE={}); refusing to pad a partial row with zeros",
            vals.len(),
            hdr.size
        )));
    }
    let actual_rows = vals.len() / stride;
    if actual_rows == 0 {
        return Err(pipe_malformed("2D payload contains no data rows"));
    }
    if actual_rows != hdr.specnum {
        return Err(pipe_malformed(format!(
            "Header FDSPECNUM={} stored rows but payload holds {actual_rows} complete rows",
            hdr.specnum
        )));
    }
    let mut data = Vec::with_capacity(actual_rows * hdr.size);
    for r in 0..actual_rows {
        let row_slice = &vals[r * stride..((r + 1) * stride).min(vals.len())];
        if is_real_only {
            for &re in row_slice.iter().take(hdr.size) {
                data.push(Complex64::new(re, 0.0));
            }
        } else {
            for c in 0..hdr.size {
                let re = row_slice.get(c).copied().unwrap_or(0.0);
                let im = row_slice.get(hdr.size + c).copied().unwrap_or(0.0);
                data.push(Complex64::new(re, im));
            }
        }
    }
    let (stored_direct_ft, stored_indirect_ft) = if hdr.transposed {
        (hdr.f1_ft, hdr.f2_ft)
    } else {
        (hdr.f2_ft, hdr.f1_ft)
    };
    Ok(LoadedDataset::D2(Signal2D::new(
        actual_rows,
        hdr.size,
        data,
        if stored_direct_ft {
            Domain::Frequency
        } else {
            Domain::Time
        },
        if stored_indirect_ft {
            Domain::Frequency
        } else {
            Domain::Time
        },
        meta,
    )))
}

// CENTER is the one-based carrier point. A cropped spectrum can have a
// fractional or off-screen carrier, so keep it consistent with the stored
// last point (ORIG), even for odd sizes and an explicit first-point offset.
fn pipe_center(axis: &AxisMeta, n: usize) -> f32 {
    if axis.offset_ppm.is_some() && n > 0 && axis.spectral_width_hz > 0.0 {
        (1.0 + axis.index_to_hz(0, n) / axis.bin_width_hz(n)) as f32
    } else {
        (n / 2 + 1) as f32
    }
}

fn write_sizes(
    h: &mut [f32; FDATA_FLOATS],
    direct: bool,
    domain: Domain,
    n: usize,
    axis: &AxisMeta,
    td: Option<usize>,
) {
    let (center, tdsize, ftsize, apod) = if direct {
        h[IDX_FDREALSIZE] = n as f32;
        (IDX_FDF2CENTER, IDX_FDF2TDSIZE, IDX_FDF2FTSIZE, IDX_FDF2APOD)
    } else {
        (IDX_FDF1CENTER, IDX_FDF1TDSIZE, IDX_FDF1FTSIZE, IDX_FDF1APOD)
    };
    h[center] = pipe_center(axis, n);
    let time_points = td
        .filter(|&x| x > 0)
        .unwrap_or(if domain == Domain::Time { n } else { 0 });
    h[tdsize] = time_points as f32;
    h[apod] = time_points.min(n) as f32;
    if domain == Domain::Frequency {
        h[ftsize] = n as f32;
    }
}

/// Serialize a [`Signal1D`] into standard little-endian NMRPipe format bytes.
pub fn write_nmrpipe_1d(sig: &Signal1D) -> Vec<u8> {
    let mut fdata = [0f32; FDATA_FLOATS];
    fdata[IDX_FDMAGIC] = 0.0;
    fdata[IDX_FDFLTFORMAT] = f32::from_le_bytes(PIPE_FLTFORMAT_BYTES);
    fdata[IDX_FDFLTORDER] = 2.345;
    fdata[IDX_FDDIMCOUNT] = 1.0;
    fdata[IDX_FDDIMORDER1..IDX_FDDIMORDER1 + 4].copy_from_slice(&[2.0, 1.0, 3.0, 4.0]);
    fdata[IDX_FDSIZE] = sig.len() as f32;
    let td = ["NMR_READ_TD_SIZE", "FDF2TDSIZE"].iter().find_map(|key| {
        sig.meta
            .vendor_params
            .get(*key)?
            .parse::<usize>()
            .ok()
            .filter(|&n| n > 0)
    });
    write_sizes(&mut fdata, true, sig.domain, sig.len(), &sig.meta.axis, td);
    fdata[IDX_FDSPECNUM] = 1.0;
    fdata[IDX_FDQUADFLAG] = 0.0;
    fdata[IDX_FDF2QUADFLAG] = 0.0; // complex
    fdata[IDX_FDF2FTFLAG] = if sig.domain == Domain::Frequency {
        1.0
    } else {
        0.0
    };
    fdata[IDX_FDF2SW] = sig.meta.axis.spectral_width_hz as f32;
    fdata[IDX_FDF2OBS] = sig.meta.axis.spectrometer_freq_mhz as f32;
    fdata[IDX_FDF2CAR] = sig.meta.axis.carrier_ppm as f32;
    // ORIG is the last *sampled* point in Hz (ppm * OBS), via index_to_ppm —
    // not the SW-wide right edge one bin beyond the last sample.
    fdata[IDX_FDF2ORIG] = (sig
        .meta
        .axis
        .index_to_ppm(sig.len().saturating_sub(1), sig.len())
        * sig.meta.axis.spectrometer_freq_mhz) as f32;

    let mut out = Vec::with_capacity(FDATA_BYTES + sig.len() * 8);
    for f in fdata {
        out.extend_from_slice(&f.to_le_bytes());
    }
    // Write string fields directly into header bytes
    write_hdr_str(&mut out, IDX_FDF2LABEL, 8, &sig.meta.axis.nucleus);
    write_hdr_str(&mut out, IDX_FDTITLE, 60, &sig.meta.title);

    // Unappended complex layout: Re[0..N], then Im[0..N]
    for c in &sig.data {
        out.extend_from_slice(&(c.re as f32).to_le_bytes());
    }
    for c in &sig.data {
        out.extend_from_slice(&(c.im as f32).to_le_bytes());
    }
    out
}

/// Serialize a 2D [`Signal2D`] into standard little-endian NMRPipe format bytes
/// (2048-byte `fdata` header + row-major 2D plane).
///
/// Writes real-only rows (`FDF2QUADFLAG = 1`) when all imaginary components are zero,
/// and unappended complex rows (`Re[0..cols], Im[0..cols]`, `FDF2QUADFLAG = 0`) otherwise.
/// Round-trips cleanly with [`load_nmrpipe_bytes`].
pub fn write_nmrpipe_2d(sig: &Signal2D) -> Result<Vec<u8>> {
    let malformed = |detail: String| NmrIoError::Malformed {
        format: "NMRPipe",
        detail,
    };
    if sig.rows == 0 || sig.cols == 0 {
        return Err(malformed("Cannot write empty 2D matrix".into()));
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
    if (sig.cols as f32) as usize != sig.cols || (sig.rows as f32) as usize != sig.rows {
        return Err(malformed(
            "2D dimensions cannot be represented exactly in NMRPipe f32 header".into(),
        ));
    }

    let all_real = sig.data.iter().all(|c| c.im == 0.0);
    let f2 = &sig.meta.axis;
    let f1 = sig.meta.indirect_axis.as_ref().unwrap_or(&sig.meta.axis);

    let mut fdata = [0f32; FDATA_FLOATS];
    fdata[IDX_FDMAGIC] = 0.0;
    fdata[IDX_FDFLTFORMAT] = f32::from_le_bytes(PIPE_FLTFORMAT_BYTES);
    fdata[IDX_FDFLTORDER] = 2.345;
    fdata[IDX_FDDIMCOUNT] = 2.0;
    fdata[IDX_FDDIMORDER1..IDX_FDDIMORDER1 + 4].copy_from_slice(&[2.0, 1.0, 3.0, 4.0]);
    fdata[IDX_FDTRANSPOSED] = 0.0;
    fdata[IDX_FDSIZE] = sig.cols as f32;
    write_sizes(&mut fdata, true, sig.f2_domain, sig.cols, f2, None);
    write_sizes(&mut fdata, false, sig.f1_domain, sig.rows, f1, None);
    fdata[IDX_FDSPECNUM] = sig.rows as f32;
    fdata[IDX_FDF1QUADFLAG] = 1.0;
    fdata[IDX_FDF2QUADFLAG] = if all_real { 1.0 } else { 0.0 };
    fdata[IDX_FDQUADFLAG] = if all_real { 1.0 } else { 0.0 };
    fdata[IDX_FDF2FTFLAG] = if sig.f2_domain == Domain::Frequency {
        1.0
    } else {
        0.0
    };
    fdata[IDX_FDF1FTFLAG] = if sig.f1_domain == Domain::Frequency {
        1.0
    } else {
        0.0
    };

    fdata[IDX_FDF2SW] = f2.spectral_width_hz as f32;
    fdata[IDX_FDF2OBS] = f2.spectrometer_freq_mhz as f32;
    fdata[IDX_FDF2CAR] = f2.carrier_ppm as f32;
    fdata[IDX_FDF2ORIG] =
        (f2.index_to_ppm(sig.cols - 1, sig.cols) * f2.spectrometer_freq_mhz) as f32;

    fdata[IDX_FDF1SW] = f1.spectral_width_hz as f32;
    fdata[IDX_FDF1OBS] = f1.spectrometer_freq_mhz as f32;
    fdata[IDX_FDF1CAR] = f1.carrier_ppm as f32;
    fdata[IDX_FDF1ORIG] =
        (f1.index_to_ppm(sig.rows - 1, sig.rows) * f1.spectrometer_freq_mhz) as f32;

    let floats_per_row = if all_real { sig.cols } else { sig.cols * 2 };
    let payload_bytes = sig
        .rows
        .checked_mul(floats_per_row)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| malformed("2D NMRPipe payload size overflows".into()))?;

    let mut out = Vec::with_capacity(FDATA_BYTES + payload_bytes);
    for f in fdata {
        out.extend_from_slice(&f.to_le_bytes());
    }
    write_hdr_str(&mut out, IDX_FDF2LABEL, 8, &f2.nucleus);
    write_hdr_str(&mut out, IDX_FDF1LABEL, 8, &f1.nucleus);
    write_hdr_str(&mut out, IDX_FDTITLE, 60, &sig.meta.title);

    for r in 0..sig.rows {
        let row = sig.row(r);
        for c in row {
            let re = c.re as f32;
            if !c.re.is_finite() || !re.is_finite() {
                return Err(malformed(
                    "Cannot serialize non-finite intensity to NMRPipe 2D".into(),
                ));
            }
            out.extend_from_slice(&re.to_le_bytes());
        }
        if !all_real {
            for c in row {
                let im = c.im as f32;
                if !c.im.is_finite() || !im.is_finite() {
                    return Err(malformed(
                        "Cannot serialize non-finite intensity to NMRPipe 2D".into(),
                    ));
                }
                out.extend_from_slice(&im.to_le_bytes());
            }
        }
    }
    Ok(out)
}

fn write_hdr_str(buf: &mut [u8], idx_float: usize, max_bytes: usize, text: &str) {
    let start = idx_float * 4;
    let raw = text.as_bytes();
    let n = raw.len().min(max_bytes);
    buf[start..start + n].copy_from_slice(&raw[..n]);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pipe_header(endian: Endian, ndim: f32, size: f32, specnum: f32) -> Vec<u8> {
        let mut fdata = [0f32; FDATA_FLOATS];
        fdata[IDX_FDFLTFORMAT] = f32::from_le_bytes(PIPE_FLTFORMAT_BYTES);
        fdata[IDX_FDDIMCOUNT] = ndim;
        fdata[IDX_FDSIZE] = size;
        fdata[IDX_FDSPECNUM] = specnum;
        fdata[IDX_FDF1QUADFLAG] = 1.0; // independent real rows
        fdata[IDX_FDF2SW] = 4000.0;
        fdata[IDX_FDF2OBS] = 400.0;
        fdata[IDX_FDF2FTFLAG] = 1.0;
        let mut out = Vec::new();
        for f in fdata {
            out.extend_from_slice(&match endian {
                Endian::Little => f.to_le_bytes(),
                Endian::Big => f.to_be_bytes(),
            });
        }
        out
    }

    fn push_f32(out: &mut Vec<u8>, endian: Endian, v: f32) {
        out.extend_from_slice(&match endian {
            Endian::Little => v.to_le_bytes(),
            Endian::Big => v.to_be_bytes(),
        });
    }

    #[test]
    fn nmrpipe_1d_missing_imag_block_is_an_error_not_real_only() {
        // Complex 1D with only the Real block present: previously read back
        // as a real-only series, silently fabricating the point pairing.
        let mut bytes = pipe_header(Endian::Little, 1.0, 3.0, 1.0);
        for v in [1.0f32, 2.0, 3.0] {
            push_f32(&mut bytes, Endian::Little, v);
        }
        assert!(load_nmrpipe_bytes("t.ft1", &bytes).is_err());
    }

    #[test]
    fn nmrpipe_1d_extra_floats_are_an_error() {
        let mut bytes = pipe_header(Endian::Little, 1.0, 2.0, 1.0);
        for v in [1.0f32, 2.0, 3.0, 4.0, 5.0] {
            push_f32(&mut bytes, Endian::Little, v);
        }
        assert!(load_nmrpipe_bytes("t.ft1", &bytes).is_err());
    }

    #[test]
    fn nmrpipe_partial_float_at_eof_is_an_error() {
        let meta = AcquisitionParams {
            title: "T".into(),
            ..Default::default()
        };
        let sig = Signal1D::new(vec![Complex64::new(1.0, 2.0)], Domain::Frequency, meta);
        let mut bytes = write_nmrpipe_1d(&sig);
        bytes.push(0xAB); // half of the next float32
        assert!(load_nmrpipe_bytes("t.ft1", &bytes).is_err());
    }

    #[test]
    fn nmrpipe_2d_partial_row_is_an_error() {
        let mut bytes = pipe_header(Endian::Little, 2.0, 4.0, 2.0);
        bytes[IDX_FDF2QUADFLAG * 4..IDX_FDF2QUADFLAG * 4 + 4]
            .copy_from_slice(&1.0f32.to_le_bytes());
        // 2 real rows of 4 expected; supply 4 + 2 floats.
        for v in [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0] {
            push_f32(&mut bytes, Endian::Little, v);
        }
        assert!(load_nmrpipe_bytes("t.ft2", &bytes).is_err());
    }

    #[test]
    fn nmrpipe_2d_complete_real_rows_load_all_rows() {
        let mut bytes = pipe_header(Endian::Little, 2.0, 3.0, 2.0);
        bytes[IDX_FDF2QUADFLAG * 4..IDX_FDF2QUADFLAG * 4 + 4]
            .copy_from_slice(&1.0f32.to_le_bytes());
        bytes[IDX_FDQUADFLAG * 4..IDX_FDQUADFLAG * 4 + 4].copy_from_slice(&1.0f32.to_le_bytes());
        for v in [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0] {
            push_f32(&mut bytes, Endian::Little, v);
        }
        match load_nmrpipe_bytes("t.ft2", &bytes).unwrap() {
            LoadedDataset::D2(s2) => {
                assert_eq!((s2.rows, s2.cols), (2, 3));
                assert!((s2.data[5].re - 6.0).abs() < 1e-9);
            }
            LoadedDataset::D1(_) => panic!("expected 2D dataset"),
        }
    }

    #[test]
    fn nmrpipe_big_endian_magic_detected_without_fltorder() {
        let mut bytes = pipe_header(Endian::Big, 1.0, 2.0, 1.0);
        // Big-endian magic occupies the FDFLTFORMAT slot byte-for-byte.
        bytes[IDX_FDFLTFORMAT * 4..IDX_FDFLTFORMAT * 4 + 4].copy_from_slice(&PIPE_FLTFORMAT_BYTES);
        // FDFLTORDER left at 0.0: detection must not rely on it.
        for v in [1.0f32, 2.0, -3.0, -4.0] {
            push_f32(&mut bytes, Endian::Big, v);
        }
        assert!(looks_like_nmrpipe(&bytes));
        let sig = load_nmrpipe_bytes("t.ft1", &bytes)
            .unwrap()
            .into_1d()
            .unwrap();
        assert!((sig.data[0].re - 1.0).abs() < 1e-9);
        assert!((sig.data[0].im + 3.0).abs() < 1e-9);
        assert!((sig.data[1].im + 4.0).abs() < 1e-9);
    }

    #[test]
    fn nmrpipe_orig_zero_is_last_sample_at_0_ppm() {
        // Oracle header built by hand: N=4, SW=4000 Hz at 400 MHz (1 bin =
        // 2.5 ppm), ORIG=0 means the last sample is at 0 ppm, so samples are
        // 7.5, 5.0, 2.5, 0.0 ppm. ORIG=0 must not be treated as "unset".
        let mut bytes = pipe_header(Endian::Little, 1.0, 4.0, 1.0);
        for v in [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0] {
            push_f32(&mut bytes, Endian::Little, v);
        }
        let sig = load_nmrpipe_bytes("t.ft1", &bytes)
            .unwrap()
            .into_1d()
            .unwrap();
        assert!((sig.meta.axis.offset_ppm.unwrap() - 7.5).abs() < 1e-9);
        // The acquisition carrier is independent of the processed axis origin.
        assert_eq!(sig.meta.axis.carrier_ppm, 0.0);
        // Unappended complex layout: Re block then Im block.
        assert!((sig.data[0].re - 1.0).abs() < 1e-9 && (sig.data[0].im - 5.0).abs() < 1e-9);
        assert!((sig.data[3].re - 4.0).abs() < 1e-9 && (sig.data[3].im - 8.0).abs() < 1e-9);
    }

    #[test]
    fn nmrpipe_2d_complex_rows_are_unappended_per_row() {
        // Oracle bytes: each 3-point row stores Re[3] then Im[3]; stride 6.
        let mut bytes = pipe_header(Endian::Little, 2.0, 3.0, 2.0);
        for v in [
            1.0f32, 2.0, 3.0, 10.0, 20.0, 30.0, 4.0, 5.0, 6.0, 40.0, 50.0, 60.0,
        ] {
            push_f32(&mut bytes, Endian::Little, v);
        }
        match load_nmrpipe_bytes("t.ft2", &bytes).unwrap() {
            LoadedDataset::D2(s2) => {
                assert_eq!((s2.rows, s2.cols), (2, 3));
                assert_eq!((s2.data[0].re, s2.data[0].im), (1.0, 10.0));
                assert_eq!((s2.data[2].re, s2.data[2].im), (3.0, 30.0));
                assert_eq!((s2.data[5].re, s2.data[5].im), (6.0, 60.0));
            }
            LoadedDataset::D1(_) => panic!("expected 2D dataset"),
        }
    }

    #[test]
    fn transposed_axes_follow_stored_columns_and_rows() {
        let mut bytes = pipe_header(Endian::Little, 2.0, 3.0, 2.0);
        for (index, value) in [
            (IDX_FDTRANSPOSED, 1f32),
            (IDX_FDDIMORDER1, 1.),
            (IDX_FDDIMORDER1 + 1, 2.),
            (IDX_FDF1QUADFLAG, 1.),
            (IDX_FDF2QUADFLAG, 1.),
            (IDX_FDF1FTFLAG, 1.),
            (IDX_FDF2FTFLAG, 0.),
            (IDX_FDF1OBS, 100.),
            (IDX_FDF1SW, 600.),
            (IDX_FDF1ORIG, 200.),
        ] {
            bytes[index * 4..index * 4 + 4].copy_from_slice(&value.to_le_bytes());
        }
        for value in 1..=6 {
            push_f32(&mut bytes, Endian::Little, value as f32);
        }
        let LoadedDataset::D2(sig) = load_nmrpipe_bytes("tp.ft2", &bytes).unwrap() else {
            panic!("expected 2D");
        };
        assert_eq!((sig.rows, sig.cols), (2, 3));
        assert_eq!(sig.meta.axis.ppm_axis(sig.cols), [6., 4., 2.]);
        assert_eq!(sig.meta.indirect_axis.unwrap().spectrometer_freq_mhz, 400.);
        assert_eq!(sig.f2_domain, Domain::Frequency);
        assert_eq!(sig.f1_domain, Domain::Time);
        assert_eq!(sig.data[3].re, 4.);
        bytes[IDX_FDF2QUADFLAG * 4..IDX_FDF2QUADFLAG * 4 + 4].copy_from_slice(&0f32.to_le_bytes());
        assert!(load_nmrpipe_bytes("tp-indirect-quadrature.ft2", &bytes).is_err());
    }

    #[test]
    fn pipe_reports_real_grid_and_time_or_transform_sizes() {
        for (n, domain) in [
            (7, Domain::Time),
            (8, Domain::Time),
            (7, Domain::Frequency),
            (8, Domain::Frequency),
        ] {
            let mut sig = Signal1D::new(
                vec![Complex64::default(); n],
                domain,
                AcquisitionParams::default(),
            );
            sig.meta.axis.spectrometer_freq_mhz = 500.0;
            sig.meta.axis.spectral_width_hz = 5000.0;
            sig.meta.axis.carrier_ppm = 4.0;
            sig.meta.axis.offset_ppm = (domain == Domain::Frequency).then_some(9.5);
            let mut bytes = write_nmrpipe_1d(&sig);
            let (_, h) = detect_pipe_endian(&bytes).unwrap();
            assert_eq!(h[IDX_FDREALSIZE], n as f32);
            let (td, ft) = if domain == Domain::Time {
                (n, 0)
            } else {
                (0, n)
            };
            assert_eq!(h[IDX_FDF2TDSIZE], td as f32);
            assert_eq!(h[IDX_FDF2FTSIZE], ft as f32);
            let orig = h[IDX_FDF2CAR] * h[IDX_FDF2OBS]
                - h[IDX_FDF2SW] * (n as f32 - h[IDX_FDF2CENTER]) / n as f32;
            assert!((orig - h[IDX_FDF2ORIG]).abs() < 1e-3);
            let rt = load_nmrpipe_bytes("dim.ft1", &bytes)
                .unwrap()
                .into_1d()
                .unwrap();
            assert_eq!(rt.known_sf_mhz(), Some(500.0));
            bytes[IDX_FDF2OBS * 4..IDX_FDF2OBS * 4 + 4].copy_from_slice(&0f32.to_le_bytes());
            assert!(load_nmrpipe_bytes("unknown.ft1", &bytes).is_err());
        }
    }

    #[test]
    fn write_nmrpipe_orig_is_last_sampled_hz() {
        let mut meta = AcquisitionParams {
            title: "T".into(),
            ..Default::default()
        };
        meta.axis.spectrometer_freq_mhz = 400.0;
        meta.axis.spectral_width_hz = 4000.0;
        meta.axis.offset_ppm = Some(7.5);
        meta.axis.carrier_ppm = 2.5;
        let sig = Signal1D::new(
            (0..4).map(|i| Complex64::new(i as f64, 0.0)).collect(),
            Domain::Frequency,
            meta,
        );
        let bytes = write_nmrpipe_1d(&sig);
        let orig = f32::from_le_bytes(
            bytes[IDX_FDF2ORIG * 4..IDX_FDF2ORIG * 4 + 4]
                .try_into()
                .unwrap(),
        );
        let expected = (sig.meta.axis.index_to_ppm(3, 4) * 400.0) as f32;
        assert!(
            (orig - expected).abs() < 1e-3,
            "ORIG={orig} expected {expected}"
        );
        // And it round-trips back to the same first sampled coordinate.
        let loaded = load_nmrpipe_bytes("t.ft1", &bytes)
            .unwrap()
            .into_1d()
            .unwrap();
        assert!((loaded.meta.axis.offset_ppm.unwrap() - 7.5).abs() < 1e-6);
    }

    #[test]
    fn roundtrip_nmrpipe_axis_offset_preserved() {
        let mut meta = AcquisitionParams {
            title: "Axis".into(),
            ..Default::default()
        };
        meta.axis.spectrometer_freq_mhz = 600.0;
        meta.axis.spectral_width_hz = 7200.0;
        meta.axis.offset_ppm = Some(11.0);
        meta.axis.carrier_ppm = 5.0;
        let sig = Signal1D::new(vec![Complex64::new(1.0, 2.0)], Domain::Frequency, meta);
        let loaded = load_nmrpipe_bytes("t.ft1", &write_nmrpipe_1d(&sig))
            .unwrap()
            .into_1d()
            .unwrap();
        assert!((loaded.meta.axis.left_ppm() - 11.0).abs() < 1e-6);
        assert!((loaded.meta.axis.right_ppm() + 1.0).abs() < 1e-6);
    }

    #[test]
    fn roundtrip_nmrpipe_1d() {
        let meta = AcquisitionParams {
            title: "PipeTest".into(),
            ..Default::default()
        };
        let sig = Signal1D::new(
            vec![
                Complex64::new(1.0, -2.0),
                Complex64::new(3.5, 4.5),
                Complex64::new(-0.25, 0.75),
            ],
            Domain::Frequency,
            meta,
        );
        let bytes = write_nmrpipe_1d(&sig);
        assert!(looks_like_nmrpipe(&bytes));
        let loaded = load_nmrpipe_bytes("test.ft1", &bytes)
            .unwrap()
            .into_1d()
            .unwrap();
        assert_eq!(loaded.len(), 3);
        assert_eq!(loaded.domain, Domain::Frequency);
        assert_eq!(loaded.meta.title, "PipeTest");
        assert!((loaded.data[1].re - 3.5).abs() < 1e-6);
        assert!((loaded.data[1].im - 4.5).abs() < 1e-6);
    }

    #[test]
    fn nmrpipe_non_finite_payload_is_rejected() {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut bytes_1d = pipe_header(Endian::Little, 1.0, 2.0, 1.0);
            for v in [1.0f32, bad, 3.0, 4.0] {
                push_f32(&mut bytes_1d, Endian::Little, v);
            }
            assert!(load_nmrpipe_bytes("bad.fid", &bytes_1d).is_err());

            let mut bytes_2d = pipe_header(Endian::Little, 2.0, 2.0, 2.0);
            bytes_2d[IDX_FDF2QUADFLAG * 4..IDX_FDF2QUADFLAG * 4 + 4]
                .copy_from_slice(&1.0f32.to_le_bytes());
            for v in [1.0f32, 2.0, 3.0, bad] {
                push_f32(&mut bytes_2d, Endian::Little, v);
            }
            assert!(load_nmrpipe_bytes("bad.ft2", &bytes_2d).is_err());
        }
    }

    #[test]
    fn write_nmrpipe_2d_roundtrips_real_and_complex_planes() {
        let meta = AcquisitionParams {
            title: "Pipe2D RT".into(),
            axis: AxisMeta {
                nucleus: "1H".into(),
                spectrometer_freq_mhz: 500.0,
                spectral_width_hz: 5000.0,
                offset_ppm: Some(10.0),
                carrier_ppm: 5.0,
            },
            indirect_axis: Some(AxisMeta {
                nucleus: "13C".into(),
                spectrometer_freq_mhz: 125.0,
                spectral_width_hz: 20000.0,
                offset_ppm: Some(160.0),
                carrier_ppm: 80.0,
            }),
            ..Default::default()
        };

        // 1. Real-only 2D frequency plane
        let real_data: Vec<Complex64> = (0..12)
            .map(|i| Complex64::new((i as f64) * 2.5 - 7.0, 0.0))
            .collect();
        let real_sig = Signal2D::new(
            3,
            4,
            real_data.clone(),
            Domain::Frequency,
            Domain::Frequency,
            meta.clone(),
        );
        let bytes_real = write_nmrpipe_2d(&real_sig).unwrap();
        assert!(looks_like_nmrpipe(&bytes_real));
        assert_eq!(bytes_real.len(), FDATA_BYTES + 12 * 4);
        let LoadedDataset::D2(back_real) = load_nmrpipe_bytes("rt.ft2", &bytes_real).unwrap()
        else {
            panic!("expected 2D");
        };
        assert_eq!((back_real.rows, back_real.cols), (3, 4));
        assert_eq!(back_real.meta.title, "Pipe2D RT");
        assert!((back_real.meta.axis.offset_ppm.unwrap() - 10.0).abs() < 1e-4);
        let f1 = back_real.meta.indirect_axis.as_ref().unwrap();
        assert_eq!(f1.nucleus, "13C");
        assert!((f1.offset_ppm.unwrap() - 160.0).abs() < 1e-3);
        for (g, e) in back_real.data.iter().zip(&real_data) {
            assert!((g.re - e.re).abs() < 1e-5);
            assert_eq!(g.im, 0.0);
        }

        // 2. Complex-F2 2D plane (F2=Freq, F1=Time)
        let cplx_data: Vec<Complex64> = (0..6)
            .map(|i| Complex64::new((i as f64) + 1.0, -((i as f64) * 0.5 + 0.25)))
            .collect();
        let cplx_sig = Signal2D::new(
            2,
            3,
            cplx_data.clone(),
            Domain::Frequency,
            Domain::Time,
            meta,
        );
        let bytes_cplx = write_nmrpipe_2d(&cplx_sig).unwrap();
        assert_eq!(bytes_cplx.len(), FDATA_BYTES + 12 * 4);
        let LoadedDataset::D2(back_cplx) = load_nmrpipe_bytes("rt.ft1", &bytes_cplx).unwrap()
        else {
            panic!("expected 2D");
        };
        assert_eq!(
            (back_cplx.f2_domain, back_cplx.f1_domain),
            (Domain::Frequency, Domain::Time)
        );
        for (g, e) in back_cplx.data.iter().zip(&cplx_data) {
            assert!((g.re - e.re).abs() < 1e-5);
            assert!((g.im - e.im).abs() < 1e-5);
        }

        // Non-finite input must be rejected
        let bad = Signal2D::new(
            1,
            1,
            vec![Complex64::new(f64::INFINITY, 0.0)],
            Domain::Frequency,
            Domain::Frequency,
            AcquisitionParams::default(),
        );
        assert!(write_nmrpipe_2d(&bad).is_err());
    }
}

//! Independent black-box regression tests for the public interchange APIs
//! (`load_from_bytes`, `load_from_virtual_tree`, `VirtualTree`, `archive`,
//! `jcamp`, `pipe`). Fixtures are hand-built text/bytes/zips in this file;
//! only the writer round-trip test uses the crate's own writers.
//!
//! Physical conventions under test (hand-computed expectations below):
//! - DFT spacing `SW / N`: `ppm[i] = first_ppm - i * (SW_ppm / N)`, so the
//!   last sample is `first - (N-1)*SW/N`, one step short of the right edge.
//! - An explicit `offset_ppm` is the ppm of the first sample (index 0).
//! - JCAMP-DX `FIRSTX`/`LASTX` are the X coordinates of the first/last
//!   *samples*, hence `SW_ppm = N * |LASTX - FIRSTX| / (N - 1)`.
//! - FID dwell time is `1 / SW_hz` and `t[i] = i * dwell`.
//! - NMRPipe hand fixture: `ORIG = 2000 Hz`, `SW = 4000 Hz`, `OBS = 400 MHz`,
//!   and `N = 5` give a last sampled ppm of 5 and first sampled ppm of 13.

use nmr_core::{AcquisitionParams, AxisMeta, Domain, NmrFormat, Signal1D};
use nmr_io::archive::load_zip_bytes;
use nmr_io::jcamp::{load_jcamp_str, write_jcamp_dx};
use nmr_io::pipe::{load_nmrpipe_bytes, looks_like_nmrpipe, write_nmrpipe_1d};
use nmr_io::{LoadedDataset, VirtualTree, load_from_bytes, load_from_virtual_tree};
use num_complex::Complex64;

// Shared hand-picked spectra: every point distinct in both parts, with signs
// and fractions, so a swap, reversal, truncation or page mix-up cannot pass.
const EVEN8_RE: [f64; 8] = [3.5, -1.25, 0.5, 12.0, -7.75, 2.0, 0.25, -4.5];
const EVEN8_IM: [f64; 8] = [-2.0, 5.5, -0.75, 1.25, 9.0, -3.5, 6.25, 0.5];
const ODD5_RE: [f64; 5] = [10.5, -3.0, 1.25, 0.0, -8.5];
const ODD5_IM: [f64; 5] = [0.5, 7.25, -2.5, 4.0, -1.75];

fn assert_close(actual: f64, expected: f64, tol: f64, what: &str) {
    assert!(
        (actual - expected).abs() <= tol,
        "{what}: got {actual}, expected {expected} (tol {tol})"
    );
}

fn assert_data(sig: &Signal1D, re: &[f64], im: &[f64], tol: f64) {
    assert_eq!(sig.len(), re.len(), "sample count");
    assert_eq!(im.len(), re.len(), "fixture re/im length mismatch");
    for i in 0..re.len() {
        assert_close(sig.data[i].re, re[i], tol, &format!("real[{i}]"));
        assert_close(sig.data[i].im, im[i], tol, &format!("imag[{i}]"));
    }
}

/// Expected ppm per index, written out by hand in each test.
fn assert_ppm_axis(sig: &Signal1D, expected: &[f64], tol: f64) {
    let n = expected.len();
    assert_eq!(sig.len(), n, "sample count for ppm axis");
    let axis = sig.x_axis_ppm();
    assert_eq!(axis.len(), n, "ppm axis length");
    for i in 0..n {
        assert_close(axis[i], expected[i], tol, &format!("x_axis_ppm[{i}]"));
        assert_close(
            sig.meta.axis.index_to_ppm(i, n),
            expected[i],
            tol,
            &format!("index_to_ppm({i}, {n})"),
        );
    }
}

fn assert_time_axis(sig: &Signal1D, expected: &[f64], tol: f64) {
    let axis = sig.x_axis_time_s();
    assert_eq!(axis.len(), expected.len(), "time axis length");
    for (i, &exp) in expected.iter().enumerate() {
        assert_close(axis[i], exp, tol, &format!("x_axis_time_s[{i}]"));
        assert_close(
            sig.meta.axis.index_to_time_s(i),
            exp,
            tol,
            &format!("index_to_time_s({i})"),
        );
    }
}

fn assert_offset(sig: &Signal1D, expected_first_ppm: f64) {
    let offset = sig
        .meta
        .axis
        .offset_ppm
        .expect("explicit first-sample offset_ppm must be present");
    assert_close(
        offset,
        expected_first_ppm,
        1e-9,
        "offset_ppm (first sample)",
    );
}

/// Build a minimal JCAMP-DX NTUPLES text fixture (AFFN, R page then I page).
/// X labels are correct but informational; three values per line exercise
/// multi-line accumulation and an uneven final chunk.
fn jcamp_fixture(
    first_x: f64,
    last_x: f64,
    sf_mhz: f64,
    xunits: &str,
    data_type: &str,
    re: &[f64],
    im: &[f64],
) -> String {
    assert_eq!(re.len(), im.len());
    let n = re.len();
    let dx = if n > 1 {
        (last_x - first_x) / (n - 1) as f64
    } else {
        0.0
    };
    let mut out = String::new();
    out.push_str("##TITLE= hand fixture\n##JCAMP-DX= 5.00\n");
    out.push_str(&format!("##DATA TYPE= {data_type}\n"));
    out.push_str(&format!("##XUNITS= {xunits}\n"));
    out.push_str("##.OBSERVE NUCLEUS= ^1H\n");
    out.push_str(&format!("##.OBSERVE FREQUENCY= {sf_mhz}\n"));
    out.push_str("##XFACTOR= 1.0\n##YFACTOR= 1.0\n");
    out.push_str(&format!("##FIRSTX= {first_x}\n##LASTX= {last_x}\n"));
    for (page, sym, vals) in [(1usize, "R", re), (2usize, "I", im)] {
        out.push_str(&format!("##PAGE= N={page} SYMBOL= {sym}\n"));
        out.push_str("##XYDATA= (X++(Y..Y))\n");
        for (ci, chunk) in vals.chunks(3).enumerate() {
            let idx = ci * 3;
            out.push_str(&format!("{}", first_x + idx as f64 * dx));
            for v in chunk {
                out.push_str(&format!(" {v}"));
            }
            out.push('\n');
        }
    }
    out.push_str("##END=\n");
    out
}

/// Build a 1D NMRPipe fixture byte by byte: 512 little-endian f32 header
/// slots (standard fdata indices), then the planar payload Re[0..N], Im[0..N].
fn pipe_fixture(
    sw_hz: f64,
    sf_mhz: f64,
    car_ppm: f64,
    orig_hz: f64,
    is_spectrum: bool,
    re: &[f64],
    im: &[f64],
) -> Vec<u8> {
    assert_eq!(re.len(), im.len());
    let n = re.len();
    let mut hdr = [0f32; 512];
    hdr[0] = 0.0; // FDMAGIC
    hdr[1] = f32::from_le_bytes([0xef, 0xee, 0x6e, 0x4f]); // FDFLTFORMAT magic
    hdr[2] = 2.345; // FDFLTORDER
    hdr[9] = 1.0; // FDDIMCOUNT
    hdr[66] = car_ppm as f32; // FDF2CAR (ppm)
    hdr[99] = n as f32; // FDSIZE
    hdr[100] = sw_hz as f32; // FDF2SW (Hz)
    hdr[101] = orig_hz as f32; // FDF2ORIG (Hz)
    hdr[119] = sf_mhz as f32; // FDF2OBS (MHz)
    hdr[219] = 1.0; // FDSPECNUM
    hdr[220] = if is_spectrum { 1.0 } else { 0.0 }; // FDF2FTFLAG
    let mut out = Vec::with_capacity(2048 + n * 8);
    for f in hdr {
        out.extend_from_slice(&f.to_le_bytes());
    }
    // FDF2LABEL at slot 16 (8 bytes): nucleus label.
    out[64..66].copy_from_slice(b"1H");
    for v in re {
        out.extend_from_slice(&(*v as f32).to_le_bytes());
    }
    for v in im {
        out.extend_from_slice(&(*v as f32).to_le_bytes());
    }
    out
}

fn crc32(data: &[u8]) -> u32 {
    let mut crc: u32 = 0xFFFF_FFFF;
    for &b in data {
        crc ^= u32::from(b);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    crc ^ 0xFFFF_FFFF
}

/// Build a minimal stored (uncompressed) ZIP archive with correct CRCs,
/// independently of any writer in the crate under test.
fn zip_fixture(entries: &[(&str, &[u8])]) -> Vec<u8> {
    fn push_u16(out: &mut Vec<u8>, v: u16) {
        out.extend_from_slice(&v.to_le_bytes());
    }
    fn push_u32(out: &mut Vec<u8>, v: u32) {
        out.extend_from_slice(&v.to_le_bytes());
    }
    const DOS_DATE_1980_01_01: u16 = (1 << 5) | 1;
    let mut out = Vec::new();
    let mut central = Vec::new();
    for (name, data) in entries {
        let crc = crc32(data);
        let size = data.len() as u32;
        let local_offset = out.len() as u32;
        push_u32(&mut out, 0x0403_4B50);
        push_u16(&mut out, 20); // version needed
        push_u16(&mut out, 0); // flags
        push_u16(&mut out, 0); // method: stored
        push_u16(&mut out, 0); // mod time
        push_u16(&mut out, DOS_DATE_1980_01_01);
        push_u32(&mut out, crc);
        push_u32(&mut out, size);
        push_u32(&mut out, size);
        push_u16(&mut out, name.len() as u16);
        push_u16(&mut out, 0); // extra len
        out.extend_from_slice(name.as_bytes());
        out.extend_from_slice(data);

        push_u32(&mut central, 0x0201_4B50);
        push_u16(&mut central, 20); // version made by
        push_u16(&mut central, 20); // version needed
        push_u16(&mut central, 0); // flags
        push_u16(&mut central, 0); // method
        push_u16(&mut central, 0); // time
        push_u16(&mut central, DOS_DATE_1980_01_01);
        push_u32(&mut central, crc);
        push_u32(&mut central, size);
        push_u32(&mut central, size);
        push_u16(&mut central, name.len() as u16);
        push_u16(&mut central, 0); // extra
        push_u16(&mut central, 0); // comment
        push_u16(&mut central, 0); // disk
        push_u16(&mut central, 0); // internal attrs
        push_u32(&mut central, 0); // external attrs
        push_u32(&mut central, local_offset);
        central.extend_from_slice(name.as_bytes());
    }
    let cd_offset = out.len() as u32;
    out.extend_from_slice(&central);
    push_u32(&mut out, 0x0605_4B50);
    push_u16(&mut out, 0); // disk
    push_u16(&mut out, 0); // cd disk
    push_u16(&mut out, entries.len() as u16);
    push_u16(&mut out, entries.len() as u16);
    push_u32(&mut out, central.len() as u32);
    push_u32(&mut out, cd_offset);
    push_u16(&mut out, 0); // comment len
    out
}

fn into_1d(ds: LoadedDataset) -> Signal1D {
    ds.into_1d().expect("expected a 1D dataset")
}

#[test]
fn jcamp_even_length_spectrum_matches_hand_axis_and_data() {
    // N=8, FIRSTX=12 LASTX=5 (first/last samples): step -1 ppm,
    // SW = 8 * 1 ppm * 400 MHz = 3200 Hz.
    let text = jcamp_fixture(
        12.0,
        5.0,
        400.0,
        "PPM",
        "NMR SPECTRUM",
        &EVEN8_RE,
        &EVEN8_IM,
    );
    let sig = load_jcamp_str("even8.jdx", &text).expect("JCAMP even spectrum must parse");
    assert_eq!(sig.domain, Domain::Frequency);
    assert_eq!(sig.meta.format, NmrFormat::JcampDx);
    assert_data(&sig, &EVEN8_RE, &EVEN8_IM, 1e-9);
    assert_offset(&sig, 12.0);
    assert_close(sig.meta.axis.spectrometer_freq_mhz, 400.0, 1e-9, "SF MHz");
    assert_close(sig.meta.axis.spectral_width_hz, 3200.0, 1e-6, "SW Hz");
    assert_close(sig.meta.axis.sw_ppm(), 8.0, 1e-9, "SW ppm");
    assert_ppm_axis(&sig, &[12.0, 11.0, 10.0, 9.0, 8.0, 7.0, 6.0, 5.0], 1e-9);
}

#[test]
fn jcamp_odd_length_spectrum_matches_hand_axis_and_data() {
    // N=5, FIRSTX=10 LASTX=2: step -2 ppm, SW = 5 * 2 ppm * 500 MHz = 5000 Hz.
    // Loaded through the generic single-file dispatcher, not the JCAMP entry.
    let text = jcamp_fixture(10.0, 2.0, 500.0, "PPM", "NMR SPECTRUM", &ODD5_RE, &ODD5_IM);
    let sig = into_1d(load_from_bytes("odd5.jdx", text.as_bytes()).expect("dispatch must parse"));
    assert_eq!(sig.domain, Domain::Frequency);
    assert_data(&sig, &ODD5_RE, &ODD5_IM, 1e-9);
    assert_offset(&sig, 10.0);
    assert_close(sig.meta.axis.spectral_width_hz, 5000.0, 1e-6, "SW Hz");
    assert_ppm_axis(&sig, &[10.0, 8.0, 6.0, 4.0, 2.0], 1e-9);
}

#[test]
fn jcamp_fid_dwell_time_and_data() {
    // N=5 FID spanning 0..4 ms: dwell 1 ms, SW = 1 / 0.001 = 1000 Hz.
    let re = [100.0, 40.0, -15.5, 6.25, -2.0];
    let im = [0.0, 20.0, 18.5, -9.0, 3.75];
    let text = jcamp_fixture(0.0, 0.004, 400.0, "SECONDS", "NMR FID", &re, &im);
    let sig = load_jcamp_str("fid5.jdx", &text).expect("JCAMP FID must parse");
    assert_eq!(sig.domain, Domain::Time);
    assert_data(&sig, &re, &im, 1e-9);
    assert_close(
        sig.meta.axis.spectral_width_hz,
        1000.0,
        1e-6,
        "SW Hz from dwell",
    );
    assert_close(sig.meta.axis.dwell_time_s(), 0.001, 1e-12, "dwell s");
    assert_time_axis(&sig, &[0.0, 0.001, 0.002, 0.003, 0.004], 1e-12);
}

#[test]
fn nmrpipe_handbuilt_odd_spectrum_matches_hand_axis_and_data() {
    // ORIG / OBS = 5 ppm is the final bin. Four steps of 2 ppm lead back to 13 ppm.
    let re = [-6.5, 2.25, 11.0, -0.5, 4.75];
    let im = [1.5, -9.25, 3.0, 8.5, -2.25];
    let bytes = pipe_fixture(4000.0, 400.0, 10.0, 2000.0, true, &re, &im);
    assert!(
        looks_like_nmrpipe(&bytes),
        "hand fixture must be recognised"
    );
    let sig = into_1d(load_nmrpipe_bytes("hand5.ft1", &bytes).expect("Pipe spectrum must parse"));
    assert_eq!(sig.domain, Domain::Frequency);
    assert_eq!(sig.meta.format, NmrFormat::NmrPipe);
    assert_data(&sig, &re, &im, 1e-6);
    assert_offset(&sig, 13.0);
    assert_close(sig.meta.axis.spectral_width_hz, 4000.0, 1e-6, "SW Hz");
    assert_close(sig.meta.axis.spectrometer_freq_mhz, 400.0, 1e-6, "SF MHz");
    assert_ppm_axis(&sig, &[13.0, 11.0, 9.0, 7.0, 5.0], 1e-9);
}

#[test]
fn nmrpipe_handbuilt_even_fid_dwell_and_data() {
    // N=6 FID, SW=2000 Hz: dwell 0.5 ms, t = [0, 0.5, ..., 2.5] ms.
    let re = [80.0, -30.0, 12.5, -5.0, 2.25, -1.0];
    let im = [0.0, 15.0, -10.5, 4.5, -2.0, 0.75];
    let bytes = pipe_fixture(2000.0, 500.0, 5.0, 0.0, false, &re, &im);
    let sig = into_1d(load_from_bytes("hand6.fid", &bytes).expect("Pipe FID must parse"));
    assert_eq!(sig.domain, Domain::Time);
    assert_data(&sig, &re, &im, 1e-6);
    assert_close(sig.meta.axis.spectral_width_hz, 2000.0, 1e-6, "SW Hz");
    assert_close(sig.meta.axis.dwell_time_s(), 0.0005, 1e-12, "dwell s");
    assert_time_axis(&sig, &[0.0, 0.0005, 0.001, 0.0015, 0.002, 0.0025], 1e-12);
}

fn make_signal(
    domain: Domain,
    sf_mhz: f64,
    sw_hz: f64,
    offset_ppm: Option<f64>,
    carrier_ppm: f64,
    re: &[f64],
    im: &[f64],
) -> Signal1D {
    assert_eq!(re.len(), im.len());
    let data = re
        .iter()
        .zip(im)
        .map(|(&r, &i)| Complex64::new(r, i))
        .collect();
    let meta = AcquisitionParams {
        title: "roundtrip".to_string(),
        format: NmrFormat::Synthetic,
        axis: AxisMeta {
            nucleus: "1H".to_string(),
            spectrometer_freq_mhz: sf_mhz,
            spectral_width_hz: sw_hz,
            offset_ppm,
            carrier_ppm,
        },
        ..Default::default()
    };
    Signal1D::new(data, domain, meta)
}

#[test]
fn writer_roundtrips_preserve_data_axis_and_dwell() {
    // Even-length spectrum: N=6, SW=2400 Hz at 400 MHz (6 ppm), first
    // sample at 9 ppm, so step -1 ppm and last sample at 4 ppm.
    let re6 = [1.5, -2.5, 3.25, -4.0, 5.75, -6.0];
    let im6 = [-0.5, 2.0, -1.25, 4.5, -3.5, 0.75];
    let spec = make_signal(Domain::Frequency, 400.0, 2400.0, Some(9.0), 6.0, &re6, &im6);
    let axis6 = [9.0, 8.0, 7.0, 6.0, 5.0, 4.0];

    let pipe =
        into_1d(load_nmrpipe_bytes("rt6.ft1", &write_nmrpipe_1d(&spec)).expect("Pipe round-trip"));
    assert_eq!(pipe.domain, Domain::Frequency);
    assert_data(&pipe, &re6, &im6, 1e-6);
    assert_close(pipe.meta.axis.spectral_width_hz, 2400.0, 1e-6, "Pipe SW Hz");
    assert_offset(&pipe, 9.0);
    assert_ppm_axis(&pipe, &axis6, 1e-9);

    let jcamp_text = write_jcamp_dx(&spec);
    let jcamp = load_jcamp_str("rt6.jdx", &jcamp_text).expect("JCAMP round-trip");
    assert_eq!(jcamp.domain, Domain::Frequency);
    assert_data(&jcamp, &re6, &im6, 1e-6);
    assert_close(
        jcamp.meta.axis.spectral_width_hz,
        2400.0,
        1e-6,
        "JCAMP SW Hz",
    );
    assert_offset(&jcamp, 9.0);
    assert_ppm_axis(&jcamp, &axis6, 1e-9);

    // Odd-length FID: N=7, SW=2000 Hz, dwell 0.5 ms, last sample at 3 ms.
    let re7 = [64.0, 32.0, -16.5, 8.25, -4.0, 2.5, -1.25];
    let im7 = [0.0, -12.0, 10.5, -6.0, 3.25, -1.5, 0.5];
    let fid = make_signal(Domain::Time, 400.0, 2000.0, None, 5.0, &re7, &im7);
    let times7 = [0.0, 0.0005, 0.001, 0.0015, 0.002, 0.0025, 0.003];

    let pipe_fid = into_1d(
        load_nmrpipe_bytes("rt7.fid", &write_nmrpipe_1d(&fid)).expect("Pipe FID round-trip"),
    );
    assert_eq!(pipe_fid.domain, Domain::Time);
    assert_data(&pipe_fid, &re7, &im7, 1e-6);
    assert_close(
        pipe_fid.meta.axis.dwell_time_s(),
        0.0005,
        1e-12,
        "Pipe dwell s",
    );
    assert_time_axis(&pipe_fid, &times7, 1e-12);

    let jcamp_fid = load_jcamp_str("rt7.jdx", &write_jcamp_dx(&fid)).expect("JCAMP FID round-trip");
    assert_eq!(jcamp_fid.domain, Domain::Time);
    assert_data(&jcamp_fid, &re7, &im7, 1e-6);
    assert_close(
        jcamp_fid.meta.axis.dwell_time_s(),
        0.0005,
        1e-9,
        "JCAMP dwell s",
    );
    assert_close(
        jcamp_fid.meta.axis.spectral_width_hz,
        2000.0,
        1e-3,
        "JCAMP FID SW Hz",
    );
    assert_time_axis(&jcamp_fid, &times7, 1e-9);
}

#[test]
fn zip_single_file_and_nested_zip_workflows() {
    // Single-file ZIP with a wrapper folder, via the generic dispatcher.
    let jcamp_bytes = jcamp_fixture(
        12.0,
        5.0,
        400.0,
        "PPM",
        "NMR SPECTRUM",
        &EVEN8_RE,
        &EVEN8_IM,
    )
    .into_bytes();
    let zip = zip_fixture(&[("exp/spec.jdx", &jcamp_bytes)]);
    let sig = into_1d(load_from_bytes("exp.zip", &zip).expect("single-file ZIP must load"));
    assert_data(&sig, &EVEN8_RE, &EVEN8_IM, 1e-9);
    assert_ppm_axis(&sig, &[12.0, 11.0, 10.0, 9.0, 8.0, 7.0, 6.0, 5.0], 1e-9);

    // Same archive through VirtualTree::from_zip_bytes + load_from_virtual_tree.
    let tree = VirtualTree::from_zip_bytes("exp.zip", &zip).expect("ZIP must unpack");
    assert!(tree.contains("exp/spec.jdx"), "entry preserved in tree");
    let sig = into_1d(load_from_virtual_tree(&tree).expect("tree must load"));
    assert_data(&sig, &EVEN8_RE, &EVEN8_IM, 1e-9);

    // Nested ZIP-in-ZIP: outer archive holds an inner archive holding a
    // hand-built NMRPipe spectrum (the odd N=5 fixture from above).
    let re5 = [-6.5, 2.25, 11.0, -0.5, 4.75];
    let im5 = [1.5, -9.25, 3.0, 8.5, -2.25];
    let pipe_bytes = pipe_fixture(4000.0, 400.0, 10.0, 2000.0, true, &re5, &im5);
    let inner_zip = zip_fixture(&[("deep/hand5.ft1", &pipe_bytes)]);
    let outer_zip = zip_fixture(&[("bundle/inner.zip", &inner_zip)]);

    let sig = into_1d(load_from_bytes("outer.zip", &outer_zip).expect("nested ZIP must load"));
    assert_data(&sig, &re5, &im5, 1e-6);
    assert_ppm_axis(&sig, &[13.0, 11.0, 9.0, 7.0, 5.0], 1e-9);

    let sig = into_1d(load_zip_bytes("outer.zip", &outer_zip).expect("archive helper must load"));
    assert_data(&sig, &re5, &im5, 1e-6);
    assert_ppm_axis(&sig, &[13.0, 11.0, 9.0, 7.0, 5.0], 1e-9);

    // In-memory tree with a single JCAMP file (directory-style workflow).
    let odd_bytes =
        jcamp_fixture(10.0, 2.0, 500.0, "PPM", "NMR SPECTRUM", &ODD5_RE, &ODD5_IM).into_bytes();
    let mut tree = VirtualTree::new("exp");
    tree.insert("spec.jdx", odd_bytes);
    let sig = into_1d(load_from_virtual_tree(&tree).expect("manual tree must load"));
    assert_data(&sig, &ODD5_RE, &ODD5_IM, 1e-9);
    assert_ppm_axis(&sig, &[10.0, 8.0, 6.0, 4.0, 2.0], 1e-9);
}

#[test]
fn corrupt_or_empty_inputs_are_rejected() {
    let headers_only = "##TITLE= empty\n##JCAMP-DX= 5.00\n##XYDATA= (X++(Y..Y))\n##END=\n";
    assert!(
        load_jcamp_str("empty.jdx", headers_only).is_err(),
        "JCAMP without samples must be rejected"
    );
    assert!(
        load_from_bytes("junk.bin", &[0x00, 0x01, 0x02, b'x']).is_err(),
        "unrecognised bytes must be rejected"
    );
    assert!(
        load_nmrpipe_bytes("short.ft1", &[0u8; 512]).is_err(),
        "truncated NMRPipe header must be rejected"
    );
}

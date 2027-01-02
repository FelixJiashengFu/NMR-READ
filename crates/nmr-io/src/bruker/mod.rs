mod binary;
mod group_delay;
mod params;
mod pseudo_2d;
mod quadrature;

use crate::error::{NmrIoError, Result};
use crate::virtual_fs::{LoadedDataset, VirtualTree};
use nmr_core::{AcquisitionParams, AxisMeta, NmrFormat};
use std::collections::BTreeMap;

pub use group_delay::lookup_bruker_group_delay;
pub use params::parse_bruker_params;
pub use pseudo_2d::{parse_bruker_difflist, parse_bruker_vclist, parse_bruker_vdlist};
pub use quadrature::parse_bruker_nuslist;

use binary::{load_bruker_1r, load_bruker_fid, load_bruker_ser, processed_files, read_2rr};
use params::{build_bruker_axis, parse_bruker_solvent};
use pseudo_2d::parse_bruker_pseudo_2d;
use quadrature::{parse_bruker_nus, parse_bruker_quadrature};

pub(crate) type Params = BTreeMap<String, String>;

pub(crate) fn bruker_malformed(detail: String) -> NmrIoError {
    NmrIoError::Malformed {
        format: "Bruker",
        detail,
    }
}

/// Load a Bruker TopSpin dataset. A raw `ser` or `fid` takes precedence.
/// To open processed `1r` with optional `1i`, or the real plane `2rr`, select
/// the containing `pdata/<procno>` directory or a ZIP of that directory.
///
/// Raw files (`fid`/`ser`) are decoded with acquisition parameters: byte order
/// from `BYTORDA` and type from `acqus.DTYPA`, and their axis metadata comes
/// from `acqus`/`acqu2s` only. Processed files use `BYTORDP`, `DTYPP` and
/// `NC_proc` from `procs`. `TD` counts stored real values
/// (real+imaginary), so a 1D FID has `TD/2` complex points; bytes beyond the
/// declared `TD` words are disk padding, not samples. A declared shape whose
/// bytes are missing is an error, never zero-filled.
pub fn load_bruker_tree(tree: &VirtualTree) -> Result<LoadedDataset> {
    let acqus = tree
        .get("acqus")
        .map(parse_bruker_params)
        .unwrap_or_default();
    let acqu2s = tree.get("acqu2s").map(parse_bruker_params);
    let processed = if tree.contains("ser") || tree.contains("fid") {
        None
    } else {
        Some(processed_files(tree)?)
    };
    let file = |name: &str| match &processed {
        Some(files) => files.get(name).copied(),
        None => tree.get(&format!("pdata/1/{name}")),
    };
    let procs = file("procs").map(parse_bruker_params);
    let proc2s = file("proc2s").map(parse_bruker_params);
    let title = file("title")
        .map(|b| String::from_utf8_lossy(b).trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| tree.root_name.clone());

    let raw_axis = build_bruker_axis(&acqus, None);
    let indirect_axis = acqu2s.as_ref().map(|a2| build_bruker_axis(a2, None));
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
    let solvent = parse_bruker_solvent(&acqus, procs.as_ref());
    let (quadrature_mode, f1_coef) =
        parse_bruker_quadrature(&acqus, acqu2s.as_ref(), procs.as_ref(), proc2s.as_ref());
    let pseudo_2d = parse_bruker_pseudo_2d(tree, &acqus)?;
    let (nus_schedule, nus_full_points) =
        parse_bruker_nus(tree, &acqus, acqu2s.as_ref(), quadrature_mode)?;

    let mut vendor_params = acqus.clone();
    if let Some(p) = &procs {
        for (k, v) in p {
            vendor_params.insert(format!("procs.{k}"), v.clone());
        }
    }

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
            solvent: solvent.clone(),
            quadrature_mode,
            f1_coef,
            nus_schedule: nus_schedule.clone(),
            nus_full_points,
            pseudo_2d: pseudo_2d.clone(),
        }
    };

    if let Some(ser_bytes) = tree.get("ser") {
        let meta = make_meta(raw_axis, indirect_axis, group_delay);
        return load_bruker_ser(ser_bytes, &acqus, acqu2s.as_ref(), meta);
    }
    if let Some(fid_bytes) = tree.get("fid") {
        let meta = make_meta(raw_axis, None, group_delay);
        return load_bruker_fid(fid_bytes, &acqus, meta);
    }

    let p = procs
        .as_ref()
        .ok_or_else(|| NmrIoError::MissingFile("procs".into()))?;
    if let Some(bytes) = file("2rr") {
        let p2 = proc2s
            .as_ref()
            .ok_or_else(|| NmrIoError::MissingFile("proc2s for 2rr".into()))?;
        let meta = make_meta(raw_axis, None, None);
        return read_2rr(bytes, p, p2, meta, acqu2s.as_ref());
    }
    if let Some(r_bytes) = file("1r") {
        let proc_axis = build_bruker_axis(&acqus, procs.as_ref());
        let meta = make_meta(proc_axis, None, None);
        return load_bruker_1r(r_bytes, file("1i"), p, meta);
    }

    Err(NmrIoError::MissingFile("fid, ser, 1r or 2rr".into()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bruker::pseudo_2d::parse_bruker_shape_factor;
    use nmr_core::{Domain, DosySequence, Pseudo2DAxisKind, QuadratureMode};
    use num_complex::Complex64;
    use std::f64::consts::PI;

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
        for i in 0i32..8 {
            fid.extend_from_slice(&((i + 1) * 100).to_le_bytes());
            fid.extend_from_slice(&((-(i + 1)) * 50).to_le_bytes());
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

    #[test]
    fn parses_solvent_fnmode_mc2_and_f1coef() {
        let mut tree = VirtualTree::new("hsqc");
        tree.insert(
            "acqus",
            b"##$TD= 4\n##$BYTORDA= 0\n##$DTYPA= 0\n##$BF1= 500.0\n##$SW_h= 6000.0\n\
              ##$SOLVENT= <MeOD>\n##END=\n"
                .to_vec(),
        );
        tree.insert(
            "acqu2s",
            b"##$TD= 2\n##$SW_h= 20000.0\n##$FnMODE= 6\n##$F1COEF= <1 0 -1 0 0 1 0 1>\n##END=\n"
                .to_vec(),
        );
        tree.insert("ser", i32s_le(&[1, 2, 3, 4, 5, 6, 7, 8]));
        let LoadedDataset::D2(sig) = load_bruker_tree(&tree).unwrap() else {
            panic!("expected 2D");
        };
        assert_eq!(sig.meta.solvent.as_deref(), Some("CD3OD"));
        assert_eq!(sig.meta.quadrature_mode, QuadratureMode::EchoAntiecho);
        assert_eq!(
            sig.meta.f1_coef,
            Some([1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, 1.0])
        );

        // Fallback to proc2s MC2 when FnMODE == 0
        tree.insert(
            "acqu2s",
            b"##$TD= 2\n##$SW_h= 20000.0\n##$FnMODE= 0\n##END=\n".to_vec(),
        );
        tree.insert("pdata/1/proc2s", b"##$MC2= 4\n##END=\n".to_vec());
        let LoadedDataset::D2(sig2) = load_bruker_tree(&tree).unwrap() else {
            panic!("expected 2D");
        };
        assert_eq!(sig2.meta.quadrature_mode, QuadratureMode::StatesTppi);
    }

    #[test]
    fn parses_nuslist_zero_based_and_legacy_one_based() {
        let mut tree = VirtualTree::new("nus_exp");
        tree.insert(
            "acqus",
            b"##$TD= 4\n##$BYTORDA= 0\n##$DTYPA= 0\n##$BF1= 500.0\n##$SW_h= 6000.0\n\
              ##$FnTYPE= 2\n##$NusPOINTS= 4\n##$NusTD= 32\n##END=\n"
                .to_vec(),
        );
        tree.insert(
            "acqu2s",
            b"##$TD= 2\n##$SW_h= 10000.0\n##$FnMODE= 5\n##END=\n".to_vec(),
        );
        tree.insert(
            "nuslist",
            b"# comment line\n\n0 # first increment\n2\n7\n15\n".to_vec(),
        );
        tree.insert("ser", i32s_le(&[1, 2, 3, 4, 5, 6, 7, 8]));
        let LoadedDataset::D2(sig) = load_bruker_tree(&tree).unwrap() else {
            panic!("expected 2D");
        };
        assert_eq!(sig.meta.nus_schedule.as_deref(), Some(&[0, 2, 7, 15][..]));
        assert_eq!(sig.meta.nus_full_points, Some(16));

        // Legacy 1-based nuslist spanning 1..=16 auto-converts to 0..=15
        tree.insert("nuslist", b"# 1-based schedule\n1\n3\n8\n16\n".to_vec());
        let LoadedDataset::D2(sig1) = load_bruker_tree(&tree).unwrap() else {
            panic!("expected 2D");
        };
        assert_eq!(sig1.meta.nus_schedule.as_deref(), Some(&[0, 2, 7, 15][..]));
        assert_eq!(sig1.meta.nus_full_points, Some(16));
    }

    #[test]
    fn parses_vdlist_vclist_and_difflist_with_dosy_params() {
        let vd = parse_bruker_vdlist(b"# variable delays\n\n10u\n500us\n25m\n100ms\n1.5s\n2.0\n")
            .unwrap();
        assert_eq!(vd.len(), 6);
        assert!((vd[0] - 10e-6).abs() < 1e-12);
        assert!((vd[1] - 500e-6).abs() < 1e-12);
        assert!((vd[2] - 25e-3).abs() < 1e-12);
        assert!((vd[3] - 100e-3).abs() < 1e-12);
        assert!((vd[4] - 1.5).abs() < 1e-12);
        assert!((vd[5] - 2.0).abs() < 1e-12);

        let mut d_vals = vec!["0"; 21];
        d_vals[16] = "0.0002";
        d_vals[20] = "0.001"; // 1 ms
        let mut p_vals = vec!["0"; 31];
        p_vals[1] = "10.0"; // 10 us
        p_vals[2] = "20.0"; // 20 us
        p_vals[30] = "1500.0"; // 1.5 ms
        let acqus_txt = format!(
            "##$D= (0..20)\n{}\n##$P= (0..30)\n{}\n##$GPNAM6= <SMSQ10.100>\n\
             ##$PULPROG= <ledbpgp2s>\n##$NUC1= <1H>\n##END=\n",
            d_vals.join(" "),
            p_vals.join(" ")
        );
        let acqus_map = parse_bruker_params(acqus_txt.as_bytes());
        let vc = parse_bruker_vclist(b"# loops\n2\n4\n10\n", &acqus_map).unwrap();
        assert_eq!(vc.kind, Pseudo2DAxisKind::DelayS);
        // echo = 2 * 0.001 + 20e-6 = 0.00202 s
        assert!((vc.values[0] - 0.00404).abs() < 1e-12);
        assert!((vc.values[2] - 0.0202).abs() < 1e-12);

        // Without D[20], vclist falls back to raw LoopCount
        let vc_raw = parse_bruker_vclist(b"2\n4\n", &BTreeMap::new()).unwrap();
        assert_eq!(vc_raw.kind, Pseudo2DAxisKind::LoopCount);
        assert_eq!(vc_raw.values, vec![2.0, 4.0]);

        let diff = parse_bruker_difflist(b"5.0\n25.0 G/cm\n0.5 T/m\n50%\n", &acqus_map).unwrap();
        assert_eq!(diff.kind, Pseudo2DAxisKind::GradientTm);
        assert!((diff.values[0] - 0.05).abs() < 1e-12);
        assert!((diff.values[1] - 0.25).abs() < 1e-12);
        assert!((diff.values[2] - 0.50).abs() < 1e-12);
        assert!((diff.values[3] - 0.2675).abs() < 1e-12);
        assert!((diff.little_delta_s.unwrap() - 0.003).abs() < 1e-12); // bipolar 2 * 1.5ms
        assert!((diff.big_delta_s.unwrap() - 0.001).abs() < 1e-12);
        assert!((diff.tau_s.unwrap() - 0.00022).abs() < 1e-12); // 200us + 2*10us
        assert!((diff.gradient_shape_factor - 0.9).abs() < 1e-12);
        assert_eq!(diff.dosy_sequence, Some(DosySequence::BipolarLed));
        assert!((diff.gamma_rad_s_t.unwrap() - 2.675_221_874_4e8).abs() < 1.0);

        // SINE.100 and RECT shape factors
        let sine_map = parse_bruker_params(b"##$GPNAM6= <SINE.100>\n##END=\n");
        assert!((parse_bruker_shape_factor(&sine_map) - (2.0 / PI)).abs() < 1e-12);
        let rect_map = parse_bruker_params(b"##$GPNAM6= <RECT>\n##END=\n");
        assert!((parse_bruker_shape_factor(&rect_map) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn pseudo_2d_2rr_and_ser_succeed_while_corrupt_non_pseudo_2rr_fails() {
        let procs = "##$SI= 4\n##$XDIM= 4\n##$AXNUC= <1H>\n##$SF= 500\n##$SW_p= 5000\n\
                     ##$OFFSET= 10.0\n##$BYTORDP= 0\n##$DTYPP= 0\n##$NC_proc= 0\n##END=\n";
        let proc2s = "##$SI= 2\n##$XDIM= 2\n##$FT_mod= 0\n##$AXUNIT= <s>\n##END=\n";
        let mut tree = VirtualTree::new("t1_pseudo");
        tree.insert("pdata/1/procs", procs.as_bytes().to_vec());
        tree.insert("pdata/1/proc2s", proc2s.as_bytes().to_vec());
        tree.insert("pdata/1/2rr", i32s_le(&[1, 2, 3, 4, 5, 6, 7, 8]));

        // Without vdlist/vclist/difflist, non-frequency proc2s must be rejected!
        assert!(load_bruker_tree(&tree).is_err());

        // With vdlist present, pseudo-2D 2rr loads cleanly with F2=Frequency, F1=Time.
        tree.insert("vdlist", b"0.05s\n1.0s\n".to_vec());
        let LoadedDataset::D2(sig) = load_bruker_tree(&tree).unwrap() else {
            panic!("expected pseudo-2D Signal2D");
        };
        assert_eq!((sig.rows, sig.cols), (2, 4));
        assert_eq!(sig.f2_domain, Domain::Frequency);
        assert_eq!(sig.f1_domain, Domain::Time);
        assert!(sig.meta.indirect_axis.is_none());
        let p2d = sig.meta.pseudo_2d.as_ref().unwrap();
        assert_eq!(p2d.kind, Pseudo2DAxisKind::DelayS);
        assert_eq!(p2d.values, vec![0.05, 1.0]);

        // Pseudo-2D raw `ser` without acqu2s infers rows from vdlist and preserves pseudo_2d.
        let mut ser_tree = VirtualTree::new("t1_ser");
        ser_tree.insert("acqus", acqus(4, 0, 0));
        ser_tree.insert("vdlist", b"0.05s\n1.0s\n".to_vec());
        ser_tree.insert("ser", i32s_le(&[1, 2, 3, 4, 5, 6, 7, 8]));
        let LoadedDataset::D2(ser_sig) = load_bruker_tree(&ser_tree).unwrap() else {
            panic!("expected pseudo-2D ser Signal2D");
        };
        assert_eq!((ser_sig.rows, ser_sig.cols), (2, 2));
        assert_eq!(ser_sig.f2_domain, Domain::Time);
        assert_eq!(ser_sig.f1_domain, Domain::Time);
        assert_eq!(
            ser_sig.meta.pseudo_2d.as_ref().unwrap().values,
            vec![0.05, 1.0]
        );
    }

    #[test]
    fn non_finite_bruker_float_samples_are_rejected() {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut tree = VirtualTree::new("bad_fid");
            tree.insert(
                "acqus",
                b"##$TD= 4\n##$BYTORDA= 0\n##$DTYPA= 1\n##$BF1= 500\n##$SW_h= 6000\n##END=\n"
                    .to_vec(),
            );
            let bytes: Vec<u8> = [1.0f32, bad, 2.0, 3.0]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect();
            tree.insert("fid", bytes);
            assert!(load_bruker_tree(&tree).is_err());
        }
        // f64 in processed 1r
        let mut tree = VirtualTree::new("bad_1r");
        tree.insert(
            "procs",
            b"##$SI= 2\n##$BYTORDP= 0\n##$DTYPP= 2\n##$NC_proc= 0\n##END=\n".to_vec(),
        );
        let bytes: Vec<u8> = [1.0f64, f64::NAN]
            .into_iter()
            .flat_map(f64::to_le_bytes)
            .collect();
        tree.insert("1r", bytes);
        assert!(load_bruker_tree(&tree).is_err());
    }
}

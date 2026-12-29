use nmr_core::{AcquisitionParams, AxisMeta, Domain, NmrFormat, Signal1D};
use nmr_dsp::{
    SyntheticPreset, fft_1d, generate_synthetic_2d_cosy, generate_synthetic_fid,
    generate_synthetic_states_tppi_2d, zero_fill,
};
use nmr_io::{export_axis_csv, write_nmrpipe_1d, write_nmrpipe_2d};
use std::{
    fs,
    path::PathBuf,
    process::{Command, Output},
};

struct CliFixture(PathBuf);

impl CliFixture {
    fn new(label: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("nmr-cli-v03-{}-{label}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn run(&self, args: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_nmr-read"))
            .current_dir(&self.0)
            .args(args)
            .output()
            .unwrap()
    }

    fn run_ok(&self, args: &[&str]) -> Output {
        let out = self.run(args);
        assert!(
            out.status.success(),
            "Command failed: {args:?}\nstderr:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
        out
    }

    fn write_ethanol_fid(&self, name: &str) {
        let fid =
            generate_synthetic_fid(SyntheticPreset::Ethanol, 1024, 500.0, 10.0, 5.0, 0.005, 7);
        fs::write(self.0.join(name), write_nmrpipe_1d(&fid)).unwrap();
    }

    fn write_ethanol_spec(&self, name: &str) {
        let fid = generate_synthetic_fid(SyntheticPreset::Ethanol, 512, 500.0, 10.0, 5.0, 0.002, 7);
        let zf = zero_fill(&fid, 0, 2);
        let spec = fft_1d(&zf, true);
        fs::write(self.0.join(name), export_axis_csv(&spec)).unwrap();
    }

    fn write_lorentzian_spec(&self, name: &str, peaks: &[(f64, f64, f64)]) {
        let n = 2048usize;
        let meta = AcquisitionParams {
            title: name.into(),
            format: NmrFormat::Synthetic,
            axis: AxisMeta {
                nucleus: "1H".into(),
                spectrometer_freq_mhz: 500.0,
                spectral_width_hz: 5000.0,
                offset_ppm: Some(10.0),
                carrier_ppm: 5.0,
            },
            ..Default::default()
        };
        let xs = meta.axis.ppm_axis(n);
        let mut sig = Signal1D::new(vec![Default::default(); n], Domain::Frequency, meta);
        for (slot, &ppm) in sig.data.iter_mut().zip(&xs) {
            let mut sum = 0.0;
            for &(center, amp, fwhm) in peaks {
                let u = 2.0 * (ppm - center) / fwhm;
                sum += amp / (1.0 + u * u);
            }
            slot.re = sum;
        }
        fs::write(self.0.join(name), export_axis_csv(&sig)).unwrap();
    }
}

impl Drop for CliFixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn process_v03_flags_lp_windows_hilbert_baseline_and_svg() {
    let f = CliFixture::new("process");
    f.write_ethanol_fid("eth.fid");
    f.run_ok(&[
        "process",
        "eth.fid",
        "--window",
        "qsine",
        "--ssb",
        "2.0",
        "--lp-method",
        "burg",
        "--lp-direction",
        "forward",
        "--lp-order",
        "8",
        "--lp-predict",
        "16",
        "--zf-target",
        "2048",
        "--fft",
        "--phi0",
        "0",
        "--phi1",
        "0",
        "--pivot-ppm",
        "5.0",
        "--baseline-method",
        "airpls",
        "--baseline-lambda",
        "1e5",
        "--sg-window",
        "5",
        "--axis-csv",
        "--out-csv",
        "proc.csv",
        "--out-svg",
        "proc.svg",
    ]);
    let svg = fs::read_to_string(f.0.join("proc.svg")).unwrap();
    assert!(svg.starts_with("<svg "));
    assert!(svg.contains("</svg>"));

    // Hilbert + Bernstein + Whittaker solvent suppression + IFFT on real-only spectrum
    f.write_ethanol_spec("eth.csv");
    f.run_ok(&[
        "process",
        "eth.csv",
        "--hilbert",
        "--phi0",
        "5",
        "--suppress-solvent",
        "whittaker",
        "--solvent-ppm",
        "4.79",
        "--solvent-width",
        "0.1",
        "--baseline-method",
        "bernstein",
        "--bernstein-degree",
        "3",
        "--ifft",
        "--out-csv",
        "back_fid.csv",
    ]);
    let back = nmr_io::load_from_path(f.0.join("back_fid.csv"))
        .unwrap()
        .into_1d()
        .unwrap();
    assert_eq!(back.domain, Domain::Time);
}

#[test]
fn convert_2d_pipe2d_and_ucsf_roundtrip() {
    let f = CliFixture::new("convert2d");
    let raw2d = generate_synthetic_2d_cosy(16, 16, 0.0, 42);
    let freq2d = nmr_dsp::fft_2d(&raw2d, true);
    fs::write(f.0.join("cosy.ft2"), write_nmrpipe_2d(&freq2d).unwrap()).unwrap();

    f.run_ok(&["convert", "cosy.ft2", "--to", "pipe2d", "-o", "copy.ft2"]);
    f.run_ok(&["convert", "cosy.ft2", "--to", "ucsf", "-o", "copy.ucsf"]);

    let p2 = nmr_io::load_from_path(f.0.join("copy.ft2")).unwrap();
    let u2 = nmr_io::load_from_path(f.0.join("copy.ucsf")).unwrap();
    match (p2, u2) {
        (nmr_io::LoadedDataset::D2(a), nmr_io::LoadedDataset::D2(b)) => {
            assert_eq!((a.rows, a.cols), (freq2d.rows, freq2d.cols));
            assert_eq!((b.rows, b.cols), (freq2d.rows, freq2d.cols));
        }
        _ => panic!("expected 2D datasets"),
    }
}

#[test]
fn analyze2d_quadrature_volume_and_svg_export() {
    let f = CliFixture::new("analyze2d_v03");
    let st = generate_synthetic_states_tppi_2d(16, 32);
    // Store as Bruker ser + acqus/acqu2s (FnMODE = 5 States-TPPI)
    let exp = f.0.join("st_exp");
    fs::create_dir_all(&exp).unwrap();
    fs::write(
        exp.join("acqus"),
        format!(
            "##$TD= {}\n##$BYTORDA= 0\n##$DTYPA= 2\n##$BF1= 500.0\n##$SW_h= 5000.0\n##$O1= 2500.0\n##$NUC1= <1H>\n##END=\n",
            st.cols * 2
        ),
    )
    .unwrap();
    fs::write(
        exp.join("acqu2s"),
        format!(
            "##$TD= {}\n##$BF1= 500.0\n##$SW_h= 5000.0\n##$O1= 2500.0\n##$NUC1= <1H>\n##$FnMODE= 5\n##END=\n",
            st.rows
        ),
    )
    .unwrap();
    let mut ser = Vec::with_capacity(st.data.len() * 16);
    for c in &st.data {
        ser.extend_from_slice(&c.re.to_le_bytes());
        ser.extend_from_slice(&c.im.to_le_bytes());
    }
    fs::write(exp.join("ser"), ser).unwrap();

    let out = f.run_ok(&[
        "analyze2d",
        "st_exp",
        "--fft",
        "--quadrature",
        "states-tppi",
        "--f2-p0",
        "0",
        "--f1-p0",
        "0",
        "--polarity",
        "positive",
        "--min-snr",
        "2",
        "--integrate-volume",
        "--radius-bins",
        "2",
        "--contour-levels",
        "8",
        "--contour-factor",
        "1.4",
        "--contour-floor",
        "0.1",
        "--out-svg",
        "st.svg",
        "--json",
    ]);
    let report: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    let peaks = report["peaks"].as_array().unwrap();
    assert!(!peaks.is_empty());
    assert!(peaks[0]["volume"].is_number());

    let svg = fs::read_to_string(f.0.join("st.svg")).unwrap();
    assert!(svg.starts_with("<svg "));
    assert!(svg.contains("contours-positive"));
    assert!(svg.contains("f2-projection"));
    assert!(svg.contains("f1-projection"));
}

#[test]
fn deconvolve_and_multiplets_end_to_end() {
    let f = CliFixture::new("deconv_mult");
    f.write_ethanol_spec("eth.csv");

    let dc_out = f.run_ok(&[
        "deconvolve",
        "eth.csv",
        "--shape",
        "pseudo-voigt",
        "--snr",
        "5",
        "--max-peaks",
        "32",
        "--out-csv",
        "deconv.csv",
        "--out-svg",
        "deconv.svg",
        "--json",
    ]);
    let dc: serde_json::Value = serde_json::from_slice(&dc_out.stdout).unwrap();
    assert!(dc["peaks"].as_array().unwrap().len() >= 2);
    assert!(dc["r_squared"].as_f64().unwrap() > 0.85);
    assert!(
        fs::read_to_string(f.0.join("deconv.csv"))
            .unwrap()
            .starts_with("index,ppm,hz,")
    );
    assert!(
        fs::read_to_string(f.0.join("deconv.svg"))
            .unwrap()
            .contains("class=\"deconvolution\"")
    );

    let mp_out = f.run_ok(&[
        "multiplets",
        "eth.csv",
        "--style",
        "acs",
        "--format",
        "text",
        "--solvent",
        "CDCl3",
        "--max-j",
        "18",
        "--out-csv",
        "mults.csv",
        "--json",
    ]);
    let mp: serde_json::Value = serde_json::from_slice(&mp_out.stdout).unwrap();
    let text = mp["text"].as_str().unwrap();
    assert!(text.contains("CDCl3"), "{text}");
    assert!(
        fs::read_to_string(f.0.join("mults.csv"))
            .unwrap()
            .starts_with("index,center_ppm,")
    );
}

#[test]
fn qnmr_reference_screen_and_compare_end_to_end() {
    let f = CliFixture::new("qnmr_ref_screen_cmp");
    // 1. qNMR: Standard singlet at 6.50 ppm (2H, amp 200), Analyte singlet at 3.50 ppm (3H, amp 300)
    // Equal molar amount -> 100% purity!
    f.write_lorentzian_spec("qnmr.csv", &[(6.50, 200.0, 0.02), (3.50, 300.0, 0.02)]);
    let q_out = f.run_ok(&[
        "qnmr",
        "qnmr.csv",
        "--std-from",
        "6.7",
        "--std-to",
        "6.3",
        "--std-mw",
        "116.07",
        "--std-mass",
        "10.0",
        "--std-purity",
        "0.999",
        "--std-h",
        "2",
        "--analyte-region",
        "3.7:3.3",
        "--analyte-mw",
        "116.07",
        "--analyte-mass",
        "10.0",
        "--analyte-volume",
        "0.6",
        "--analyte-h",
        "3",
        "--solvent",
        "cdcl3",
        "--json",
    ]);
    let q: serde_json::Value = serde_json::from_slice(&q_out.stdout).unwrap();
    let purity = q["purity_percent"].as_f64().unwrap();
    assert!((purity - 99.9).abs() < 2.0, "purity={purity}");
    assert!(q["concentration_mm"].as_f64().unwrap() > 100.0);

    // 2. Reference: CHCl3 peak shifted +0.14 ppm to 7.40 ppm + Acetone at 2.31 ppm
    f.write_lorentzian_spec("shifted.csv", &[(7.40, 250.0, 0.015), (2.31, 180.0, 0.015)]);
    let r_out = f.run_ok(&[
        "reference",
        "shifted.csv",
        "--solvent",
        "cdcl3",
        "--window",
        "0.3",
        "--output",
        "referenced.csv",
        "--screen-impurities",
        "--json",
    ]);
    let r: serde_json::Value = serde_json::from_slice(&r_out.stdout).unwrap();
    assert!((r["target_ppm"].as_f64().unwrap() - 7.26).abs() < 1e-6);
    assert!((r["delta_ppm"].as_f64().unwrap() + 0.14).abs() < 0.02);
    assert!(f.0.join("referenced.csv").exists());

    // 3. Screen: Acetone (2.17 ppm) + DCM (5.30 ppm) in CDCl3
    f.write_lorentzian_spec(
        "mix.csv",
        &[
            (7.26, 200.0, 0.015),
            (5.30, 150.0, 0.015),
            (2.17, 180.0, 0.015),
        ],
    );
    let s_out = f.run_ok(&[
        "screen",
        "mix.csv",
        "--solvent",
        "cdcl3",
        "--tol-ppm",
        "0.05",
        "--min-coverage",
        "0.5",
        "--snr",
        "5",
        "--json",
    ]);
    let matches: Vec<serde_json::Value> = serde_json::from_slice(&s_out.stdout).unwrap();
    assert!(!matches.is_empty());

    // 4. Compare two spectra
    f.write_lorentzian_spec("a.csv", &[(3.72, 100.0, 0.02), (1.25, 150.0, 0.02)]);
    f.write_lorentzian_spec("b.csv", &[(3.72, 200.0, 0.02), (1.25, 300.0, 0.02)]);
    let c_out = f.run_ok(&[
        "compare",
        "a.csv",
        "b.csv",
        "--norm",
        "max",
        "--diff-out",
        "diff.csv",
        "--json",
    ]);
    let cmp: serde_json::Value = serde_json::from_slice(&c_out.stdout).unwrap();
    let pair = &cmp["pairs"][0];
    assert!(pair["pearson_r"].as_f64().unwrap() > 0.9999);
    assert!(pair["cosine_sim"].as_f64().unwrap() > 0.9999);
    assert!(f.0.join("diff.csv").exists());
}

#[test]
fn dynamics_synthetic_t1_t2_and_dosy_with_csv_and_svg() {
    let f = CliFixture::new("dynamics");
    let t1_out = f.run_ok(&[
        "dynamics",
        "--synthetic",
        "t1",
        "--model",
        "t1-ir",
        "--json",
    ]);
    let t1: serde_json::Value = serde_json::from_slice(&t1_out.stdout).unwrap();
    assert!(!t1["curves"].as_array().unwrap().is_empty());
    assert!(t1["curves"][0]["r_squared"].as_f64().unwrap() > 0.98);

    let t2_out = f.run_ok(&["dynamics", "--synthetic", "t2", "--model", "t2", "--json"]);
    let t2: serde_json::Value = serde_json::from_slice(&t2_out.stdout).unwrap();
    assert!(!t2["curves"].as_array().unwrap().is_empty());

    let dosy_out = f.run_ok(&[
        "dynamics",
        "--synthetic",
        "dosy",
        "--model",
        "dosy-led",
        "--out-dosy-csv",
        "dosy.csv",
        "--out-dosy-svg",
        "dosy.svg",
        "--json",
    ]);
    let dosy: serde_json::Value = serde_json::from_slice(&dosy_out.stdout).unwrap();
    assert!(!dosy["curves"].as_array().unwrap().is_empty());
    assert!(
        fs::read_to_string(f.0.join("dosy.csv"))
            .unwrap()
            .starts_with("log10_d_m2_s,")
    );
    let svg = fs::read_to_string(f.0.join("dosy.svg")).unwrap();
    assert!(svg.starts_with("<svg "));
    assert!(svg.contains("</svg>"));
}

#[test]
fn export_svg_and_analytical_reports_html_md_json() {
    let f = CliFixture::new("publish");
    f.write_ethanol_spec("eth.csv");

    f.run_ok(&[
        "export-svg",
        "eth.csv",
        "-o",
        "fig1d.svg",
        "--theme",
        "dark",
        "--width-mm",
        "178",
        "--height-mm",
        "95",
        "--title",
        "Ethanol 1H",
        "--peaks",
        "--integrals",
        "--multiplets",
        "--deconv",
    ]);
    let svg1 = fs::read_to_string(f.0.join("fig1d.svg")).unwrap();
    assert!(svg1.starts_with("<svg "));
    assert!(svg1.contains("Ethanol 1H"));
    assert!(svg1.contains("class=\"deconvolution\""));

    let freq2d = nmr_dsp::fft_2d(&generate_synthetic_2d_cosy(16, 16, 0.0, 42), true);
    fs::write(f.0.join("cosy.ft2"), write_nmrpipe_2d(&freq2d).unwrap()).unwrap();
    f.run_ok(&[
        "export-svg",
        "cosy.ft2",
        "-o",
        "fig2d.svg",
        "--theme",
        "light",
        "--contour-levels",
        "10",
        "--peaks",
        "--projections",
    ]);
    let svg2 = fs::read_to_string(f.0.join("fig2d.svg")).unwrap();
    assert!(svg2.starts_with("<svg "));
    assert!(svg2.contains("f2-projection"));
    assert!(svg2.contains("f1-projection"));

    // HTML, Markdown, and JSON reports
    f.run_ok(&[
        "report",
        "eth.csv",
        "--format",
        "html",
        "-o",
        "report.html",
        "--solvent",
        "CDCl3",
        "--style",
        "acs",
        "--theme",
        "light",
        "--include-deconv",
        "--include-screen",
    ]);
    let html = fs::read_to_string(f.0.join("report.html")).unwrap();
    assert!(html.starts_with("<!DOCTYPE html>"));
    assert!(html.contains("@media print"));
    assert!(html.contains("<svg "));
    assert!(html.contains("copyMultipletString"));

    f.run_ok(&[
        "report",
        "eth.csv",
        "--format",
        "md",
        "-o",
        "report.md",
        "--style",
        "rsc",
    ]);
    let md = fs::read_to_string(f.0.join("report.md")).unwrap();
    assert!(md.contains("## Peak List"));

    let json_out = f.run_ok(&["report", "eth.csv", "--format", "json"]);
    let rep: nmr_core::AnalyticalReport = serde_json::from_slice(&json_out.stdout).unwrap();
    assert!(
        rep.svg_markup
            .as_deref()
            .is_some_and(|s| s.starts_with("<svg "))
    );
}

fn qnmr_args() -> Vec<&'static str> {
    vec![
        "qnmr",
        "sample.csv",
        "--std-from",
        "6.4",
        "--std-to",
        "6.1",
        "--std-mw",
        "100",
        "--std-mass",
        "10",
        "--std-purity",
        "100",
        "--std-h",
        "2",
        "--analyte-region",
        "3.6:3.9",
        "--analyte-region",
        "1.4:1.1",
        "--analyte-mw",
        "150",
        "--analyte-mass",
        "15",
        "--analyte-volume",
        "0.7",
        "--analyte-h",
        "2",
        "--analyte-h",
        "3",
        "--noise-region",
        "9.5:8.5",
        "--std-mass-u-pct",
        "0.03",
        "--sample-mass-u-pct",
        "0.4",
        "--local-baseline",
        "--json",
    ]
}

#[test]
fn qnmr_saved_method_replays_on_different_spectra_and_exports_audit() {
    let f = CliFixture::new("assay");
    for (name, ratio) in [("sample.csv", 0.98), ("dilute.csv", 0.49)] {
        f.write_lorentzian_spec(
            name,
            &[
                (6.25, 2.0, 0.03),
                (3.75, 2.0 * ratio, 0.03),
                (1.25, 3.0 * ratio, 0.03),
            ],
        );
    }
    let mut args = qnmr_args();
    args.extend([
        "--out-workflow",
        "method.nmrflow.json",
        "--out-report",
        "report.html",
        "--out-csv",
        "audit.csv",
    ]);
    let direct: serde_json::Value = serde_json::from_slice(&f.run_ok(&args).stdout).unwrap();
    assert!((direct["purity_percent"].as_f64().unwrap() - 98.0).abs() < 0.02);
    assert!((direct["concentration_mm"].as_f64().unwrap() - 140.0).abs() < 0.03);
    assert_eq!(direct["audit"]["windows"].as_array().unwrap().len(), 3);
    assert_eq!(direct["budget"]["sample_mass_rel"], 0.004);
    assert_eq!(direct["budget"]["standard_mass_rel"], 0.0003);
    let html = fs::read_to_string(f.0.join("report.html")).unwrap();
    for expected in [
        "<svg",
        "Sensitivity (%)",
        "Internal standard",
        "Regional RSD",
        "0.4000%",
    ] {
        assert!(html.contains(expected), "missing {expected}");
    }
    let csv = fs::read_to_string(f.0.join("audit.csv")).unwrap();
    assert_eq!(csv.lines().count(), 4);
    assert!(csv.contains("standard,") && csv.contains("analyte,"));
    let method = fs::read_to_string(f.0.join("method.nmrflow.json")).unwrap();
    assert!(!method.contains("purity_percent") && !method.contains("noise_sigma"));
    let batch: serde_json::Value = serde_json::from_slice(
        &f.run_ok(&[
            "run",
            "method.nmrflow.json",
            "sample.csv",
            "dilute.csv",
            "--out-dir",
            "out",
            "--json",
        ])
        .stdout,
    )
    .unwrap();
    let rows = batch["samples"].as_array().unwrap();
    assert_eq!(rows.len(), 2);
    for (i, expected) in [98.0_f64, 49.0].into_iter().enumerate() {
        let value = &rows[i]["qnmr"]["0"];
        assert!((value["purity_percent"].as_f64().unwrap() - expected).abs() < 0.02);
        if i == 0 {
            for key in [
                "purity_percent",
                "purity_uncertainty_percent",
                "concentration_mm",
                "concentration_uncertainty_mm",
                "molar_ratio",
            ] {
                assert!(
                    (direct[key].as_f64().unwrap() - value[key].as_f64().unwrap()).abs() < 1e-10
                );
            }
        }
    }
    let table = fs::read_to_string(f.0.join("out/qnmr_summary.csv")).unwrap();
    assert_eq!(table.lines().count(), 3);
    assert_eq!(
        fs::read_to_string(f.0.join("out/sample_qnmr.csv")).unwrap(),
        csv
    );
}

#[test]
fn qnmr_rejects_clipped_duplicate_unresolved_or_invalid_regions_without_partial_files() {
    let f = CliFixture::new("assay-errors");
    f.write_lorentzian_spec(
        "sample.csv",
        &[(6.25, 2.0, 0.03), (3.75, 2.0, 0.03), (1.25, 3.0, 0.03)],
    );
    for (original, replacement, expected) in [
        ("3.6:3.9", "6.4:6.1", "Overlapping"),
        ("1.4:1.1", "3.6:3.7", "Overlapping"),
        ("9.5:8.5", "3.8:3.7", "Overlapping"),
        ("9.5:8.5", "9.500:9.49", "16 signal-free"),
        ("6.4", "12.0", "fully cover"),
        ("3.6:3.9", "3.7:3.7", "distinct"),
        ("3.6:3.9", "3.75:3.751", "three sampled"),
        ("6.4", "NaN", "finite"),
    ] {
        let mut args = qnmr_args();
        *args.iter_mut().find(|v| **v == original).unwrap() = replacement;
        args.extend(["--out-report", "invalid.html", "--out-csv", "bad.csv"]);
        let result = f.run(&args);
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert!(
            !result.status.success() && stderr.contains(expected),
            "{args:?}: {stderr}"
        );
        assert!(!f.0.join("bad.csv").exists() && !f.0.join("invalid.html").exists());
    }
    let mut args = qnmr_args();
    args.extend(["--out-report", "sample.csv", "--out-csv", "bad.csv"]);
    let before = fs::read(f.0.join("sample.csv")).unwrap();
    assert!(!f.run(&args).status.success());
    assert_eq!(fs::read(f.0.join("sample.csv")).unwrap(), before);
    assert!(!f.0.join("bad.csv").exists());
}

#[test]
fn ppm_only_input_does_not_create_fictitious_500_mhz_couplings() {
    let f = CliFixture::new("field");
    f.write_lorentzian_spec("known.csv", &[(6.40, 150.0, 0.012), (6.42, 150.0, 0.012)]);
    let known = fs::read_to_string(f.0.join("known.csv")).unwrap();
    fs::write(f.0.join("plain.csv"), known.split_once('\n').unwrap().1).unwrap();
    let request = f.run(&["multiplets", "plain.csv", "--json"]);
    assert!(!request.status.success());
    assert!(String::from_utf8_lossy(&request.stderr).contains("--sf-mhz"));
    let out = f.run_ok(&["multiplets", "plain.csv", "--sf-mhz", "400", "--json"]);
    let report: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(report["spectrometer_freq_mhz"], 400.0);
}

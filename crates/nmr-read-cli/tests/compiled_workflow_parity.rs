use nmr_dsp::{
    SyntheticPreset, fft_1d, fft_2d, generate_synthetic_2d_cosy, generate_synthetic_fid,
    generate_synthetic_states_tppi_2d, zero_fill,
};
use nmr_io::{export_axis_csv, load_from_path, write_nmrpipe_1d, write_nmrpipe_2d};
use std::{
    fs,
    path::PathBuf,
    process::{Command, Output},
};

struct ParityFixture(PathBuf);

impl ParityFixture {
    fn new(label: &str) -> Self {
        let dir =
            std::env::temp_dir().join(format!("nmr-cli-parity-{}-{label}", std::process::id()));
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

    fn assert_signals_match(&self, direct_rel: &str, replay_rel: &str, tol: f64) {
        let a = load_from_path(self.0.join(direct_rel))
            .unwrap()
            .into_1d()
            .unwrap();
        let b = load_from_path(self.0.join(replay_rel))
            .unwrap()
            .into_1d()
            .unwrap();
        assert_eq!(a.domain, b.domain, "domain mismatch");
        assert_eq!(a.len(), b.len(), "length mismatch");
        for (x, y) in a.x_axis_ppm().iter().zip(b.x_axis_ppm()) {
            assert!((x - y).abs() <= tol, "ppm mismatch: {x} vs {y}");
        }
        for (x, y) in a.data.iter().zip(&b.data) {
            assert!(
                (x - y).norm() <= tol,
                "sample mismatch: {x:?} vs {y:?} (diff={})",
                (x - y).norm()
            );
        }
    }
}

impl Drop for ParityFixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn process_1d_time_domain_out_workflow_replays_identically_under_run() {
    let f = ParityFixture::new("1d_td");
    let fid = generate_synthetic_fid(SyntheticPreset::Ethanol, 512, 500.0, 10.0, 5.0, 0.005, 7);
    fs::write(f.0.join("eth.fid"), write_nmrpipe_1d(&fid)).unwrap();

    let out = f.run_ok(&[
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
        "1024",
        "--fft",
        "--auto-phase",
        "--baseline-method",
        "airpls",
        "--baseline-lambda",
        "1e5",
        "--sg-window",
        "5",
        "--sf-mhz",
        "500",
        "--carrier-ppm",
        "5.0",
        "--reference-ppm",
        "5.0",
        "4.9",
        "--axis-csv",
        "--out-csv",
        "direct.csv",
        "--out-peaks",
        "direct_peaks.csv",
        "--out-workflow",
        "method.nmrflow.json",
    ]);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("Auto-phase applied: phi0="),
        "expected auto-phase diagnostic on stderr, got: {stderr}"
    );

    f.run_ok(&[
        "run",
        "method.nmrflow.json",
        "eth.fid",
        "--out-dir",
        "replay",
        "--format",
        "axis-csv",
        "--json",
    ]);

    f.assert_signals_match("direct.csv", "replay/eth.csv", 1e-9);
    assert_eq!(
        fs::read_to_string(f.0.join("direct_peaks.csv")).unwrap(),
        fs::read_to_string(f.0.join("replay/eth_peaks.csv")).unwrap()
    );
}

#[test]
fn process_1d_freq_domain_out_workflow_replays_identically_under_run() {
    let f = ParityFixture::new("1d_fd");
    let fid = generate_synthetic_fid(SyntheticPreset::Ethanol, 512, 500.0, 10.0, 5.0, 0.002, 7);
    let spec = fft_1d(&zero_fill(&fid, 0, 2), true);
    fs::write(f.0.join("eth.csv"), export_axis_csv(&spec)).unwrap();

    f.run_ok(&[
        "process",
        "eth.csv",
        "--hilbert",
        "--phi0",
        "15",
        "--phi1",
        "-10",
        "--pivot-ppm",
        "5.0",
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
        "--axis-csv",
        "--out-csv",
        "direct.csv",
        "--out-peaks",
        "direct_peaks.csv",
        "--out-workflow",
        "freq.nmrflow.json",
    ]);

    f.run_ok(&[
        "run",
        "freq.nmrflow.json",
        "eth.csv",
        "--out-dir",
        "replay",
        "--format",
        "axis-csv",
        "--json",
    ]);

    f.assert_signals_match("direct.csv", "replay/eth.csv", 1e-9);
    assert_eq!(
        fs::read_to_string(f.0.join("direct_peaks.csv")).unwrap(),
        fs::read_to_string(f.0.join("replay/eth_peaks.csv")).unwrap()
    );
}

#[test]
fn analyze2d_time_domain_out_workflow_replays_identically_under_run() {
    let f = ParityFixture::new("2d_td");
    let st = generate_synthetic_states_tppi_2d(16, 32);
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

    f.run_ok(&[
        "analyze2d",
        "st_exp",
        "--fft",
        "--quadrature",
        "states-tppi",
        "--f2-p0",
        "10",
        "--f1-p0",
        "-5",
        "--polarity",
        "positive",
        "--min-snr",
        "2",
        "--axis-csv",
        "--out-peaks",
        "direct_peaks.csv",
        "--out-f2",
        "direct_f2.csv",
        "--out-workflow",
        "td2d.nmrflow.json",
        "--json",
    ]);

    f.run_ok(&[
        "run",
        "td2d.nmrflow.json",
        "st_exp",
        "--out-dir",
        "replay",
        "--format",
        "axis-csv",
        "--json",
    ]);

    assert_eq!(
        fs::read_to_string(f.0.join("direct_peaks.csv")).unwrap(),
        fs::read_to_string(f.0.join("replay/st_exp_peaks2d.csv")).unwrap()
    );
    f.assert_signals_match("direct_f2.csv", "replay/st_exp.csv", 1e-9);
}

#[test]
fn analyze2d_freq_domain_hilbert_rephase_out_workflow_replays_identically_under_run() {
    let f = ParityFixture::new("2d_fd");
    let raw2d = generate_synthetic_2d_cosy(16, 16, 0.0, 42);
    let freq2d = fft_2d(&raw2d, true);
    fs::write(f.0.join("cosy.ft2"), write_nmrpipe_2d(&freq2d).unwrap()).unwrap();

    f.run_ok(&[
        "analyze2d",
        "cosy.ft2",
        "--f2-p0",
        "20",
        "--f1-p0",
        "-15",
        "--polarity",
        "both",
        "--min-snr",
        "2",
        "--axis-csv",
        "--out-peaks",
        "direct_peaks.csv",
        "--out-f1",
        "direct_f1.csv",
        "--out-workflow",
        "fd2d.nmrflow.json",
        "--json",
    ]);

    f.run_ok(&[
        "run",
        "fd2d.nmrflow.json",
        "cosy.ft2",
        "--out-dir",
        "replay",
        "--format",
        "axis-csv",
        "--json",
    ]);

    assert_eq!(
        fs::read_to_string(f.0.join("direct_peaks.csv")).unwrap(),
        fs::read_to_string(f.0.join("replay/cosy_peaks2d.csv")).unwrap()
    );
    f.assert_signals_match("direct_f1.csv", "replay/cosy.csv", 1e-9);
}

#[test]
fn out_workflow_rejects_wrong_extension_without_writing() {
    let f = ParityFixture::new("bad_ext");
    let fid = generate_synthetic_fid(SyntheticPreset::Ethanol, 64, 500.0, 10.0, 5.0, 0.0, 1);
    fs::write(f.0.join("eth.fid"), write_nmrpipe_1d(&fid)).unwrap();
    let bad_1d = f.run(&["process", "eth.fid", "--fft", "--out-workflow", "bad.json"]);
    assert!(!bad_1d.status.success());
    assert!(String::from_utf8_lossy(&bad_1d.stderr).contains(".nmrflow.json"));
    assert!(!f.0.join("bad.json").exists());

    let raw2d = generate_synthetic_2d_cosy(8, 8, 0.0, 1);
    fs::write(
        f.0.join("cosy.ft2"),
        write_nmrpipe_2d(&fft_2d(&raw2d, true)).unwrap(),
    )
    .unwrap();
    let bad_2d = f.run(&["analyze2d", "cosy.ft2", "--out-workflow", "bad2d.json"]);
    assert!(!bad_2d.status.success());
    assert!(String::from_utf8_lossy(&bad_2d.stderr).contains(".nmrflow.json"));
    assert!(!f.0.join("bad2d.json").exists());
}

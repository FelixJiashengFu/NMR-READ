use std::{
    fs,
    path::PathBuf,
    process::{Command, Output},
};

struct Fixture(PathBuf);

impl Fixture {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("nmr-plane-{}-{name}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        // Real NMRPipe 13C by 1H with 4 rows and 6 columns. The last
        // frequency bins (ORIG) are +60 ppm and -1 ppm respectively.
        let mut words = vec![0f32; 512 + 24];
        for (index, value) in [
            (2, 2.345),
            (9, 2.),
            (55, 1.),
            (56, 1.),
            (99, 6.),
            (100, 3000.),
            (101, -500.),
            (119, 500.),
            (218, 125.),
            (219, 4.),
            (220, 1.),
            (222, 1.),
            (229, 5000.),
            (249, 7500.),
        ] {
            words[index] = value;
        }
        words[16] = f32::from_le_bytes(*b"1H\0\0");
        words[18] = f32::from_le_bytes(*b"13C\0");
        words[512 + 2] = 8.;
        words[512 + 11] = -10.;
        let encode = |words: &[f32]| {
            words
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>()
        };
        fs::write(dir.join("plane.ft2"), encode(&words)).unwrap();
        words[222] = 0.; // F1 still in the time domain.
        words[512 + 11] = 0.;
        fs::write(dir.join("mixed.fid"), encode(&words)).unwrap();
        Self(dir)
    }

    fn run(&self, input: &str, args: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_nmr-read"))
            .args(["analyze2d", input])
            .args(args)
            .current_dir(&self.0)
            .output()
            .unwrap()
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn json_table_and_saved_calibrated_spectra_agree() {
    let f = Fixture::new("exports");
    let out = f.run(
        "plane.ft2",
        &[
            "--json",
            "--polarity",
            "both",
            "--max-peaks",
            "1",
            "--out-peaks",
            "pk.csv",
            "--axis-csv",
            "--col-at-f2",
            "-1",
            "--out-col",
            "col.csv",
            "--row-at-f1",
            "80.1",
            "--out-row",
            "row.csv",
            "--projection",
            "max-abs",
            "--out-f1",
            "p1.csv",
            "--out-f2",
            "p2.csv",
        ],
    );
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let report: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(report["shape"], serde_json::json!([4, 6]));
    assert_eq!(report["total_candidates"], 2);
    assert_eq!(report["peaks"].as_array().unwrap().len(), 1);
    let peak = &report["peaks"][0];
    assert_eq!(peak["f1_ppm"], 80.);
    assert_eq!(peak["f2_ppm"], -1.);
    assert_eq!(peak["intensity"], -10.);
    assert!(peak["snr"].is_null());
    let pk = fs::read_to_string(f.0.join("pk.csv")).unwrap();
    assert_eq!(pk, "row,col,f1_ppm,f2_ppm,intensity,snr\n1,5,80,-1,-10,\n");
    let read = |name| {
        nmr_io::load_from_path(f.0.join(name))
            .unwrap()
            .into_1d()
            .unwrap()
    };
    let col = read("col.csv");
    assert_eq!(col.meta.axis.nucleus, "13C");
    assert_eq!(col.meta.axis.spectrometer_freq_mhz, 125.);
    assert_eq!(col.x_axis_ppm(), [90., 80., 70., 60.]);
    assert_eq!(col.real(), [0., -10., 0., 0.]);
    assert_eq!(read("row.csv").real(), [0., 0., 0., 0., 0., -10.]);
    assert_eq!(read("p1.csv").real(), [8., -10., 0., 0.]);
    assert_eq!(read("p2.csv").real(), [0., 0., 8., 0., 0., -10.]);
}

#[test]
fn mixed_domain_fft_transforms_only_the_time_dimension() {
    let f = Fixture::new("partial");
    let fail = f.run("mixed.fid", &[]);
    assert!(!fail.status.success());
    assert!(String::from_utf8_lossy(&fail.stderr).contains("--fft"));
    let out = f.run("mixed.fid", &["--fft", "--out-f2", "direct.csv"]);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let direct = nmr_io::load_from_path(f.0.join("direct.csv"))
        .unwrap()
        .into_1d()
        .unwrap();
    assert_eq!(direct.x_axis_ppm(), [4., 3., 2., 1., 0., -1.]);
    assert_eq!(direct.real(), [0., 0., 2., 0., 0., 0.]);
}

#[test]
fn invalid_selections_fail_before_export_and_do_not_clobber_input() {
    let f = Fixture::new("invalid");
    let original = fs::read(f.0.join("plane.ft2")).unwrap();
    for args in [
        &[
            "--out-peaks",
            "bad.csv",
            "--row-at-f1",
            "999",
            "--out-row",
            "row.csv",
        ][..],
        &["--out-peaks", "bad.csv", "--exclude-diagonal-ppm", "0.1"],
        &["--out-peaks", "bad.csv", "--min-percent", "NaN"],
        &["--out-peaks", "bad.csv", "--out-f2", "./bad.csv"],
        &["--out-peaks", "./plane.ft2"],
        &["--out-row", "bad.csv"],
        &["--col-at-f2", "2"],
    ] {
        let out = f.run("plane.ft2", args);
        assert!(!out.status.success(), "{args:?}");
        assert!(!f.0.join("bad.csv").exists());
        assert!(!f.0.join("row.csv").exists());
        assert_eq!(fs::read(f.0.join("plane.ft2")).unwrap(), original);
    }
}

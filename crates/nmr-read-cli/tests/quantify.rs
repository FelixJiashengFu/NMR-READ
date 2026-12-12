use std::{
    fmt::Write,
    fs,
    path::PathBuf,
    process::{Command, Output},
};

struct Fixture(PathBuf);

impl Fixture {
    fn new(test: &str) -> Self {
        let path = std::env::temp_dir().join(format!("nmr-quantify-{}-{test}", std::process::id()));
        fs::create_dir_all(&path).unwrap();
        let mut csv = String::from("ppm,real\n");
        for i in 0..=500 {
            // Ascending ppm, two lines at 0.100 and 0.114 ppm plus one at 0.400.
            let y = match i {
                100 | 114 => 1,
                400 => 3,
                _ => 0,
            };
            writeln!(csv, "{:.3},{y}", i as f64 / 1000.0).unwrap();
        }
        fs::write(path.join("spectrum.csv"), csv).unwrap();
        Self(path)
    }

    fn run(&self, args: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_nmr-read"))
            .args(args)
            .current_dir(&self.0)
            .output()
            .unwrap()
    }

    fn json(&self, args: &[&str]) -> serde_json::Value {
        let out = self.run(args);
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        serde_json::from_slice(&out.stdout).unwrap()
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn named_measurements_produce_json_and_csv_with_matching_regions() {
    let f = Fixture::new("named");
    let rows = f.json(&[
        "quantify",
        "spectrum.csv",
        "--region",
        "doublet:0.08:0.14",
        "--region",
        "standard:0.44:0.36",
        "--reference",
        "standard",
        "--target",
        "3",
        "--local-baseline",
        "--sf-mhz",
        "500",
        "--json",
        "--out-csv",
        "areas.csv",
    ]);
    assert_eq!(rows[0]["label"], "doublet");
    assert_eq!(rows[0]["suggestion"], "d");
    assert!((rows[0]["spacing_hz"].as_f64().unwrap() - 7.0).abs() < 1e-10);
    assert!((rows[0]["relative"].as_f64().unwrap() - 2.0).abs() < 1e-10);
    assert_eq!(rows[1]["is_reference"], true);
    assert_eq!(rows[1]["relative"], 3.0);
    let csv = fs::read_to_string(f.0.join("areas.csv")).unwrap();
    let lines: Vec<_> = csv.lines().collect();
    assert_eq!(lines.len(), 3);
    assert!(lines[0].starts_with("label,from_ppm,to_ppm,area,relative,"));
    assert!(lines[1].starts_with("\"doublet\","));
    assert!(lines[2].starts_with("\"standard\","));
}

#[test]
fn automatic_regions_use_spacing_when_axis_metadata_is_supplied() {
    let f = Fixture::new("auto");
    let rows = f.json(&[
        "quantify",
        "spectrum.csv",
        "--auto",
        "--padding-ppm",
        "0.03",
        "--reference",
        "R1",
        "--json",
    ]);
    assert_eq!(rows.as_array().unwrap().len(), 2);
    assert_eq!(rows[0]["label"], "R1");
    assert_eq!(rows[0]["relative"], 1.0);
    assert_eq!(rows[1]["suggestion"], "d");
    assert!(rows[1]["spacing_hz"].is_null());
    let out = f.run(&[
        "process",
        "spectrum.csv",
        "--sf-mhz",
        "400",
        "--axis-csv",
        "--out-csv",
        "calibrated.csv",
    ]);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let rows = f.json(&["quantify", "calibrated.csv", "--auto", "--json"]);
    assert!((rows[1]["spacing_hz"].as_f64().unwrap() - 5.6).abs() < 1e-10);
}

#[test]
fn invalid_arguments_leave_files_untouched() {
    let f = Fixture::new("errors");
    let original = fs::read(f.0.join("spectrum.csv")).unwrap();
    for flags in [
        &[][..],
        &["--region", "A:0.4"],
        &["--auto", "--region", "A:0.3:0.4"],
        &["--auto", "--target", "1"],
        &["--auto", "--reference", "missing"],
        &["--region", "A:0.2:0.3", "--reference", "A"],
        &["--region", "A:0.2:0.3", "--region", "A:0.0:0.1"],
        &["--auto", "--sf-mhz", "NaN"],
    ] {
        let mut args = vec!["quantify", "spectrum.csv", "--out-csv", "bad.csv"];
        args.extend_from_slice(flags);
        assert!(!f.run(&args).status.success(), "{args:?}");
        assert!(!f.0.join("bad.csv").exists());
    }
    assert!(
        !f.run(&[
            "quantify",
            "spectrum.csv",
            "--auto",
            "--out-csv",
            "./spectrum.csv"
        ])
        .status
        .success()
    );
    assert_eq!(fs::read(f.0.join("spectrum.csv")).unwrap(), original);
}

#[test]
fn batch_uses_first_windows_and_independent_references_across_different_grids() {
    let f = Fixture::new("batch");
    let mut csv = String::from("ppm,real\n");
    for i in 0..=250 {
        // Half the sampling density. An extra line at 0.30 must not seed a new window.
        let y = match i {
            50 | 57 => 1,
            150 => 10,
            200 => 6,
            _ => 0,
        };
        writeln!(csv, "{:.3},{y}", i as f64 / 500.0).unwrap();
    }
    fs::write(f.0.join("second, run.csv"), csv).unwrap();
    fs::copy(f.0.join("spectrum.csv"), f.0.join("third.csv")).unwrap();
    let flags = [
        "quantify",
        "spectrum.csv",
        "--also",
        "second, run.csv",
        "--also",
        "third.csv",
        "--auto",
        "--padding-ppm",
        "0.03",
        "--reference",
        "R1",
        "--target",
        "3",
    ];
    let mut json_args = flags.to_vec();
    json_args.extend(["--json", "--out-csv", "batch.csv"]);
    let rows = f.json(&json_args);
    assert_eq!(rows.as_array().unwrap().len(), 6);
    for (sample, expected) in [(0, 2.), (1, 1.), (2, 2.)] {
        assert_eq!(rows[2 * sample + 1]["from_ppm"], rows[1]["from_ppm"]);
        assert_eq!(rows[2 * sample]["relative"], 3.);
        assert!((rows[2 * sample + 1]["relative"].as_f64().unwrap() - expected).abs() < 1e-10);
    }
    assert_eq!(rows[2]["source"], "second, run.csv");
    let batch = fs::read_to_string(f.0.join("batch.csv")).unwrap();
    assert!(batch.starts_with("source,label,"));
    assert_eq!(batch.lines().count(), 7);
    assert!(batch.contains("\"second, run.csv\",\"R1\","));
    let text = String::from_utf8(f.run(&flags).stdout).unwrap();
    assert!(text.starts_with("Source\tRegion"));
    assert!(text.contains("second, run.csv\tR1"));
}

#[test]
fn batch_rejects_partial_windows_wrong_domain_or_nucleus_and_bad_reference_before_writing() {
    let f = Fixture::new("batch-checks");
    let raw = fs::read_to_string(f.0.join("spectrum.csv")).unwrap();
    let mut other = nmr_io::export::load_csv_str("carbon.csv", &raw).unwrap();
    other.meta.axis.nucleus = "13C".into();
    fs::write(
        f.0.join("carbon.csv"),
        nmr_io::export::export_axis_csv(&other),
    )
    .unwrap();
    fs::write(f.0.join("short.csv"), "ppm,real\n0.4,1\n0.3,2\n0.2,3\n").unwrap();
    fs::write(f.0.join("fid.csv"), "time_s,real\n0,1\n0.001,1\n").unwrap();
    fs::write(f.0.join("empty.csv"), "ppm,real\n0.5,0\n0,0\n").unwrap();
    fs::write(f.0.join("report.csv"), "existing").unwrap();
    for (input, reason) in [
        ("short.csv", "fully cover"),
        ("carbon.csv", "nucleus"),
        ("fid.csv", "frequency-domain"),
        ("empty.csv", "positive area"),
    ] {
        let out = f.run(&[
            "quantify",
            "spectrum.csv",
            "--also",
            input,
            "--region",
            "ref:0.35:0.45",
            "--reference",
            "ref",
            "--out-csv",
            "report.csv",
            "--json",
        ]);
        assert!(!out.status.success());
        assert!(out.stdout.is_empty());
        let message = String::from_utf8_lossy(&out.stderr);
        assert!(
            message.contains(input) && message.contains(reason),
            "{message}"
        );
        assert_eq!(
            fs::read_to_string(f.0.join("report.csv")).unwrap(),
            "existing"
        );
    }
    let out = f.run(&[
        "quantify",
        "short.csv",
        "--also",
        "spectrum.csv",
        "--region",
        "A:0.35:0.45",
    ]);
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("fully cover"));
}

#[test]
fn batch_cannot_overwrite_an_additional_input() {
    let f = Fixture::new("batch-files");
    let second = f.0.join("another.csv");
    fs::copy(f.0.join("spectrum.csv"), &second).unwrap();
    let original = fs::read(&second).unwrap();
    let check = |path: &str| {
        let out = f.run(&[
            "quantify",
            "spectrum.csv",
            "--also",
            "another.csv",
            "--region",
            "ref:0.35:0.45",
            "--out-csv",
            path,
        ]);
        assert!(!out.status.success());
        assert_eq!(fs::read(&second).unwrap(), original);
    };
    check("./another.csv");
    #[cfg(unix)]
    {
        fs::hard_link(&second, f.0.join("linked.csv")).unwrap();
        check("linked.csv");
    }
}

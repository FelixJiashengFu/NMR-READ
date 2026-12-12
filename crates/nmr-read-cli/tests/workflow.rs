use std::{
    fs,
    path::PathBuf,
    process::{Command, Output},
};

struct Fixture(PathBuf);

impl Fixture {
    fn new(test: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("nmr-read-{}-{test}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        fs::write(
            dir.join("fid.csv"),
            "time_s,real,imag\n0,1,0\n0.001,0,1\n0.002,-1,0\n0.003,0,-1\n",
        )
        .unwrap();
        Self(dir)
    }

    fn run(&self, args: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_nmr-read"))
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
fn inspect_reports_machine_readable_metadata_without_samples() {
    let fixture = Fixture::new("inspect");
    let out = fixture.run(&["inspect", "fid.csv", "--json"]);
    assert!(out.status.success());
    let info: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(info["shape"], serde_json::json!([4]));
    assert_eq!(info["domains"], serde_json::json!(["Time"]));
    assert_eq!(info["axes"][0]["spectral_width_hz"], 1000.0);
    assert!(info["quality"].is_object());
    assert!(info.get("data").is_none());
}

#[test]
fn time_domain_peak_export_requires_fft() {
    let fixture = Fixture::new("process");
    let out = fixture.run(&["process", "fid.csv", "--out-peaks", "peaks.csv"]);
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("--fft"));
    assert!(!fixture.0.join("peaks.csv").exists());
    let out = fixture.run(&["process", "fid.csv", "--fft", "--out-peaks", "peaks.csv"]);
    assert!(out.status.success());
    assert!(
        fs::read_to_string(fixture.0.join("peaks.csv"))
            .unwrap()
            .starts_with("index,ppm,hz,")
    );
}

#[test]
fn integrate_clips_the_region_and_interpolates_its_endpoints() {
    let fixture = Fixture::new("area");
    fs::write(
        fixture.0.join("linear.csv"),
        "ppm,real\n2,4\n1,2\n0,0\n-1,-2\n",
    )
    .unwrap();
    for (a, b, expected) in [("1.5", "-0.5", 2.0), ("2.5", "1.5", 1.75)] {
        let out = fixture.run(&["integrate", "linear.csv", "--from-ppm", a, "--to-ppm", b]);
        assert!(out.status.success());
        let value: f64 = String::from_utf8(out.stdout)
            .unwrap()
            .trim()
            .parse()
            .unwrap();
        assert!((value - expected).abs() < 1e-10);
    }
    assert!(
        !fixture
            .run(&["integrate", "fid.csv", "--from-ppm", "0", "--to-ppm", "1"])
            .status
            .success()
    );
}

#[test]
fn processing_can_set_axis_and_re_reference_across_csv_roundtrip() {
    let f = Fixture::new("reference");
    let result = f.run(&[
        "process",
        "fid.csv",
        "--fft",
        "--fill-factor",
        "4",
        "--sf-mhz",
        "400",
        "--carrier-ppm",
        "1",
        "--reference-ppm",
        "1",
        "-0.1",
        "--axis-csv",
        "--out-csv",
        "result.csv",
    ]);
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let out = f.run(&["inspect", "result.csv", "--json"]);
    assert!(out.status.success());
    let ds: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(ds["shape"][0], 16);
    assert_eq!(ds["axes"][0]["spectrometer_freq_mhz"], 400.0);
    assert!((ds["axes"][0]["carrier_ppm"].as_f64().unwrap() + 0.1).abs() < 1e-10);
    for flags in [
        &["--sf-mhz", "0"][..],
        &["--reference-ppm", "2", "0"],
        &["--peak-snr", "NaN"],
        &["--fft", "--fill-factor", "17"],
    ] {
        let mut args = vec!["process", "fid.csv", "--out-csv", "bad.csv"];
        args.extend_from_slice(flags);
        assert!(!f.run(&args).status.success());
        assert!(!f.0.join("bad.csv").exists());
    }
}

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
    assert!(info["vendor_params"].is_object());
    assert!(info["vendor_params"].as_object().unwrap().is_empty());
    assert!(info["quality"].is_object());
    assert!(info.get("data").is_none());

    let text_out = fixture.run(&["inspect", "fid.csv"]);
    assert!(text_out.status.success());
    let text = String::from_utf8(text_out.stdout).unwrap();
    assert!(text.contains("Scans:   1"), "{text}");
    assert!(text.contains("Vendor:  none (0 keys)"), "{text}");

    let vendor_empty = fixture.run(&["inspect", "fid.csv", "--vendor"]);
    assert!(vendor_empty.status.success());
    let vendor_text = String::from_utf8(vendor_empty.stdout).unwrap();
    assert!(
        vendor_text.contains("Vendor:  none (0 keys)"),
        "{vendor_text}"
    );
    assert!(!vendor_text.contains("Vendor Parameters:"), "{vendor_text}");
}

#[test]
fn inspect_surfaces_bruker_vendor_params_and_2d_axes() {
    let fixture = Fixture::new("inspect_vendor_2d");

    // 1D Bruker fixture with scan count, group delay, and vendor parameters.
    let bruker_dir = fixture.0.join("bruker_1d");
    fs::create_dir_all(&bruker_dir).unwrap();
    fs::write(
        bruker_dir.join("acqus"),
        concat!(
            "##TITLE= Bruker 1H Test\n",
            "##$TD= 8\n",
            "##$NS= 16\n",
            "##$SW_h= 6000.0\n",
            "##$SFO1= 500.13\n",
            "##$O1= 2500.65\n",
            "##$NUC1= <1H>\n",
            "##$GRPDLY= 67.98\n",
            "##$BYTORDA= 0\n",
            "##$DTYPA= 0\n",
            "##$PULPROG= <zg30>\n",
            "##$SOLVENT= <CDCl3>\n",
            "##$TE= 298.15\n",
        ),
    )
    .unwrap();
    // 8 i32 samples = 4 complex points (32 bytes, little-endian).
    let fid: Vec<u8> = [100i32, 0, 50, 25, -20, 10, 5, -5]
        .into_iter()
        .flat_map(i32::to_le_bytes)
        .collect();
    fs::write(bruker_dir.join("fid"), fid).unwrap();

    // JSON includes vendor_params alongside existing fields.
    let json_out = fixture.run(&["inspect", "bruker_1d", "--json"]);
    assert!(
        json_out.status.success(),
        "{}",
        String::from_utf8_lossy(&json_out.stderr)
    );
    let info: serde_json::Value = serde_json::from_slice(&json_out.stdout).unwrap();
    assert_eq!(info["num_scans"], 16);
    assert_eq!(info["vendor_params"]["PULPROG"], "zg30");
    assert_eq!(info["vendor_params"]["SOLVENT"], "CDCl3");
    assert_eq!(info["vendor_params"]["TE"], "298.15");

    // Default text mode prints scans, group delay, and concise vendor summary without full dump.
    let text_out = fixture.run(&["inspect", "bruker_1d"]);
    assert!(text_out.status.success());
    let text = String::from_utf8(text_out.stdout).unwrap();
    assert!(text.contains("Scans:   16"), "{text}");
    assert!(text.contains("Group Delay (GRPDLY): 67.9800 pts"), "{text}");
    assert!(text.contains("Pulse: zg30"), "{text}");
    assert!(text.contains("Solvent: CDCl3"), "{text}");
    assert!(text.contains("Temp: 298.15"), "{text}");
    assert!(text.contains("--vendor"), "{text}");
    assert!(!text.contains("Vendor Parameters:"), "{text}");

    // --vendor prints all vendor keys.
    let vendor_out = fixture.run(&["inspect", "bruker_1d", "--vendor"]);
    assert!(vendor_out.status.success());
    let vendor_text = String::from_utf8(vendor_out.stdout).unwrap();
    assert!(vendor_text.contains("Vendor Parameters:"), "{vendor_text}");
    assert!(vendor_text.contains("  PULPROG = zg30"), "{vendor_text}");
    assert!(vendor_text.contains("  SOLVENT = CDCl3"), "{vendor_text}");
    assert!(vendor_text.contains("  BYTORDA = 0"), "{vendor_text}");

    // 2D NMRPipe fixture verifies F2/F1 axis calibration, scans, and vendor params.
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
    let bytes: Vec<u8> = words.into_iter().flat_map(f32::to_le_bytes).collect();
    fs::write(fixture.0.join("plane.ft2"), bytes).unwrap();

    let out_2d = fixture.run(&["inspect", "plane.ft2", "--vendor"]);
    assert!(
        out_2d.status.success(),
        "{}",
        String::from_utf8_lossy(&out_2d.stderr)
    );
    let text_2d = String::from_utf8(out_2d.stdout).unwrap();
    assert!(text_2d.contains("Scans:   1"), "{text_2d}");
    assert!(text_2d.contains("F2 Axis: 1H"), "{text_2d}");
    assert!(text_2d.contains("F1 Axis: 13C"), "{text_2d}");
    assert!(text_2d.contains("Vendor Parameters:"), "{text_2d}");
    assert!(text_2d.contains("  FDDIMCOUNT = 2"), "{text_2d}");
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

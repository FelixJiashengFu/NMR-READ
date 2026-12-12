use std::{
    fs,
    path::PathBuf,
    process::{Command, Output},
};

struct Data(PathBuf);

impl Data {
    fn new(label: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("nmr-output-{}-{label}", std::process::id()));
        fs::create_dir_all(dir.join("pdata/1")).unwrap();
        fs::write(dir.join("sample.csv"), "ppm,real\n3,0\n2,1\n1,0\n").unwrap();
        for name in ["procs", "proc2s"] {
            fs::write(
                dir.join("pdata/1").join(name),
                "##$SI= 3\n##$XDIM= 3\n##$SF= 500\n##$SW_p= 1500\n##$OFFSET= 3\n##$AXNUC= <1H>\n",
            )
            .unwrap();
        }
        fs::write(dir.join("pdata/1/2rr"), [0u8; 36]).unwrap();
        Self(dir)
    }

    fn run(&self, args: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_nmr-read"))
            .current_dir(&self.0)
            .args(args)
            .output()
            .unwrap()
    }

    fn reject(&self, args: &[&str]) {
        let out = self.run(args);
        assert!(!out.status.success(), "{args:?}");
        assert!(out.stdout.is_empty(), "{args:?}");
        assert!(!out.stderr.is_empty(), "{args:?}");
    }
}

impl Drop for Data {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn process_and_convert_reject_aliases_before_any_export() {
    let d = Data::new("aliases");
    let source = d.0.join("sample.csv");
    let original = fs::read(&source).unwrap();
    fs::hard_link(&source, d.0.join("link.csv")).unwrap();
    d.reject(&[
        "convert",
        "sample.csv",
        "--to",
        "jdx",
        "--output",
        "./sample.csv",
    ]);
    d.reject(&[
        "process",
        "sample.csv",
        "--out-csv",
        "out.csv",
        "--out-peaks",
        "link.csv",
    ]);
    d.reject(&[
        "process",
        "sample.csv",
        "--out-csv",
        "out.csv",
        "--out-peaks",
        "pdata/../out.csv",
    ]);
    assert!(!d.0.join("out.csv").exists());
    assert_eq!(fs::read(&source).unwrap(), original);
    let report = d.0.join("report.csv");
    fs::write(&report, "existing").unwrap();
    fs::hard_link(&report, d.0.join("same.csv")).unwrap();
    d.reject(&[
        "process",
        "sample.csv",
        "--out-csv",
        "report.csv",
        "--out-peaks",
        "same.csv",
    ]);
    assert_eq!(fs::read_to_string(&report).unwrap(), "existing");
    assert!(
        d.run(&["process", "sample.csv", "--out-csv", "report.csv"])
            .status
            .success()
    );
}

#[test]
fn bruker_directory_and_bare_file_protect_components_even_via_alias() {
    let d = Data::new("experiment");
    let proc = d.0.join("pdata/1");
    let original = fs::read(proc.join("proc2s")).unwrap();
    fs::hard_link(proc.join("proc2s"), d.0.join("sibling.csv")).unwrap();
    for input in ["pdata/1", "pdata/1/2rr"] {
        for dest in [
            "pdata/1/2rr",
            "pdata/1/proc2s",
            "sibling.csv",
            "pdata/1/2ii",
        ] {
            d.reject(&[
                "analyze2d",
                input,
                "--out-peaks",
                "peaks.csv",
                "--out-f2",
                dest,
            ]);
        }
    }
    assert_eq!(fs::read(proc.join("proc2s")).unwrap(), original);
    assert_eq!(fs::read(proc.join("2rr")).unwrap(), [0; 36]);
    assert!(!proc.join("2ii").exists());
    assert!(!d.0.join("peaks.csv").exists());
    assert!(
        d.run(&[
            "analyze2d",
            "pdata/1",
            "--out-peaks",
            "pdata/1/measurements.csv"
        ])
        .status
        .success()
    );
    assert!(
        d.run(&[
            "analyze2d",
            "pdata/1/2rr",
            "--out-peaks",
            "pdata/1/measurements.csv"
        ])
        .status
        .success()
    );
}

#[test]
fn report_reruns_are_allowed_in_vendor_folders_but_csv_inputs_are_preserved() {
    let d = Data::new("rerun");
    let out = d.0.join("pdata/1/peaks.csv");
    fs::write(&out, "old report").unwrap();
    let args = ["analyze2d", "pdata/1", "--out-peaks", "pdata/1/peaks.csv"];
    for _ in 0..2 {
        let result = d.run(&args);
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        assert!(fs::read_to_string(&out).unwrap().starts_with("row,col,"));
    }
    let sub = d.0.join("generic");
    fs::create_dir(&sub).unwrap();
    fs::copy(d.0.join("sample.csv"), sub.join("only.csv")).unwrap();
    d.reject(&["process", "generic", "--out-csv", "generic/only.csv"]);
    assert_eq!(
        fs::read(sub.join("only.csv")).unwrap(),
        fs::read(d.0.join("sample.csv")).unwrap()
    );
}

#[cfg(unix)]
#[test]
fn symlinks_to_inputs_and_missing_targets_do_not_redirect_exports() {
    use std::os::unix::fs::symlink;
    let d = Data::new("symlink");
    for (dest, target) in [("alias.csv", "sample.csv"), ("dangling.csv", "new.csv")] {
        symlink(target, d.0.join(dest)).unwrap();
        d.reject(&["convert", "sample.csv", "--to", "pipe", "--output", dest]);
    }
    symlink("pdata", d.0.join("linked-dir")).unwrap();
    d.reject(&[
        "process",
        "sample.csv",
        "--out-csv",
        "linked-dir/result.csv",
        "--out-peaks",
        "pdata/result.csv",
    ]);
    assert!(!d.0.join("new.csv").exists());
    assert!(!d.0.join("pdata/result.csv").exists());
}

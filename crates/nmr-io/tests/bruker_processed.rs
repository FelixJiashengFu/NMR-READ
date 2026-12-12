//! Hand-arranged TopSpin tiles; no writer from the reader is used here.
use nmr_core::{Domain, NmrFormat, Signal2D};
use nmr_io::{LoadedDataset, VirtualTree, load_from_bytes, load_from_path, load_from_virtual_tree};
use std::io::{Cursor, Write};
use zip::{ZipWriter, write::SimpleFileOptions};

const F2: &str =
    "##$SI= 5\n##$XDIM= 3\n##$AXNUC= <1H>\n##$SF= 500\n##$SW_p= 2500\n##$OFFSET= 8.5\n";
const F1: &str =
    "##$SI= 3\n##$XDIM= 2\n##$AXNUC= <13C>\n##$SF= 125\n##$SW_p= 3750\n##$OFFSET= 70\n";

fn padded() -> VirtualTree {
    // Four 2x3 tiles cover a 3x5 plane. 999 entries mark padding.
    let samples: [i32; 24] = [
        1, 2, 3, 6, 7, 8, // top left
        4, 5, 999, 9, -10, 999, // top right
        11, 12, 13, 999, 999, 999, // bottom left
        14, 15, 999, 999, 999, 999, // bottom right
    ];
    let mut tree = VirtualTree::new("fixture");
    tree.insert(
        "2rr",
        samples.into_iter().flat_map(i32::to_be_bytes).collect(),
    );
    tree.insert(
        "procs",
        format!("{F2}##$BYTORDP= 1\n##$DTYPP= 0\n##$NC_proc= -1\n##$FTSIZE= 64\n").into_bytes(),
    );
    tree.insert("proc2s", F1.as_bytes().to_vec());
    tree.insert("title", b"HSQC\n".to_vec());
    tree
}

fn plane(ds: LoadedDataset) -> Signal2D {
    let LoadedDataset::D2(sig) = ds else {
        panic!("expected 2D")
    };
    sig
}

#[test]
fn wrapped_zip_uses_matching_parameters_and_skips_tile_padding() {
    let mut zip = ZipWriter::new(Cursor::new(Vec::new()));
    zip.start_file("another/pdata/1/procs", SimpleFileOptions::default())
        .unwrap();
    zip.write_all(b"##$SI= 4096\n").unwrap();
    for (name, bytes) in padded().files {
        zip.start_file(
            format!("wrapper/102/pdata/7/{name}"),
            SimpleFileOptions::default(),
        )
        .unwrap();
        zip.write_all(&bytes).unwrap();
    }
    let archive = zip.finish().unwrap().into_inner();
    let s = plane(load_from_bytes("sample.zip", &archive).unwrap());
    assert_eq!((s.rows, s.cols), (3, 5));
    assert_eq!(
        (s.f1_domain, s.f2_domain),
        (Domain::Frequency, Domain::Frequency)
    );
    assert_eq!(s.meta.format, NmrFormat::Bruker);
    assert_eq!(s.meta.title, "HSQC");
    assert_eq!(s.meta.group_delay, None);
    assert_eq!(s.meta.vendor_params["proc2s.SI"], "3");
    let f1 = s.meta.indirect_axis.as_ref().unwrap();
    assert_eq!(f1.nucleus, "13C");
    assert_eq!(f1.ppm_axis(s.rows), [70., 60., 50.]);
    assert_eq!(s.meta.axis.nucleus, "1H");
    assert_eq!(s.meta.axis.ppm_axis(s.cols), [8.5, 7.5, 6.5, 5.5, 4.5]);
    for (i, z) in s.data.iter().enumerate() {
        assert_eq!(z.im, 0.);
        assert_eq!(z.re, if i == 9 { -5. } else { (i + 1) as f64 * 0.5 });
    }
}

#[test]
fn floating_point_processed_encoding_overrides_acquisition_type() {
    let mut tree = padded();
    tree.insert(
        "procs",
        format!("{F2}##$DTYPA= 0\n##$DTYPP= 2\n##$NC_proc= 2\n").into_bytes(),
    );
    tree.insert(
        "2rr",
        [1.25_f64; 24]
            .into_iter()
            .flat_map(f64::to_le_bytes)
            .collect(),
    );
    let s = plane(load_from_virtual_tree(&tree).unwrap());
    assert_eq!(s.real_matrix(), [5.; 15]);
    tree.insert("procs", format!("{F2}##$DTYPP= 1\n").into_bytes());
    tree.insert(
        "2rr",
        [2.25_f32; 24]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect(),
    );
    assert_eq!(
        plane(load_from_virtual_tree(&tree).unwrap()).real_matrix(),
        [2.25; 15]
    );
}

#[test]
fn missing_sidecar_wrong_size_ambiguous_or_invalid_metadata_is_an_error() {
    let mut t = padded();
    t.files.remove("proc2s");
    t.insert("elsewhere/proc2s", F1.as_bytes().to_vec());
    assert!(
        load_from_virtual_tree(&t)
            .unwrap_err()
            .to_string()
            .contains("proc2s")
    );
    let mut t = padded();
    t.files.get_mut("2rr").unwrap().truncate(3 * 5 * 4);
    assert!(
        load_from_virtual_tree(&t)
            .unwrap_err()
            .to_string()
            .contains("size mismatch")
    );
    let mut t = VirtualTree::new("multiple");
    t.insert("pdata/2/2rr", vec![]);
    t.insert("pdata/3/2rr", vec![]);
    assert!(
        load_from_virtual_tree(&t)
            .unwrap_err()
            .to_string()
            .contains("Multiple")
    );
    for extra in [
        "##$SI= 0",
        "##$SI= 18446744073709551615",
        "##$OFFSET= NaN",
        "##$SF= -1",
        "##$BYTORDP= 3",
        "##$DTYPP= 9",
        "##$NC_proc= 2147483647",
        "##$AXUNIT= <s>",
        "##$FT_mod= 0",
    ] {
        let mut t = padded();
        t.insert("procs", format!("{F2}{extra}\n").into_bytes());
        assert!(load_from_virtual_tree(&t).is_err(), "{extra}");
    }
}

#[test]
fn experiment_root_prefers_raw_but_folder_and_file_open_the_processed_plane() {
    let root = std::env::temp_dir().join(format!("nmr-read-2rr-{}", std::process::id()));
    let proc = root.join("pdata/1");
    std::fs::create_dir(&root).unwrap();
    std::fs::create_dir_all(&proc).unwrap();
    for (name, bytes) in padded().files {
        std::fs::write(proc.join(name), bytes).unwrap();
    }
    std::fs::write(root.join("ser"), [0u8; 16]).unwrap();
    std::fs::write(root.join("acqus"), "##$TD= 2\n").unwrap();
    std::fs::write(root.join("acqu2s"), "##$TD= 2\n").unwrap();
    let raw = load_from_path(&root);
    let folder = load_from_path(&proc);
    let file = load_from_path(proc.join("2rr"));
    std::fs::remove_dir_all(&root).unwrap();
    let raw = plane(raw.unwrap());
    assert_eq!((raw.rows, raw.cols, raw.f1_domain), (2, 1, Domain::Time));
    assert_eq!(
        plane(folder.unwrap()).real_matrix(),
        plane(file.unwrap()).real_matrix()
    );
}

#[test]
fn processed_1d_also_accepts_standalone_folder_and_dtypp() {
    let mut t = VirtualTree::new("1D");
    t.insert(
        "procs",
        b"##$SI= 2\n##$AXNUC= <19F>\n##$DTYPP= 2\n".to_vec(),
    );
    t.insert(
        "1r",
        [0.25_f64, -42.]
            .into_iter()
            .flat_map(f64::to_le_bytes)
            .collect(),
    );
    let s = load_from_virtual_tree(&t).unwrap().into_1d().unwrap();
    assert_eq!(s.meta.axis.nucleus, "19F");
    assert_eq!(s.real(), [0.25, -42.]);
}

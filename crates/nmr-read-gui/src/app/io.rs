use nmr_io::{LoadedDataset, VirtualTree, load_from_bytes};
use std::path::{Path, PathBuf};
use std::sync::mpsc::Sender;

pub(super) enum AsyncLoadMsg {
    SingleFile {
        name: String,
        bytes: Vec<u8>,
    },
    DroppedFiles {
        files: Vec<(PathBuf, Vec<u8>)>,
        failures: Vec<String>,
    },
    #[cfg(not(target_arch = "wasm32"))]
    VirtualDir(VirtualTree),
    #[cfg(not(target_arch = "wasm32"))]
    Loaded {
        name: String,
        ds: Box<LoadedDataset>,
    },
    Status(String),
    Error(String),
}

/// Workflow files saved by this app (see "Save Workflow (.nmrflow.json)").
pub(super) fn is_workflow_name(name: &str) -> bool {
    name.to_ascii_lowercase().ends_with(".nmrflow.json")
}

struct VendorBundle {
    label: &'static str,
    marker: &'static str,
    data_names: &'static [&'static str],
    members: &'static [&'static str],
}

const SPINSOLVE_DATA: &[&str] = &[
    "data.1d",
    "fid.1d",
    "spectrum.1d",
    "spectrum_processed.1d",
    "nmr_fid.dx",
];

const DROP_BUNDLES: &[VendorBundle] = &[
    VendorBundle {
        label: "Bruker acquisition",
        marker: "acqus",
        data_names: &["fid", "ser"],
        members: &[
            "acqus", "acqu2s", "fid", "ser", "vdlist", "vclist", "difflist", "nuslist", "title",
        ],
    },
    VendorBundle {
        label: "Bruker spectrum",
        marker: "procs",
        data_names: &["1r", "2rr"],
        members: &["procs", "proc2s", "1r", "1i", "2rr", "title"],
    },
    VendorBundle {
        label: "Varian acquisition",
        marker: "procpar",
        data_names: &["fid"],
        members: &["procpar", "fid"],
    },
    VendorBundle {
        label: "Spinsolve experiment",
        marker: "acqu.par",
        data_names: SPINSOLVE_DATA,
        members: &[
            "acqu.par",
            "data.1d",
            "fid.1d",
            "spectrum.1d",
            "spectrum_processed.1d",
            "nmr_fid.dx",
        ],
    },
];

pub(super) fn drop_name(path: &Path) -> String {
    path.file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| "dataset".into())
}

/// Extract a recognized vendor bundle (Bruker, Varian, or Spinsolve) from a
/// flat list of dropped files, leaving any unrelated files in `files`.
pub fn take_vendor_bundle(
    folder: &Path,
    files: &mut Vec<(String, Vec<u8>)>,
) -> Option<VirtualTree> {
    let count = |wanted: &str| {
        files
            .iter()
            .filter(|(name, _)| name.eq_ignore_ascii_case(wanted))
            .count()
    };
    let mut matching = DROP_BUNDLES.iter().filter(|bundle| {
        count(bundle.marker) == 1
            && bundle.data_names.iter().any(|name| count(name) == 1)
            && bundle.members.iter().all(|name| count(name) <= 1)
    });
    let bundle = matching.next()?;
    // Browser drops usually contain only filenames. Ambiguous matches can
    // describe distinct experiments, so keep them separate.
    if matching.next().is_some() {
        return None;
    }
    let label = folder.file_name().map_or_else(
        || bundle.label.into(),
        |name| name.to_string_lossy().into_owned(),
    );
    let mut tree = VirtualTree::new(label);
    let (members, independent): (Vec<_>, Vec<_>) =
        std::mem::take(files).into_iter().partition(|(name, _)| {
            bundle
                .members
                .iter()
                .any(|member| name.eq_ignore_ascii_case(member))
        });
    *files = independent;
    for (name, bytes) in members {
        let canonical = name.to_ascii_lowercase();
        if matches!(canonical.as_str(), "1r" | "1i") {
            tree.insert(format!("pdata/1/{canonical}"), bytes);
        } else {
            tree.insert(canonical, bytes);
        }
    }
    Some(tree)
}

pub(super) fn load_data_file(name: &str, bytes: Vec<u8>) -> nmr_io::Result<LoadedDataset> {
    let canonical = name.to_ascii_lowercase();
    if canonical.ends_with(".1d") && SPINSOLVE_DATA.contains(&canonical.as_str()) {
        let mut tree = VirtualTree::new(name);
        tree.insert(canonical, bytes);
        return nmr_io::spinsolve::load_spinsolve_tree(&tree);
    }
    load_from_bytes(name, &bytes)
}

#[cfg(not(target_arch = "wasm32"))]
pub(super) fn collect_folder(
    root: &Path,
    dir: &Path,
    tree: &mut VirtualTree,
    depth: usize,
) -> std::io::Result<()> {
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let p = entry.path();
        if p.is_dir() && depth > 0 {
            collect_folder(root, &p, tree, depth - 1)?;
        } else if p.is_file()
            && let Ok(rel) = p.strip_prefix(root)
            && let Ok(data) = std::fs::read(&p)
        {
            tree.insert(rel.to_string_lossy().as_ref(), data);
        }
    }
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
pub(super) fn spawn_task<F: std::future::Future<Output = ()> + Send + 'static>(fut: F) {
    std::thread::spawn(move || {
        // Minimal single-future executor on native thread
        use std::task::{Context, Wake, Waker};
        struct ThreadWaker(std::thread::Thread);
        impl Wake for ThreadWaker {
            fn wake(self: std::sync::Arc<Self>) {
                self.0.unpark();
            }
        }
        let waker = Waker::from(std::sync::Arc::new(ThreadWaker(std::thread::current())));
        let mut cx = Context::from_waker(&waker);
        let mut fut = std::pin::pin!(fut);
        while fut.as_mut().poll(&mut cx).is_pending() {
            std::thread::park();
        }
    });
}

#[cfg(target_arch = "wasm32")]
pub(super) fn spawn_task<F: std::future::Future<Output = ()> + 'static>(fut: F) {
    wasm_bindgen_futures::spawn_local(fut);
}

pub(super) fn trigger_save_bytes(
    filename: String,
    bytes: Vec<u8>,
    tx: Sender<AsyncLoadMsg>,
    ctx: egui::Context,
) {
    #[cfg(not(target_arch = "wasm32"))]
    {
        std::thread::spawn(move || {
            // Surface write failures: previously `let _ = fs::write(...)`
            // silently lost the user's export.
            match rfd::FileDialog::new().set_file_name(&filename).save_file() {
                Some(path) => match std::fs::write(&path, bytes) {
                    Ok(()) => {
                        let _ = tx.send(AsyncLoadMsg::Status(format!("Saved {}", path.display())));
                    }
                    Err(e) => {
                        let _ = tx.send(AsyncLoadMsg::Error(format!(
                            "Save failed ({}): {e}",
                            path.display()
                        )));
                    }
                },
                None => {
                    let _ = tx.send(AsyncLoadMsg::Status(format!("Save cancelled ({filename})")));
                }
            }
            ctx.request_repaint();
        });
    }
    #[cfg(target_arch = "wasm32")]
    {
        use wasm_bindgen::JsCast;
        let fail = |msg: String| {
            let _ = tx.send(AsyncLoadMsg::Error(msg));
            ctx.request_repaint();
        };
        let Some(window) = web_sys::window() else {
            fail(format!("Save failed ({filename}): no window"));
            return;
        };
        let Some(doc) = window.document() else {
            fail(format!("Save failed ({filename}): no document"));
            return;
        };
        let arr = js_sys::Uint8Array::from(bytes.as_slice());
        let parts = js_sys::Array::new();
        parts.push(&arr.buffer());
        let opts = web_sys::BlobPropertyBag::new();
        opts.set_type("application/octet-stream");
        match web_sys::Blob::new_with_u8_array_sequence_and_options(&parts, &opts) {
            Ok(blob) => match web_sys::Url::create_object_url_with_blob(&blob) {
                Ok(url) => {
                    let clicked = (|| -> Option<()> {
                        let el = doc.create_element("a").ok()?;
                        let a = el.dyn_into::<web_sys::HtmlAnchorElement>().ok()?;
                        a.set_href(&url);
                        a.set_download(&filename);
                        a.click();
                        Some(())
                    })()
                    .is_some();
                    let _ = web_sys::Url::revoke_object_url(&url);
                    if clicked {
                        let _ = tx.send(AsyncLoadMsg::Status(format!(
                            "Saved {filename} (download started)"
                        )));
                    } else {
                        let _ = tx.send(AsyncLoadMsg::Error(format!(
                            "Save failed ({filename}): could not trigger download"
                        )));
                    }
                    ctx.request_repaint();
                }
                Err(_) => fail(format!(
                    "Save failed ({filename}): could not create object URL"
                )),
            },
            Err(_) => fail(format!("Save failed ({filename}): could not create blob")),
        }
    }
}

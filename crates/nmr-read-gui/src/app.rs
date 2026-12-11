use crate::engine::{EvalResults, evaluate_graph, register_loaded_dataset};
use crate::nodes::{NmrNode, NodeOutput, WorkflowPreset, build_preset_snarl};
use crate::plot::{PlotViewState, show_plot_dock};
use egui::{Color32, Ui};
use egui_snarl::{
    InPin, NodeId, OutPin, Snarl,
    ui::{PinInfo, SnarlPin, SnarlStyle, SnarlViewer, SnarlWidget},
};
use nmr_core::{Signal1D, Signal2D};
use nmr_dsp::{BaselineMethod, SyntheticPreset, ThresholdMode, WaveletFamily, WindowType};
use nmr_io::export::{export_csv, export_peaks_csv};
use nmr_io::jcamp::write_jcamp_dx;
use nmr_io::pipe::write_nmrpipe_1d;
use nmr_io::{LoadedDataset, VirtualTree, load_from_bytes, load_from_virtual_tree};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, Sender};

enum AsyncLoadMsg {
    SingleFile { name: String, bytes: Vec<u8> },
    DroppedFiles {
        files: Vec<(PathBuf, Vec<u8>)>,
        failures: Vec<String>,
    },
    #[cfg(not(target_arch = "wasm32"))]
    VirtualDir(VirtualTree),
    #[cfg(not(target_arch = "wasm32"))]
    Loaded { name: String, ds: LoadedDataset },
    Status(String),
    Error(String),
}

/// Workflow files saved by this app (see "Save Workflow (.nmrflow.json)").
fn is_workflow_name(name: &str) -> bool {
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
        members: &["acqus", "acqu2s", "fid", "ser"],
    },
    VendorBundle {
        label: "Bruker spectrum",
        marker: "procs",
        data_names: &["1r"],
        members: &["procs", "proc2s", "1r", "1i"],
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

fn drop_name(path: &Path) -> String {
    path.file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| "dataset".into())
}

fn take_vendor_bundle(folder: &Path, files: &mut Vec<(String, Vec<u8>)>) -> Option<VirtualTree> {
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
    let (members, independent): (Vec<_>, Vec<_>) = std::mem::take(files)
        .into_iter()
        .partition(|(name, _)| {
            bundle.members.iter().any(|member| name.eq_ignore_ascii_case(member))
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

fn load_data_file(name: &str, bytes: Vec<u8>) -> nmr_io::Result<LoadedDataset> {
    let canonical = name.to_ascii_lowercase();
    if canonical.ends_with(".1d") && SPINSOLVE_DATA.contains(&canonical.as_str()) {
        let mut tree = VirtualTree::new(name);
        tree.insert(canonical, bytes);
        return nmr_io::spinsolve::load_spinsolve_tree(&tree);
    }
    load_from_bytes(name, &bytes)
}

/// First value (lowest node id) matching `pred`: deterministic, unlike
/// iterating a `HashMap` directly (which picked export targets at random).
fn first_by_node_id<'a, T>(
    outputs: &'a std::collections::HashMap<NodeId, T>,
    pred: impl Fn(&T) -> bool,
) -> Option<&'a T> {
    outputs
        .iter()
        .filter(|(_, v)| pred(v))
        .min_by_key(|(id, _)| id.0)
        .map(|(_, v)| v)
}

/// One-line summary of graph errors for the status bar, so errors stay
/// visible even when the offending node is scrolled out of view.
fn error_summary(errors: &std::collections::HashMap<NodeId, String>) -> Option<String> {
    let (id, first) = errors.iter().min_by_key(|(id, _)| id.0)?;
    Some(format!(
        "Graph errors ({}): node #{}: {}",
        errors.len(),
        id.0,
        first
    ))
}

pub struct NmrReadApp {
    pub snarl: Snarl<NmrNode>,
    pub datasets_1d: BTreeMap<String, Signal1D>,
    pub datasets_2d: BTreeMap<String, Signal2D>,
    pub eval: EvalResults,
    pub plot_state: PlotViewState,
    pub dirty: bool,
    pub status_msg: String,
    rx: Receiver<AsyncLoadMsg>,
    tx: Sender<AsyncLoadMsg>,
}

impl Default for NmrReadApp {
    fn default() -> Self {
        let snarl = build_preset_snarl(WorkflowPreset::EthanolDenoiseCompare);
        let datasets_1d = BTreeMap::new();
        let datasets_2d = BTreeMap::new();
        let eval = evaluate_graph(&snarl, &datasets_1d, &datasets_2d);
        let (tx, rx) = std::sync::mpsc::channel();
        Self {
            snarl,
            datasets_1d,
            datasets_2d,
            eval,
            plot_state: PlotViewState::default(),
            dirty: false,
            status_msg: "Ready — Pure-Rust NMR Studio (Desktop & Wasm)".into(),
            rx,
            tx,
        }
    }
}

impl NmrReadApp {
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        cc.egui_ctx.set_visuals(egui::Visuals::dark());
        Self::default()
    }

    fn poll_async_loads(&mut self) {
        while let Ok(msg) = self.rx.try_recv() {
            match msg {
                AsyncLoadMsg::SingleFile { name, bytes } => {
                    if is_workflow_name(&name) {
                        self.apply_workflow_bytes(&name, &bytes);
                        continue;
                    }
                    match load_data_file(&name, bytes) {
                        Ok(ds) => self.attach_loaded_dataset(name, ds),
                        Err(e) => self.status_msg = format!("Load error ({name}): {e}"),
                    }
                }
                AsyncLoadMsg::DroppedFiles { files, failures } => {
                    self.apply_dropped_files(files, failures);
                }
                #[cfg(not(target_arch = "wasm32"))]
                AsyncLoadMsg::VirtualDir(tree) => {
                    let name = tree.root_name.clone();
                    match load_from_virtual_tree(&tree) {
                        Ok(ds) => self.attach_loaded_dataset(name, ds),
                        Err(e) => self.status_msg = format!("Folder load error ({name}): {e}"),
                    }
                }
                #[cfg(not(target_arch = "wasm32"))]
                AsyncLoadMsg::Loaded { name, ds } => {
                    self.attach_loaded_dataset(name, ds);
                }
                AsyncLoadMsg::Status(s) => {
                    self.status_msg = s;
                }
                AsyncLoadMsg::Error(e) => {
                    self.status_msg = format!("Error: {e}");
                }
            }
        }
    }

    /// Replace the graph from `.nmrflow.json` bytes. On parse failure the
    /// current graph is kept untouched (no data loss from a bad file).
    fn apply_workflow_bytes(&mut self, name: &str, bytes: &[u8]) {
        match serde_json::from_slice::<Snarl<NmrNode>>(bytes) {
            Ok(loaded_snarl) => {
                self.snarl = loaded_snarl;
                self.dirty = true;
                self.status_msg = format!("Loaded workflow: {name}");
            }
            Err(e) => {
                self.status_msg = format!("Invalid workflow ({name}): {e} — current graph kept");
            }
        }
    }

    fn attach_loaded_dataset(&mut self, name: String, ds: LoadedDataset) {
        let (is_2d, key) = register_loaded_dataset(
            name,
            ds,
            &mut self.datasets_1d,
            &mut self.datasets_2d,
        );
        let pos = egui::pos2(60.0, 60.0 + (self.datasets_1d.len() + self.datasets_2d.len()) as f32 * 40.0);
        if is_2d {
            self.snarl
                .insert_node(pos, NmrNode::LoadedDataset2D { dataset_key: key.clone() });
            self.status_msg = format!("Loaded 2D dataset: {key}");
        } else {
            self.snarl
                .insert_node(pos, NmrNode::LoadedDataset1D { dataset_key: key.clone() });
            self.status_msg = format!("Loaded 1D dataset: {key}");
        }
        self.dirty = true;
    }

    fn handle_dropped_files(&mut self, ctx: &egui::Context) {
        let dropped = ctx.input_mut(|input| std::mem::take(&mut input.raw.dropped_files));
        if dropped.is_empty() {
            return;
        }

        let tx = self.tx.clone();
        let ctx = ctx.clone();
        spawn_task(async move {
            let mut files = Vec::new();
            let mut failures = Vec::new();
            for file in dropped {
                let path = file.path().to_path_buf();

                #[cfg(not(target_arch = "wasm32"))]
                if path.is_dir() {
                    let name = drop_name(&path);
                    match nmr_io::load_from_path(&path) {
                        Ok(ds) => {
                            let _ = tx.send(AsyncLoadMsg::Loaded { name, ds });
                        }
                        Err(error) => failures.push(format!("{name}: {error}")),
                    }
                    continue;
                }

                #[cfg(not(target_arch = "wasm32"))]
                let bytes = file.bytes();
                #[cfg(target_arch = "wasm32")]
                let bytes = file.bytes_async().await;

                match bytes {
                    Ok(bytes) => files.push((path, bytes)),
                    Err(error) => failures.push(format!("{}: {error}", drop_name(&path))),
                }
            }
            let _ = tx.send(AsyncLoadMsg::DroppedFiles { files, failures });
            ctx.request_repaint();
        });
    }

    fn apply_dropped_files(
        &mut self,
        files: Vec<(PathBuf, Vec<u8>)>,
        mut failures: Vec<String>,
    ) {
        let mut workflows = Vec::new();
        let mut directories: BTreeMap<_, Vec<_>> = BTreeMap::new();
        for (path, bytes) in files {
            let name = drop_name(&path);
            if is_workflow_name(&name) {
                workflows.push((name, bytes));
            } else {
                let folder = path.parent().unwrap_or_else(|| Path::new("")).to_path_buf();
                directories.entry(folder).or_default().push((name, bytes));
            }
        }

        let mut datasets = Vec::new();
        for (folder, mut files) in directories {
            if let Some(tree) = take_vendor_bundle(&folder, &mut files) {
                let name = tree.root_name.clone();
                match load_from_virtual_tree(&tree) {
                    Ok(ds) => datasets.push((name, ds)),
                    Err(error) => failures.push(format!("{name}: {error}")),
                }
            }
            for (name, bytes) in files {
                match load_data_file(&name, bytes) {
                    Ok(ds) => datasets.push((name, ds)),
                    Err(error) => failures.push(format!("{name}: {error}")),
                }
            }
        }
        let loaded = datasets.len();
        let mut names = BTreeSet::new();
        for (base, ds) in datasets {
            let mut name = base.clone();
            let mut suffix = 1;
            while !names.insert(name.clone()) {
                suffix += 1;
                name = format!("{base} ({suffix})");
            }
            self.attach_loaded_dataset(name, ds);
        }
        if loaded > 1 {
            self.status_msg = format!("Loaded {loaded} datasets");
        }

        // A saved graph can reference datasets from the same drop.
        for (name, bytes) in workflows {
            self.apply_workflow_bytes(&name, &bytes);
        }
        if !failures.is_empty() {
            self.status_msg.push_str(&format!(" (drop errors: {})", failures.join("; ")));
        }
    }

    fn spawn_open_file_dialog(&self, ctx: &egui::Context) {
        let tx = self.tx.clone();
        let ctx = ctx.clone();
        spawn_task(async move {
            let file = rfd::AsyncFileDialog::new()
                .set_title("Open NMR File, ZIP Archive, or NMR Workflow")
                .add_filter(
                    "NMR data and workflows",
                    &[
                        "jdx", "dx", "jdf", "ft1", "ft2", "fid", "ucsf", "nmrML", "csv", "tsv",
                        "txt", "1d", "zip", "json",
                    ],
                )
                .pick_file()
                .await;
            if let Some(f) = file {
                let name = f.file_name();
                let bytes = f.read().await;
                let _ = tx.send(AsyncLoadMsg::SingleFile { name, bytes });
                ctx.request_repaint();
            }
        });
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn spawn_open_folder_dialog(&self, ctx: &egui::Context) {
        let tx = self.tx.clone();
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            if let Some(path) = rfd::FileDialog::new()
                .set_title("Open Bruker / Varian / Spinsolve Directory")
                .pick_folder()
            {
                let name = path
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("experiment")
                    .to_string();
                // Prefer the direct path load: previously its result was
                // dropped and the folder re-read as a byte tree, so a
                // successful load was lost if tree collection then failed.
                match nmr_io::load_from_path(&path) {
                    Ok(ds) => {
                        let _ = tx.send(AsyncLoadMsg::Loaded { name, ds });
                    }
                    Err(e) => {
                        let mut tree = VirtualTree::new(name.clone());
                        match collect_folder(&path, &path, &mut tree, 3) {
                            Ok(()) => {
                                let _ = tx.send(AsyncLoadMsg::VirtualDir(tree));
                            }
                            Err(ce) => {
                                let _ = tx.send(AsyncLoadMsg::Error(format!(
                                    "{name}: {e}; reading folder as files also failed: {ce}"
                                )));
                            }
                        }
                    }
                }
                ctx.request_repaint();
            }
        });
    }

    fn first_visible_1d(&self) -> Option<&Signal1D> {
        // Lowest node id wins, so exports are deterministic when several
        // plots are visible (HashMap iteration order is not).
        first_by_node_id(&self.eval.outputs, |v| {
            matches!(v, NodeOutput::Plot1D { visible: true, .. })
        })
        .and_then(|v| match v {
            NodeOutput::Plot1D { signal, .. } => Some(signal),
            _ => None,
        })
    }

    fn first_peaks(&self) -> Option<&nmr_core::PeakList> {
        first_by_node_id(&self.eval.outputs, |v| matches!(v, NodeOutput::Peaks(_)))
            .and_then(|v| match v {
                NodeOutput::Peaks(p) => Some(p),
                _ => None,
            })
    }

    fn add_node_centered(&mut self, node: NmrNode) {
        let offset = (self.snarl.node_ids().count() as f32 % 8.0) * 28.0;
        self.snarl.insert_node(egui::pos2(260.0 + offset, 180.0 + offset), node);
        self.dirty = true;
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn collect_folder(
    root: &std::path::Path,
    dir: &std::path::Path,
    tree: &mut VirtualTree,
    depth: usize,
) -> std::io::Result<()> {
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let p = entry.path();
        if p.is_dir() && depth > 0 {
            collect_folder(root, &p, tree, depth - 1)?;
        } else if p.is_file() {
            if let Ok(rel) = p.strip_prefix(root) {
                if let Ok(data) = std::fs::read(&p) {
                    tree.insert(rel.to_string_lossy().as_ref(), data);
                }
            }
        }
    }
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
fn spawn_task<F: std::future::Future<Output = ()> + Send + 'static>(fut: F) {
    std::thread::spawn(move || {
        // Minimal single-future executor on native thread
        use std::task::{Context, Poll, Wake, Waker};
        struct ThreadWaker(std::thread::Thread);
        impl Wake for ThreadWaker {
            fn wake(self: std::sync::Arc<Self>) {
                self.0.unpark();
            }
        }
        let waker = Waker::from(std::sync::Arc::new(ThreadWaker(std::thread::current())));
        let mut cx = Context::from_waker(&waker);
        let mut fut = std::pin::pin!(fut);
        while let Poll::Pending = fut.as_mut().poll(&mut cx) {
            std::thread::park();
        }
    });
}

#[cfg(target_arch = "wasm32")]
fn spawn_task<F: std::future::Future<Output = ()> + 'static>(fut: F) {
    wasm_bindgen_futures::spawn_local(fut);
}

fn trigger_save_bytes(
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
                        let _ = tx.send(AsyncLoadMsg::Status(format!(
                            "Saved {}",
                            path.display()
                        )));
                    }
                    Err(e) => {
                        let _ = tx.send(AsyncLoadMsg::Error(format!(
                            "Save failed ({}): {e}",
                            path.display()
                        )));
                    }
                },
                None => {
                    let _ = tx.send(AsyncLoadMsg::Status(format!(
                        "Save cancelled ({filename})"
                    )));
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
                Err(_) => fail(format!("Save failed ({filename}): could not create object URL")),
            },
            Err(_) => fail(format!("Save failed ({filename}): could not create blob")),
        }
    }
}

impl eframe::App for NmrReadApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.poll_async_loads();
        self.handle_dropped_files(&ctx);

        // Top menu bar
        egui::Panel::top("top_bar").show(ui, |ui| {
            egui::MenuBar::new().ui(ui, |ui| {
                ui.strong("⚛ NMR-READ");
                ui.separator();

                ui.menu_button("File", |ui| {
                    if ui.button("Open File / ZIP / Workflow...").clicked() {
                        self.spawn_open_file_dialog(&ctx);
                        ui.close();
                    }
                    #[cfg(not(target_arch = "wasm32"))]
                    if ui.button("Open Bruker / Varian / Spinsolve Folder...").clicked() {
                        self.spawn_open_folder_dialog(&ctx);
                        ui.close();
                    }
                    ui.separator();
                    if ui.button("Save Workflow (.nmrflow.json)...").clicked() {
                        match serde_json::to_string_pretty(&self.snarl) {
                            Ok(json) => trigger_save_bytes(
                                "workflow.nmrflow.json".into(),
                                json.into_bytes(),
                                self.tx.clone(),
                                ctx.clone(),
                            ),
                            Err(e) => {
                                self.status_msg = format!("Save workflow failed: {e}")
                            }
                        }
                        ui.close();
                    }
                    // Exports now say why nothing happened instead of
                    // silently closing the menu when there is nothing to save.
                    if ui.button("Export Active Spectrum -> CSV").clicked() {
                        match self.first_visible_1d() {
                            Some(sig) => trigger_save_bytes(
                                "spectrum.csv".into(),
                                export_csv(sig).into_bytes(),
                                self.tx.clone(),
                                ctx.clone(),
                            ),
                            None => {
                                self.status_msg = "Nothing to export: no visible 1D spectrum \
                                    (connect a signal to a visible 1D Spectrum Plot node)"
                                    .into()
                            }
                        }
                        ui.close();
                    }
                    if ui.button("Export Active Spectrum -> JCAMP-DX (.jdx)").clicked() {
                        match self.first_visible_1d() {
                            Some(sig) => trigger_save_bytes(
                                "spectrum.jdx".into(),
                                write_jcamp_dx(sig).into_bytes(),
                                self.tx.clone(),
                                ctx.clone(),
                            ),
                            None => {
                                self.status_msg = "Nothing to export: no visible 1D spectrum \
                                    (connect a signal to a visible 1D Spectrum Plot node)"
                                    .into()
                            }
                        }
                        ui.close();
                    }
                    if ui.button("Export Active Spectrum -> NMRPipe (.ft1)").clicked() {
                        match self.first_visible_1d() {
                            Some(sig) => trigger_save_bytes(
                                "spectrum.ft1".into(),
                                write_nmrpipe_1d(sig),
                                self.tx.clone(),
                                ctx.clone(),
                            ),
                            None => {
                                self.status_msg = "Nothing to export: no visible 1D spectrum \
                                    (connect a signal to a visible 1D Spectrum Plot node)"
                                    .into()
                            }
                        }
                        ui.close();
                    }
                    if ui.button("Export Peaks -> CSV").clicked() {
                        match self.first_peaks() {
                            Some(p) => trigger_save_bytes(
                                "peaks.csv".into(),
                                export_peaks_csv(p).into_bytes(),
                                self.tx.clone(),
                                ctx.clone(),
                            ),
                            None => {
                                self.status_msg =
                                    "Nothing to export: no peak picking output in the graph"
                                        .into()
                            }
                        }
                        ui.close();
                    }
                });

                ui.menu_button("Presets", |ui| {
                    if ui.button("1H Ethanol: Noisy vs Wavelet vs Cadzow").clicked() {
                        self.snarl = build_preset_snarl(WorkflowPreset::EthanolDenoiseCompare);
                        self.dirty = true;
                        ui.close();
                    }
                    if ui.button("1H Ethylbenzene: Apod + Auto-Phase + arPLS Baseline").clicked() {
                        self.snarl = build_preset_snarl(WorkflowPreset::PhaseAndBaseline);
                        self.dirty = true;
                        ui.close();
                    }
                    if ui.button("2D COSY FFT & Heatmap").clicked() {
                        self.snarl = build_preset_snarl(WorkflowPreset::Cosy2D);
                        self.dirty = true;
                        ui.close();
                    }
                });

                ui.separator();
                if ui.button("⟳ Re-run Graph").clicked() {
                    self.dirty = true;
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.weak(&self.status_msg);
                });
            });
        });

        // Left sidebar: Add Node Palette + Loaded Datasets
        egui::Panel::left("palette_panel")
            .resizable(true)
            .default_size(210.0)
            .show(ui, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    ui.heading("Node Palette");
                    ui.weak("Click to add onto graph");
                    ui.separator();

                    ui.strong("Sources");
                    if ui.button("+ Synthetic 1D FID").clicked() {
                        self.add_node_centered(NmrNode::default_synthetic_ethanol());
                    }
                    if ui.button("+ Synthetic 2D COSY").clicked() {
                        self.add_node_centered(NmrNode::Synthetic2DCosy {
                            rows: 128,
                            cols: 128,
                            noise_sigma: 0.05,
                            seed: 12,
                        });
                    }
                    ui.add_space(6.0);

                    ui.strong("Conditioning");
                    if ui.button("+ Digital Filter Removal").clicked() {
                        self.add_node_centered(NmrNode::RemoveDigitalFilter {
                            use_override: false,
                            grpdly_override: 68.0,
                        });
                    }
                    if ui.button("+ DC Offset Removal").clicked() {
                        self.add_node_centered(NmrNode::DcOffset { tail_fraction: 0.15 });
                    }
                    if ui.button("+ Apodization Window").clicked() {
                        self.add_node_centered(NmrNode::default_apodization());
                    }
                    if ui.button("+ Zero Fill").clicked() {
                        self.add_node_centered(NmrNode::ZeroFill { multiplier: 2 });
                    }
                    ui.add_space(6.0);

                    ui.strong("Denoising");
                    if ui.button("+ Wavelet Denoise (SWT)").clicked() {
                        self.add_node_centered(NmrNode::default_wavelet());
                    }
                    if ui.button("+ Cadzow Hankel SVD").clicked() {
                        self.add_node_centered(NmrNode::default_cadzow());
                    }
                    if ui.button("+ Savitzky-Golay").clicked() {
                        self.add_node_centered(NmrNode::SavitzkyGolay {
                            half_window: 4,
                            poly_order: 2,
                        });
                    }
                    ui.add_space(6.0);

                    ui.strong("Transform & Spectral");
                    if ui.button("+ 1D FFT").clicked() {
                        self.add_node_centered(NmrNode::Fft1D {
                            half_first_point: true,
                        });
                    }
                    if ui.button("+ 1D IFFT").clicked() {
                        self.add_node_centered(NmrNode::Ifft1D);
                    }
                    if ui.button("+ Phase Correction").clicked() {
                        self.add_node_centered(NmrNode::PhaseCorrect {
                            phi0_deg: 0.0,
                            phi1_deg: 0.0,
                            pivot_frac: 0.5,
                            auto_entropy: true,
                            allow_first_order: false,
                        });
                    }
                    if ui.button("+ Baseline Correction").clicked() {
                        self.add_node_centered(NmrNode::BaselineCorrect {
                            method: BaselineMethod::ArPls,
                            lambda_exp: 6.0,
                            poly_degree: 3,
                        });
                    }
                    if ui.button("+ 2D FFT").clicked() {
                        self.add_node_centered(NmrNode::Fft2D { transform_f1: true });
                    }
                    ui.add_space(6.0);

                    ui.strong("Analysis & Output");
                    if ui.button("+ Peak Picking").clicked() {
                        self.add_node_centered(NmrNode::PeakPick {
                            snr_threshold: 6.0,
                            min_separation_pts: 4,
                            use_magnitude: false,
                        });
                    }
                    if ui.button("+ Compare SNR / SSIM").clicked() {
                        self.add_node_centered(NmrNode::CompareMetrics {
                            label: "Comparison".into(),
                        });
                    }
                    if ui.button("+ 1D Spectrum Plot").clicked() {
                        self.add_node_centered(NmrNode::SpectrumPlot1D {
                            label: "Spectrum".into(),
                            visible: true,
                            show_real: true,
                            show_imag: false,
                            show_magnitude: false,
                            show_baseline: false,
                        });
                    }
                    if ui.button("+ 2D Heatmap Plot").clicked() {
                        self.add_node_centered(NmrNode::HeatmapPlot2D {
                            label: "2D Map".into(),
                            visible: true,
                            use_magnitude: true,
                            floor_pct: 5.0,
                        });
                    }

                    ui.separator();
                    ui.strong("Supported Formats");
                    ui.small("Bruker (fid/ser/1r), Varian, JEOL (.jdf), Spinsolve (.1d/.dx), NMRPipe, Sparky (.ucsf), JCAMP-DX, nmrML, CSV, ZIP");
                    if !self.datasets_1d.is_empty() || !self.datasets_2d.is_empty() {
                        ui.separator();
                        ui.strong("Loaded Datasets");
                        for (k, s) in &self.datasets_1d {
                            ui.small(format!("1D: {k} ({} pts, {:?})", s.len(), s.meta.format));
                        }
                        for (k, s) in &self.datasets_2d {
                            ui.small(format!("2D: {k} ({}x{}, {:?})", s.rows, s.cols, s.meta.format));
                        }
                    }
                });
            });

        // Bottom dock: Interactive 1D/2D NMR Plots & Metrics
        egui::Panel::bottom("plot_dock")
            .resizable(true)
            .default_size(330.0)
            .min_size(180.0)
            .show(ui, |ui| {
                show_plot_dock(ui, &self.eval, &mut self.plot_state);
            });

        // Center: Interactive Node Graph Canvas
        egui::CentralPanel::default().show(ui, |ui| {
            let mut viewer = NmrSnarlViewer {
                dirty: &mut self.dirty,
                status_msg: &mut self.status_msg,
                eval: &self.eval,
                dataset_keys_1d: self.datasets_1d.keys().cloned().collect(),
                dataset_keys_2d: self.datasets_2d.keys().cloned().collect(),
            };
            let style = SnarlStyle::new();
            SnarlWidget::new()
                .id_salt("nmr_read_snarl")
                .style(style)
                .show(&mut self.snarl, &mut viewer, ui);
        });

        if self.dirty {
            self.eval = evaluate_graph(&self.snarl, &self.datasets_1d, &self.datasets_2d);
            self.plot_state.textures_2d.clear();
            self.dirty = false;
            ctx.request_repaint();
            // Keep errors visible in the status bar (e.g. after loading a
            // workflow whose graph has a cycle), not only on node bodies.
            if let Some(summary) = error_summary(&self.eval.errors) {
                self.status_msg = summary;
            }
        }
    }
}

struct NmrSnarlViewer<'a> {
    dirty: &'a mut bool,
    status_msg: &'a mut String,
    eval: &'a EvalResults,
    dataset_keys_1d: Vec<String>,
    dataset_keys_2d: Vec<String>,
}

impl SnarlViewer<NmrNode> for NmrSnarlViewer<'_> {
    fn title(&mut self, node: &NmrNode) -> String {
        node.title().to_string()
    }

    fn inputs(&mut self, node: &NmrNode) -> usize {
        node.input_pins().len()
    }

    fn outputs(&mut self, node: &NmrNode) -> usize {
        node.output_pins().len()
    }

    fn show_input(&mut self, pin: &InPin, ui: &mut Ui, snarl: &mut Snarl<NmrNode>) -> impl SnarlPin + 'static {
        let (label, kind) = snarl[pin.id.node].input_pins()[pin.id.input];
        ui.label(label);
        PinInfo::circle().with_fill(kind.color())
    }

    fn show_output(&mut self, pin: &OutPin, ui: &mut Ui, snarl: &mut Snarl<NmrNode>) -> impl SnarlPin + 'static {
        let (label, kind) = snarl[pin.id.node].output_pins()[pin.id.output];
        ui.label(label);
        PinInfo::circle().with_fill(kind.color())
    }

    fn has_body(&mut self, _node: &NmrNode) -> bool {
        true
    }

    fn show_body(
        &mut self,
        node_id: NodeId,
        _inputs: &[InPin],
        _outputs: &[OutPin],
        ui: &mut Ui,
        snarl: &mut Snarl<NmrNode>,
    ) {
        let mut changed = false;
        let node = &mut snarl[node_id];

        match node {
            NmrNode::Synthetic1D {
                preset,
                points,
                noise_sigma,
                ..
            } => {
                egui::ComboBox::from_id_salt(("syn_preset", node_id))
                    .selected_text(format!("{preset:?}"))
                    .show_ui(ui, |ui| {
                        for p in [
                            SyntheticPreset::Ethanol,
                            SyntheticPreset::Ethylbenzene,
                            SyntheticPreset::TwoPeaks,
                        ] {
                            if ui.selectable_value(preset, p, format!("{p:?}")).changed() {
                                changed = true;
                            }
                        }
                    });
                changed |= ui
                    .add(egui::Slider::new(points, 128..=8192).text("Points"))
                    .changed();
                changed |= ui
                    .add(egui::Slider::new(noise_sigma, 0.0..=1.5).text("Noise"))
                    .changed();
            }
            NmrNode::Synthetic2DCosy {
                rows,
                cols,
                noise_sigma,
                ..
            } => {
                changed |= ui.add(egui::Slider::new(rows, 32..=256).text("Rows")).changed();
                changed |= ui.add(egui::Slider::new(cols, 32..=256).text("Cols")).changed();
                changed |= ui
                    .add(egui::Slider::new(noise_sigma, 0.0..=0.5).text("Noise"))
                    .changed();
            }
            NmrNode::LoadedDataset1D { dataset_key } => {
                egui::ComboBox::from_id_salt(("ds1d", node_id))
                    .selected_text(if dataset_key.is_empty() {
                        "Select..."
                    } else {
                        dataset_key.as_str()
                    })
                    .show_ui(ui, |ui| {
                        for k in &self.dataset_keys_1d {
                            if ui.selectable_value(dataset_key, k.clone(), k).changed() {
                                changed = true;
                            }
                        }
                    });
            }
            NmrNode::LoadedDataset2D { dataset_key } => {
                egui::ComboBox::from_id_salt(("ds2d", node_id))
                    .selected_text(if dataset_key.is_empty() {
                        "Select..."
                    } else {
                        dataset_key.as_str()
                    })
                    .show_ui(ui, |ui| {
                        for k in &self.dataset_keys_2d {
                            if ui.selectable_value(dataset_key, k.clone(), k).changed() {
                                changed = true;
                            }
                        }
                    });
            }
            NmrNode::RemoveDigitalFilter {
                use_override,
                grpdly_override,
            } => {
                changed |= ui.checkbox(use_override, "Override GRPDLY").changed();
                if *use_override {
                    changed |= ui
                        .add(egui::DragValue::new(grpdly_override).speed(0.1).prefix("pts: "))
                        .changed();
                }
            }
            NmrNode::DcOffset { tail_fraction } => {
                changed |= ui
                    .add(egui::Slider::new(tail_fraction, 0.02..=0.5).text("Tail"))
                    .changed();
            }
            NmrNode::Apodization { config } => {
                egui::ComboBox::from_id_salt(("apod", node_id))
                    .selected_text(format!("{:?}", config.window))
                    .show_ui(ui, |ui| {
                        for w in [
                            WindowType::Exponential,
                            WindowType::LorentzToGauss,
                            WindowType::SineBell,
                            WindowType::Hanning,
                            WindowType::Hamming,
                        ] {
                            if ui
                                .selectable_value(&mut config.window, w, format!("{w:?}"))
                                .changed()
                            {
                                changed = true;
                            }
                        }
                    });
                changed |= ui
                    .add(egui::Slider::new(&mut config.lb_hz, -5.0..=15.0).text("LB (Hz)"))
                    .changed();
            }
            NmrNode::ZeroFill { multiplier } => {
                changed |= ui
                    .add(egui::Slider::new(multiplier, 1..=8).text("x Fill"))
                    .changed();
            }
            NmrNode::WaveletDenoise { config } => {
                egui::ComboBox::from_id_salt(("wav_fam", node_id))
                    .selected_text(format!("{:?}", config.family))
                    .show_ui(ui, |ui| {
                        for f in [
                            WaveletFamily::Haar,
                            WaveletFamily::Db2,
                            WaveletFamily::Db4,
                            WaveletFamily::Db6,
                            WaveletFamily::Sym4,
                        ] {
                            if ui
                                .selectable_value(&mut config.family, f, format!("{f:?}"))
                                .changed()
                            {
                                changed = true;
                            }
                        }
                    });
                egui::ComboBox::from_id_salt(("wav_mode", node_id))
                    .selected_text(format!("{:?}", config.mode))
                    .show_ui(ui, |ui| {
                        for m in [ThresholdMode::Soft, ThresholdMode::Hard, ThresholdMode::Garrote] {
                            if ui
                                .selectable_value(&mut config.mode, m, format!("{m:?}"))
                                .changed()
                            {
                                changed = true;
                            }
                        }
                    });
                changed |= ui
                    .add(egui::Slider::new(&mut config.levels, 1..=7).text("Levels"))
                    .changed();
                changed |= ui
                    .add(egui::Slider::new(&mut config.threshold_scale, 0.1..=3.0).text("Scale"))
                    .changed();
            }
            NmrNode::CadzowDenoise { config } => {
                changed |= ui
                    .add(egui::Slider::new(&mut config.rank, 1..=64).text("Rank"))
                    .changed();
                changed |= ui
                    .add(egui::Slider::new(&mut config.iterations, 1..=8).text("Iters"))
                    .changed();
                changed |= ui
                    .add(egui::Slider::new(&mut config.pencil_fraction, 0.15..=0.5).text("Pencil"))
                    .changed();
            }
            NmrNode::SavitzkyGolay {
                half_window,
                poly_order,
            } => {
                changed |= ui
                    .add(egui::Slider::new(half_window, 1..=20).text("HalfWin"))
                    .changed();
                changed |= ui
                    .add(egui::Slider::new(poly_order, 1..=4).text("Degree"))
                    .changed();
            }
            NmrNode::Fft1D { half_first_point } => {
                changed |= ui.checkbox(half_first_point, "Half 1st point").changed();
            }
            NmrNode::Ifft1D => {}
            NmrNode::PhaseCorrect {
                phi0_deg,
                phi1_deg,
                auto_entropy,
                allow_first_order,
                ..
            } => {
                changed |= ui.checkbox(auto_entropy, "Auto (Entropy)").changed();
                if *auto_entropy {
                    changed |= ui.checkbox(allow_first_order, "Allow PH1").changed();
                } else {
                    changed |= ui
                        .add(egui::Slider::new(phi0_deg, -180.0..=180.0).text("PH0"))
                        .changed();
                    changed |= ui
                        .add(egui::Slider::new(phi1_deg, -180.0..=180.0).text("PH1"))
                        .changed();
                }
            }
            NmrNode::BaselineCorrect {
                method,
                lambda_exp,
                poly_degree,
            } => {
                egui::ComboBox::from_id_salt(("bl_method", node_id))
                    .selected_text(format!("{method:?}"))
                    .show_ui(ui, |ui| {
                        for m in [BaselineMethod::ArPls, BaselineMethod::Polynomial] {
                            if ui.selectable_value(method, m, format!("{m:?}")).changed() {
                                changed = true;
                            }
                        }
                    });
                match method {
                    BaselineMethod::ArPls => {
                        changed |= ui
                            .add(egui::Slider::new(lambda_exp, 2.0..=8.0).text("log10(λ)"))
                            .changed();
                    }
                    BaselineMethod::Polynomial => {
                        changed |= ui
                            .add(egui::Slider::new(poly_degree, 1..=7).text("Degree"))
                            .changed();
                    }
                }
            }
            NmrNode::Fft2D { transform_f1 } => {
                changed |= ui.checkbox(transform_f1, "Transform F1").changed();
            }
            NmrNode::PeakPick {
                snr_threshold,
                min_separation_pts,
                use_magnitude,
            } => {
                changed |= ui
                    .add(egui::Slider::new(snr_threshold, 2.0..=30.0).text("SNR Min"))
                    .changed();
                changed |= ui
                    .add(egui::Slider::new(min_separation_pts, 1..=32).text("Sep pts"))
                    .changed();
                changed |= ui.checkbox(use_magnitude, "Magnitude").changed();
            }
            NmrNode::CompareMetrics { label } => {
                changed |= ui.text_edit_singleline(label).changed();
                if let Some(NodeOutput::Metrics(m)) = self.eval.outputs.get(&node_id) {
                    ui.colored_label(
                        Color32::from_rgb(0x81, 0xc7, 0x84),
                        format!("SNR: {:.1} dB", m.snr_db),
                    );
                    if let Some(ssim) = m.ssim {
                        ui.small(format!("SSIM: {ssim:.4} | RMSE: {:.4}", m.rmse.unwrap_or(0.0)));
                    }
                }
            }
            NmrNode::SpectrumPlot1D {
                label,
                visible,
                show_real,
                show_imag,
                show_magnitude,
                show_baseline,
            } => {
                changed |= ui.text_edit_singleline(label).changed();
                ui.horizontal(|ui| {
                    ui.checkbox(visible, "Vis");
                    ui.checkbox(show_real, "Re");
                    ui.checkbox(show_imag, "Im");
                    ui.checkbox(show_magnitude, "|M|");
                    ui.checkbox(show_baseline, "BL");
                });
            }
            NmrNode::HeatmapPlot2D {
                label,
                visible,
                use_magnitude,
                floor_pct,
            } => {
                changed |= ui.text_edit_singleline(label).changed();
                ui.checkbox(visible, "Visible");
                ui.checkbox(use_magnitude, "Magnitude");
                changed |= ui
                    .add(egui::Slider::new(floor_pct, 0.0..=50.0).text("Floor %"))
                    .changed();
            }
        }

        if let Some(err) = self.eval.errors.get(&node_id) {
            ui.colored_label(Color32::LIGHT_RED, err);
        } else if let Some(ms) = self.eval.timings_ms.get(&node_id) {
            ui.weak(format!("{ms:.2} ms"));
        }

        if changed {
            *self.dirty = true;
        }
    }

    fn has_node_menu(&mut self, _node: &NmrNode) -> bool {
        true
    }

    fn show_node_menu(
        &mut self,
        node: NodeId,
        _inputs: &[InPin],
        _outputs: &[OutPin],
        ui: &mut Ui,
        snarl: &mut Snarl<NmrNode>,
    ) {
        if ui.button("Delete Node").clicked() {
            snarl.remove_node(node);
            *self.dirty = true;
            ui.close();
        }
    }

    fn connect(&mut self, from: &OutPin, to: &InPin, snarl: &mut Snarl<NmrNode>) {
        let (out_label, out_kind) = snarl[from.id.node].output_pins()[from.id.output];
        let (in_label, in_kind) = snarl[to.id.node].input_pins()[to.id.input];
        if from.id.node == to.id.node {
            *self.status_msg =
                "Cannot connect a node to itself: that would create a cycle".into();
            return;
        }
        if out_kind != in_kind {
            // Previously rejected silently; the drag appeared to do nothing.
            *self.status_msg = format!(
                "Cannot connect '{out_label}' into '{in_label}': pin kinds differ ({} output into {} input)",
                match out_kind {
                    crate::nodes::PinKind::Signal1D => "1D signal",
                    crate::nodes::PinKind::Signal2D => "2D signal",
                    crate::nodes::PinKind::PeakList => "peak list",
                },
                match in_kind {
                    crate::nodes::PinKind::Signal1D => "1D signal",
                    crate::nodes::PinKind::Signal2D => "2D signal",
                    crate::nodes::PinKind::PeakList => "peak list",
                }
            );
            return;
        }
        for &remote in &to.remotes {
            snarl.disconnect(remote, to.id);
        }
        snarl.connect(from.id, to.id);
        *self.dirty = true;
    }

    fn disconnect(&mut self, from: &OutPin, to: &InPin, snarl: &mut Snarl<NmrNode>) {
        snarl.disconnect(from.id, to.id);
        *self.dirty = true;
    }

    fn drop_inputs(&mut self, pin: &InPin, snarl: &mut Snarl<NmrNode>) {
        snarl.drop_inputs(pin.id);
        *self.dirty = true;
    }

    fn drop_outputs(&mut self, pin: &OutPin, snarl: &mut Snarl<NmrNode>) {
        snarl.drop_outputs(pin.id);
        *self.dirty = true;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nodes::WorkflowPreset;
    use std::collections::HashMap;

    #[test]
    fn workflow_name_detection_is_case_insensitive() {
        assert!(is_workflow_name("exp.nmrflow.json"));
        assert!(is_workflow_name("EXP.NMRFLOW.JSON"));
        assert!(!is_workflow_name("exp.json"));
        assert!(!is_workflow_name("exp.nmrflow.json.bak"));
        assert!(!is_workflow_name("fid"));
    }

    #[test]
    fn independent_files_from_one_drop_all_load() {
        let mut app = NmrReadApp::default();
        let csv = b"ppm,real\n3,0\n2,1\n1,2\n0,0\n";
        let files = ["one.csv", "two.csv"]
            .into_iter()
            .map(|name| (PathBuf::from(name), csv.to_vec()))
            .collect();
        app.apply_dropped_files(files, Vec::new());
        assert!(app.datasets_1d.contains_key("one.csv"));
        assert!(app.datasets_1d.contains_key("two.csv"));
        assert_eq!(app.status_msg, "Loaded 2 datasets");
    }

    #[test]
    fn same_basename_drops_get_distinct_dataset_keys() {
        let mut app = NmrReadApp::default();
        let files = vec![
            (PathBuf::from("a/sample.csv"), b"ppm,real\n2,1\n1,2\n".to_vec()),
            (PathBuf::from("b/sample.csv"), b"ppm,real\n2,3\n1,4\n".to_vec()),
        ];
        app.apply_dropped_files(files, Vec::new());
        assert_eq!(app.datasets_1d["sample.csv"].data[0].re, 1.0);
        assert_eq!(app.datasets_1d["sample.csv (2)"].data[0].re, 3.0);
    }

    #[test]
    fn vendor_bundle_consumes_only_its_companions() {
        let mut files = ["procs", "1r", "1i", "independent.csv"]
            .into_iter()
            .map(|name| (name.to_string(), Vec::new()))
            .collect();
        let tree = take_vendor_bundle(Path::new("experiment"), &mut files).unwrap();
        assert!(tree.contains("procs"));
        assert!(tree.contains("pdata/1/1r"));
        assert!(tree.contains("pdata/1/1i"));
        assert_eq!(files, vec![("independent.csv".to_string(), Vec::new())]);
    }

    #[test]
    fn invalid_workflow_keeps_current_graph_and_reports_error() {
        let mut app = NmrReadApp::default();
        let before = app.snarl.node_ids().count();
        app.apply_workflow_bytes("broken.nmrflow.json", b"{not json");
        assert_eq!(app.snarl.node_ids().count(), before, "graph must survive a bad file");
        assert!(
            app.status_msg.contains("Invalid workflow (broken.nmrflow.json)"),
            "status: {}",
            app.status_msg
        );
        assert!(app.status_msg.contains("current graph kept"), "status: {}", app.status_msg);
    }

    #[test]
    fn saved_workflow_reopens_and_round_trips() {
        let app = NmrReadApp::default();
        let json = serde_json::to_string_pretty(&app.snarl).expect("serialize preset");
        let mut app2 = NmrReadApp::default();
        // Start from a different preset so replacement is observable.
        app2.snarl = build_preset_snarl(WorkflowPreset::Cosy2D);
        let before = app2.snarl.node_ids().count();
        app2.apply_workflow_bytes("workflow.nmrflow.json", json.as_bytes());
        assert_ne!(app2.snarl.node_ids().count(), before);
        assert_eq!(app2.status_msg, "Loaded workflow: workflow.nmrflow.json");
        assert!(app2.dirty);
        // Reopened preset must still evaluate cleanly (persistence intact).
        let res = evaluate_graph(&app2.snarl, &app2.datasets_1d, &app2.datasets_2d);
        assert!(res.errors.is_empty(), "reopened workflow errors: {:?}", res.errors);
    }

    #[test]
    fn errors_survive_invalid_graph_via_status_summary() {
        // A workflow file whose graph contains a cycle: build it, save it,
        // reopen it in a fresh app, and check the error is still surfaced.
        let mut snarl = Snarl::new();
        let a = snarl.insert_node(
            egui::pos2(0.0, 0.0),
            NmrNode::DcOffset { tail_fraction: 0.1 },
        );
        let extra = snarl.insert_node(
            egui::pos2(0.0, 0.0),
            NmrNode::DcOffset { tail_fraction: 0.1 },
        );
        snarl.connect(
            egui_snarl::OutPinId { node: a, output: 0 },
            egui_snarl::InPinId { node: extra, input: 0 },
        );
        snarl.connect(
            egui_snarl::OutPinId { node: extra, output: 0 },
            egui_snarl::InPinId { node: a, input: 0 },
        );
        let json = serde_json::to_string_pretty(&snarl).expect("serialize cyclic graph");

        let mut app = NmrReadApp::default();
        app.apply_workflow_bytes("cyclic.nmrflow.json", json.as_bytes());
        assert!(app.dirty, "reopened workflow must trigger evaluation");
        app.eval = evaluate_graph(&app.snarl, &app.datasets_1d, &app.datasets_2d);
        let summary = error_summary(&app.eval.errors).expect("cycle must produce an error summary");
        assert!(summary.contains("Cycle or blocked by cyclic input"), "summary: {summary}");
        assert!(summary.contains(&format!("node #{}", extra.0)) || summary.contains(&format!("node #{}", a.0)), "summary names first cyclic node: {summary}");
    }

    #[test]
    fn first_by_node_id_is_deterministic() {
        // Real ids from insert_node (increasing), inserted out of order.
        let mut snarl = Snarl::new();
        let mut ids = Vec::new();
        for _ in 0..3 {
            ids.push(
                snarl.insert_node(
                    egui::pos2(0.0, 0.0),
                    NmrNode::DcOffset { tail_fraction: 0.1 },
                ),
            );
        }
        let mut m: HashMap<NodeId, i32> = HashMap::new();
        m.insert(ids[2], 70);
        m.insert(ids[0], 20);
        m.insert(ids[1], 50);
        assert_eq!(first_by_node_id(&m, |v| *v >= 50), Some(&50)); // ids[1] beats ids[2]
        assert_eq!(first_by_node_id(&m, |_| true), Some(&20));
        assert_eq!(first_by_node_id(&m, |v| *v > 1000), None);
    }

    #[test]
    fn error_summary_picks_lowest_node_and_counts() {
        let mut snarl = Snarl::new();
        let lo = snarl.insert_node(
            egui::pos2(0.0, 0.0),
            NmrNode::DcOffset { tail_fraction: 0.1 },
        );
        let hi = snarl.insert_node(
            egui::pos2(0.0, 0.0),
            NmrNode::DcOffset { tail_fraction: 0.1 },
        );
        let mut m: HashMap<NodeId, String> = HashMap::new();
        assert!(error_summary(&m).is_none());
        m.insert(hi, "second".into());
        m.insert(lo, "first".into());
        let s = error_summary(&m).unwrap();
        assert_eq!(s, format!("Graph errors (2): node #{}: first", lo.0));
    }

    #[test]
    fn single_file_message_dispatches_workflow_and_dataset() {
        // Exercises the poll path used by the file dialog and web drop:
        // a .nmrflow.json SingleFile must replace the graph, not be parsed
        // as NMR data.
        let mut app = NmrReadApp::default();
        let other = build_preset_snarl(WorkflowPreset::Cosy2D);
        let json = serde_json::to_string_pretty(&other).unwrap();
        app.tx
            .send(AsyncLoadMsg::SingleFile {
                name: "w.nmrflow.json".into(),
                bytes: json.into_bytes(),
            })
            .unwrap();
        app.poll_async_loads();
        assert_eq!(app.status_msg, "Loaded workflow: w.nmrflow.json");
        assert_eq!(app.snarl.node_ids().count(), 3);

        app.tx
            .send(AsyncLoadMsg::SingleFile {
                name: "bad.nmrflow.json".into(),
                bytes: b"nope".to_vec(),
            })
            .unwrap();
        app.poll_async_loads();
        assert!(app.status_msg.contains("Invalid workflow"), "{}", app.status_msg);
        assert_eq!(app.snarl.node_ids().count(), 3, "bad workflow must not clear the graph");
    }
}

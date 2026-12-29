mod command;
pub(crate) mod export_helpers;
mod inspector;
mod io;
mod layout;
mod metadata;
pub mod viewer;

pub use layout::ActionOutcome;

use crate::a11y;
use crate::analysis::{Analysis, Page};
use crate::engine::{
    EvalResults, evaluate_graph, evaluate_graph_incremental, register_loaded_dataset,
    snarl_to_workflow_graph, workflow_graph_to_snarl,
};
use crate::nodes::{
    NmrNode, NodeOutput, SyntheticPseudo2DKind, WorkflowPreset, build_preset_snarl,
};
use crate::plot::PlotViewState;
use egui_snarl::{NodeId, Snarl};
use nmr_core::{Domain, Signal1D, Signal2D};
use nmr_io::{LoadedDataset, load_from_virtual_tree};
use nmr_workflow::WorkflowDocument;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::mpsc::{Receiver, Sender};

#[cfg(not(target_arch = "wasm32"))]
use io::collect_folder;
use io::{AsyncLoadMsg, drop_name, is_workflow_name, load_data_file, spawn_task};

pub use io::take_vendor_bundle;

/// First value (lowest node id) matching `pred`: deterministic, unlike
/// iterating a `HashMap` directly (which picked export targets at random).
fn first_by_node_id<T>(
    outputs: &std::collections::HashMap<NodeId, T>,
    pred: impl Fn(&T) -> bool,
) -> Option<&T> {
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
    pub datasets_1d: BTreeMap<String, Arc<Signal1D>>,
    pub datasets_2d: BTreeMap<String, Arc<Signal2D>>,
    pub eval: EvalResults,
    pub plot_state: PlotViewState,
    analysis: Analysis,
    pub(super) inspector: metadata::MetadataInspector,
    graph_inspector: inspector::GraphInspectorState,
    pub(super) command_palette: command::CommandPalette,
    fit_canvas: bool,
    pending_pan: egui::Vec2,
    pending_zoom: f32,
    pub dirty: bool,
    pub status_msg: String,
    rx: Receiver<AsyncLoadMsg>,
    tx: Sender<AsyncLoadMsg>,
}

impl Default for NmrReadApp {
    fn default() -> Self {
        let snarl = build_preset_snarl(WorkflowPreset::EthanolIntegration);
        let analysis = Analysis::ethanol(&snarl);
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
            analysis,
            inspector: metadata::MetadataInspector::default(),
            graph_inspector: inspector::GraphInspectorState::default(),
            command_palette: command::CommandPalette::default(),
            fit_canvas: true,
            pending_pan: egui::Vec2::ZERO,
            pending_zoom: 1.0,
            dirty: false,
            status_msg: "Demo  ·  Drop a file or ZIP to analyze your data".into(),
            rx,
            tx,
        }
    }
}

impl NmrReadApp {
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        cc.egui_ctx.set_theme(egui::Theme::Dark);
        cc.egui_ctx
            .style_mut_of(egui::Theme::Dark, a11y::apply_dark_theme);
        Self::default()
    }

    pub(super) fn poll_async_loads(&mut self) {
        while let Ok(msg) = self.rx.try_recv() {
            match msg {
                AsyncLoadMsg::SingleFile { name, bytes } => {
                    if is_workflow_name(&name) {
                        self.apply_workflow_bytes(&name, &bytes);
                        continue;
                    }
                    match load_data_file(&name, bytes) {
                        Ok(ds) => {
                            self.attach_loaded_dataset(name, ds);
                        }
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
                        Ok(ds) => {
                            self.attach_loaded_dataset(name, ds);
                        }
                        Err(e) => self.status_msg = format!("Folder load error ({name}): {e}"),
                    }
                }
                #[cfg(not(target_arch = "wasm32"))]
                AsyncLoadMsg::Loaded { name, ds } => {
                    self.attach_loaded_dataset(name, *ds);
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
    pub fn apply_workflow_bytes(&mut self, name: &str, bytes: &[u8]) -> bool {
        // Parse via the shared headless WorkflowDocument schema first so both
        // graph and analysis settings are validated before replacing state.
        let parsed = WorkflowDocument::from_json_bytes(bytes).and_then(|doc| {
            let loaded_snarl = workflow_graph_to_snarl(&doc.to_graph())?;
            Ok((loaded_snarl, Analysis::from_settings(doc.analysis)))
        });
        match parsed {
            Ok((loaded_snarl, analysis)) => {
                self.snarl = loaded_snarl;
                self.analysis = analysis;
                self.fit_canvas = true;
                self.eval.clear_cache();
                self.plot_state = PlotViewState::default();
                self.dirty = true;
                self.status_msg = format!("Loaded workflow: {name}");
                true
            }
            Err(e) => {
                self.status_msg = format!("Invalid workflow ({name}): {e} — current graph kept");
                false
            }
        }
    }

    pub fn workflow_json(&self) -> serde_json::Result<String> {
        let doc = WorkflowDocument::from_graph(
            snarl_to_workflow_graph(&self.snarl),
            self.analysis.to_settings(),
        );
        doc.to_json_pretty()
    }

    pub fn analysis(&self) -> &Analysis {
        &self.analysis
    }

    pub fn analysis_mut(&mut self) -> &mut Analysis {
        &mut self.analysis
    }

    pub fn rerun_graph(&mut self) {
        self.eval.clear_cache();
        self.plot_state.clear_caches();
        self.analysis.invalidate(&self.snarl);
        self.dirty = true;
    }

    pub fn preset(&mut self, kind: WorkflowPreset) {
        self.snarl = build_preset_snarl(kind);
        self.fit_canvas = true;
        self.analysis = match kind {
            WorkflowPreset::EthanolIntegration => Analysis::ethanol(&self.snarl),
            WorkflowPreset::QnmrMixture => {
                Analysis::from_settings(nmr_workflow::AnalysisSettings::integration_preset(
                    &snarl_to_workflow_graph(&self.snarl),
                    nmr_workflow::IntegralSettings::qnmr_mixture(),
                ))
            }
            _ => Analysis::default(),
        };
        self.eval.clear_cache();
        self.plot_state = PlotViewState::default();
        self.status_msg = "Preset loaded".into();
        self.dirty = true;
    }

    fn attach_loaded_dataset(&mut self, name: String, ds: LoadedDataset) -> String {
        use egui_snarl::{InPinId, OutPinId};
        let (is_2d, key) =
            register_loaded_dataset(name, ds, &mut self.datasets_1d, &mut self.datasets_2d);
        self.dirty = true;
        self.fit_canvas = true;
        // Resolve missing workflow sources without duplicating their processing.
        if self.snarl.nodes().any(|n| match n {
            NmrNode::LoadedDataset1D { dataset_key } => !is_2d && *dataset_key == key,
            NmrNode::LoadedDataset2D { dataset_key } => is_2d && *dataset_key == key,
            _ => false,
        }) {
            self.status_msg = format!("Restored workflow source: {key}");
            return key;
        }
        let y = self
            .snarl
            .nodes_pos()
            .map(|(p, _)| p.y + 260.0)
            .fold(60.0, f32::max);
        let (source, fft) = if is_2d {
            let s = &self.datasets_2d[&key];
            (
                NmrNode::LoadedDataset2D {
                    dataset_key: key.clone(),
                },
                (s.f1_domain == Domain::Time || s.f2_domain == Domain::Time)
                    .then(NmrNode::default_fft_2d),
            )
        } else {
            (
                NmrNode::LoadedDataset1D {
                    dataset_key: key.clone(),
                },
                (self.datasets_1d[&key].domain == Domain::Time).then_some(NmrNode::Fft1D {
                    half_first_point: true,
                }),
            )
        };
        let mut id = self.snarl.insert_node(egui::pos2(50.0, y), source);
        let mut x = 370.0;
        let mut preview = String::new();
        if let Some(fft) = fft {
            let mut nodes = Vec::new();
            if !is_2d && !self.datasets_1d[&key].digital_filter_removed {
                nodes.push(NmrNode::RemoveDigitalFilter {
                    use_override: false,
                    grpdly_override: 0.0,
                });
            }
            nodes.push(fft);
            for node in nodes {
                preview.push_str(" → ");
                preview.push_str(node.title());
                let next = self.snarl.insert_node(egui::pos2(x, y), node);
                self.snarl.connect(
                    OutPinId {
                        node: id,
                        output: 0,
                    },
                    InPinId {
                        node: next,
                        input: 0,
                    },
                );
                id = next;
                x += 300.;
            }
            preview.push_str(" preview");
        }
        if is_2d {
            self.analysis.page = Page::Explorer;
            self.analysis.plane = Some(id.0);
        } else {
            self.analysis.page = Page::Integrals;
            self.analysis.spectrum = Some(id.0);
        }
        self.status_msg = format!("Loaded {key}{preview}");
        key
    }

    pub(super) fn handle_dropped_files(&mut self, ctx: &egui::Context) {
        let dropped = ctx.input_mut(|input| std::mem::take(&mut input.raw.dropped_files));
        if dropped.is_empty() {
            return;
        }

        let tx = self.tx.clone();
        let ctx = ctx.clone();
        spawn_task(async move {
            let mut files = Vec::new();
            let mut failures = Vec::new();
            #[cfg(not(target_arch = "wasm32"))]
            let single = dropped.len() == 1;
            for file in dropped {
                let path = file.path().to_path_buf();

                #[cfg(not(target_arch = "wasm32"))]
                if path.is_dir()
                    || (path.is_file()
                        && matches!(drop_name(&path).to_ascii_lowercase().as_str(), "2rr" | "1r")
                        && single)
                {
                    let name = drop_name(&path);
                    match nmr_io::load_from_path(&path) {
                        Ok(ds) => {
                            let _ = tx.send(AsyncLoadMsg::Loaded {
                                name,
                                ds: Box::new(ds),
                            });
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

    fn apply_dropped_files(&mut self, files: Vec<(PathBuf, Vec<u8>)>, mut failures: Vec<String>) {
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
        let mut remap = BTreeMap::new();
        for (base, ds) in datasets {
            let mut name = base.clone();
            let mut suffix = 1;
            while !names.insert(name.clone()) {
                suffix += 1;
                name = format!("{base} ({suffix})");
            }
            let actual = self.attach_loaded_dataset(name.clone(), ds);
            remap.insert(name, actual);
        }
        if loaded > 1 {
            self.status_msg = format!("Loaded {loaded} datasets");
        }

        // A saved graph can reference datasets from the same drop.
        for (name, bytes) in workflows {
            // Rebind only successful loads. An invalid workflow must not
            // modify the graph that's already open.
            if self.apply_workflow_bytes(&name, &bytes) {
                for node in self.snarl.nodes_mut() {
                    if let NmrNode::LoadedDataset1D { dataset_key }
                    | NmrNode::LoadedDataset2D { dataset_key } = node
                        && let Some(actual) = remap.get(dataset_key)
                    {
                        dataset_key.clone_from(actual);
                    }
                }
            }
        }
        if !failures.is_empty() {
            self.status_msg
                .push_str(&format!(" (drop errors: {})", failures.join("; ")));
        }
    }

    pub(super) fn spawn_open_file_dialog(&self, ctx: &egui::Context) {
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
                .add_filter("All files", &["*"])
                .pick_file()
                .await;
            if let Some(f) = file {
                let name = f.file_name();
                #[cfg(not(target_arch = "wasm32"))]
                if matches!(name.to_ascii_lowercase().as_str(), "1r" | "2rr") {
                    let msg = match nmr_io::load_from_path(f.path()) {
                        Ok(ds) => AsyncLoadMsg::Loaded {
                            name,
                            ds: Box::new(ds),
                        },
                        Err(e) => AsyncLoadMsg::Error(e.to_string()),
                    };
                    let _ = tx.send(msg);
                    ctx.request_repaint();
                    return;
                }
                let bytes = f.read().await;
                let _ = tx.send(AsyncLoadMsg::SingleFile { name, bytes });
                ctx.request_repaint();
            }
        });
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(super) fn spawn_open_folder_dialog(&self, ctx: &egui::Context) {
        use nmr_io::VirtualTree;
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
                        let _ = tx.send(AsyncLoadMsg::Loaded {
                            name,
                            ds: Box::new(ds),
                        });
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

    pub(super) fn first_visible_1d(&self) -> Option<std::borrow::Cow<'_, Signal1D>> {
        use std::borrow::Cow;
        if self.analysis.page == Page::Integrals {
            return match self.eval.outputs.get(&NodeId(self.analysis.spectrum?)) {
                Some(NodeOutput::D1(s) | NodeOutput::Plot1D { signal: s, .. })
                    if s.domain == Domain::Frequency =>
                {
                    let mut source = Cow::Borrowed(s.as_ref());
                    if let Some(mhz) = self.analysis.selected_mhz() {
                        source.to_mut().set_observe_frequency(mhz).ok()?;
                    }
                    Some(source)
                }
                _ => None,
            };
        }
        if self.analysis.page == Page::Explorer {
            return None;
        }
        // Lowest node id wins, so exports are deterministic when several
        // plots are visible (HashMap iteration order is not).
        first_by_node_id(&self.eval.outputs, |v| {
            matches!(v, NodeOutput::Plot1D { visible: true, .. })
        })
        .and_then(|v| match v {
            NodeOutput::Plot1D { signal, .. } => Some(Cow::Borrowed(signal.as_ref())),
            _ => None,
        })
    }

    fn active_report(&self, format: nmr_core::ReportFormat) -> Result<(String, Vec<u8>), String> {
        let sig = self
            .first_visible_1d()
            .ok_or("No visible 1D spectrum to report.")?;
        if sig.domain != Domain::Frequency {
            return Err("Transform the FID before generating a spectrum report.".into());
        }
        if self.analysis.page == Page::Integrals
            && let Some(id) = self.analysis.spectrum
        {
            return self.analysis.build_studio_report(id, &sig, format);
        }
        Ok(export_helpers::build_1d_report_bytes(
            &sig,
            Default::default(),
            format,
        ))
    }

    fn active_svg(&self) -> Result<Vec<u8>, String> {
        let sig = self
            .first_visible_1d()
            .ok_or("No visible 1D spectrum to export.")?;
        if self.analysis.page == Page::Integrals
            && let Some(id) = self.analysis.spectrum
        {
            return Ok(self.analysis.build_studio_svg(id, &sig));
        }
        Ok(export_helpers::build_1d_svg_bytes(
            &sig,
            &nmr_core::SvgOptions {
                title: Some(sig.meta.title.clone()),
                ..Default::default()
            },
            None,
            None,
            None,
            None,
        ))
    }

    pub(super) fn first_visible_2d(&self) -> Option<Arc<Signal2D>> {
        if self.analysis.page == Page::Explorer
            && let Some(id) = self.analysis.plane
        {
            return match self.eval.outputs.get(&NodeId(id)) {
                Some(NodeOutput::D2(s) | NodeOutput::Plot2D { matrix: s, .. })
                    if s.f1_domain == Domain::Frequency && s.f2_domain == Domain::Frequency =>
                {
                    Some(Arc::clone(s))
                }
                _ => None,
            };
        }
        first_by_node_id(&self.eval.outputs, |v| {
            matches!(v, NodeOutput::Plot2D { visible: true, .. })
        })
        .and_then(|v| match v {
            NodeOutput::Plot2D { matrix, .. } => Some(Arc::clone(matrix)),
            _ => None,
        })
    }

    pub(super) fn first_peaks(&self) -> Option<&nmr_core::PeakList> {
        first_by_node_id(&self.eval.outputs, |v| matches!(v, NodeOutput::Peaks(_))).and_then(|v| {
            match v {
                NodeOutput::Peaks(p) => Some(p.as_ref()),
                _ => None,
            }
        })
    }

    pub(super) fn add_trace(&mut self, plane: NodeId, trace: NmrNode) {
        use egui_snarl::{InPinId, OutPinId};
        let source = if matches!(
            self.snarl.get_node(plane),
            Some(NmrNode::HeatmapPlot2D { .. })
        ) {
            let Some((out, _)) = self
                .snarl
                .wires()
                .find(|(_, pin)| pin.node == plane && pin.input == 0)
            else {
                self.status_msg = "The selected heatmap has no input.".into();
                return;
            };
            out.node
        } else {
            plane
        };
        let y = self
            .snarl
            .nodes_pos()
            .map(|(p, _)| p.y + 255.)
            .fold(60.0, f32::max);
        let x = self
            .snarl
            .get_node_info(source)
            .map_or(350., |v| v.pos.x + 310.);
        let id = self.snarl.insert_node(egui::pos2(x, y), trace);
        self.snarl.connect(
            OutPinId {
                node: source,
                output: 0,
            },
            InPinId { node: id, input: 0 },
        );
        self.analysis.page = Page::Integrals;
        self.analysis.spectrum = Some(id.0);
        self.status_msg = format!(
            "Trace #{} linked to plane #{} · Measuring real channel",
            id.0, source.0
        );
        self.dirty = true;
        self.fit_canvas = true;
    }

    pub(super) fn add_node_centered(&mut self, node: NmrNode) {
        let offset = (self.snarl.node_ids().count() as f32 % 8.0) * 28.0;
        self.snarl
            .insert_node(egui::pos2(260.0 + offset, 180.0 + offset), node);
        self.dirty = true;
    }

    pub(super) fn apply_phase_to_branch(
        &mut self,
        node_id: usize,
        phi0_deg: f64,
        phi1_deg: f64,
        pivot_frac: f64,
    ) {
        let anchor = NodeId(node_id);
        // The live preview is a delta on the *displayed* spectrum. An
        // upstream automatic phase, a different pivot, a shared branch or
        // a nonlinear baseline step cannot safely be edited in its place.
        if phi0_deg == 0.0 && phi1_deg == 0.0 {
            self.status_msg = "No additional phase correction.".into();
            return;
        }
        command::insert_or_splice_1d(
            self,
            anchor,
            NmrNode::PhaseCorrect {
                phi0_deg,
                phi1_deg,
                pivot_frac,
                auto_entropy: false,
                allow_first_order: true,
            },
        );
        self.status_msg = format!(
            "Applied PhaseCorrect (PH0={phi0_deg:.2}°, PH1={phi1_deg:.2}°, pivot={pivot_frac:.2})"
        );
    }

    pub(super) fn apply_hilbert_to_branch(&mut self, node_id: usize) {
        let anchor = NodeId(node_id);
        command::insert_or_splice_1d(self, anchor, NmrNode::HilbertTransform { exact: false });
        self.status_msg = "Inserted Hilbert Transform (ht) on active 1D branch".into();
    }

    pub(super) fn apply_auto_ref_to_branch(
        &mut self,
        node_id: usize,
        solvent: String,
        search_window_ppm: f64,
    ) {
        let anchor = NodeId(node_id);
        let chain = command::upstream_chain(self, anchor);
        if let Some(&ref_id) = chain.iter().find(|&&id| {
            matches!(
                self.snarl.get_node(id),
                Some(NmrNode::AutoReference1D { .. })
            )
        }) && let Some(NmrNode::AutoReference1D {
            solvent: s,
            search_window_ppm: w,
        }) = self.snarl.get_node_mut(ref_id)
        {
            *s = solvent.clone();
            *w = search_window_ppm;
            self.dirty = true;
            self.status_msg = format!("Updated AutoReference1D #{} ({solvent})", ref_id.0);
            return;
        }
        command::insert_or_splice_1d(
            self,
            anchor,
            NmrNode::AutoReference1D {
                solvent: solvent.clone(),
                search_window_ppm,
            },
        );
        self.status_msg = format!("Applied Solvent Auto-Reference ({solvent})");
    }

    pub(super) fn load_dynamics_demo(&mut self, kind: SyntheticPseudo2DKind) {
        if let Some((existing_id, _)) = self
            .snarl
            .node_ids()
            .find(|(_, n)| matches!(n, NmrNode::SyntheticPseudo2D { model } if *model == kind))
        {
            self.analysis.select_dynamics_demo(kind, existing_id.0);
            self.status_msg = format!("Selected {} demo (#{})", kind.label(), existing_id.0);
            return;
        }
        let y = self
            .snarl
            .nodes_pos()
            .map(|(p, _)| p.y + 240.0)
            .fold(60.0, f32::max);
        let id = self.snarl.insert_node(
            egui::pos2(60.0, y),
            NmrNode::SyntheticPseudo2D { model: kind },
        );
        self.analysis.select_dynamics_demo(kind, id.0);
        self.dirty = true;
        self.fit_canvas = true;
        self.status_msg = format!("Loaded {} synthetic pseudo-2D demo", kind.label());
    }

    pub(super) fn run_command_line(&mut self, raw: &str, ctx: Option<&egui::Context>) {
        match command::parse_command(raw)
            .and_then(|parsed| command::execute_parsed_command(self, parsed, ctx))
        {
            Ok(msg) => self.status_msg = msg,
            Err(err) => self.status_msg = format!("Error: {err}"),
        }
    }

    pub fn refresh_graph_headless(&mut self) {
        evaluate_graph_incremental(
            &self.snarl,
            &self.datasets_1d,
            &self.datasets_2d,
            &mut self.eval,
        );
        self.analysis
            .invalidate_changed(&self.snarl, &self.eval.changed_nodes);
        self.plot_state.textures_2d.retain(|id, _| {
            let node_id = NodeId(*id);
            self.snarl.get_node(node_id).is_some()
                && !self.eval.invalidated_textures_2d.contains(&node_id)
        });
        self.plot_state.contours_2d.retain(|id| {
            let node_id = NodeId(id);
            self.snarl.get_node(node_id).is_some()
                && !self.eval.invalidated_textures_2d.contains(&node_id)
        });
        self.plot_state.noise_2d.retain(|(id, _), _| {
            let node_id = NodeId(*id);
            self.snarl.get_node(node_id).is_some() && !self.eval.changed_nodes.contains(&node_id)
        });
        self.plot_state.traces_1d.clear();
        self.dirty = false;
        // Keep errors visible in the status bar (e.g. after loading a
        // workflow whose graph has a cycle), not only on node bodies.
        if let Some(summary) = error_summary(&self.eval.errors) {
            self.status_msg = summary;
        }
    }

    pub(super) fn refresh_graph(&mut self, ctx: &egui::Context) {
        self.refresh_graph_headless();
        ctx.request_repaint();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nodes::WorkflowPreset;
    use egui::Color32;
    use std::collections::HashMap;

    #[test]
    fn complete_first_frame_and_qnmr_preset_render_without_input_reentry() {
        let mut app = NmrReadApp::default();
        let ctx = egui::Context::default();
        let frame = |app: &mut NmrReadApp| {
            let input = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(1280., 850.),
                )),
                ..Default::default()
            };
            let mut painted = ctx.run_ui(input, |ui| app.render_studio_frame(ui));
            // No GPU backend consumes font atlas updates in this headless test.
            painted.textures_delta.clear();
            assert!(!painted.shapes.is_empty());
            assert!(app.eval.errors.is_empty());
        };
        frame(&mut app);
        app.preset(WorkflowPreset::QnmrMixture);
        frame(&mut app);
        let (_, report) = app.active_report(nmr_core::ReportFormat::Json).unwrap();
        let decoded: nmr_core::AnalyticalReport = serde_json::from_slice(&report).unwrap();
        assert!(decoded.solvent.is_none());
        assert!((decoded.qnmr.unwrap().purity_percent.unwrap() - 98.0).abs() < 0.05);
        let json = app.workflow_json().unwrap();
        assert!(json.contains("QnmrMixture") && !json.contains("purity_percent"));
        app.preset(WorkflowPreset::EthanolIntegration);
        frame(&mut app);
        assert!(app.apply_workflow_bytes("saved.nmrflow.json", json.as_bytes()));
        frame(&mut app);
    }

    #[test]
    fn applied_phase_matches_preview_after_manual_or_automatic_processing() {
        for automatic in [true, false] {
            let mut app = NmrReadApp::default();
            let id = app.analysis.spectrum.unwrap();
            let anchor = NodeId(id);
            let prior = command::splice_before_node(
                &mut app,
                anchor,
                NmrNode::PhaseCorrect {
                    phi0_deg: 14.0,
                    phi1_deg: 180.0,
                    pivot_frac: 0.5,
                    auto_entropy: automatic,
                    allow_first_order: true,
                },
            )
            .unwrap();
            command::splice_before_node(
                &mut app,
                anchor,
                NmrNode::BaselineCorrect {
                    method: nmr_dsp::BaselineMethod::Polynomial,
                    lambda_exp: 6.0,
                    poly_degree: 2,
                },
            )
            .unwrap();
            let ctx = egui::Context::default();
            app.refresh_graph(&ctx);
            let NodeOutput::Plot1D { signal, .. } = &app.eval.outputs[&anchor] else {
                panic!()
            };
            let expected = nmr_dsp::phase_correct(signal, 27.0, -68.0, 0.25);
            let unchanged = app.workflow_json().unwrap();
            app.apply_phase_to_branch(id, 0.0, 0.0, 0.25);
            assert_eq!(app.workflow_json().unwrap(), unchanged);
            app.apply_phase_to_branch(id, 27.0, -68.0, 0.25);
            app.refresh_graph(&ctx);
            let NodeOutput::Plot1D { signal: actual, .. } = &app.eval.outputs[&anchor] else {
                panic!()
            };
            assert_eq!(actual.data, expected.data);
            assert!(matches!(app.snarl.get_node(prior),
                Some(NmrNode::PhaseCorrect {auto_entropy, pivot_frac: 0.5, phi1_deg: 180.0,..})
                if *auto_entropy == automatic));
        }
    }

    #[test]
    fn analyze_trace_links_to_heatmap_input_and_not_to_the_terminal_plot() {
        use nmr_dsp::plane::Axis;
        let mut app = NmrReadApp::default();
        let plot = app
            .snarl
            .node_ids()
            .find(|(_, n)| matches!(n, NmrNode::HeatmapPlot2D { .. }))
            .unwrap()
            .0;
        app.add_trace(
            plot,
            NmrNode::Trace2D {
                axis: Axis::F2,
                fixed_ppm: 1.18,
                projection: None,
            },
        );
        app.refresh_graph(&egui::Context::default());
        assert!(app.eval.errors.is_empty());
        let sig = app.first_visible_1d().unwrap();
        assert_eq!(sig.len(), 128);
        assert!(sig.meta.title.contains("F2 slice"));
    }

    #[test]
    fn workflow_keeps_regions_and_calibration_but_not_samples() {
        let mut app = NmrReadApp::default();
        let json = app.workflow_json().unwrap();
        let doc: serde_json::Value = serde_json::from_str(&json).unwrap();
        let id = app.analysis.spectrum.unwrap().to_string();
        let integrals = &doc["analysis"]["areas"][&id];
        assert_eq!(integrals["regions"][0]["label"], "CH3");
        assert_eq!(integrals["opts"]["reference"], serde_json::json!([0, 3.0]));
        assert!(!json.contains("cached") && !json.contains("lines_ppm"));
        app.preset(WorkflowPreset::Cosy2D);
        assert!(app.apply_workflow_bytes("a.nmrflow.json", json.as_bytes()));
        assert_eq!(app.analysis.page, Page::Integrals);
        assert_eq!(
            serde_json::to_value(&app.analysis).unwrap(),
            doc["analysis"]
        );
        let damaged = json.replace("\"Integrals\"", "\"unknown_page\"");
        assert!(!app.apply_workflow_bytes("bad.nmrflow.json", damaged.as_bytes()));
        assert_eq!(
            serde_json::to_value(&app.analysis).unwrap(),
            doc["analysis"]
        );
    }

    #[test]
    fn a_new_drop_does_not_replace_previous_samples_or_reuse_them_for_the_new_graph() {
        let mut app = NmrReadApp::default();
        let sample = |n: u8| {
            (
                PathBuf::from("sample.csv"),
                format!("ppm,real\n3,{n}\n2,0\n").into_bytes(),
            )
        };
        app.apply_dropped_files(vec![sample(3)], vec![]);
        app.refresh_graph(&egui::Context::default());
        let json = app.workflow_json().unwrap();
        app.apply_dropped_files(
            vec![
                sample(7),
                (PathBuf::from("w.nmrflow.json"), json.into_bytes()),
            ],
            vec![],
        );
        app.refresh_graph(&egui::Context::default());
        assert_eq!(app.datasets_1d["sample.csv"].data[0].re, 3.);
        assert_eq!(app.datasets_1d["sample.csv (2)"].data[0].re, 7.);
        assert_eq!(app.first_visible_1d().unwrap().data[0].re, 7.);
    }

    #[test]
    fn raw_fid_gets_a_non_destructive_frequency_preview() {
        let mut app = NmrReadApp::default();
        let data = b"time_s,real,imag\n0,1,0\n0.001,0,1\n0.002,-1,0\n0.003,0,-1";
        app.apply_dropped_files(vec![(PathBuf::from("fid.csv"), data.to_vec())], vec![]);
        app.refresh_graph(&egui::Context::default());
        assert_eq!(app.datasets_1d["fid.csv"].domain, Domain::Time);
        assert_eq!(app.first_visible_1d().unwrap().domain, Domain::Frequency);
        assert!(app.eval.errors.is_empty());
        let json = app.workflow_json().unwrap();
        let count = app.snarl.node_ids().count();
        let mut other = NmrReadApp::default();
        other.apply_workflow_bytes("saved.nmrflow.json", json.as_bytes());
        other.apply_dropped_files(vec![(PathBuf::from("fid.csv"), data.to_vec())], vec![]);
        assert_eq!(other.snarl.node_ids().count(), count);
    }

    #[test]
    fn processed_bruker_drop_keeps_the_2rr_parameters_together() {
        let mut files = ["2RR", "PROCS", "PROC2S", "report.csv"]
            .into_iter()
            .map(|n| (n.to_string(), Vec::new()))
            .collect();
        let tree = take_vendor_bundle(Path::new(""), &mut files).unwrap();
        for name in ["2rr", "procs", "proc2s"] {
            assert!(tree.files.contains_key(name));
        }
        assert_eq!(files[0].0, "report.csv");
    }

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
            (
                PathBuf::from("a/sample.csv"),
                b"ppm,real\n2,1\n1,2\n".to_vec(),
            ),
            (
                PathBuf::from("b/sample.csv"),
                b"ppm,real\n2,3\n1,4\n".to_vec(),
            ),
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
        assert_eq!(
            app.snarl.node_ids().count(),
            before,
            "graph must survive a bad file"
        );
        assert!(
            app.status_msg
                .contains("Invalid workflow (broken.nmrflow.json)"),
            "status: {}",
            app.status_msg
        );
        assert!(
            app.status_msg.contains("current graph kept"),
            "status: {}",
            app.status_msg
        );
    }

    #[test]
    fn saved_workflow_reopens_and_round_trips() {
        let app = NmrReadApp::default();
        let json = serde_json::to_string_pretty(&app.snarl).expect("serialize preset");
        // Start from a different preset so replacement is observable.
        let mut app2 = NmrReadApp {
            snarl: build_preset_snarl(WorkflowPreset::Cosy2D),
            ..Default::default()
        };
        let before = app2.snarl.node_ids().count();
        app2.apply_workflow_bytes("workflow.nmrflow.json", json.as_bytes());
        assert_ne!(app2.snarl.node_ids().count(), before);
        assert_eq!(app2.status_msg, "Loaded workflow: workflow.nmrflow.json");
        assert!(app2.dirty);
        // Reopened preset must still evaluate cleanly (persistence intact).
        let res = evaluate_graph(&app2.snarl, &app2.datasets_1d, &app2.datasets_2d);
        assert!(
            res.errors.is_empty(),
            "reopened workflow errors: {:?}",
            res.errors
        );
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
            egui_snarl::InPinId {
                node: extra,
                input: 0,
            },
        );
        snarl.connect(
            egui_snarl::OutPinId {
                node: extra,
                output: 0,
            },
            egui_snarl::InPinId { node: a, input: 0 },
        );
        let json = serde_json::to_string_pretty(&snarl).expect("serialize cyclic graph");

        let mut app = NmrReadApp::default();
        app.apply_workflow_bytes("cyclic.nmrflow.json", json.as_bytes());
        assert!(app.dirty, "reopened workflow must trigger evaluation");
        app.eval = evaluate_graph(&app.snarl, &app.datasets_1d, &app.datasets_2d);
        let summary = error_summary(&app.eval.errors).expect("cycle must produce an error summary");
        assert!(
            summary.contains("Cycle or blocked by cyclic input"),
            "summary: {summary}"
        );
        assert!(
            summary.contains(&format!("node #{}", extra.0))
                || summary.contains(&format!("node #{}", a.0)),
            "summary names first cyclic node: {summary}"
        );
    }

    #[test]
    fn first_by_node_id_is_deterministic() {
        // Real ids from insert_node (increasing), inserted out of order.
        let mut snarl = Snarl::new();
        let mut ids = Vec::new();
        for _ in 0..3 {
            ids.push(snarl.insert_node(
                egui::pos2(0.0, 0.0),
                NmrNode::DcOffset { tail_fraction: 0.1 },
            ));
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
        assert!(
            app.status_msg.contains("Invalid workflow"),
            "{}",
            app.status_msg
        );
        assert_eq!(
            app.snarl.node_ids().count(),
            3,
            "bad workflow must not clear the graph"
        );
    }

    #[test]
    fn refresh_graph_preserves_2d_texture_for_unrelated_and_display_only_edits() {
        let mut app = NmrReadApp::default();
        app.preset(WorkflowPreset::Cosy2D);
        let ctx = egui::Context::default();
        app.refresh_graph(&ctx);

        let heatmap = app
            .snarl
            .node_ids()
            .find(|(_, n)| matches!(n, NmrNode::HeatmapPlot2D { .. }))
            .unwrap()
            .0;
        let tex = ctx.load_texture(
            "test_heatmap",
            egui::ColorImage::filled([2, 2], Color32::WHITE),
            egui::TextureOptions::LINEAR,
        );
        let style_key = crate::plot::HeatmapStyle {
            use_magnitude: true,
            floor_pct: 2.0,
            ceil_pct: 100.0,
            scale: crate::plot::IntensityScale::Linear,
            opacity: 1.0,
            palette_idx: 0,
        }
        .cache_key();
        app.plot_state
            .textures_2d
            .insert(heatmap.0, (style_key, tex));

        app.add_trace(
            heatmap,
            NmrNode::Trace2D {
                axis: nmr_dsp::plane::Axis::F2,
                fixed_ppm: 1.5,
                projection: None,
            },
        );
        app.refresh_graph(&ctx);
        assert!(app.plot_state.textures_2d.contains_key(&heatmap.0));

        if let Some(NmrNode::HeatmapPlot2D { visible, label, .. }) = app.snarl.get_node_mut(heatmap)
        {
            *visible = false;
            *label = "Updated".into();
        }
        app.refresh_graph(&ctx);
        assert!(app.plot_state.textures_2d.contains_key(&heatmap.0));

        if let Some(NmrNode::HeatmapPlot2D { floor_pct, .. }) = app.snarl.get_node_mut(heatmap) {
            *floor_pct = 15.0;
        }
        app.refresh_graph(&ctx);
        assert!(!app.plot_state.textures_2d.contains_key(&heatmap.0));
    }

    #[test]
    fn refresh_graph_clears_1d_trace_caches() {
        use crate::trace_cache::TraceChannel;

        let mut app = NmrReadApp::default();
        let sig = app.first_visible_1d().unwrap().into_owned();
        app.plot_state
            .traces_1d
            .prepare(0, TraceChannel::Real, &sig, None, 1024);
        assert!(!app.plot_state.traces_1d.is_empty());

        app.refresh_graph(&egui::Context::default());
        assert!(app.plot_state.traces_1d.is_empty());
    }

    #[test]
    fn legacy_workflow_json_without_2d_scale_ceil_opacity_or_overlays_loads_cleanly() {
        let mut app = NmrReadApp::default();
        app.preset(WorkflowPreset::Cosy2D);
        let json = app.workflow_json().unwrap();
        let mut doc: serde_json::Value = serde_json::from_str(&json).unwrap();

        // Strip newly introduced fields from HeatmapPlot2D nodes and Explorer maps
        // to simulate a legacy workflow file.
        fn strip_new_fields(val: &mut serde_json::Value, stripped: &mut usize) {
            match val {
                serde_json::Value::Object(map) => {
                    if let Some(serde_json::Value::Object(heat)) = map.get_mut("HeatmapPlot2D") {
                        for k in ["ceil_pct", "scale", "opacity"] {
                            if heat.remove(k).is_some() {
                                *stripped += 1;
                            }
                        }
                    }
                    for v in map.values_mut() {
                        strip_new_fields(v, stripped);
                    }
                }
                serde_json::Value::Array(arr) => {
                    for v in arr {
                        strip_new_fields(v, stripped);
                    }
                }
                _ => {}
            }
        }
        let mut stripped = 0;
        strip_new_fields(&mut doc, &mut stripped);
        assert!(
            stripped >= 3,
            "expected HeatmapPlot2D fields to be stripped"
        );
        // Also inject a legacy Explorer entry lacking ceil, scale, and overlays.
        doc["analysis"]["maps"] = serde_json::json!({
            "2": {
                "floor": 5.0,
                "markers": true
            }
        });

        let legacy_bytes = serde_json::to_vec(&doc).unwrap();
        let mut loaded = NmrReadApp::default();
        assert!(loaded.apply_workflow_bytes("legacy.nmrflow.json", &legacy_bytes));
        let (_, heat_node) = loaded
            .snarl
            .node_ids()
            .find(|(_, n)| matches!(n, NmrNode::HeatmapPlot2D { .. }))
            .unwrap();
        match heat_node {
            NmrNode::HeatmapPlot2D {
                ceil_pct,
                scale,
                opacity,
                ..
            } => {
                assert_eq!(*ceil_pct, 100.0);
                assert_eq!(*scale, crate::plot::IntensityScale::Linear);
                assert_eq!(*opacity, 1.0);
            }
            _ => unreachable!(),
        }
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "Existing integration fixture spanning the complete workflow"
    )]
    fn accesskit_tree_exposes_workflow_integrals_and_explorer_semantics() {
        use egui::accesskit::{Live, Role};

        fn run_tree(
            ctx: &egui::Context,
            mut f: impl FnMut(&mut egui::Ui),
        ) -> Vec<egui::accesskit::Node> {
            ctx.enable_accesskit();
            let raw = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::pos2(0.0, 0.0),
                    egui::vec2(1600.0, 1200.0),
                )),
                ..Default::default()
            };
            let mut output = ctx.run_ui(raw, |ui| f(ui));
            output.textures_delta.clear();
            output
                .platform_output
                .accesskit_update
                .expect("AccessKit update should be present")
                .nodes
                .into_iter()
                .map(|(_, node)| node)
                .collect::<Vec<_>>()
        }

        // 1. Workflow view with all labeled node types + a node error.
        let mut app = NmrReadApp::default();
        app.analysis.page = Page::Workflow;
        app.fit_canvas = false;
        let nodes_to_add = [
            NmrNode::default_synthetic_ethanol(),
            NmrNode::LoadedDataset1D {
                dataset_key: String::new(),
            },
            NmrNode::LoadedDataset2D {
                dataset_key: String::new(),
            },
            NmrNode::default_apodization(),
            NmrNode::default_wavelet(),
            NmrNode::BaselineCorrect {
                method: nmr_dsp::BaselineMethod::ArPls,
                lambda_exp: 6.0,
                poly_degree: 3,
            },
            NmrNode::Trace2D {
                axis: nmr_dsp::plane::Axis::F2,
                fixed_ppm: 4.0,
                projection: None,
            },
            NmrNode::CompareMetrics {
                label: "Cmp".into(),
            },
            NmrNode::SpectrumPlot1D {
                label: "Plot1D".into(),
                visible: true,
                show_real: true,
                show_imag: false,
                show_magnitude: false,
                show_baseline: false,
            },
            NmrNode::default_heatmap_plot_2d(),
        ];
        app.snarl = Snarl::new();
        for (i, node) in nodes_to_add.into_iter().enumerate() {
            let col = (i % 4) as f32;
            let row = (i / 4) as f32;
            let id = app
                .snarl
                .insert_node(egui::pos2(40.0 + col * 320.0, 40.0 + row * 280.0), node);
            if i == 0 {
                app.eval.errors.insert(id, "Synthetic node error".into());
            }
        }
        let ctx = egui::Context::default();
        let workflow_nodes = run_tree(&ctx, |ui| {
            let c = ui.ctx().clone();
            app.show_top_bar(ui, &c);
            app.show_graph_canvas(ui);
        });
        for (role, label) in [
            (Role::ComboBox, "Synthetic 1D preset"),
            (Role::ComboBox, "1D dataset"),
            (Role::ComboBox, "2D dataset"),
            (Role::ComboBox, "Apodization window"),
            (Role::ComboBox, "Wavelet family"),
            (Role::ComboBox, "Wavelet threshold mode"),
            (Role::ComboBox, "Baseline correction method"),
            (Role::ComboBox, "Trace projection mode"),
            (Role::TextInput, "Comparison label"),
            (Role::TextInput, "1D spectrum plot label"),
            (Role::TextInput, "2D heatmap plot label"),
            (Role::CheckBox, "Visible"),
            (Role::CheckBox, "Real"),
            (Role::CheckBox, "Imaginary"),
            (Role::CheckBox, "Magnitude"),
            (Role::CheckBox, "Baseline"),
            (Role::Alert, "Error: Synthetic node error"),
        ] {
            assert!(
                workflow_nodes
                    .iter()
                    .any(|n| n.role() == role && n.label() == Some(label)),
                "Expected AccessKit node ({role:?}, {label:?}) in workflow view"
            );
        }

        // 2. 1D Integrals view (Ethanol preset: CH3, CH2, OH).
        let mut app_int = NmrReadApp::default();
        let ctx_int = egui::Context::default();
        let integrals_nodes = run_tree(&ctx_int, |ui| {
            let c = ui.ctx().clone();
            app_int.show_top_bar(ui, &c);
            app_int.show_analysis_page(ui, &c);
        });
        for (role, label) in [
            (Role::ComboBox, "1D spectrum source"),
            (Role::RadioButton, "Set CH3 as reference region"),
            (Role::TextInput, "Region name for CH3"),
            (Role::SpinButton, "From ppm for CH3"),
            (Role::SpinButton, "To ppm for CH3"),
            (Role::Button, "Zoom to CH3"),
            (Role::Button, "Remove CH3"),
        ] {
            assert!(
                integrals_nodes
                    .iter()
                    .any(|n| n.role() == role && n.label() == Some(label)),
                "Expected AccessKit node ({role:?}, {label:?}) in integrals view"
            );
        }

        // 3. 2D Explorer view missing-F1-axis warning announces once politely.
        let mut app_exp = NmrReadApp::default();
        app_exp.preset(WorkflowPreset::Cosy2D);
        app_exp.refresh_graph(&egui::Context::default());
        app_exp.analysis.page = Page::Explorer;
        for out in app_exp.eval.outputs.values_mut() {
            match out {
                NodeOutput::D2(m) | NodeOutput::Plot2D { matrix: m, .. } => {
                    Arc::make_mut(m).meta.indirect_axis = None;
                }
                _ => {}
            }
        }
        let ctx_exp = egui::Context::default();
        let exp_frame1 = run_tree(&ctx_exp, |ui| {
            let c = ui.ctx().clone();
            app_exp.show_analysis_page(ui, &c);
        });
        let warn1 = exp_frame1
            .iter()
            .find(|n| {
                n.role() == Role::Status
                    && n.label() == Some("Missing F1 axis. Cannot position peaks.")
            })
            .expect("Missing F1 axis warning should expose Role::Status");
        assert_eq!(warn1.live(), Some(Live::Polite));

        let exp_frame2 = run_tree(&ctx_exp, |ui| {
            let c = ui.ctx().clone();
            app_exp.show_analysis_page(ui, &c);
        });
        let warn2 = exp_frame2
            .iter()
            .find(|n| {
                n.role() == Role::Status
                    && n.label() == Some("Missing F1 axis. Cannot position peaks.")
            })
            .expect("Missing F1 axis warning should remain in tree");
        assert_eq!(warn2.live(), Some(Live::Off));
    }
}

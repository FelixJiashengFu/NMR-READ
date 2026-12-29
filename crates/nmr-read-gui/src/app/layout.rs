use super::NmrReadApp;
use super::export_helpers::build_2d_svg_bytes;
use super::io::trigger_save_bytes;
use super::metadata::MetadataTarget;
use super::viewer::NmrSnarlViewer;
use crate::a11y;
use crate::analysis::{Action, Page};
use crate::nodes::{NmrNode, NodeCategory, NodeOutput, PALETTE_NODES, WorkflowPreset};
use crate::plot::show_plot_dock;
use egui::{Color32, Ui};
use egui_snarl::{
    NodeId,
    ui::{SnarlStyle, SnarlWidget},
};
use nmr_core::{ReportFormat, SvgOptions};
use nmr_dsp::contour::ContourOptions;
use nmr_io::export::{export_csv, export_peaks_csv};
use nmr_io::jcamp::write_jcamp_dx;
use nmr_io::pipe::write_nmrpipe_1d;

impl eframe::App for NmrReadApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.render_studio_frame(ui);
    }
}

impl NmrReadApp {
    pub(super) fn render_studio_frame(&mut self, ui: &mut egui::Ui) {
        let ctx = ui.ctx().clone();
        self.poll_async_loads();
        self.handle_dropped_files(&ctx);
        self.command_palette.handle_global_shortcut(&ctx);

        self.show_top_bar(ui, &ctx);

        // Evaluate a new import or preset before displaying measurements.
        if self.dirty {
            self.refresh_graph(&ctx);
        }
        if self.analysis.page != Page::Workflow {
            self.show_analysis_page(ui, &ctx);
            self.inspector.show(&ctx);
            if let Some(cmd) = self.command_palette.show(&ctx) {
                self.run_command_line(&cmd, Some(&ctx));
            }
            if self.dirty {
                self.refresh_graph(&ctx);
            }
            return;
        }

        self.show_palette_panel(ui);
        self.show_inspector_panel(ui);
        self.show_plot_dock_panel(ui);
        self.show_graph_canvas(ui);
        self.inspector.show(&ctx);
        if let Some(cmd) = self.command_palette.show(&ctx) {
            self.run_command_line(&cmd, Some(&ctx));
        }

        if self.dirty {
            self.refresh_graph(&ctx);
        }
    }
}

impl NmrReadApp {
    pub(super) fn show_top_bar(&mut self, ui: &mut Ui, ctx: &egui::Context) {
        egui::Panel::top("top_bar").show(ui, |ui| {
            egui::MenuBar::new().ui(ui, |ui| {
                ui.colored_label(
                    Color32::from_rgb(108, 216, 242),
                    egui::RichText::new("NMR-READ").strong().size(16.),
                );
                ui.separator();

                ui.menu_button("File", |ui| self.show_file_menu(ui, ctx));
                ui.menu_button("Presets", |ui| self.show_presets_menu(ui));

                ui.separator();
                self.analysis.navigation(ui);
                ui.separator();
                let cmd_resp = a11y::action_button(ui, "⌘ Command");
                a11y::accessible_tooltip(&cmd_resp, "Open TopSpin Quick Command Bar (Ctrl+K or /)");
                if cmd_resp.clicked() {
                    self.command_palette.open_palette();
                }
                if ui.button("⟳ Re-run Graph").clicked() {
                    self.eval.clear_cache();
                    self.plot_state.clear_caches();
                    self.analysis.invalidate(&self.snarl);
                    self.dirty = true;
                }
                if self.analysis.page == Page::Workflow
                    && ui
                        .add(
                            egui::Button::selectable(
                                self.graph_inspector.open,
                                "Connections & Nodes",
                            )
                            .min_size(a11y::MIN_TARGET_SIZE),
                        )
                        .clicked()
                {
                    self.graph_inspector.open = !self.graph_inspector.open;
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    a11y::truncated_status_banner(ui, "top_bar_status", &self.status_msg);
                });
            });
        });
    }

    fn show_file_menu(&mut self, ui: &mut Ui, ctx: &egui::Context) {
        if ui.button("Open File / ZIP / Workflow...").clicked() {
            self.spawn_open_file_dialog(ctx);
            ui.close();
        }
        #[cfg(not(target_arch = "wasm32"))]
        if ui
            .button("Open Bruker / Varian / Spinsolve Folder...")
            .clicked()
        {
            self.spawn_open_folder_dialog(ctx);
            ui.close();
        }
        ui.separator();
        if ui.button("Save Workflow (.nmrflow.json)...").clicked() {
            match self.workflow_json() {
                Ok(json) => trigger_save_bytes(
                    "workflow.nmrflow.json".into(),
                    json.into_bytes(),
                    self.tx.clone(),
                    ctx.clone(),
                ),
                Err(e) => self.status_msg = format!("Save workflow failed: {e}"),
            }
            ui.close();
        }
        if self.analysis.page == Page::Explorer {
            if ui
                .button("Export Active 2D -> Publication SVG (.svg)")
                .clicked()
            {
                match self.first_visible_2d() {
                    Some(sig2d) => match build_2d_svg_bytes(
                        &sig2d,
                        None,
                        ContourOptions::default(),
                        &SvgOptions {
                            title: Some(sig2d.meta.title.clone()),
                            ..Default::default()
                        },
                        None,
                        true,
                    ) {
                        Ok(bytes) => trigger_save_bytes(
                            "spectrum-2d.svg".into(),
                            bytes,
                            self.tx.clone(),
                            ctx.clone(),
                        ),
                        Err(e) => self.status_msg = format!("Error: 2D SVG export failed: {e}"),
                    },
                    None => {
                        self.status_msg = "Nothing to export: no visible 2D frequency plane".into()
                    }
                }
                ui.close();
            }
            ui.weak("Use Peaks CSV or Trace + axis CSV in 2D Explorer.");
            return;
        }
        if let Some(source) = self.first_visible_1d() {
            ui.add(egui::Label::new(format!("Exporting {}", source.meta.title)).truncate());
        }
        // Exports now say why nothing happened instead of
        // silently closing the menu when there is nothing to save.
        if ui
            .button("Export Active Spectrum -> Publication SVG (.svg)")
            .clicked()
        {
            match self.active_svg() {
                Ok(bytes) => {
                    trigger_save_bytes("spectrum.svg".into(), bytes, self.tx.clone(), ctx.clone())
                }
                Err(e) => self.status_msg = format!("Error: {e}"),
            }
            ui.close();
        }
        if ui
            .button("Export Analytical Report -> HTML (.html)")
            .clicked()
        {
            self.export_active_1d_report(ReportFormat::Html, ctx);
            ui.close();
        }
        if ui
            .button("Export Analytical Report -> Markdown (.md)")
            .clicked()
        {
            self.export_active_1d_report(ReportFormat::Markdown, ctx);
            ui.close();
        }
        if ui
            .button("Export Analytical Report -> JSON (.json)")
            .clicked()
        {
            self.export_active_1d_report(ReportFormat::Json, ctx);
            ui.close();
        }
        ui.separator();
        if ui.button("Export Active Spectrum -> CSV").clicked() {
            self.export_active_1d("spectrum.csv", |sig| export_csv(sig).into_bytes(), ctx);
            ui.close();
        }
        if ui
            .button("Export Active Spectrum -> JCAMP-DX (.jdx)")
            .clicked()
        {
            self.export_active_1d("spectrum.jdx", |sig| write_jcamp_dx(sig).into_bytes(), ctx);
            ui.close();
        }
        if ui
            .button("Export Active Spectrum -> NMRPipe (.ft1)")
            .clicked()
        {
            self.export_active_1d("spectrum.ft1", write_nmrpipe_1d, ctx);
            ui.close();
        }
        if self.analysis.page == Page::Workflow
            && ui.button("Export first graph peak list → CSV").clicked()
        {
            match self.first_peaks() {
                Some(p) => trigger_save_bytes(
                    "peaks.csv".into(),
                    export_peaks_csv(p).into_bytes(),
                    self.tx.clone(),
                    ctx.clone(),
                ),
                None => {
                    self.status_msg =
                        "Nothing to export: no peak picking output in the graph".into()
                }
            }
            ui.close();
        }
    }

    fn export_active_1d_report(&mut self, fmt: ReportFormat, ctx: &egui::Context) {
        match self.active_report(fmt) {
            Ok((name, bytes)) => trigger_save_bytes(name, bytes, self.tx.clone(), ctx.clone()),
            Err(e) => self.status_msg = format!("Error: {e}"),
        }
    }

    fn export_active_1d(
        &mut self,
        filename: &str,
        encode: impl FnOnce(&nmr_core::Signal1D) -> Vec<u8>,
        ctx: &egui::Context,
    ) {
        match self.first_visible_1d() {
            Some(sig) => {
                trigger_save_bytes(filename.into(), encode(&sig), self.tx.clone(), ctx.clone())
            }
            None => {
                self.status_msg = "Nothing to export: no visible 1D spectrum \
                    (connect a signal to a visible 1D Spectrum Plot node)"
                    .into();
            }
        }
    }

    fn show_presets_menu(&mut self, ui: &mut Ui) {
        if ui.button("qNMR · synthetic mixture (98% w/w)").clicked() {
            self.preset(WorkflowPreset::QnmrMixture);
            ui.close();
        }
        if ui.button("Ethanol integration · 3:2:1").clicked() {
            self.preset(WorkflowPreset::EthanolIntegration);
            ui.close();
        }
        if ui
            .button("1H Ethanol: Noisy vs Wavelet vs Cadzow")
            .clicked()
        {
            self.preset(WorkflowPreset::EthanolDenoiseCompare);
            ui.close();
        }
        if ui
            .button("1H Ethylbenzene: Apod + Auto-Phase + arPLS Baseline")
            .clicked()
        {
            self.preset(WorkflowPreset::PhaseAndBaseline);
            ui.close();
        }
        if ui.button("2D COSY FFT & Heatmap").clicked() {
            self.preset(WorkflowPreset::Cosy2D);
            ui.close();
        }
        if ui
            .button("Phase-Sensitive 2D States-TPPI & Contours")
            .clicked()
        {
            self.preset(WorkflowPreset::StatesTppi2D);
            ui.close();
        }
        if ui.button("Pseudo-2D T1 / DOSY Dynamics").clicked() {
            self.preset(WorkflowPreset::DynamicsPseudo2D);
            ui.close();
        }
    }

    pub(super) fn show_analysis_page(&mut self, ui: &mut Ui, ctx: &egui::Context) {
        egui::CentralPanel::default().show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 7.;
            if let Some(action) = self.analysis.show(ui, &self.snarl, &self.eval) {
                match action {
                    Action::Error(message) => self.status_msg = format!("Error: {message}"),
                    Action::EditRegions => self
                        .analysis
                        .set_studio_mode(crate::analysis::Studio1DMode::IntegralsQnmr),
                    Action::QnmrDemo => self.preset(WorkflowPreset::QnmrMixture),
                    Action::Export(filename, bytes) => {
                        trigger_save_bytes(filename, bytes, self.tx.clone(), ctx.clone())
                    }
                    Action::Extract {
                        plane,
                        axis,
                        fixed_ppm,
                        projection,
                    } => {
                        self.add_trace(
                            NodeId(plane),
                            NmrNode::Trace2D {
                                axis,
                                fixed_ppm,
                                projection,
                            },
                        );
                        ctx.request_repaint();
                    }
                    Action::Inspect(node_id) => {
                        let target = match self.eval.outputs.get(&NodeId(node_id)) {
                            Some(NodeOutput::D1(s) | NodeOutput::Plot1D { signal: s, .. }) => {
                                Some(MetadataTarget::from_1d(s.meta.title.clone(), s))
                            }
                            Some(NodeOutput::D2(s) | NodeOutput::Plot2D { matrix: s, .. }) => {
                                Some(MetadataTarget::from_2d(s.meta.title.clone(), s))
                            }
                            _ => None,
                        };
                        if let Some(target) = target {
                            self.inspector.open_target(target);
                        }
                    }
                    Action::ApplyPhase {
                        node_id,
                        phi0_deg,
                        phi1_deg,
                        pivot_frac,
                    } => {
                        self.apply_phase_to_branch(node_id, phi0_deg, phi1_deg, pivot_frac);
                        ctx.request_repaint();
                    }
                    Action::ApplyHilbert { node_id } => {
                        self.apply_hilbert_to_branch(node_id);
                        ctx.request_repaint();
                    }
                    Action::ApplyAutoRef {
                        node_id,
                        solvent,
                        search_window_ppm,
                    } => {
                        self.apply_auto_ref_to_branch(node_id, solvent, search_window_ppm);
                        ctx.request_repaint();
                    }
                    Action::LoadDynamicsDemo(kind) => {
                        self.load_dynamics_demo(kind);
                        ctx.request_repaint();
                    }
                }
            }
        });
    }

    fn show_palette_panel(&mut self, ui: &mut Ui) {
        egui::Panel::left("palette_panel")
            .resizable(true)
            .default_size(210.0)
            .show(ui, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.heading("Node Palette");
                        let fit_resp = a11y::action_button(ui, "Fit");
                        a11y::accessible_tooltip(&fit_resp, "Recenter the graph");
                        if fit_resp.clicked() {
                            self.fit_canvas = true;
                        }
                    });
                    ui.weak("Click to add onto graph");
                    ui.separator();

                    self.show_palette_categories(ui);
                    self.show_palette_footer(ui);
                });
            });
    }

    fn show_palette_categories(&mut self, ui: &mut Ui) {
        for (idx, &category) in NodeCategory::ALL.iter().enumerate() {
            if idx > 0 {
                ui.add_space(6.0);
            }
            ui.strong(category.label());
            for entry in PALETTE_NODES
                .iter()
                .filter(|entry| entry.category == category)
            {
                if ui.button(format!("+ {}", entry.title)).clicked() {
                    self.add_node_centered((entry.default_node)());
                }
            }
        }
    }

    fn show_palette_footer(&mut self, ui: &mut Ui) {
        ui.separator();
        ui.strong("Supported Formats");
        ui.small("Bruker (fid/ser/1r/2rr), Varian, JEOL (.jdf), Spinsolve (.1d/.dx), NMRPipe, Sparky (.ucsf), JCAMP-DX, nmrML, CSV, ZIP");
        if !self.datasets_1d.is_empty() || !self.datasets_2d.is_empty() {
            ui.separator();
            ui.strong("Loaded Datasets");
            ui.weak("Click a dataset to inspect metadata");
            let mut clicked = None;
            for (k, s) in &self.datasets_1d {
                let text = format!("1D: {k} ({} pts, {:?})", s.len(), s.meta.format);
                if ui
                    .add(egui::Button::new(egui::RichText::new(text).small()).frame(false))
                    .on_hover_text("Click to inspect acquisition & vendor metadata")
                    .clicked()
                {
                    clicked = Some(MetadataTarget::from_1d(k.clone(), s));
                }
            }
            for (k, s) in &self.datasets_2d {
                let text = format!("2D: {k} ({}x{}, {:?})", s.rows, s.cols, s.meta.format);
                if ui
                    .add(egui::Button::new(egui::RichText::new(text).small()).frame(false))
                    .on_hover_text("Click to inspect acquisition & vendor metadata")
                    .clicked()
                {
                    clicked = Some(MetadataTarget::from_2d(k.clone(), s));
                }
            }
            if let Some(target) = clicked {
                self.inspector.open_target(target);
            }
        }
    }

    fn show_plot_dock_panel(&mut self, ui: &mut Ui) {
        egui::Panel::bottom("plot_dock")
            .resizable(true)
            .default_size(330.0)
            .min_size(180.0)
            .show(ui, |ui| {
                show_plot_dock(ui, &self.eval, &mut self.plot_state);
            });
    }

    pub(super) fn show_graph_canvas(&mut self, ui: &mut Ui) {
        egui::CentralPanel::default().show(ui, |ui| {
            let canvas_rect = ui.available_rect_before_wrap();
            let focus_resp = ui.interact(
                canvas_rect,
                ui.id().with("nmr_read_snarl_focus"),
                egui::Sense::focusable_noninteractive(),
            );
            if focus_resp.has_focus() {
                ui.input(|i| {
                    if i.key_pressed(egui::Key::ArrowLeft) {
                        self.pending_pan.x += 60.0;
                    }
                    if i.key_pressed(egui::Key::ArrowRight) {
                        self.pending_pan.x -= 60.0;
                    }
                    if i.key_pressed(egui::Key::ArrowUp) {
                        self.pending_pan.y += 60.0;
                    }
                    if i.key_pressed(egui::Key::ArrowDown) {
                        self.pending_pan.y -= 60.0;
                    }
                    if i.key_pressed(egui::Key::Plus) || i.key_pressed(egui::Key::Equals) {
                        self.pending_zoom *= 1.15;
                    }
                    if i.key_pressed(egui::Key::Minus) {
                        self.pending_zoom /= 1.15;
                    }
                    if i.key_pressed(egui::Key::Num0) {
                        self.fit_canvas = true;
                    }
                });
            }
            let mut viewer = NmrSnarlViewer {
                fit: std::mem::take(&mut self.fit_canvas).then_some(canvas_rect),
                view_rect: canvas_rect,
                pan_delta: std::mem::take(&mut self.pending_pan),
                zoom_factor: std::mem::replace(&mut self.pending_zoom, 1.0),
                dirty: &mut self.dirty,
                status_msg: &mut self.status_msg,
                eval: &self.eval,
                dataset_keys_1d: self.datasets_1d.keys().cloned().collect(),
                dataset_keys_2d: self.datasets_2d.keys().cloned().collect(),
            };
            let mut style = SnarlStyle::new();
            style.node_layout = Some(egui_snarl::ui::NodeLayout::sandwich());
            ui.spacing_mut().text_edit_width = 172.;
            ui.spacing_mut().slider_width = 92.;
            SnarlWidget::new()
                .id_salt("nmr_read_snarl")
                .style(style)
                .show(&mut self.snarl, &mut viewer, ui);
            a11y::draw_focus_ring(ui, canvas_rect, focus_resp.has_focus());
        });
    }
}

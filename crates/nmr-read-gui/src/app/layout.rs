use super::NmrReadApp;
use super::io::trigger_save_bytes;
use super::viewer::NmrSnarlViewer;
use crate::a11y;
use crate::analysis::{Action, Page};
use crate::nodes::{NmrNode, WorkflowPreset};
use crate::plot::show_plot_dock;
use egui::{Color32, Ui};
use egui_snarl::{
    NodeId,
    ui::{SnarlStyle, SnarlWidget},
};
use nmr_dsp::BaselineMethod;
use nmr_io::export::{export_csv, export_peaks_csv};
use nmr_io::jcamp::write_jcamp_dx;
use nmr_io::pipe::write_nmrpipe_1d;

impl eframe::App for NmrReadApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.poll_async_loads();
        self.handle_dropped_files(&ctx);

        self.show_top_bar(ui, &ctx);

        // Evaluate a new import or preset before displaying measurements.
        if self.dirty {
            self.refresh_graph(&ctx);
        }
        if self.analysis.page != Page::Workflow {
            self.show_analysis_page(ui, &ctx);
            return;
        }

        self.show_palette_panel(ui);
        self.show_inspector_panel(ui);
        self.show_plot_dock_panel(ui);
        self.show_graph_canvas(ui);

        if self.dirty {
            self.refresh_graph(&ctx);
        }
    }
}

impl NmrReadApp {
    fn show_top_bar(&mut self, ui: &mut Ui, ctx: &egui::Context) {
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
                if ui.button("⟳ Re-run Graph").clicked() {
                    self.dirty = true;
                }
                if self.analysis.page == Page::Workflow
                    && ui
                        .add(
                            egui::Button::selectable(self.inspector.open, "Connections & Nodes")
                                .min_size(a11y::MIN_TARGET_SIZE),
                        )
                        .clicked()
                {
                    self.inspector.open = !self.inspector.open;
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let status_resp = a11y::focusable_label(
                        ui,
                        egui::RichText::new(&self.status_msg).weak(),
                        true,
                    );
                    a11y::accessible_tooltip(&status_resp, &self.status_msg);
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
            ui.weak("Use Peaks CSV or Trace + axis CSV in the explorer.");
            return;
        }
        if let Some(source) = self.first_visible_1d() {
            ui.add(egui::Label::new(format!("Exporting {}", source.meta.title)).truncate());
        }
        // Exports now say why nothing happened instead of
        // silently closing the menu when there is nothing to save.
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
    }

    fn show_analysis_page(&mut self, ui: &mut Ui, ctx: &egui::Context) {
        egui::CentralPanel::default().show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 7.;
            if let Some(action) = self.analysis.show(ui, &self.snarl, &self.eval) {
                match action {
                    Action::Export(filename, bytes) => {
                        trigger_save_bytes(filename.into(), bytes, self.tx.clone(), ctx.clone())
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

                    self.show_palette_sources_and_conditioning(ui);
                    self.show_palette_spectral_and_outputs(ui);
                    self.show_palette_footer(ui);
                });
            });
    }

    fn show_palette_sources_and_conditioning(&mut self, ui: &mut Ui) {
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
            self.add_node_centered(NmrNode::DcOffset {
                tail_fraction: 0.15,
            });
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
    }

    fn show_palette_spectral_and_outputs(&mut self, ui: &mut Ui) {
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
        if ui.button("+ Reference 1D").clicked() {
            self.add_node_centered(NmrNode::Reference1D {
                observed: 0.0,
                target: 0.0,
                sf_mhz: None,
            });
        }
        if ui.button("+ 2D Slice / Projection").clicked() {
            self.add_node_centered(NmrNode::Trace2D {
                axis: nmr_dsp::plane::Axis::F2,
                fixed_ppm: 4.0,
                projection: None,
            });
        }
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
    }

    fn show_palette_footer(&self, ui: &mut Ui) {
        ui.separator();
        ui.strong("Supported Formats");
        ui.small("Bruker (fid/ser/1r/2rr), Varian, JEOL (.jdf), Spinsolve (.1d/.dx), NMRPipe, Sparky (.ucsf), JCAMP-DX, nmrML, CSV, ZIP");
        if !self.datasets_1d.is_empty() || !self.datasets_2d.is_empty() {
            ui.separator();
            ui.strong("Loaded Datasets");
            for (k, s) in &self.datasets_1d {
                ui.small(format!("1D: {k} ({} pts, {:?})", s.len(), s.meta.format));
            }
            for (k, s) in &self.datasets_2d {
                ui.small(format!(
                    "2D: {k} ({}x{}, {:?})",
                    s.rows, s.cols, s.meta.format
                ));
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

    fn show_graph_canvas(&mut self, ui: &mut Ui) {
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

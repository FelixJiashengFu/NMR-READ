use crate::a11y;
use crate::engine::EvalResults;
use crate::nodes::{NmrNode, NodeOutput, PinKind};
use egui::{Color32, Ui};
use egui_snarl::{
    InPin, NodeId, OutPin, Snarl,
    ui::{PinInfo, SnarlPin, SnarlViewer},
};
use nmr_dsp::{BaselineMethod, SyntheticPreset, ThresholdMode, WaveletFamily, WindowType};

pub(super) struct NmrSnarlViewer<'a> {
    pub fit: Option<egui::Rect>,
    pub dirty: &'a mut bool,
    pub status_msg: &'a mut String,
    pub eval: &'a EvalResults,
    pub dataset_keys_1d: Vec<String>,
    pub dataset_keys_2d: Vec<String>,
}

impl NmrSnarlViewer<'_> {
    fn show_source_body(&self, node_id: NodeId, node: &mut NmrNode, ui: &mut Ui) -> bool {
        let mut changed = false;
        match node {
            NmrNode::Synthetic1D {
                preset,
                points,
                noise_sigma,
                ..
            } => {
                a11y::labeled_combo_box(
                    ui,
                    ("syn_preset", node_id),
                    "Synthetic 1D preset",
                    format!("{preset:?}"),
                    None,
                    |ui| {
                        for p in [
                            SyntheticPreset::Ethanol,
                            SyntheticPreset::Ethylbenzene,
                            SyntheticPreset::TwoPeaks,
                        ] {
                            if ui.selectable_value(preset, p, format!("{p:?}")).changed() {
                                changed = true;
                            }
                        }
                    },
                );
                changed |= ui
                    .add(
                        egui::Slider::new(points, 128..=65536)
                            .logarithmic(true)
                            .text("Points"),
                    )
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
                changed |= ui
                    .add(egui::Slider::new(rows, 32..=256).text("Rows"))
                    .changed();
                changed |= ui
                    .add(egui::Slider::new(cols, 32..=256).text("Cols"))
                    .changed();
                changed |= ui
                    .add(egui::Slider::new(noise_sigma, 0.0..=0.5).text("Noise"))
                    .changed();
            }
            NmrNode::LoadedDataset1D { dataset_key } => {
                changed |= show_dataset_selector(
                    ui,
                    ("ds1d", node_id),
                    "1D dataset",
                    dataset_key,
                    &self.dataset_keys_1d,
                );
            }
            NmrNode::LoadedDataset2D { dataset_key } => {
                changed |= show_dataset_selector(
                    ui,
                    ("ds2d", node_id),
                    "2D dataset",
                    dataset_key,
                    &self.dataset_keys_2d,
                );
            }
            _ => unreachable!(),
        }
        changed
    }

    fn show_conditioning_and_denoise_body(
        node_id: NodeId,
        node: &mut NmrNode,
        ui: &mut Ui,
    ) -> bool {
        let mut changed = false;
        match node {
            NmrNode::RemoveDigitalFilter {
                use_override,
                grpdly_override,
            } => {
                changed |= ui.checkbox(use_override, "Override GRPDLY").changed();
                if *use_override {
                    changed |= ui
                        .add(
                            egui::DragValue::new(grpdly_override)
                                .speed(0.1)
                                .prefix("pts: "),
                        )
                        .changed();
                }
            }
            NmrNode::DcOffset { tail_fraction } => {
                changed |= ui
                    .add(egui::Slider::new(tail_fraction, 0.02..=0.5).text("Tail"))
                    .changed();
            }
            NmrNode::Apodization { config } => {
                a11y::labeled_combo_box(
                    ui,
                    ("apod", node_id),
                    "Apodization window",
                    format!("{:?}", config.window),
                    None,
                    |ui| {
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
                    },
                );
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
                a11y::labeled_combo_box(
                    ui,
                    ("wav_fam", node_id),
                    "Wavelet family",
                    format!("{:?}", config.family),
                    None,
                    |ui| {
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
                    },
                );
                a11y::labeled_combo_box(
                    ui,
                    ("wav_mode", node_id),
                    "Wavelet threshold mode",
                    format!("{:?}", config.mode),
                    None,
                    |ui| {
                        for m in [
                            ThresholdMode::Soft,
                            ThresholdMode::Hard,
                            ThresholdMode::Garrote,
                        ] {
                            if ui
                                .selectable_value(&mut config.mode, m, format!("{m:?}"))
                                .changed()
                            {
                                changed = true;
                            }
                        }
                    },
                );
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
            _ => unreachable!(),
        }
        changed
    }

    fn show_spectral_body(node_id: NodeId, node: &mut NmrNode, ui: &mut Ui) -> bool {
        let mut changed = false;
        match node {
            NmrNode::Fft1D { half_first_point } => {
                changed |= ui.checkbox(half_first_point, "Half 1st point").changed();
            }
            NmrNode::Ifft1D => {}
            NmrNode::Reference1D {
                observed,
                target,
                sf_mhz,
            } => {
                changed |= ui
                    .add(
                        egui::DragValue::new(observed)
                            .speed(0.001)
                            .prefix("Observed ")
                            .suffix(" ppm"),
                    )
                    .changed();
                changed |= ui
                    .add(
                        egui::DragValue::new(target)
                            .speed(0.001)
                            .prefix("Target ")
                            .suffix(" ppm"),
                    )
                    .changed();
                changed |= crate::analysis::observe_frequency(ui, sf_mhz);
            }
            NmrNode::Trace2D {
                axis,
                fixed_ppm,
                projection,
            } => {
                changed |= crate::analysis::trace_controls(ui, axis, projection);
                if projection.is_none() {
                    let label = match axis {
                        nmr_dsp::plane::Axis::F1 => "At F2 ",
                        nmr_dsp::plane::Axis::F2 => "At F1 ",
                    };
                    changed |= ui
                        .add(
                            egui::DragValue::new(fixed_ppm)
                                .speed(0.001)
                                .prefix(label)
                                .suffix(" ppm"),
                        )
                        .changed();
                }
            }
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
                a11y::labeled_combo_box(
                    ui,
                    ("bl_method", node_id),
                    "Baseline correction method",
                    format!("{method:?}"),
                    None,
                    |ui| {
                        for m in [BaselineMethod::ArPls, BaselineMethod::Polynomial] {
                            if ui.selectable_value(method, m, format!("{m:?}")).changed() {
                                changed = true;
                            }
                        }
                    },
                );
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
            _ => unreachable!(),
        }
        changed
    }

    fn show_analysis_output_body(&self, node_id: NodeId, node: &mut NmrNode, ui: &mut Ui) -> bool {
        let mut changed = false;
        match node {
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
                changed |=
                    a11y::labeled_text_edit_singleline(ui, label, "Comparison label").changed();
                if let Some(NodeOutput::Metrics(m)) = self.eval.outputs.get(&node_id) {
                    ui.colored_label(
                        Color32::from_rgb(0x81, 0xc7, 0x84),
                        format!("SNR: {:.1} dB", m.snr_db),
                    );
                    if let Some(ssim) = m.ssim {
                        ui.small(format!(
                            "SSIM: {ssim:.4} | RMSE: {:.4}",
                            m.rmse.unwrap_or(0.0)
                        ));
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
                changed |= a11y::labeled_text_edit_singleline(ui, label, "1D spectrum plot label")
                    .changed();
                ui.horizontal(|ui| {
                    changed |= a11y::checkbox_with_accessible_name(ui, visible, "Vis", "Visible")
                        .changed();
                    changed |=
                        a11y::checkbox_with_accessible_name(ui, show_real, "Re", "Real").changed();
                    changed |=
                        a11y::checkbox_with_accessible_name(ui, show_imag, "Im", "Imaginary")
                            .changed();
                    changed |=
                        a11y::checkbox_with_accessible_name(ui, show_magnitude, "|M|", "Magnitude")
                            .changed();
                    changed |=
                        a11y::checkbox_with_accessible_name(ui, show_baseline, "BL", "Baseline")
                            .changed();
                });
            }
            NmrNode::HeatmapPlot2D {
                label,
                visible,
                use_magnitude,
                floor_pct,
            } => {
                changed |= a11y::labeled_text_edit_singleline(ui, label, "2D heatmap plot label")
                    .changed();
                changed |= ui.checkbox(visible, "Visible").changed();
                changed |= ui.checkbox(use_magnitude, "Magnitude").changed();
                changed |= ui
                    .add(egui::Slider::new(floor_pct, 0.0..=50.0).text("Floor %"))
                    .changed();
            }
            _ => unreachable!(),
        }
        changed
    }
}

fn show_dataset_selector(
    ui: &mut Ui,
    id_salt: impl std::hash::Hash + std::fmt::Debug,
    accessible_name: &str,
    dataset_key: &mut String,
    keys: &[String],
) -> bool {
    let mut changed = false;
    let selected_text = if dataset_key.is_empty() {
        "Select...".to_owned()
    } else {
        dataset_key.clone()
    };
    a11y::labeled_combo_box(ui, id_salt, accessible_name, selected_text, None, |ui| {
        for k in keys {
            if ui.selectable_value(dataset_key, k.clone(), k).changed() {
                changed = true;
            }
        }
    });
    changed
}

fn pin_kind_label(kind: PinKind) -> &'static str {
    match kind {
        PinKind::Signal1D => "1D signal",
        PinKind::Signal2D => "2D signal",
        PinKind::PeakList => "peak list",
    }
}

impl SnarlViewer<NmrNode> for NmrSnarlViewer<'_> {
    fn current_transform(
        &mut self,
        transform: &mut egui::emath::TSTransform,
        snarl: &mut Snarl<NmrNode>,
    ) {
        let Some(view) = self.fit.take() else {
            return;
        };
        let mut bounds = egui::Rect::NOTHING;
        for (pos, _) in snarl.nodes_pos() {
            bounds.extend_with(pos);
            bounds.extend_with(pos + egui::vec2(260., 230.));
        }
        if bounds.is_finite() {
            let scale = ((view.size() - egui::vec2(34., 34.)) / bounds.size())
                .min_elem()
                .clamp(0.2, 1.1);
            *transform = egui::emath::TSTransform::new(
                view.center().to_vec2() - bounds.center().to_vec2() * scale,
                scale,
            );
        }
    }

    fn title(&mut self, node: &NmrNode) -> String {
        node.title().to_string()
    }

    fn inputs(&mut self, node: &NmrNode) -> usize {
        node.input_pins().len()
    }

    fn outputs(&mut self, node: &NmrNode) -> usize {
        node.output_pins().len()
    }

    fn show_input(
        &mut self,
        pin: &InPin,
        ui: &mut Ui,
        snarl: &mut Snarl<NmrNode>,
    ) -> impl SnarlPin + 'static {
        let (label, kind) = snarl[pin.id.node].input_pins()[pin.id.input];
        ui.label(label);
        PinInfo::circle().with_fill(kind.color())
    }

    fn show_output(
        &mut self,
        pin: &OutPin,
        ui: &mut Ui,
        snarl: &mut Snarl<NmrNode>,
    ) -> impl SnarlPin + 'static {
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
        ui.vertical(|ui| {
            ui.set_max_width(234.);
            changed |= match node {
                NmrNode::Synthetic1D { .. }
                | NmrNode::Synthetic2DCosy { .. }
                | NmrNode::LoadedDataset1D { .. }
                | NmrNode::LoadedDataset2D { .. } => self.show_source_body(node_id, node, ui),

                NmrNode::RemoveDigitalFilter { .. }
                | NmrNode::DcOffset { .. }
                | NmrNode::Apodization { .. }
                | NmrNode::ZeroFill { .. }
                | NmrNode::WaveletDenoise { .. }
                | NmrNode::CadzowDenoise { .. }
                | NmrNode::SavitzkyGolay { .. } => {
                    Self::show_conditioning_and_denoise_body(node_id, node, ui)
                }

                NmrNode::Fft1D { .. }
                | NmrNode::Ifft1D
                | NmrNode::Reference1D { .. }
                | NmrNode::Trace2D { .. }
                | NmrNode::PhaseCorrect { .. }
                | NmrNode::BaselineCorrect { .. }
                | NmrNode::Fft2D { .. } => Self::show_spectral_body(node_id, node, ui),

                NmrNode::PeakPick { .. }
                | NmrNode::CompareMetrics { .. }
                | NmrNode::SpectrumPlot1D { .. }
                | NmrNode::HeatmapPlot2D { .. } => {
                    self.show_analysis_output_body(node_id, node, ui)
                }
            };

            if let Some(err) = self.eval.errors.get(&node_id) {
                a11y::alert_banner(ui, ("node_error", node_id), Color32::LIGHT_RED, err);
            } else {
                a11y::clear_live_region(ui, ("node_error", node_id));
                if let Some(ms) = self.eval.timings_ms.get(&node_id) {
                    ui.weak(format!("{ms:.2} ms"));
                }
            }
        });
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
            *self.status_msg = "Cannot connect a node to itself: that would create a cycle".into();
            return;
        }
        if out_kind != in_kind {
            // Previously rejected silently; the drag appeared to do nothing.
            *self.status_msg = format!(
                "Cannot connect '{out_label}' into '{in_label}': pin kinds differ ({} output into {} input)",
                pin_kind_label(out_kind),
                pin_kind_label(in_kind),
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

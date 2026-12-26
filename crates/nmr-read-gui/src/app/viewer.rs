use crate::a11y;
use crate::engine::EvalResults;
use crate::nodes::{NmrNode, NodeOutput, pin_info};
use egui::{Color32, Ui};
use egui_snarl::{
    InPin, InPinId, NodeId, OutPin, OutPinId, Snarl,
    ui::{SnarlPin, SnarlViewer},
};
use nmr_dsp::{
    ApodizationConfig, BaselineMethod, CadzowConfig, SyntheticPreset, ThresholdMode, WaveletConfig,
    WaveletFamily, WindowType,
};

pub(super) struct NmrSnarlViewer<'a> {
    pub fit: Option<egui::Rect>,
    pub view_rect: egui::Rect,
    pub pan_delta: egui::Vec2,
    pub zoom_factor: f32,
    pub dirty: &'a mut bool,
    pub status_msg: &'a mut String,
    pub eval: &'a EvalResults,
    pub dataset_keys_1d: Vec<String>,
    pub dataset_keys_2d: Vec<String>,
}

pub(super) fn apply_canvas_transform(
    transform: &mut egui::emath::TSTransform,
    view_rect: egui::Rect,
    pan_delta: egui::Vec2,
    zoom_factor: f32,
) {
    if pan_delta != egui::Vec2::ZERO {
        transform.translation += pan_delta;
    }
    if (zoom_factor - 1.0).abs() > 1e-4 {
        let new_scale = (transform.scaling * zoom_factor).clamp(0.2, 2.5);
        let ratio = new_scale / transform.scaling;
        let center = view_rect.center().to_vec2();
        transform.translation = center + (transform.translation - center) * ratio;
        transform.scaling = new_scale;
    }
}

pub(super) fn connect_pins(
    snarl: &mut Snarl<NmrNode>,
    from: OutPinId,
    to: InPinId,
    status_msg: &mut String,
) -> bool {
    if from.node == to.node {
        *status_msg = "Cannot connect a node to itself: that would create a cycle".into();
        return false;
    }
    let Some((out_label, out_kind)) = snarl
        .get_node(from.node)
        .and_then(|n| n.output_pins().get(from.output).copied())
    else {
        *status_msg = "Error: Source pin is no longer available".into();
        return false;
    };
    let Some(in_spec) = snarl
        .get_node(to.node)
        .and_then(|n| n.input_pins().get(to.input).copied())
    else {
        *status_msg = "Error: Target pin is no longer available".into();
        return false;
    };
    if out_kind != in_spec.kind {
        *status_msg = format!(
            "Cannot connect '{out_label}' into '{}': pin kinds differ ({} output into {} input)",
            in_spec.label,
            out_kind.label(),
            in_spec.kind.label(),
        );
        return false;
    }
    let existing: Vec<OutPinId> = snarl
        .wires()
        .filter_map(|(out_id, in_id)| (in_id == to).then_some(out_id))
        .collect();
    for remote in existing {
        snarl.disconnect(remote, to);
    }
    snarl.connect(from, to);
    *status_msg = format!(
        "Connected #{} ({out_label}) → #{} ({})",
        from.node.0, to.node.0, in_spec.label
    );
    true
}

fn show_synthetic_1d_body(
    ui: &mut Ui,
    node_id: NodeId,
    preset: &mut SyntheticPreset,
    points: &mut usize,
    noise_sigma: &mut f64,
) -> bool {
    let mut changed = false;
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
    changed
}

fn show_synthetic_2d_cosy_body(
    ui: &mut Ui,
    rows: &mut usize,
    cols: &mut usize,
    noise_sigma: &mut f64,
) -> bool {
    let mut changed = false;
    changed |= ui
        .add(egui::Slider::new(rows, 32..=256).text("Rows"))
        .changed();
    changed |= ui
        .add(egui::Slider::new(cols, 32..=256).text("Cols"))
        .changed();
    changed |= ui
        .add(egui::Slider::new(noise_sigma, 0.0..=0.5).text("Noise"))
        .changed();
    changed
}

fn show_remove_digital_filter_body(
    ui: &mut Ui,
    use_override: &mut bool,
    grpdly_override: &mut f64,
) -> bool {
    let mut changed = ui.checkbox(use_override, "Override GRPDLY").changed();
    if *use_override {
        changed |= ui
            .add(
                egui::DragValue::new(grpdly_override)
                    .speed(0.1)
                    .prefix("pts: "),
            )
            .changed();
    }
    changed
}

fn show_apodization_body(ui: &mut Ui, node_id: NodeId, config: &mut ApodizationConfig) -> bool {
    let mut changed = false;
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
    changed
}

fn show_wavelet_denoise_body(ui: &mut Ui, node_id: NodeId, config: &mut WaveletConfig) -> bool {
    let mut changed = false;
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
    changed
}

fn show_cadzow_denoise_body(ui: &mut Ui, config: &mut CadzowConfig) -> bool {
    let mut changed = false;
    changed |= ui
        .add(egui::Slider::new(&mut config.rank, 1..=64).text("Rank"))
        .changed();
    changed |= ui
        .add(egui::Slider::new(&mut config.iterations, 1..=8).text("Iters"))
        .changed();
    changed |= ui
        .add(egui::Slider::new(&mut config.pencil_fraction, 0.15..=0.5).text("Pencil"))
        .changed();
    changed
}

fn show_savitzky_golay_body(ui: &mut Ui, half_window: &mut usize, poly_order: &mut usize) -> bool {
    let mut changed = false;
    changed |= ui
        .add(egui::Slider::new(half_window, 1..=20).text("HalfWin"))
        .changed();
    changed |= ui
        .add(egui::Slider::new(poly_order, 1..=4).text("Degree"))
        .changed();
    changed
}

fn show_reference_1d_body(
    ui: &mut Ui,
    observed: &mut f64,
    target: &mut f64,
    sf_mhz: &mut Option<f64>,
) -> bool {
    let mut changed = false;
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
    changed
}

fn show_trace_2d_body(
    ui: &mut Ui,
    axis: &mut nmr_dsp::plane::Axis,
    fixed_ppm: &mut f64,
    projection: &mut Option<nmr_dsp::plane::Projection>,
) -> bool {
    let mut changed = crate::analysis::trace_controls(ui, axis, projection);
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
    changed
}

fn show_phase_correct_body(
    ui: &mut Ui,
    phi0_deg: &mut f64,
    phi1_deg: &mut f64,
    auto_entropy: &mut bool,
    allow_first_order: &mut bool,
) -> bool {
    let mut changed = ui.checkbox(auto_entropy, "Auto (Entropy)").changed();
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
    changed
}

fn show_baseline_correct_body(
    ui: &mut Ui,
    node_id: NodeId,
    method: &mut BaselineMethod,
    lambda_exp: &mut f64,
    poly_degree: &mut usize,
) -> bool {
    let mut changed = false;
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
    changed
}

fn show_peak_pick_body(
    ui: &mut Ui,
    snr_threshold: &mut f64,
    min_separation_pts: &mut usize,
    use_magnitude: &mut bool,
) -> bool {
    let mut changed = false;
    changed |= ui
        .add(egui::Slider::new(snr_threshold, 2.0..=30.0).text("SNR Min"))
        .changed();
    changed |= ui
        .add(egui::Slider::new(min_separation_pts, 1..=32).text("Sep pts"))
        .changed();
    changed |= ui.checkbox(use_magnitude, "Magnitude").changed();
    changed
}

fn show_compare_metrics_body(ui: &mut Ui, label: &mut String, output: Option<&NodeOutput>) -> bool {
    let changed = a11y::labeled_text_edit_singleline(ui, label, "Comparison label").changed();
    if let Some(NodeOutput::Metrics(m)) = output {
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
    changed
}

fn show_spectrum_plot_1d_body(
    ui: &mut Ui,
    label: &mut String,
    visible: &mut bool,
    show_real: &mut bool,
    show_imag: &mut bool,
    show_magnitude: &mut bool,
    show_baseline: &mut bool,
) -> bool {
    let mut changed =
        a11y::labeled_text_edit_singleline(ui, label, "1D spectrum plot label").changed();
    ui.horizontal(|ui| {
        changed |= a11y::checkbox_with_accessible_name(ui, visible, "Vis", "Visible").changed();
        changed |= a11y::checkbox_with_accessible_name(ui, show_real, "Re", "Real").changed();
        changed |= a11y::checkbox_with_accessible_name(ui, show_imag, "Im", "Imaginary").changed();
        changed |=
            a11y::checkbox_with_accessible_name(ui, show_magnitude, "|M|", "Magnitude").changed();
        changed |=
            a11y::checkbox_with_accessible_name(ui, show_baseline, "BL", "Baseline").changed();
    });
    changed
}

#[allow(clippy::too_many_arguments)]
fn show_heatmap_plot_2d_body(
    ui: &mut Ui,
    label: &mut String,
    visible: &mut bool,
    use_magnitude: &mut bool,
    floor_pct: &mut f64,
    ceil_pct: &mut f64,
    scale: &mut crate::plot::IntensityScale,
    opacity: &mut f64,
) -> bool {
    let mut changed =
        a11y::labeled_text_edit_singleline(ui, label, "2D heatmap plot label").changed();
    ui.horizontal(|ui| {
        changed |= ui.checkbox(visible, "Visible").changed();
        changed |= ui.checkbox(use_magnitude, "Magnitude").changed();
    });
    ui.horizontal(|ui| {
        ui.label("Scale");
        for s in crate::plot::IntensityScale::ALL {
            if ui.selectable_value(scale, s, s.label()).changed() {
                changed = true;
            }
        }
    });
    changed |= ui
        .add(egui::Slider::new(floor_pct, 0.0..=80.0).text("Floor %"))
        .changed();
    changed |= ui
        .add(egui::Slider::new(ceil_pct, 0.5..=100.0).text("Ceil %"))
        .changed();
    changed |= ui
        .add(egui::Slider::new(opacity, 0.05..=1.0).text("Opacity"))
        .changed();
    changed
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

impl SnarlViewer<NmrNode> for NmrSnarlViewer<'_> {
    fn current_transform(
        &mut self,
        transform: &mut egui::emath::TSTransform,
        snarl: &mut Snarl<NmrNode>,
    ) {
        if let Some(view) = self.fit.take() {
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
        apply_canvas_transform(
            transform,
            self.view_rect,
            std::mem::take(&mut self.pan_delta),
            std::mem::replace(&mut self.zoom_factor, 1.0),
        );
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
        let spec = snarl[pin.id.node].input_pins()[pin.id.input];
        ui.label(format!("{} [{}]", spec.label, spec.kind.short_tag()));
        pin_info(spec.kind)
    }

    fn show_output(
        &mut self,
        pin: &OutPin,
        ui: &mut Ui,
        snarl: &mut Snarl<NmrNode>,
    ) -> impl SnarlPin + 'static {
        let (label, kind) = snarl[pin.id.node].output_pins()[pin.id.output];
        ui.label(format!("{label} [{}]", kind.short_tag()));
        pin_info(kind)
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
                NmrNode::Synthetic1D {
                    preset,
                    points,
                    noise_sigma,
                    ..
                } => show_synthetic_1d_body(ui, node_id, preset, points, noise_sigma),
                NmrNode::Synthetic2DCosy {
                    rows,
                    cols,
                    noise_sigma,
                    ..
                } => show_synthetic_2d_cosy_body(ui, rows, cols, noise_sigma),
                NmrNode::LoadedDataset1D { dataset_key } => show_dataset_selector(
                    ui,
                    ("ds1d", node_id),
                    "1D dataset",
                    dataset_key,
                    &self.dataset_keys_1d,
                ),
                NmrNode::LoadedDataset2D { dataset_key } => show_dataset_selector(
                    ui,
                    ("ds2d", node_id),
                    "2D dataset",
                    dataset_key,
                    &self.dataset_keys_2d,
                ),
                NmrNode::RemoveDigitalFilter {
                    use_override,
                    grpdly_override,
                } => show_remove_digital_filter_body(ui, use_override, grpdly_override),
                NmrNode::DcOffset { tail_fraction } => ui
                    .add(egui::Slider::new(tail_fraction, 0.02..=0.5).text("Tail"))
                    .changed(),
                NmrNode::Apodization { config } => show_apodization_body(ui, node_id, config),
                NmrNode::ZeroFill { multiplier } => ui
                    .add(egui::Slider::new(multiplier, 1..=8).text("x Fill"))
                    .changed(),
                NmrNode::WaveletDenoise { config } => {
                    show_wavelet_denoise_body(ui, node_id, config)
                }
                NmrNode::CadzowDenoise { config } => show_cadzow_denoise_body(ui, config),
                NmrNode::SavitzkyGolay {
                    half_window,
                    poly_order,
                } => show_savitzky_golay_body(ui, half_window, poly_order),
                NmrNode::Fft1D { half_first_point } => {
                    ui.checkbox(half_first_point, "Half 1st point").changed()
                }
                NmrNode::Ifft1D => false,
                NmrNode::Reference1D {
                    observed,
                    target,
                    sf_mhz,
                } => show_reference_1d_body(ui, observed, target, sf_mhz),
                NmrNode::Trace2D {
                    axis,
                    fixed_ppm,
                    projection,
                } => show_trace_2d_body(ui, axis, fixed_ppm, projection),
                NmrNode::PhaseCorrect {
                    phi0_deg,
                    phi1_deg,
                    auto_entropy,
                    allow_first_order,
                    ..
                } => {
                    show_phase_correct_body(ui, phi0_deg, phi1_deg, auto_entropy, allow_first_order)
                }
                NmrNode::BaselineCorrect {
                    method,
                    lambda_exp,
                    poly_degree,
                } => show_baseline_correct_body(ui, node_id, method, lambda_exp, poly_degree),
                NmrNode::Fft2D { transform_f1 } => {
                    ui.checkbox(transform_f1, "Transform F1").changed()
                }
                NmrNode::PeakPick {
                    snr_threshold,
                    min_separation_pts,
                    use_magnitude,
                } => show_peak_pick_body(ui, snr_threshold, min_separation_pts, use_magnitude),
                NmrNode::CompareMetrics { label } => {
                    show_compare_metrics_body(ui, label, self.eval.outputs.get(&node_id))
                }
                NmrNode::SpectrumPlot1D {
                    label,
                    visible,
                    show_real,
                    show_imag,
                    show_magnitude,
                    show_baseline,
                } => show_spectrum_plot_1d_body(
                    ui,
                    label,
                    visible,
                    show_real,
                    show_imag,
                    show_magnitude,
                    show_baseline,
                ),
                NmrNode::HeatmapPlot2D {
                    label,
                    visible,
                    use_magnitude,
                    floor_pct,
                    ceil_pct,
                    scale,
                    opacity,
                } => show_heatmap_plot_2d_body(
                    ui,
                    label,
                    visible,
                    use_magnitude,
                    floor_pct,
                    ceil_pct,
                    scale,
                    opacity,
                ),
            };

            if let Some(err) = self.eval.errors.get(&node_id) {
                a11y::error_alert_banner(ui, ("node_error", node_id), err);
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
        if connect_pins(snarl, from.id, to.id, self.status_msg) {
            *self.dirty = true;
        }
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

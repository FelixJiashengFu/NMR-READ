use crate::a11y;
use crate::engine::EvalResults;
use crate::nodes::{NmrNode, NodeOutput, Plot2DMode, SyntheticPseudo2DKind, pin_info};
use egui::{Color32, Ui};
use egui_snarl::{
    InPin, InPinId, NodeId, OutPin, OutPinId, Snarl,
    ui::{SnarlPin, SnarlViewer},
};
use nmr_core::{
    DynamicsModel, JournalFormat, JournalStyle, LineshapeKind, QuadratureMode, SolventId,
};
use nmr_dsp::compare::NormMode;
use nmr_dsp::{
    ApodizationConfig, BaselineMethod, CadzowConfig, LpDirection, LpMethod, NusAlgorithm,
    RootFixMode, SolventKernel, SolventSuppressMethod, SyntheticPreset, ThresholdMode,
    WaveletConfig, WaveletFamily, WindowType,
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

pub fn apply_canvas_transform(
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

pub fn fit_transform_for_snarl(
    snarl: &Snarl<NmrNode>,
    view: egui::Rect,
) -> Option<egui::emath::TSTransform> {
    let mut bounds = egui::Rect::NOTHING;
    for (pos, _) in snarl.nodes_pos() {
        bounds.extend_with(pos);
        bounds.extend_with(pos + egui::vec2(260., 230.));
    }
    if !bounds.is_finite() {
        return None;
    }
    let scale = ((view.size() - egui::vec2(34., 34.)) / bounds.size())
        .min_elem()
        .clamp(0.2, 1.1);
    Some(egui::emath::TSTransform::new(
        view.center().to_vec2() - bounds.center().to_vec2() * scale,
        scale,
    ))
}

pub fn connect_pins(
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

pub fn disconnect_pins(snarl: &mut Snarl<NmrNode>, from: OutPinId, to: InPinId, dirty: &mut bool) {
    snarl.disconnect(from, to);
    *dirty = true;
}

pub fn drop_input_wires(snarl: &mut Snarl<NmrNode>, pin: InPinId, dirty: &mut bool) {
    snarl.drop_inputs(pin);
    *dirty = true;
}

pub fn drop_output_wires(snarl: &mut Snarl<NmrNode>, pin: OutPinId, dirty: &mut bool) {
    snarl.drop_outputs(pin);
    *dirty = true;
}

pub fn remove_node(snarl: &mut Snarl<NmrNode>, node: NodeId, dirty: &mut bool) {
    snarl.remove_node(node);
    *dirty = true;
}

#[allow(clippy::too_many_arguments)]
fn show_synthetic_1d_body(
    ui: &mut Ui,
    node_id: NodeId,
    preset: &mut SyntheticPreset,
    points: &mut usize,
    sf_mhz: &mut f64,
    sw_ppm: &mut f64,
    carrier_ppm: &mut f64,
    noise_sigma: &mut f64,
    seed: &mut u64,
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
                SyntheticPreset::QnmrMixture,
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
    egui::CollapsingHeader::new("Axis & Seed")
        .id_salt(("syn_axis", node_id))
        .show(ui, |ui| {
            changed |= ui
                .add(
                    egui::DragValue::new(sf_mhz)
                        .range(40.0..=1200.0)
                        .speed(1.0)
                        .prefix("SF ")
                        .suffix(" MHz"),
                )
                .changed();
            changed |= ui
                .add(
                    egui::DragValue::new(sw_ppm)
                        .range(1.0..=400.0)
                        .speed(0.1)
                        .prefix("SW ")
                        .suffix(" ppm"),
                )
                .changed();
            changed |= ui
                .add(
                    egui::DragValue::new(carrier_ppm)
                        .range(-50.0..=250.0)
                        .speed(0.1)
                        .prefix("O1 ")
                        .suffix(" ppm"),
                )
                .changed();
            changed |= ui.add(egui::DragValue::new(seed).prefix("Seed ")).changed();
        });
    changed
}

fn show_synthetic_2d_cosy_body(
    ui: &mut Ui,
    node_id: NodeId,
    rows: &mut usize,
    cols: &mut usize,
    noise_sigma: &mut f64,
    quadrature_mode: &mut Option<QuadratureMode>,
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
    let cur = quadrature_label(*quadrature_mode);
    a11y::labeled_combo_box(
        ui,
        ("syn2d_quad", node_id),
        "Synthetic 2D quadrature mode",
        cur,
        None,
        |ui| {
            for (val, name) in [
                (None, "Complex COSY"),
                (Some(QuadratureMode::States), "States"),
                (Some(QuadratureMode::StatesTppi), "States-TPPI"),
                (Some(QuadratureMode::EchoAntiecho), "Echo-Antiecho"),
            ] {
                if ui.selectable_value(quadrature_mode, val, name).changed() {
                    changed = true;
                }
            }
        },
    );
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
                WindowType::Traficante,
                WindowType::TraficanteSnr,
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
    match config.window {
        WindowType::Exponential
        | WindowType::LorentzToGauss
        | WindowType::Traficante
        | WindowType::TraficanteSnr => {
            changed |= ui
                .add(egui::Slider::new(&mut config.lb_hz, -5.0..=15.0).text("LB (Hz)"))
                .changed();
        }
        _ => {}
    }
    if config.window == WindowType::LorentzToGauss {
        changed |= ui
            .add(egui::Slider::new(&mut config.gb_frac, 0.01..=1.0).text("GB frac"))
            .changed();
    }
    if config.window == WindowType::SineBell {
        changed |= ui
            .add(egui::Slider::new(&mut config.sine_shift, 0.0..=0.95).text("Shift"))
            .changed();
        changed |= ui
            .add(egui::Slider::new(&mut config.sine_power, 0.5..=4.0).text("Power"))
            .changed();
    }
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
    pivot_frac: &mut f64,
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
            .add(egui::Slider::new(phi1_deg, -360.0..=360.0).text("PH1"))
            .changed();
        changed |= ui
            .add(egui::Slider::new(pivot_frac, 0.0..=1.0).text("Pivot"))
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
            for m in [
                BaselineMethod::ArPls,
                BaselineMethod::AirPls,
                BaselineMethod::Polynomial,
                BaselineMethod::Bernstein,
            ] {
                if ui.selectable_value(method, m, format!("{m:?}")).changed() {
                    changed = true;
                }
            }
        },
    );
    match method {
        BaselineMethod::ArPls | BaselineMethod::AirPls => {
            changed |= ui
                .add(egui::Slider::new(lambda_exp, 2.0..=8.0).text("log10(λ)"))
                .changed();
        }
        BaselineMethod::Polynomial | BaselineMethod::Bernstein => {
            changed |= ui
                .add(egui::Slider::new(poly_degree, 1..=10).text("Degree"))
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
    view_mode: &mut Plot2DMode,
    contour_levels: &mut usize,
    contour_factor: &mut f64,
    contour_floor_pct: &mut f64,
    show_projections: &mut bool,
) -> bool {
    let mut changed =
        a11y::labeled_text_edit_singleline(ui, label, "2D heatmap plot label").changed();
    ui.horizontal(|ui| {
        changed |= ui.checkbox(visible, "Visible").changed();
        changed |= ui.checkbox(use_magnitude, "Magnitude").changed();
    });
    ui.horizontal(|ui| {
        for mode in Plot2DMode::ALL {
            if ui.selectable_value(view_mode, mode, mode.label()).changed() {
                changed = true;
            }
        }
    });
    if *view_mode != Plot2DMode::Heatmap {
        changed |= ui
            .add(egui::Slider::new(contour_levels, 4..=24).text("Levels"))
            .changed();
        changed |= ui
            .add(egui::Slider::new(contour_factor, 1.1..=2.5).text("Factor"))
            .changed();
        changed |= ui
            .add(egui::Slider::new(contour_floor_pct, 0.2..=50.0).text("Base %"))
            .changed();
        changed |= ui.checkbox(show_projections, "Projections").changed();
    }
    if *view_mode != Plot2DMode::Contour {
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
    }
    changed
}

fn show_zero_fill_body(
    ui: &mut Ui,
    multiplier: &mut usize,
    target_len: &mut Option<usize>,
) -> bool {
    let mut changed = false;
    let mut explicit = target_len.is_some();
    if ui.checkbox(&mut explicit, "Explicit size (SI)").changed() {
        *target_len = explicit.then_some(16384);
        changed = true;
    }
    if let Some(len) = target_len {
        changed |= ui
            .add(
                egui::DragValue::new(len)
                    .range(64..=1_048_576)
                    .speed(256.0)
                    .prefix("SI "),
            )
            .changed();
    } else {
        changed |= ui
            .add(egui::Slider::new(multiplier, 1..=8).text("x Fill"))
            .changed();
    }
    changed
}

#[allow(clippy::too_many_arguments)]
fn show_lp_body(
    ui: &mut Ui,
    node_id: NodeId,
    method: &mut LpMethod,
    direction: &mut LpDirection,
    order: &mut usize,
    predict_points: &mut usize,
    root_fix: &mut RootFixMode,
    replace_initial: &mut bool,
) -> bool {
    let mut changed = false;
    let cur = match method {
        LpMethod::Burg => "Burg",
        LpMethod::Svd { .. } => "SVD",
        LpMethod::Tls => "TLS",
    };
    a11y::labeled_combo_box(ui, ("lp_method", node_id), "LP method", cur, None, |ui| {
        if ui
            .selectable_label(matches!(method, LpMethod::Burg), "Burg")
            .clicked()
        {
            *method = LpMethod::Burg;
            changed = true;
        }
        if ui
            .selectable_label(matches!(method, LpMethod::Svd { .. }), "SVD")
            .clicked()
        {
            *method = LpMethod::Svd {
                rank: None,
                tol: 0.01,
            };
            changed = true;
        }
        if ui
            .selectable_label(matches!(method, LpMethod::Tls), "TLS")
            .clicked()
        {
            *method = LpMethod::Tls;
            changed = true;
        }
    });
    ui.horizontal(|ui| {
        for (dir, name) in [
            (LpDirection::Forward, "Fwd"),
            (LpDirection::Backward, "Back"),
            (LpDirection::MirrorForward, "Mirror"),
        ] {
            if ui.selectable_value(direction, dir, name).changed() {
                changed = true;
            }
        }
    });
    changed |= ui
        .add(egui::Slider::new(order, 2..=48).text("Order"))
        .changed();
    changed |= ui
        .add(egui::Slider::new(predict_points, 1..=256).text("Pts"))
        .changed();
    ui.horizontal(|ui| {
        for (rf, name) in [
            (RootFixMode::Reflect, "Reflect"),
            (RootFixMode::OnUnitCircle, "Unit"),
            (RootFixMode::None, "Off"),
        ] {
            if ui.selectable_value(root_fix, rf, name).changed() {
                changed = true;
            }
        }
    });
    if *direction == LpDirection::Backward {
        changed |= ui.checkbox(replace_initial, "Replace initial").changed();
    }
    changed
}

fn show_nus_body(
    ui: &mut Ui,
    algorithm: &mut NusAlgorithm,
    full_points: &mut usize,
    max_iter: &mut usize,
    threshold_factor: &mut f64,
    zero_fill_factor: &mut usize,
    half_first_point: &mut bool,
) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        for (alg, name) in [
            (NusAlgorithm::IstS, "IST-S"),
            (NusAlgorithm::IstD, "IST-D"),
            (NusAlgorithm::VirtualEchoIst, "VE-IST"),
        ] {
            if ui.selectable_value(algorithm, alg, name).changed() {
                changed = true;
            }
        }
    });
    changed |= ui
        .add(
            egui::DragValue::new(full_points)
                .range(0..=4096)
                .prefix("Full N "),
        )
        .changed();
    changed |= ui
        .add(egui::Slider::new(max_iter, 20..=600).text("Iters"))
        .changed();
    changed |= ui
        .add(egui::Slider::new(threshold_factor, 0.85..=0.995).text("Decay"))
        .changed();
    ui.horizontal(|ui| {
        changed |= ui
            .add(egui::Slider::new(zero_fill_factor, 1..=4).text("ZF"))
            .changed();
        changed |= ui.checkbox(half_first_point, "½ pt0").changed();
    });
    changed
}

fn show_solvent_suppress_body(
    ui: &mut Ui,
    node_id: NodeId,
    method: &mut SolventSuppressMethod,
) -> bool {
    let mut changed = false;
    let cur = match method {
        SolventSuppressMethod::TimeDomain { .. } => "Time-Domain Conv",
        SolventSuppressMethod::WhittakerGap { .. } => "Whittaker Gap",
        SolventSuppressMethod::Hlsvd { .. } => "HLSVD",
    };
    a11y::labeled_combo_box(
        ui,
        ("sol_sup", node_id),
        "Solvent suppression method",
        cur,
        None,
        |ui| {
            if ui
                .selectable_label(
                    matches!(method, SolventSuppressMethod::TimeDomain { .. }),
                    "Time-Domain Conv",
                )
                .clicked()
            {
                *method = SolventSuppressMethod::default();
                changed = true;
            }
            if ui
                .selectable_label(
                    matches!(method, SolventSuppressMethod::WhittakerGap { .. }),
                    "Whittaker Gap",
                )
                .clicked()
            {
                *method = SolventSuppressMethod::WhittakerGap {
                    center_ppm: 4.79,
                    half_width_ppm: 0.15,
                    lambda: 1e5,
                };
                changed = true;
            }
            if ui
                .selectable_label(
                    matches!(method, SolventSuppressMethod::Hlsvd { .. }),
                    "HLSVD",
                )
                .clicked()
            {
                *method = SolventSuppressMethod::Hlsvd {
                    rank: 15,
                    freq_low_hz: -50.0,
                    freq_high_hz: 50.0,
                    hankel_len: 128,
                };
                changed = true;
            }
        },
    );
    match method {
        SolventSuppressMethod::TimeDomain {
            kernel,
            half_width,
            offset_hz,
        } => {
            ui.horizontal(|ui| {
                for (k, name) in [
                    (SolventKernel::Sine, "Sin"),
                    (SolventKernel::Sine2, "Sin²"),
                    (SolventKernel::Boxcar, "Box"),
                    (SolventKernel::Gaussian, "Gau"),
                ] {
                    if ui.selectable_value(kernel, k, name).changed() {
                        changed = true;
                    }
                }
            });
            changed |= ui
                .add(egui::Slider::new(half_width, 4..=64).text("HalfWin"))
                .changed();
            changed |= ui
                .add(
                    egui::DragValue::new(offset_hz)
                        .speed(1.0)
                        .prefix("Off ")
                        .suffix(" Hz"),
                )
                .changed();
        }
        SolventSuppressMethod::WhittakerGap {
            center_ppm,
            half_width_ppm,
            lambda,
        } => {
            changed |= ui
                .add(
                    egui::DragValue::new(center_ppm)
                        .speed(0.01)
                        .prefix("Center ")
                        .suffix(" ppm"),
                )
                .changed();
            changed |= ui
                .add(
                    egui::DragValue::new(half_width_ppm)
                        .speed(0.005)
                        .range(0.01..=2.0)
                        .prefix("±")
                        .suffix(" ppm"),
                )
                .changed();
            changed |= ui
                .add(
                    egui::DragValue::new(lambda)
                        .range(10.0..=1e10)
                        .speed(1000.0)
                        .prefix("λ "),
                )
                .changed();
        }
        SolventSuppressMethod::Hlsvd {
            rank,
            freq_low_hz,
            freq_high_hz,
            hankel_len,
        } => {
            changed |= ui
                .add(egui::Slider::new(rank, 4..=30).text("Rank"))
                .changed();
            ui.horizontal(|ui| {
                changed |= ui
                    .add(egui::DragValue::new(freq_low_hz).speed(1.0).suffix(" Hz"))
                    .changed();
                changed |= ui
                    .add(egui::DragValue::new(freq_high_hz).speed(1.0).suffix(" Hz"))
                    .changed();
            });
            changed |= ui
                .add(egui::Slider::new(hankel_len, 32..=256).text("Hankel"))
                .changed();
        }
    }
    changed
}

fn quadrature_label(mode: Option<QuadratureMode>) -> &'static str {
    match mode {
        None | Some(QuadratureMode::Undefined) => "Auto / Complex",
        Some(QuadratureMode::States) => "States",
        Some(QuadratureMode::StatesTppi) => "States-TPPI",
        Some(QuadratureMode::EchoAntiecho) => "Echo-Antiecho",
        Some(QuadratureMode::Tppi) => "TPPI",
        Some(QuadratureMode::Qseq) => "QSEQ",
        Some(QuadratureMode::Qf) => "QF",
        Some(QuadratureMode::Custom(_)) => "Custom",
    }
}

#[allow(clippy::too_many_arguments)]
fn show_fft_2d_body(
    ui: &mut Ui,
    node_id: NodeId,
    transform_f1: &mut bool,
    quadrature_mode: &mut Option<QuadratureMode>,
    f2_p0_deg: &mut f64,
    f2_p1_deg: &mut f64,
    f1_p0_deg: &mut f64,
    f1_p1_deg: &mut f64,
    f2_zero_fill: &mut usize,
    f1_zero_fill: &mut usize,
    remove_df_f2: &mut bool,
) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        changed |= ui.checkbox(transform_f1, "F1 FFT").changed();
        changed |= ui.checkbox(remove_df_f2, "Rem F2 DF").changed();
    });
    let label = quadrature_label(*quadrature_mode);
    a11y::labeled_combo_box(
        ui,
        ("fft2d_quad", node_id),
        "2D quadrature mode",
        label,
        None,
        |ui| {
            for (val, name) in [
                (None, "Auto / Complex"),
                (Some(QuadratureMode::States), "States"),
                (Some(QuadratureMode::StatesTppi), "States-TPPI"),
                (Some(QuadratureMode::EchoAntiecho), "Echo-Antiecho"),
                (Some(QuadratureMode::Tppi), "TPPI"),
                (Some(QuadratureMode::Qf), "QF"),
            ] {
                if ui.selectable_value(quadrature_mode, val, name).changed() {
                    changed = true;
                }
            }
        },
    );
    ui.horizontal(|ui| {
        changed |= ui
            .add(
                egui::DragValue::new(f2_zero_fill)
                    .range(0..=4)
                    .prefix("ZF2 ×"),
            )
            .changed();
        changed |= ui
            .add(
                egui::DragValue::new(f1_zero_fill)
                    .range(0..=4)
                    .prefix("ZF1 ×"),
            )
            .changed();
    });
    if quadrature_mode.is_some() {
        changed |= ui
            .add(egui::Slider::new(f2_p0_deg, -180.0..=180.0).text("F2 P0"))
            .changed();
        changed |= ui
            .add(egui::Slider::new(f2_p1_deg, -360.0..=360.0).text("F2 P1"))
            .changed();
        changed |= ui
            .add(egui::Slider::new(f1_p0_deg, -180.0..=180.0).text("F1 P0"))
            .changed();
        changed |= ui
            .add(egui::Slider::new(f1_p1_deg, -360.0..=360.0).text("F1 P1"))
            .changed();
    }
    changed
}

fn show_deconvolve_body(
    ui: &mut Ui,
    lineshape: &mut LineshapeKind,
    snr_threshold: &mut f64,
    detect_shoulders: &mut bool,
    max_peaks: &mut usize,
    output: Option<&NodeOutput>,
) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        for (kind, name) in [
            (LineshapeKind::Lorentzian, "Lor"),
            (LineshapeKind::Gaussian, "Gau"),
            (LineshapeKind::PseudoVoigt, "Voigt"),
        ] {
            if ui.selectable_value(lineshape, kind, name).changed() {
                changed = true;
            }
        }
    });
    changed |= ui
        .add(egui::Slider::new(snr_threshold, 2.0..=30.0).text("SNR"))
        .changed();
    ui.horizontal(|ui| {
        changed |= ui.checkbox(detect_shoulders, "Shoulders").changed();
        changed |= ui
            .add(
                egui::DragValue::new(max_peaks)
                    .range(4..=512)
                    .prefix("Max "),
            )
            .changed();
    });
    if let Some(NodeOutput::Deconvolution(d)) = output {
        ui.small(format!("{} peaks | R²={:.4}", d.peaks.len(), d.r_squared));
    }
    changed
}

fn show_multiplet_body(
    ui: &mut Ui,
    max_j_hz: &mut f64,
    style: &mut JournalStyle,
    format: &mut JournalFormat,
    solvent: &mut Option<String>,
    output: Option<&NodeOutput>,
) -> bool {
    let mut changed = ui
        .add(egui::Slider::new(max_j_hz, 4.0..=30.0).text("Max J (Hz)"))
        .changed();
    ui.horizontal(|ui| {
        for (st, name) in [
            (JournalStyle::Acs, "ACS"),
            (JournalStyle::Rsc, "RSC"),
            (JournalStyle::Angewandte, "Angew"),
            (JournalStyle::Nature, "Nature"),
        ] {
            if ui.selectable_value(style, st, name).changed() {
                changed = true;
            }
        }
    });
    ui.horizontal(|ui| {
        for (f, name) in [
            (JournalFormat::PlainText, "Text"),
            (JournalFormat::Markdown, "MD"),
            (JournalFormat::Latex, "LaTeX"),
        ] {
            if ui.selectable_value(format, f, name).changed() {
                changed = true;
            }
        }
    });
    let mut solv_text = solvent.clone().unwrap_or_default();
    if a11y::labeled_text_edit(
        ui,
        egui::TextEdit::singleline(&mut solv_text).hint_text("Solvent (opt)"),
        "Multiplet solvent label",
    )
    .changed()
    {
        *solvent = (!solv_text.trim().is_empty()).then_some(solv_text);
        changed = true;
    }
    if let Some(NodeOutput::Multiplets(rep)) = output {
        ui.small(format!("{} multiplets", rep.multiplets.len()));
    }
    changed
}

fn show_dynamics_fit_body(
    ui: &mut Ui,
    node_id: NodeId,
    model: &mut DynamicsModel,
    half_window_bins: &mut usize,
    output: Option<&NodeOutput>,
) -> bool {
    let mut changed = false;
    a11y::labeled_combo_box(
        ui,
        ("dyn_model", node_id),
        "Dynamics fit model",
        format!("{model:?}"),
        None,
        |ui| {
            for m in [
                DynamicsModel::T1InversionRecovery,
                DynamicsModel::T1SaturationRecovery,
                DynamicsModel::T2Cpmg,
                DynamicsModel::DosyMonopolar,
                DynamicsModel::DosyBipolarLed,
                DynamicsModel::DosyDstebpgp3s,
            ] {
                if ui.selectable_value(model, m, format!("{m:?}")).changed() {
                    changed = true;
                }
            }
        },
    );
    changed |= ui
        .add(egui::Slider::new(half_window_bins, 0..=12).text("±Bins"))
        .changed();
    if let Some(NodeOutput::Dynamics(fit)) = output {
        ui.small(format!(
            "{} curves ({})",
            fit.curves.len(),
            fit.primary_unit
        ));
    }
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
        if let Some(view) = self.fit.take()
            && let Some(fitted) = fit_transform_for_snarl(snarl, view)
        {
            *transform = fitted;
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

    #[expect(
        clippy::too_many_lines,
        reason = "Existing Studio view couples drawing, interaction and accessibility"
    )]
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
                    sf_mhz,
                    sw_ppm,
                    carrier_ppm,
                    noise_sigma,
                    seed,
                } => show_synthetic_1d_body(
                    ui,
                    node_id,
                    preset,
                    points,
                    sf_mhz,
                    sw_ppm,
                    carrier_ppm,
                    noise_sigma,
                    seed,
                ),
                NmrNode::Synthetic2DCosy {
                    rows,
                    cols,
                    noise_sigma,
                    quadrature_mode,
                    ..
                } => show_synthetic_2d_cosy_body(
                    ui,
                    node_id,
                    rows,
                    cols,
                    noise_sigma,
                    quadrature_mode,
                ),
                NmrNode::SyntheticPseudo2D { model } => {
                    let mut c = false;
                    for kind in SyntheticPseudo2DKind::ALL {
                        c |= ui.selectable_value(model, kind, kind.label()).changed();
                    }
                    c
                }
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
                NmrNode::ZeroFill {
                    multiplier,
                    target_len,
                } => show_zero_fill_body(ui, multiplier, target_len),
                NmrNode::LinearPrediction {
                    method,
                    direction,
                    order,
                    predict_points,
                    root_fix,
                    replace_initial,
                } => show_lp_body(
                    ui,
                    node_id,
                    method,
                    direction,
                    order,
                    predict_points,
                    root_fix,
                    replace_initial,
                ),
                NmrNode::SolventSuppress { method } => {
                    show_solvent_suppress_body(ui, node_id, method)
                }
                NmrNode::WaveletDenoise { config } => {
                    show_wavelet_denoise_body(ui, node_id, config)
                }
                NmrNode::CadzowDenoise { config } => show_cadzow_denoise_body(ui, config),
                NmrNode::SavitzkyGolay {
                    half_window,
                    poly_order,
                } => show_savitzky_golay_body(ui, half_window, poly_order),
                NmrNode::NusReconstruct {
                    algorithm,
                    full_points,
                    max_iter,
                    threshold_factor,
                    zero_fill_factor,
                    half_first_point,
                } => show_nus_body(
                    ui,
                    algorithm,
                    full_points,
                    max_iter,
                    threshold_factor,
                    zero_fill_factor,
                    half_first_point,
                ),
                NmrNode::Fft1D { half_first_point } => {
                    ui.checkbox(half_first_point, "Half 1st point").changed()
                }
                NmrNode::Ifft1D => false,
                NmrNode::HilbertTransform { exact } => {
                    ui.checkbox(exact, "Exact circular (1x)").changed()
                }
                NmrNode::Reference1D {
                    observed,
                    target,
                    sf_mhz,
                    ..
                } => show_reference_1d_body(ui, observed, target, sf_mhz),
                NmrNode::AutoReference1D {
                    solvent,
                    search_window_ppm,
                } => {
                    let mut c = false;
                    let selected_solvent = solvent.clone();
                    a11y::labeled_combo_box(
                        ui,
                        ("auto_ref_solv", node_id),
                        "Reference solvent",
                        selected_solvent.as_str(),
                        None,
                        |ui| {
                            for s in SolventId::ALL {
                                let name = s.display_name();
                                if ui.selectable_label(solvent == name, name).clicked() {
                                    *solvent = name.to_string();
                                    c = true;
                                }
                            }
                        },
                    );
                    c |= ui
                        .add(
                            egui::DragValue::new(search_window_ppm)
                                .speed(0.01)
                                .range(0.02..=3.0)
                                .prefix("±")
                                .suffix(" ppm"),
                        )
                        .changed();
                    c
                }
                NmrNode::Trace2D {
                    axis,
                    fixed_ppm,
                    projection,
                } => show_trace_2d_body(ui, axis, fixed_ppm, projection),
                NmrNode::PhaseCorrect {
                    phi0_deg,
                    phi1_deg,
                    pivot_frac,
                    auto_entropy,
                    allow_first_order,
                } => show_phase_correct_body(
                    ui,
                    phi0_deg,
                    phi1_deg,
                    pivot_frac,
                    auto_entropy,
                    allow_first_order,
                ),
                NmrNode::BaselineCorrect {
                    method,
                    lambda_exp,
                    poly_degree,
                } => show_baseline_correct_body(ui, node_id, method, lambda_exp, poly_degree),
                NmrNode::Fft2D {
                    transform_f1,
                    quadrature_mode,
                    f2_p0_deg,
                    f2_p1_deg,
                    f1_p0_deg,
                    f1_p1_deg,
                    f2_zero_fill,
                    f1_zero_fill,
                    remove_df_f2,
                } => show_fft_2d_body(
                    ui,
                    node_id,
                    transform_f1,
                    quadrature_mode,
                    f2_p0_deg,
                    f2_p1_deg,
                    f1_p0_deg,
                    f1_p1_deg,
                    f2_zero_fill,
                    f1_zero_fill,
                    remove_df_f2,
                ),
                NmrNode::PeakPick {
                    snr_threshold,
                    min_separation_pts,
                    use_magnitude,
                } => show_peak_pick_body(ui, snr_threshold, min_separation_pts, use_magnitude),
                NmrNode::Deconvolve1D {
                    lineshape,
                    snr_threshold,
                    detect_shoulders,
                    max_peaks,
                } => show_deconvolve_body(
                    ui,
                    lineshape,
                    snr_threshold,
                    detect_shoulders,
                    max_peaks,
                    self.eval.outputs.get(&node_id),
                ),
                NmrNode::MultipletAnalyze {
                    max_j_hz,
                    style,
                    format,
                    solvent,
                } => show_multiplet_body(
                    ui,
                    max_j_hz,
                    style,
                    format,
                    solvent,
                    self.eval.outputs.get(&node_id),
                ),
                NmrNode::CompareSpectra {
                    norm_mode,
                    difference,
                } => {
                    let mut c = ui.checkbox(difference, "Difference (A - B)").changed();
                    ui.horizontal(|ui| {
                        for (m, name) in [
                            (NormMode::Raw, "Raw"),
                            (NormMode::MaxAbs, "Max"),
                            (NormMode::TotalArea, "Area"),
                            (NormMode::NoiseSigma, "SNR"),
                        ] {
                            c |= ui.selectable_value(norm_mode, m, name).changed();
                        }
                    });
                    c
                }
                NmrNode::CompareMetrics { label } => {
                    show_compare_metrics_body(ui, label, self.eval.outputs.get(&node_id))
                }
                NmrNode::DynamicsFit {
                    model,
                    half_window_bins,
                    ..
                } => show_dynamics_fit_body(
                    ui,
                    node_id,
                    model,
                    half_window_bins,
                    self.eval.outputs.get(&node_id),
                ),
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
                    view_mode,
                    contour_levels,
                    contour_factor,
                    contour_floor_pct,
                    show_projections,
                } => show_heatmap_plot_2d_body(
                    ui,
                    label,
                    visible,
                    use_magnitude,
                    floor_pct,
                    ceil_pct,
                    scale,
                    opacity,
                    view_mode,
                    contour_levels,
                    contour_factor,
                    contour_floor_pct,
                    show_projections,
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
            remove_node(snarl, node, self.dirty);
            ui.close();
        }
    }

    fn connect(&mut self, from: &OutPin, to: &InPin, snarl: &mut Snarl<NmrNode>) {
        if connect_pins(snarl, from.id, to.id, self.status_msg) {
            *self.dirty = true;
        }
    }

    fn disconnect(&mut self, from: &OutPin, to: &InPin, snarl: &mut Snarl<NmrNode>) {
        disconnect_pins(snarl, from.id, to.id, self.dirty);
    }

    fn drop_inputs(&mut self, pin: &InPin, snarl: &mut Snarl<NmrNode>) {
        drop_input_wires(snarl, pin.id, self.dirty);
    }

    fn drop_outputs(&mut self, pin: &OutPin, snarl: &mut Snarl<NmrNode>) {
        drop_output_wires(snarl, pin.id, self.dirty);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn connect_pins_rejects_self_loop_missing_pins_and_kind_mismatch() {
        let mut snarl = Snarl::new();
        let src_1d = snarl.insert_node(egui::pos2(0.0, 0.0), NmrNode::default_synthetic_ethanol());
        let fft_1d = snarl.insert_node(
            egui::pos2(200.0, 0.0),
            NmrNode::Fft1D {
                half_first_point: true,
            },
        );
        let src_2d = snarl.insert_node(
            egui::pos2(0.0, 200.0),
            NmrNode::Synthetic2DCosy {
                rows: 16,
                cols: 16,
                noise_sigma: 0.0,
                seed: 1,
                quadrature_mode: None,
            },
        );

        let mut status = String::new();
        // Self-loop rejected.
        assert!(!connect_pins(
            &mut snarl,
            OutPinId {
                node: fft_1d,
                output: 0,
            },
            InPinId {
                node: fft_1d,
                input: 0,
            },
            &mut status,
        ));
        assert_eq!(
            status,
            "Cannot connect a node to itself: that would create a cycle"
        );

        // Pin-kind mismatch rejected (2D output into 1D input).
        assert!(!connect_pins(
            &mut snarl,
            OutPinId {
                node: src_2d,
                output: 0,
            },
            InPinId {
                node: fft_1d,
                input: 0,
            },
            &mut status,
        ));
        assert!(status.contains("pin kinds differ"));
        assert_eq!(snarl.wires().count(), 0);

        // Out-of-range pin index rejected.
        assert!(!connect_pins(
            &mut snarl,
            OutPinId {
                node: src_1d,
                output: 99,
            },
            InPinId {
                node: fft_1d,
                input: 0,
            },
            &mut status,
        ));
        assert_eq!(status, "Error: Source pin is no longer available");

        assert!(!connect_pins(
            &mut snarl,
            OutPinId {
                node: src_1d,
                output: 0,
            },
            InPinId {
                node: fft_1d,
                input: 99,
            },
            &mut status,
        ));
        assert_eq!(status, "Error: Target pin is no longer available");
    }

    #[test]
    fn connect_pins_replaces_existing_input_wire_and_edit_helpers_mark_dirty() {
        let mut snarl = Snarl::new();
        let src_a = snarl.insert_node(egui::pos2(0.0, 0.0), NmrNode::default_synthetic_ethanol());
        let src_b = snarl.insert_node(egui::pos2(0.0, 180.0), NmrNode::default_synthetic_ethanol());
        let fft = snarl.insert_node(
            egui::pos2(300.0, 0.0),
            NmrNode::Fft1D {
                half_first_point: true,
            },
        );
        let plot = snarl.insert_node(
            egui::pos2(600.0, 0.0),
            NmrNode::SpectrumPlot1D {
                label: "Plot".into(),
                visible: true,
                show_real: true,
                show_imag: false,
                show_magnitude: false,
                show_baseline: false,
            },
        );

        let mut status = String::new();
        let fft_in = InPinId {
            node: fft,
            input: 0,
        };
        assert!(connect_pins(
            &mut snarl,
            OutPinId {
                node: src_a,
                output: 0,
            },
            fft_in,
            &mut status,
        ));
        assert_eq!(snarl.wires().count(), 1);

        // Connecting src_b into the same input replaces src_a's wire.
        assert!(connect_pins(
            &mut snarl,
            OutPinId {
                node: src_b,
                output: 0,
            },
            fft_in,
            &mut status,
        ));
        let wires: Vec<_> = snarl.wires().collect();
        assert_eq!(
            wires,
            vec![(
                OutPinId {
                    node: src_b,
                    output: 0,
                },
                fft_in
            )]
        );

        // Wire fft -> plot, then exercise disconnect, drop_input_wires, drop_output_wires, remove_node.
        assert!(connect_pins(
            &mut snarl,
            OutPinId {
                node: fft,
                output: 0,
            },
            InPinId {
                node: plot,
                input: 0,
            },
            &mut status,
        ));
        assert_eq!(snarl.wires().count(), 2);

        let mut dirty = false;
        disconnect_pins(
            &mut snarl,
            OutPinId {
                node: fft,
                output: 0,
            },
            InPinId {
                node: plot,
                input: 0,
            },
            &mut dirty,
        );
        assert!(dirty);
        assert_eq!(snarl.wires().count(), 1);

        dirty = false;
        drop_input_wires(&mut snarl, fft_in, &mut dirty);
        assert!(dirty);
        assert_eq!(snarl.wires().count(), 0);

        assert!(connect_pins(
            &mut snarl,
            OutPinId {
                node: src_a,
                output: 0,
            },
            fft_in,
            &mut status,
        ));
        dirty = false;
        drop_output_wires(
            &mut snarl,
            OutPinId {
                node: src_a,
                output: 0,
            },
            &mut dirty,
        );
        assert!(dirty);
        assert_eq!(snarl.wires().count(), 0);

        dirty = false;
        remove_node(&mut snarl, plot, &mut dirty);
        assert!(dirty);
        assert!(snarl.get_node(plot).is_none());
    }

    #[test]
    fn fit_transform_for_snarl_handles_empty_and_bounded_graphs() {
        let view = egui::Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(1000.0, 600.0));
        let empty = Snarl::<NmrNode>::new();
        assert!(fit_transform_for_snarl(&empty, view).is_none());

        let mut snarl = Snarl::new();
        snarl.insert_node(egui::pos2(0.0, 0.0), NmrNode::default_synthetic_ethanol());
        snarl.insert_node(
            egui::pos2(800.0, 200.0),
            NmrNode::Fft1D {
                half_first_point: true,
            },
        );
        let tr = fit_transform_for_snarl(&snarl, view).expect("non-empty graph should fit");
        assert!((0.2..=1.1).contains(&tr.scaling));
        // Graph center maps to view center.
        let graph_center = egui::pos2(530.0, 215.0);
        let mapped = tr.mul_pos(graph_center);
        assert!((mapped.x - view.center().x).abs() < 1e-3);
        assert!((mapped.y - view.center().y).abs() < 1e-3);
    }
}

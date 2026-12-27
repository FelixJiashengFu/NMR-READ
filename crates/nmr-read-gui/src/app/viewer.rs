use crate::a11y;
use crate::engine::EvalResults;
use crate::nodes::{NmrNode, NodeOutput, Plot2DMode, SyntheticPseudo2DKind, pin_info};
use egui::{Color32, Ui};
use egui_snarl::{
    InPin, InPinId, NodeId, OutPin, OutPinId, Snarl,
    ui::{SnarlPin, SnarlViewer},
};
use nmr_core::{DynamicsModel, JournalStyle, LineshapeKind, QuadratureMode};
use nmr_dsp::compare::NormMode;
use nmr_dsp::{
    ApodizationConfig, BaselineMethod, CadzowConfig, LpDirection, LpMethod, NusAlgorithm,
    SolventSuppressMethod, SyntheticPreset, ThresholdMode, WaveletConfig, WaveletFamily,
    WindowType,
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
        changed |= ui.checkbox(show_projections, "Projections").changed();
    }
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

fn show_lp_body(
    ui: &mut Ui,
    node_id: NodeId,
    method: &mut LpMethod,
    direction: &mut LpDirection,
    order: &mut usize,
    predict_points: &mut usize,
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
    changed
}

fn show_nus_body(
    ui: &mut Ui,
    algorithm: &mut NusAlgorithm,
    max_iter: &mut usize,
    threshold_factor: &mut f64,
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
        .add(egui::Slider::new(max_iter, 20..=600).text("Iters"))
        .changed();
    changed |= ui
        .add(egui::Slider::new(threshold_factor, 0.85..=0.995).text("Decay"))
        .changed();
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
        SolventSuppressMethod::TimeDomain { half_width, .. } => {
            changed |= ui
                .add(egui::Slider::new(half_width, 4..=64).text("HalfWin"))
                .changed();
        }
        SolventSuppressMethod::WhittakerGap {
            center_ppm,
            half_width_ppm,
            ..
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
        }
        SolventSuppressMethod::Hlsvd { rank, .. } => {
            changed |= ui
                .add(egui::Slider::new(rank, 4..=30).text("Rank"))
                .changed();
        }
    }
    changed
}

fn show_fft_2d_body(
    ui: &mut Ui,
    node_id: NodeId,
    transform_f1: &mut bool,
    quadrature_mode: &mut Option<QuadratureMode>,
    f2_p0_deg: &mut f64,
    f1_p0_deg: &mut f64,
) -> bool {
    let mut changed = ui.checkbox(transform_f1, "Transform F1").changed();
    let label = match quadrature_mode {
        None | Some(QuadratureMode::Undefined) => "Auto / Complex",
        Some(QuadratureMode::States) => "States",
        Some(QuadratureMode::StatesTppi) => "States-TPPI",
        Some(QuadratureMode::EchoAntiecho) => "Echo-Antiecho",
        Some(QuadratureMode::Tppi) => "TPPI",
        Some(QuadratureMode::Qseq) => "QSEQ",
        Some(QuadratureMode::Qf) => "QF",
        Some(QuadratureMode::Custom(_)) => "Custom",
    };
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
            ] {
                if ui.selectable_value(quadrature_mode, val, name).changed() {
                    changed = true;
                }
            }
        },
    );
    if quadrature_mode.is_some() {
        changed |= ui
            .add(egui::Slider::new(f2_p0_deg, -180.0..=180.0).text("F2 PH0"))
            .changed();
        changed |= ui
            .add(egui::Slider::new(f1_p0_deg, -180.0..=180.0).text("F1 PH0"))
            .changed();
    }
    changed
}

fn show_deconvolve_body(
    ui: &mut Ui,
    lineshape: &mut LineshapeKind,
    snr_threshold: &mut f64,
    detect_shoulders: &mut bool,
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
    changed |= ui.checkbox(detect_shoulders, "Shoulders").changed();
    if let Some(NodeOutput::Deconvolution(d)) = output {
        ui.small(format!("{} peaks | R²={:.4}", d.peaks.len(), d.r_squared));
    }
    changed
}

fn show_multiplet_body(
    ui: &mut Ui,
    max_j_hz: &mut f64,
    style: &mut JournalStyle,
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
    if let Some(NodeOutput::Multiplets(rep)) = output {
        ui.small(format!("{} multiplets", rep.multiplets.len()));
    }
    changed
}

fn show_dynamics_fit_body(
    ui: &mut Ui,
    node_id: NodeId,
    model: &mut DynamicsModel,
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
                    ..
                } => show_lp_body(ui, node_id, method, direction, order, predict_points),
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
                    max_iter,
                    threshold_factor,
                    ..
                } => show_nus_body(ui, algorithm, max_iter, threshold_factor),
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
                } => show_reference_1d_body(ui, observed, target, sf_mhz),
                NmrNode::AutoReference1D {
                    solvent,
                    search_window_ppm,
                } => {
                    let mut c =
                        a11y::labeled_text_edit_singleline(ui, solvent, "Reference solvent")
                            .changed();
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
                NmrNode::Fft2D {
                    transform_f1,
                    quadrature_mode,
                    f2_p0_deg,
                    f1_p0_deg,
                    ..
                } => show_fft_2d_body(
                    ui,
                    node_id,
                    transform_f1,
                    quadrature_mode,
                    f2_p0_deg,
                    f1_p0_deg,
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
                    ..
                } => show_deconvolve_body(
                    ui,
                    lineshape,
                    snr_threshold,
                    detect_shoulders,
                    self.eval.outputs.get(&node_id),
                ),
                NmrNode::MultipletAnalyze {
                    max_j_hz, style, ..
                } => show_multiplet_body(ui, max_j_hz, style, self.eval.outputs.get(&node_id)),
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
                NmrNode::DynamicsFit { model, .. } => {
                    show_dynamics_fit_body(ui, node_id, model, self.eval.outputs.get(&node_id))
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
                    view_mode,
                    contour_levels,
                    show_projections,
                    ..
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

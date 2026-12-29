//! Per-output internal-standard assay editor. The active method travels with
//! the integral settings. Results are cached for painting only.
use super::{Action, CYAN, GOLD, MINT};
use crate::a11y;
use egui::{Color32, DragValue, RichText, Ui};
use nmr_core::{QnmrMethod, QnmrResult, QnmrSignal, QnmrWindow, Signal1D, parse_solvent_id};
use nmr_dsp::{measure::Region, qnmr::evaluate_qnmr};
use nmr_io::{export_qnmr_csv, export_qnmr_json};

#[derive(Default)]
pub(super) struct QnmrPanel {
    cached: Option<(QnmrMethod, bool, Result<QnmrResult, String>)>,
}

impl QnmrPanel {
    pub fn invalidate(&mut self) {
        self.cached = None;
    }

    pub fn show(
        &mut self,
        ui: &mut Ui,
        sig: &Signal1D,
        regions: &[Region],
        local: &mut bool,
        method: &mut Option<QnmrMethod>,
    ) -> Option<Action> {
        let mut action = None;
        ui.horizontal_wrapped(|ui| {
            ui.heading("Internal standard");
            if a11y::action_button(ui, "Edit regions").clicked() {
                action = Some(Action::EditRegions);
            }
            if method.is_some() {
                ui.checkbox(local, "Local baseline").on_hover_text(
                    "Subtract the line between interpolated endpoints in each window. Shared with Integrals.");
                if ui.button("Disable qNMR").clicked() {
                    *method = None;
                    self.invalidate();
                }
            }
        });
        let Some(m) = method else {
            ui.label("Measure one analyte against a weighed standard using isolated, positive ¹H signals.");
            ui.label("Define the standard and analyte windows in Integrals, then enter the preparation and proton counts here.");
            ui.horizontal_wrapped(|ui| {
                if ui
                    .add_enabled(
                        regions.len() >= 2,
                        egui::Button::new("Set up on this spectrum"),
                    )
                    .clicked()
                {
                    *method = Some(start_method(sig, regions));
                }
                if ui
                    .button("Open synthetic 98% example")
                    .on_hover_text(
                        "Replace the graph with a reproducible demo. Save your workflow first.",
                    )
                    .clicked()
                {
                    action = Some(Action::QnmrDemo);
                }
            });
            if regions.len() < 2 {
                ui.colored_label(GOLD, "Add at least two integration windows first.");
            }
            return action;
        };
        if sig.meta.format == nmr_core::NmrFormat::Synthetic {
            ui.colored_label(GOLD, "Synthetic spectrum  ·  Demonstration only");
        }
        preparation(ui, m, regions);
        ui.collapsing("Noise, solvent and uncertainty assumptions", |ui| {
            assumptions(ui, m)
        });
        ui.separator();
        if self
            .cached
            .as_ref()
            .is_none_or(|(key, bl, _)| key != m || bl != local)
        {
            self.cached = Some((m.clone(), *local, evaluate_qnmr(sig, regions, *local, m)));
        }
        match &self.cached.as_ref()?.2 {
            Ok(result) => {
                if let Some(save) = show_result(ui, sig, result) {
                    action = Some(save);
                }
            }
            Err(message) => {
                a11y::error_label(ui, message);
            }
        }
        action
    }
}

fn start_method(sig: &Signal1D, regions: &[Region]) -> QnmrMethod {
    QnmrMethod {
        standard: QnmrSignal {
            region: regions[0].label.trim().into(),
            protons: 1.0,
        },
        standard_name: "Standard".into(),
        standard_mw_g_mol: 0.0,
        standard_mass_mg: 0.0,
        standard_purity_fraction: 0.0,
        standard_mass_rel: 0.002,
        standard_purity_rel: 0.001,
        analyte_name: "Analyte".into(),
        analyte_mw_g_mol: 0.0,
        sample_mass_mg: None,
        volume_ml: None,
        analyte_regions: vec![QnmrSignal {
            region: regions[1].label.trim().into(),
            protons: 1.0,
        }],
        solvent: sig.meta.solvent.as_deref().and_then(parse_solvent_id),
        noise_ppm: None,
        options: Default::default(),
    }
}

fn number(ui: &mut Ui, label: &str, v: &mut f64, prefix: &str, suffix: &str, speed: f64) {
    a11y::labeled_drag_value(
        ui,
        DragValue::new(v)
            .range(0.0..=1e9)
            .speed(speed)
            .prefix(prefix)
            .suffix(suffix)
            .max_decimals(6),
        label,
    );
}

fn percent(ui: &mut Ui, name: &str, v: &mut f64) {
    let mut pct = *v * 100.0;
    if a11y::labeled_drag_value(
        ui,
        DragValue::new(&mut pct)
            .range(0.0..=100.0)
            .speed(0.01)
            .prefix(format!("{name} "))
            .suffix("%")
            .max_decimals(5),
        name,
    )
    .changed()
    {
        *v = pct / 100.0;
    }
}

fn optional(ui: &mut Ui, label: &str, field: &mut Option<f64>, suffix: &str) {
    let mut enabled = field.is_some();
    if ui.checkbox(&mut enabled, label).changed() {
        *field = enabled.then_some(0.0);
    }
    if let Some(v) = field {
        number(ui, label, v, "", suffix, 0.01);
    }
}

fn preparation(ui: &mut Ui, m: &mut QnmrMethod, regions: &[Region]) {
    ui.horizontal_wrapped(|ui| {
        ui.colored_label(CYAN, RichText::new("Standard").strong());
        a11y::labeled_text_edit(
            ui,
            egui::TextEdit::singleline(&mut m.standard_name).desired_width(98.0),
            "Internal standard name",
        );
        let label = if m.standard.region.is_empty() {
            "Choose region".to_owned()
        } else {
            m.standard.region.clone()
        };
        a11y::labeled_combo_box(
            ui,
            "std_region",
            "Internal standard region",
            label,
            Some(105.0),
            |ui| {
                for r in regions {
                    let name = r.label.trim();
                    if ui
                        .selectable_value(&mut m.standard.region, name.into(), name)
                        .changed()
                    {
                        m.analyte_regions.retain(|s| s.region != name);
                    }
                }
            },
        );
        number(
            ui,
            "Standard molar mass",
            &mut m.standard_mw_g_mol,
            "",
            " g/mol",
            0.1,
        );
        number(
            ui,
            "Standard mass",
            &mut m.standard_mass_mg,
            "",
            " mg",
            0.01,
        );
        percent(ui, "Purity", &mut m.standard_purity_fraction);
        number(
            ui,
            "Standard proton count",
            &mut m.standard.protons,
            "",
            " H",
            0.1,
        );
    });
    ui.horizontal_wrapped(|ui| {
        ui.colored_label(MINT, RichText::new("Analyte").strong());
        a11y::labeled_text_edit(
            ui,
            egui::TextEdit::singleline(&mut m.analyte_name).desired_width(98.0),
            "Analyte name",
        );
        number(
            ui,
            "Analyte molar mass",
            &mut m.analyte_mw_g_mol,
            "",
            " g/mol",
            0.1,
        );
        optional(ui, "Sample mass", &mut m.sample_mass_mg, " mg");
        optional(ui, "Solution volume", &mut m.volume_ml, " mL");
    });
    ui.horizontal_wrapped(|ui| {
        ui.strong("Signals");
        for r in regions {
            let label = r.label.trim();
            if label == m.standard.region {
                continue;
            }
            let mut active = m.analyte_regions.iter().any(|s| s.region == label);
            if ui.checkbox(&mut active, label).changed() {
                if active {
                    m.analyte_regions.push(QnmrSignal {
                        region: label.into(),
                        protons: 1.0,
                    });
                } else {
                    m.analyte_regions.retain(|s| s.region != label);
                }
            }
            if let Some(signal) = m.analyte_regions.iter_mut().find(|s| s.region == label) {
                number(
                    ui,
                    &format!("Protons for {label}"),
                    &mut signal.protons,
                    "",
                    " H",
                    0.1,
                );
            }
        }
    });
    let stale: Vec<_> = m
        .analyte_regions
        .iter()
        .filter(|s| !regions.iter().any(|r| r.label.trim() == s.region))
        .map(|s| s.region.clone())
        .collect();
    for label in stale {
        if ui
            .button(format!("Remove missing region {label}"))
            .clicked()
        {
            m.analyte_regions.retain(|s| s.region != label);
        }
    }
}

fn assumptions(ui: &mut Ui, m: &mut QnmrMethod) {
    ui.label("Relative standard uncertainties (%) are editable assumptions. Use weighing records, the certificate and repeat measurements.");
    ui.horizontal_wrapped(|ui| {
        percent(ui, "Standard mass", &mut m.standard_mass_rel);
        percent(ui, "Standard purity", &mut m.standard_purity_rel);
        percent(ui, "Sample mass", &mut m.options.sample_mass_rel);
        percent(ui, "Volume", &mut m.options.volume_rel);
    });
    ui.horizontal_wrapped(|ui| {
        for (name, opt) in [
            ("Standard area", &mut m.options.standard_area_rel),
            ("Analyte areas", &mut m.options.analyte_area_rel),
        ] {
            let mut override_area = opt.is_some();
            if ui
                .checkbox(&mut override_area, format!("Set {name}"))
                .changed()
            {
                *opt = override_area.then_some(0.005);
            }
            if let Some(v) = opt {
                percent(ui, name, v);
            }
        }
        number(
            ui,
            "Advisory SNR threshold",
            &mut m.options.min_snr,
            "SNR warning < ",
            "",
            1.0,
        );
    });
    ui.horizontal_wrapped(|ui| {
        let mut use_noise = m.noise_ppm.is_some();
        if ui.checkbox(&mut use_noise, "Signal-free region").changed() {
            m.noise_ppm = use_noise.then_some([0.0, 0.0]);
        }
        if let Some(bounds) = &mut m.noise_ppm {
            for (i, bound) in bounds.iter_mut().enumerate() {
                a11y::labeled_drag_value(
                    ui,
                    DragValue::new(bound).speed(0.001).suffix(" ppm"),
                    format!("Noise bound {}", i + 1),
                );
            }
            ui.weak("At least 16 points");
        } else {
            ui.weak("Global first differences");
        }
        let mut library = m.solvent.is_some();
        if ui
            .checkbox(&mut library, "Check possible impurities")
            .changed()
        {
            m.solvent = library.then_some(nmr_core::SolventId::CdCl3);
        }
        if let Some(solvent) = &mut m.solvent {
            super::studio1d::solvent_combo(ui, "qnmr_solvent", solvent, false);
        }
    });
}

fn panel_frame() -> egui::Frame {
    egui::Frame::new()
        .inner_margin(10)
        .corner_radius(7)
        .fill(Color32::from_rgb(24, 36, 50))
        .stroke((1.0, Color32::from_rgb(48, 66, 83)))
}

fn show_result(ui: &mut Ui, sig: &Signal1D, result: &QnmrResult) -> Option<Action> {
    let audit = result.audit.as_ref()?;
    let budget = result.budget.as_ref()?;
    let mut download = None;
    let mut metrics = Vec::new();
    if let (Some(p), Some(u)) = (result.purity_percent, result.purity_uncertainty_percent) {
        metrics.push(("Purity · mass fraction", format!("{p:.2} ± {u:.2} %"), MINT));
    }
    if let (Some(c), Some(u)) = (result.concentration_mm, result.concentration_uncertainty_mm) {
        metrics.push(("Concentration", format!("{c:.2} ± {u:.2} mM"), CYAN));
    }
    metrics.push((
        "Molar ratio · analyte / standard",
        format!("{:.5}", result.molar_ratio),
        Color32::WHITE,
    ));
    let n = if ui.available_width() > 730.0 {
        metrics.len()
    } else {
        1
    };
    for chunk in metrics.chunks(n) {
        ui.columns(chunk.len(), |cols| {
            for (col, (label, value, color)) in cols.iter_mut().zip(chunk) {
                panel_frame().show(col, |ui| {
                    ui.set_min_width(ui.available_width());
                    ui.label(RichText::new(*label).color(Color32::from_rgb(186, 204, 220)));
                    ui.label(RichText::new(value).strong().size(20.0).color(*color));
                });
            }
        });
    }
    ui.horizontal_wrapped(|ui| {
        if a11y::action_button(ui, "Export qNMR JSON").clicked() {
            download = Some(match export_qnmr_json(result) {
                Ok(json) => Action::Export("qnmr.json".into(), json.into_bytes()),
                Err(e) => Action::Error(e.to_string()),
            });
        }
        if a11y::action_button(ui, "Region CSV").clicked() {
            download = Some(Action::Export(
                "qnmr.csv".into(),
                export_qnmr_csv(result).into_bytes(),
            ));
        }
        if let Some(rsd) = budget.region_rsd_percent {
            ui.label(format!("Regional RSD {rsd:.3}%"));
        }
        ui.weak("± estimated 1σ   ·   Save Workflow to reuse settings");
    });
    for warning in &result.warnings {
        ui.colored_label(GOLD, &warning.message);
    }
    let cols = (ui.available_width() / 300.0).floor().clamp(1.0, 3.0) as usize;
    for (row, chunk) in audit.windows.chunks(cols).enumerate() {
        ui.columns(chunk.len(), |panels| {
            for (offset, (panel, window)) in panels.iter_mut().zip(chunk.iter()).enumerate() {
                let standard = row == 0 && offset == 0;
                panel_frame().show(panel, |ui| {
                    region_card(ui, sig, window, standard, audit.local_baseline)
                });
            }
        });
    }
    ui.horizontal_wrapped(|ui| {
        for (key, u) in [
            ("Standard area", budget.standard_area_rel),
            ("Propagated areas", budget.propagated_area_rel),
            ("Analyte mean", budget.analyte_mean_rel),
        ] {
            ui.monospace(format!("{key} {:.3}%", u * 100.0));
        }
        if let Some(u) = budget.region_sem_rel {
            ui.monospace(format!("Regional SEM {:.3}%", u * 100.0));
        }
    });
    ui.weak("Boundary sensitivity is the largest area change when moving both limits one bin inward or outward. Check overlap, phase, baseline and relaxation before interpreting a result.");
    if audit.method.options.standard_area_rel.is_none()
        || audit.method.options.analyte_area_rel.is_none()
    {
        ui.weak("Area uncertainty uses a peak SNR estimate unless overridden. It does not establish method precision.");
    }
    download
}

fn region_card(ui: &mut Ui, sig: &Signal1D, w: &QnmrWindow, standard: bool, local: bool) {
    let color = if standard { CYAN } else { MINT };
    let role = if standard { "Standard" } else { "Analyte" };
    ui.horizontal_wrapped(|ui| {
        ui.colored_label(
            color,
            RichText::new(format!("{}   ·   {role}", w.label)).strong(),
        );
        ui.label(format!("{} H", w.proton_count));
        if let Some(r) = w.molar_ratio {
            ui.monospace(format!("Ratio {r:.5}"));
        }
    });
    let (rect, response) = ui.allocate_exact_size(
        egui::vec2(ui.available_width(), 124.0),
        egui::Sense::hover(),
    );
    if ui.is_rect_visible(rect) {
        draw_trace(ui, rect, sig, w, local, color);
        if let Some(pos) = response.hover_pos() {
            let bounds = rect.shrink(4.0);
            let t = ((pos.x - bounds.left()) / bounds.width().max(1.0)).clamp(0.0, 1.0);
            let ppm = w.ppm_high - f64::from(t) * (w.ppm_high - w.ppm_low);
            ui.painter_at(rect)
                .vline(pos.x, bounds.y_range(), (1.0, GOLD));
            response.on_hover_text(format!("{ppm:.5} ppm"));
        }
    }
    ui.horizontal_wrapped(|ui| {
        ui.monospace(format!("{:.4} – {:.4} ppm", w.ppm_high, w.ppm_low));
        ui.label(
            w.snr
                .map_or_else(|| "SNR —".into(), |s| format!("SNR {s:.0}")),
        );
    });
    ui.monospace(format!(
        "Area {:.5}   ·   u {:.3}%",
        w.integral,
        100.0 * w.area_rel_uncertainty
    ));
    if let Some(p) = w.purity_percent {
        ui.label(format!("Regional purity {p:.3}%"));
    } else if standard {
        ui.label("Reference for all selected signals");
    }
    ui.label(w.limit_sensitivity_percent.map_or_else(
        || "Boundary check unavailable".into(),
        |s| format!("Boundary sensitivity {s:.3}%"),
    ));
}

fn draw_trace(
    ui: &Ui,
    rect: egui::Rect,
    sig: &Signal1D,
    w: &QnmrWindow,
    local: bool,
    color: Color32,
) {
    let n = sig.len();
    let ax = &sig.meta.axis;
    let step = ax.bin_width_ppm(n);
    let at = |ppm: f64| ((ax.index_to_ppm(0, n) - ppm) / step).clamp(0.0, (n - 1) as f64);
    let (a, b) = (at(w.ppm_high), at(w.ppm_low));
    if b <= a {
        return;
    }
    let interp = |x: f64| {
        let i = x as usize;
        sig.data[i].re + x.fract() * (sig.data[(i + 1).min(n - 1)].re - sig.data[i].re)
    };
    let (start, end) = (interp(a), interp(b));
    let amplitude = |i: usize| {
        let t = (i as f64 - a) / (b - a);
        sig.data[i].re
            - if local {
                start + t * (end - start)
            } else {
                0.0
            }
    };
    let range = a.ceil() as usize..=b.floor() as usize;
    let (lo, hi) = range
        .clone()
        .map(amplitude)
        .fold((0.0_f64, 0.0_f64), |(min, max), v| (min.min(v), max.max(v)));
    if hi <= lo {
        return;
    }
    let r = rect.shrink(4.0);
    let y = |v: f64| r.bottom() - ((v - lo) / (hi - lo)) as f32 * r.height();
    let point = |i: usize| {
        egui::pos2(
            r.left() + ((i as f64 - a) / (b - a)) as f32 * r.width(),
            y(amplitude(i)),
        )
    };
    let painter = ui.painter_at(rect);
    painter.line_segment(
        [egui::pos2(r.left(), y(0.0)), egui::pos2(r.right(), y(0.0))],
        (1.0, Color32::from_rgb(83, 105, 126)),
    );
    // Preserve both extrema in screen order, including narrow off-grid peaks.
    let mut trace = Vec::new();
    let stride = range
        .clone()
        .count()
        .div_ceil(r.width().max(1.0) as usize)
        .max(1);
    for i in range.clone().step_by(stride) {
        let (mut low, mut high) = (i, i);
        for j in i + 1..(i + stride).min(*range.end() + 1) {
            if amplitude(j) < amplitude(low) {
                low = j;
            }
            if amplitude(j) > amplitude(high) {
                high = j;
            }
        }
        trace.push(point(low.min(high)));
        if low != high {
            trace.push(point(low.max(high)));
        }
    }
    let mut fill = egui::Mesh::default();
    for (i, pt) in trace.iter().enumerate() {
        let index = (2 * i) as u32;
        fill.colored_vertex(*pt, color.gamma_multiply(0.32));
        fill.colored_vertex(egui::pos2(pt.x, y(0.0)), color.gamma_multiply(0.06));
        if index >= 2 {
            fill.add_triangle(index - 2, index - 1, index);
            fill.add_triangle(index - 1, index, index + 1);
        }
    }
    painter.add(egui::Shape::mesh(fill));
    painter.add(egui::Shape::line(trace, (1.6, color)));
}

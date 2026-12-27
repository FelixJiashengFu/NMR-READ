//! Quantitative NMR (qNMR) purity & molar concentration calculator drawer
//! embedded directly inside `1D Studio > Integrals & qNMR`.

use super::{Action, GOLD, MINT};
use crate::a11y;
use egui::{Color32, DragValue, Ui};
use nmr_core::{
    OverlapWarning, QnmrAnalyte, QnmrResult, QnmrStandard, Signal1D, estimate_noise_sigma,
};
use nmr_dsp::measure::Measurement;
use nmr_dsp::qnmr::compute_qnmr;
use nmr_io::export_qnmr_json;
use std::collections::BTreeMap;

/// Interactive qNMR purity and concentration calculator state.
pub(super) struct QnmrDrawerState {
    pub open: bool,
    pub std_region_idx: usize,
    pub std_name: String,
    pub std_mw: f64,
    pub std_mass_mg: f64,
    pub std_purity_pct: f64,
    pub std_protons: f64,
    pub analyte_name: String,
    pub analyte_mw: f64,
    pub analyte_mass_mg: f64,
    pub use_volume: bool,
    pub volume_ml: f64,
    pub selected_analytes: BTreeMap<usize, bool>,
    pub analyte_protons: BTreeMap<usize, f64>,
    pub last_result: Option<QnmrResult>,
}

impl Default for QnmrDrawerState {
    fn default() -> Self {
        Self {
            open: false,
            std_region_idx: 0,
            std_name: "Maleic acid".into(),
            std_mw: 116.07,
            std_mass_mg: 5.0,
            std_purity_pct: 99.9,
            std_protons: 2.0,
            analyte_name: "Analyte".into(),
            analyte_mw: 180.16,
            analyte_mass_mg: 10.0,
            use_volume: false,
            volume_ml: 0.6,
            selected_analytes: BTreeMap::new(),
            analyte_protons: BTreeMap::new(),
            last_result: None,
        }
    }
}

impl QnmrDrawerState {
    /// Render the collapsible qNMR Purity & Concentration panel linked to active `measurements`.
    pub fn show(
        &mut self,
        ui: &mut Ui,
        sig: &Signal1D,
        measurements: &[Measurement],
        overlaps: &[OverlapWarning],
    ) -> Option<Action> {
        let mut download = None;
        if measurements.len() < 2 {
            return None;
        }
        if self.std_region_idx >= measurements.len() {
            self.std_region_idx = 0;
        }
        egui::CollapsingHeader::new("qNMR Quantitative Purity & Concentration Calculator")
            .default_open(self.open)
            .show(ui, |ui| {
                self.open = true;
                self.show_inputs(ui, measurements);
                ui.separator();
                download = self.show_calculation(ui, sig, measurements, overlaps);
            });
        download
    }

    fn show_inputs(&mut self, ui: &mut Ui, measurements: &[Measurement]) {
        ui.horizontal_wrapped(|ui| {
            ui.strong("Internal Standard:");
            let std_label = measurements
                .get(self.std_region_idx)
                .map_or("Select...", |m| m.label.as_str());
            a11y::labeled_combo_box(
                ui,
                "qnmr_std_region",
                "qNMR internal standard region",
                std_label,
                Some(110.0),
                |ui| {
                    for (idx, m) in measurements.iter().enumerate() {
                        ui.selectable_value(&mut self.std_region_idx, idx, &m.label);
                    }
                },
            );
            a11y::labeled_text_edit(
                ui,
                egui::TextEdit::singleline(&mut self.std_name).desired_width(105.0),
                "Internal standard name",
            );
            ui.add(
                DragValue::new(&mut self.std_mw)
                    .range(1.0..=1e5)
                    .speed(0.5)
                    .prefix("MW ")
                    .suffix(" g/mol"),
            );
            ui.add(
                DragValue::new(&mut self.std_mass_mg)
                    .range(0.001..=1e5)
                    .speed(0.05)
                    .prefix("m ")
                    .suffix(" mg"),
            );
            ui.add(
                DragValue::new(&mut self.std_purity_pct)
                    .range(0.1..=100.0)
                    .speed(0.05)
                    .prefix("P ")
                    .suffix(" %"),
            );
            ui.add(
                DragValue::new(&mut self.std_protons)
                    .range(0.1..=200.0)
                    .speed(0.1)
                    .prefix("N_H "),
            );
        });
        ui.horizontal_wrapped(|ui| {
            ui.strong("Analyte:");
            a11y::labeled_text_edit(
                ui,
                egui::TextEdit::singleline(&mut self.analyte_name).desired_width(105.0),
                "Analyte name",
            );
            ui.add(
                DragValue::new(&mut self.analyte_mw)
                    .range(1.0..=1e5)
                    .speed(0.5)
                    .prefix("MW ")
                    .suffix(" g/mol"),
            );
            ui.add(
                DragValue::new(&mut self.analyte_mass_mg)
                    .range(0.001..=1e5)
                    .speed(0.05)
                    .prefix("m ")
                    .suffix(" mg"),
            );
            ui.checkbox(&mut self.use_volume, "Volume:");
            if self.use_volume {
                ui.add(
                    DragValue::new(&mut self.volume_ml)
                        .range(0.01..=100.0)
                        .speed(0.01)
                        .suffix(" mL"),
                );
            }
        });
        ui.horizontal_wrapped(|ui| {
            ui.weak("Analyte regions:");
            for (idx, m) in measurements.iter().enumerate() {
                if idx == self.std_region_idx {
                    continue;
                }
                let default_checked = idx == usize::from(self.std_region_idx == 0);
                let checked = self.selected_analytes.entry(idx).or_insert(default_checked);
                ui.checkbox(checked, &m.label);
                if *checked {
                    let nh = self.analyte_protons.entry(idx).or_insert(1.0);
                    ui.add(
                        DragValue::new(nh)
                            .range(0.1..=200.0)
                            .speed(0.1)
                            .prefix("N="),
                    );
                }
            }
        });
    }

    fn show_calculation(
        &mut self,
        ui: &mut Ui,
        sig: &Signal1D,
        measurements: &[Measurement],
        overlaps: &[OverlapWarning],
    ) -> Option<Action> {
        let mut download = None;
        let result = self.evaluate(sig, measurements, overlaps);
        match result {
            Ok(res) => {
                self.last_result = Some(res.clone());
                ui.horizontal_wrapped(|ui| {
                    if let (Some(p), Some(u)) = (res.purity_percent, res.purity_uncertainty_percent)
                    {
                        ui.colored_label(
                            MINT,
                            egui::RichText::new(format!("Purity: {p:.2} ± {u:.2} %"))
                                .strong()
                                .size(15.0),
                        );
                    }
                    if let (Some(c), Some(uc)) =
                        (res.concentration_mm, res.concentration_uncertainty_mm)
                    {
                        ui.separator();
                        ui.colored_label(
                            Color32::from_rgb(91, 203, 247),
                            egui::RichText::new(format!("Conc: {c:.2} ± {uc:.2} mM")).strong(),
                        );
                    }
                    ui.separator();
                    ui.monospace(format!("Molar ratio: {:.4}", res.molar_ratio));
                    if res.per_region_purity_percent.len() > 1 {
                        let list = res
                            .per_region_purity_percent
                            .iter()
                            .map(|v| format!("{v:.2}%"))
                            .collect::<Vec<_>>()
                            .join(", ");
                        ui.weak(format!("Per region: [{list}]"));
                    }
                    if a11y::action_button(ui, "Export qNMR JSON").clicked()
                        && let Ok(json) = export_qnmr_json(&res)
                    {
                        download = Some(Action::Export("qnmr.json".into(), json.into_bytes()));
                    }
                });
                for warn in &res.warnings {
                    ui.colored_label(GOLD, format!("⚠ [{}] {}", warn.code, warn.message));
                }
            }
            Err(err) => {
                self.last_result = None;
                a11y::error_label(ui, &err);
            }
        }
        download
    }

    /// Evaluate qNMR purity and concentration against the current region measurements.
    pub fn evaluate(
        &self,
        sig: &Signal1D,
        measurements: &[Measurement],
        overlaps: &[OverlapWarning],
    ) -> Result<QnmrResult, String> {
        let std_row = measurements
            .get(self.std_region_idx)
            .ok_or("Select a valid internal standard region.")?;
        let noise = estimate_noise_sigma(&sig.real());
        let std = QnmrStandard {
            name: self.std_name.clone(),
            mw_g_mol: self.std_mw,
            mass_mg: self.std_mass_mg,
            purity_fraction: (self.std_purity_pct / 100.0).clamp(1e-6, 1.0),
            proton_count: self.std_protons,
            integral: std_row.area,
            snr: estimate_region_snr(sig, std_row.from_ppm, std_row.to_ppm, noise),
            mass_rel_uncertainty: 0.002,
            purity_rel_uncertainty: 0.001,
        };
        let mut analytes = Vec::new();
        for (idx, row) in measurements.iter().enumerate() {
            if idx == self.std_region_idx {
                continue;
            }
            let enabled = self
                .selected_analytes
                .get(&idx)
                .copied()
                .unwrap_or(idx == usize::from(self.std_region_idx == 0));
            if !enabled {
                continue;
            }
            let protons = self.analyte_protons.get(&idx).copied().unwrap_or(1.0);
            analytes.push(QnmrAnalyte {
                name: format!("{} ({})", self.analyte_name, row.label),
                mw_g_mol: self.analyte_mw,
                mass_mg: Some(self.analyte_mass_mg),
                volume_ml: self.use_volume.then_some(self.volume_ml),
                proton_count: protons,
                integral: row.area,
                ppm_high: Some(row.from_ppm),
                ppm_low: Some(row.to_ppm),
                snr: estimate_region_snr(sig, row.from_ppm, row.to_ppm, noise),
            });
        }
        compute_qnmr(&std, &analytes, overlaps)
    }
}

/// Estimate peak SNR inside `[from_ppm, to_ppm]` relative to global noise `sigma`.
fn estimate_region_snr(sig: &Signal1D, from_ppm: f64, to_ppm: f64, sigma: f64) -> Option<f64> {
    if !sigma.is_finite() || sigma <= 1e-15 || sig.len() < 2 {
        return None;
    }
    let ax = &sig.meta.axis;
    let n = sig.len();
    let step = ax.bin_width_ppm(n);
    if !step.is_finite() || step <= 0.0 {
        return None;
    }
    let first = ax.index_to_ppm(0, n);
    let hi = from_ppm.max(to_ppm);
    let lo = from_ppm.min(to_ppm);
    let start = (((first - hi) / step).floor().max(0.0) as usize).min(n);
    let stop = ((((first - lo) / step).ceil().max(0.0) as usize) + 1).min(n);
    let max_re = sig.data[start..stop]
        .iter()
        .map(|c| c.re)
        .fold(0.0_f64, f64::max);
    (max_re > 0.0).then_some(max_re / sigma)
}

#[cfg(test)]
mod tests {
    use super::*;
    use nmr_dsp::measure::{MeasureOptions, Region, quantify};
    use nmr_dsp::{SyntheticPreset, fft_1d, generate_synthetic_fid};

    #[test]
    fn qnmr_drawer_computes_purity_from_ethanol_integrals() {
        let fid = generate_synthetic_fid(SyntheticPreset::Ethanol, 8192, 500.0, 10.0, 4.5, 0.0, 42);
        let spec = fft_1d(&fid, true);
        let regions = vec![
            Region {
                label: "CH3".into(),
                from_ppm: 1.25,
                to_ppm: 1.11,
            },
            Region {
                label: "CH2".into(),
                from_ppm: 3.73,
                to_ppm: 3.57,
            },
        ];
        let rows = quantify(&spec, &regions, &MeasureOptions::default()).unwrap();
        let mut state = QnmrDrawerState {
            std_region_idx: 0,
            std_mw: 100.0,
            std_mass_mg: 10.0,
            std_purity_pct: 100.0,
            std_protons: 3.0,
            analyte_mw: 100.0,
            analyte_mass_mg: 10.0,
            ..Default::default()
        };
        state.selected_analytes.insert(1, true);
        state.analyte_protons.insert(1, 2.0);

        let res = state.evaluate(&spec, &rows, &[]).unwrap();
        let purity = res.purity_percent.expect("purity computed");
        assert!(
            (purity - 100.0).abs() < 3.0,
            "CH3(3H) vs CH2(2H) equimolar ratio should yield ~100% purity, got {purity}"
        );
    }
}

use egui::Ui;
use nmr_core::{AcquisitionParams, AxisMeta, Signal1D, Signal2D};
use std::collections::BTreeMap;

/// Snapshot of a dataset's acquisition metadata for inspection in Studio.
#[derive(Debug, Clone)]
pub struct MetadataTarget {
    pub label: String,
    pub dims: String,
    pub domains: String,
    pub meta: AcquisitionParams,
}

impl MetadataTarget {
    pub fn from_1d(label: impl Into<String>, sig: &Signal1D) -> Self {
        Self {
            label: label.into(),
            dims: format!("1D ({} points)", sig.len()),
            domains: format!("{:?}", sig.domain),
            meta: sig.meta.clone(),
        }
    }

    pub fn from_2d(label: impl Into<String>, sig: &Signal2D) -> Self {
        Self {
            label: label.into(),
            dims: format!("2D ({} rows F1 × {} cols F2)", sig.rows, sig.cols),
            domains: format!("F2: {:?}, F1: {:?}", sig.f2_domain, sig.f1_domain),
            meta: sig.meta.clone(),
        }
    }
}

/// Common acquisition highlights extracted across vendor parameter conventions.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct VendorSummary {
    pub pulse_program: Option<String>,
    pub solvent: Option<String>,
    pub temperature: Option<String>,
}

impl VendorSummary {
    pub fn is_empty(&self) -> bool {
        self.pulse_program.is_none() && self.solvent.is_none() && self.temperature.is_none()
    }
}

fn clean_vendor_value(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    let unwrapped = trimmed
        .strip_prefix('<')
        .and_then(|s| s.strip_suffix('>'))
        .or_else(|| trimmed.strip_prefix('"').and_then(|s| s.strip_suffix('"')))
        .or_else(|| {
            trimmed
                .strip_prefix('\'')
                .and_then(|s| s.strip_suffix('\''))
        })
        .unwrap_or(trimmed)
        .trim();
    (!unwrapped.is_empty()).then(|| unwrapped.to_owned())
}

fn find_vendor_value(params: &BTreeMap<String, String>, candidates: &[&str]) -> Option<String> {
    for &key in candidates {
        if let Some(value) = params
            .get(key)
            .or_else(|| {
                params
                    .iter()
                    .find(|(k, _)| k.eq_ignore_ascii_case(key))
                    .map(|(_, v)| v)
            })
            .and_then(|v| clean_vendor_value(v))
        {
            return Some(value);
        }
    }
    None
}

/// Extract pulse program, solvent, and temperature from raw vendor parameters.
pub fn extract_vendor_summary(params: &BTreeMap<String, String>) -> VendorSummary {
    VendorSummary {
        pulse_program: find_vendor_value(
            params,
            &[
                "PULPROG",
                "seqfil",
                "experiment",
                "Protocol",
                ".PULSE SEQUENCE",
                "$PULPROG",
                "pulse_program",
            ],
        ),
        solvent: find_vendor_value(
            params,
            &["SOLVENT", "solvent", "Solvent", ".SOLVENT NAME", "$SOLVENT"],
        ),
        temperature: find_vendor_value(
            params,
            &[
                "TE",
                "temp",
                "temp_set",
                "temp_get",
                "Temperature",
                "Temp",
                ".TEMPERATURE",
                "$TE",
            ],
        ),
    }
}

/// Filter vendor parameter entries by case-insensitive substring match on key or value.
pub fn filter_vendor_params<'a>(
    params: &'a BTreeMap<String, String>,
    query: &str,
) -> Vec<(&'a str, &'a str)> {
    let needle = query.trim().to_lowercase();
    if needle.is_empty() {
        return params
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_str()))
            .collect();
    }
    params
        .iter()
        .filter(|(k, v)| k.to_lowercase().contains(&needle) || v.to_lowercase().contains(&needle))
        .map(|(k, v)| (k.as_str(), v.as_str()))
        .collect()
}

/// Transient Studio window state for inspecting dataset acquisition and vendor metadata.
#[derive(Default)]
pub struct MetadataInspector {
    pub open: bool,
    pub target: Option<MetadataTarget>,
    pub filter: String,
}

impl MetadataInspector {
    pub fn open_target(&mut self, target: MetadataTarget) {
        self.target = Some(target);
        self.open = true;
    }

    pub fn show(&mut self, ctx: &egui::Context) {
        if !self.open {
            return;
        }
        let Some(target) = self.target.as_ref() else {
            self.open = false;
            return;
        };

        let mut open = self.open;
        let window_title = format!("Metadata Inspector — {}", target.label);
        egui::Window::new(window_title)
            .id(egui::Id::new("metadata_inspector_window"))
            .open(&mut open)
            .default_width(540.0)
            .default_height(520.0)
            .resizable(true)
            .show(ctx, |ui| {
                show_overview(ui, target);
                ui.add_space(6.0);
                show_axes(ui, &target.meta);
                ui.add_space(6.0);
                show_vendor_params(ui, &target.meta.vendor_params, &mut self.filter);
            });
        self.open = open;
    }
}

fn show_overview(ui: &mut Ui, target: &MetadataTarget) {
    let meta = &target.meta;
    ui.strong("Dataset Overview");
    egui::Grid::new("metadata_overview_grid")
        .num_columns(2)
        .striped(true)
        .spacing([14.0, 4.0])
        .show(ui, |ui| {
            ui.weak("Title");
            ui.label(&meta.title);
            ui.end_row();

            ui.weak("Format");
            ui.label(format!("{:?}", meta.format));
            ui.end_row();

            ui.weak("Dimensions");
            ui.label(&target.dims);
            ui.end_row();

            ui.weak("Domains");
            ui.label(&target.domains);
            ui.end_row();

            ui.weak("Scans (NS)");
            ui.label(meta.num_scans.to_string());
            ui.end_row();

            ui.weak("Group Delay");
            match meta.group_delay {
                Some(d) => ui.label(format!("{d:.4} pts")),
                None => ui.weak("None"),
            };
            ui.end_row();
        });

    let summary = extract_vendor_summary(&meta.vendor_params);
    if !summary.is_empty() {
        ui.add_space(6.0);
        ui.strong("Acquisition Highlights");
        egui::Grid::new("metadata_highlights_grid")
            .num_columns(2)
            .striped(true)
            .spacing([14.0, 4.0])
            .show(ui, |ui| {
                if let Some(pulse) = &summary.pulse_program {
                    ui.weak("Pulse Program");
                    ui.monospace(pulse);
                    ui.end_row();
                }
                if let Some(solvent) = &summary.solvent {
                    ui.weak("Solvent");
                    ui.label(solvent);
                    ui.end_row();
                }
                if let Some(temp) = &summary.temperature {
                    ui.weak("Temperature");
                    ui.label(temp);
                    ui.end_row();
                }
            });
    }
}

fn show_axes(ui: &mut Ui, meta: &AcquisitionParams) {
    ui.separator();
    ui.strong("Spectral Axes");
    show_axis_grid(ui, "F2 (Direct)", &meta.axis);
    if let Some(indirect) = &meta.indirect_axis {
        ui.add_space(4.0);
        show_axis_grid(ui, "F1 (Indirect)", indirect);
    }
}

fn show_axis_grid(ui: &mut Ui, label: &str, axis: &AxisMeta) {
    ui.label(egui::RichText::new(label).strong());
    egui::Grid::new(("metadata_axis_grid", label))
        .num_columns(2)
        .striped(true)
        .spacing([14.0, 4.0])
        .show(ui, |ui| {
            ui.weak("Nucleus");
            ui.label(&axis.nucleus);
            ui.end_row();

            ui.weak("Observing Freq");
            ui.label(format!("{:.4} MHz", axis.spectrometer_freq_mhz));
            ui.end_row();

            ui.weak("Spectral Width");
            ui.label(format!(
                "{:.2} Hz ({:.3} ppm)",
                axis.spectral_width_hz,
                axis.sw_ppm()
            ));
            ui.end_row();

            ui.weak("Carrier");
            ui.label(format!("{:.3} ppm", axis.carrier_ppm));
            ui.end_row();

            ui.weak("Offset");
            match axis.offset_ppm {
                Some(offset) => ui.label(format!("{offset:.3} ppm")),
                None => ui.weak("Carrier-centered"),
            };
            ui.end_row();

            ui.weak("Dwell Time");
            ui.label(format!("{:.3} µs", axis.dwell_time_s() * 1e6));
            ui.end_row();
        });
}

fn show_vendor_params(ui: &mut Ui, params: &BTreeMap<String, String>, filter: &mut String) {
    ui.separator();
    ui.strong(format!("Vendor Parameters ({})", params.len()));
    if params.is_empty() {
        ui.weak("No vendor parameters recorded for this dataset.");
        return;
    }

    ui.horizontal(|ui| {
        ui.label("Filter:");
        ui.add(
            egui::TextEdit::singleline(filter)
                .desired_width(240.0)
                .hint_text("Search key or value..."),
        );
        if !filter.is_empty() && ui.small_button("Clear").clicked() {
            filter.clear();
        }
    });

    let matches = filter_vendor_params(params, filter);
    if !filter.trim().is_empty() {
        ui.weak(format!(
            "Showing {} of {} keys",
            matches.len(),
            params.len()
        ));
    }

    if matches.is_empty() {
        ui.weak("No vendor parameters match the current filter.");
        return;
    }

    egui::ScrollArea::vertical()
        .id_salt("vendor_params_scroll")
        .max_height(240.0)
        .auto_shrink([false, false])
        .show(ui, |ui| {
            egui::Grid::new("vendor_params_grid")
                .num_columns(2)
                .striped(true)
                .spacing([14.0, 4.0])
                .show(ui, |ui| {
                    ui.strong("Key");
                    ui.strong("Value");
                    ui.end_row();
                    for (k, v) in matches {
                        ui.monospace(k);
                        ui.add(egui::Label::new(v).wrap());
                        ui.end_row();
                    }
                });
        });
}

#[cfg(test)]
mod tests {
    use super::*;
    use nmr_core::{Domain, NmrFormat};
    use num_complex::Complex64;

    #[test]
    fn vendor_summary_extracts_bruker_varian_and_jcamp_keys() {
        let mut bruker = BTreeMap::new();
        bruker.insert("PULPROG".into(), "<zg30>".into());
        bruker.insert("SOLVENT".into(), "<CDCl3>".into());
        bruker.insert("TE".into(), "298.15".into());
        let summary = extract_vendor_summary(&bruker);
        assert_eq!(summary.pulse_program.as_deref(), Some("zg30"));
        assert_eq!(summary.solvent.as_deref(), Some("CDCl3"));
        assert_eq!(summary.temperature.as_deref(), Some("298.15"));
        assert!(!summary.is_empty());

        let mut varian = BTreeMap::new();
        varian.insert("seqfil".into(), "\"s2pul\"".into());
        varian.insert("solvent".into(), "'d2o'".into());
        varian.insert("temp".into(), "25.0".into());
        let summary = extract_vendor_summary(&varian);
        assert_eq!(summary.pulse_program.as_deref(), Some("s2pul"));
        assert_eq!(summary.solvent.as_deref(), Some("d2o"));
        assert_eq!(summary.temperature.as_deref(), Some("25.0"));

        let mut jcamp = BTreeMap::new();
        jcamp.insert(".PULSE SEQUENCE".into(), "noesyphpr".into());
        jcamp.insert(".SOLVENT NAME".into(), "DMSO-d6".into());
        jcamp.insert(".TEMPERATURE".into(), "300 K".into());
        let summary = extract_vendor_summary(&jcamp);
        assert_eq!(summary.pulse_program.as_deref(), Some("noesyphpr"));
        assert_eq!(summary.solvent.as_deref(), Some("DMSO-d6"));
        assert_eq!(summary.temperature.as_deref(), Some("300 K"));
    }

    #[test]
    fn filter_vendor_params_matches_keys_and_values_case_insensitively() {
        let mut params = BTreeMap::new();
        params.insert("PULPROG".into(), "<zg30>".into());
        params.insert("SOLVENT".into(), "<CDCl3>".into());
        params.insert("SFO1".into(), "500.1300".into());
        params.insert("procs.SI".into(), "32768".into());

        assert_eq!(filter_vendor_params(&params, "").len(), 4);
        assert_eq!(filter_vendor_params(&params, "   ").len(), 4);

        let by_key = filter_vendor_params(&params, "sfo");
        assert_eq!(by_key, vec![("SFO1", "500.1300")]);

        let by_val = filter_vendor_params(&params, "cdcl");
        assert_eq!(by_val, vec![("SOLVENT", "<CDCl3>")]);

        let by_prefix = filter_vendor_params(&params, "PROCS.");
        assert_eq!(by_prefix, vec![("procs.SI", "32768")]);

        assert!(filter_vendor_params(&params, "nonexistent").is_empty());
    }

    #[test]
    fn empty_vendor_params_handled_cleanly() {
        let empty = BTreeMap::new();
        assert!(extract_vendor_summary(&empty).is_empty());
        assert!(filter_vendor_params(&empty, "").is_empty());
        assert!(filter_vendor_params(&empty, "zg30").is_empty());
    }

    #[test]
    fn metadata_inspector_opens_1d_and_2d_targets() {
        let mut meta = AcquisitionParams {
            title: "ethanol".into(),
            format: NmrFormat::Bruker,
            num_scans: 16,
            group_delay: Some(67.98),
            ..Default::default()
        };
        meta.indirect_axis = Some(AxisMeta {
            nucleus: "13C".into(),
            spectrometer_freq_mhz: 125.76,
            spectral_width_hz: 20000.0,
            offset_ppm: Some(180.0),
            carrier_ppm: 100.0,
        });

        let sig1 = Signal1D::new(
            vec![Complex64::new(1.0, 0.0); 8],
            Domain::Frequency,
            meta.clone(),
        );
        let sig2 = Signal2D::new(
            3,
            4,
            vec![Complex64::new(0.0, 0.0); 12],
            Domain::Frequency,
            Domain::Frequency,
            meta,
        );

        let mut inspector = MetadataInspector::default();
        assert!(!inspector.open);
        inspector.open_target(MetadataTarget::from_1d("1d_key", &sig1));
        assert!(inspector.open);
        assert_eq!(inspector.target.as_ref().unwrap().dims, "1D (8 points)");

        inspector.open_target(MetadataTarget::from_2d("2d_key", &sig2));
        assert!(inspector.open);
        assert_eq!(
            inspector.target.as_ref().unwrap().dims,
            "2D (3 rows F1 × 4 cols F2)"
        );
    }
}

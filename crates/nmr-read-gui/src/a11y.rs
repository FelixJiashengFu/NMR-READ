//! Shared accessibility helpers for egui + AccessKit.
//!
//! Centralizes programmatic names for compact controls, contextual table-row
//! labels, and deduplicated live-region status/alert banners so immediate-mode
//! repaints do not repeat unchanged announcements.

use egui::accesskit::{Live, Role};
use egui::{Color32, InnerResponse, Response, Ui, WidgetText};
use std::collections::HashMap;
use std::fmt::Debug;
use std::hash::Hash;

/// Sets the programmatic accessible name (`accesskit::Node::set_label`) on a
/// widget's AccessKit node without altering its visual layout.
pub fn set_accessible_name(response: &Response, name: impl Into<String>) {
    let name = name.into();
    response.ctx.accesskit_node_builder(response.id, |builder| {
        builder.set_label(name);
    });
}

/// Renders an [`egui::ComboBox`] with a programmatic accessible name while
/// preserving compact horizontal layout.
pub fn labeled_combo_box<R>(
    ui: &mut Ui,
    id_salt: impl Hash + Debug,
    accessible_name: impl Into<String>,
    selected_text: impl Into<WidgetText>,
    width: Option<f32>,
    add_contents: impl FnOnce(&mut Ui) -> R,
) -> InnerResponse<Option<R>> {
    let mut combo = egui::ComboBox::from_id_salt(id_salt).selected_text(selected_text);
    if let Some(w) = width {
        combo = combo.width(w);
    }
    let ir = combo.show_ui(ui, add_contents);
    set_accessible_name(&ir.response, accessible_name);
    ir
}

/// Renders a single-line [`egui::TextEdit`] with a programmatic accessible name.
pub fn labeled_text_edit_singleline(
    ui: &mut Ui,
    text: &mut String,
    accessible_name: impl Into<String>,
) -> Response {
    let response = ui.text_edit_singleline(text);
    set_accessible_name(&response, accessible_name);
    response
}

/// Renders a configured [`egui::TextEdit`] widget with a programmatic accessible name.
pub fn labeled_text_edit(
    ui: &mut Ui,
    widget: egui::TextEdit<'_>,
    accessible_name: impl Into<String>,
) -> Response {
    let response = ui.add(widget);
    set_accessible_name(&response, accessible_name);
    response
}

/// Renders a checkbox with a compact visual label (e.g. `"Vis"`, `"Re"`) while
/// exposing a full descriptive name in AccessKit (e.g. `"Visible"`, `"Real"`).
pub fn checkbox_with_accessible_name(
    ui: &mut Ui,
    checked: &mut bool,
    visual_label: impl Into<WidgetText>,
    accessible_name: impl Into<String>,
) -> Response {
    let response = ui.checkbox(checked, visual_label);
    set_accessible_name(&response, accessible_name);
    response
}

/// Renders a radio button with a visual label (which may be empty inside a
/// table column) and a descriptive programmatic accessible name.
pub fn labeled_radio(
    ui: &mut Ui,
    selected: bool,
    visual_label: impl Into<WidgetText>,
    accessible_name: impl Into<String>,
) -> Response {
    let response = ui.radio(selected, visual_label);
    set_accessible_name(&response, accessible_name);
    response
}

/// Renders a [`egui::DragValue`] with a programmatic accessible name.
pub fn labeled_drag_value(
    ui: &mut Ui,
    widget: egui::DragValue<'_>,
    accessible_name: impl Into<String>,
) -> Response {
    let response = ui.add(widget);
    set_accessible_name(&response, accessible_name);
    response
}

/// Renders a small button with a compact visual label (e.g. `"Zoom"`,
/// `"Remove"`) and a contextual programmatic accessible name.
pub fn labeled_small_button(
    ui: &mut Ui,
    visual_label: impl Into<WidgetText>,
    accessible_name: impl Into<String>,
) -> Response {
    let response = ui.small_button(visual_label);
    set_accessible_name(&response, accessible_name);
    response
}

/// Formats a single table-row region name for assistive technology, falling back
/// to a 1-based row number when empty and disambiguating duplicate names.
pub fn format_region_name(label: &str, row_index: usize, is_duplicate: bool) -> String {
    let trimmed = label.trim();
    if trimmed.is_empty() {
        format!("Region {}", row_index + 1)
    } else if is_duplicate {
        format!("{trimmed} (row {})", row_index + 1)
    } else {
        trimmed.to_owned()
    }
}

/// Computes unique, non-empty accessible region names for every row in a list.
pub fn contextual_region_names<'a>(labels: impl IntoIterator<Item = &'a str>) -> Vec<String> {
    let raw: Vec<&str> = labels.into_iter().collect();
    let mut counts: HashMap<&str, usize> = HashMap::new();
    for label in &raw {
        let trimmed = label.trim();
        if !trimmed.is_empty() {
            *counts.entry(trimmed).or_insert(0) += 1;
        }
    }
    raw.iter()
        .enumerate()
        .map(|(i, label)| {
            let trimmed = label.trim();
            let is_dup = !trimmed.is_empty() && counts.get(trimmed).copied().unwrap_or(0) > 1;
            format_region_name(label, i, is_dup)
        })
        .collect()
}

/// Urgency of a live-region announcement under WCAG 2.2 SC 4.1.3.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LiveKind {
    /// Informational or warning update (`Role::Status`, `Live::Polite`).
    Status,
    /// Error or critical alert (`Role::Alert`, `Live::Assertive`).
    Alert,
}

impl LiveKind {
    fn role(self) -> Role {
        match self {
            Self::Status => Role::Status,
            Self::Alert => Role::Alert,
        }
    }

    fn live(self) -> Live {
        match self {
            Self::Status => Live::Polite,
            Self::Alert => Live::Assertive,
        }
    }
}

fn live_state_id(region_id: impl Hash + Debug) -> egui::Id {
    egui::Id::new(("a11y_live_region", region_id))
}

/// Records `text` for `region_id` and returns `true` only when `text` is
/// non-empty and differs from the last announced message for this region.
pub fn should_announce_live(ctx: &egui::Context, region_id: impl Hash + Debug, text: &str) -> bool {
    let state_id = live_state_id(region_id);
    ctx.data_mut(|data| {
        let last = data.get_temp_mut_or_default::<String>(state_id);
        if last.as_str() == text {
            false
        } else {
            last.clear();
            last.push_str(text);
            !text.trim().is_empty()
        }
    })
}

/// Clears the cached announcement for a conditionally-rendered live region so
/// that a subsequent reappearance of the same message announces again.
pub fn clear_live_region(ui: &Ui, region_id: impl Hash + Debug) {
    let state_id = live_state_id(region_id);
    ui.ctx().data_mut(|data| {
        let last = data.get_temp_mut_or_default::<String>(state_id);
        last.clear();
    });
}

fn apply_live_region(
    response: &Response,
    region_id: impl Hash + Debug,
    kind: LiveKind,
    text: &str,
) {
    let announce = should_announce_live(&response.ctx, region_id, text);
    response.ctx.accesskit_node_builder(response.id, |builder| {
        builder.set_role(kind.role());
        builder.set_label(text);
        builder.set_value(text);
        if announce {
            builder.set_live(kind.live());
            builder.set_live_atomic();
        } else {
            builder.set_live(Live::Off);
        }
    });
}

/// Renders a colored informational/warning status banner with polite,
/// deduplicated live-region announcements (`Role::Status`).
pub fn status_banner(
    ui: &mut Ui,
    region_id: impl Hash + Debug + Copy,
    color: Color32,
    text: &str,
) -> Response {
    let response = ui
        .push_id(region_id, |ui| ui.colored_label(color, text))
        .inner;
    apply_live_region(&response, region_id, LiveKind::Status, text);
    response
}

/// Renders a colored error banner with assertive, deduplicated live-region
/// announcements (`Role::Alert`).
pub fn alert_banner(
    ui: &mut Ui,
    region_id: impl Hash + Debug + Copy,
    color: Color32,
    text: &str,
) -> Response {
    let response = ui
        .push_id(region_id, |ui| ui.colored_label(color, text))
        .inner;
    apply_live_region(&response, region_id, LiveKind::Alert, text);
    response
}

/// Classifies whether a top-bar status message represents an error condition
/// that should be announced assertively as `Role::Alert`.
pub fn is_error_status(text: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    lower.contains("error")
        || lower.contains("failed")
        || lower.contains("cannot connect")
        || lower.contains("invalid ")
        || lower.contains("nothing to export")
        || lower.contains("has no input")
}

/// Renders a single-line truncated status label (such as the top-bar status
/// message) with hover tooltip and deduplicated `Role::Status` or `Role::Alert`
/// live-region semantics.
pub fn truncated_status_banner(
    ui: &mut Ui,
    region_id: impl Hash + Debug + Copy,
    text: &str,
) -> Response {
    let kind = if is_error_status(text) {
        LiveKind::Alert
    } else {
        LiveKind::Status
    };
    let response = ui
        .push_id(region_id, |ui| {
            ui.add(egui::Label::new(egui::RichText::new(text).weak()).truncate())
                .on_hover_text(text)
        })
        .inner;
    apply_live_region(&response, region_id, kind, text);
    response
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui::accesskit::{Live, Role};

    fn run_with_accesskit(
        ctx: &egui::Context,
        ui_fn: impl FnMut(&mut Ui),
    ) -> Vec<egui::accesskit::Node> {
        ctx.enable_accesskit();
        let mut output = ctx.run_ui(egui::RawInput::default(), ui_fn);
        output.textures_delta.clear();
        output
            .platform_output
            .accesskit_update
            .expect("AccessKit tree update should be emitted when enabled")
            .nodes
            .into_iter()
            .map(|(_, node)| node)
            .collect()
    }

    #[test]
    fn contextual_region_names_handle_normal_empty_and_duplicate_labels() {
        let names = contextual_region_names(["CH3", "", "  ", "CH2", "CH3"]);
        assert_eq!(
            names,
            vec!["CH3 (row 1)", "Region 2", "Region 3", "CH2", "CH3 (row 5)",]
        );
    }

    #[test]
    fn live_region_deduplicates_unchanged_frames_and_reannounces_after_change_or_clear() {
        let ctx = egui::Context::default();

        // Frame 1: new error announces assertively.
        let nodes1 = run_with_accesskit(&ctx, |ui| {
            alert_banner(ui, "node_err", Color32::LIGHT_RED, "Cycle detected");
        });
        let alert1 = nodes1
            .iter()
            .find(|n| n.role() == Role::Alert && n.label() == Some("Cycle detected"))
            .expect("Alert node should be present on first frame");
        assert_eq!(alert1.live(), Some(Live::Assertive));
        assert!(alert1.is_live_atomic());

        // Frame 2: identical text keeps Role::Alert but suppresses repeat announcement.
        let nodes2 = run_with_accesskit(&ctx, |ui| {
            alert_banner(ui, "node_err", Color32::LIGHT_RED, "Cycle detected");
        });
        let alert2 = nodes2
            .iter()
            .find(|n| n.role() == Role::Alert && n.label() == Some("Cycle detected"))
            .expect("Alert node should remain present on unchanged frame");
        assert_eq!(alert2.live(), Some(Live::Off));

        // Frame 3: updated message announces again.
        let nodes3 = run_with_accesskit(&ctx, |ui| {
            alert_banner(ui, "node_err", Color32::LIGHT_RED, "Missing input signal");
        });
        let alert3 = nodes3
            .iter()
            .find(|n| n.role() == Role::Alert && n.label() == Some("Missing input signal"))
            .expect("Updated alert node should be present");
        assert_eq!(alert3.live(), Some(Live::Assertive));

        // Frame 4: cleared region, then Frame 5 re-triggers the same message.
        run_with_accesskit(&ctx, |ui| {
            clear_live_region(ui, "node_err");
        });
        let nodes5 = run_with_accesskit(&ctx, |ui| {
            alert_banner(ui, "node_err", Color32::LIGHT_RED, "Missing input signal");
        });
        let alert5 = nodes5
            .iter()
            .find(|n| n.role() == Role::Alert && n.label() == Some("Missing input signal"))
            .expect("Re-triggered alert node should be present");
        assert_eq!(alert5.live(), Some(Live::Assertive));
    }

    #[test]
    fn truncated_status_banner_selects_status_or_alert_role() {
        let ctx = egui::Context::default();

        let nodes_info = run_with_accesskit(&ctx, |ui| {
            truncated_status_banner(ui, "top_status", "Preset loaded");
        });
        let status = nodes_info
            .iter()
            .find(|n| n.role() == Role::Status && n.label() == Some("Preset loaded"))
            .expect("Informational status should expose Role::Status");
        assert_eq!(status.live(), Some(Live::Polite));

        let nodes_err = run_with_accesskit(&ctx, |ui| {
            truncated_status_banner(
                ui,
                "top_status",
                "Cannot connect '1D' into '2D': pin kinds differ",
            );
        });
        let alert = nodes_err
            .iter()
            .find(|n| {
                n.role() == Role::Alert
                    && n.label() == Some("Cannot connect '1D' into '2D': pin kinds differ")
            })
            .expect("Error status should expose Role::Alert");
        assert_eq!(alert.live(), Some(Live::Assertive));
    }

    #[test]
    fn labeled_widgets_expose_programmatic_names_in_accesskit_tree() {
        let ctx = egui::Context::default();
        let mut text = "Spectrum".to_string();
        let mut checked = true;
        let mut bound = 1.25_f64;

        let nodes = run_with_accesskit(&ctx, |ui| {
            labeled_combo_box(
                ui,
                "apod_test",
                "Apodization window",
                "Exponential",
                None,
                |_| {},
            );
            labeled_text_edit_singleline(ui, &mut text, "1D spectrum plot label");
            checkbox_with_accessible_name(ui, &mut checked, "Vis", "Visible");
            labeled_radio(ui, true, "", "Set CH3 as reference region");
            labeled_drag_value(ui, egui::DragValue::new(&mut bound), "From ppm for CH3");
            labeled_small_button(ui, "Zoom", "Zoom to CH3");
        });

        assert!(
            nodes
                .iter()
                .any(|n| n.role() == Role::ComboBox && n.label() == Some("Apodization window"))
        );
        assert!(nodes.iter().any(|n| n.role() == Role::TextInput && n.label() == Some("1D spectrum plot label")));
        assert!(
            nodes
                .iter()
                .any(|n| n.role() == Role::CheckBox && n.label() == Some("Visible"))
        );
        assert!(
            nodes.iter().any(|n| n.role() == Role::RadioButton
                && n.label() == Some("Set CH3 as reference region"))
        );
        assert!(
            nodes
                .iter()
                .any(|n| n.role() == Role::SpinButton && n.label() == Some("From ppm for CH3"))
        );
        assert!(
            nodes
                .iter()
                .any(|n| n.role() == Role::Button && n.label() == Some("Zoom to CH3"))
        );
    }
}

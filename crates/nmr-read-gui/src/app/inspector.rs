use super::NmrReadApp;
use super::viewer::connect_pins;
use crate::a11y;
use crate::nodes::NmrNode;
use egui::{Ui, Vec2};
use egui_snarl::{InPinId, NodeId, OutPinId, Snarl};

const PAN_STEP_PX: f32 = 80.0;
const ZOOM_STEP: f32 = 1.2;

pub(super) struct GraphInspectorState {
    pub open: bool,
    pub selected_out: Option<OutPinId>,
    pub selected_in: Option<InPinId>,
}

impl Default for GraphInspectorState {
    fn default() -> Self {
        Self {
            open: true,
            selected_out: None,
            selected_in: None,
        }
    }
}

fn sorted_output_pins(snarl: &Snarl<NmrNode>) -> Vec<(OutPinId, String)> {
    let mut pins = Vec::new();
    let mut nodes: Vec<(NodeId, &NmrNode)> = snarl.node_ids().collect();
    nodes.sort_by_key(|(id, _)| id.0);
    for (id, node) in nodes {
        for (idx, (label, kind)) in node.output_pins().iter().enumerate() {
            pins.push((
                OutPinId {
                    node: id,
                    output: idx,
                },
                format!(
                    "#{} {} · {} [{}]",
                    id.0,
                    node.title(),
                    label,
                    kind.short_tag()
                ),
            ));
        }
    }
    pins
}

fn sorted_input_pins(snarl: &Snarl<NmrNode>) -> Vec<(InPinId, String)> {
    let mut pins = Vec::new();
    let mut nodes: Vec<(NodeId, &NmrNode)> = snarl.node_ids().collect();
    nodes.sort_by_key(|(id, _)| id.0);
    for (id, node) in nodes {
        for (idx, spec) in node.input_pins().iter().enumerate() {
            pins.push((
                InPinId {
                    node: id,
                    input: idx,
                },
                format!(
                    "#{} {} · {} [{}]",
                    id.0,
                    node.title(),
                    spec.label,
                    spec.kind.short_tag()
                ),
            ));
        }
    }
    pins
}

fn wire_label(snarl: &Snarl<NmrNode>, out_pin: OutPinId, in_pin: InPinId) -> String {
    let out_desc = snarl.get_node(out_pin.node).map_or_else(
        || format!("#{}", out_pin.node.0),
        |n| {
            let (lbl, kind) = n.output_pins()[out_pin.output];
            format!(
                "#{} {} ({lbl} [{}])",
                out_pin.node.0,
                n.title(),
                kind.short_tag()
            )
        },
    );
    let in_desc = snarl.get_node(in_pin.node).map_or_else(
        || format!("#{}", in_pin.node.0),
        |n| {
            let spec = n.input_pins()[in_pin.input];
            format!(
                "#{} {} ({} [{}])",
                in_pin.node.0,
                n.title(),
                spec.label,
                spec.kind.short_tag()
            )
        },
    );
    format!("{out_desc} → {in_desc}")
}

impl NmrReadApp {
    pub(super) fn show_inspector_panel(&mut self, ui: &mut Ui) {
        if !self.graph_inspector.open {
            return;
        }
        egui::Panel::right("graph_inspector_panel")
            .resizable(true)
            .default_size(270.0)
            .min_size(220.0)
            .show(ui, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.heading("Connections & Nodes");
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if a11y::action_button(ui, "Hide").clicked() {
                                self.graph_inspector.open = false;
                            }
                        });
                    });
                    ui.weak("Keyboard-accessible wiring, node actions, and canvas view.");
                    ui.separator();

                    self.show_canvas_controls(ui);
                    ui.separator();
                    self.show_pin_connector(ui);
                    ui.separator();
                    self.show_active_wires(ui);
                    ui.separator();
                    self.show_node_list(ui);
                });
            });
    }

    fn show_canvas_controls(&mut self, ui: &mut Ui) {
        ui.strong("Canvas View");
        ui.horizontal_wrapped(|ui| {
            if a11y::action_button(ui, "← Left").clicked() {
                self.pending_pan += Vec2::new(PAN_STEP_PX, 0.0);
            }
            if a11y::action_button(ui, "→ Right").clicked() {
                self.pending_pan += Vec2::new(-PAN_STEP_PX, 0.0);
            }
            if a11y::action_button(ui, "↑ Up").clicked() {
                self.pending_pan += Vec2::new(0.0, PAN_STEP_PX);
            }
            if a11y::action_button(ui, "↓ Down").clicked() {
                self.pending_pan += Vec2::new(0.0, -PAN_STEP_PX);
            }
        });
        ui.horizontal_wrapped(|ui| {
            if a11y::action_button(ui, "+ Zoom In").clicked() {
                self.pending_zoom *= ZOOM_STEP;
            }
            if a11y::action_button(ui, "− Zoom Out").clicked() {
                self.pending_zoom /= ZOOM_STEP;
            }
            if a11y::action_button(ui, "Fit").clicked() {
                self.fit_canvas = true;
            }
        });
    }

    fn show_pin_connector(&mut self, ui: &mut Ui) {
        ui.strong("Connect Pins");
        let outputs = sorted_output_pins(&self.snarl);
        let inputs = sorted_input_pins(&self.snarl);

        if let Some(sel) = self.graph_inspector.selected_out
            && !outputs.iter().any(|(id, _)| *id == sel)
        {
            self.graph_inspector.selected_out = None;
        }
        if let Some(sel) = self.graph_inspector.selected_in
            && !inputs.iter().any(|(id, _)| *id == sel)
        {
            self.graph_inspector.selected_in = None;
        }

        let out_text = self
            .graph_inspector
            .selected_out
            .and_then(|sel| outputs.iter().find(|(id, _)| *id == sel))
            .map_or("Select source output...", |(_, label)| label.as_str());
        a11y::labeled_combo_box(
            ui,
            "inspector_source_pin",
            "Source output pin",
            out_text,
            Some(ui.available_width().max(160.0)),
            |ui| {
                for (id, label) in &outputs {
                    ui.selectable_value(&mut self.graph_inspector.selected_out, Some(*id), label);
                }
            },
        );

        let in_text = self
            .graph_inspector
            .selected_in
            .and_then(|sel| inputs.iter().find(|(id, _)| *id == sel))
            .map_or("Select target input...", |(_, label)| label.as_str());
        a11y::labeled_combo_box(
            ui,
            "inspector_target_pin",
            "Target input pin",
            in_text,
            Some(ui.available_width().max(160.0)),
            |ui| {
                for (id, label) in &inputs {
                    ui.selectable_value(&mut self.graph_inspector.selected_in, Some(*id), label);
                }
            },
        );

        let can_connect = self.graph_inspector.selected_out.is_some()
            && self.graph_inspector.selected_in.is_some();
        if ui
            .add_enabled(
                can_connect,
                egui::Button::new("Connect").min_size(a11y::MIN_TARGET_SIZE),
            )
            .clicked()
            && let (Some(from), Some(to)) = (
                self.graph_inspector.selected_out,
                self.graph_inspector.selected_in,
            )
            && connect_pins(&mut self.snarl, from, to, &mut self.status_msg)
        {
            self.dirty = true;
        }
    }

    fn show_active_wires(&mut self, ui: &mut Ui) {
        let mut wires: Vec<(OutPinId, InPinId)> = self.snarl.wires().collect();
        wires.sort_by_key(|(o, i)| (o.node.0, o.output, i.node.0, i.input));
        ui.strong(format!("Connections ({})", wires.len()));
        if wires.is_empty() {
            ui.weak("No active wires.");
            return;
        }
        let mut to_disconnect = None;
        for (idx, (out_pin, in_pin)) in wires.iter().enumerate() {
            ui.push_id(("wire", idx), |ui| {
                ui.group(|ui| {
                    let desc = wire_label(&self.snarl, *out_pin, *in_pin);
                    ui.label(&desc);
                    if a11y::labeled_action_button(ui, "Disconnect", format!("Disconnect {desc}"))
                        .clicked()
                    {
                        to_disconnect = Some((*out_pin, *in_pin));
                    }
                });
            });
        }
        if let Some((out_pin, in_pin)) = to_disconnect {
            self.snarl.disconnect(out_pin, in_pin);
            self.status_msg = format!(
                "Disconnected node #{} from node #{}",
                out_pin.node.0, in_pin.node.0
            );
            self.dirty = true;
        }
    }

    fn show_node_list(&mut self, ui: &mut Ui) {
        let mut nodes: Vec<(NodeId, &'static str)> = self
            .snarl
            .node_ids()
            .map(|(id, node)| (id, node.title()))
            .collect();
        nodes.sort_by_key(|(id, _)| id.0);
        ui.strong(format!("Nodes ({})", nodes.len()));
        let mut to_remove = None;
        for (id, title) in nodes {
            ui.push_id(("node_row", id.0), |ui| {
                ui.horizontal(|ui| {
                    ui.label(format!("#{} {title}", id.0));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if a11y::labeled_action_button(
                            ui,
                            "Delete",
                            format!("Delete node #{} ({title})", id.0),
                        )
                        .clicked()
                        {
                            to_remove = Some((id, title));
                        }
                    });
                });
            });
        }
        if let Some((id, title)) = to_remove {
            self.snarl.remove_node(id);
            self.status_msg = format!("Deleted node #{} ({title})", id.0);
            self.dirty = true;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::app::viewer::apply_canvas_transform;

    #[test]
    fn keyboard_graph_workflow_add_connect_disconnect_delete() {
        let mut app = NmrReadApp {
            snarl: Snarl::new(),
            ..Default::default()
        };
        app.add_node_centered(NmrNode::default_synthetic_ethanol());
        app.add_node_centered(NmrNode::Fft1D {
            half_first_point: true,
        });
        let outputs = sorted_output_pins(&app.snarl);
        let inputs = sorted_input_pins(&app.snarl);
        assert_eq!(outputs.len(), 2);
        assert_eq!(inputs.len(), 1);

        let src = outputs[0].0;
        let dst = inputs[0].0;
        assert!(connect_pins(&mut app.snarl, src, dst, &mut app.status_msg));
        assert_eq!(app.snarl.wires().count(), 1);

        // Self-loop must be rejected.
        assert!(!connect_pins(
            &mut app.snarl,
            OutPinId {
                node: dst.node,
                output: 0
            },
            dst,
            &mut app.status_msg
        ));

        // Disconnect wire.
        app.snarl.disconnect(src, dst);
        assert_eq!(app.snarl.wires().count(), 0);

        // Delete node.
        app.snarl.remove_node(dst.node);
        assert_eq!(app.snarl.node_ids().count(), 1);
    }

    #[test]
    fn canvas_pan_and_zoom_transform_without_dragging() {
        let view = egui::Rect::from_min_size(egui::pos2(0.0, 0.0), egui::vec2(800.0, 600.0));
        let mut tr = egui::emath::TSTransform::IDENTITY;
        apply_canvas_transform(&mut tr, view, Vec2::new(80.0, -40.0), 1.0);
        assert_eq!(tr.translation, Vec2::new(80.0, -40.0));
        assert_eq!(tr.scaling, 1.0);

        apply_canvas_transform(&mut tr, view, Vec2::ZERO, 1.2);
        assert!((tr.scaling - 1.2).abs() < 1e-5);
    }
}

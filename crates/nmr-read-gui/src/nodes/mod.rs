use egui_snarl::Snarl;
pub use nmr_workflow::{
    IntensityScale, NmrNode, NodeCategory, NodeDescriptor, NodeOutput, PALETTE_NODES, PinKind,
    PinSpec, Plot2DMode, SyntheticPseudo2DKind, WorkflowPreset,
};

/// UI pin color mapping kept inside `nmr-read-gui` so `nmr-workflow` stays headless.
pub fn pin_color(kind: PinKind) -> egui::Color32 {
    match kind {
        PinKind::Signal1D => egui::Color32::from_rgb(0x4f, 0xc3, 0xf7), // Cyan-blue
        PinKind::Signal2D => egui::Color32::from_rgb(0xab, 0x47, 0xbc), // Purple
        PinKind::PeakList => egui::Color32::from_rgb(0xff, 0xb7, 0x4d), // Amber
        PinKind::Deconvolution => egui::Color32::from_rgb(0x66, 0xbb, 0x6a), // Emerald
        PinKind::Multiplets => egui::Color32::from_rgb(0xf0, 0x62, 0x92), // Rose
        PinKind::Dynamics => egui::Color32::from_rgb(0xff, 0xd5, 0x4f), // Gold
    }
}

/// Distinct pin shape + fill color per [`PinKind`] (WCAG 2.2 SC 1.4.1).
pub fn pin_info(kind: PinKind) -> egui_snarl::ui::PinInfo {
    let info = match kind {
        PinKind::Signal1D => egui_snarl::ui::PinInfo::circle(),
        PinKind::Signal2D => egui_snarl::ui::PinInfo::square(),
        PinKind::PeakList => egui_snarl::ui::PinInfo::triangle(),
        PinKind::Deconvolution => egui_snarl::ui::PinInfo::star(),
        PinKind::Multiplets => egui_snarl::ui::PinInfo::triangle(),
        PinKind::Dynamics => egui_snarl::ui::PinInfo::square(),
    };
    info.with_fill(pin_color(kind))
}

/// Build ready-to-run workflow presets as an `egui_snarl::Snarl<NmrNode>`.
pub fn build_preset_snarl(preset: WorkflowPreset) -> Snarl<NmrNode> {
    let graph = nmr_workflow::build_preset_graph(preset);
    crate::engine::workflow_graph_to_snarl(&graph).expect("built-in preset must convert to Snarl")
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn pin_kinds_have_unique_shapes_and_text_cues() {
        let kinds = [
            PinKind::Signal1D,
            PinKind::Signal2D,
            PinKind::PeakList,
            PinKind::Deconvolution,
            PinKind::Multiplets,
            PinKind::Dynamics,
        ];
        let shapes: BTreeSet<_> = kinds.iter().map(|k| k.shape_name()).collect();
        let tags: BTreeSet<_> = kinds.iter().map(|k| k.short_tag()).collect();
        let labels: BTreeSet<_> = kinds.iter().map(|k| k.label()).collect();
        assert_eq!(shapes.len(), kinds.len());
        assert_eq!(tags.len(), kinds.len());
        assert_eq!(labels.len(), kinds.len());
    }
}

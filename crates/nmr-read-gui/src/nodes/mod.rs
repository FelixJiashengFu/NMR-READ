mod presets;

use nmr_core::{PeakList, QualityMetrics, Signal1D, Signal2D};
use nmr_dsp::{
    ApodizationConfig, BaselineMethod, CadzowConfig, SyntheticPreset, ThresholdMode, WaveletConfig,
    WaveletFamily, WindowType,
};
use serde::{Deserialize, Serialize};

pub use presets::build_preset_snarl;

/// Semantic data type carried across node graph wires.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PinKind {
    Signal1D,
    Signal2D,
    PeakList,
}

impl PinKind {
    pub fn color(self) -> egui::Color32 {
        match self {
            PinKind::Signal1D => egui::Color32::from_rgb(0x4f, 0xc3, 0xf7), // Cyan-blue
            PinKind::Signal2D => egui::Color32::from_rgb(0xab, 0x47, 0xbc), // Purple
            PinKind::PeakList => egui::Color32::from_rgb(0xff, 0xb7, 0x4d), // Amber
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            PinKind::Signal1D => "1D signal",
            PinKind::Signal2D => "2D signal",
            PinKind::PeakList => "peak list",
        }
    }

    pub fn short_tag(self) -> &'static str {
        match self {
            PinKind::Signal1D => "1D",
            PinKind::Signal2D => "2D",
            PinKind::PeakList => "PK",
        }
    }

    pub fn shape_name(self) -> &'static str {
        match self {
            PinKind::Signal1D => "circle",
            PinKind::Signal2D => "square",
            PinKind::PeakList => "triangle",
        }
    }

    pub fn pin_info(self) -> egui_snarl::ui::PinInfo {
        let info = match self {
            PinKind::Signal1D => egui_snarl::ui::PinInfo::circle(),
            PinKind::Signal2D => egui_snarl::ui::PinInfo::square(),
            PinKind::PeakList => egui_snarl::ui::PinInfo::triangle(),
        };
        info.with_fill(self.color())
    }
}

/// Serializable node definitions for the NMR-READ processing graph.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum NmrNode {
    // --- Sources ---
    Synthetic1D {
        preset: SyntheticPreset,
        points: usize,
        sf_mhz: f64,
        sw_ppm: f64,
        carrier_ppm: f64,
        noise_sigma: f64,
        seed: u64,
    },
    Synthetic2DCosy {
        rows: usize,
        cols: usize,
        noise_sigma: f64,
        seed: u64,
    },
    LoadedDataset1D {
        dataset_key: String,
    },
    LoadedDataset2D {
        dataset_key: String,
    },

    // --- Conditioning & Time Domain ---
    RemoveDigitalFilter {
        use_override: bool,
        grpdly_override: f64,
    },
    DcOffset {
        tail_fraction: f64,
    },
    Apodization {
        config: ApodizationConfig,
    },
    ZeroFill {
        multiplier: usize,
    },

    // --- Denoising ---
    WaveletDenoise {
        config: WaveletConfig,
    },
    CadzowDenoise {
        config: CadzowConfig,
    },
    SavitzkyGolay {
        half_window: usize,
        poly_order: usize,
    },

    // --- Transform & Frequency Domain ---
    Fft1D {
        half_first_point: bool,
    },
    Ifft1D,
    PhaseCorrect {
        phi0_deg: f64,
        phi1_deg: f64,
        pivot_frac: f64,
        auto_entropy: bool,
        allow_first_order: bool,
    },
    BaselineCorrect {
        method: BaselineMethod,
        lambda_exp: f64, // 10^lambda_exp for arPLS, or degree for Poly
        poly_degree: usize,
    },
    Fft2D {
        transform_f1: bool,
    },

    Reference1D {
        observed: f64,
        target: f64,
        sf_mhz: Option<f64>,
    },
    Trace2D {
        axis: nmr_dsp::plane::Axis,
        fixed_ppm: f64,
        projection: Option<nmr_dsp::plane::Projection>,
    },

    // --- Analysis & Outputs ---
    PeakPick {
        snr_threshold: f64,
        min_separation_pts: usize,
        use_magnitude: bool,
    },
    CompareMetrics {
        label: String,
    },
    SpectrumPlot1D {
        label: String,
        visible: bool,
        show_real: bool,
        show_imag: bool,
        show_magnitude: bool,
        show_baseline: bool,
    },
    HeatmapPlot2D {
        label: String,
        visible: bool,
        use_magnitude: bool,
        floor_pct: f64,
    },
}

impl NmrNode {
    pub fn title(&self) -> &'static str {
        match self {
            NmrNode::Synthetic1D { .. } => "Synthetic 1D FID",
            NmrNode::Synthetic2DCosy { .. } => "Synthetic 2D COSY",
            NmrNode::LoadedDataset1D { .. } => "Loaded 1D Dataset",
            NmrNode::LoadedDataset2D { .. } => "Loaded 2D Dataset",
            NmrNode::RemoveDigitalFilter { .. } => "Digital Filter Removal",
            NmrNode::DcOffset { .. } => "DC Offset Removal",
            NmrNode::Apodization { .. } => "Apodization Window",
            NmrNode::ZeroFill { .. } => "Zero Fill",
            NmrNode::WaveletDenoise { .. } => "Wavelet Denoise (SWT)",
            NmrNode::CadzowDenoise { .. } => "Cadzow Hankel SVD",
            NmrNode::SavitzkyGolay { .. } => "Savitzky-Golay Smooth",
            NmrNode::Fft1D { .. } => "1D FFT",
            NmrNode::Ifft1D => "1D Inverse FFT",
            NmrNode::PhaseCorrect { .. } => "Phase Correction",
            NmrNode::BaselineCorrect { .. } => "Baseline Correction",
            NmrNode::Fft2D { .. } => "2D FFT",
            NmrNode::Reference1D { .. } => "Reference 1D Spectrum",
            NmrNode::Trace2D { .. } => "2D Slice / Projection",
            NmrNode::PeakPick { .. } => "Peak Picking",
            NmrNode::CompareMetrics { .. } => "Compare SNR / SSIM",
            NmrNode::SpectrumPlot1D { .. } => "1D Spectrum Plot",
            NmrNode::HeatmapPlot2D { .. } => "2D Heatmap Plot",
        }
    }

    pub fn input_pins(&self) -> &'static [(&'static str, PinKind)] {
        match self {
            NmrNode::Synthetic1D { .. }
            | NmrNode::Synthetic2DCosy { .. }
            | NmrNode::LoadedDataset1D { .. }
            | NmrNode::LoadedDataset2D { .. } => &[],
            NmrNode::RemoveDigitalFilter { .. }
            | NmrNode::DcOffset { .. }
            | NmrNode::Apodization { .. }
            | NmrNode::ZeroFill { .. }
            | NmrNode::WaveletDenoise { .. }
            | NmrNode::CadzowDenoise { .. }
            | NmrNode::SavitzkyGolay { .. }
            | NmrNode::Fft1D { .. }
            | NmrNode::Ifft1D
            | NmrNode::Reference1D { .. }
            | NmrNode::PhaseCorrect { .. }
            | NmrNode::BaselineCorrect { .. }
            | NmrNode::PeakPick { .. } => &[("Signal", PinKind::Signal1D)],
            NmrNode::Trace2D { .. } | NmrNode::Fft2D { .. } | NmrNode::HeatmapPlot2D { .. } => {
                &[("2D Matrix", PinKind::Signal2D)]
            }
            NmrNode::CompareMetrics { .. } => &[
                ("Test", PinKind::Signal1D),
                ("Reference", PinKind::Signal1D),
            ],
            NmrNode::SpectrumPlot1D { .. } => &[
                ("Signal", PinKind::Signal1D),
                ("Peaks (opt)", PinKind::PeakList),
            ],
        }
    }

    pub fn output_pins(&self) -> &'static [(&'static str, PinKind)] {
        match self {
            NmrNode::Synthetic1D { .. }
            | NmrNode::LoadedDataset1D { .. }
            | NmrNode::Trace2D { .. }
            | NmrNode::RemoveDigitalFilter { .. }
            | NmrNode::DcOffset { .. }
            | NmrNode::Apodization { .. }
            | NmrNode::ZeroFill { .. }
            | NmrNode::WaveletDenoise { .. }
            | NmrNode::CadzowDenoise { .. }
            | NmrNode::SavitzkyGolay { .. }
            | NmrNode::Fft1D { .. }
            | NmrNode::Ifft1D
            | NmrNode::Reference1D { .. }
            | NmrNode::PhaseCorrect { .. }
            | NmrNode::BaselineCorrect { .. } => &[("Signal", PinKind::Signal1D)],
            NmrNode::Synthetic2DCosy { .. }
            | NmrNode::LoadedDataset2D { .. }
            | NmrNode::Fft2D { .. } => &[("2D Matrix", PinKind::Signal2D)],
            NmrNode::PeakPick { .. } => &[("Peaks", PinKind::PeakList)],
            NmrNode::CompareMetrics { .. }
            | NmrNode::SpectrumPlot1D { .. }
            | NmrNode::HeatmapPlot2D { .. } => &[],
        }
    }

    pub fn default_synthetic_ethanol() -> Self {
        Self::Synthetic1D {
            preset: SyntheticPreset::Ethanol,
            points: 1024,
            sf_mhz: 500.0,
            sw_ppm: 10.0,
            carrier_ppm: 5.0,
            noise_sigma: 0.25,
            seed: 42,
        }
    }

    pub fn default_wavelet() -> Self {
        Self::WaveletDenoise {
            config: WaveletConfig {
                family: WaveletFamily::Sym4,
                levels: 4,
                mode: ThresholdMode::Soft,
                threshold_scale: 1.0,
            },
        }
    }

    pub fn default_cadzow() -> Self {
        Self::CadzowDenoise {
            config: CadzowConfig {
                rank: 16,
                iterations: 2,
                pencil_fraction: 0.4,
            },
        }
    }

    pub fn default_apodization() -> Self {
        Self::Apodization {
            config: ApodizationConfig {
                window: WindowType::Exponential,
                lb_hz: 0.8,
                ..Default::default()
            },
        }
    }
}

/// Runtime evaluated output value stored per graph node.
#[derive(Debug, Clone)]
pub enum NodeOutput {
    D1(Signal1D),
    D2(Signal2D),
    Peaks(PeakList),
    Metrics(QualityMetrics),
    Plot1D {
        label: String,
        signal: Signal1D,
        peaks: Option<PeakList>,
        visible: bool,
        show_real: bool,
        show_imag: bool,
        show_magnitude: bool,
        show_baseline: bool,
    },
    Plot2D {
        label: String,
        matrix: Signal2D,
        visible: bool,
        use_magnitude: bool,
        floor_pct: f64,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorkflowPreset {
    EthanolDenoiseCompare,
    EthanolIntegration,
    PhaseAndBaseline,
    Cosy2D,
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn pin_kinds_have_unique_shapes_and_text_cues() {
        let kinds = [PinKind::Signal1D, PinKind::Signal2D, PinKind::PeakList];
        let shapes: BTreeSet<_> = kinds.iter().map(|k| k.shape_name()).collect();
        let tags: BTreeSet<_> = kinds.iter().map(|k| k.short_tag()).collect();
        let labels: BTreeSet<_> = kinds.iter().map(|k| k.label()).collect();
        assert_eq!(shapes.len(), kinds.len());
        assert_eq!(tags.len(), kinds.len());
        assert_eq!(labels.len(), kinds.len());
    }
}

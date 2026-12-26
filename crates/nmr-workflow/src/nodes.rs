use nmr_core::{PeakList, QualityMetrics, Signal1D, Signal2D};
use nmr_dsp::{
    ApodizationConfig, BaselineMethod, CadzowConfig, SyntheticPreset, ThresholdMode, WaveletConfig,
    WaveletFamily, WindowType,
};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// Intensity transfer curve for 2D heatmap rendering (display only).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash, Serialize, Deserialize)]
pub enum IntensityScale {
    #[default]
    Linear,
    Sqrt,
    Log,
}

impl IntensityScale {
    pub const ALL: [Self; 3] = [Self::Linear, Self::Sqrt, Self::Log];

    pub fn label(self) -> &'static str {
        match self {
            Self::Linear => "Linear",
            Self::Sqrt => "Sqrt",
            Self::Log => "Log",
        }
    }

    /// Map a normalized intensity `u` in `[0.0, 1.0]` through the selected transfer curve.
    pub fn apply(self, u: f64) -> f64 {
        let u = u.clamp(0.0, 1.0);
        match self {
            Self::Linear => u,
            Self::Sqrt => u.sqrt(),
            // 3-decade logarithmic compression so 0.1% cross-peaks lift to ~10% brightness.
            Self::Log => (1.0 + 1000.0 * u).ln() / 1001.0_f64.ln(),
        }
    }
}

fn default_ceil_pct() -> f64 {
    100.0
}

fn default_opacity() -> f64 {
    1.0
}

/// Semantic data type carried across node graph wires.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PinKind {
    Signal1D,
    Signal2D,
    PeakList,
}

impl PinKind {
    pub const fn label(self) -> &'static str {
        match self {
            PinKind::Signal1D => "1D signal",
            PinKind::Signal2D => "2D signal",
            PinKind::PeakList => "peak list",
        }
    }

    pub const fn short_tag(self) -> &'static str {
        match self {
            PinKind::Signal1D => "1D",
            PinKind::Signal2D => "2D",
            PinKind::PeakList => "PK",
        }
    }

    pub const fn shape_name(self) -> &'static str {
        match self {
            PinKind::Signal1D => "circle",
            PinKind::Signal2D => "square",
            PinKind::PeakList => "triangle",
        }
    }
}

/// Declarative metadata for an input pin on an [`NmrNode`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PinSpec {
    pub label: &'static str,
    pub kind: PinKind,
    pub required: bool,
}

impl PinSpec {
    pub const fn required(label: &'static str, kind: PinKind) -> Self {
        Self {
            label,
            kind,
            required: true,
        }
    }

    pub const fn optional(label: &'static str, kind: PinKind) -> Self {
        Self {
            label,
            kind,
            required: false,
        }
    }
}

/// Logical palette grouping for user-addable processing nodes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NodeCategory {
    Sources,
    Conditioning,
    Denoising,
    TransformAndSpectral,
    AnalysisAndOutput,
}

impl NodeCategory {
    pub const ALL: &[Self] = &[
        Self::Sources,
        Self::Conditioning,
        Self::Denoising,
        Self::TransformAndSpectral,
        Self::AnalysisAndOutput,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Sources => "Sources",
            Self::Conditioning => "Conditioning",
            Self::Denoising => "Denoising",
            Self::TransformAndSpectral => "Transform & Spectral",
            Self::AnalysisAndOutput => "Analysis & Output",
        }
    }
}

/// Descriptor for a palette-visible node entry.
#[derive(Clone, Copy)]
pub struct NodeDescriptor {
    pub category: NodeCategory,
    pub title: &'static str,
    pub default_node: fn() -> NmrNode,
}

/// Static palette descriptor table in display order.
///
/// `LoadedDataset1D` and `LoadedDataset2D` are intentionally excluded because
/// they are created when loading files rather than from clickable palette buttons.
pub const PALETTE_NODES: &[NodeDescriptor] = &[
    // --- Sources ---
    NodeDescriptor {
        category: NodeCategory::Sources,
        title: "Synthetic 1D FID",
        default_node: NmrNode::default_synthetic_ethanol,
    },
    NodeDescriptor {
        category: NodeCategory::Sources,
        title: "Synthetic 2D COSY",
        default_node: NmrNode::default_synthetic_2d_cosy,
    },
    // --- Conditioning ---
    NodeDescriptor {
        category: NodeCategory::Conditioning,
        title: "Digital Filter Removal",
        default_node: NmrNode::default_remove_digital_filter,
    },
    NodeDescriptor {
        category: NodeCategory::Conditioning,
        title: "DC Offset Removal",
        default_node: NmrNode::default_dc_offset,
    },
    NodeDescriptor {
        category: NodeCategory::Conditioning,
        title: "Apodization Window",
        default_node: NmrNode::default_apodization,
    },
    NodeDescriptor {
        category: NodeCategory::Conditioning,
        title: "Zero Fill",
        default_node: NmrNode::default_zero_fill,
    },
    // --- Denoising ---
    NodeDescriptor {
        category: NodeCategory::Denoising,
        title: "Wavelet Denoise (SWT)",
        default_node: NmrNode::default_wavelet,
    },
    NodeDescriptor {
        category: NodeCategory::Denoising,
        title: "Cadzow Hankel SVD",
        default_node: NmrNode::default_cadzow,
    },
    NodeDescriptor {
        category: NodeCategory::Denoising,
        title: "Savitzky-Golay Smooth",
        default_node: NmrNode::default_savitzky_golay,
    },
    // --- Transform & Spectral ---
    NodeDescriptor {
        category: NodeCategory::TransformAndSpectral,
        title: "1D FFT",
        default_node: NmrNode::default_fft_1d,
    },
    NodeDescriptor {
        category: NodeCategory::TransformAndSpectral,
        title: "1D Inverse FFT",
        default_node: NmrNode::default_ifft_1d,
    },
    NodeDescriptor {
        category: NodeCategory::TransformAndSpectral,
        title: "Phase Correction",
        default_node: NmrNode::default_phase_correct,
    },
    NodeDescriptor {
        category: NodeCategory::TransformAndSpectral,
        title: "Baseline Correction",
        default_node: NmrNode::default_baseline_correct,
    },
    NodeDescriptor {
        category: NodeCategory::TransformAndSpectral,
        title: "2D FFT",
        default_node: NmrNode::default_fft_2d,
    },
    // --- Analysis & Output ---
    NodeDescriptor {
        category: NodeCategory::AnalysisAndOutput,
        title: "Reference 1D Spectrum",
        default_node: NmrNode::default_reference_1d,
    },
    NodeDescriptor {
        category: NodeCategory::AnalysisAndOutput,
        title: "2D Slice / Projection",
        default_node: NmrNode::default_trace_2d,
    },
    NodeDescriptor {
        category: NodeCategory::AnalysisAndOutput,
        title: "Peak Picking",
        default_node: NmrNode::default_peak_pick,
    },
    NodeDescriptor {
        category: NodeCategory::AnalysisAndOutput,
        title: "Compare SNR / SSIM",
        default_node: NmrNode::default_compare_metrics,
    },
    NodeDescriptor {
        category: NodeCategory::AnalysisAndOutput,
        title: "1D Spectrum Plot",
        default_node: NmrNode::default_spectrum_plot_1d,
    },
    NodeDescriptor {
        category: NodeCategory::AnalysisAndOutput,
        title: "2D Heatmap Plot",
        default_node: NmrNode::default_heatmap_plot_2d,
    },
];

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
        #[serde(default = "default_ceil_pct")]
        ceil_pct: f64,
        #[serde(default)]
        scale: IntensityScale,
        #[serde(default = "default_opacity")]
        opacity: f64,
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

    pub fn input_pins(&self) -> &'static [PinSpec] {
        const NONE: &[PinSpec] = &[];
        const SIGNAL_1D: &[PinSpec] = &[PinSpec::required("Signal", PinKind::Signal1D)];
        const MATRIX_2D: &[PinSpec] = &[PinSpec::required("2D Matrix", PinKind::Signal2D)];
        const COMPARE_METRICS: &[PinSpec] = &[
            PinSpec::required("Test", PinKind::Signal1D),
            PinSpec::optional("Reference", PinKind::Signal1D),
        ];
        const SPECTRUM_PLOT_1D: &[PinSpec] = &[
            PinSpec::required("Signal", PinKind::Signal1D),
            PinSpec::optional("Peaks (opt)", PinKind::PeakList),
        ];

        match self {
            NmrNode::Synthetic1D { .. }
            | NmrNode::Synthetic2DCosy { .. }
            | NmrNode::LoadedDataset1D { .. }
            | NmrNode::LoadedDataset2D { .. } => NONE,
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
            | NmrNode::PeakPick { .. } => SIGNAL_1D,
            NmrNode::Trace2D { .. } | NmrNode::Fft2D { .. } | NmrNode::HeatmapPlot2D { .. } => {
                MATRIX_2D
            }
            NmrNode::CompareMetrics { .. } => COMPARE_METRICS,
            NmrNode::SpectrumPlot1D { .. } => SPECTRUM_PLOT_1D,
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

    /// Definite parameter errors that would otherwise panic or silently yield
    /// empty data (reachable via a hand-edited `.nmrflow.json`, bypassing UI sliders).
    pub fn validate_params(&self) -> Option<String> {
        match self {
            NmrNode::Synthetic1D {
                points,
                sf_mhz,
                sw_ppm,
                carrier_ppm,
                noise_sigma,
                ..
            } => {
                if *points == 0 {
                    Some("Invalid parameters: point count is 0".into())
                } else if !sf_mhz.is_finite() || *sf_mhz <= 0.0 {
                    Some(format!(
                        "Invalid parameters: spectrometer frequency {sf_mhz} MHz must be finite and > 0"
                    ))
                } else if !sw_ppm.is_finite() || *sw_ppm <= 0.0 {
                    Some(format!(
                        "Invalid parameters: sweep width {sw_ppm} ppm must be finite and > 0"
                    ))
                } else if !(sw_ppm * sf_mhz).is_finite() || (sw_ppm * sf_mhz) <= 0.0 {
                    Some(format!(
                        "Invalid parameters: sweep width {sw_ppm} ppm at {sf_mhz} MHz must yield a finite positive Hz width"
                    ))
                } else if !carrier_ppm.is_finite() {
                    Some(format!(
                        "Invalid parameters: carrier {carrier_ppm} ppm must be finite"
                    ))
                } else if !noise_sigma.is_finite() || *noise_sigma < 0.0 {
                    Some(format!(
                        "Invalid parameters: noise sigma {noise_sigma} must be finite and >= 0"
                    ))
                } else {
                    None
                }
            }
            NmrNode::Synthetic2DCosy { rows, cols, .. } if *rows == 0 || *cols == 0 => Some(
                format!("Invalid parameters: 2D size is {rows}x{cols} (rows and cols must be > 0)"),
            ),
            NmrNode::BaselineCorrect {
                method: BaselineMethod::ArPls,
                lambda_exp,
                ..
            } if !lambda_exp.is_finite() || !(0.0..=15.0).contains(lambda_exp) => Some(format!(
                "Invalid parameters: log10(lambda) is {lambda_exp} (must be finite and within 0..=15)"
            )),
            NmrNode::BaselineCorrect {
                method: BaselineMethod::Polynomial,
                poly_degree,
                ..
            } if *poly_degree == 0 => {
                Some("Invalid parameters: polynomial degree is 0 (must be >= 1)".into())
            }
            _ => None,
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

    pub fn default_synthetic_2d_cosy() -> Self {
        Self::Synthetic2DCosy {
            rows: 128,
            cols: 128,
            noise_sigma: 0.05,
            seed: 12,
        }
    }

    pub fn default_remove_digital_filter() -> Self {
        Self::RemoveDigitalFilter {
            use_override: false,
            grpdly_override: 68.0,
        }
    }

    pub fn default_dc_offset() -> Self {
        Self::DcOffset {
            tail_fraction: 0.15,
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

    pub fn default_zero_fill() -> Self {
        Self::ZeroFill { multiplier: 2 }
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

    pub fn default_savitzky_golay() -> Self {
        Self::SavitzkyGolay {
            half_window: 4,
            poly_order: 2,
        }
    }

    pub fn default_fft_1d() -> Self {
        Self::Fft1D {
            half_first_point: true,
        }
    }

    pub fn default_ifft_1d() -> Self {
        Self::Ifft1D
    }

    pub fn default_phase_correct() -> Self {
        Self::PhaseCorrect {
            phi0_deg: 0.0,
            phi1_deg: 0.0,
            pivot_frac: 0.5,
            auto_entropy: true,
            allow_first_order: false,
        }
    }

    pub fn default_baseline_correct() -> Self {
        Self::BaselineCorrect {
            method: BaselineMethod::ArPls,
            lambda_exp: 6.0,
            poly_degree: 3,
        }
    }

    pub fn default_fft_2d() -> Self {
        Self::Fft2D { transform_f1: true }
    }

    pub fn default_reference_1d() -> Self {
        Self::Reference1D {
            observed: 0.0,
            target: 0.0,
            sf_mhz: None,
        }
    }

    pub fn default_trace_2d() -> Self {
        Self::Trace2D {
            axis: nmr_dsp::plane::Axis::F2,
            fixed_ppm: 4.0,
            projection: None,
        }
    }

    pub fn default_peak_pick() -> Self {
        Self::PeakPick {
            snr_threshold: 6.0,
            min_separation_pts: 4,
            use_magnitude: false,
        }
    }

    pub fn default_compare_metrics() -> Self {
        Self::CompareMetrics {
            label: "Comparison".into(),
        }
    }

    pub fn default_spectrum_plot_1d() -> Self {
        Self::SpectrumPlot1D {
            label: "Spectrum".into(),
            visible: true,
            show_real: true,
            show_imag: false,
            show_magnitude: false,
            show_baseline: false,
        }
    }

    pub fn default_heatmap_plot_2d() -> Self {
        Self::HeatmapPlot2D {
            label: "2D Map".into(),
            visible: true,
            use_magnitude: true,
            floor_pct: 2.0,
            ceil_pct: 100.0,
            scale: IntensityScale::Linear,
            opacity: 1.0,
        }
    }
}

/// Runtime evaluated output value stored per graph node (zero-copy `Arc` sharing).
#[derive(Debug, Clone)]
pub enum NodeOutput {
    D1(Arc<Signal1D>),
    D2(Arc<Signal2D>),
    Peaks(Arc<PeakList>),
    Metrics(QualityMetrics),
    Plot1D {
        label: String,
        signal: Arc<Signal1D>,
        peaks: Option<Arc<PeakList>>,
        visible: bool,
        show_real: bool,
        show_imag: bool,
        show_magnitude: bool,
        show_baseline: bool,
    },
    Plot2D {
        label: String,
        matrix: Arc<Signal2D>,
        visible: bool,
        use_magnitude: bool,
        floor_pct: f64,
        ceil_pct: f64,
        scale: IntensityScale,
        opacity: f64,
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

    fn variant_index(node: &NmrNode) -> usize {
        match node {
            NmrNode::Synthetic1D { .. } => 0,
            NmrNode::Synthetic2DCosy { .. } => 1,
            NmrNode::LoadedDataset1D { .. } => 2,
            NmrNode::LoadedDataset2D { .. } => 3,
            NmrNode::RemoveDigitalFilter { .. } => 4,
            NmrNode::DcOffset { .. } => 5,
            NmrNode::Apodization { .. } => 6,
            NmrNode::ZeroFill { .. } => 7,
            NmrNode::WaveletDenoise { .. } => 8,
            NmrNode::CadzowDenoise { .. } => 9,
            NmrNode::SavitzkyGolay { .. } => 10,
            NmrNode::Fft1D { .. } => 11,
            NmrNode::Ifft1D => 12,
            NmrNode::PhaseCorrect { .. } => 13,
            NmrNode::BaselineCorrect { .. } => 14,
            NmrNode::Fft2D { .. } => 15,
            NmrNode::Reference1D { .. } => 16,
            NmrNode::Trace2D { .. } => 17,
            NmrNode::PeakPick { .. } => 18,
            NmrNode::CompareMetrics { .. } => 19,
            NmrNode::SpectrumPlot1D { .. } => 20,
            NmrNode::HeatmapPlot2D { .. } => 21,
        }
    }

    #[test]
    fn palette_descriptors_create_valid_nodes_with_matching_titles() {
        assert_eq!(PALETTE_NODES.len(), 20);
        for entry in PALETTE_NODES {
            let node = (entry.default_node)();
            assert_eq!(
                entry.title,
                node.title(),
                "palette title must match NmrNode::title()"
            );
            assert!(
                node.validate_params().is_none(),
                "palette default for '{}' must have valid parameters",
                entry.title
            );
            assert!(
                !matches!(
                    node,
                    NmrNode::LoadedDataset1D { .. } | NmrNode::LoadedDataset2D { .. }
                ),
                "loaded dataset nodes must not appear in PALETTE_NODES"
            );
        }
    }

    #[test]
    fn every_nmr_node_variant_roundtrips_through_serde_json() {
        let mut all_nodes: Vec<NmrNode> = PALETTE_NODES
            .iter()
            .map(|entry| (entry.default_node)())
            .collect();
        all_nodes.push(NmrNode::LoadedDataset1D {
            dataset_key: "sample.fid".into(),
        });
        all_nodes.push(NmrNode::LoadedDataset2D {
            dataset_key: "cosy.ser".into(),
        });

        let mut seen = [false; 22];
        for node in &all_nodes {
            seen[variant_index(node)] = true;
            let json1 = serde_json::to_value(node).expect("serialize NmrNode");
            let restored: NmrNode =
                serde_json::from_value(json1.clone()).expect("deserialize NmrNode");
            let json2 = serde_json::to_value(&restored).expect("re-serialize NmrNode");
            assert_eq!(
                json1,
                json2,
                "round-trip JSON mismatch for {}",
                node.title()
            );
            assert_eq!(node.title(), restored.title());
            assert_eq!(node.input_pins(), restored.input_pins());
            assert_eq!(node.output_pins(), restored.output_pins());
        }
        assert!(
            seen.iter().all(|&v| v),
            "test must cover every NmrNode variant"
        );
    }
}

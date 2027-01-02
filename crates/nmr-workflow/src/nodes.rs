use nmr_core::{
    DeconvResult, DynamicsFitResult, DynamicsModel, JournalFormat, JournalStyle, LineshapeKind,
    MultipletReport, PeakList, QuadratureMode, QualityMetrics, Signal1D, Signal2D,
    parse_solvent_id,
};
use nmr_dsp::compare::NormMode;
use nmr_dsp::{
    ApodizationConfig, BaselineMethod, CadzowConfig, LpDirection, LpMethod, LpOptions,
    NusAlgorithm, RootFixMode, SolventSuppressMethod, SyntheticPreset, WaveletConfig,
};

/// Canonical default tail fraction for FID DC offset subtraction.
pub const DEFAULT_DC_TAIL_FRACTION: f64 = 0.15;
/// Canonical default Savitzky-Golay half-window width (samples).
pub const DEFAULT_SG_HALF_WINDOW: usize = 4;
/// Canonical default Savitzky-Golay polynomial order.
pub const DEFAULT_SG_POLY_ORDER: usize = 3;
/// Canonical default first-order phase optimization flag for auto-phase entropy.
pub const DEFAULT_AUTO_PHASE_ALLOW_FIRST_ORDER: bool = true;
/// Canonical default `log10(lambda)` for arPLS / airPLS baseline correction (`1e6`).
pub const DEFAULT_BASELINE_LAMBDA_EXP: f64 = 6.0;
/// Minimum valid `log10(lambda)` for arPLS / airPLS baseline correction (`1.0`).
pub const BASELINE_LAMBDA_EXP_MIN: f64 = 0.0;
/// Maximum valid `log10(lambda)` for arPLS / airPLS baseline correction (`1e15`).
pub const BASELINE_LAMBDA_EXP_MAX: f64 = 15.0;
/// Canonical default polynomial / Bernstein degree for baseline correction.
pub const DEFAULT_BASELINE_POLY_DEGREE: usize = 5;
/// Canonical default SNR threshold for 1D peak picking.
pub const DEFAULT_PEAK_SNR: f64 = 5.0;
/// Canonical default minimum separation (in samples) for 1D peak picking.
pub const DEFAULT_PEAK_GAP: usize = 4;
/// Canonical default solvent search half-window (ppm) for auto-referencing.
pub const DEFAULT_AUTO_REF_WINDOW_PPM: f64 = 0.5;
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

/// 2D plot visualization mode (raster heatmap, vector iso-contours, or hybrid overlay).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash, Serialize, Deserialize)]
pub enum Plot2DMode {
    #[default]
    Heatmap,
    Contour,
    Hybrid,
}

impl Plot2DMode {
    pub const ALL: [Self; 3] = [Self::Heatmap, Self::Contour, Self::Hybrid];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Heatmap => "Heatmap",
            Self::Contour => "Contour",
            Self::Hybrid => "Hybrid",
        }
    }
}

/// Built-in synthetic pseudo-2D relaxation / diffusion array generator model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash, Serialize, Deserialize)]
pub enum SyntheticPseudo2DKind {
    #[default]
    T1InversionRecovery,
    T2Cpmg,
    Dosy,
}

impl SyntheticPseudo2DKind {
    pub const ALL: [Self; 3] = [Self::T1InversionRecovery, Self::T2Cpmg, Self::Dosy];

    pub const fn label(self) -> &'static str {
        match self {
            Self::T1InversionRecovery => "T1 Inversion Recovery",
            Self::T2Cpmg => "T2 CPMG",
            Self::Dosy => "DOSY (Stejskal-Tanner)",
        }
    }
}

fn default_ceil_pct() -> f64 {
    100.0
}

fn default_opacity() -> f64 {
    1.0
}

fn default_contour_levels() -> usize {
    12
}

fn default_contour_factor() -> f64 {
    1.4
}

fn default_contour_floor_pct() -> f64 {
    5.0
}

fn default_true() -> bool {
    true
}

fn default_zf2() -> usize {
    2
}

fn default_half_window_bins() -> usize {
    2
}

/// Semantic data type carried across node graph wires.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PinKind {
    Signal1D,
    Signal2D,
    PeakList,
    Deconvolution,
    Multiplets,
    Dynamics,
}

impl PinKind {
    pub const fn label(self) -> &'static str {
        match self {
            PinKind::Signal1D => "1D signal",
            PinKind::Signal2D => "2D signal",
            PinKind::PeakList => "peak list",
            PinKind::Deconvolution => "deconvolution",
            PinKind::Multiplets => "multiplets",
            PinKind::Dynamics => "dynamics fit",
        }
    }

    pub const fn short_tag(self) -> &'static str {
        match self {
            PinKind::Signal1D => "1D",
            PinKind::Signal2D => "2D",
            PinKind::PeakList => "PK",
            PinKind::Deconvolution => "DC",
            PinKind::Multiplets => "MP",
            PinKind::Dynamics => "DY",
        }
    }

    pub const fn shape_name(self) -> &'static str {
        match self {
            PinKind::Signal1D => "circle",
            PinKind::Signal2D => "square",
            PinKind::PeakList => "triangle",
            PinKind::Deconvolution => "star",
            PinKind::Multiplets => "diamond",
            PinKind::Dynamics => "hexagon",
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
    NodeDescriptor {
        category: NodeCategory::Sources,
        title: "Synthetic Pseudo-2D",
        default_node: NmrNode::default_synthetic_pseudo_2d,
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
    NodeDescriptor {
        category: NodeCategory::Conditioning,
        title: "Linear Prediction (LP)",
        default_node: NmrNode::default_linear_prediction,
    },
    NodeDescriptor {
        category: NodeCategory::Conditioning,
        title: "Solvent Suppression",
        default_node: NmrNode::default_solvent_suppress,
    },
    // --- Denoising & Reconstruction ---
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
    NodeDescriptor {
        category: NodeCategory::Denoising,
        title: "NUS Reconstruction (IST)",
        default_node: NmrNode::default_nus_reconstruct,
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
        title: "Hilbert Transform",
        default_node: NmrNode::default_hilbert_transform,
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
        title: "Auto Reference (Solvent)",
        default_node: NmrNode::default_auto_reference_1d,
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
        title: "Deconvolve 1D (GSD)",
        default_node: NmrNode::default_deconvolve_1d,
    },
    NodeDescriptor {
        category: NodeCategory::AnalysisAndOutput,
        title: "Multiplet Analysis",
        default_node: NmrNode::default_multiplet_analyze,
    },
    NodeDescriptor {
        category: NodeCategory::AnalysisAndOutput,
        title: "Compare Spectra",
        default_node: NmrNode::default_compare_spectra,
    },
    NodeDescriptor {
        category: NodeCategory::AnalysisAndOutput,
        title: "Compare SNR / SSIM",
        default_node: NmrNode::default_compare_metrics,
    },
    NodeDescriptor {
        category: NodeCategory::AnalysisAndOutput,
        title: "Dynamics Fit (T1/T2/DOSY)",
        default_node: NmrNode::default_dynamics_fit,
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
        #[serde(default)]
        quadrature_mode: Option<QuadratureMode>,
    },
    SyntheticPseudo2D {
        model: SyntheticPseudo2DKind,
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
        #[serde(default)]
        target_len: Option<usize>,
    },
    LinearPrediction {
        method: LpMethod,
        direction: LpDirection,
        order: usize,
        predict_points: usize,
        #[serde(default)]
        root_fix: RootFixMode,
        #[serde(default = "default_true")]
        replace_initial: bool,
    },
    SolventSuppress {
        method: SolventSuppressMethod,
    },

    // --- Denoising & Reconstruction ---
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
    NusReconstruct {
        algorithm: NusAlgorithm,
        full_points: usize,
        max_iter: usize,
        threshold_factor: f64,
        #[serde(default = "default_zf2")]
        zero_fill_factor: usize,
        #[serde(default)]
        half_first_point: bool,
    },

    // --- Transform & Frequency Domain ---
    Fft1D {
        half_first_point: bool,
    },
    Ifft1D,
    HilbertTransform {
        #[serde(default)]
        exact: bool,
    },
    PhaseCorrect {
        phi0_deg: f64,
        phi1_deg: f64,
        pivot_frac: f64,
        auto_entropy: bool,
        allow_first_order: bool,
    },
    BaselineCorrect {
        method: BaselineMethod,
        lambda_exp: f64, // 10^lambda_exp for arPLS/airPLS
        poly_degree: usize,
    },
    AutoReference1D {
        solvent: String,
        search_window_ppm: f64,
    },
    Fft2D {
        transform_f1: bool,
        #[serde(default)]
        quadrature_mode: Option<QuadratureMode>,
        #[serde(default)]
        f2_p0_deg: f64,
        #[serde(default)]
        f2_p1_deg: f64,
        #[serde(default)]
        f1_p0_deg: f64,
        #[serde(default)]
        f1_p1_deg: f64,
        #[serde(default)]
        f2_zero_fill: usize,
        #[serde(default)]
        f1_zero_fill: usize,
        #[serde(default)]
        remove_df_f2: bool,
    },

    Reference1D {
        observed: f64,
        target: f64,
        sf_mhz: Option<f64>,
        #[serde(default)]
        carrier_ppm: Option<f64>,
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
    Deconvolve1D {
        lineshape: LineshapeKind,
        snr_threshold: f64,
        detect_shoulders: bool,
        max_peaks: usize,
    },
    MultipletAnalyze {
        max_j_hz: f64,
        style: JournalStyle,
        #[serde(default)]
        format: JournalFormat,
        #[serde(default)]
        solvent: Option<String>,
    },
    CompareSpectra {
        norm_mode: NormMode,
        difference: bool,
    },
    CompareMetrics {
        label: String,
    },
    DynamicsFit {
        model: DynamicsModel,
        #[serde(default)]
        peak_ppms: Vec<f64>,
        #[serde(default = "default_half_window_bins")]
        half_window_bins: usize,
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
        #[serde(default)]
        view_mode: Plot2DMode,
        #[serde(default = "default_contour_levels")]
        contour_levels: usize,
        #[serde(default = "default_contour_factor")]
        contour_factor: f64,
        #[serde(default = "default_contour_floor_pct")]
        contour_floor_pct: f64,
        #[serde(default = "default_true")]
        show_projections: bool,
    },
}

impl NmrNode {
    pub fn title(&self) -> &'static str {
        match self {
            NmrNode::Synthetic1D { .. } => "Synthetic 1D FID",
            NmrNode::Synthetic2DCosy { .. } => "Synthetic 2D COSY",
            NmrNode::SyntheticPseudo2D { .. } => "Synthetic Pseudo-2D",
            NmrNode::LoadedDataset1D { .. } => "Loaded 1D Dataset",
            NmrNode::LoadedDataset2D { .. } => "Loaded 2D Dataset",
            NmrNode::RemoveDigitalFilter { .. } => "Digital Filter Removal",
            NmrNode::DcOffset { .. } => "DC Offset Removal",
            NmrNode::Apodization { .. } => "Apodization Window",
            NmrNode::ZeroFill { .. } => "Zero Fill",
            NmrNode::LinearPrediction { .. } => "Linear Prediction (LP)",
            NmrNode::SolventSuppress { .. } => "Solvent Suppression",
            NmrNode::WaveletDenoise { .. } => "Wavelet Denoise (SWT)",
            NmrNode::CadzowDenoise { .. } => "Cadzow Hankel SVD",
            NmrNode::SavitzkyGolay { .. } => "Savitzky-Golay Smooth",
            NmrNode::NusReconstruct { .. } => "NUS Reconstruction (IST)",
            NmrNode::Fft1D { .. } => "1D FFT",
            NmrNode::Ifft1D => "1D Inverse FFT",
            NmrNode::HilbertTransform { .. } => "Hilbert Transform",
            NmrNode::PhaseCorrect { .. } => "Phase Correction",
            NmrNode::BaselineCorrect { .. } => "Baseline Correction",
            NmrNode::AutoReference1D { .. } => "Auto Reference (Solvent)",
            NmrNode::Fft2D { .. } => "2D FFT",
            NmrNode::Reference1D { .. } => "Reference 1D Spectrum",
            NmrNode::Trace2D { .. } => "2D Slice / Projection",
            NmrNode::PeakPick { .. } => "Peak Picking",
            NmrNode::Deconvolve1D { .. } => "Deconvolve 1D (GSD)",
            NmrNode::MultipletAnalyze { .. } => "Multiplet Analysis",
            NmrNode::CompareSpectra { .. } => "Compare Spectra",
            NmrNode::CompareMetrics { .. } => "Compare SNR / SSIM",
            NmrNode::DynamicsFit { .. } => "Dynamics Fit (T1/T2/DOSY)",
            NmrNode::SpectrumPlot1D { .. } => "1D Spectrum Plot",
            NmrNode::HeatmapPlot2D { .. } => "2D Heatmap Plot",
        }
    }

    pub fn input_pins(&self) -> &'static [PinSpec] {
        const NONE: &[PinSpec] = &[];
        const SIGNAL_1D: &[PinSpec] = &[PinSpec::required("Signal", PinKind::Signal1D)];
        const MATRIX_2D: &[PinSpec] = &[PinSpec::required("2D Matrix", PinKind::Signal2D)];
        const TWO_SIGNALS_1D: &[PinSpec] = &[
            PinSpec::required("Spectrum A", PinKind::Signal1D),
            PinSpec::required("Spectrum B", PinKind::Signal1D),
        ];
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
            | NmrNode::SyntheticPseudo2D { .. }
            | NmrNode::LoadedDataset1D { .. }
            | NmrNode::LoadedDataset2D { .. } => NONE,
            NmrNode::RemoveDigitalFilter { .. }
            | NmrNode::DcOffset { .. }
            | NmrNode::Apodization { .. }
            | NmrNode::ZeroFill { .. }
            | NmrNode::LinearPrediction { .. }
            | NmrNode::SolventSuppress { .. }
            | NmrNode::WaveletDenoise { .. }
            | NmrNode::CadzowDenoise { .. }
            | NmrNode::SavitzkyGolay { .. }
            | NmrNode::Fft1D { .. }
            | NmrNode::Ifft1D
            | NmrNode::HilbertTransform { .. }
            | NmrNode::Reference1D { .. }
            | NmrNode::AutoReference1D { .. }
            | NmrNode::PhaseCorrect { .. }
            | NmrNode::BaselineCorrect { .. }
            | NmrNode::PeakPick { .. }
            | NmrNode::Deconvolve1D { .. }
            | NmrNode::MultipletAnalyze { .. } => SIGNAL_1D,
            NmrNode::NusReconstruct { .. }
            | NmrNode::Trace2D { .. }
            | NmrNode::Fft2D { .. }
            | NmrNode::DynamicsFit { .. }
            | NmrNode::HeatmapPlot2D { .. } => MATRIX_2D,
            NmrNode::CompareSpectra { .. } => TWO_SIGNALS_1D,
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
            | NmrNode::LinearPrediction { .. }
            | NmrNode::SolventSuppress { .. }
            | NmrNode::WaveletDenoise { .. }
            | NmrNode::CadzowDenoise { .. }
            | NmrNode::SavitzkyGolay { .. }
            | NmrNode::Fft1D { .. }
            | NmrNode::Ifft1D
            | NmrNode::HilbertTransform { .. }
            | NmrNode::Reference1D { .. }
            | NmrNode::AutoReference1D { .. }
            | NmrNode::PhaseCorrect { .. }
            | NmrNode::BaselineCorrect { .. }
            | NmrNode::CompareSpectra { .. } => &[("Signal", PinKind::Signal1D)],
            NmrNode::Synthetic2DCosy { .. }
            | NmrNode::SyntheticPseudo2D { .. }
            | NmrNode::LoadedDataset2D { .. }
            | NmrNode::NusReconstruct { .. }
            | NmrNode::Fft2D { .. } => &[("2D Matrix", PinKind::Signal2D)],
            NmrNode::PeakPick { .. } => &[("Peaks", PinKind::PeakList)],
            NmrNode::Deconvolve1D { .. } => &[("Deconvolution", PinKind::Deconvolution)],
            NmrNode::MultipletAnalyze { .. } => &[("Multiplets", PinKind::Multiplets)],
            NmrNode::DynamicsFit { .. } => &[("Dynamics", PinKind::Dynamics)],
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
            } => validate_synthetic_1d(*points, *sf_mhz, *sw_ppm, *carrier_ppm, *noise_sigma),
            NmrNode::Synthetic2DCosy { rows, cols, .. } if *rows == 0 || *cols == 0 => Some(
                format!("Invalid parameters: 2D size is {rows}x{cols} (rows and cols must be > 0)"),
            ),
            NmrNode::BaselineCorrect {
                method: BaselineMethod::ArPls | BaselineMethod::AirPls,
                lambda_exp,
                ..
            } if !lambda_exp.is_finite()
                || !(BASELINE_LAMBDA_EXP_MIN..=BASELINE_LAMBDA_EXP_MAX).contains(lambda_exp) =>
            {
                Some(format!(
                    "Invalid parameters: log10(lambda) is {lambda_exp} (must be finite and within {BASELINE_LAMBDA_EXP_MIN}..={BASELINE_LAMBDA_EXP_MAX})"
                ))
            }
            NmrNode::BaselineCorrect {
                method: BaselineMethod::Polynomial | BaselineMethod::Bernstein,
                poly_degree,
                ..
            } if *poly_degree == 0 => {
                Some("Invalid parameters: polynomial degree is 0 (must be >= 1)".into())
            }
            NmrNode::ZeroFill {
                multiplier,
                target_len,
            } if *multiplier == 0 || *target_len == Some(0) => Some(
                "Invalid parameters: zero-fill multiplier and target_len must be >= 1".into(),
            ),
            NmrNode::WaveletDenoise { config }
                if !config.threshold_scale.is_finite() || config.threshold_scale < 0.0 =>
            {
                Some("Invalid parameters: wavelet threshold_scale must be finite and >= 0".into())
            }
            NmrNode::CadzowDenoise { config } if config.rank == 0 || config.iterations == 0 => {
                Some("Invalid parameters: Cadzow rank and iterations must be >= 1".into())
            }
            NmrNode::SavitzkyGolay { half_window, .. } if *half_window == 0 => {
                Some("Invalid parameters: Savitzky-Golay half_window must be >= 1".into())
            }
            NmrNode::PhaseCorrect {
                phi0_deg,
                phi1_deg,
                pivot_frac,
                ..
            } if !phi0_deg.is_finite() || !phi1_deg.is_finite() || !pivot_frac.is_finite() => {
                Some("Invalid parameters: phase correction parameters must be finite".into())
            }
            NmrNode::Reference1D {
                observed,
                target,
                sf_mhz,
                carrier_ppm,
            } => validate_reference_1d(*observed, *target, *sf_mhz, *carrier_ppm),
            NmrNode::PeakPick {
                snr_threshold,
                min_separation_pts,
                ..
            } if !snr_threshold.is_finite() || *snr_threshold < 1.0 || *min_separation_pts == 0 => {
                Some(
                    "Invalid parameters: peak picking requires finite SNR >= 1.0 and min_separation_pts >= 1"
                        .into(),
                )
            }
            NmrNode::Fft2D {
                f2_p0_deg,
                f2_p1_deg,
                f1_p0_deg,
                f1_p1_deg,
                ..
            } if ![f2_p0_deg, f2_p1_deg, f1_p0_deg, f1_p1_deg]
                .into_iter()
                .all(|v| v.is_finite()) =>
            {
                Some("Invalid parameters: 2D phase angles must be finite".into())
            }
            NmrNode::LinearPrediction {
                method,
                order,
                predict_points,
                ..
            } => validate_lp_params(*method, *order, *predict_points),
            NmrNode::NusReconstruct {
                max_iter,
                threshold_factor,
                ..
            } => validate_nus_params(*max_iter, *threshold_factor),
            NmrNode::SolventSuppress { method } => validate_solvent_suppress(method),
            NmrNode::AutoReference1D {
                solvent,
                search_window_ppm,
            } => validate_auto_ref(solvent, *search_window_ppm),
            NmrNode::Deconvolve1D {
                snr_threshold,
                max_peaks,
                ..
            } if !snr_threshold.is_finite() || *snr_threshold < 0.0 || *max_peaks == 0 => Some(
                "Invalid parameters: deconvolution requires finite SNR >= 0 and max_peaks >= 1"
                    .into(),
            ),
            NmrNode::MultipletAnalyze { max_j_hz, .. }
                if !max_j_hz.is_finite() || *max_j_hz <= 0.0 =>
            {
                Some(format!(
                    "Invalid parameters: max J coupling {max_j_hz} Hz must be finite and > 0"
                ))
            }
            NmrNode::CompareSpectra {
                norm_mode: NormMode::RefWindow { ppm_high, ppm_low },
                ..
            } if !ppm_high.is_finite()
                || !ppm_low.is_finite()
                || (ppm_high - ppm_low).abs() <= 0.0 =>
            {
                Some(
                    "Invalid parameters: reference window ppm bounds must be finite and distinct"
                        .into(),
                )
            }
            NmrNode::DynamicsFit { peak_ppms, .. } if peak_ppms.iter().any(|v| !v.is_finite()) => {
                Some("Invalid parameters: dynamics peak_ppms must all be finite".into())
            }
            NmrNode::HeatmapPlot2D {
                contour_levels,
                contour_factor,
                contour_floor_pct,
                ..
            } if *contour_levels == 0
                || !contour_factor.is_finite()
                || *contour_factor <= 1.0
                || !contour_floor_pct.is_finite()
                || !(0.0..100.0).contains(contour_floor_pct) =>
            {
                Some(
                    "Invalid parameters: contour levels >= 1, factor > 1.0, floor in [0, 100)"
                        .into(),
                )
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
            quadrature_mode: None,
        }
    }

    pub fn default_synthetic_pseudo_2d() -> Self {
        Self::SyntheticPseudo2D {
            model: SyntheticPseudo2DKind::T1InversionRecovery,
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
            tail_fraction: DEFAULT_DC_TAIL_FRACTION,
        }
    }

    pub fn default_apodization() -> Self {
        Self::Apodization {
            config: ApodizationConfig::default(),
        }
    }

    pub fn default_zero_fill() -> Self {
        Self::ZeroFill {
            multiplier: 2,
            target_len: None,
        }
    }

    pub fn default_linear_prediction() -> Self {
        let defaults = LpOptions::default();
        Self::LinearPrediction {
            method: defaults.method,
            direction: defaults.direction,
            order: defaults.order,
            predict_points: defaults.predict_points,
            root_fix: defaults.root_fix,
            replace_initial: defaults.replace_initial,
        }
    }

    pub fn default_solvent_suppress() -> Self {
        Self::SolventSuppress {
            method: SolventSuppressMethod::default(),
        }
    }

    pub fn default_wavelet() -> Self {
        Self::WaveletDenoise {
            config: WaveletConfig::default(),
        }
    }

    pub fn default_cadzow() -> Self {
        Self::CadzowDenoise {
            config: CadzowConfig::default(),
        }
    }

    pub fn default_savitzky_golay() -> Self {
        Self::SavitzkyGolay {
            half_window: DEFAULT_SG_HALF_WINDOW,
            poly_order: DEFAULT_SG_POLY_ORDER,
        }
    }

    pub fn default_nus_reconstruct() -> Self {
        Self::NusReconstruct {
            algorithm: NusAlgorithm::IstS,
            full_points: 0,
            max_iter: 200,
            threshold_factor: 0.98,
            zero_fill_factor: 2,
            half_first_point: false,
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

    pub fn default_hilbert_transform() -> Self {
        Self::HilbertTransform { exact: false }
    }

    pub fn default_phase_correct() -> Self {
        Self::PhaseCorrect {
            phi0_deg: 0.0,
            phi1_deg: 0.0,
            pivot_frac: 0.5,
            auto_entropy: true,
            allow_first_order: DEFAULT_AUTO_PHASE_ALLOW_FIRST_ORDER,
        }
    }

    pub fn default_baseline_correct() -> Self {
        Self::BaselineCorrect {
            method: BaselineMethod::ArPls,
            lambda_exp: DEFAULT_BASELINE_LAMBDA_EXP,
            poly_degree: DEFAULT_BASELINE_POLY_DEGREE,
        }
    }

    pub fn default_auto_reference_1d() -> Self {
        Self::AutoReference1D {
            solvent: "CDCl3".into(),
            search_window_ppm: DEFAULT_AUTO_REF_WINDOW_PPM,
        }
    }

    pub fn default_fft_2d() -> Self {
        Self::Fft2D {
            transform_f1: true,
            quadrature_mode: None,
            f2_p0_deg: 0.0,
            f2_p1_deg: 0.0,
            f1_p0_deg: 0.0,
            f1_p1_deg: 0.0,
            f2_zero_fill: 0,
            f1_zero_fill: 0,
            remove_df_f2: false,
        }
    }

    pub fn default_reference_1d() -> Self {
        Self::Reference1D {
            observed: 0.0,
            target: 0.0,
            sf_mhz: None,
            carrier_ppm: None,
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
            snr_threshold: DEFAULT_PEAK_SNR,
            min_separation_pts: DEFAULT_PEAK_GAP,
            use_magnitude: false,
        }
    }

    pub fn default_deconvolve_1d() -> Self {
        Self::Deconvolve1D {
            lineshape: LineshapeKind::PseudoVoigt,
            snr_threshold: 5.0,
            detect_shoulders: true,
            max_peaks: 128,
        }
    }

    pub fn default_multiplet_analyze() -> Self {
        Self::MultipletAnalyze {
            max_j_hz: 18.0,
            style: JournalStyle::Acs,
            format: JournalFormat::PlainText,
            solvent: None,
        }
    }

    pub fn default_compare_spectra() -> Self {
        Self::CompareSpectra {
            norm_mode: NormMode::MaxAbs,
            difference: true,
        }
    }

    pub fn default_compare_metrics() -> Self {
        Self::CompareMetrics {
            label: "Comparison".into(),
        }
    }

    pub fn default_dynamics_fit() -> Self {
        Self::DynamicsFit {
            model: DynamicsModel::T1InversionRecovery,
            peak_ppms: Vec::new(),
            half_window_bins: 2,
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
            view_mode: Plot2DMode::Heatmap,
            contour_levels: 12,
            contour_factor: 1.4,
            contour_floor_pct: 5.0,
            show_projections: true,
        }
    }
}

fn validate_synthetic_1d(
    points: usize,
    sf_mhz: f64,
    sw_ppm: f64,
    carrier_ppm: f64,
    noise_sigma: f64,
) -> Option<String> {
    if points == 0 {
        Some("Invalid parameters: point count is 0".into())
    } else if !sf_mhz.is_finite() || sf_mhz <= 0.0 {
        Some(format!(
            "Invalid parameters: spectrometer frequency {sf_mhz} MHz must be finite and > 0"
        ))
    } else if !sw_ppm.is_finite() || sw_ppm <= 0.0 {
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
    } else if !noise_sigma.is_finite() || noise_sigma < 0.0 {
        Some(format!(
            "Invalid parameters: noise sigma {noise_sigma} must be finite and >= 0"
        ))
    } else {
        None
    }
}

fn validate_lp_params(method: LpMethod, order: usize, predict_points: usize) -> Option<String> {
    if order == 0 {
        return Some("Invalid parameters: LP order must be >= 1".into());
    }
    if predict_points == 0 {
        return Some("Invalid parameters: LP predict_points must be >= 1".into());
    }
    if let LpMethod::Svd { tol, .. } = method
        && (!tol.is_finite() || tol < 0.0)
    {
        return Some(format!(
            "Invalid parameters: SVD LP tolerance {tol} must be finite and >= 0"
        ));
    }
    None
}

fn validate_nus_params(max_iter: usize, threshold_factor: f64) -> Option<String> {
    if max_iter == 0 {
        return Some("Invalid parameters: NUS max_iter must be >= 1".into());
    }
    if !threshold_factor.is_finite() || threshold_factor <= 0.5 || threshold_factor >= 1.0 {
        return Some(format!(
            "Invalid parameters: NUS threshold_factor {threshold_factor} must be in (0.5, 1.0)"
        ));
    }
    None
}

fn validate_solvent_suppress(method: &SolventSuppressMethod) -> Option<String> {
    match method {
        SolventSuppressMethod::TimeDomain { offset_hz, .. } if !offset_hz.is_finite() => {
            Some("Invalid parameters: solvent offset_hz must be finite".into())
        }
        SolventSuppressMethod::WhittakerGap {
            center_ppm,
            half_width_ppm,
            lambda,
        } if !center_ppm.is_finite()
            || !half_width_ppm.is_finite()
            || *half_width_ppm <= 0.0
            || !lambda.is_finite()
            || *lambda <= 0.0 =>
        {
            Some("Invalid parameters: Whittaker gap requires finite center_ppm, half_width_ppm > 0, and lambda > 0".into())
        }
        SolventSuppressMethod::Hlsvd {
            rank,
            freq_low_hz,
            freq_high_hz,
            hankel_len,
        } if *rank == 0
            || *hankel_len < 4
            || !freq_low_hz.is_finite()
            || !freq_high_hz.is_finite()
            || freq_low_hz >= freq_high_hz =>
        {
            Some("Invalid parameters: HLSVD requires rank >= 1, hankel_len >= 4, and finite freq_low_hz < freq_high_hz".into())
        }
        _ => None,
    }
}

fn validate_reference_1d(
    observed: f64,
    target: f64,
    sf_mhz: Option<f64>,
    carrier_ppm: Option<f64>,
) -> Option<String> {
    if !observed.is_finite()
        || !target.is_finite()
        || sf_mhz.is_some_and(|v| !v.is_finite() || v <= 0.0)
        || carrier_ppm.is_some_and(|v| !v.is_finite())
    {
        return Some(
            "Invalid parameters: reference shifts and carrier_ppm must be finite, and sf_mhz must be finite and > 0"
                .into(),
        );
    }
    None
}

fn validate_auto_ref(solvent: &str, search_window_ppm: f64) -> Option<String> {
    if !search_window_ppm.is_finite() || search_window_ppm <= 0.0 {
        return Some(format!(
            "Invalid parameters: search window {search_window_ppm} ppm must be finite and > 0"
        ));
    }
    if parse_solvent_id(solvent).is_none() {
        return Some(format!(
            "Invalid parameters: unrecognized solvent '{solvent}' (try CDCl3, DMSO-d6, D2O, CD3OD, Acetone-d6, C6D6, CD3CN, CD2Cl2, THF-d8, Toluene-d8, TMS, DSS)"
        ));
    }
    None
}

/// Runtime evaluated output value stored per graph node (zero-copy `Arc` sharing).
#[derive(Debug, Clone)]
pub enum NodeOutput {
    D1(Arc<Signal1D>),
    D2(Arc<Signal2D>),
    Peaks(Arc<PeakList>),
    Deconvolution(Arc<DeconvResult>),
    Multiplets(Arc<MultipletReport>),
    Dynamics(Arc<DynamicsFitResult>),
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
        view_mode: Plot2DMode,
        contour_levels: usize,
        contour_factor: f64,
        contour_floor_pct: f64,
        show_projections: bool,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorkflowPreset {
    EthanolIntegration,
    QnmrMixture,
    EthanolDenoiseCompare,
    PhaseAndBaseline,
    Cosy2D,
    StatesTppi2D,
    DynamicsPseudo2D,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn variant_index(node: &NmrNode) -> usize {
        match node {
            NmrNode::Synthetic1D { .. } => 0,
            NmrNode::Synthetic2DCosy { .. } => 1,
            NmrNode::SyntheticPseudo2D { .. } => 2,
            NmrNode::LoadedDataset1D { .. } => 3,
            NmrNode::LoadedDataset2D { .. } => 4,
            NmrNode::RemoveDigitalFilter { .. } => 5,
            NmrNode::DcOffset { .. } => 6,
            NmrNode::Apodization { .. } => 7,
            NmrNode::ZeroFill { .. } => 8,
            NmrNode::LinearPrediction { .. } => 9,
            NmrNode::SolventSuppress { .. } => 10,
            NmrNode::WaveletDenoise { .. } => 11,
            NmrNode::CadzowDenoise { .. } => 12,
            NmrNode::SavitzkyGolay { .. } => 13,
            NmrNode::NusReconstruct { .. } => 14,
            NmrNode::Fft1D { .. } => 15,
            NmrNode::Ifft1D => 16,
            NmrNode::HilbertTransform { .. } => 17,
            NmrNode::PhaseCorrect { .. } => 18,
            NmrNode::BaselineCorrect { .. } => 19,
            NmrNode::AutoReference1D { .. } => 20,
            NmrNode::Fft2D { .. } => 21,
            NmrNode::Reference1D { .. } => 22,
            NmrNode::Trace2D { .. } => 23,
            NmrNode::PeakPick { .. } => 24,
            NmrNode::Deconvolve1D { .. } => 25,
            NmrNode::MultipletAnalyze { .. } => 26,
            NmrNode::CompareSpectra { .. } => 27,
            NmrNode::CompareMetrics { .. } => 28,
            NmrNode::DynamicsFit { .. } => 29,
            NmrNode::SpectrumPlot1D { .. } => 30,
            NmrNode::HeatmapPlot2D { .. } => 31,
        }
    }

    #[test]
    fn palette_descriptors_create_valid_nodes_with_matching_titles() {
        assert_eq!(PALETTE_NODES.len(), 30);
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

        let mut seen = [false; 32];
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

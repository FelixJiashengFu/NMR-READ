//! Core NMR data structures, spectral coordinate axes, peak models, solvent/impurity
//! reference library, analysis outputs, and quality metrics.

pub mod analysis;
pub mod metrics;
pub mod peaks;
pub mod qnmr;
pub use qnmr::{QnmrAudit, QnmrBudget, QnmrMethod, QnmrOptions, QnmrSignal, QnmrWindow};
pub mod signal;
pub mod solvents;
#[cfg(test)]
pub(crate) mod test_serde;

pub use analysis::{
    AnalyticalReport, ContourLevel, ContourSet, DecayFitCurve, DeconvResult, DosySpectrum2D,
    DynamicsFitResult, DynamicsModel, FittedPeak, JCoupling, JournalFormat, JournalStyle,
    LineshapeKind, Multiplet, MultipletReport, Peak2D, QnmrAnalyte, QnmrResult, QnmrStandard,
    QnmrWarning, ReportFormat, SvgOptions, SvgTheme,
};
pub use metrics::{QualityMetrics, compute_metrics, estimate_noise_sigma};
pub use peaks::{IntegralRegion, Peak, PeakList};
pub use signal::{
    AcquisitionParams, AxisMeta, Domain, DosySequence, HyperComplex2D, HyperComplex4Quad,
    NmrFormat, Pseudo2DAxis, Pseudo2DAxisKind, QuadratureMode, Signal1D, Signal2D, SignalSet,
};
pub use solvents::{
    CompoundPeak, CompoundSignature, ImpurityPeak, Nucleus, OverlapWarning, ResidualPeak,
    ScreenMatch, SolventId, default_compound_library, gyromagnetic_ratio, impurity_peaks,
    parse_solvent_id, primary_reference_ppm, residual_solvent_peaks,
};

//! Shared data models for spectral deconvolution (GSD/LM), automated multiplet
//! analysis & journal reporting, quantitative NMR (qNMR), 2D contours & cross-peaks,
//! pseudo-2D relaxation/diffusion dynamics, vector SVG export, and analytical reports.

use crate::peaks::{IntegralRegion, Peak};
use crate::solvents::{OverlapWarning, ScreenMatch};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::f64::consts::{LN_2, PI};

/// Parametric peak lineshape model for spectral deconvolution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum LineshapeKind {
    Lorentzian,
    Gaussian,
    #[default]
    PseudoVoigt,
}

/// Single deconvoluted spectral line fitted by Levenberg-Marquardt optimization.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FittedPeak {
    /// Peak center in ppm.
    pub ppm: f64,
    /// Peak center relative to carrier in Hz.
    pub hz: f64,
    /// Peak amplitude (height at center).
    pub height: f64,
    /// Full width at half maximum in ppm.
    pub fwhm_ppm: f64,
    /// Full width at half maximum in Hz.
    pub fwhm_hz: f64,
    /// Lorentzian mixing weight `η ∈ [0, 1]` (`1.0` = pure Lorentzian, `0.0` = pure Gaussian).
    pub lorentzian_fraction: f64,
    /// Analytical integrated area under the component curve (`ppm * intensity`).
    pub area: f64,
    /// Parametric lineshape family.
    pub kind: LineshapeKind,
    /// `true` when detected as an overlapping inflection shoulder.
    #[serde(default)]
    pub is_shoulder: bool,
    /// `true` when flagged as abnormally broad relative to median linewidth.
    #[serde(default)]
    pub is_broad: bool,
    /// Optional assignment or impurity label.
    #[serde(default)]
    pub label: Option<String>,
}

impl FittedPeak {
    /// Analytical integrated area `∫ V(x) dx` for a Pseudo-Voigt component with
    /// height `h`, full width at half maximum `fwhm`, and Lorentzian fraction `eta ∈ [0, 1]`.
    pub fn analytical_area(height: f64, fwhm: f64, eta: f64) -> f64 {
        let eta = eta.clamp(0.0, 1.0);
        let lorentz_factor = 0.5 * PI;
        let gauss_factor = (PI / (4.0 * LN_2)).sqrt();
        height * fwhm.abs() * (eta * lorentz_factor + (1.0 - eta) * gauss_factor)
    }

    /// Evaluate this fitted peak's lineshape at chemical shift `ppm`.
    pub fn evaluate_at_ppm(&self, ppm: f64) -> f64 {
        let fwhm = self.fwhm_ppm.abs();
        if fwhm <= 0.0 || !fwhm.is_finite() {
            return 0.0;
        }
        let u = 2.0 * (ppm - self.ppm) / fwhm;
        let u2 = u * u;
        let eta = match self.kind {
            LineshapeKind::Lorentzian => 1.0,
            LineshapeKind::Gaussian => 0.0,
            LineshapeKind::PseudoVoigt => self.lorentzian_fraction.clamp(0.0, 1.0),
        };
        let l0 = 1.0 / (1.0 + u2);
        let g0 = (-LN_2 * u2).exp();
        self.height * (eta * l0 + (1.0 - eta) * g0)
    }
}

/// Complete Global Spectral Deconvolution (GSD) + nonlinear multi-peak fitting output.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct DeconvResult {
    pub peaks: Vec<FittedPeak>,
    /// Reconstructed sum of all fitted components evaluated on the spectrum grid.
    pub sum_curve: Vec<f64>,
    /// Residual trace `observed - sum_curve`.
    pub residual: Vec<f64>,
    /// Coefficient of determination `R² = 1 - RSS / TSS`.
    pub r_squared: f64,
    /// Root Mean Square Error across evaluated points.
    pub rmse: f64,
    /// Reduced chi-squared `RSS / ((M - P) * σ²)`.
    pub reduced_chi2: f64,
    /// Total Levenberg-Marquardt iterations executed across clusters.
    pub iterations: usize,
}

/// Scalar `J`-coupling entry extracted from an inverted splitting tree.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JCoupling {
    /// Coupling constant in Hz.
    pub j_hz: f64,
    /// Multiplicity letter for this coupling group (`"d"`, `"t"`, `"q"`, `"quint"`, ...).
    pub multiplicity: String,
    /// Number of equivalent coupled spins (`1` for `d`, `2` for `t`, `3` for `q`, ...).
    pub count: usize,
}

/// Automatically or interactively analyzed NMR multiplet.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Multiplet {
    /// Centroid chemical shift in ppm.
    pub center_ppm: f64,
    /// Downfield (left) multiplet bound in ppm.
    pub ppm_high: f64,
    /// Upfield (right) multiplet bound in ppm.
    pub ppm_low: f64,
    /// Multiplicity code (`"s"`, `"d"`, `"t"`, `"q"`, `"quint"`, `"dd"`, `"dt"`, `"td"`, `"ddd"`, `"br s"`, `"m"`, ...).
    pub multiplicity: String,
    /// Extracted scalar couplings sorted descending in Hz.
    pub couplings: Vec<JCoupling>,
    /// Raw integrated area across the multiplet region.
    pub raw_integral: f64,
    /// Normalized proton count relative to reference integral.
    pub normalized_integral: f64,
    /// Component peak centers (ppm) assigned to this multiplet.
    pub peak_ppms: Vec<f64>,
    /// Optional chemical assignment label.
    #[serde(default)]
    pub label: Option<String>,
}

/// Target chemistry journal style for experimental NMR multiplet strings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum JournalStyle {
    /// American Chemical Society (*JACS*, *JOC*, *Org. Lett.*).
    #[default]
    Acs,
    /// Royal Society of Chemistry (*Chem. Sci.*, *OBC*, *Chem. Commun.*).
    Rsc,
    /// Wiley-VCH (*Angew. Chem. Int. Ed.*).
    Angewandte,
    /// Nature Portfolio (*Nature*, *Nat. Chem.*, *Nat. Commun.*).
    Nature,
}

/// Markup encoding for formatted journal multiplet strings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum JournalFormat {
    #[default]
    PlainText,
    Markdown,
    Latex,
}

/// Formatted multiplet characterization block ready for manuscript copy-paste.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MultipletReport {
    pub nucleus: String,
    pub spectrometer_freq_mhz: f64,
    pub solvent: Option<String>,
    pub style: JournalStyle,
    pub format: JournalFormat,
    pub multiplets: Vec<Multiplet>,
    pub text: String,
}

fn default_mass_rel_uncertainty() -> f64 {
    0.002
}

fn default_purity_rel_uncertainty() -> f64 {
    0.001
}

/// Internal standard parameters for quantitative NMR (qNMR) purity / concentration assay.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QnmrStandard {
    pub name: String,
    /// Molar mass in g/mol.
    pub mw_g_mol: f64,
    /// Weighed standard mass in mg.
    pub mass_mg: f64,
    /// Certified purity fraction in `(0.0, 1.0]` (e.g. `0.998` for 99.8%).
    pub purity_fraction: f64,
    /// Number of equivalent protons in the integrated standard resonance.
    pub proton_count: f64,
    /// Integrated area of the standard peak/region.
    pub integral: f64,
    /// Optional linear peak SNR for a configurable quality warning.
    #[serde(default)]
    pub snr: Option<f64>,
    /// Relative weighing uncertainty fraction (default `0.002` = 0.2%).
    #[serde(default = "default_mass_rel_uncertainty")]
    pub mass_rel_uncertainty: f64,
    /// Relative certificate purity uncertainty fraction (default `0.001` = 0.1%).
    #[serde(default = "default_purity_rel_uncertainty")]
    pub purity_rel_uncertainty: f64,
}

/// Analyte region parameters for qNMR quantification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QnmrAnalyte {
    pub name: String,
    /// Molar mass in g/mol.
    pub mw_g_mol: f64,
    /// Weighed sample mass in mg (required for mass-% purity calculation).
    #[serde(default)]
    pub mass_mg: Option<f64>,
    /// Solution volume in mL (required for mM concentration calculation).
    #[serde(default)]
    pub volume_ml: Option<f64>,
    /// Number of equivalent protons in this analyte region.
    pub proton_count: f64,
    /// Integrated area of this analyte region.
    pub integral: f64,
    /// Optional region bounds `[ppm_high, ppm_low]` for impurity overlap auditing.
    #[serde(default)]
    pub ppm_high: Option<f64>,
    #[serde(default)]
    pub ppm_low: Option<f64>,
    /// Optional linear peak SNR for a configurable quality warning.
    #[serde(default)]
    pub snr: Option<f64>,
}

/// Quality-control warning raised during qNMR assay evaluation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QnmrWarning {
    pub code: String,
    pub message: String,
}

/// Quantitative NMR purity and molar concentration calculation output.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct QnmrResult {
    /// Sample purity in weight percent (`0..=100+` %), if analyte mass was supplied.
    pub purity_percent: Option<f64>,
    /// Combined 1σ RSS uncertainty on `purity_percent`.
    pub purity_uncertainty_percent: Option<f64>,
    /// Analyte molar concentration in mM, if solution volume was supplied.
    pub concentration_mm: Option<f64>,
    /// Combined 1σ uncertainty on `concentration_mm`.
    pub concentration_uncertainty_mm: Option<f64>,
    /// Molar ratio `n_analyte / n_standard`.
    pub molar_ratio: f64,
    /// Individual region purity estimates (%) when averaging multiple analyte regions.
    #[serde(default)]
    pub per_region_purity_percent: Vec<f64>,
    /// Relative uncertainty components, absent in earlier report files.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub budget: Option<crate::QnmrBudget>,
    /// Present when computed directly from spectral windows.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audit: Option<crate::QnmrAudit>,
    /// Signal quality and potential impurity overlap warnings.
    #[serde(default)]
    pub warnings: Vec<QnmrWarning>,
}

/// Single iso-amplitude contour level produced by Marching Squares on a 2D spectrum.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContourLevel {
    /// Iso-level amplitude (positive or negative).
    pub value: f64,
    /// `true` for positive polarity, `false` for negative polarity.
    pub positive: bool,
    /// Line segments `([f2_ppm_0, f1_ppm_0], [f2_ppm_1, f1_ppm_1])`.
    pub segments: Vec<([f64; 2], [f64; 2])>,
}

/// Multi-level dual-polarity 2D contour representation.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ContourSet {
    pub levels: Vec<ContourLevel>,
    /// Lowest absolute contour threshold.
    pub base_level: f64,
    /// Geometric spacing ratio between adjacent contour levels (e.g. `1.4` or `sqrt(2)`).
    pub level_factor: f64,
    /// Maximum absolute intensity in the contoured 2D matrix.
    pub max_abs: f64,
}

/// 2D cross-peak with optional integrated volume and assignment label.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Peak2D {
    pub f1_index: f64,
    pub f2_index: f64,
    pub f1_ppm: f64,
    pub f2_ppm: f64,
    pub intensity: f64,
    pub snr: f64,
    #[serde(default)]
    pub volume: Option<f64>,
    #[serde(default)]
    pub label: Option<String>,
}

/// Parametric relaxation or diffusion attenuation model for pseudo-2D series fitting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum DynamicsModel {
    /// `M(t) = M0 * (1 - 2 * a * exp(-t / T1))`
    #[default]
    T1InversionRecovery,
    /// `M(t) = M0 * (1 - exp(-t / T1)) + c`
    T1SaturationRecovery,
    /// `M(t) = M0 * exp(-t / T2) + c`
    T2Cpmg,
    /// Monopolar PGSE/PGSTE Stejskal-Tanner: `I(g) = I0 * exp(-D * (γ σ g δ)^2 (Δ - δ/3))`
    DosyMonopolar,
    /// Bipolar LED (`ledbpgp2s`): `I(g) = I0 * exp(-D * (γ σ g δ)^2 (Δ - δ/3 - τ/2))`
    DosyBipolarLed,
    /// Convection-compensated DSTE bipolar (`dstebpgp3s`)
    DosyDstebpgp3s,
}

/// Nonlinear decay/recovery fit for a single peak or region across a pseudo-2D series.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DecayFitCurve {
    /// Peak chemical shift in ppm.
    pub ppm: f64,
    #[serde(default)]
    pub label: Option<String>,
    /// Independent variable (`t` in seconds for T1/T2, or `b`-factor in `s/m²` for DOSY).
    pub x_values: Vec<f64>,
    /// Observed peak heights or integrals.
    pub y_observed: Vec<f64>,
    /// Fitted model values at `x_values`.
    pub y_fitted: Vec<f64>,
    /// Equilibrium amplitude `M0` / `I0`.
    pub amplitude: f64,
    /// Primary fitted physical constant (`T1` in s, `T2` in s, or `D` in m²/s).
    pub primary_value: f64,
    /// 1σ standard error of `primary_value`.
    pub primary_error: f64,
    /// Secondary parameter (`a` inversion efficiency for T1 IR, or offset `c`).
    #[serde(default)]
    pub secondary_param: Option<f64>,
    pub r_squared: f64,
    pub rmse: f64,
}

/// Collection of fitted dynamics curves for a pseudo-2D experiment.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DynamicsFitResult {
    pub model: DynamicsModel,
    /// Physical unit of `primary_value` (`"s"` for T1/T2, `"m^2/s"` for DOSY).
    pub primary_unit: String,
    pub curves: Vec<DecayFitCurve>,
}

/// Reconstructed 2D HR-DOSY pseudo-spectrum (`rows` `log10(D)` bins × `cols` F2 ppm bins).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct DosySpectrum2D {
    pub rows: usize,
    pub cols: usize,
    /// Row-major non-negative intensity grid (`rows * cols`).
    pub matrix: Vec<f64>,
    /// Direct-dimension chemical shift axis in ppm (`len == cols`).
    pub f2_ppm: Vec<f64>,
    /// Indirect-dimension `log10(D [m²/s])` axis (`len == rows`, e.g. `-11.0..=-8.0`).
    pub log10_d_axis: Vec<f64>,
}

/// Visual color theme for publication vector SVG exports.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum SvgTheme {
    #[default]
    Light,
    Dark,
}

/// Configuration for publication-grade vector SVG spectrum export.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SvgOptions {
    /// Physical width in millimeters (default `178.0`, ACS double-column figure width).
    pub width_mm: f64,
    /// Physical height in millimeters (default `100.0`).
    pub height_mm: f64,
    pub theme: SvgTheme,
    pub title: Option<String>,
    /// Optional display chemical shift window `(ppm_high, ppm_low)`.
    pub ppm_range: Option<(f64, f64)>,
    pub show_peaks: bool,
    pub show_integrals: bool,
    pub show_multiplets: bool,
    pub show_impurities: bool,
    pub show_grid: bool,
    pub font_size_pt: f64,
    pub line_width_pt: f64,
}

impl Default for SvgOptions {
    fn default() -> Self {
        Self {
            width_mm: 178.0,
            height_mm: 100.0,
            theme: SvgTheme::Light,
            title: None,
            ppm_range: None,
            show_peaks: true,
            show_integrals: true,
            show_multiplets: true,
            show_impurities: false,
            show_grid: false,
            font_size_pt: 8.5,
            line_width_pt: 0.75,
        }
    }
}

/// Output format for self-contained analytical reports.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum ReportFormat {
    #[default]
    Html,
    Markdown,
    Json,
}

/// Structured analytical report combining metadata, peaks, deconvolution, multiplets,
/// qNMR assay, screening/overlap checks, dynamics fits, and embedded SVG markup.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct AnalyticalReport {
    pub title: String,
    pub nucleus: String,
    pub spectrometer_freq_mhz: f64,
    pub solvent: Option<String>,
    pub format_source: String,
    pub metadata: BTreeMap<String, String>,
    #[serde(default)]
    pub peaks: Vec<Peak>,
    #[serde(default)]
    pub integrals: Vec<IntegralRegion>,
    #[serde(default)]
    pub deconv: Option<DeconvResult>,
    #[serde(default)]
    pub multiplets: Option<MultipletReport>,
    #[serde(default)]
    pub qnmr: Option<QnmrResult>,
    #[serde(default)]
    pub screen_matches: Vec<ScreenMatch>,
    #[serde(default)]
    pub overlap_warnings: Vec<OverlapWarning>,
    #[serde(default)]
    pub dynamics: Option<DynamicsFitResult>,
    /// Optional inline publication SVG figure markup.
    #[serde(default)]
    pub svg_markup: Option<String>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fitted_peak_area_and_evaluation_match_analytic_limits() {
        let lorentz = FittedPeak {
            ppm: 4.12,
            hz: 2060.0,
            height: 10.0,
            fwhm_ppm: 0.02,
            fwhm_hz: 10.0,
            lorentzian_fraction: 1.0,
            area: FittedPeak::analytical_area(10.0, 0.02, 1.0),
            kind: LineshapeKind::Lorentzian,
            is_shoulder: false,
            is_broad: false,
            label: None,
        };
        assert!((lorentz.evaluate_at_ppm(4.12) - 10.0).abs() < 1e-12);
        assert!((lorentz.evaluate_at_ppm(4.13) - 5.0).abs() < 1e-12);
        assert!((lorentz.area - 0.1 * PI).abs() < 1e-12);

        let gauss = FittedPeak {
            lorentzian_fraction: 0.0,
            kind: LineshapeKind::Gaussian,
            area: FittedPeak::analytical_area(10.0, 0.02, 0.0),
            ..lorentz
        };
        assert!((gauss.evaluate_at_ppm(4.12) - 10.0).abs() < 1e-12);
        assert!((gauss.evaluate_at_ppm(4.13) - 5.0).abs() < 1e-12);
        assert!((gauss.area - 0.2 * (PI / (4.0 * LN_2)).sqrt()).abs() < 1e-12);
    }

    #[test]
    fn analysis_structs_serde_roundtrip() {
        let report = AnalyticalReport {
            title: "Ethanol 1H".into(),
            nucleus: "1H".into(),
            spectrometer_freq_mhz: 500.0,
            solvent: Some("CDCl3".into()),
            format_source: "Bruker".into(),
            deconv: Some(DeconvResult {
                peaks: vec![FittedPeak {
                    ppm: 3.72,
                    hz: 1860.0,
                    height: 1.0,
                    fwhm_ppm: 0.01,
                    fwhm_hz: 5.0,
                    lorentzian_fraction: 0.85,
                    area: FittedPeak::analytical_area(1.0, 0.01, 0.85),
                    kind: LineshapeKind::PseudoVoigt,
                    is_shoulder: false,
                    is_broad: false,
                    label: Some("CH2".into()),
                }],
                sum_curve: vec![1.0],
                residual: vec![0.0],
                r_squared: 0.999,
                rmse: 1e-4,
                reduced_chi2: 1.02,
                iterations: 12,
            }),
            multiplets: Some(MultipletReport {
                nucleus: "1H".into(),
                spectrometer_freq_mhz: 500.0,
                solvent: Some("CDCl3".into()),
                style: JournalStyle::Acs,
                format: JournalFormat::PlainText,
                multiplets: vec![Multiplet {
                    center_ppm: 3.72,
                    ppm_high: 3.76,
                    ppm_low: 3.68,
                    multiplicity: "q".into(),
                    couplings: vec![JCoupling {
                        j_hz: 7.0,
                        multiplicity: "q".into(),
                        count: 3,
                    }],
                    raw_integral: 200.0,
                    normalized_integral: 2.0,
                    peak_ppms: vec![3.741, 3.727, 3.713, 3.699],
                    label: Some("CH2".into()),
                }],
                text: "1H NMR (500 MHz, CDCl3): δ 3.72 (q, J = 7.0 Hz, 2H).".into(),
            }),
            qnmr: Some(QnmrResult {
                purity_percent: Some(98.7),
                purity_uncertainty_percent: Some(0.4),
                concentration_mm: Some(25.1),
                concentration_uncertainty_mm: Some(0.1),
                molar_ratio: 1.02,
                budget: None,
                audit: None,
                per_region_purity_percent: vec![98.6, 98.8],
                warnings: vec![QnmrWarning {
                    code: "SNR_OK".into(),
                    message: "All signals exceed the selected SNR threshold".into(),
                }],
            }),
            dynamics: Some(DynamicsFitResult {
                model: DynamicsModel::DosyBipolarLed,
                primary_unit: "m^2/s".into(),
                curves: vec![DecayFitCurve {
                    ppm: 3.72,
                    label: Some("EtOH".into()),
                    x_values: vec![0.0, 1e9],
                    y_observed: vec![1.0, 0.3],
                    y_fitted: vec![1.0, 0.301],
                    amplitude: 1.0,
                    primary_value: 1.2e-9,
                    primary_error: 2e-11,
                    secondary_param: None,
                    r_squared: 0.9998,
                    rmse: 1e-3,
                }],
            }),
            ..Default::default()
        };

        let json = crate::test_serde::to_string(&report).unwrap();
        let back: AnalyticalReport = crate::test_serde::from_str(&json).unwrap();
        assert_eq!(report, back);

        let svg_opts = SvgOptions::default();
        let svg_back: SvgOptions =
            crate::test_serde::from_str(&crate::test_serde::to_string(&svg_opts).unwrap()).unwrap();
        assert_eq!(svg_opts, svg_back);

        let contours = ContourSet {
            levels: vec![ContourLevel {
                value: 10.0,
                positive: true,
                segments: vec![([3.7, 1.2], [3.71, 1.21])],
            }],
            base_level: 10.0,
            level_factor: 1.4,
            max_abs: 100.0,
        };
        let c_back: ContourSet =
            crate::test_serde::from_str(&crate::test_serde::to_string(&contours).unwrap()).unwrap();
        assert_eq!(contours, c_back);
    }
}

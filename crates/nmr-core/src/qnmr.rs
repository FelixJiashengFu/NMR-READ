//! Serializable inputs and audit trail for an internal-standard proton qNMR measurement.
use crate::SolventId;
use serde::{Deserialize, Serialize};

/// One resonance of the same analyte. Resolve by label, never by table position.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QnmrSignal {
    pub region: String,
    pub protons: f64,
}

/// Relative standard uncertainties are fractions, e.g. 0.002 means 0.2%.
/// Defaults are example assumptions. A peak SNR proxy is used for absent area terms.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct QnmrOptions {
    pub sample_mass_rel: f64,
    pub volume_rel: f64,
    pub standard_area_rel: Option<f64>,
    pub analyte_area_rel: Option<f64>,
    pub min_snr: f64,
}

impl Default for QnmrOptions {
    fn default() -> Self {
        Self {
            sample_mass_rel: 0.002,
            volume_rel: 0.005,
            standard_area_rel: None,
            analyte_area_rel: None,
            min_snr: 150.0,
        }
    }
}

/// Inputs saved alongside a spectrum's integration regions. Measured areas, SNRs,
/// concentrations and other derived quantities never belong in the workflow.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QnmrMethod {
    pub standard: QnmrSignal,
    pub standard_name: String,
    pub standard_mw_g_mol: f64,
    pub standard_mass_mg: f64,
    pub standard_purity_fraction: f64,
    pub standard_mass_rel: f64,
    pub standard_purity_rel: f64,
    pub analyte_name: String,
    pub analyte_mw_g_mol: f64,
    pub sample_mass_mg: Option<f64>,
    pub volume_ml: Option<f64>,
    pub analyte_regions: Vec<QnmrSignal>,
    /// None skips the reference library when the solvent is unknown.
    pub solvent: Option<SolventId>,
    /// Optional signal-free interval. Otherwise use robust first differences.
    pub noise_ppm: Option<[f64; 2]>,
    #[serde(default)]
    pub options: QnmrOptions,
}

/// Per-window evidence retained for numerical review and export.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QnmrWindow {
    pub label: String,
    pub ppm_high: f64,
    pub ppm_low: f64,
    pub proton_count: f64,
    pub integral: f64,
    pub snr: Option<f64>,
    pub area_rel_uncertainty: f64,
    /// Largest absolute area change on moving both limits one bin inward or
    /// outward. A diagnostic, not a contribution to the uncertainty budget.
    pub limit_sensitivity_percent: Option<f64>,
    /// Absent on the internal standard.
    pub molar_ratio: Option<f64>,
    pub purity_percent: Option<f64>,
    pub concentration_mm: Option<f64>,
}

/// Relative terms for the mean of several signals of a single analyte.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QnmrBudget {
    pub standard_area_rel: f64,
    pub standard_mass_rel: f64,
    pub standard_purity_rel: f64,
    pub sample_mass_rel: Option<f64>,
    pub volume_rel: Option<f64>,
    pub propagated_area_rel: f64,
    pub region_sem_rel: Option<f64>,
    pub region_rsd_percent: Option<f64>,
    /// Larger of propagated integration error and observed regional SEM.
    pub analyte_mean_rel: f64,
}

/// Spectrum-derived evidence. The first window is always the internal standard.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QnmrAudit {
    pub method: QnmrMethod,
    pub spectrum_title: String,
    pub nucleus: String,
    pub points: usize,
    pub bin_width_ppm: f64,
    pub local_baseline: bool,
    pub noise_sigma: Option<f64>,
    pub windows: Vec<QnmrWindow>,
}

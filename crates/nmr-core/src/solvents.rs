//! NMR solvent residual shift database, common laboratory impurity tables,
//! gyromagnetic ratios, and compound spectral signature library.
//!
//! Chemical shifts are sourced strictly from published peer-reviewed compilations:
//! - Fulmer, G. R. et al., *Organometallics* **2010**, *29* (9), 2176–2179 (including erratum).
//! - Gottlieb, H. E.; Kotlyar, V.; Nudelman, A., *J. Org. Chem.* **1997**, *62* (21), 7512–7515.
//! - Wishart, D. S. et al., *J. Biomol. NMR* **1995**, *6*, 135–140 (aqueous DSS referencing / BMRB).

use serde::{Deserialize, Serialize};
use std::borrow::Borrow;

/// Observed NMR nucleus identifier.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Nucleus {
    H1,
    C13,
    F19,
    P31,
    N15,
    H2,
    Li7,
    Other(String),
}

impl Nucleus {
    /// Parse vendor nucleus labels such as `"1H"`, `"H1"`, `"13C"`, `"19F"`, `"31P"`, `"15N"`, `"2H"`, `"D"`, `"7Li"`.
    pub fn parse(raw: &str) -> Self {
        let cleaned = raw
            .trim()
            .trim_matches(|c| c == '<' || c == '>')
            .to_ascii_uppercase();
        match cleaned.as_str() {
            "1H" | "H1" | "H" | "PROTON" => Self::H1,
            "13C" | "C13" | "C" | "CARBON" => Self::C13,
            "19F" | "F19" | "F" | "FLUORINE" => Self::F19,
            "31P" | "P31" | "P" | "PHOSPHORUS" => Self::P31,
            "15N" | "N15" | "N" | "NITROGEN" => Self::N15,
            "2H" | "H2" | "D" | "DEUTERIUM" => Self::H2,
            "7LI" | "LI7" | "LI" => Self::Li7,
            _ => Self::Other(raw.trim().to_string()),
        }
    }

    /// Canonical IUPAC display label (`"1H"`, `"13C"`, ...).
    pub fn label(&self) -> &str {
        match self {
            Self::H1 => "1H",
            Self::C13 => "13C",
            Self::F19 => "19F",
            Self::P31 => "31P",
            Self::N15 => "15N",
            Self::H2 => "2H",
            Self::Li7 => "7Li",
            Self::Other(s) => s.as_str(),
        }
    }

    /// Nuclear gyromagnetic ratio `γ` in `rad s⁻¹ T⁻¹` (CODATA / IUPAC).
    pub fn gyromagnetic_ratio(&self) -> Option<f64> {
        gyromagnetic_ratio(self)
    }
}

/// Nuclear gyromagnetic ratio `γ` in `rad s⁻¹ T⁻¹` (CODATA / IUPAC).
///
/// Accepts either `Nucleus` by value or `&Nucleus` by reference.
pub fn gyromagnetic_ratio<N: Borrow<Nucleus>>(nucleus: N) -> Option<f64> {
    match nucleus.borrow() {
        Nucleus::H1 => Some(2.675_221_874_4e8),
        Nucleus::C13 => Some(6.728_284e7),
        Nucleus::F19 => Some(2.518_148e8),
        Nucleus::P31 => Some(1.083_94e8),
        Nucleus::N15 => Some(-2.712_6e7),
        Nucleus::H2 => Some(4.106_6e7),
        Nucleus::Li7 => Some(1.039_77e8),
        Nucleus::Other(_) => None,
    }
}

/// Standard deuterated NMR solvents and primary internal reference standards.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SolventId {
    CdCl3,
    DmsoD6,
    D2O,
    Cd3Od,
    AcetoneD6,
    C6D6,
    Cd3Cn,
    Cd2Cl2,
    ThfD8,
    TolueneD8,
    Tms,
    Dss,
}

impl SolventId {
    /// All 10 standard deuterated NMR solvents in Fulmer (2010) / Gottlieb (1997).
    pub const ALL_DEUTERATED: [SolventId; 10] = [
        Self::CdCl3,
        Self::DmsoD6,
        Self::D2O,
        Self::Cd3Od,
        Self::AcetoneD6,
        Self::C6D6,
        Self::Cd3Cn,
        Self::Cd2Cl2,
        Self::ThfD8,
        Self::TolueneD8,
    ];

    /// All 10 deuterated solvents plus `TMS` and `DSS`.
    pub const ALL: [SolventId; 12] = [
        Self::CdCl3,
        Self::DmsoD6,
        Self::D2O,
        Self::Cd3Od,
        Self::AcetoneD6,
        Self::C6D6,
        Self::Cd3Cn,
        Self::Cd2Cl2,
        Self::ThfD8,
        Self::TolueneD8,
        Self::Tms,
        Self::Dss,
    ];

    /// Compact ASCII display name (`"CDCl3"`, `"DMSO-d6"`, ...).
    pub fn display_name(self) -> &'static str {
        match self {
            Self::CdCl3 => "CDCl3",
            Self::DmsoD6 => "DMSO-d6",
            Self::D2O => "D2O",
            Self::Cd3Od => "CD3OD",
            Self::AcetoneD6 => "Acetone-d6",
            Self::C6D6 => "C6D6",
            Self::Cd3Cn => "CD3CN",
            Self::Cd2Cl2 => "CD2Cl2",
            Self::ThfD8 => "THF-d8",
            Self::TolueneD8 => "Toluene-d8",
            Self::Tms => "TMS",
            Self::Dss => "DSS",
        }
    }

    /// Publication HTML formula markup (`"CDCl<sub>3</sub>"`, `"DMSO-<i>d</i><sub>6</sub>"`, ...).
    pub fn formula_html(self) -> &'static str {
        match self {
            Self::CdCl3 => "CDCl<sub>3</sub>",
            Self::DmsoD6 => "DMSO-<i>d</i><sub>6</sub>",
            Self::D2O => "D<sub>2</sub>O",
            Self::Cd3Od => "CD<sub>3</sub>OD",
            Self::AcetoneD6 => "acetone-<i>d</i><sub>6</sub>",
            Self::C6D6 => "C<sub>6</sub>D<sub>6</sub>",
            Self::Cd3Cn => "CD<sub>3</sub>CN",
            Self::Cd2Cl2 => "CD<sub>2</sub>Cl<sub>2</sub>",
            Self::ThfD8 => "THF-<i>d</i><sub>8</sub>",
            Self::TolueneD8 => "toluene-<i>d</i><sub>8</sub>",
            Self::Tms => "TMS",
            Self::Dss => "DSS",
        }
    }

    fn matrix_col(self) -> Option<usize> {
        match self {
            Self::CdCl3 => Some(0),
            Self::DmsoD6 => Some(1),
            Self::D2O => Some(2),
            Self::Cd3Od => Some(3),
            Self::AcetoneD6 => Some(4),
            Self::C6D6 => Some(5),
            Self::Cd3Cn => Some(6),
            Self::Cd2Cl2 => Some(7),
            Self::ThfD8 => Some(8),
            Self::TolueneD8 => Some(9),
            Self::Tms | Self::Dss => None,
        }
    }
}

/// Parse Bruker (`<CDCl3>`, `MeOD`, `DMSO`, `H2O+D2O`), Varian (`cdcl3`, `dmso`, `benzene`),
/// JEOL (`CHLOROFORM-D`, `METHANOL-D4`), and IUPAC chemical formulas into a [`SolventId`].
pub fn parse_solvent_id(raw: &str) -> Option<SolventId> {
    let norm: String = raw
        .trim()
        .trim_matches(|c| c == '<' || c == '>' || c == '"' || c == '\'')
        .chars()
        .filter(|c| !matches!(c, ' ' | '-' | '_' | '(' | ')'))
        .collect::<String>()
        .to_ascii_lowercase();

    match norm.as_str() {
        "cdcl3" | "chloroformd" | "chloroformd1" | "deuteriochloroform" | "chcl3d" => {
            Some(SolventId::CdCl3)
        }
        "dmso" | "dmsod6" | "cd32so" | "d6dmso" | "dimethylsulfoxided6" => Some(SolventId::DmsoD6),
        "d2o" | "h2od2o" | "h2o+d2o" | "90%h2o+10%d2o" | "deuteriumoxide" | "waterd2" => {
            Some(SolventId::D2O)
        }
        "cd3od" | "meod" | "meohd4" | "methanold4" | "d4meoh" | "cd4o" => Some(SolventId::Cd3Od),
        "acetone" | "acetoned6" | "cd32co" | "d6acetone" | "cd3cocd3" => Some(SolventId::AcetoneD6),
        "c6d6" | "benzene" | "benzened6" | "d6benzene" => Some(SolventId::C6D6),
        "cd3cn" | "mecn" | "mecnd3" | "acetonitrile" | "acetonitriled3" | "d3mecn" => {
            Some(SolventId::Cd3Cn)
        }
        "cd2cl2" | "dcm" | "dcmd2" | "dichloromethaned2" | "methylenechlorided2" => {
            Some(SolventId::Cd2Cl2)
        }
        "thf" | "thfd8" | "tetrahydrofurand8" | "d8thf" => Some(SolventId::ThfD8),
        "tol" | "toluene" | "toluened8" | "d8toluene" | "c7d8" | "c6d5cd3" => {
            Some(SolventId::TolueneD8)
        }
        "tms" | "tetramethylsilane" => Some(SolventId::Tms),
        "dss" | "dssd6" => Some(SolventId::Dss),
        _ => None,
    }
}

/// Residual undeuterated solvent peak (or internal reference peak).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResidualPeak {
    pub solvent: SolventId,
    pub nucleus: Nucleus,
    pub ppm: f64,
    pub multiplicity: String,
    pub j_hz: Option<f64>,
    pub group: String,
    /// `true` for the primary chemical-shift referencing peak (used by `sref`).
    pub primary: bool,
}

/// Trace laboratory impurity peak in a specific deuterated solvent.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ImpurityPeak {
    pub compound: String,
    pub group: String,
    pub solvent: SolventId,
    pub nucleus: Nucleus,
    pub ppm: f64,
    pub multiplicity: String,
    pub j_hz: Option<f64>,
    /// Approximate relative proton/carbon stoichiometry within the compound.
    pub relative_area: f64,
    /// `true` when extrapolated from CDCl3 fallback rather than directly tabulated in Fulmer/Gottlieb.
    #[serde(default)]
    pub approximate: bool,
}

/// Diagnostic peak belonging to a [`CompoundSignature`] entry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompoundPeak {
    pub ppm: f64,
    pub multiplicity: String,
    pub relative_intensity: f64,
    pub j_hz: Option<f64>,
    pub group: String,
}

/// Spectral signature entry for automated compound / impurity screening (Chenomx/ACD style).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompoundSignature {
    pub id: String,
    pub name: String,
    /// E.g. `"Solvent"`, `"Lab Impurity"`, `"Grease"`, `"Reagent"`, `"Buffer"`, `"Reference"`, `"Metabolite"`.
    pub category: String,
    pub formula: String,
    pub mw_g_mol: Option<f64>,
    pub nucleus: Nucleus,
    pub solvent: SolventId,
    pub peaks: Vec<CompoundPeak>,
}

/// Ranked screening hit comparing a [`CompoundSignature`] against an observed spectrum.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScreenMatch {
    pub compound_id: String,
    pub compound_name: String,
    pub category: String,
    /// Fraction of library diagnostic peaks matched (`0.0..=1.0`).
    pub coverage: f64,
    /// Composite confidence score (`0.0..=1.0`).
    pub score: f64,
    pub matched_peaks: usize,
    pub total_peaks: usize,
    /// Pairs of `(library_ppm, observed_ppm)` for matched diagnostic peaks.
    pub matched_shifts: Vec<(f64, f64)>,
    pub mean_abs_delta_ppm: f64,
}

/// Diagnostic warning flagging a known solvent or impurity resonance overlapping an analyte region.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OverlapWarning {
    pub region_ppm_high: f64,
    pub region_ppm_low: f64,
    pub contaminant_name: String,
    pub contaminant_group: String,
    pub contaminant_ppm: f64,
    pub message: String,
}

fn res_peak(
    solvent: SolventId,
    nucleus: Nucleus,
    ppm: f64,
    mult: &str,
    j_hz: Option<f64>,
    group: &str,
    primary: bool,
) -> ResidualPeak {
    ResidualPeak {
        solvent,
        nucleus,
        ppm,
        multiplicity: mult.to_string(),
        j_hz,
        group: group.to_string(),
        primary,
    }
}

/// Return residual solvent (or reference standard) peaks at 298 K from Fulmer (2010) / Gottlieb (1997) / Wishart (1995).
pub fn residual_solvent_peaks(solvent: SolventId, nucleus: &Nucleus) -> Vec<ResidualPeak> {
    match nucleus {
        Nucleus::H1 => residual_peaks_h1(solvent),
        Nucleus::C13 => residual_peaks_c13(solvent),
        _ => Vec::new(),
    }
}

/// Return the primary referencing chemical shift (ppm) for `sref`, if defined for `(solvent, nucleus)`.
pub fn primary_reference_ppm(solvent: SolventId, nucleus: &Nucleus) -> Option<f64> {
    residual_solvent_peaks(solvent, nucleus)
        .into_iter()
        .find(|p| p.primary)
        .map(|p| p.ppm)
}

fn residual_peaks_h1(solvent: SolventId) -> Vec<ResidualPeak> {
    let n = Nucleus::H1;
    match solvent {
        SolventId::CdCl3 => vec![res_peak(solvent, n, 7.26, "s", None, "CHCl3", true)],
        SolventId::DmsoD6 => vec![res_peak(
            solvent,
            n,
            2.50,
            "quint",
            Some(1.9),
            "CD2HSOCD3",
            true,
        )],
        SolventId::D2O => vec![res_peak(solvent, n, 4.79, "s", None, "HDO", true)],
        SolventId::Cd3Od => vec![
            res_peak(solvent, n.clone(), 3.31, "quint", Some(1.7), "CD2HOD", true),
            res_peak(solvent, n, 4.87, "s", None, "OH/HDO", false),
        ],
        SolventId::AcetoneD6 => vec![res_peak(
            solvent,
            n,
            2.05,
            "quint",
            Some(2.2),
            "CD2HCOCD3",
            true,
        )],
        SolventId::C6D6 => vec![res_peak(solvent, n, 7.16, "s", None, "C6D5H", true)],
        SolventId::Cd3Cn => vec![res_peak(
            solvent,
            n,
            1.94,
            "quint",
            Some(2.5),
            "CD2HCN",
            true,
        )],
        SolventId::Cd2Cl2 => vec![res_peak(solvent, n, 5.32, "t", Some(1.1), "CDHCl2", true)],
        SolventId::ThfD8 => vec![
            res_peak(solvent, n.clone(), 3.58, "m", None, "CH2O", true),
            res_peak(solvent, n, 1.72, "m", None, "CH2", false),
        ],
        SolventId::TolueneD8 => vec![
            res_peak(solvent, n.clone(), 2.08, "quint", Some(2.3), "CD2H", true),
            res_peak(solvent, n.clone(), 6.97, "m", None, "Ar-H (p)", false),
            res_peak(solvent, n.clone(), 7.01, "m", None, "Ar-H (o)", false),
            res_peak(solvent, n, 7.09, "m", None, "Ar-H (m)", false),
        ],
        SolventId::Tms => vec![res_peak(solvent, n, 0.00, "s", None, "Si(CH3)4", true)],
        SolventId::Dss => vec![
            res_peak(solvent, n.clone(), 0.00, "s", None, "Si(CH3)3", true),
            res_peak(solvent, n.clone(), 0.63, "m", None, "SiCH2", false),
            res_peak(solvent, n.clone(), 1.76, "m", None, "CH2", false),
            res_peak(solvent, n, 2.91, "m", None, "CH2SO3", false),
        ],
    }
}

fn residual_peaks_c13(solvent: SolventId) -> Vec<ResidualPeak> {
    let n = Nucleus::C13;
    match solvent {
        SolventId::CdCl3 => vec![res_peak(solvent, n, 77.16, "t", Some(32.0), "CDCl3", true)],
        SolventId::DmsoD6 => vec![res_peak(solvent, n, 39.52, "sept", Some(21.0), "CD3", true)],
        SolventId::D2O => Vec::new(),
        SolventId::Cd3Od => vec![res_peak(solvent, n, 49.00, "sept", Some(21.4), "CD3", true)],
        SolventId::AcetoneD6 => vec![
            res_peak(solvent, n.clone(), 29.84, "sept", Some(19.4), "CD3", true),
            res_peak(solvent, n, 206.26, "m", Some(0.9), "CO", false),
        ],
        SolventId::C6D6 => vec![res_peak(solvent, n, 128.06, "t", Some(24.3), "C6D6", true)],
        SolventId::Cd3Cn => vec![
            res_peak(solvent, n.clone(), 1.32, "sept", Some(21.0), "CD3", false),
            res_peak(solvent, n, 118.26, "m", Some(1.3), "CN", true),
        ],
        SolventId::Cd2Cl2 => vec![res_peak(
            solvent,
            n,
            53.84,
            "quint",
            Some(27.2),
            "CD2Cl2",
            true,
        )],
        SolventId::ThfD8 => vec![
            res_peak(solvent, n.clone(), 67.21, "quint", Some(22.2), "CD2O", true),
            res_peak(solvent, n, 25.31, "quint", Some(20.2), "CD2", false),
        ],
        SolventId::TolueneD8 => vec![
            res_peak(solvent, n.clone(), 20.43, "sept", Some(19.0), "CD3", true),
            res_peak(solvent, n.clone(), 125.13, "t", Some(24.0), "C-para", false),
            res_peak(solvent, n.clone(), 127.96, "t", Some(24.0), "C-meta", false),
            res_peak(
                solvent,
                n.clone(),
                128.87,
                "t",
                Some(23.0),
                "C-ortho",
                false,
            ),
            res_peak(solvent, n, 137.48, "m", Some(0.4), "C-ipso", false),
        ],
        SolventId::Tms => vec![res_peak(solvent, n, 0.00, "s", None, "Si(CH3)4", true)],
        SolventId::Dss => vec![
            res_peak(solvent, n.clone(), 0.0, "s", None, "Si(CH3)3", true),
            res_peak(solvent, n.clone(), 17.6, "s", None, "SiCH2", false),
            res_peak(solvent, n.clone(), 21.8, "s", None, "CH2", false),
            res_peak(solvent, n, 57.0, "s", None, "CH2SO3", false),
        ],
    }
}

struct H1MatrixRow {
    compound: &'static str,
    group: &'static str,
    mult: &'static str,
    j_hz: Option<f64>,
    area: f64,
    /// Order: `[CDCl3, DMSO-d6, D2O, CD3OD, Acetone-d6, C6D6, CD3CN, CD2Cl2, THF-d8, Toluene-d8]`.
    shifts: [Option<f64>; 10],
}

/// Verified Fulmer et al. (2010) Table 1 + Gottlieb et al. (1997) + Wishart (1995) ¹H impurity matrix.
/// Silicone grease in DMSO-d6 uses `-0.06` per the Fulmer 2010 erratum.
const H1_IMPURITY_MATRIX: &[H1MatrixRow] = &[
    H1MatrixRow {
        compound: "H2O",
        group: "OH",
        mult: "s",
        j_hz: None,
        area: 2.0,
        shifts: [
            Some(1.56),
            Some(3.33),
            Some(4.79),
            Some(4.87),
            Some(2.84),
            Some(0.40),
            Some(2.13),
            Some(1.52),
            Some(2.46),
            Some(0.43),
        ],
    },
    H1MatrixRow {
        compound: "Ethyl acetate",
        group: "CH2",
        mult: "q",
        j_hz: Some(7.1),
        area: 2.0,
        shifts: [
            Some(4.12),
            Some(4.03),
            Some(4.14),
            Some(4.09),
            Some(4.03),
            Some(3.89),
            Some(4.06),
            Some(4.08),
            Some(4.04),
            Some(3.87),
        ],
    },
    H1MatrixRow {
        compound: "Ethyl acetate",
        group: "CH3CO",
        mult: "s",
        j_hz: None,
        area: 3.0,
        shifts: [
            Some(2.05),
            Some(1.99),
            Some(2.07),
            Some(2.01),
            Some(1.99),
            Some(1.65),
            Some(1.97),
            Some(2.00),
            Some(1.94),
            Some(1.69),
        ],
    },
    H1MatrixRow {
        compound: "Ethyl acetate",
        group: "CH3",
        mult: "t",
        j_hz: Some(7.1),
        area: 3.0,
        shifts: [
            Some(1.26),
            Some(1.17),
            Some(1.24),
            Some(1.24),
            Some(1.17),
            Some(0.92),
            Some(1.20),
            Some(1.23),
            Some(1.19),
            Some(0.94),
        ],
    },
    H1MatrixRow {
        compound: "Dichloromethane",
        group: "CH2",
        mult: "s",
        j_hz: None,
        area: 2.0,
        shifts: [
            Some(5.30),
            Some(5.76),
            None,
            Some(5.49),
            Some(5.63),
            Some(4.27),
            Some(5.44),
            Some(5.32),
            Some(5.51),
            Some(4.32),
        ],
    },
    H1MatrixRow {
        compound: "Diethyl ether",
        group: "CH2",
        mult: "q",
        j_hz: Some(7.0),
        area: 4.0,
        shifts: [
            Some(3.48),
            Some(3.38),
            Some(3.56),
            Some(3.49),
            Some(3.41),
            Some(3.26),
            Some(3.42),
            Some(3.43),
            Some(3.38),
            Some(3.25),
        ],
    },
    H1MatrixRow {
        compound: "Diethyl ether",
        group: "CH3",
        mult: "t",
        j_hz: Some(7.0),
        area: 6.0,
        shifts: [
            Some(1.21),
            Some(1.09),
            Some(1.17),
            Some(1.18),
            Some(1.11),
            Some(1.11),
            Some(1.12),
            Some(1.15),
            Some(1.12),
            Some(1.10),
        ],
    },
    H1MatrixRow {
        compound: "Acetone",
        group: "CH3",
        mult: "s",
        j_hz: None,
        area: 6.0,
        shifts: [
            Some(2.17),
            Some(2.09),
            Some(2.22),
            Some(2.15),
            Some(2.09),
            Some(1.55),
            Some(2.08),
            Some(2.12),
            Some(2.05),
            Some(1.55),
        ],
    },
    H1MatrixRow {
        compound: "Methanol",
        group: "CH3",
        mult: "s",
        j_hz: None,
        area: 3.0,
        shifts: [
            Some(3.49),
            Some(3.16),
            Some(3.34),
            Some(3.31),
            Some(3.31),
            Some(3.07),
            Some(3.28),
            Some(3.42),
            Some(3.27),
            Some(3.03),
        ],
    },
    H1MatrixRow {
        compound: "Ethanol",
        group: "CH2",
        mult: "q",
        j_hz: Some(7.0),
        area: 2.0,
        shifts: [
            Some(3.72),
            Some(3.44),
            Some(3.65),
            Some(3.60),
            Some(3.57),
            Some(3.34),
            Some(3.54),
            Some(3.66),
            Some(3.51),
            Some(3.36),
        ],
    },
    H1MatrixRow {
        compound: "Ethanol",
        group: "CH3",
        mult: "t",
        j_hz: Some(7.0),
        area: 3.0,
        shifts: [
            Some(1.25),
            Some(1.06),
            Some(1.17),
            Some(1.19),
            Some(1.12),
            Some(0.96),
            Some(1.12),
            Some(1.19),
            Some(1.10),
            Some(0.97),
        ],
    },
    H1MatrixRow {
        compound: "n-Hexane",
        group: "CH2",
        mult: "m",
        j_hz: None,
        area: 8.0,
        shifts: [
            Some(1.26),
            Some(1.25),
            None,
            Some(1.29),
            Some(1.28),
            Some(1.24),
            Some(1.28),
            Some(1.27),
            Some(1.29),
            Some(1.22),
        ],
    },
    H1MatrixRow {
        compound: "n-Hexane",
        group: "CH3",
        mult: "t",
        j_hz: Some(7.0),
        area: 6.0,
        shifts: [
            Some(0.88),
            Some(0.86),
            None,
            Some(0.90),
            Some(0.88),
            Some(0.89),
            Some(0.89),
            Some(0.89),
            Some(0.89),
            Some(0.88),
        ],
    },
    H1MatrixRow {
        compound: "H grease",
        group: "CH2",
        mult: "br s",
        j_hz: None,
        area: 4.0,
        shifts: [
            Some(1.26),
            Some(1.24),
            None,
            Some(1.29),
            Some(1.29),
            Some(1.36),
            Some(1.27),
            Some(1.27),
            Some(1.29),
            Some(1.36),
        ],
    },
    H1MatrixRow {
        compound: "H grease",
        group: "CH3",
        mult: "m",
        j_hz: None,
        area: 1.0,
        shifts: [
            Some(0.86),
            Some(0.85),
            None,
            Some(0.88),
            Some(0.87),
            Some(0.92),
            Some(0.86),
            Some(0.87),
            Some(0.89),
            Some(0.92),
        ],
    },
    H1MatrixRow {
        compound: "Silicone grease",
        group: "Si(CH3)2",
        mult: "s",
        j_hz: None,
        area: 6.0,
        shifts: [
            Some(0.07),
            Some(-0.06),
            None,
            Some(0.10),
            Some(0.13),
            Some(0.29),
            Some(0.08),
            Some(0.09),
            Some(0.11),
            Some(0.26),
        ],
    },
    H1MatrixRow {
        compound: "DMF",
        group: "CHO",
        mult: "s",
        j_hz: None,
        area: 1.0,
        shifts: [
            Some(8.02),
            Some(7.95),
            Some(7.92),
            Some(7.97),
            Some(7.96),
            Some(7.63),
            Some(7.92),
            Some(7.96),
            Some(7.91),
            Some(7.57),
        ],
    },
    H1MatrixRow {
        compound: "DMF",
        group: "CH3 (cis)",
        mult: "s",
        j_hz: None,
        area: 3.0,
        shifts: [
            Some(2.96),
            Some(2.89),
            Some(3.01),
            Some(2.99),
            Some(2.94),
            Some(2.36),
            Some(2.89),
            Some(2.91),
            Some(2.88),
            Some(2.37),
        ],
    },
    H1MatrixRow {
        compound: "DMF",
        group: "CH3 (trans)",
        mult: "s",
        j_hz: None,
        area: 3.0,
        shifts: [
            Some(2.88),
            Some(2.73),
            Some(2.85),
            Some(2.86),
            Some(2.78),
            Some(1.86),
            Some(2.77),
            Some(2.82),
            Some(2.76),
            Some(1.96),
        ],
    },
    H1MatrixRow {
        compound: "THF",
        group: "CH2O",
        mult: "m",
        j_hz: None,
        area: 4.0,
        shifts: [
            Some(3.76),
            Some(3.60),
            Some(3.74),
            Some(3.71),
            Some(3.63),
            Some(3.57),
            Some(3.64),
            Some(3.69),
            Some(3.62),
            Some(3.54),
        ],
    },
    H1MatrixRow {
        compound: "THF",
        group: "CH2",
        mult: "m",
        j_hz: None,
        area: 4.0,
        shifts: [
            Some(1.85),
            Some(1.76),
            Some(1.88),
            Some(1.87),
            Some(1.79),
            Some(1.40),
            Some(1.80),
            Some(1.82),
            Some(1.79),
            Some(1.43),
        ],
    },
    H1MatrixRow {
        compound: "Chloroform",
        group: "CH",
        mult: "s",
        j_hz: None,
        area: 1.0,
        shifts: [
            Some(7.26),
            Some(8.32),
            None,
            Some(7.90),
            Some(8.02),
            Some(6.15),
            Some(7.58),
            Some(7.32),
            Some(7.91),
            Some(6.10),
        ],
    },
    H1MatrixRow {
        compound: "TMS",
        group: "Si(CH3)4",
        mult: "s",
        j_hz: None,
        area: 12.0,
        shifts: [
            Some(0.00),
            Some(0.00),
            None,
            Some(0.00),
            Some(0.00),
            Some(0.00),
            Some(0.00),
            Some(0.00),
            Some(0.00),
            Some(0.00),
        ],
    },
    H1MatrixRow {
        compound: "DSS",
        group: "Si(CH3)3",
        mult: "s",
        j_hz: None,
        area: 9.0,
        shifts: [
            None,
            None,
            Some(0.00),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        ],
    },
    H1MatrixRow {
        compound: "DSS",
        group: "SiCH2",
        mult: "m",
        j_hz: None,
        area: 2.0,
        shifts: [
            None,
            None,
            Some(0.63),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        ],
    },
    H1MatrixRow {
        compound: "DSS",
        group: "CH2",
        mult: "m",
        j_hz: None,
        area: 2.0,
        shifts: [
            None,
            None,
            Some(1.76),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        ],
    },
    H1MatrixRow {
        compound: "DSS",
        group: "CH2SO3",
        mult: "m",
        j_hz: None,
        area: 2.0,
        shifts: [
            None,
            None,
            Some(2.91),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        ],
    },
];

/// Return verified trace impurity peaks for `(solvent, nucleus)`.
///
/// For `13C` entries not directly tabulated for `CD2Cl2`, `THF-d8`, or `Toluene-d8`,
/// CDCl3 reference values are appended with `approximate = true` so overlays stay complete
/// while clearly distinguishing exact tabulated shifts.
pub fn impurity_peaks(solvent: SolventId, nucleus: &Nucleus) -> Vec<ImpurityPeak> {
    match nucleus {
        Nucleus::H1 => impurity_peaks_h1(solvent),
        Nucleus::C13 => impurity_peaks_c13(solvent),
        _ => Vec::new(),
    }
}

fn impurity_peaks_h1(solvent: SolventId) -> Vec<ImpurityPeak> {
    let Some(col) = solvent.matrix_col() else {
        return Vec::new();
    };
    H1_IMPURITY_MATRIX
        .iter()
        .filter_map(|row| {
            row.shifts[col].map(|ppm| ImpurityPeak {
                compound: row.compound.to_string(),
                group: row.group.to_string(),
                solvent,
                nucleus: Nucleus::H1,
                ppm,
                multiplicity: row.mult.to_string(),
                j_hz: row.j_hz,
                relative_area: row.area,
                approximate: false,
            })
        })
        .collect()
}

fn c13_entry(
    solvent: SolventId,
    compound: &str,
    group: &str,
    ppm: f64,
    area: f64,
    approximate: bool,
) -> ImpurityPeak {
    ImpurityPeak {
        compound: compound.to_string(),
        group: group.to_string(),
        solvent,
        nucleus: Nucleus::C13,
        ppm,
        multiplicity: "s".to_string(),
        j_hz: None,
        relative_area: area,
        approximate,
    }
}

type C13Row = (&'static str, &'static str, f64, f64);

const C13_CDCL3: &[C13Row] = &[
    ("Ethyl acetate", "CO", 171.36, 1.0),
    ("Ethyl acetate", "CH2", 60.49, 1.0),
    ("Ethyl acetate", "CH3CO", 21.04, 1.0),
    ("Ethyl acetate", "CH3", 14.19, 1.0),
    ("Dichloromethane", "CH2", 53.52, 1.0),
    ("Diethyl ether", "CH2", 65.91, 2.0),
    ("Diethyl ether", "CH3", 15.20, 2.0),
    ("Acetone", "CO", 207.07, 1.0),
    ("Acetone", "CH3", 30.92, 2.0),
    ("Methanol", "CH3", 50.41, 1.0),
    ("Ethanol", "CH2", 58.28, 1.0),
    ("Ethanol", "CH3", 18.41, 1.0),
    ("n-Hexane", "CH2 (C3,4)", 31.64, 2.0),
    ("n-Hexane", "CH2 (C2,5)", 22.70, 2.0),
    ("n-Hexane", "CH3", 14.14, 2.0),
    ("H grease", "CH2", 29.76, 4.0),
    ("Silicone grease", "Si(CH3)2", 1.19, 2.0),
    ("DMF", "CO", 162.62, 1.0),
    ("DMF", "CH3 (cis)", 36.50, 1.0),
    ("DMF", "CH3 (trans)", 31.45, 1.0),
    ("THF", "CH2O", 67.97, 2.0),
    ("THF", "CH2", 25.62, 2.0),
    ("Chloroform", "CH", 77.36, 1.0),
    ("TMS", "Si(CH3)4", 0.00, 4.0),
];

const C13_DMSO: &[C13Row] = &[
    ("Ethyl acetate", "CO", 170.15, 1.0),
    ("Ethyl acetate", "CH2", 59.73, 1.0),
    ("Ethyl acetate", "CH3CO", 20.59, 1.0),
    ("Ethyl acetate", "CH3", 14.16, 1.0),
    ("Dichloromethane", "CH2", 54.84, 1.0),
    ("Diethyl ether", "CH2", 62.05, 2.0),
    ("Diethyl ether", "CH3", 15.12, 2.0),
    ("Acetone", "CO", 206.31, 1.0),
    ("Acetone", "CH3", 30.56, 2.0),
    ("Methanol", "CH3", 48.59, 1.0),
    ("Ethanol", "CH2", 56.07, 1.0),
    ("Ethanol", "CH3", 18.51, 1.0),
    ("n-Hexane", "CH2 (C3,4)", 30.95, 2.0),
    ("n-Hexane", "CH2 (C2,5)", 22.05, 2.0),
    ("n-Hexane", "CH3", 13.88, 2.0),
    ("H grease", "CH2", 29.20, 4.0),
    ("DMF", "CO", 162.29, 1.0),
    ("DMF", "CH3 (cis)", 35.73, 1.0),
    ("DMF", "CH3 (trans)", 30.73, 1.0),
    ("THF", "CH2O", 67.03, 2.0),
    ("THF", "CH2", 25.14, 2.0),
    ("Chloroform", "CH", 79.16, 1.0),
    ("TMS", "Si(CH3)4", 0.00, 4.0),
];

const C13_CD3OD: &[C13Row] = &[
    ("Ethyl acetate", "CO", 172.10, 1.0),
    ("Ethyl acetate", "CH2", 61.16, 1.0),
    ("Ethyl acetate", "CH3CO", 20.73, 1.0),
    ("Ethyl acetate", "CH3", 14.36, 1.0),
    ("Dichloromethane", "CH2", 54.78, 1.0),
    ("Diethyl ether", "CH2", 66.42, 2.0),
    ("Diethyl ether", "CH3", 14.77, 2.0),
    ("Acetone", "CO", 209.67, 1.0),
    ("Acetone", "CH3", 30.67, 2.0),
    ("Methanol", "CH3", 49.86, 1.0),
    ("Ethanol", "CH2", 59.68, 1.0),
    ("Ethanol", "CH3", 18.11, 1.0),
    ("DMF", "CO", 164.67, 1.0),
    ("THF", "CH2O", 68.83, 2.0),
    ("THF", "CH2", 26.48, 2.0),
    ("Chloroform", "CH", 79.44, 1.0),
    ("TMS", "Si(CH3)4", 0.00, 4.0),
];

const C13_D2O: &[C13Row] = &[
    ("Ethyl acetate", "CO", 174.52, 1.0),
    ("Ethyl acetate", "CH2", 62.90, 1.0),
    ("Ethyl acetate", "CH3CO", 20.89, 1.0),
    ("Ethyl acetate", "CH3", 14.15, 1.0),
    ("Dichloromethane", "CH2", 55.32, 1.0),
    ("Diethyl ether", "CH2", 66.88, 2.0),
    ("Diethyl ether", "CH3", 15.46, 2.0),
    ("Acetone", "CO", 215.94, 1.0),
    ("Acetone", "CH3", 30.89, 2.0),
    ("Methanol", "CH3", 49.50, 1.0),
    ("Ethanol", "CH2", 58.05, 1.0),
    ("Ethanol", "CH3", 17.47, 1.0),
    ("DMF", "CO", 165.53, 1.0),
    ("DSS", "Si(CH3)3", 0.0, 3.0),
    ("DSS", "SiCH2", 17.6, 1.0),
    ("DSS", "CH2", 21.8, 1.0),
    ("DSS", "CH2SO3", 57.0, 1.0),
];

const C13_ACETONE: &[C13Row] = &[
    ("Ethyl acetate", "CO", 170.45, 1.0),
    ("Ethyl acetate", "CH2", 60.03, 1.0),
    ("Ethyl acetate", "CH3CO", 20.53, 1.0),
    ("Ethyl acetate", "CH3", 14.28, 1.0),
    ("Dichloromethane", "CH2", 54.95, 1.0),
    ("Diethyl ether", "CH2", 66.12, 2.0),
    ("Diethyl ether", "CH3", 15.78, 2.0),
    ("Acetone", "CO", 205.87, 1.0),
    ("Acetone", "CH3", 30.60, 2.0),
    ("Methanol", "CH3", 49.77, 1.0),
    ("Ethanol", "CH2", 57.72, 1.0),
    ("Ethanol", "CH3", 18.89, 1.0),
    ("Silicone grease", "Si(CH3)2", 1.40, 2.0),
    ("Chloroform", "CH", 79.19, 1.0),
    ("TMS", "Si(CH3)4", 0.00, 4.0),
];

const C13_C6D6: &[C13Row] = &[
    ("Ethyl acetate", "CO", 169.34, 1.0),
    ("Ethyl acetate", "CH2", 59.58, 1.0),
    ("Ethyl acetate", "CH3CO", 20.52, 1.0),
    ("Ethyl acetate", "CH3", 14.24, 1.0),
    ("Dichloromethane", "CH2", 53.46, 1.0),
    ("Diethyl ether", "CH2", 65.94, 2.0),
    ("Diethyl ether", "CH3", 15.46, 2.0),
    ("Acetone", "CO", 204.43, 1.0),
    ("Acetone", "CH3", 30.14, 2.0),
    ("Methanol", "CH3", 49.97, 1.0),
    ("Ethanol", "CH2", 57.86, 1.0),
    ("Ethanol", "CH3", 18.72, 1.0),
    ("TMS", "Si(CH3)4", 0.00, 4.0),
];

const C13_CD3CN: &[C13Row] = &[
    ("Ethyl acetate", "CO", 170.83, 1.0),
    ("Ethyl acetate", "CH2", 60.33, 1.0),
    ("Ethyl acetate", "CH3CO", 20.31, 1.0),
    ("Ethyl acetate", "CH3", 14.15, 1.0),
    ("Dichloromethane", "CH2", 55.32, 1.0),
    ("Diethyl ether", "CH2", 66.32, 2.0),
    ("Diethyl ether", "CH3", 15.63, 2.0),
    ("Acetone", "CO", 207.43, 1.0),
    ("Acetone", "CH3", 30.91, 2.0),
    ("Methanol", "CH3", 49.90, 1.0),
    ("Ethanol", "CH2", 57.96, 1.0),
    ("Ethanol", "CH3", 18.80, 1.0),
    ("TMS", "Si(CH3)4", 0.00, 4.0),
];

const C13_CD2CL2: &[C13Row] = &[
    ("Dichloromethane", "CH2", 53.84, 1.0),
    ("Ethanol", "CH2", 58.57, 1.0),
    ("Ethanol", "CH3", 18.69, 1.0),
    ("Silicone grease", "Si(CH3)2", 1.22, 2.0),
    ("TMS", "Si(CH3)4", 0.00, 4.0),
];

const C13_THFD8: &[C13Row] = &[
    ("Ethanol", "CH2", 57.60, 1.0),
    ("Ethanol", "CH3", 18.90, 1.0),
    ("Silicone grease", "Si(CH3)2", 1.20, 2.0),
    ("TMS", "Si(CH3)4", 0.00, 4.0),
];

const C13_TOLD8: &[C13Row] = &[
    ("Ethanol", "CH2", 57.81, 1.0),
    ("Ethanol", "CH3", 18.78, 1.0),
    ("Silicone grease", "Si(CH3)2", 1.37, 2.0),
    ("TMS", "Si(CH3)4", 0.00, 4.0),
];

fn c13_exact_rows(solvent: SolventId) -> &'static [C13Row] {
    match solvent {
        SolventId::CdCl3 => C13_CDCL3,
        SolventId::DmsoD6 => C13_DMSO,
        SolventId::Cd3Od => C13_CD3OD,
        SolventId::D2O => C13_D2O,
        SolventId::AcetoneD6 => C13_ACETONE,
        SolventId::C6D6 => C13_C6D6,
        SolventId::Cd3Cn => C13_CD3CN,
        SolventId::Cd2Cl2 => C13_CD2CL2,
        SolventId::ThfD8 => C13_THFD8,
        SolventId::TolueneD8 => C13_TOLD8,
        SolventId::Tms | SolventId::Dss => &[],
    }
}

fn impurity_peaks_c13(solvent: SolventId) -> Vec<ImpurityPeak> {
    let exact = c13_exact_rows(solvent);
    let mut out: Vec<ImpurityPeak> = exact
        .iter()
        .map(|&(c, g, ppm, area)| c13_entry(solvent, c, g, ppm, area, false))
        .collect();
    if matches!(
        solvent,
        SolventId::Cd2Cl2 | SolventId::ThfD8 | SolventId::TolueneD8
    ) {
        for &(c, g, ppm, area) in C13_CDCL3 {
            if !exact.iter().any(|&(ec, eg, _, _)| ec == c && eg == g) {
                out.push(c13_entry(solvent, c, g, ppm, area, true));
            }
        }
    }
    out
}

fn cpeak(ppm: f64, mult: &str, rel: f64, j_hz: Option<f64>, group: &str) -> CompoundPeak {
    CompoundPeak {
        ppm,
        multiplicity: mult.to_string(),
        relative_intensity: rel,
        j_hz,
        group: group.to_string(),
    }
}

fn sig(
    id: &str,
    name: &str,
    category: &str,
    formula: &str,
    mw_g_mol: Option<f64>,
    solvent: SolventId,
    peaks: Vec<CompoundPeak>,
) -> CompoundSignature {
    CompoundSignature {
        id: id.to_string(),
        name: name.to_string(),
        category: category.to_string(),
        formula: formula.to_string(),
        mw_g_mol,
        nucleus: Nucleus::H1,
        solvent,
        peaks,
    }
}

/// Build the built-in ~44-compound ¹H spectral signature library for screening and overlap checks,
/// using exact solvent-specific Fulmer (2010) shifts for the 15 core solvents/impurities plus
/// common reagents, qNMR internal standards, buffers, and aqueous/organic metabolites.
pub fn default_compound_library(solvent: SolventId) -> Vec<CompoundSignature> {
    let mut lib = core_impurity_signatures(solvent);
    lib.extend(extra_solvent_reagent_signatures(solvent));
    lib.extend(buffer_standard_metabolite_signatures(solvent));
    lib
}

fn core_impurity_signatures(solvent: SolventId) -> Vec<CompoundSignature> {
    let meta: &[(&str, &str, &str, &str, Option<f64>)] = &[
        ("h2o", "H2O", "Lab Impurity", "H2O", Some(18.02)),
        ("etoac", "Ethyl acetate", "Solvent", "C4H8O2", Some(88.11)),
        ("dcm", "Dichloromethane", "Solvent", "CH2Cl2", Some(84.93)),
        ("et2o", "Diethyl ether", "Solvent", "C4H10O", Some(74.12)),
        ("acetone", "Acetone", "Solvent", "C3H6O", Some(58.08)),
        ("meoh", "Methanol", "Solvent", "CH4O", Some(32.04)),
        ("etoh", "Ethanol", "Solvent", "C2H6O", Some(46.07)),
        ("hexane", "n-Hexane", "Solvent", "C6H14", Some(86.18)),
        ("h_grease", "H grease", "Grease", "CnH2n+2", None),
        (
            "silicone_grease",
            "Silicone grease",
            "Grease",
            "(C2H6OSi)n",
            None,
        ),
        ("dmf", "DMF", "Solvent", "C3H7NO", Some(73.09)),
        ("thf", "THF", "Solvent", "C4H8O", Some(72.11)),
        ("chcl3", "Chloroform", "Solvent", "CHCl3", Some(119.38)),
        ("tms", "TMS", "Reference", "C4H12Si", Some(88.22)),
        ("dss", "DSS", "Reference", "C6H15NaO3SSi", Some(218.32)),
    ];
    let peaks = impurity_peaks_h1(solvent);
    let mut out = Vec::new();
    for &(id, name, cat, formula, mw) in meta {
        let grouped: Vec<CompoundPeak> = peaks
            .iter()
            .filter(|p| p.compound == name)
            .map(|p| cpeak(p.ppm, &p.multiplicity, p.relative_area, p.j_hz, &p.group))
            .collect();
        if !grouped.is_empty() {
            out.push(sig(id, name, cat, formula, mw, solvent, grouped));
        }
    }
    out
}

struct StaticPeakSpec {
    cdcl3_ppm: f64,
    dmso_ppm: Option<f64>,
    d2o_ppm: Option<f64>,
    mult: &'static str,
    rel: f64,
    j_hz: Option<f64>,
    group: &'static str,
}

struct StaticCompoundSpec {
    id: &'static str,
    name: &'static str,
    category: &'static str,
    formula: &'static str,
    mw_g_mol: Option<f64>,
    peaks: &'static [StaticPeakSpec],
}

const fn pk(
    cdcl3_ppm: f64,
    dmso_ppm: Option<f64>,
    d2o_ppm: Option<f64>,
    mult: &'static str,
    rel: f64,
    j_hz: Option<f64>,
    group: &'static str,
) -> StaticPeakSpec {
    StaticPeakSpec {
        cdcl3_ppm,
        dmso_ppm,
        d2o_ppm,
        mult,
        rel,
        j_hz,
        group,
    }
}

const EXTRA_SOLVENT_REAGENT_SPECS: &[StaticCompoundSpec] = &[
    StaticCompoundSpec {
        id: "mecn",
        name: "Acetonitrile",
        category: "Solvent",
        formula: "C2H3N",
        mw_g_mol: Some(41.05),
        peaks: &[pk(2.10, Some(2.07), Some(2.06), "s", 3.0, None, "CH3")],
    },
    StaticCompoundSpec {
        id: "benzene",
        name: "Benzene",
        category: "Solvent",
        formula: "C6H6",
        mw_g_mol: Some(78.11),
        peaks: &[pk(7.36, Some(7.37), None, "s", 6.0, None, "Ar-H")],
    },
    StaticCompoundSpec {
        id: "toluene",
        name: "Toluene",
        category: "Solvent",
        formula: "C7H8",
        mw_g_mol: Some(92.14),
        peaks: &[
            pk(7.25, Some(7.25), None, "m", 2.0, None, "Ar-H (m)"),
            pk(7.17, Some(7.18), None, "m", 3.0, None, "Ar-H (o,p)"),
            pk(2.36, Some(2.30), None, "s", 3.0, None, "CH3"),
        ],
    },
    StaticCompoundSpec {
        id: "dioxane",
        name: "1,4-Dioxane",
        category: "Solvent",
        formula: "C4H8O2",
        mw_g_mol: Some(88.11),
        peaks: &[pk(3.71, Some(3.57), Some(3.75), "s", 8.0, None, "CH2")],
    },
    StaticCompoundSpec {
        id: "pentane",
        name: "n-Pentane",
        category: "Solvent",
        formula: "C5H12",
        mw_g_mol: Some(72.15),
        peaks: &[
            pk(1.27, None, None, "m", 6.0, None, "CH2"),
            pk(0.88, None, None, "t", 6.0, Some(7.0), "CH3"),
        ],
    },
    StaticCompoundSpec {
        id: "cyclohexane",
        name: "Cyclohexane",
        category: "Solvent",
        formula: "C6H12",
        mw_g_mol: Some(84.16),
        peaks: &[pk(1.43, Some(1.40), None, "s", 12.0, None, "CH2")],
    },
    StaticCompoundSpec {
        id: "iproh",
        name: "2-Propanol",
        category: "Solvent",
        formula: "C3H8O",
        mw_g_mol: Some(60.10),
        peaks: &[
            pk(4.04, Some(3.78), Some(4.02), "sept", 1.0, Some(6.1), "CH"),
            pk(1.22, Some(1.04), Some(1.17), "d", 6.0, Some(6.1), "CH3"),
        ],
    },
    StaticCompoundSpec {
        id: "tbuoh",
        name: "tert-Butanol",
        category: "Solvent",
        formula: "C4H10O",
        mw_g_mol: Some(74.12),
        peaks: &[pk(1.28, Some(1.11), Some(1.24), "s", 9.0, None, "CH3")],
    },
    StaticCompoundSpec {
        id: "acoh",
        name: "Acetic acid",
        category: "Reagent",
        formula: "C2H4O2",
        mw_g_mol: Some(60.05),
        peaks: &[pk(2.10, Some(1.91), Some(2.08), "s", 3.0, None, "CH3")],
    },
    StaticCompoundSpec {
        id: "tea",
        name: "Triethylamine",
        category: "Reagent",
        formula: "C6H15N",
        mw_g_mol: Some(101.19),
        peaks: &[
            pk(2.53, Some(2.43), None, "q", 6.0, Some(7.2), "CH2"),
            pk(1.03, Some(0.93), None, "t", 9.0, Some(7.2), "CH3"),
        ],
    },
    StaticCompoundSpec {
        id: "pyridine",
        name: "Pyridine",
        category: "Reagent",
        formula: "C5H5N",
        mw_g_mol: Some(79.10),
        peaks: &[
            pk(8.62, Some(8.58), None, "m", 2.0, None, "H2,6"),
            pk(7.68, Some(7.79), None, "m", 1.0, None, "H4"),
            pk(7.29, Some(7.39), None, "m", 2.0, None, "H3,5"),
        ],
    },
    StaticCompoundSpec {
        id: "dmso_imp",
        name: "DMSO",
        category: "Solvent",
        formula: "C2H6OS",
        mw_g_mol: Some(78.13),
        peaks: &[pk(2.62, None, Some(2.71), "s", 6.0, None, "CH3")],
    },
    StaticCompoundSpec {
        id: "dce",
        name: "1,2-Dichloroethane",
        category: "Solvent",
        formula: "C2H4Cl2",
        mw_g_mol: Some(98.96),
        peaks: &[pk(3.73, Some(3.90), None, "s", 4.0, None, "CH2")],
    },
    StaticCompoundSpec {
        id: "bht",
        name: "BHT (Stabilizer)",
        category: "Lab Impurity",
        formula: "C15H24O",
        mw_g_mol: Some(220.35),
        peaks: &[
            pk(6.98, None, None, "s", 2.0, None, "Ar-H"),
            pk(5.01, None, None, "s", 1.0, None, "OH"),
            pk(2.27, None, None, "s", 3.0, None, "Ar-CH3"),
            pk(1.43, None, None, "s", 18.0, None, "t-Bu"),
        ],
    },
    StaticCompoundSpec {
        id: "phthalate",
        name: "Phthalate (DEHP)",
        category: "Lab Impurity",
        formula: "C24H38O4",
        mw_g_mol: Some(390.56),
        peaks: &[
            pk(7.71, None, None, "m", 2.0, None, "Ar-H (3,6)"),
            pk(7.53, None, None, "m", 2.0, None, "Ar-H (4,5)"),
            pk(4.22, None, None, "m", 4.0, None, "OCH2"),
        ],
    },
];

// Chemical shift values in ppm (e.g. 3.14, 6.28), not mathematical PI/TAU constants.
#[allow(clippy::approx_constant)]
const BUFFER_STANDARD_METABOLITE_SPECS: &[StaticCompoundSpec] = &[
    StaticCompoundSpec {
        id: "tsp",
        name: "TSP-d4",
        category: "Reference",
        formula: "C6H9D4NaO2Si",
        mw_g_mol: Some(172.27),
        peaks: &[pk(0.00, None, Some(0.00), "s", 9.0, None, "Si(CH3)3")],
    },
    StaticCompoundSpec {
        id: "maleic_acid",
        name: "Maleic acid (qNMR Std)",
        category: "Reference",
        formula: "C4H4O4",
        mw_g_mol: Some(116.07),
        peaks: &[pk(6.35, Some(6.28), Some(6.01), "s", 2.0, None, "CH=CH")],
    },
    StaticCompoundSpec {
        id: "tmb",
        name: "1,3,5-Trimethoxybenzene (qNMR Std)",
        category: "Reference",
        formula: "C9H12O3",
        mw_g_mol: Some(168.19),
        peaks: &[
            pk(6.09, None, None, "s", 3.0, None, "Ar-H"),
            pk(3.77, None, None, "s", 9.0, None, "OCH3"),
        ],
    },
    StaticCompoundSpec {
        id: "dmso2",
        name: "Dimethyl sulfone (qNMR Std)",
        category: "Reference",
        formula: "C2H6O2S",
        mw_g_mol: Some(94.13),
        peaks: &[pk(3.00, None, Some(3.14), "s", 6.0, None, "CH3")],
    },
    StaticCompoundSpec {
        id: "formate",
        name: "Formate / Formic acid",
        category: "Metabolite",
        formula: "CH2O2",
        mw_g_mol: Some(46.03),
        peaks: &[pk(8.02, None, Some(8.45), "s", 1.0, None, "HCOO")],
    },
    StaticCompoundSpec {
        id: "acetate",
        name: "Acetate",
        category: "Metabolite",
        formula: "C2H3O2-",
        mw_g_mol: Some(59.04),
        peaks: &[pk(1.91, None, Some(1.91), "s", 3.0, None, "CH3")],
    },
    StaticCompoundSpec {
        id: "lactate",
        name: "Lactate",
        category: "Metabolite",
        formula: "C3H5O3-",
        mw_g_mol: Some(89.07),
        peaks: &[
            pk(4.10, None, Some(4.10), "q", 1.0, Some(6.9), "CH"),
            pk(1.32, None, Some(1.32), "d", 3.0, Some(6.9), "CH3"),
        ],
    },
    StaticCompoundSpec {
        id: "alanine",
        name: "L-Alanine",
        category: "Metabolite",
        formula: "C3H7NO2",
        mw_g_mol: Some(89.09),
        peaks: &[
            pk(3.77, None, Some(3.77), "q", 1.0, Some(7.2), "CH"),
            pk(1.47, None, Some(1.47), "d", 3.0, Some(7.2), "CH3"),
        ],
    },
    StaticCompoundSpec {
        id: "glycine",
        name: "Glycine",
        category: "Metabolite",
        formula: "C2H5NO2",
        mw_g_mol: Some(75.07),
        peaks: &[pk(3.55, None, Some(3.55), "s", 2.0, None, "CH2")],
    },
    StaticCompoundSpec {
        id: "citrate",
        name: "Citrate",
        category: "Metabolite",
        formula: "C6H5O7^3-",
        mw_g_mol: Some(189.10),
        peaks: &[
            pk(2.66, None, Some(2.66), "d", 2.0, Some(15.2), "CH2a"),
            pk(2.53, None, Some(2.53), "d", 2.0, Some(15.2), "CH2b"),
        ],
    },
    StaticCompoundSpec {
        id: "succinate",
        name: "Succinate",
        category: "Metabolite",
        formula: "C4H4O4^2-",
        mw_g_mol: Some(116.07),
        peaks: &[pk(2.40, None, Some(2.40), "s", 4.0, None, "CH2")],
    },
    StaticCompoundSpec {
        id: "glucose",
        name: "D-Glucose",
        category: "Metabolite",
        formula: "C6H12O6",
        mw_g_mol: Some(180.16),
        peaks: &[
            pk(5.23, None, Some(5.23), "d", 0.36, Some(3.8), "alpha-H1"),
            pk(4.64, None, Some(4.64), "d", 0.64, Some(8.0), "beta-H1"),
            pk(3.89, None, Some(3.89), "m", 1.0, None, "H6"),
            pk(3.46, None, Some(3.46), "m", 2.0, None, "H3,H4,H5"),
            pk(3.24, None, Some(3.24), "dd", 0.64, Some(8.5), "beta-H2"),
        ],
    },
    StaticCompoundSpec {
        id: "tris",
        name: "Tris buffer",
        category: "Buffer",
        formula: "C4H11NO3",
        mw_g_mol: Some(121.14),
        peaks: &[pk(3.72, None, Some(3.72), "s", 6.0, None, "CH2OH")],
    },
    StaticCompoundSpec {
        id: "hepes",
        name: "HEPES buffer",
        category: "Buffer",
        formula: "C8H18N2O4S",
        mw_g_mol: Some(238.30),
        peaks: &[
            pk(3.85, None, Some(3.85), "t", 2.0, Some(5.8), "CH2OH"),
            pk(3.16, None, Some(3.16), "t", 2.0, Some(6.8), "CH2SO3"),
            pk(3.09, None, Some(3.09), "t", 2.0, Some(5.8), "NCH2"),
            pk(2.97, None, Some(2.97), "m", 8.0, None, "piperazine"),
            pk(2.86, None, Some(2.86), "t", 2.0, Some(6.8), "NCH2CH2"),
        ],
    },
];

fn instantiate_specs(specs: &[StaticCompoundSpec], solvent: SolventId) -> Vec<CompoundSignature> {
    specs
        .iter()
        .map(|s| {
            let peaks = s
                .peaks
                .iter()
                .map(|p| {
                    let ppm = match solvent {
                        SolventId::D2O => p.d2o_ppm.unwrap_or(p.cdcl3_ppm),
                        SolventId::DmsoD6 => p.dmso_ppm.unwrap_or(p.cdcl3_ppm),
                        _ => p.cdcl3_ppm,
                    };
                    cpeak(ppm, p.mult, p.rel, p.j_hz, p.group)
                })
                .collect();
            sig(
                s.id, s.name, s.category, s.formula, s.mw_g_mol, solvent, peaks,
            )
        })
        .collect()
}

fn extra_solvent_reagent_signatures(solvent: SolventId) -> Vec<CompoundSignature> {
    instantiate_specs(EXTRA_SOLVENT_REAGENT_SPECS, solvent)
}

fn buffer_standard_metabolite_signatures(solvent: SolventId) -> Vec<CompoundSignature> {
    instantiate_specs(BUFFER_STANDARD_METABOLITE_SPECS, solvent)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_solvent_aliases_vendor_formats() {
        assert_eq!(parse_solvent_id("<CDCl3>"), Some(SolventId::CdCl3));
        assert_eq!(parse_solvent_id("CHLOROFORM-D"), Some(SolventId::CdCl3));
        assert_eq!(parse_solvent_id("DMSO"), Some(SolventId::DmsoD6));
        assert_eq!(parse_solvent_id("(CD3)2SO"), Some(SolventId::DmsoD6));
        assert_eq!(parse_solvent_id("H2O+D2O"), Some(SolventId::D2O));
        assert_eq!(parse_solvent_id("MeOD"), Some(SolventId::Cd3Od));
        assert_eq!(parse_solvent_id("acetone-d6"), Some(SolventId::AcetoneD6));
        assert_eq!(parse_solvent_id("benzene"), Some(SolventId::C6D6));
        assert_eq!(parse_solvent_id("MeCN-d3"), Some(SolventId::Cd3Cn));
        assert_eq!(parse_solvent_id("CD2Cl2"), Some(SolventId::Cd2Cl2));
        assert_eq!(parse_solvent_id("THF-d8"), Some(SolventId::ThfD8));
        assert_eq!(parse_solvent_id("Tol"), Some(SolventId::TolueneD8));
        assert_eq!(parse_solvent_id("TMS"), Some(SolventId::Tms));
        assert_eq!(parse_solvent_id("DSS"), Some(SolventId::Dss));
        assert_eq!(parse_solvent_id("unknown_solvent"), None);
    }

    #[test]
    fn fulmer_2010_residual_shifts_verified() {
        assert_eq!(
            primary_reference_ppm(SolventId::CdCl3, &Nucleus::H1),
            Some(7.26)
        );
        assert_eq!(
            primary_reference_ppm(SolventId::CdCl3, &Nucleus::C13),
            Some(77.16)
        );
        assert_eq!(
            primary_reference_ppm(SolventId::DmsoD6, &Nucleus::H1),
            Some(2.50)
        );
        assert_eq!(
            primary_reference_ppm(SolventId::DmsoD6, &Nucleus::C13),
            Some(39.52)
        );
        assert_eq!(
            primary_reference_ppm(SolventId::Cd3Od, &Nucleus::C13),
            Some(49.00)
        );
        assert_eq!(
            primary_reference_ppm(SolventId::Cd2Cl2, &Nucleus::H1),
            Some(5.32)
        );
        assert_eq!(
            primary_reference_ppm(SolventId::Cd2Cl2, &Nucleus::C13),
            Some(53.84)
        );
        assert_eq!(
            primary_reference_ppm(SolventId::D2O, &Nucleus::H1),
            Some(4.79)
        );
        assert_eq!(primary_reference_ppm(SolventId::D2O, &Nucleus::C13), None);
        assert_eq!(
            primary_reference_ppm(SolventId::Tms, &Nucleus::H1),
            Some(0.0)
        );
        assert_eq!(
            primary_reference_ppm(SolventId::Dss, &Nucleus::C13),
            Some(0.0)
        );
    }

    #[test]
    fn fulmer_2010_impurities_and_erratum_verified() {
        let dmso_h1 = impurity_peaks(SolventId::DmsoD6, &Nucleus::H1);
        let h2o = dmso_h1.iter().find(|p| p.compound == "H2O").unwrap();
        assert_eq!(h2o.ppm, 3.33);
        let sil = dmso_h1
            .iter()
            .find(|p| p.compound == "Silicone grease")
            .unwrap();
        assert_eq!(sil.ppm, -0.06);

        let cdcl3_c13 = impurity_peaks(SolventId::CdCl3, &Nucleus::C13);
        let sil_c = cdcl3_c13
            .iter()
            .find(|p| p.compound == "Silicone grease")
            .unwrap();
        assert_eq!(sil_c.ppm, 1.19);
        assert!(!sil_c.approximate);

        let d2o_h1 = impurity_peaks(SolventId::D2O, &Nucleus::H1);
        let dss_shifts: Vec<f64> = d2o_h1
            .iter()
            .filter(|p| p.compound == "DSS")
            .map(|p| p.ppm)
            .collect();
        assert_eq!(dss_shifts, vec![0.00, 0.63, 1.76, 2.91]);
    }

    #[test]
    fn gyromagnetic_ratios_and_compound_library_complete() {
        let g_h1 = gyromagnetic_ratio(Nucleus::H1).unwrap();
        let g_h1_ref = gyromagnetic_ratio(&Nucleus::H1).unwrap();
        assert!((g_h1 - 2.675_221_874_4e8).abs() < 1.0);
        assert_eq!(g_h1, g_h1_ref);
        assert!(gyromagnetic_ratio(Nucleus::N15).unwrap() < 0.0);
        assert_eq!(gyromagnetic_ratio(Nucleus::Other("195Pt".into())), None);

        let lib_cdcl3 = default_compound_library(SolventId::CdCl3);
        assert!(lib_cdcl3.len() >= 40, "got {} compounds", lib_cdcl3.len());
        let lib_d2o = default_compound_library(SolventId::D2O);
        assert!(lib_d2o.iter().any(|c| c.id == "dss"));
        assert!(lib_d2o.iter().any(|c| c.id == "lactate"));
    }

    #[test]
    fn all_ten_deuterated_solvents_have_h1_and_c13_tables_and_nucleus_parse() {
        assert_eq!(Nucleus::parse("1H"), Nucleus::H1);
        assert_eq!(Nucleus::parse("<13C>"), Nucleus::C13);
        assert_eq!(Nucleus::parse("D"), Nucleus::H2);
        assert_eq!(Nucleus::parse("19F").label(), "19F");
        assert_eq!(Nucleus::parse("31P").label(), "31P");
        assert_eq!(Nucleus::parse("15N").label(), "15N");
        assert_eq!(Nucleus::parse("7Li").label(), "7Li");

        for s in SolventId::ALL_DEUTERATED {
            assert!(!s.display_name().is_empty());
            assert!(!s.formula_html().is_empty());
            assert!(!residual_solvent_peaks(s, &Nucleus::H1).is_empty());
            assert!(!impurity_peaks(s, &Nucleus::H1).is_empty());
            assert!(!impurity_peaks(s, &Nucleus::C13).is_empty());
            if s != SolventId::D2O {
                assert!(!residual_solvent_peaks(s, &Nucleus::C13).is_empty());
            }
        }
        // Check approximate fallback flagging on CD2Cl2 / THF-d8 / Toluene-d8 13C tables
        let thf_c13 = impurity_peaks(SolventId::ThfD8, &Nucleus::C13);
        assert!(
            thf_c13
                .iter()
                .any(|p| p.compound == "Silicone grease" && !p.approximate && p.ppm == 1.20)
        );
        assert!(
            thf_c13
                .iter()
                .any(|p| p.compound == "Acetone" && p.approximate)
        );
    }
}

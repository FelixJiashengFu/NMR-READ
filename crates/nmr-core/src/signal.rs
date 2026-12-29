use num_complex::Complex64;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Physical domain of an NMR signal array.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Domain {
    /// Time-domain Free Induction Decay (FID).
    Time,
    /// Frequency-domain spectrum (after Fourier transform).
    Frequency,
}

/// Source format identifier for provenance and metadata tracking.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum NmrFormat {
    Synthetic,
    Bruker,
    Varian,
    Jeol,
    Spinsolve,
    NmrPipe,
    SparkyUcsf,
    JcampDx,
    NmrMl,
    Csv,
}

/// Spectral axis calibration parameters for one NMR dimension.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AxisMeta {
    /// Nucleus label (e.g. "1H", "13C", "15N").
    pub nucleus: String,
    /// Spectrometer observing frequency in MHz (SFO1 / BF1).
    pub spectrometer_freq_mhz: f64,
    /// Spectral width in Hz.
    pub spectral_width_hz: f64,
    /// Downfield (leftmost) chemical shift edge in ppm (Bruker OFFSET convention), if known.
    pub offset_ppm: Option<f64>,
    /// Carrier/center chemical shift in ppm (fallback when `offset_ppm` is absent).
    pub carrier_ppm: f64,
}

impl Default for AxisMeta {
    fn default() -> Self {
        Self {
            nucleus: "1H".to_string(),
            spectrometer_freq_mhz: 500.0,
            spectral_width_hz: 6000.0,
            offset_ppm: None,
            carrier_ppm: 5.0,
        }
    }
}

impl AxisMeta {
    /// Total spectral width in ppm.
    pub fn sw_ppm(&self) -> f64 {
        if self.spectrometer_freq_mhz > 0.0 {
            self.spectral_width_hz / self.spectrometer_freq_mhz
        } else {
            10.0
        }
    }

    /// Dwell time between consecutive time-domain points in seconds.
    pub fn dwell_time_s(&self) -> f64 {
        if self.spectral_width_hz > 0.0 {
            1.0 / self.spectral_width_hz
        } else {
            1e-4
        }
    }

    /// Left spectral-window edge (highest/downfield ppm), *not* necessarily the
    /// first bin centre: with `offset_ppm == None` it is `carrier + SW/2`, so for
    /// odd `n` the first bin centre sits half a bin below it. Kept unchanged for
    /// extent/origin callers (2D plot extents, NMRPipe `ORIG`).
    pub fn left_ppm(&self) -> f64 {
        self.offset_ppm
            .unwrap_or_else(|| self.carrier_ppm + 0.5 * self.sw_ppm())
    }

    /// Right spectral-window edge (lowest/upfield ppm): `left_ppm() - SW_ppm`.
    pub fn right_ppm(&self) -> f64 {
        self.left_ppm() - self.sw_ppm()
    }

    /// Frequency spacing between adjacent bins of an `n`-point spectrum, Hz.
    ///
    /// Bin-spacing convention (shared by FFT, peak picking and export): an
    /// `n`-bin frequency grid covering spectral width `SW` has spacing
    /// `SW / n`, **not** `SW / (n - 1)`. The latter is the endpoint-inclusive
    /// spacing of a sampled time axis and mislabels FFT bins by up to one bin
    /// at the edges and half a bin at the carrier.
    pub fn bin_width_hz(&self, n: usize) -> f64 {
        if n == 0 {
            0.0
        } else {
            self.spectral_width_hz / n as f64
        }
    }

    /// Frequency spacing between adjacent bins, ppm (`SW_ppm / n`).
    pub fn bin_width_ppm(&self, n: usize) -> f64 {
        if n == 0 {
            0.0
        } else {
            self.sw_ppm() / n as f64
        }
    }

    /// Hz offset (relative to carrier) of bin 0.
    ///
    /// With `offset_ppm == Some` the offset is taken as the first bin centre
    /// (Bruker `OFFSET` / first-point convention), so bin `i` is
    /// `offset - i * SW/n`. Otherwise the grid is carrier-anchored exactly as
    /// produced by the FFT ordering in `nmr-dsp`: bin 0 sits at
    /// `floor(n/2) * SW/n` (the Nyquist bin for even `n`, half a bin inside
    /// the window edge for odd `n`), the carrier bin is exactly 0 Hz, and
    /// spacing is `SW/n`.
    fn bin0_hz(&self, n: usize) -> f64 {
        match self.offset_ppm {
            Some(o) => (o - self.carrier_ppm) * self.spectrometer_freq_mhz,
            None => (n / 2) as f64 * self.bin_width_hz(n),
        }
    }

    /// Frequency (Hz, relative to carrier) at fractional index `idx` of an
    /// `n`-point spectrum in high-to-low (downfield-to-upfield) order.
    /// A single bin (`n == 1`, no offset) is the carrier (0 Hz).
    pub fn hz_at(&self, idx: f64, n: usize) -> f64 {
        if n == 0 {
            0.0
        } else {
            self.bin0_hz(n) - idx * self.bin_width_hz(n)
        }
    }

    /// Chemical shift (ppm) at fractional index `idx` of an `n`-point spectrum.
    pub fn ppm_at(&self, idx: f64, n: usize) -> f64 {
        if n == 0 {
            return self.left_ppm();
        }
        if self.spectrometer_freq_mhz > 0.0 {
            self.carrier_ppm + self.hz_at(idx, n) / self.spectrometer_freq_mhz
        } else {
            // Degenerate calibration (no usable BF): fall back to ppm anchoring.
            let anchor = self.offset_ppm.unwrap_or_else(|| self.left_ppm());
            anchor - idx * self.bin_width_ppm(n)
        }
    }

    /// Chemical shift (ppm) at index `i` for a frequency spectrum of length `n`
    /// stored in standard high-to-low (downfield-to-upfield) plotting order.
    pub fn index_to_ppm(&self, i: usize, n: usize) -> f64 {
        self.ppm_at(i as f64, n)
    }

    /// Frequency (Hz, relative to carrier) at index `i` for a spectrum of length `n`.
    pub fn index_to_hz(&self, i: usize, n: usize) -> f64 {
        self.hz_at(i as f64, n)
    }

    /// Time in seconds at FID sample index `i`.
    pub fn index_to_time_s(&self, i: usize) -> f64 {
        i as f64 * self.dwell_time_s()
    }

    /// Build the full chemical shift axis vector (ppm, descending left-to-right).
    pub fn ppm_axis(&self, n: usize) -> Vec<f64> {
        (0..n).map(|i| self.index_to_ppm(i, n)).collect()
    }

    /// Build the full time axis vector in seconds.
    pub fn time_axis_s(&self, n: usize) -> Vec<f64> {
        (0..n).map(|i| self.index_to_time_s(i)).collect()
    }
}

/// Indirect-dimension quadrature detection / hypercomplex encoding mode
/// (Bruker `FnMODE` / `MC2`, Varian `phase`/`f1coef`, NMRPipe `-yMODE`).
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub enum QuadratureMode {
    /// Mode unspecified (Bruker `FnMODE = 0`).
    #[default]
    Undefined,
    /// Magnitude / non-phase-sensitive mode (Bruker `FnMODE = 1`, `MC2 = 0`).
    Qf,
    /// Bruker sequential quadrature detection (Bruker `FnMODE = 2`, `MC2 = 1`).
    Qseq,
    /// Time-Proportional Phase Incrementation (Bruker `FnMODE = 3`, `MC2 = 2`).
    Tppi,
    /// States-Haberkorn hypercomplex (Bruker `FnMODE = 4`, `MC2 = 3`).
    States,
    /// States-TPPI hypercomplex with `(-1)^k` sign alternation (Bruker `FnMODE = 5`, `MC2 = 4`).
    StatesTppi,
    /// Gradient-selected Echo-Antiecho / Rance-Kay (Bruker `FnMODE = 6`, `MC2 = 5`).
    EchoAntiecho,
    /// Custom 8-element Varian/NMRPipe `f1coef` linear combination `[c0..c7]`.
    Custom([f64; 8]),
}

impl QuadratureMode {
    /// Map Bruker `acqu2s` `FnMODE` integer (`0..=6`) into a [`QuadratureMode`].
    pub fn from_bruker_fnmode(code: i32) -> Self {
        match code {
            1 => Self::Qf,
            2 => Self::Qseq,
            3 => Self::Tppi,
            4 => Self::States,
            5 => Self::StatesTppi,
            6 => Self::EchoAntiecho,
            _ => Self::Undefined,
        }
    }

    /// Map Bruker `proc2s` `MC2` integer (`0..=5`) into a [`QuadratureMode`].
    pub fn from_bruker_mc2(code: i32) -> Self {
        match code {
            0 => Self::Qf,
            1 => Self::Qseq,
            2 => Self::Tppi,
            3 => Self::States,
            4 => Self::StatesTppi,
            5 => Self::EchoAntiecho,
            _ => Self::Undefined,
        }
    }

    /// Default 8-element linear recombination coefficients `[c0..c7]` for paired
    /// hypercomplex modes, defining:
    /// `S_cos = (c0 - i*c1)*S0 + (c2 - i*c3)*S1`,
    /// `S_sin = (c4 - i*c5)*S0 + (c6 - i*c7)*S1`.
    pub fn default_f1_coef(self) -> Option<[f64; 8]> {
        match self {
            Self::States | Self::StatesTppi => Some([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]),
            Self::EchoAntiecho => Some([1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, -1.0]),
            Self::Custom(coefs) => Some(coefs),
            Self::Undefined | Self::Qf | Self::Qseq | Self::Tppi => None,
        }
    }

    /// Returns `true` if pairs must be sign-alternated by `(-1)^k` along indirect increment `k`
    /// prior to standard NMR-ordered F1 FFT (Bruker/Varian States-TPPI).
    pub fn uses_tppi_sign_alt(self) -> bool {
        matches!(self, Self::StatesTppi)
    }

    /// Returns `true` if raw `t1` rows arrive as interleaved hypercomplex pairs `(row 2k, row 2k+1)`.
    pub fn is_hypercomplex_paired(self) -> bool {
        matches!(
            self,
            Self::States | Self::StatesTppi | Self::EchoAntiecho | Self::Custom(_)
        )
    }
}

/// Physical meaning of the arrayed indirect axis in a pseudo-2D NMR experiment.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum Pseudo2DAxisKind {
    /// Variable relaxation/mixing delay in seconds (e.g. Bruker `vdlist`).
    DelayS,
    /// Pulsed-field gradient amplitude in T/m (e.g. Bruker `difflist`, converted from G/cm).
    GradientTm,
    /// Integer loop/echo counter (e.g. Bruker `vclist` for CPMG).
    LoopCount,
    /// User-defined arrayed variable with label/unit.
    Custom(String),
}

/// Stejskal-Tanner pulse sequence geometry for DOSY attenuation (`b`-factor) calculation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum DosySequence {
    /// Monopolar PGSE / PGSTE: `b = (γ σ g δ)^2 (Δ - δ/3)`.
    #[default]
    Monopolar,
    /// Bipolar longitudinal eddy-current delay (`ledbpgp2s`): `b = (γ σ g δ)^2 (Δ - δ/3 - τ/2)`.
    BipolarLed,
    /// Convection-compensated double stimulated echo (`dstebpgp3s`):
    /// `b = (γ σ g · 2 p30)^2 (d20 - 10/3 p30 - 3 d16 - 8 p1)`.
    Dstebpgp3s,
}

fn default_gradient_shape_factor() -> f64 {
    1.0
}

/// Indirect-axis schedule and timing parameters for pseudo-2D dynamics & diffusion datasets.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Pseudo2DAxis {
    pub kind: Pseudo2DAxisKind,
    pub values: Vec<f64>,
    /// Effective gradient pulse duration `δ` in seconds (`P[30]` or `2 * P[30]` for bipolar).
    #[serde(default)]
    pub little_delta_s: Option<f64>,
    /// Diffusion time `Δ` in seconds (`D[20]`).
    #[serde(default)]
    pub big_delta_s: Option<f64>,
    /// Duration per loop (s) for LoopCount, or bipolar inter-gradient delay `τ` in seconds (`D[16] + 2*P[1]`).
    #[serde(default)]
    pub tau_s: Option<f64>,
    /// Gradient pulse shape factor `σ` (`1.0` rect, `0.9` SMSQ10.100, `2/π` SINE.100).
    #[serde(default = "default_gradient_shape_factor")]
    pub gradient_shape_factor: f64,
    /// Observe-nucleus gyromagnetic ratio `γ` in rad s⁻¹ T⁻¹.
    #[serde(default)]
    pub gamma_rad_s_t: Option<f64>,
    /// DOSY pulse sequence geometry when `kind == Pseudo2DAxisKind::GradientTm`.
    #[serde(default)]
    pub dosy_sequence: Option<DosySequence>,
}

impl Pseudo2DAxis {
    /// Construct a new pseudo-2D axis with default timing fields.
    pub fn new(kind: Pseudo2DAxisKind, values: Vec<f64>) -> Self {
        Self {
            kind,
            values,
            little_delta_s: None,
            big_delta_s: None,
            tau_s: None,
            gradient_shape_factor: default_gradient_shape_factor(),
            gamma_rad_s_t: None,
            dosy_sequence: None,
        }
    }
}

/// Acquisition and vendor metadata associated with an NMR dataset.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AcquisitionParams {
    pub title: String,
    pub format: NmrFormat,
    pub axis: AxisMeta,
    /// Indirect axis metadata (for 2D datasets).
    pub indirect_axis: Option<AxisMeta>,
    /// Bruker digital filter group delay (points) if present and unremoved.
    pub group_delay: Option<f64>,
    /// Number of scans accumulated.
    pub num_scans: usize,
    /// Raw vendor parameter dictionary for inspection.
    pub vendor_params: BTreeMap<String, String>,
    /// Deuterated solvent identifier parsed from vendor metadata (e.g. Bruker `SOLVENT`).
    #[serde(default)]
    pub solvent: Option<String>,
    /// Indirect-dimension quadrature detection scheme (Bruker `FnMODE` / Varian `phase`).
    #[serde(default)]
    pub quadrature_mode: QuadratureMode,
    /// Explicit 8-element `f1coef` linear recombination weights overriding `quadrature_mode`.
    #[serde(default)]
    pub f1_coef: Option<[f64; 8]>,
    /// Non-uniform sampling (NUS) 0-based complex increment indices along indirect dimension.
    #[serde(default)]
    pub nus_schedule: Option<Vec<usize>>,
    /// Full uniform indirect grid size (complex points) for NUS reconstruction.
    #[serde(default)]
    pub nus_full_points: Option<usize>,
    /// Arrayed indirect-axis parameters for pseudo-2D relaxation (T1/T2) or diffusion (DOSY).
    #[serde(default)]
    pub pseudo_2d: Option<Pseudo2DAxis>,
}

impl Default for AcquisitionParams {
    fn default() -> Self {
        Self {
            title: "Untitled NMR".to_string(),
            format: NmrFormat::Synthetic,
            axis: AxisMeta::default(),
            indirect_axis: None,
            group_delay: None,
            num_scans: 1,
            vendor_params: BTreeMap::new(),
            solvent: None,
            quadrature_mode: QuadratureMode::Undefined,
            f1_coef: None,
            nus_schedule: None,
            nus_full_points: None,
            pseudo_2d: None,
        }
    }
}

/// Complex 1D NMR signal in either time (FID) or frequency (spectrum) domain.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Signal1D {
    pub data: Vec<Complex64>,
    pub domain: Domain,
    pub meta: AcquisitionParams,
    /// Whether Bruker/vendor digital filter group delay has already been removed.
    pub digital_filter_removed: bool,
    /// Estimated baseline array (same length as `data`), if baseline subtraction was applied or computed.
    pub baseline: Option<Vec<f64>>,
}

impl Signal1D {
    pub fn new(data: Vec<Complex64>, domain: Domain, meta: AcquisitionParams) -> Self {
        let digital_filter_removed = meta.group_delay.is_none_or(|d| d <= 0.0);
        Self {
            data,
            domain,
            meta,
            digital_filter_removed,
            baseline: None,
        }
    }

    pub fn len(&self) -> usize {
        self.data.len()
    }

    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    pub fn real(&self) -> Vec<f64> {
        self.data.iter().map(|c| c.re).collect()
    }

    pub fn imag(&self) -> Vec<f64> {
        self.data.iter().map(|c| c.im).collect()
    }

    pub fn magnitude(&self) -> Vec<f64> {
        self.data.iter().map(|c| c.norm()).collect()
    }

    /// Returns `true` when the signal carries non-zero real energy with effectively zero
    /// imaginary channel (e.g. Bruker `1r`, real-only JCAMP-DX, or CSV import),
    /// indicating that Hilbert transform reconstruction is needed before re-phasing.
    pub fn is_real_only(&self) -> bool {
        if self.data.is_empty() {
            return false;
        }
        let mut max_re = 0.0_f64;
        let mut max_im = 0.0_f64;
        for c in &self.data {
            if c.re.is_finite() {
                max_re = max_re.max(c.re.abs());
            }
            if c.im.is_finite() {
                max_im = max_im.max(c.im.abs());
            }
        }
        max_re > 0.0 && max_im <= max_re * 1e-12
    }

    /// Set the observing frequency without changing measured coordinates.
    /// A spectrum retains its ppm grid, while an FID retains its dwell time.
    pub fn set_observe_frequency(&mut self, mhz: f64) -> Result<(), &'static str> {
        if !mhz.is_finite() || mhz <= 0.0 {
            return Err("The observing frequency must be finite and positive");
        }
        let axis = &mut self.meta.axis;
        if self.domain == Domain::Frequency {
            let width = axis.sw_ppm() * mhz;
            if !width.is_finite() || width <= 0.0 {
                return Err("Invalid spectral width after calibration");
            }
            axis.spectral_width_hz = width;
        }
        axis.spectrometer_freq_mhz = mhz;
        self.meta
            .vendor_params
            .insert("NMR_READ_SF_MHZ".into(), mhz.to_string());
        Ok(())
    }

    /// Translate the whole ppm grid so an observed line lands at the given
    /// reference. Do not interpolate samples or change their spacing.
    pub fn reference_ppm(&mut self, observed: f64, target: f64) -> Result<(), &'static str> {
        if self.domain != Domain::Frequency || self.is_empty() {
            return Err("Referencing requires a frequency-domain spectrum");
        }
        let n = self.len();
        let a = &mut self.meta.axis;
        let first = a.index_to_ppm(0, n);
        let last = a.index_to_ppm(n - 1, n);
        let tol = a.bin_width_ppm(n).abs() * 1e-8;
        if !(last - tol..=first + tol).contains(&observed) {
            return Err("Observed shift is outside the sampled spectrum");
        }
        let delta = target - observed;
        let carrier = a.carrier_ppm + delta;
        let offset = a.offset_ppm.map(|o| o + delta);
        if !delta.is_finite() || !carrier.is_finite() || offset.is_some_and(|v| !v.is_finite()) {
            return Err("Invalid reference shift");
        }
        a.carrier_ppm = carrier;
        a.offset_ppm = offset;
        Ok(())
    }

    pub fn x_axis_ppm(&self) -> Vec<f64> {
        self.meta.axis.ppm_axis(self.data.len())
    }

    pub fn x_axis_time_s(&self) -> Vec<f64> {
        self.meta.axis.time_axis_s(self.data.len())
    }
}

impl Signal1D {
    /// Distinguish observing frequencies from the 500 MHz placeholder used by
    /// several readers. Ambiguous values can always be supplied explicitly.
    pub fn known_sf_mhz(&self) -> Option<f64> {
        let sf = self.meta.axis.spectrometer_freq_mhz;
        if !sf.is_finite() || sf <= 0.0 {
            return None;
        }
        let params = &self.meta.vendor_params;
        if params.contains_key("NMR_READ_SF_MHZ") {
            return Some(sf);
        }
        if self.meta.format == NmrFormat::Csv {
            return None;
        }
        if sf != 500.0 || self.meta.format == NmrFormat::Synthetic {
            return Some(sf);
        }
        // A few binary readers retain only the substituted value. In that case
        // there is no evidence to distinguish an exactly 500 MHz acquisition.
        let keys: &[&str] = match self.meta.format {
            NmrFormat::Bruker => &["procs.SF", "BF1", "SFO1"],
            NmrFormat::NmrPipe => &["FDF2OBS"],
            NmrFormat::Varian => &["sfrq"],
            NmrFormat::JcampDx => &[".OBSERVE FREQUENCY", "$BF1", "$SF"],
            NmrFormat::Spinsolve => &["b1Freq"],
            NmrFormat::NmrMl => &["effectiveExcitationFrequency", "irradiationFrequency"],
            _ => &[],
        };
        keys.iter()
            .any(|key| {
                params
                    .get(*key)
                    .and_then(|s| s.split_whitespace().next())
                    .and_then(|s| s.parse::<f64>().ok())
                    .is_some_and(|v| v == sf || v == sf * 1e6)
            })
            .then_some(sf)
    }
}

/// Collection of 1D scans (for multi-scan averaging, denoising, or pseudo-2D series).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SignalSet {
    pub scans: Vec<Signal1D>,
}

impl SignalSet {
    pub fn new(scans: Vec<Signal1D>) -> Self {
        Self { scans }
    }

    pub fn len(&self) -> usize {
        self.scans.len()
    }

    pub fn is_empty(&self) -> bool {
        self.scans.is_empty()
    }
}

/// Complex 2D NMR matrix stored in row-major order (`rows` indirect F1 × `cols` direct F2).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Signal2D {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<Complex64>,
    pub f2_domain: Domain,
    pub f1_domain: Domain,
    pub meta: AcquisitionParams,
    /// Whether Bruker/vendor direct-dimension digital filter group delay has already been removed.
    #[serde(default)]
    pub digital_filter_removed: bool,
}

impl Signal2D {
    pub fn new(
        rows: usize,
        cols: usize,
        data: Vec<Complex64>,
        f2_domain: Domain,
        f1_domain: Domain,
        meta: AcquisitionParams,
    ) -> Self {
        Self::try_new(rows, cols, data, f2_domain, f1_domain, meta)
            .expect("2D matrix dimension mismatch")
    }

    /// Fallible constructor validating `rows * cols == data.len()` without overflowing or panicking.
    pub fn try_new(
        rows: usize,
        cols: usize,
        data: Vec<Complex64>,
        f2_domain: Domain,
        f1_domain: Domain,
        meta: AcquisitionParams,
    ) -> Result<Self, String> {
        let expected = rows
            .checked_mul(cols)
            .ok_or_else(|| format!("2D matrix dimensions overflow: {rows} x {cols}"))?;
        if expected != data.len() {
            return Err(format!(
                "2D matrix dimension mismatch: expected {expected} ({rows} x {cols}), got {}",
                data.len()
            ));
        }
        let digital_filter_removed = meta.group_delay.is_none_or(|d| d <= 0.0);
        Ok(Self {
            rows,
            cols,
            data,
            f2_domain,
            f1_domain,
            meta,
            digital_filter_removed,
        })
    }

    pub fn row(&self, r: usize) -> &[Complex64] {
        let start = r * self.cols;
        &self.data[start..start + self.cols]
    }

    pub fn row_mut(&mut self, r: usize) -> &mut [Complex64] {
        let start = r * self.cols;
        &mut self.data[start..start + self.cols]
    }

    /// Real values in row-major order (`rows * cols`).
    pub fn real_matrix(&self) -> Vec<f64> {
        self.data.iter().map(|c| c.re).collect()
    }

    /// Magnitude values in row-major order (`rows * cols`).
    pub fn magnitude_matrix(&self) -> Vec<f64> {
        self.data.iter().map(|c| c.norm()).collect()
    }

    /// Returns `true` when the matrix has non-zero real energy and effectively zero imaginary channel.
    pub fn is_real_only(&self) -> bool {
        if self.data.is_empty() {
            return false;
        }
        let mut max_re = 0.0_f64;
        let mut max_im = 0.0_f64;
        for c in &self.data {
            if c.re.is_finite() {
                max_re = max_re.max(c.re.abs());
            }
            if c.im.is_finite() {
                max_im = max_im.max(c.im.abs());
            }
        }
        max_re > 0.0 && max_im <= max_re * 1e-12
    }
}

/// Paired cosine/sine 2D interferogram planes after quadrature recombination
/// (before or after F2 Fourier transformation).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HyperComplex2D {
    pub cos_plane: Signal2D,
    pub sin_plane: Signal2D,
}

impl HyperComplex2D {
    /// Construct a hypercomplex cosine/sine pair, validating matching `(rows, cols)` dimensions.
    pub fn try_new(cos_plane: Signal2D, sin_plane: Signal2D) -> Result<Self, String> {
        if cos_plane.rows != sin_plane.rows || cos_plane.cols != sin_plane.cols {
            return Err(format!(
                "HyperComplex2D plane mismatch: cos is {}x{}, sin is {}x{}",
                cos_plane.rows, cos_plane.cols, sin_plane.rows, sin_plane.cols
            ));
        }
        Ok(Self {
            cos_plane,
            sin_plane,
        })
    }

    pub fn rows(&self) -> usize {
        self.cos_plane.rows
    }

    pub fn cols(&self) -> usize {
        self.cos_plane.cols
    }
}

/// Full four-quadrant 2D frequency-domain hypercomplex representation (`RR`, `RI`, `IR`, `II`)
/// enabling live interactive F2 and F1 phase correction without re-running FFTs.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HyperComplex4Quad {
    pub rr: Signal2D,
    pub ri: Signal2D,
    pub ir: Signal2D,
    pub ii: Signal2D,
}

impl HyperComplex4Quad {
    /// Construct a four-quadrant 2D hypercomplex spectrum, validating matching `(rows, cols)`.
    pub fn try_new(rr: Signal2D, ri: Signal2D, ir: Signal2D, ii: Signal2D) -> Result<Self, String> {
        let (rows, cols) = (rr.rows, rr.cols);
        for (name, plane) in [("ri", &ri), ("ir", &ir), ("ii", &ii)] {
            if plane.rows != rows || plane.cols != cols {
                return Err(format!(
                    "HyperComplex4Quad `{name}` mismatch: expected {rows}x{cols}, got {}x{}",
                    plane.rows, plane.cols
                ));
            }
        }
        Ok(Self { rr, ri, ir, ii })
    }

    pub fn rows(&self) -> usize {
        self.rr.rows
    }

    pub fn cols(&self) -> usize {
        self.rr.cols
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn axis(offset_ppm: Option<f64>) -> AxisMeta {
        AxisMeta {
            nucleus: "1H".to_string(),
            spectrometer_freq_mhz: 500.0,
            spectral_width_hz: 5000.0, // SW_ppm = 10, dx = 1000 Hz at n=5
            offset_ppm,
            carrier_ppm: 5.0,
        }
    }

    #[test]
    fn calibration_preserves_grid_and_references_without_resampling() {
        for offset in [None, Some(11.0)] {
            let mut s = Signal1D::new(
                vec![Complex64::new(1.0, 2.0); 5],
                Domain::Frequency,
                AcquisitionParams {
                    axis: axis(offset),
                    ..Default::default()
                },
            );
            let old = s.x_axis_ppm();
            s.set_observe_frequency(400.0).unwrap();
            assert_eq!(s.x_axis_ppm(), old);
            let observed = old[1] - 0.25;
            s.reference_ppm(observed, 0.0).unwrap();
            assert_eq!(
                s.x_axis_ppm(),
                old.iter().map(|v| v - observed).collect::<Vec<_>>()
            );
            assert_eq!(s.data, vec![Complex64::new(1.0, 2.0); 5]);
            assert!(s.reference_ppm(990.0, 0.0).is_err());
            assert!(s.set_observe_frequency(f64::NAN).is_err());
            s.domain = Domain::Time;
            let time = s.x_axis_time_s();
            s.set_observe_frequency(600.0).unwrap();
            assert_eq!(s.x_axis_time_s(), time);
            assert!(s.reference_ppm(0.0, 1.0).is_err());
        }
    }

    #[test]
    fn odd_grid_bins_are_carrier_anchored_with_sw_over_n_spacing() {
        let a = axis(None);
        let hz: Vec<f64> = (0..5).map(|i| a.index_to_hz(i, 5)).collect();
        assert_eq!(hz, vec![2000.0, 1000.0, 0.0, -1000.0, -2000.0]);
        let ppm: Vec<f64> = (0..5).map(|i| a.index_to_ppm(i, 5)).collect();
        assert_eq!(ppm, vec![9.0, 7.0, 5.0, 3.0, 1.0]);
        // Window edges are unchanged (half a bin beyond the outer centres).
        assert_eq!(a.left_ppm(), 10.0);
        assert_eq!(a.right_ppm(), 0.0);
        assert_eq!(a.bin_width_hz(5), 1000.0);
        assert_eq!(a.bin_width_ppm(5), 2.0);
    }

    #[test]
    fn even_grid_carrier_bin_is_exact_and_nyquist_is_bin0() {
        let a = axis(None);
        let hz: Vec<f64> = (0..8).map(|i| a.index_to_hz(i, 8)).collect();
        assert_eq!(
            hz,
            vec![2500.0, 1875.0, 1250.0, 625.0, 0.0, -625.0, -1250.0, -1875.0]
        );
        assert_eq!(a.index_to_ppm(4, 8), 5.0);
        assert_eq!(a.ppm_at(4.5, 8), 5.0 - 0.5 * a.bin_width_ppm(8));
    }

    #[test]
    fn offset_anchors_first_bin_centre() {
        let a = axis(Some(11.0));
        assert_eq!(a.index_to_ppm(0, 5), 11.0);
        assert_eq!(a.index_to_ppm(4, 5), 3.0);
        assert_eq!(a.index_to_hz(0, 5), 3000.0);
        // Single bin without offset is the carrier; with offset it is bin 0.
        let b = axis(None);
        assert_eq!(b.index_to_hz(0, 1), 0.0);
        assert_eq!(a.index_to_ppm(0, 1), 11.0);
    }

    #[test]
    fn quadrature_mode_coefs_and_bruker_mappings() {
        assert_eq!(QuadratureMode::default(), QuadratureMode::Undefined);
        assert_eq!(
            QuadratureMode::from_bruker_fnmode(0),
            QuadratureMode::Undefined
        );
        assert_eq!(QuadratureMode::from_bruker_fnmode(1), QuadratureMode::Qf);
        assert_eq!(QuadratureMode::from_bruker_fnmode(2), QuadratureMode::Qseq);
        assert_eq!(QuadratureMode::from_bruker_fnmode(3), QuadratureMode::Tppi);
        assert_eq!(
            QuadratureMode::from_bruker_fnmode(4),
            QuadratureMode::States
        );
        assert_eq!(
            QuadratureMode::from_bruker_fnmode(5),
            QuadratureMode::StatesTppi
        );
        assert_eq!(
            QuadratureMode::from_bruker_fnmode(6),
            QuadratureMode::EchoAntiecho
        );
        assert_eq!(QuadratureMode::from_bruker_mc2(0), QuadratureMode::Qf);
        assert_eq!(
            QuadratureMode::from_bruker_mc2(4),
            QuadratureMode::StatesTppi
        );
        assert_eq!(
            QuadratureMode::from_bruker_mc2(5),
            QuadratureMode::EchoAntiecho
        );

        assert_eq!(
            QuadratureMode::States.default_f1_coef(),
            Some([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0])
        );
        assert_eq!(
            QuadratureMode::EchoAntiecho.default_f1_coef(),
            Some([1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, -1.0])
        );
        assert_eq!(QuadratureMode::Tppi.default_f1_coef(), None);
        assert!(QuadratureMode::StatesTppi.uses_tppi_sign_alt());
        assert!(!QuadratureMode::States.uses_tppi_sign_alt());
        assert!(QuadratureMode::EchoAntiecho.is_hypercomplex_paired());
        assert!(!QuadratureMode::Qf.is_hypercomplex_paired());

        let custom = [1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, 1.0];
        assert_eq!(
            QuadratureMode::Custom(custom).default_f1_coef(),
            Some(custom)
        );
    }

    #[test]
    fn signal1d_is_real_only_and_signal2d_try_new() {
        let empty = Signal1D::new(vec![], Domain::Frequency, AcquisitionParams::default());
        assert!(!empty.is_real_only());

        let zeros = Signal1D::new(
            vec![Complex64::new(0.0, 0.0); 8],
            Domain::Frequency,
            AcquisitionParams::default(),
        );
        assert!(!zeros.is_real_only());

        let real_only = Signal1D::new(
            vec![Complex64::new(1.0, 0.0), Complex64::new(-2.0, 1e-16)],
            Domain::Frequency,
            AcquisitionParams::default(),
        );
        assert!(real_only.is_real_only());

        let complex = Signal1D::new(
            vec![Complex64::new(1.0, 0.25)],
            Domain::Frequency,
            AcquisitionParams::default(),
        );
        assert!(!complex.is_real_only());

        // Signal2D::try_new validation & overflow guard
        let err_mismatch = Signal2D::try_new(
            2,
            3,
            vec![Complex64::new(1.0, 0.0); 5],
            Domain::Time,
            Domain::Time,
            AcquisitionParams::default(),
        );
        assert!(err_mismatch.is_err());

        let err_overflow = Signal2D::try_new(
            usize::MAX,
            2,
            vec![],
            Domain::Time,
            Domain::Time,
            AcquisitionParams::default(),
        );
        assert!(err_overflow.is_err());

        let meta_gd = AcquisitionParams {
            group_delay: Some(67.98),
            ..Default::default()
        };
        let s2d = Signal2D::try_new(
            2,
            3,
            vec![Complex64::new(1.0, 0.0); 6],
            Domain::Time,
            Domain::Time,
            meta_gd,
        )
        .unwrap();
        assert!(!s2d.digital_filter_removed);
        assert!(s2d.is_real_only());
    }

    #[test]
    fn hypercomplex_planes_validate_dimensions_and_roundtrip() {
        let p1 = Signal2D::try_new(
            2,
            4,
            vec![Complex64::new(1.0, 0.5); 8],
            Domain::Frequency,
            Domain::Time,
            AcquisitionParams::default(),
        )
        .unwrap();
        let p2 = Signal2D::try_new(
            2,
            4,
            vec![Complex64::new(0.25, -0.5); 8],
            Domain::Frequency,
            Domain::Time,
            AcquisitionParams::default(),
        )
        .unwrap();
        let bad = Signal2D::try_new(
            3,
            4,
            vec![Complex64::new(0.0, 0.0); 12],
            Domain::Frequency,
            Domain::Time,
            AcquisitionParams::default(),
        )
        .unwrap();

        assert!(HyperComplex2D::try_new(p1.clone(), bad.clone()).is_err());
        let hc2 = HyperComplex2D::try_new(p1.clone(), p2.clone()).unwrap();
        assert_eq!((hc2.rows(), hc2.cols()), (2, 4));
        let hc2_back: HyperComplex2D =
            crate::test_serde::from_str(&crate::test_serde::to_string(&hc2).unwrap()).unwrap();
        assert_eq!(hc2_back.cos_plane.data, hc2.cos_plane.data);

        assert!(HyperComplex4Quad::try_new(p1.clone(), p2.clone(), p1.clone(), bad).is_err());
        let hc4 = HyperComplex4Quad::try_new(p1.clone(), p2.clone(), p1, p2).unwrap();
        assert_eq!((hc4.rows(), hc4.cols()), (2, 4));
        let hc4_back: HyperComplex4Quad =
            crate::test_serde::from_str(&crate::test_serde::to_string(&hc4).unwrap()).unwrap();
        assert_eq!(hc4_back.ii.data, hc4.ii.data);
    }

    #[test]
    fn legacy_v02_json_deserializes_with_defaults_and_new_fields_roundtrip() {
        // Legacy v0.2 JSON without solvent, quadrature_mode, f1_coef, nus_*, pseudo_2d, or digital_filter_removed
        let legacy_meta_json = r#"{
            "title": "Legacy 1H",
            "format": "Bruker",
            "axis": {
                "nucleus": "1H",
                "spectrometer_freq_mhz": 400.13,
                "spectral_width_hz": 8012.82,
                "offset_ppm": 12.0,
                "carrier_ppm": 4.7
            },
            "indirect_axis": null,
            "group_delay": 67.98,
            "num_scans": 16,
            "vendor_params": {}
        }"#;
        let meta: AcquisitionParams = crate::test_serde::from_str(legacy_meta_json).unwrap();
        assert_eq!(meta.title, "Legacy 1H");
        assert_eq!(meta.solvent, None);
        assert_eq!(meta.quadrature_mode, QuadratureMode::Undefined);
        assert_eq!(meta.f1_coef, None);
        assert_eq!(meta.nus_schedule, None);
        assert_eq!(meta.nus_full_points, None);
        assert_eq!(meta.pseudo_2d, None);

        let legacy_2d_json = format!(
            r#"{{
                "rows": 1,
                "cols": 1,
                "data": [[1.0, 0.0]],
                "f2_domain": "Frequency",
                "f1_domain": "Frequency",
                "meta": {legacy_meta_json}
            }}"#
        );
        let sig2d: Signal2D = crate::test_serde::from_str(&legacy_2d_json).unwrap();
        assert!(!sig2d.digital_filter_removed);

        // Full v0.3 round-trip with Pseudo2DAxis + NUS + EchoAntiecho + Custom QuadratureMode
        let rich = AcquisitionParams {
            solvent: Some("CDCl3".into()),
            quadrature_mode: QuadratureMode::EchoAntiecho,
            f1_coef: Some([1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, 1.0]),
            nus_schedule: Some(vec![0, 1, 3, 7, 12]),
            nus_full_points: Some(64),
            pseudo_2d: Some(Pseudo2DAxis {
                kind: Pseudo2DAxisKind::GradientTm,
                values: vec![0.02, 0.10, 0.25, 0.45],
                little_delta_s: Some(0.002),
                big_delta_s: Some(0.100),
                tau_s: Some(0.0002),
                gradient_shape_factor: 0.9,
                gamma_rad_s_t: Some(2.675_221_874_4e8),
                dosy_sequence: Some(DosySequence::BipolarLed),
            }),
            ..Default::default()
        };
        let back: AcquisitionParams =
            crate::test_serde::from_str(&crate::test_serde::to_string(&rich).unwrap()).unwrap();
        assert_eq!(back.solvent, rich.solvent);
        assert_eq!(back.quadrature_mode, rich.quadrature_mode);
        assert_eq!(back.f1_coef, rich.f1_coef);
        assert_eq!(back.nus_schedule, rich.nus_schedule);
        assert_eq!(back.nus_full_points, rich.nus_full_points);
        assert_eq!(back.pseudo_2d, rich.pseudo_2d);

        let custom_q = QuadratureMode::Custom([1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, 1.0]);
        let custom_q_back: QuadratureMode =
            crate::test_serde::from_str(&crate::test_serde::to_string(&custom_q).unwrap()).unwrap();
        assert_eq!(custom_q, custom_q_back);

        let p2d = Pseudo2DAxis::new(Pseudo2DAxisKind::DelayS, vec![0.01, 0.1, 1.0]);
        assert_eq!(p2d.gradient_shape_factor, 1.0);
        assert_eq!(p2d.values.len(), 3);
    }
}

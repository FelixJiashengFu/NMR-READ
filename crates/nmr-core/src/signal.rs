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
        let digital_filter_removed = meta.group_delay.map_or(true, |d| d <= 0.0);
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
        assert_eq!(rows * cols, data.len(), "2D matrix dimension mismatch");
        Self {
            rows,
            cols,
            data,
            f2_domain,
            f1_domain,
            meta,
        }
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
}

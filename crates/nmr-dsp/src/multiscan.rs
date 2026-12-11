use crate::wavelet::{WaveletConfig, wavelet_denoise};
use nmr_core::{AxisMeta, Signal1D, SignalSet};
use num_complex::Complex64;
use std::f64::consts::TAU;

/// Deterministic lightweight PRNG (zero OS/Wasm entropy dependencies).
pub(crate) struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub(crate) fn new(seed: u64) -> Self {
        Self {
            state: seed.wrapping_add(0x9E37_79B9_7F4A_7C15),
        }
    }

    pub(crate) fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub(crate) fn next_unit_f64(&mut self) -> f64 {
        // Uniform in (0, 1]
        let v = (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64);
        v.max(1e-12)
    }

    pub(crate) fn next_gaussian_pair(&mut self) -> (f64, f64) {
        let u1 = self.next_unit_f64();
        let u2 = self.next_unit_f64();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = TAU * u2;
        (r * theta.cos(), r * theta.sin())
    }
}

/// Add complex Gaussian noise `N(0, sigma^2)` independently to real and imaginary channels.
pub fn add_complex_noise(sig: &Signal1D, sigma: f64, seed: u64) -> Signal1D {
    let mut rng = SplitMix64::new(seed);
    let mut out = sig.clone();
    for c in &mut out.data {
        let (nr, ni) = rng.next_gaussian_pair();
        *c += Complex64::new(nr * sigma, ni * sigma);
    }
    out
}

/// Generate a multi-scan [`SignalSet`] by adding independent noise realizations to a base scan.
pub fn generate_noisy_scans(base: &Signal1D, num_scans: usize, sigma: f64, base_seed: u64) -> SignalSet {
    let scans = (0..num_scans.max(1))
        .map(|k| {
            add_complex_noise(
                base,
                sigma,
                base_seed.wrapping_add((k as u64).wrapping_mul(104729)),
            )
        })
        .collect();
    SignalSet::new(scans)
}

/// Relative tolerance for axis comparison, applied in scientific units
/// (MHz, Hz, ppm). Values differing by more than this fraction (with a
/// 1-unit floor for quantities near zero) describe different axes.
const AXIS_REL_TOL: f64 = 1e-6;

fn rel_close(a: f64, b: f64) -> bool {
    a.is_finite()
        && b.is_finite()
        && (a - b).abs() <= AXIS_REL_TOL * a.abs().max(b.abs()).max(1.0)
}

/// Whether two axes place every sample at the same physical coordinate.
///
/// Compared in scientific units -- spectrometer frequency (MHz), spectral
/// width (Hz and ppm) and the left ppm edge -- rather than raw fields, so
/// different representations of the same axis (e.g. an explicit
/// `offset_ppm` versus a carrier-derived edge) are compatible. Matching
/// spectral width also matches the time-domain dwell time.
fn axes_compatible(a: &AxisMeta, b: &AxisMeta) -> bool {
    a.nucleus == b.nucleus
        && rel_close(a.spectrometer_freq_mhz, b.spectrometer_freq_mhz)
        && rel_close(a.spectral_width_hz, b.spectral_width_hz)
        && rel_close(a.sw_ppm(), b.sw_ppm())
        && rel_close(a.left_ppm(), b.left_ppm())
}

/// Average all scans in a [`SignalSet`] into a single [`Signal1D`].
///
/// Every scan must describe the same samples: identical length, identical
/// domain and compatible axes (see `axes_compatible`). Returns `None` for
/// an empty set or incompatible scans, instead of silently truncating
/// longer scans or treating missing samples of shorter ones as zero.
///
/// The output baseline is the mean of the scan baselines when every scan
/// carries one of matching length, and `None` otherwise. `meta.num_scans`
/// is the sum of the per-scan repetition counts (each scan present counts
/// at least once), not merely the number of sets being averaged.
pub fn average_scans(set: &SignalSet) -> Option<Signal1D> {
    let first = set.scans.first()?;
    let n = first.len();
    for scan in &set.scans {
        if scan.domain != first.domain
            || scan.len() != n
            || !axes_compatible(&first.meta.axis, &scan.meta.axis)
        {
            return None;
        }
    }

    let count = set.scans.len() as f64;
    let mut acc = vec![Complex64::new(0.0, 0.0); n];
    for scan in &set.scans {
        for (dst, src) in acc.iter_mut().zip(scan.data.iter()) {
            *dst += *src;
        }
    }
    for v in &mut acc {
        *v /= count;
    }

    let baseline = if set
        .scans
        .iter()
        .all(|s| s.baseline.as_ref().is_some_and(|b| b.len() == n))
    {
        let mut acc = vec![0.0_f64; n];
        for scan in &set.scans {
            let bl = scan.baseline.as_ref().expect("checked above");
            for (dst, src) in acc.iter_mut().zip(bl.iter()) {
                *dst += *src;
            }
        }
        for v in &mut acc {
            *v /= count;
        }
        Some(acc)
    } else {
        None
    };

    let total_scans = set
        .scans
        .iter()
        .fold(0usize, |acc, s| acc.saturating_add(s.meta.num_scans.max(1)));

    let mut out = first.clone();
    out.data = acc;
    out.baseline = baseline;
    out.meta.num_scans = total_scans;
    out.digital_filter_removed = set.scans.iter().all(|s| s.digital_filter_removed);
    Some(out)
}

/// Apply Stationary Wavelet Denoising independently to every scan in a [`SignalSet`].
pub fn wavelet_denoise_scans(set: &SignalSet, cfg: &WaveletConfig) -> SignalSet {
    let scans = set
        .scans
        .iter()
        .map(|s| wavelet_denoise(s, cfg))
        .collect();
    SignalSet::new(scans)
}

#[cfg(test)]
mod tests {
    use super::*;
    use nmr_core::{AcquisitionParams, Domain};

    fn scan(pairs: &[(f64, f64)], domain: Domain) -> Signal1D {
        let data = pairs
            .iter()
            .map(|&(re, im)| Complex64::new(re, im))
            .collect();
        Signal1D::new(data, domain, AcquisitionParams::default())
    }

    fn real_scan(values: &[f64], domain: Domain) -> Signal1D {
        let pairs: Vec<(f64, f64)> = values.iter().map(|&v| (v, 0.0)).collect();
        scan(&pairs, domain)
    }

    fn assert_real_data(sig: &Signal1D, expected: &[f64]) {
        assert_eq!(sig.len(), expected.len());
        for (c, &e) in sig.data.iter().zip(expected.iter()) {
            assert!(
                (c.re - e).abs() < 1e-12 && c.im.abs() < 1e-12,
                "got {c}, expected re={e}"
            );
        }
    }

    #[test]
    fn compatible_scans_average_and_repetitions_sum() {
        let mut a = scan(&[(1.0, 2.0), (3.0, 4.0)], Domain::Frequency);
        let mut b = scan(&[(3.0, 4.0), (5.0, 6.0)], Domain::Frequency);
        a.meta.num_scans = 4;
        b.meta.num_scans = 4;
        let avg = average_scans(&SignalSet::new(vec![a, b])).unwrap();
        assert_eq!(avg.data[0], Complex64::new(2.0, 3.0));
        assert_eq!(avg.data[1], Complex64::new(4.0, 5.0));
        assert_eq!(avg.meta.num_scans, 8);
        assert_eq!(avg.baseline, None);

        // A scan reporting zero repetitions still counts as one scan.
        let mut c = real_scan(&[2.0], Domain::Time);
        let mut d = real_scan(&[4.0], Domain::Time);
        c.meta.num_scans = 0;
        d.meta.num_scans = 0;
        let avg = average_scans(&SignalSet::new(vec![c, d])).unwrap();
        assert_eq!(avg.meta.num_scans, 2);
    }

    #[test]
    fn unequal_length_scans_are_rejected_not_truncated() {
        let longer = real_scan(&[1.0, 2.0, 3.0], Domain::Time);
        let shorter = real_scan(&[10.0, 20.0], Domain::Time);
        assert!(average_scans(&SignalSet::new(vec![longer.clone(), shorter.clone()])).is_none());
        assert!(average_scans(&SignalSet::new(vec![shorter, longer])).is_none());
        assert!(average_scans(&SignalSet::new(vec![])).is_none());
    }

    #[test]
    fn domain_mismatch_is_rejected() {
        let time = real_scan(&[1.0, 2.0], Domain::Time);
        let freq = real_scan(&[1.0, 2.0], Domain::Frequency);
        assert!(average_scans(&SignalSet::new(vec![time, freq])).is_none());
    }

    #[test]
    fn incompatible_axes_are_rejected() {
        let base = real_scan(&[1.0, 2.0], Domain::Frequency);

        let mut shifted = base.clone();
        shifted.meta.axis.carrier_ppm += 0.5;
        assert!(average_scans(&SignalSet::new(vec![base.clone(), shifted])).is_none());

        let mut wider = base.clone();
        wider.meta.axis.spectral_width_hz *= 2.0;
        assert!(average_scans(&SignalSet::new(vec![base.clone(), wider])).is_none());

        let mut other_field = base.clone();
        other_field.meta.axis.spectrometer_freq_mhz = 400.0;
        assert!(average_scans(&SignalSet::new(vec![base.clone(), other_field])).is_none());

        let mut other_nucleus = base.clone();
        other_nucleus.meta.axis.nucleus = "13C".to_string();
        assert!(average_scans(&SignalSet::new(vec![base.clone(), other_nucleus])).is_none());

        let time_base = real_scan(&[1.0, 2.0], Domain::Time);
        let mut time_wider = time_base.clone();
        time_wider.meta.axis.spectral_width_hz *= 2.0;
        assert!(average_scans(&SignalSet::new(vec![time_base, time_wider])).is_none());
    }

    #[test]
    fn axes_within_tolerance_or_represented_differently_are_accepted() {
        let base = real_scan(&[1.0, 3.0], Domain::Frequency);

        let mut nudged = base.clone();
        nudged.meta.axis.carrier_ppm += 1e-9;
        nudged.meta.axis.spectral_width_hz *= 1.0 + 1e-9;
        let avg = average_scans(&SignalSet::new(vec![base.clone(), nudged])).unwrap();
        assert_real_data(&avg, &[1.0, 3.0]);

        let mut explicit_edge = base.clone();
        explicit_edge.meta.axis.offset_ppm = Some(base.meta.axis.left_ppm());
        let avg = average_scans(&SignalSet::new(vec![base, explicit_edge])).unwrap();
        assert_real_data(&avg, &[1.0, 3.0]);
    }

    #[test]
    fn output_baseline_is_the_mean_or_absent() {
        let mut a = real_scan(&[0.0, 0.0], Domain::Frequency);
        a.baseline = Some(vec![1.0, 1.0]);
        let mut b = real_scan(&[2.0, 4.0], Domain::Frequency);
        b.baseline = Some(vec![3.0, 5.0]);
        let avg = average_scans(&SignalSet::new(vec![a.clone(), b.clone()])).unwrap();
        assert_eq!(avg.baseline, Some(vec![2.0, 3.0]));

        // One scan without a baseline: claiming the other's would be dishonest.
        b.baseline = None;
        let avg = average_scans(&SignalSet::new(vec![a.clone(), b])).unwrap();
        assert_eq!(avg.baseline, None);

        // A baseline of the wrong length cannot be averaged either.
        let mut c = real_scan(&[2.0, 4.0], Domain::Frequency);
        c.baseline = Some(vec![3.0]);
        let avg = average_scans(&SignalSet::new(vec![a, c])).unwrap();
        assert_eq!(avg.baseline, None);
    }

    #[test]
    fn seed_progression_wraps_without_panicking() {
        let base = real_scan(&[1.0, -1.0, 0.5], Domain::Time);
        let set = generate_noisy_scans(&base, 3, 1.0, u64::MAX);
        assert_eq!(set.len(), 3);
        assert_ne!(set.scans[0].data, set.scans[1].data);
        let again = generate_noisy_scans(&base, 3, 1.0, u64::MAX);
        assert_eq!(again.scans[0].data, set.scans[0].data);
        assert_eq!(again.scans[2].data, set.scans[2].data);
    }
}

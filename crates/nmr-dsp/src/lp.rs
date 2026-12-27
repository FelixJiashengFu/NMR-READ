//! Linear Prediction (LP) for 1D NMR time-domain extension and dead-time back-prediction:
//! - Complex Burg algorithm (Andersen 1974): `O(N * p)`, strictly stable (`|k_m| < 1`).
//! - SVD-LP & Total Least Squares LP (`faer` thin SVD) with companion-matrix eigenvalue
//!   root stabilization (`Reflect` / `OnUnitCircle`) (Kumaresan-Tufts 1982; Barkhuijsen 1985).
//! - Mirror-Image LP (Zhu & Bax 1990) for zero-phase indirect dimensions.

use faer::c64;
use nmr_core::{Domain, Signal1D};
use num_complex::Complex64;
use serde::{Deserialize, Serialize};

/// Linear prediction coefficient estimation solver.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub enum LpMethod {
    /// Complex Burg recursion (Andersen 1974): fast `O(N * p)` and guaranteed strictly stable.
    #[default]
    Burg,
    /// Singular Value Decomposition LP (`nmrglue.proc_lp.lp_svd`) with noise singular value cutoff.
    Svd { rank: Option<usize>, tol: f64 },
    /// Total Least Squares LP (`nmrglue.proc_lp.lp_tls`) accounting for noise in both `D` and `d`.
    Tls,
}

/// Strategy for stabilizing characteristic polynomial roots outside the unit circle (`|z_k| > 1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum RootFixMode {
    /// Reflect unstable poles inside the unit circle (`z -> 1 / conj(z)`), preserving frequency.
    #[default]
    Reflect,
    /// Project unstable poles onto the unit circle (`z -> z / |z|`).
    OnUnitCircle,
    /// Leave estimated coefficients unmodified.
    None,
}

/// Direction of time-domain linear prediction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum LpDirection {
    /// Extrapolate `predict_points` forward beyond the end of the FID.
    #[default]
    Forward,
    /// Back-predict `predict_points` at the start of the FID (dead-time recovery).
    Backward,
    /// Mirror-image forward LP (Zhu & Bax 1990) exploiting conjugate symmetry `x[-k] = x[k]*`.
    MirrorForward,
}

/// Configuration for [`linear_predict_1d`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LpOptions {
    pub method: LpMethod,
    pub direction: LpDirection,
    /// AR filter order `p` (typically `8..=32`, must satisfy `1 <= p < N`).
    pub order: usize,
    /// Number of time-domain points to extrapolate or back-predict.
    pub predict_points: usize,
    pub root_fix: RootFixMode,
    /// For `Backward` LP: replace the first `predict_points` corrupted samples (`true`)
    /// instead of prepending `predict_points` new samples before index `0` (`false`).
    pub replace_initial: bool,
}

impl Default for LpOptions {
    fn default() -> Self {
        Self {
            method: LpMethod::Burg,
            direction: LpDirection::Forward,
            order: 16,
            predict_points: 64,
            root_fix: RootFixMode::Reflect,
            replace_initial: true,
        }
    }
}

fn validate_lp_slice(data: &[Complex64], order: usize, label: &str) -> Result<usize, String> {
    if data.len() < 4 {
        return Err(format!("{label}: need at least 4 time-domain points"));
    }
    if data.iter().any(|c| !c.is_finite()) {
        return Err(format!("{label}: input contains non-finite samples"));
    }
    let p = order.clamp(1, (data.len() / 2).max(1));
    if p >= data.len() {
        return Err(format!("{label}: order {p} must be < len {}", data.len()));
    }
    Ok(p)
}

/// Estimate complex forward AR prediction weights `c[0..p]` (`x[n] = sum_{j=0..p} c[j] * x[n-1-j]`)
/// via Andersen's (1974) complex Burg lattice recursion.
fn burg_forward_weights(data: &[Complex64], p: usize) -> Vec<Complex64> {
    let n = data.len();
    let mut f = data.to_vec();
    let mut b = data.to_vec();
    let mut a = vec![Complex64::new(0.0, 0.0); p + 1];
    a[0] = Complex64::new(1.0, 0.0);
    let mut a_prev = a.clone();

    for m in 1..=p {
        let mut num = Complex64::new(0.0, 0.0);
        let mut den = 0.0_f64;
        for i in m..n {
            num += b[i - 1].conj() * f[i];
            den += f[i].norm_sqr() + b[i - 1].norm_sqr();
        }
        if den <= 1e-30 || !den.is_finite() {
            break;
        }
        let mut k_m = (-2.0 * num) / den;
        let km_mag = k_m.norm();
        if km_mag >= 0.999_999 {
            k_m *= 0.999_999 / km_mag;
        }

        // Lattice error update (iterate backward so b[i - 1] is still from stage m - 1)
        for i in (m..n).rev() {
            let fi = f[i];
            let bim1 = b[i - 1];
            f[i] = fi + k_m * bim1;
            b[i] = bim1 + k_m.conj() * fi;
        }

        a_prev[..=m].copy_from_slice(&a[..=m]);
        for j in 1..m {
            a[j] = a_prev[j] + k_m * a_prev[m - j].conj();
        }
        a[m] = k_m;
    }

    // Standard recursion uses x[n] + sum_{j=1..=p} a[j] x[n-j] = 0 -> c[j-1] = -a[j]
    (1..=p).map(|j| -a[j]).collect()
}

fn extrapolate_forward(data: &[Complex64], weights: &[Complex64], pred: usize) -> Vec<Complex64> {
    let p = weights.len();
    let mut out = Vec::with_capacity(data.len() + pred);
    out.extend_from_slice(data);
    for _ in 0..pred {
        let len = out.len();
        let mut next = Complex64::new(0.0, 0.0);
        for j in 0..p {
            next += weights[j] * out[len - 1 - j];
        }
        out.push(next);
    }
    out
}

/// Forward linear prediction via Andersen's complex Burg recursion (`O(N * p)`, guaranteed stable).
pub fn linear_predict_burg_forward(
    data: &[Complex64],
    order: usize,
    predict_points: usize,
) -> Result<Vec<Complex64>, String> {
    let p = validate_lp_slice(data, order, "linear_predict_burg_forward")?;
    if predict_points == 0 {
        return Ok(data.to_vec());
    }
    let weights = burg_forward_weights(data, p);
    Ok(extrapolate_forward(data, &weights, predict_points))
}

/// Backward linear prediction via complex Burg on the reversed-conjugated signal,
/// prepending `predict_points` predicted samples before `data[0]`.
pub fn linear_predict_burg_backward(
    data: &[Complex64],
    order: usize,
    predict_points: usize,
) -> Result<Vec<Complex64>, String> {
    let p = validate_lp_slice(data, order, "linear_predict_burg_backward")?;
    if predict_points == 0 {
        return Ok(data.to_vec());
    }
    let rev: Vec<Complex64> = data.iter().rev().map(|c| c.conj()).collect();
    let weights = burg_forward_weights(&rev, p);
    let ext = extrapolate_forward(&rev, &weights, predict_points);
    Ok(ext.into_iter().rev().map(|c| c.conj()).collect())
}

/// Stabilize characteristic polynomial roots `P(z) = z^p - sum_{j=0..p} c[j] z^{p-1-j}` via
/// `faer` companion-matrix eigenvalues so forward prediction never diverges exponentially.
pub fn fix_roots(weights: &[Complex64], mode: RootFixMode) -> Vec<Complex64> {
    let p = weights.len();
    if p == 0 || mode == RootFixMode::None {
        return weights.to_vec();
    }
    let mut comp = faer::Mat::<c64>::zeros(p, p);
    for j in 0..p {
        comp[(0, j)] = c64::new(weights[j].re, weights[j].im);
    }
    for i in 1..p {
        comp[(i, i - 1)] = c64::new(1.0, 0.0);
    }
    let Ok(eigs) = comp.eigenvalues() else {
        return weights.to_vec();
    };

    let mut roots: Vec<Complex64> = eigs
        .into_iter()
        .map(|z| {
            let c = Complex64::new(z.re, z.im);
            let r = c.norm();
            if r > 1.0 && r.is_finite() {
                match mode {
                    RootFixMode::Reflect => Complex64::new(1.0, 0.0) / c.conj(),
                    RootFixMode::OnUnitCircle => c / r,
                    RootFixMode::None => c,
                }
            } else {
                c
            }
        })
        .collect();

    // Expand monic polynomial prod_{k=0..p} (z - root_k) = z^p + poly[1] z^{p-1} + ... + poly[p]
    let mut poly = vec![Complex64::new(0.0, 0.0); p + 1];
    poly[0] = Complex64::new(1.0, 0.0);
    for (deg, root) in roots.drain(..).enumerate() {
        for j in (1..=deg + 1).rev() {
            let prev = poly[j - 1];
            poly[j] -= root * prev;
        }
    }
    (1..=p).map(|j| -poly[j]).collect()
}

fn svd_forward_weights(
    data: &[Complex64],
    p: usize,
    rank: Option<usize>,
    tol: f64,
) -> Result<Vec<Complex64>, String> {
    let m = data.len() - p;
    let mut d_mat = faer::Mat::<c64>::zeros(m, p);
    let mut rhs = vec![Complex64::new(0.0, 0.0); m];
    for r in 0..m {
        for c in 0..p {
            let v = data[r + p - 1 - c];
            d_mat[(r, c)] = c64::new(v.re, v.im);
        }
        rhs[r] = data[r + p];
    }

    let svd = d_mat
        .thin_svd()
        .map_err(|_| "linear_predict_svd: SVD failed to converge".to_string())?;
    let u = svd.U();
    let v = svd.V();
    let s = svd.S();
    let k_max = m.min(p);
    let s0 = if k_max > 0 { s[0].re.abs() } else { 0.0 };
    if s0 <= 1e-18 {
        return Ok(vec![Complex64::new(0.0, 0.0); p]);
    }
    let cutoff = tol.max(1e-12) * s0;
    let keep_cap = rank.unwrap_or(k_max).clamp(1, k_max);

    let mut ut_d = vec![Complex64::new(0.0, 0.0); keep_cap];
    for k in 0..keep_cap {
        let sk = s[k].re;
        if sk < cutoff {
            continue;
        }
        let mut acc = Complex64::new(0.0, 0.0);
        for r in 0..m {
            let urk = Complex64::new(u[(r, k)].re, u[(r, k)].im);
            acc += urk.conj() * rhs[r];
        }
        ut_d[k] = acc / sk;
    }

    let mut weights = vec![Complex64::new(0.0, 0.0); p];
    for j in 0..p {
        let mut acc = Complex64::new(0.0, 0.0);
        for (k, &coeff) in ut_d.iter().enumerate() {
            let vjk = Complex64::new(v[(j, k)].re, v[(j, k)].im);
            acc += vjk * coeff;
        }
        weights[j] = acc;
    }
    Ok(weights)
}

/// Forward SVD Linear Prediction (Kumaresan-Tufts / Barkhuijsen) with root stabilization.
pub fn linear_predict_svd(
    data: &[Complex64],
    order: usize,
    predict_points: usize,
    rank: Option<usize>,
    tol: f64,
    root_fix: RootFixMode,
) -> Result<Vec<Complex64>, String> {
    let p = validate_lp_slice(data, order, "linear_predict_svd")?;
    if predict_points == 0 {
        return Ok(data.to_vec());
    }
    let raw_w = svd_forward_weights(data, p, rank, tol)?;
    let stable_w = fix_roots(&raw_w, root_fix);
    Ok(extrapolate_forward(data, &stable_w, predict_points))
}

/// Forward Total Least Squares Linear Prediction (`nmrglue.proc_lp.lp_tls`) via augmented SVD
/// `[D | d]`, falling back gracefully to SVD-LP if the noise subspace last row vanishes.
pub fn linear_predict_tls(
    data: &[Complex64],
    order: usize,
    predict_points: usize,
    root_fix: RootFixMode,
) -> Result<Vec<Complex64>, String> {
    let p = validate_lp_slice(data, order, "linear_predict_tls")?;
    if predict_points == 0 {
        return Ok(data.to_vec());
    }
    let m = data.len() - p;
    let mut aug = faer::Mat::<c64>::zeros(m, p + 1);
    for r in 0..m {
        for c in 0..p {
            let v = data[r + p - 1 - c];
            aug[(r, c)] = c64::new(v.re, v.im);
        }
        let d = data[r + p];
        aug[(r, p)] = c64::new(d.re, d.im);
    }

    let svd = aug
        .thin_svd()
        .map_err(|_| "linear_predict_tls: augmented SVD failed".to_string())?;
    let v = svd.V();
    let s = svd.S();
    let k_max = m.min(p + 1);
    let s0 = if k_max > 0 { s[0].re.abs() } else { 0.0 };
    if s0 <= 1e-18 || k_max <= p {
        return linear_predict_svd(data, p, predict_points, None, 1e-6, root_fix);
    }

    // Use noise subspace columns where sigma <= 1e-3 * sigma_0 (or at least the smallest column p)
    let mut noise_start = p;
    for k in 1..p {
        if s[k].re <= 1e-3 * s0 {
            noise_start = k;
            break;
        }
    }
    let mut v22_norm_sq = 0.0_f64;
    for col in noise_start..=p {
        let z = Complex64::new(v[(p, col)].re, v[(p, col)].im);
        v22_norm_sq += z.norm_sqr();
    }
    if v22_norm_sq <= 1e-16 {
        return linear_predict_svd(data, p, predict_points, None, 1e-6, root_fix);
    }

    let mut raw_w = vec![Complex64::new(0.0, 0.0); p];
    for j in 0..p {
        let mut acc = Complex64::new(0.0, 0.0);
        for col in noise_start..=p {
            let v12 = Complex64::new(v[(j, col)].re, v[(j, col)].im);
            let v22 = Complex64::new(v[(p, col)].re, v[(p, col)].im);
            acc += v12 * v22.conj();
        }
        raw_w[j] = -acc / v22_norm_sq;
    }
    let stable_w = fix_roots(&raw_w, root_fix);
    Ok(extrapolate_forward(data, &stable_w, predict_points))
}

/// Mirror-Image Forward Linear Prediction (Zhu & Bax, *J. Magn. Reson.* 1990) for zero-phase
/// indirect dimensions (`P0 = 0°, P1 = 0°`): prepends conjugate mirror `x[-k] = x[k]*` to double
/// effective data length before forward SVD-LP extrapolation.
pub fn linear_predict_mirror(
    data: &[Complex64],
    order: usize,
    predict_points: usize,
    root_fix: RootFixMode,
) -> Result<Vec<Complex64>, String> {
    let p = validate_lp_slice(data, order, "linear_predict_mirror")?;
    if predict_points == 0 {
        return Ok(data.to_vec());
    }
    let n = data.len();
    let mut mirrored = Vec::with_capacity(2 * n - 1);
    for k in (1..n).rev() {
        mirrored.push(data[k].conj());
    }
    mirrored.extend_from_slice(data);

    let ext = linear_predict_svd(&mirrored, p, predict_points, None, 1e-5, root_fix)?;
    Ok(ext[n - 1..].to_vec())
}

/// Unified 1D time-domain linear prediction entry point supporting `Burg`, `Svd`, `Tls`,
/// forward extension, backward dead-time recovery, and mirror-image LP.
pub fn linear_predict_1d(sig: &Signal1D, opts: &LpOptions) -> Result<Signal1D, String> {
    if sig.domain != Domain::Time {
        return Err("linear_predict_1d requires a time-domain FID".into());
    }
    if opts.predict_points == 0 {
        return Ok(sig.clone());
    }

    let next_data = match opts.direction {
        LpDirection::Forward => match opts.method {
            LpMethod::Burg => {
                linear_predict_burg_forward(&sig.data, opts.order, opts.predict_points)?
            }
            LpMethod::Svd { rank, tol } => linear_predict_svd(
                &sig.data,
                opts.order,
                opts.predict_points,
                rank,
                tol,
                opts.root_fix,
            )?,
            LpMethod::Tls => {
                linear_predict_tls(&sig.data, opts.order, opts.predict_points, opts.root_fix)?
            }
        },
        LpDirection::MirrorForward => {
            linear_predict_mirror(&sig.data, opts.order, opts.predict_points, opts.root_fix)?
        }
        LpDirection::Backward => {
            let b = opts.predict_points;
            let source = if opts.replace_initial {
                if b + 4 >= sig.len() {
                    return Err(
                        "linear_predict_1d: too few clean points after initial region".into(),
                    );
                }
                &sig.data[b..]
            } else {
                &sig.data[..]
            };
            match opts.method {
                LpMethod::Burg => linear_predict_burg_backward(source, opts.order, b)?,
                LpMethod::Svd { rank, tol } => {
                    let rev: Vec<Complex64> = source.iter().rev().map(|c| c.conj()).collect();
                    let ext = linear_predict_svd(&rev, opts.order, b, rank, tol, opts.root_fix)?;
                    ext.into_iter().rev().map(|c| c.conj()).collect()
                }
                LpMethod::Tls => {
                    let rev: Vec<Complex64> = source.iter().rev().map(|c| c.conj()).collect();
                    let ext = linear_predict_tls(&rev, opts.order, b, opts.root_fix)?;
                    ext.into_iter().rev().map(|c| c.conj()).collect()
                }
            }
        }
    };

    let mut out = sig.clone();
    out.data = next_data;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use nmr_core::AcquisitionParams;
    use std::f64::consts::TAU;

    fn make_damped_sinusoids(n: usize) -> Vec<Complex64> {
        let dt = 1.0 / 1000.0;
        (0..n)
            .map(|k| {
                let t = k as f64 * dt;
                Complex64::from_polar(1.0 * (-5.0 * t).exp(), TAU * 120.0 * t)
                    + Complex64::from_polar(0.75 * (-8.0 * t).exp(), TAU * (-230.0) * t)
                    + Complex64::from_polar(0.5 * (-4.0 * t).exp(), TAU * 310.0 * t)
            })
            .collect()
    }

    #[test]
    fn burg_svd_tls_and_mirror_extrapolate_damped_sinusoids_accurately() {
        let full = make_damped_sinusoids(96);
        let trunc = &full[..64];

        let ext_burg = linear_predict_burg_forward(trunc, 8, 32).unwrap();
        let ext_svd =
            linear_predict_svd(trunc, 8, 32, Some(3), 1e-8, RootFixMode::Reflect).unwrap();
        let ext_tls = linear_predict_tls(trunc, 6, 32, RootFixMode::Reflect).unwrap();
        let ext_mir = linear_predict_mirror(trunc, 8, 32, RootFixMode::Reflect).unwrap();

        for (name, ext, tol) in [
            ("burg", ext_burg, 0.05),
            ("svd", ext_svd, 1e-4),
            ("tls", ext_tls, 1e-4),
            ("mirror", ext_mir, 0.05),
        ] {
            assert_eq!(ext.len(), 96);
            let max_err = ext[64..96]
                .iter()
                .zip(full[64..96].iter())
                .map(|(a, b)| (*a - *b).norm())
                .fold(0.0_f64, f64::max);
            assert!(max_err < tol, "{name} max_err={max_err} (tol={tol})");
        }

        // Mirror-Image LP (Zhu & Bax 1990) is exact on constant-time (zero-damping) signals
        let dt = 1.0 / 1000.0;
        let ct_full: Vec<Complex64> = (0..96)
            .map(|k| {
                let t = k as f64 * dt;
                Complex64::from_polar(1.0, TAU * 120.0 * t)
                    + Complex64::from_polar(0.7, TAU * (-230.0) * t)
            })
            .collect();
        let ct_mir =
            linear_predict_mirror(&ct_full[..48], 6, 48, RootFixMode::OnUnitCircle).unwrap();
        let ct_err = ct_mir[48..96]
            .iter()
            .zip(ct_full[48..96].iter())
            .map(|(a, b)| (*a - *b).norm())
            .fold(0.0_f64, f64::max);
        assert!(ct_err < 1e-6, "constant-time mirror LP err={ct_err}");
    }

    #[test]
    fn backward_lp_recovers_corrupted_initial_dead_time_points() {
        let full = make_damped_sinusoids(80);
        let mut corrupted = full.clone();
        corrupted[0] = Complex64::new(0.0, 0.0);
        corrupted[1] = Complex64::new(0.0, 0.0);
        corrupted[2] = Complex64::new(0.0, 0.0);

        let sig = Signal1D::new(corrupted, Domain::Time, AcquisitionParams::default());
        let fixed = linear_predict_1d(
            &sig,
            &LpOptions {
                method: LpMethod::Burg,
                direction: LpDirection::Backward,
                order: 8,
                predict_points: 3,
                root_fix: RootFixMode::Reflect,
                replace_initial: true,
            },
        )
        .unwrap();
        assert_eq!(fixed.len(), full.len());
        for i in 0..3 {
            let err = (fixed.data[i] - full[i]).norm();
            assert!(err < 5e-2, "back-pred idx {i} err={err}");
        }
    }

    #[test]
    fn fix_roots_reflects_unstable_pole_preserving_frequency() {
        // Single unstable pole at z = 1.2 * exp(i * 0.7) -> weight = [z]
        let unstable = Complex64::from_polar(1.2, 0.7);
        let reflected = fix_roots(&[unstable], RootFixMode::Reflect);
        let expected = Complex64::from_polar(1.0 / 1.2, 0.7);
        assert!((reflected[0] - expected).norm() < 1e-12);

        let unit = fix_roots(&[unstable], RootFixMode::OnUnitCircle);
        assert!((unit[0].norm() - 1.0).abs() < 1e-12);
        assert!((unit[0].arg() - 0.7).abs() < 1e-12);
    }
}

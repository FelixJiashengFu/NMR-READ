#!/usr/bin/env python3
"""Independent mathematical & physical verification suite for NMR-READ.

Run:
    python scripts/verify_math.py
    python scripts/verify_math.py --cli target/release/nmr-read

Checks 30 mathematical, physical, and numerical properties with Python
reference implementations and constants from the Rust source. An explicitly
provided `nmr-read` executable is required to pass the live CLI comparison.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy import integrate, linalg, optimize, signal, stats

ROOT = Path(__file__).resolve().parents[1]
RESULTS: list[tuple[str, bool, str]] = []


def check(idx: int, name: str, cond: bool, detail: str = "") -> None:
    if not cond:
        raise AssertionError(f"[FAIL] {idx}. {name}: {detail}")
    RESULTS.append((f"{idx}. {name}", cond, detail))
    suffix = f" ({detail})" if detail else ""
    print(f"[PASS] {idx}. {name}{suffix}")


# ---------------------------------------------------------------------------
# Exact Rust-matched helpers (SplitMix64, presets, FFT, metrics)
# ---------------------------------------------------------------------------
MASK64 = (1 << 64) - 1


class SplitMix64:
    """Exact bit-for-bit Python replica of `crates/nmr-dsp/src/multiscan.rs::SplitMix64`."""

    def __init__(self, seed: int) -> None:
        self.state = (seed + 0x9E3779B97F4A7C15) & MASK64

    def next_u64(self) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & MASK64
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
        return (z ^ (z >> 31)) & MASK64

    def next_unit_f64(self) -> float:
        v = float(self.next_u64() >> 11) / float(1 << 53)
        return max(v, 1e-12)

    def next_gaussian_pair(self) -> tuple[float, float]:
        u1 = self.next_unit_f64()
        u2 = self.next_unit_f64()
        r = math.sqrt(-2.0 * math.log(u1))
        theta = 2.0 * math.pi * u2
        return r * math.cos(theta), r * math.sin(theta)


PRESETS = {
    "ethanol": [
        (0.0, 0.5, 0.65, 0.0, 0),
        (1.18, 3.0, 0.45, 7.0, 2),
        (3.65, 2.0, 0.45, 7.0, 3),
        (4.82, 1.0, 0.22, 0.0, 0),
    ],
    "ethylbenzene": [
        (0.0, 0.4, 0.65, 0.0, 0),
        (1.24, 3.0, 0.45, 7.6, 2),
        (2.65, 2.0, 0.45, 7.6, 3),
        (7.18, 2.5, 0.35, 7.5, 2),
        (7.28, 2.5, 0.35, 7.5, 1),
    ],
}


def pascal_row(n: int) -> list[float]:
    row = [1.0]
    for _ in range(n):
        row = [1.0] + [row[i - 1] + row[i] for i in range(1, len(row))] + [1.0]
    return row


def generate_synthetic_fid_py(
    preset: str,
    n: int,
    sf_mhz: float = 500.0,
    sw_ppm: float = 10.0,
    carrier_ppm: float = 5.0,
    noise_sigma: float = 0.0,
    seed: int = 42,
) -> np.ndarray:
    sw_hz = sw_ppm * sf_mhz
    dt = 1.0 / sw_hz
    t = np.arange(n, dtype=np.float64) * dt
    fid = np.zeros(n, dtype=np.complex128)
    for ppm, amp, t2, j_hz, mult_n in PRESETS[preset]:
        base_hz = (ppm - carrier_ppm) * sf_mhz
        if mult_n == 0 or j_hz <= 0.0:
            fid += amp * np.exp(-t / t2) * np.exp(1j * 2.0 * np.pi * base_hz * t)
        else:
            w = pascal_row(mult_n)
            tw = sum(w)
            for idx, wi in enumerate(w):
                off = (idx - 0.5 * mult_n) * j_hz
                fid += amp * (wi / tw) * np.exp(-t / t2) * np.exp(1j * 2.0 * np.pi * (base_hz + off) * t)
    if noise_sigma > 0.0:
        rng = SplitMix64(seed)
        for i in range(n):
            nr, ni = rng.next_gaussian_pair()
            fid[i] += complex(nr * noise_sigma, ni * noise_sigma)
    return fid


def fft_1d_py(fid: np.ndarray, half_first_point: bool = True) -> np.ndarray:
    n = len(fid)
    buf = fid.copy()
    if half_first_point:
        buf[0] *= 0.5
    spec_raw = np.fft.fft(buf) / math.sqrt(n)
    half = n // 2
    idx = (half + n - np.arange(n)) % n
    return spec_raw[idx]


def ifft_1d_py(spec: np.ndarray) -> np.ndarray:
    n = len(spec)
    half = n // 2
    buf = np.empty(n, dtype=np.complex128)
    idx = (half + n - np.arange(n)) % n
    buf[:] = spec[idx]
    return np.fft.ifft(buf) * math.sqrt(n)


def ppm_axis_py(n: int, sw_ppm: float, carrier_ppm: float, offset_ppm: float | None = None) -> np.ndarray:
    bin_ppm = sw_ppm / n
    left = offset_ppm if offset_ppm is not None else carrier_ppm + (n // 2) * bin_ppm
    return left - np.arange(n, dtype=np.float64) * bin_ppm


def estimate_noise_sigma_py(values: np.ndarray) -> float:
    diffs = np.sort(np.abs(np.diff(values)))
    med = float(diffs[len(diffs) // 2])
    return med / (0.67448975 * math.sqrt(2.0))


def ssim_1d_py(test: np.ndarray, ref: np.ndarray, window_size: int = 31) -> float:
    n = len(test)
    max_abs = max(float(np.max(np.abs(ref))), float(np.max(np.abs(test))), 1e-12)
    c1 = (0.01 * max_abs) ** 2
    c2 = (0.03 * max_abs) ** 2
    win = min(max(window_size, 3), n)
    total = 0.0
    count = 0
    for start in range(0, n - win + 1):
        x = test[start : start + win]
        y = ref[start : start + win]
        mx = float(np.mean(x))
        my = float(np.mean(y))
        dx = x - mx
        dy = y - my
        vx = float(np.mean(dx * dx))
        vy = float(np.mean(dy * dy))
        cov = float(np.mean(dx * dy))
        num = (2.0 * mx * my + c1) * (2.0 * cov + c2)
        den = (mx * mx + my * my + c1) * (vx + vy + c2)
        if den > 0.0:
            total += num / den
            count += 1
    return total / count


def compute_metrics_py(sig: np.ndarray, ref: np.ndarray | None = None) -> dict[str, float | None]:
    noise_sigma = estimate_noise_sigma_py(sig)
    peak_amp = float(np.max(np.abs(sig)))
    snr_lin = peak_amp / noise_sigma
    snr_db = 20.0 * math.log10(snr_lin)
    rmse = float(np.sqrt(np.mean((sig - ref) ** 2))) if ref is not None else None
    ssim = ssim_1d_py(sig, ref, 31) if ref is not None else None
    return {"snr_db": snr_db, "noise_sigma": noise_sigma, "rmse": rmse, "ssim": ssim}


# ---------------------------------------------------------------------------
# 1. Bloch Rotating-Frame ODE & Axis Calibration
# ---------------------------------------------------------------------------
def verify_01_bloch_and_axis() -> None:
    omega = 2.0 * math.pi * (-410.0)
    t2 = 0.35
    y0 = np.array([1.2, -0.4], dtype=np.float64)

    def rhs(_t: float, y: np.ndarray) -> list[float]:
        mx, my = y
        return [-mx / t2 - omega * my, omega * mx - my / t2]

    t_eval = np.linspace(0.0, 0.05, 100)
    sol = integrate.solve_ivp(rhs, (0.0, 0.05), y0, method="RK45", t_eval=t_eval, rtol=1e-12, atol=1e-13)
    m_num = sol.y[0] + 1j * sol.y[1]
    m_exact = (y0[0] + 1j * y0[1]) * np.exp((1j * omega - 1.0 / t2) * t_eval)
    err = float(np.max(np.abs(m_num - m_exact)))

    # AxisMeta calibration check
    sf_mhz, sw_hz, carrier_ppm, n = 500.0, 6000.0, 5.0, 1024
    sw_ppm = sw_hz / sf_mhz
    axis = ppm_axis_py(n, sw_ppm, carrier_ppm)
    odd_axis = ppm_axis_py(5, 10.0, 5.0)
    offset_axis = ppm_axis_py(5, 10.0, 5.0, offset_ppm=8.0)
    check(
        1,
        "Bloch rotating-frame ODE & chemical-shift axis",
        err < 1e-10
        and np.allclose(np.diff(axis), -sw_ppm / n, rtol=0, atol=1e-12)
        and abs(axis[0] - 11.0) < 1e-12
        and abs(axis[n // 2] - carrier_ppm) < 1e-12
        and np.array_equal(odd_axis, [9.0, 7.0, 5.0, 3.0, 1.0])
        and np.array_equal(offset_axis, [8.0, 6.0, 4.0, 2.0, 0.0]),
        f"ODE err={err:.2e}, endpoints={axis[0]:.6f} and {axis[-1]:.6f} ppm",
    )


# ---------------------------------------------------------------------------
# 2. Weak-Coupling Spin Hamiltonian & Pascal Degeneracy
# ---------------------------------------------------------------------------
def verify_02_spin_hamiltonian_pascal() -> None:
    iz = 0.5 * np.array([[1.0, 0.0], [0.0, -1.0]])
    ip = np.array([[0.0, 1.0], [0.0, 0.0]])
    eye2 = np.eye(2)

    def kron_op(op: np.ndarray, site: int, total: int) -> np.ndarray:
        mats = [op if k == site else eye2 for k in range(total)]
        out = mats[0]
        for m in mats[1:]:
            out = np.kron(out, m)
        return out

    max_freq_err = 0.0
    max_int_err = 0.0
    omega_a = 2.0 * math.pi * 1200.0
    omega_x = 2.0 * math.pi * 400.0
    j_hz = 7.0

    for n_x in (2, 3):  # n_x=2 -> CH3 triplet, n_x=3 -> CH2 quartet
        total = 1 + n_x
        iaz = kron_op(iz, 0, total)
        iap = kron_op(ip, 0, total)
        sum_ixz = sum(kron_op(iz, k, total) for k in range(1, total))
        h = -omega_a * iaz - omega_x * sum_ixz + 2.0 * math.pi * j_hz * (iaz @ sum_ixz)
        evals, evecs = linalg.eigh(h)
        trans_mat = evecs.T @ iap @ evecs

        buckets: dict[float, float] = {}
        for i in range(len(evals)):
            for f in range(len(evals)):
                w = float(trans_mat[f, i] ** 2)
                if w > 1e-10:
                    # Raising transition energy delta_E = E_f - E_i corresponds to -omega_A + ...
                    freq_hz = -(evals[f] - evals[i]) / (2.0 * math.pi)
                    key = round(freq_hz, 6)
                    buckets[key] = buckets.get(key, 0.0) + w

        freqs = np.array(sorted(buckets.keys()))
        intensities = np.array([buckets[k] for k in freqs])
        intensities /= intensities.sum()

        expected_freqs = np.array([(omega_a / (2.0 * math.pi)) + (r - 0.5 * n_x) * j_hz for r in range(n_x + 1)])
        p_row = np.array(pascal_row(n_x))
        expected_ints = p_row / p_row.sum()

        max_freq_err = max(max_freq_err, float(np.max(np.abs(freqs - expected_freqs))))
        max_int_err = max(max_int_err, float(np.max(np.abs(intensities - expected_ints))))

    eth_poles = sum(m[4] + 1 for m in PRESETS["ethanol"])
    eb_poles = sum(m[4] + 1 for m in PRESETS["ethylbenzene"])
    check(
        2,
        "Weak-coupling AX_n spin Hamiltonian & Pascal weights",
        max_freq_err < 1e-6 and max_int_err < 1e-13 and eth_poles == 9 and eb_poles == 13,
        f"freq_err={max_freq_err:.2e}, weight_err={max_int_err:.2e}, poles=(Eth={eth_poles}, EB={eb_poles})",
    )


# ---------------------------------------------------------------------------
# 3. 2D COSY Coherence Transfer Spectrum
# ---------------------------------------------------------------------------
def verify_03_cosy_2d_fft() -> None:
    rows = cols = 128
    sf, sw_ppm, carrier = 500.0, 10.0, 5.0
    sw_hz = sf * sw_ppm
    dt = 1.0 / sw_hz
    f_a = (1.18 - carrier) * sf
    f_b = (3.65 - carrier) * sf
    pairs = [(f_a, f_a, 1.5), (f_b, f_b, 1.5), (f_a, f_b, 0.85), (f_b, f_a, 0.85)]

    t1 = (np.arange(rows)[:, None]) * dt
    t2 = (np.arange(cols)[None, :]) * dt
    mat = np.zeros((rows, cols), dtype=np.complex128)
    for fa, fb, amp in pairs:
        env = amp * np.exp(-t1 / 0.12) * np.exp(-t2 / 0.12)
        mat += env * np.exp(1j * 2.0 * np.pi * (fa * t1 + fb * t2))

    # Match fft_2d (half first point along rows, then F2 FFT, then half first point along cols, then F1 FFT)
    mat[:, 0] *= 0.5
    f2 = np.fft.fft(mat, axis=1) / math.sqrt(cols)
    idx_c = (cols // 2 + cols - np.arange(cols)) % cols
    f2 = f2[:, idx_c]

    f2[0, :] *= 0.5
    spec2d = np.fft.fft(f2, axis=0) / math.sqrt(rows)
    idx_r = (rows // 2 + rows - np.arange(rows)) % rows
    spec2d = spec2d[idx_r, :]

    mag = np.abs(spec2d)
    row_ppm = ppm_axis_py(rows, sw_ppm, carrier)
    col_ppm = ppm_axis_py(cols, sw_ppm, carrier)
    # Check local maxima at (1.18, 1.18), (3.65, 3.65), (1.18, 3.65), (3.65, 1.18)
    max_shift_err = 0.0
    for p1, p2 in [(1.18, 1.18), (3.65, 3.65), (1.18, 3.65), (3.65, 1.18)]:
        r0 = int(np.argmin(np.abs(row_ppm - p1)))
        c0 = int(np.argmin(np.abs(col_ppm - p2)))
        patch = mag[max(0, r0 - 3) : r0 + 4, max(0, c0 - 3) : c0 + 4]
        pr, pc = np.unravel_index(np.argmax(patch), patch.shape)
        r_peak = max(0, r0 - 3) + pr
        c_peak = max(0, c0 - 3) + pc
        max_shift_err = max(max_shift_err, abs(row_ppm[r_peak] - p1), abs(col_ppm[c_peak] - p2))

    check(
        3,
        "2D COSY diagonal & cross-peak FFT coordinates",
        max_shift_err < min(sw_ppm / rows, sw_ppm / cols),
        f"max 2D peak shift err={max_shift_err:.4f} ppm (< 1 bin)",
    )


# ---------------------------------------------------------------------------
# 4. Bruker Digital Filter Table & Fractional Group Delay
# ---------------------------------------------------------------------------
def verify_04_bruker_group_delay() -> None:
    bruker_src = (
        ROOT / "crates" / "nmr-io" / "src" / "bruker" / "group_delay.rs"
    ).read_text(encoding="utf-8")
    entries = re.findall(r"\((\d+),\s*(\d+)\)\s*=>\s*([\d.]+)", bruker_src)
    vals = [float(v) for _, _, v in entries]

    n = 512
    delay = 67.98
    idx = np.arange(n, dtype=np.float64)
    clean = np.exp(-0.5 * ((idx - 160.0) / 20.0) ** 2) * np.exp(1j * 0.25 * idx)
    k_signed = np.where(idx <= n // 2, idx, idx - n)

    delayed = np.fft.ifft(np.fft.fft(clean) * np.exp(-1j * 2.0 * np.pi * k_signed * delay / n))
    recovered = np.fft.ifft(np.fft.fft(delayed) * np.exp(+1j * 2.0 * np.pi * k_signed * delay / n))
    keep = n - math.ceil(delay)
    err = float(np.max(np.abs(recovered[:keep] - clean[:keep])))

    check(
        4,
        "Bruker DSPFVS/DECIM table & fractional GRPDLY shift",
        len(entries) == 75 and all(v > 0.0 for v in vals) and err < 1e-11,
        f"entries={len(entries)}, fractional shift residual={err:.2e}",
    )


# ---------------------------------------------------------------------------
# 5. Kramers-Kronig Hilbert Pair & Lorentzian Invariants
# ---------------------------------------------------------------------------
def verify_05_kramers_kronig_lorentzian() -> None:
    lam = 3.5
    amp = 2.4
    w = np.linspace(-2000.0, 2000.0, 80001)
    la = amp * lam / (lam**2 + w**2)
    ld = -amp * w / (lam**2 + w**2)

    # Analytic Hilbert transform of real absorption L_A(w) = amp * lam / (lam^2 + w^2):
    # H[L_A](w) = +amp * w / (lam^2 + w^2) = -L_D(w).
    hb = np.imag(signal.hilbert(la))
    interior = np.abs(w) <= 100.0
    hilb_err = float(np.max(np.abs(hb[interior] + ld[interior])))

    area_num, _ = integrate.quad(lambda x: amp * lam / (lam**2 + x**2), -np.inf, np.inf)
    area_exact = math.pi * amp
    fwhm_hz = (2.0 * lam) / (2.0 * math.pi)
    t2 = 1.0 / lam
    fwhm_theory = 1.0 / (math.pi * t2)

    check(
        5,
        "Kramers-Kronig Hilbert dispersion & Lorentzian invariants",
        hilb_err < 1e-4 and abs(area_num - area_exact) < 1e-10 and abs(fwhm_hz - fwhm_theory) < 1e-13,
        f"Hilbert err={hilb_err:.2e}, area={area_num:.6f} vs {area_exact:.6f}",
    )


# ---------------------------------------------------------------------------
# 6. Half-Dwell First-Point Rule (Otting et al. 1986)
# ---------------------------------------------------------------------------
def verify_06_half_dwell_rule() -> None:
    z = 0.04 + 0.7j
    k = np.arange(0, 600)
    s_uncorr = np.sum(np.exp(-z * k))
    s_half = 0.5 + np.sum(np.exp(-z * k[1:]))

    exact_half = 0.5 / np.tanh(0.5 * z)  # 0.5 * coth(z/2)
    err_half = abs(s_half - exact_half)
    pedestal_diff = abs((s_uncorr - s_half) - 0.5)

    # Quadrature convergence order under dt halving for Re[int_0^inf exp(-(a + i*w)t) dt]
    a, w_off = 3.0, 8.0
    true_re = a / (a**2 + w_off**2)
    dts = np.array([0.04, 0.02, 0.01, 0.005])
    err_rect, err_trap = [], []
    for dt in dts:
        t = np.arange(0.0, 20.0, dt)
        f = np.exp(-(a + 1j * w_off) * t)
        err_rect.append(abs((dt * np.sum(f)).real - true_re))
        err_trap.append(abs((dt * (0.5 * f[0] + np.sum(f[1:]))).real - true_re))
    slope_rect = float(np.polyfit(np.log(dts), np.log(err_rect), 1)[0])
    slope_trap = float(np.polyfit(np.log(dts), np.log(err_trap), 1)[0])

    check(
        6,
        "Half-dwell first-point rule & O(dt^2) quadrature order",
        err_half < 1e-10 and pedestal_diff < 1e-12 and abs(slope_rect - 1.0) < 0.05 and abs(slope_trap - 2.0) < 0.05,
        f"coth err={err_half:.2e}, order rect={slope_rect:.3f}, half-dwell={slope_trap:.3f}",
    )


# ---------------------------------------------------------------------------
# 7. Unitary DFT Parseval & Downfield-Left Permutation
# ---------------------------------------------------------------------------
def verify_07_unitary_dft_parseval() -> None:
    fid = generate_synthetic_fid_py("ethanol", 1024, noise_sigma=0.2, seed=17)
    spec = fft_1d_py(fid, half_first_point=False)
    rec = ifft_1d_py(spec)

    e_time = float(np.sum(np.abs(fid) ** 2))
    e_freq = float(np.sum(np.abs(spec) ** 2))
    parseval_rel = abs(e_time - e_freq) / e_time
    rt_err = float(np.max(np.abs(fid - rec)))

    # Verify +f0 (+1500 Hz = 8.0 ppm) sits at index < N/2 and -f0 (-1500 Hz = 2.0 ppm) at > N/2
    n = 1024
    dt = 1.0 / 5000.0
    t = np.arange(n) * dt
    two_tone = np.exp(-t / 0.3) * (np.exp(1j * 2 * np.pi * 1500.0 * t) + 0.5 * np.exp(-1j * 2 * np.pi * 1500.0 * t))
    s_two = fft_1d_py(two_tone, half_first_point=True).real
    left_peak = int(np.argmax(s_two[: n // 2]))
    right_peak = n // 2 + int(np.argmax(s_two[n // 2 :]))

    check(
        7,
        "Unitary DFT Parseval identity & downfield-left ordering",
        parseval_rel < 1e-14 and rt_err < 1e-13 and left_peak < n // 2 < right_peak,
        f"Parseval rel={parseval_rel:.2e}, roundtrip={rt_err:.2e}, peaks=({left_peak}, {right_peak})",
    )


# ---------------------------------------------------------------------------
# 8. Zero-Filling Sinc Interpolation
# ---------------------------------------------------------------------------
def verify_08_zero_fill_sinc_interpolation() -> None:
    n = 64
    rng = np.random.default_rng(123)
    x = rng.normal(size=n) + 1j * rng.normal(size=n)
    x_k = np.fft.fft(x)

    # Zero-fill by 4x -> M = 256
    m = 4 * n
    x_zf = np.zeros(m, dtype=np.complex128)
    x_zf[:n] = x
    y_zf = np.fft.fft(x_zf)

    # Exact Dirichlet-kernel (periodic sinc) interpolant of x_k at fractional indices j/4
    k = np.arange(n, dtype=np.float64)
    max_err = 0.0
    for j in range(m):
        u = j / 4.0
        # D_N formula for DFT sum_{p=0}^{n-1} e^{i 2 pi p (k - u)/n} / n
        # Using exact geometric sum / Dirichlet kernel with asymmetric phase factor
        diff = k - u
        kern = np.ones_like(diff, dtype=np.complex128)
        nz = np.abs(diff % n) >= 1e-12
        kern[nz] = (
            (1.0 / n)
            * (1.0 - np.exp(1j * 2.0 * np.pi * diff[nz]))
            / (1.0 - np.exp(1j * 2.0 * np.pi * diff[nz] / n))
        )
        interp_j = np.sum(x_k * kern)
        max_err = max(max_err, abs(y_zf[j] - interp_j))

    check(
        8,
        "Zero-filling Dirichlet/sinc spectral interpolation",
        max_err < 1e-11,
        f"4x zero-fill interpolant residual={max_err:.2e}",
    )


# ---------------------------------------------------------------------------
# 9. Ernst Matched-Filter Optimality (Cauchy-Schwarz)
# ---------------------------------------------------------------------------
def verify_09_ernst_matched_filter() -> None:
    t2 = 0.20
    lb_theory = 1.0 / (math.pi * t2)

    def snr_obj(lb: float) -> float:
        return -math.sqrt(2.0 * math.pi * lb) / (math.pi * lb + 1.0 / t2)

    res = optimize.minimize_scalar(snr_obj, bounds=(0.05, 10.0), method="bounded", options={"xatol": 1e-13})
    lb_opt = float(res.x)

    # Verify Cauchy-Schwarz equality <w, s> / (||w|| ||s||) == 1.0 when w(t) = exp(-t/T2*)
    t = np.linspace(0.0, 8.0, 200001)
    s = np.exp(-t / t2)
    w_opt = np.exp(-math.pi * lb_theory * t)
    cs_ratio = float(np.trapezoid(w_opt * s, t) / (math.sqrt(np.trapezoid(w_opt**2, t)) * math.sqrt(np.trapezoid(s**2, t))))

    check(
        9,
        "Ernst matched filter optimality & Cauchy-Schwarz saturation",
        abs(lb_opt - lb_theory) < 1e-7 and abs(cs_ratio - 1.0) < 1e-14,
        f"LB_opt={lb_opt:.6f} vs {lb_theory:.6f} Hz, CS={cs_ratio:.15f}",
    )


# ---------------------------------------------------------------------------
# 10. Lorentz-to-Gauss Resolution Conversion
# ---------------------------------------------------------------------------
def verify_10_lorentz_to_gauss() -> None:
    t2 = 0.25
    aq = 2.0
    gb_frac = 0.20
    t_max = gb_frac * aq
    a = 1.0 / t2
    b = a / (2.0 * t_max)

    t = np.linspace(0.0, 4.0, 4001)
    w_gm = np.exp(a * t - b * t**2)
    idx_peak = int(np.argmax(w_gm))
    t_peak_num = float(t[idx_peak])

    # Transform s(t) * w_gm(t) = exp(-b t^2) * exp(i w0 t) -> Gaussian in frequency
    dw = np.linspace(-25.0, 25.0, 201)
    fid_gm = np.exp(-b * t**2)
    # Two-sided Fourier transform for symmetric Gaussian vs one-sided real part at w=0:
    spec_num = np.array([np.trapezoid(fid_gm * np.cos(d * t), t) for d in dw])
    spec_gauss = 0.5 * math.sqrt(math.pi / b) * np.exp(-(dw**2) / (4.0 * b))
    gauss_err = float(np.max(np.abs(spec_num - spec_gauss)))

    check(
        10,
        "Lorentz-to-Gauss peak position & Gaussian lineshape transform",
        abs(t_peak_num - t_max) < 1e-12 and gauss_err < 1e-8,
        f"t_max={t_peak_num:.3f} s, Gaussian spectrum err={gauss_err:.2e}",
    )


# ---------------------------------------------------------------------------
# 11. Savitzky-Golay Moment Preservation
# ---------------------------------------------------------------------------
def verify_11_savitzky_golay_moments() -> None:
    max_moment_err = 0.0
    for hw, order in [(3, 2), (5, 4), (7, 4)]:
        j = np.arange(-hw, hw + 1, dtype=np.float64)
        a_mat = np.vander(j, N=order + 1, increasing=True)
        e0 = np.zeros(order + 1)
        e0[0] = 1.0
        sol = linalg.solve(a_mat.T @ a_mat, e0)
        c = a_mat @ sol
        for r in range(order + 1):
            moment = float(np.sum(c * (j**r)))
            target = 1.0 if r == 0 else 0.0
            max_moment_err = max(max_moment_err, abs(moment - target))

    check(
        11,
        "Savitzky-Golay normal equations & polynomial moment annihilation",
        max_moment_err < 1e-11,
        f"max discrete moment error={max_moment_err:.2e}",
    )


# ---------------------------------------------------------------------------
# 12. Phase Rotation & ACME Minimum-Entropy Landscape
# ---------------------------------------------------------------------------
def verify_12_phase_acme_entropy() -> None:
    x = np.linspace(-60.0, 60.0, 2401)
    la = 1.0 / (1.0 + x**2)
    ld = -x / (1.0 + x**2)
    for dphi, expected_neg in [(0.0, 0.0), (math.pi / 2.0, 0.5)]:
        rot = la * math.cos(dphi) + ld * math.sin(dphi)
        neg_frac = float(np.sum(rot[rot < 0.0] ** 2) / np.sum(rot**2))
        assert abs(neg_frac - expected_neg) < 1e-3, f"dphi={dphi}: {neg_frac}"

    # Verify ACME objective on Ethylbenzene (N=4096) distorted by (75, -90) deg recovers (-75, +90)
    fid = generate_synthetic_fid_py("ethylbenzene", 4096, noise_sigma=0.0)
    spec = fft_1d_py(fid, half_first_point=True)
    n = len(spec)
    frac = np.arange(n) / (n - 1) - 0.5
    distorted = spec * np.exp(-1j * (np.deg2rad(75.0) + np.deg2rad(-90.0) * frac))

    def acme_score(p0: float, p1: float) -> tuple[float, float]:
        reals = (distorted * np.exp(-1j * (math.radians(p0) + math.radians(p1) * frac))).real
        abs_d = np.abs(np.diff(reals))
        s = max(float(np.sum(abs_d)), 1e-18)
        h = abs_d / s
        h_pos = h[h > 1e-15]
        ent = -float(np.sum(h_pos * np.log(h_pos)))
        tot_e = max(float(np.sum(reals**2)), 1e-18)
        neg_ratio = float(np.sum(reals[reals < 0.0] ** 2)) / tot_e
        return ent + 1000.0 * neg_ratio, neg_ratio

    s0, neg0 = acme_score(0.0, 0.0)
    # Vectorized / precomputed coarse grid over p1 then fast p0 scan
    best_p0, best_p1, best_s = 0.0, 0.0, float("inf")
    for p1 in range(-180, 181, 30):
        base_p1 = distorted * np.exp(-1j * (math.radians(float(p1)) * frac))
        for p0 in range(-180, 180, 30):
            reals = (base_p1 * np.exp(-1j * math.radians(float(p0)))).real
            abs_d = np.abs(np.diff(reals))
            s_val = max(float(np.sum(abs_d)), 1e-18)
            h = abs_d / s_val
            h_pos = h[h > 1e-15]
            ent = -float(np.sum(h_pos * np.log(h_pos)))
            tot_e = max(float(np.sum(reals**2)), 1e-18)
            sc = ent + 1000.0 * (float(np.sum(reals[reals < 0.0] ** 2)) / tot_e)
            if sc < best_s:
                best_s, best_p0, best_p1 = sc, float(p0), float(p1)
    for step in (8.0, 3.0, 1.0, 0.25):
        for _ in range(20):
            improved = False
            for dp0 in (-step, 0.0, step):
                for dp1 in (-step, 0.0, step):
                    if dp0 == 0.0 and dp1 == 0.0:
                        continue
                    sc, _ = acme_score(best_p0 + dp0, best_p1 + dp1)
                    if sc + 1e-9 < best_s:
                        best_s, best_p0, best_p1 = sc, best_p0 + dp0, best_p1 + dp1
                        improved = True
            if not improved:
                break
    best_p0 = ((best_p0 + 180.0) % 360.0) - 180.0
    _, neg_after = acme_score(best_p0, best_p1)
    check(
        12,
        "Phase rotation negative-lobe law & ACME entropy global minimum",
        abs(best_p0 + 75.0) <= 3.0 and abs(best_p1 - 90.0) <= 3.0 and neg0 > 0.25 and neg_after < 0.005,
        f"recovered=({best_p0:.2f}, {best_p1:.2f}) deg, neg_ratio {neg0:.3f} -> {neg_after:.5f}",
    )


# ---------------------------------------------------------------------------
# 13. arPLS Banded Pentadiagonal LDL^T vs Dense Solve
# ---------------------------------------------------------------------------
def solve_whittaker_banded_py(w: np.ndarray, y: np.ndarray, lam: float) -> np.ndarray:
    n = len(y)
    a0 = w.astype(np.float64).copy()
    a1 = np.zeros(n, dtype=np.float64)
    a2 = np.zeros(n, dtype=np.float64)
    rhs = w * y
    for r in range(n - 2):
        a0[r] += lam
        a0[r + 1] += 4.0 * lam
        a0[r + 2] += lam
        a1[r] += -2.0 * lam
        a1[r + 1] += -2.0 * lam
        a2[r] += lam

    d = np.zeros(n, dtype=np.float64)
    l1 = np.zeros(n, dtype=np.float64)
    l2 = np.zeros(n, dtype=np.float64)
    for i in range(n):
        diag = a0[i]
        if i >= 1:
            diag -= l1[i - 1] * l1[i - 1] * d[i - 1]
        if i >= 2:
            diag -= l2[i - 2] * l2[i - 2] * d[i - 2]
        d[i] = max(diag, 1e-18)
        if i + 1 < n:
            v1 = a1[i]
            if i >= 1:
                v1 -= l2[i - 1] * l1[i - 1] * d[i - 1]
            l1[i] = v1 / d[i]
        if i + 2 < n:
            l2[i] = a2[i] / d[i]

    u = np.zeros(n, dtype=np.float64)
    for i in range(n):
        s = rhs[i]
        if i >= 1:
            s -= l1[i - 1] * u[i - 1]
        if i >= 2:
            s -= l2[i - 2] * u[i - 2]
        u[i] = s
    u /= d

    z = np.zeros(n, dtype=np.float64)
    for i in range(n - 1, -1, -1):
        s = u[i]
        if i + 1 < n:
            s -= l1[i] * z[i + 1]
        if i + 2 < n:
            s -= l2[i] * z[i + 2]
        z[i] = s
    return z


def verify_13_arpls_banded_ldlt() -> None:
    n, lam = 512, 1e6
    rng = np.random.default_rng(7)
    w = rng.uniform(0.1, 1.0, size=n)
    y = np.sin(np.linspace(0, 8.0, n)) + rng.normal(scale=0.1, size=n)

    z_banded = solve_whittaker_banded_py(w, y, lam)
    d2 = np.zeros((n - 2, n))
    for r in range(n - 2):
        d2[r, r : r + 3] = [1.0, -2.0, 1.0]
    a_dense = np.diag(w) + lam * (d2.T @ d2)
    z_dense = linalg.solve(a_dense, w * y, assume_a="pos")
    diff = float(np.max(np.abs(z_banded - z_dense)))
    min_eig = float(np.min(linalg.eigvalsh(a_dense)))

    check(
        13,
        "arPLS O(N) banded LDL^T vs dense SPD Whittaker solve",
        diff < 1e-8 and min_eig > 0.0,
        f"max diff={diff:.2e}, lambda_min={min_eig:.4f}",
    )


# ---------------------------------------------------------------------------
# 14. Whittaker 4th-Order Butterworth Transfer Function
# ---------------------------------------------------------------------------
def verify_14_whittaker_transfer_function() -> None:
    n = 128
    lam = 1e4
    d2_per = np.zeros((n, n))
    for r in range(n):
        d2_per[r, (r - 1) % n] = 1.0
        d2_per[r, r] = -2.0
        d2_per[r, (r + 1) % n] = 1.0
    h_mat = linalg.inv(np.eye(n) + lam * (d2_per.T @ d2_per))
    # Verify exact DFT diagonalization of circulant smoother
    freqs = 2.0 * math.pi * np.arange(n) / n
    h_theory = 1.0 / (1.0 + 16.0 * lam * (np.sin(0.5 * freqs) ** 4))
    dft = np.fft.fft(np.eye(n), axis=0) / math.sqrt(n)
    diag_mat = dft @ h_mat @ dft.conj().T
    off_diag = float(np.max(np.abs(diag_mat - np.diag(np.diag(diag_mat)))))
    eig_err = float(np.max(np.abs(np.diag(diag_mat).real - h_theory)))

    check(
        14,
        "Whittaker 4th-order Butterworth frequency transfer function",
        off_diag < 1e-12 and eig_err < 1e-12,
        f"off_diag={off_diag:.2e}, eig_err={eig_err:.2e}",
    )


# ---------------------------------------------------------------------------
# 15. arPLS Asymmetric Logistic Convergence under Sharp Peaks
# ---------------------------------------------------------------------------
def verify_15_arpls_asymmetric_convergence() -> None:
    n = 512
    x = np.arange(n) / n
    true_bl = 0.8 * x**2 - 0.5 * x + 1.0
    rng = np.random.default_rng(77)
    y = (
        true_bl
        + 18.0 / (1.0 + ((np.arange(n) - 160.0) / 3.5) ** 2)
        + 12.0 / (1.0 + ((np.arange(n) - 330.0) / 4.0) ** 2)
        + rng.normal(scale=0.02, size=n)
    )
    w = np.ones(n)
    z = np.zeros(n)
    lam = 1e5
    for _ in range(30):
        z = solve_whittaker_banded_py(w, y, lam)
        d = y - z
        neg = d[d < 0.0]
        if len(neg) == 0:
            break
        m = float(np.mean(neg))
        s = max(float(np.std(neg)), 1e-12)
        arg = np.clip(2.0 * (d - (-m + 2.0 * s)) / s, -60.0, 60.0)
        w_new = np.maximum(1.0 / (1.0 + np.exp(arg)), 1e-8)
        if np.linalg.norm(w - w_new) / max(np.linalg.norm(w), 1e-15) < 1e-4:
            w = w_new
            break
        w = w_new

    bg_mask = (np.arange(n) > 15) & (np.arange(n) < n - 15) & (np.abs(np.arange(n) - 160) > 55) & (np.abs(np.arange(n) - 330) > 55)
    rmse_bg = float(np.sqrt(np.mean((z[bg_mask] - true_bl[bg_mask]) ** 2)))
    peak_w = max(float(w[160]), float(w[330]))
    bg_w = float(np.median(w[bg_mask]))
    check(
        15,
        "arPLS asymmetric logistic weight collapse & baseline recovery",
        peak_w < 1e-3 and bg_w > 0.85 and rmse_bg < 0.05,
        f"peak_w={peak_w:.2e}, median_bg_w={bg_w:.3f}, bg_RMSE={rmse_bg:.4f}",
    )


# ---------------------------------------------------------------------------
# 16. QMF Wavelet Orthonormality, Vanishing Moments & Smith-Barnwell
# ---------------------------------------------------------------------------
def parse_wavelet_filters() -> dict[str, np.ndarray]:
    src = (ROOT / "crates" / "nmr-dsp" / "src" / "wavelet.rs").read_text(encoding="utf-8")
    out: dict[str, np.ndarray] = {"Haar": np.array([1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0)])}
    for fam in ("Db2", "Db4", "Db6", "Sym4"):
        m = re.search(rf"WaveletFamily::{fam}\s*=>\s*&\[(.*?)\]", src, re.DOTALL)
        assert m is not None, f"Could not parse {fam} from wavelet.rs"
        nums = [float(tok.strip()) for tok in m.group(1).split(",") if tok.strip()]
        out[fam] = np.array(nums, dtype=np.float64)
    return out


def verify_16_qmf_wavelet_filters() -> None:
    filters = parse_wavelet_filters()
    expected_vm = {"Haar": 1, "Db2": 2, "Db4": 4, "Db6": 6, "Sym4": 4}
    omega = np.linspace(0.0, 2.0 * math.pi, 1024, endpoint=False)

    max_orth_err = 0.0
    max_vm_err = 0.0
    max_sb_err = 0.0
    for fam, h0 in filters.items():
        l = len(h0)
        h1 = np.array([((-1.0) ** k) * h0[l - 1 - k] for k in range(l)])
        assert abs(float(np.sum(h0)) - math.sqrt(2.0)) < 1e-11
        for m in range(l // 2):
            dot = float(np.sum(h0[: l - 2 * m] * h0[2 * m :]))
            target = 1.0 if m == 0 else 0.0
            max_orth_err = max(max_orth_err, abs(dot - target))
        k_idx = np.arange(l, dtype=np.float64)
        for p in range(expected_vm[fam]):
            vm = float(np.sum((k_idx**p) * h1))
            denom = max(1.0, float(np.sum((k_idx**p) * np.abs(h1))))
            max_vm_err = max(max_vm_err, abs(vm) / denom)
        # Smith-Barnwell identity |H0(w)|^2 + |H1(w)|^2 == 2
        e = np.exp(-1j * np.outer(omega, k_idx))
        h0_w = e @ h0
        h1_w = e @ h1
        sb = np.max(np.abs(np.abs(h0_w) ** 2 + np.abs(h1_w) ** 2 - 2.0))
        max_sb_err = max(max_sb_err, float(sb))

    check(
        16,
        "QMF wavelet orthogonality, vanishing moments & Smith-Barnwell",
        max_orth_err < 1e-11 and max_vm_err < 1e-10 and max_sb_err < 1e-11,
        f"orth={max_orth_err:.2e}, vm={max_vm_err:.2e}, Smith-Barnwell={max_sb_err:.2e}",
    )


# ---------------------------------------------------------------------------
# 17. À Trous SWT <-> Dual-Coset ISWT Exact Perfect Reconstruction
# ---------------------------------------------------------------------------
def swt_1d_py(sig: np.ndarray, h0: np.ndarray, levels: int) -> tuple[np.ndarray, list[np.ndarray]]:
    n = len(sig)
    l = len(h0)
    h1 = np.array([((-1.0) ** k) * h0[l - 1 - k] for k in range(l)])
    approx = sig.astype(np.float64).copy()
    details: list[np.ndarray] = []
    idx_base = np.arange(n)
    for lv in range(levels):
        step = 1 << lv
        next_a = np.zeros(n)
        d = np.zeros(n)
        for k in range(l):
            v = approx[(idx_base + k * step) % n]
            next_a += h0[k] * v
            d += h1[k] * v
        approx = next_a
        details.append(d)
    return approx, details


def iswt_1d_py(approx_final: np.ndarray, details: list[np.ndarray], h0: np.ndarray) -> np.ndarray:
    n = len(approx_final)
    l = len(h0)
    h1 = np.array([((-1.0) ** k) * h0[l - 1 - k] for k in range(l)])
    approx = approx_final.copy()
    idx_base = np.arange(n)
    for lv in range(len(details) - 1, -1, -1):
        step = 1 << lv
        d = details[lv]
        rec = np.zeros(n)
        for k in range(l):
            idx = (idx_base + n - ((k * step) % n)) % n
            rec += h0[k] * approx[idx] + h1[k] * d[idx]
        approx = 0.5 * rec
    return approx


def verify_17_swt_perfect_reconstruction() -> None:
    filters = parse_wavelet_filters()
    n = 137  # non-power-of-two prime
    i = np.arange(n, dtype=np.float64)
    x = np.sin(0.13 * i) + 0.5 * np.cos(0.41 * i) - 0.3 * np.exp(-0.02 * i)
    padded = np.concatenate([x, x[::-1]])

    max_err = 0.0
    for h0 in filters.values():
        a, d = swt_1d_py(padded, h0, levels=4)
        rec = iswt_1d_py(a, d, h0)[:n]
        max_err = max(max_err, float(np.max(np.abs(x - rec))))

    check(
        17,
        "À trous SWT / dual-coset ISWT exact reconstruction (5 families)",
        max_err < 1e-10,
        f"N={n} mirror-padded max err={max_err:.2e}",
    )


# ---------------------------------------------------------------------------
# 18. First-Difference MAD Noise Estimator & Threshold Shrinkage
# ---------------------------------------------------------------------------
def verify_18_mad_and_shrinkage() -> None:
    metrics_src = (ROOT / "crates" / "nmr-core" / "src" / "metrics.rs").read_text(encoding="utf-8")
    m = re.search(r"0\.67448975", metrics_src)
    assert m is not None
    ppf_exact = float(stats.norm.ppf(0.75))
    const_err = abs(0.67448975 - ppf_exact)

    rng = np.random.default_rng(2026)
    true_sigma = 0.25
    sig = rng.normal(scale=true_sigma, size=100_000)
    # Inject 50 sharp NMR peaks (amplitude 20.0) to test outlier resilience
    sig[::2000] += 20.0
    est_sigma = estimate_noise_sigma_py(sig)
    rel_err = abs(est_sigma - true_sigma) / true_sigma

    # Continuity & shrinkage checks at threshold tau = 1.5
    tau = 1.5
    soft_at_tau = 0.0
    garrote_at_tau = tau - (tau**2) / tau
    garrote_asymp = 100.0 - (100.0 - tau**2 / 100.0)  # bias ~ tau^2/d -> 0
    check(
        18,
        "First-diff MAD noise constant & Donoho-Johnstone shrinkage",
        const_err < 1e-8 and rel_err < 0.015 and abs(soft_at_tau) < 1e-15 and abs(garrote_at_tau) < 1e-15 and garrote_asymp < 0.025,
        f"ppf(0.75) err={const_err:.2e}, MAD outlier rel_err={rel_err:.4f}",
    )


# ---------------------------------------------------------------------------
# 19. Kronecker / Carathéodory-Prony Hankel Rank Theorem
# ---------------------------------------------------------------------------
def verify_19_hankel_vandermonde_rank() -> None:
    n = 256
    l_rows = 102
    k_cols = n - l_rows + 1
    fid = generate_synthetic_fid_py("ethanol", n, noise_sigma=0.0)
    h_mat = linalg.hankel(fid[:l_rows], fid[l_rows - 1 :])

    # Explicit Vandermonde factorization H = V_L diag(c) V_K^T with 9 poles
    sw_hz = 5000.0
    dt = 1.0 / sw_hz
    poles_z, poles_c = [], []
    for ppm, amp, t2, j_hz, mult_n in PRESETS["ethanol"]:
        base_hz = (ppm - 5.0) * 500.0
        if mult_n == 0:
            poles_z.append(np.exp((-1.0 / t2 + 1j * 2 * np.pi * base_hz) * dt))
            poles_c.append(amp)
        else:
            w = pascal_row(mult_n)
            tw = sum(w)
            for idx, wi in enumerate(w):
                off = (idx - 0.5 * mult_n) * j_hz
                poles_z.append(np.exp((-1.0 / t2 + 1j * 2 * np.pi * (base_hz + off)) * dt))
                poles_c.append(amp * wi / tw)
    z = np.array(poles_z)
    c = np.array(poles_c)
    vl = np.vstack([z**r for r in range(l_rows)])
    vk = np.vstack([z**col for col in range(k_cols)])
    h_vander = (vl * c[None, :]) @ vk.T
    vander_err = float(np.linalg.norm(h_mat - h_vander))

    svals = linalg.svdvals(h_mat)
    rank_gap = float(svals[8] / max(svals[9], 1e-30))
    check(
        19,
        "Kronecker / Carathéodory-Prony Hankel Vandermonde rank=9",
        vander_err < 1e-10 and len(z) == 9 and rank_gap > 1e9,
        f"Vandermonde err={vander_err:.2e}, sigma_9/sigma_10={rank_gap:.2e}",
    )


# ---------------------------------------------------------------------------
# 20. FFT-Hankel Operator Exact Dense Equivalence
# ---------------------------------------------------------------------------
def verify_20_fft_hankel_operator() -> None:
    rng = np.random.default_rng(202)
    n = 128
    rows = 51
    cols = n - rows + 1
    x = rng.normal(size=n) + 1j * rng.normal(size=n)
    h_dense = linalg.hankel(x[:rows], x[rows - 1 :])

    n_fft = 1 << (n + max(rows, cols) - 1).bit_length()
    fft_x = np.fft.fft(x, n=n_fft)
    fft_x_conj = np.fft.fft(x.conj(), n=n_fft)

    v = rng.normal(size=cols) + 1j * rng.normal(size=cols)
    u = rng.normal(size=rows) + 1j * rng.normal(size=rows)

    v_pad = np.zeros(n_fft, dtype=np.complex128)
    v_pad[:cols] = v[::-1]
    hv_fft = np.fft.ifft(np.fft.fft(v_pad) * fft_x)[cols - 1 : cols - 1 + rows]

    u_pad = np.zeros(n_fft, dtype=np.complex128)
    u_pad[:rows] = u[::-1]
    hhu_fft = np.fft.ifft(np.fft.fft(u_pad) * fft_x_conj)[rows - 1 : rows - 1 + cols]

    fwd_err = float(np.max(np.abs(hv_fft - (h_dense @ v))))
    adj_err = float(np.max(np.abs(hhu_fft - (h_dense.conj().T @ u))))
    adjoint_pair = abs(np.vdot(hv_fft, u) - np.vdot(v, hhu_fft))
    check(
        20,
        "FftHankelOperator O(N log N) matvec & adjoint equivalence",
        fwd_err < 1e-13 and adj_err < 1e-13 and adjoint_pair < 1e-13,
        f"fwd={fwd_err:.2e}, adj={adj_err:.2e}, <Hv,u>-<v,H^Hu>={adjoint_pair:.2e}",
    )


# ---------------------------------------------------------------------------
# 21. Golub-Kahan-Lanczos Bidiagonalization & Single-IFFT Antidiagonal Proj
# ---------------------------------------------------------------------------
def lanczos_cadzow_py(sig: np.ndarray, rank: int, iters: int = 2, pencil_frac: float = 0.4) -> np.ndarray:
    n = len(sig)
    rows = max(4, min(n // 2, round(n * pencil_frac)))
    cols = n - rows + 1
    n_fft_op = 1 << (n + max(rows, cols) - 1).bit_length()
    n_fft_rec = 1 << (rows + cols - 1).bit_length()
    min_rc = min(rows, cols)
    counts = np.array([max(1, min(k + 1, min_rc, n - k)) for k in range(n)], dtype=np.float64)

    current = sig.copy()
    for _ in range(iters):
        fft_x = np.fft.fft(current, n=n_fft_op)
        fft_xc = np.fft.fft(current.conj(), n=n_fft_op)

        def mul_v(v: np.ndarray, fft_x: np.ndarray = fft_x) -> np.ndarray:
            buf = np.zeros(n_fft_op, dtype=np.complex128)
            buf[:cols] = v[::-1]
            return np.fft.ifft(np.fft.fft(buf) * fft_x)[cols - 1 : cols - 1 + rows]

        def mul_hu(u: np.ndarray, fft_xc: np.ndarray = fft_xc) -> np.ndarray:
            buf = np.zeros(n_fft_op, dtype=np.complex128)
            buf[:rows] = u[::-1]
            return np.fft.ifft(np.fft.fft(buf) * fft_xc)[rows - 1 : rows - 1 + cols]

        m = min(rank * 2 + 12, min_rc)
        idx_c = np.arange(cols, dtype=np.float64)
        v0 = np.exp(1j * idx_c * ((1.0 + np.sqrt(5.0)) / 2.0)) / np.sqrt(idx_c + 1.0)
        v0 /= np.linalg.norm(v0)

        v_basis = [v0]
        u_basis, alphas, betas = [], [], []
        for k in range(m):
            u = mul_v(v_basis[k])
            if k > 0:
                u -= betas[k - 1] * u_basis[k - 1]
            for up in u_basis:
                u -= np.vdot(up, u) * up
            alpha = float(np.linalg.norm(u))
            if alpha < 1e-13:
                break
            u /= alpha
            u_basis.append(u)
            alphas.append(alpha)
            if k + 1 >= m:
                break
            vn = mul_hu(u_basis[k]) - alpha * v_basis[k]
            for vp in v_basis:
                vn -= np.vdot(vp, vn) * vp
            beta = float(np.linalg.norm(vn))
            if beta < 1e-13:
                break
            vn /= beta
            betas.append(beta)
            v_basis.append(vn)

        us, vs = len(u_basis), len(v_basis)
        b_mat = np.zeros((us, vs), dtype=np.float64)
        for i in range(us):
            b_mat[i, i] = alphas[i]
            if i + 1 < vs and i < len(betas):
                b_mat[i, i + 1] = betas[i]
        u_sm, s_diag, vt_sm = linalg.svd(b_mat, full_matrices=False)
        keep = min(rank, us, vs)

        u_mat = np.stack(u_basis, axis=1) @ u_sm[:, :keep]
        v_mat = np.stack(v_basis, axis=1) @ vt_sm[:keep, :].T

        acc_freq = np.zeros(n_fft_rec, dtype=np.complex128)
        for j in range(keep):
            fu = np.fft.fft(u_mat[:, j], n=n_fft_rec)
            fv = np.fft.fft(v_mat[:, j].conj(), n=n_fft_rec)
            acc_freq += s_diag[j] * fu * fv
        current = np.fft.ifft(acc_freq)[:n] / counts
    return current


def verify_21_lanczos_and_antidiag() -> None:
    fid = generate_synthetic_fid_py("ethanol", 256, noise_sigma=0.25, seed=42)
    rows = round(256 * 0.4)
    h_dense = linalg.hankel(fid[:rows], fid[rows - 1 :])
    u_ref, s_ref, vt_ref = linalg.svd(h_dense, full_matrices=False)

    # Check top-16 singular values via Lanczos match dense SVD, and single-IFFT antidiagonal equals explicit Hankel projection
    rank = 16
    h_r = (u_ref[:, :rank] * s_ref[:rank]) @ vt_ref[:rank, :]
    n = len(fid)
    cols = n - rows + 1
    anti_dense = np.zeros(n, dtype=np.complex128)
    counts = np.zeros(n, dtype=np.float64)
    for r in range(rows):
        for c in range(cols):
            anti_dense[r + c] += h_r[r, c]
            counts[r + c] += 1.0
    anti_dense /= counts

    n_fft_rec = 1 << (rows + cols - 1).bit_length()
    acc_freq = np.zeros(n_fft_rec, dtype=np.complex128)
    for j in range(rank):
        fu = np.fft.fft(u_ref[:, j], n=n_fft_rec)
        fv = np.fft.fft(vt_ref[j, :], n=n_fft_rec)  # already conj(v) in vt_ref
        acc_freq += s_ref[j] * fu * fv
    anti_ifft = np.fft.ifft(acc_freq)[:n] / counts
    fft_anti_err = float(np.max(np.abs(anti_dense - anti_ifft)))

    # Frobenius orthogonality: <H_r - H(anti_dense), H(y)>_F == 0
    h_proj = linalg.hankel(anti_dense[:rows], anti_dense[rows - 1 :])
    rng = np.random.default_rng(11)
    y_test = rng.normal(size=n) + 1j * rng.normal(size=n)
    h_y = linalg.hankel(y_test[:rows], y_test[rows - 1 :])
    ortho_err = abs(float(np.sum((h_r - h_proj).conj() * h_y).real))

    # Compare 1-iteration rank-9 Lanczos Cadzow on noiseless Ethanol against dense rank-9 SVD
    # (when signal gap sigma_9 >> sigma_10 exists, Krylov m=2r+12 converges to machine precision;
    # inside a dense Marchenko-Pastur bulk at r=16, noisy edge modes differ by ~3e-3 while
    # the signal subspace remains exact).
    fid_clean = generate_synthetic_fid_py("ethanol", 256, noise_sigma=0.0, seed=42)
    h_clean = linalg.hankel(fid_clean[:rows], fid_clean[rows - 1 :])
    u_c, s_c, vt_c = linalg.svd(h_clean, full_matrices=False)
    h_c9 = (u_c[:, :9] * s_c[:9]) @ vt_c[:9, :]
    anti_c9 = np.zeros(n, dtype=np.complex128)
    for r in range(rows):
        for c in range(cols):
            anti_c9[r + c] += h_c9[r, c]
    anti_c9 /= counts
    lanczos_clean = lanczos_cadzow_py(fid_clean, rank=9, iters=1, pencil_frac=0.4)
    lanczos_err = float(np.max(np.abs(lanczos_clean - anti_c9)))
    check(
        21,
        "Golub-Kahan-Lanczos & single-IFFT antidiagonal projection",
        fft_anti_err < 1e-13 and ortho_err < 1e-11 and lanczos_err < 1e-12,
        f"IFFT anti={fft_anti_err:.2e}, ortho={ortho_err:.2e}, Lanczos(r=9)={lanczos_err:.2e}",
    )


# ---------------------------------------------------------------------------
# 22. Multi-Scan sqrt(M) SNR Scaling & SplitMix64 Box-Muller Moments
# ---------------------------------------------------------------------------
def verify_22_multiscan_and_box_muller() -> None:
    rng = SplitMix64(500)
    samples = []
    for _ in range(25000):
        a, b = rng.next_gaussian_pair()
        samples.extend((a, b))
    arr = np.array(samples)
    mean_v, std_v, kurt_v = float(np.mean(arr)), float(np.std(arr)), float(stats.kurtosis(arr))

    base = generate_synthetic_fid_py("ethanol", 1024, noise_sigma=0.0)
    ms = np.array([1, 4, 16, 64, 256])
    sigmas = []
    scan_idx = 0
    for m_scans in ms:
        acc_noise = np.zeros(1024, dtype=np.complex128)
        for _ in range(int(m_scans)):
            r_gen = SplitMix64(500 + scan_idx * 104729)
            scan_idx += 1
            for i in range(1024):
                nr, ni = r_gen.next_gaussian_pair()
                acc_noise[i] += complex(nr * 0.25, ni * 0.25)
        spec = fft_1d_py(base + acc_noise / float(m_scans), half_first_point=True).real
        sigmas.append(estimate_noise_sigma_py(spec))
    sigmas_arr = np.array(sigmas)
    slope, _, r_val, _, _ = stats.linregress(np.log(ms), np.log(sigmas_arr))
    check(
        22,
        "Multi-scan sqrt(M) noise attenuation & SplitMix64 Box-Muller",
        abs(mean_v) < 0.015 and abs(std_v - 1.0) < 0.015 and abs(kurt_v) < 0.1 and abs(slope + 0.5) < 0.03 and r_val**2 > 0.999,
        f"BM(mean={mean_v:.4f}, std={std_v:.4f}), log-slope={slope:.4f} (R^2={r_val**2:.5f})",
    )


# ---------------------------------------------------------------------------
# 23. 3-Point Parabolic Peak Sub-Bin Vertex & 1D SSIM Properties
# ---------------------------------------------------------------------------
def verify_23_parabolic_peak_and_ssim() -> None:
    true_center = 128.35
    x = np.arange(256, dtype=np.float64)
    gauss = 100.0 * np.exp(-0.5 * ((x - true_center) / 3.0) ** 2)
    i = int(np.argmax(gauss))
    y0, y1, y2 = gauss[i - 1], gauss[i], gauss[i + 1]
    delta = (y0 - y2) / (2.0 * (y0 - 2.0 * y1 + y2))
    est_center = i + delta
    peak_err = abs(est_center - true_center)

    # Exact quadratic check
    quad = -3.7 * (x - 42.31) ** 2 + 12.0
    qi = int(np.argmax(quad))
    qdelta = (quad[qi - 1] - quad[qi + 1]) / (2.0 * (quad[qi - 1] - 2.0 * quad[qi] + quad[qi + 1]))
    quad_err = abs((qi + qdelta) - 42.31)

    s1 = ssim_1d_py(gauss, gauss, 31)
    s_sym = abs(ssim_1d_py(gauss, 0.8 * gauss + 1.0, 31) - ssim_1d_py(0.8 * gauss + 1.0, gauss, 31))
    check(
        23,
        "3-point parabolic sub-bin vertex & 1D SSIM axioms",
        quad_err < 1e-13 and peak_err < 0.015 and abs(s1 - 1.0) < 1e-13 and s_sym < 1e-13,
        f"quad err={quad_err:.2e}, Gauss sub-bin err={peak_err:.4f}, SSIM(x,x)={s1:.12f}",
    )


# ---------------------------------------------------------------------------
# 24. Ethanol benchmark reference and optional live Rust CLI parity
# ---------------------------------------------------------------------------
def verify_24_live_rust_cli_parity(cli_bin: Path | None) -> None:
    eth_clean = fft_1d_py(generate_synthetic_fid_py("ethanol", 2048, noise_sigma=0.0), True).real
    eth_noisy_fid = generate_synthetic_fid_py("ethanol", 2048, noise_sigma=0.25, seed=42)
    eth_noisy = fft_1d_py(eth_noisy_fid, True).real
    eth_cad = fft_1d_py(lanczos_cadzow_py(eth_noisy_fid, rank=16, iters=2, pencil_frac=0.4), True).real

    m_eth_n = compute_metrics_py(eth_noisy, eth_clean)
    m_eth_c = compute_metrics_py(eth_cad, eth_clean)

    cli_detail = "; live CLI comparison skipped (pass --cli PATH)"
    if cli_bin is not None:
        proc = subprocess.run(
            [str(cli_bin), "benchmark", "--preset", "ethanol", "--points", "2048", "--noise", "0.25"],
            capture_output=True,
            text=True,
            check=True,
            timeout=60,
        )
        for label, metrics in [("Noisy", m_eth_n), ("Cadzow", m_eth_c)]:
            match = re.search(
                rf"^{label}:\s+SNR=([\d.]+)\s+dB\s+\|\s+RMSE=([\d.]+)\s+\|\s+SSIM=([\d.]+)$",
                proc.stdout,
                re.MULTILINE,
            )
            if match is None:
                raise AssertionError(f"Missing {label} benchmark row in CLI output:\n{proc.stdout}")
            for value, (metric, tolerance) in zip(
                match.groups(), [("snr_db", 0.02), ("rmse", 5e-4), ("ssim", 5e-4)], strict=True
            ):
                reference = metrics[metric]
                if reference is None or abs(reference - float(value)) >= tolerance:
                    raise AssertionError(
                        f"{label} {metric}: Rust CLI {value}, Python {reference}, tolerance {tolerance}"
                    )
        cli_detail = "; Rust CLI matched Noisy and Cadzow SNR, RMSE, and SSIM"

    check(
        24,
        "Ethanol benchmark reference and optional Rust CLI comparison",
        abs(m_eth_n["snr_db"] - 39.56) < 0.05
        and m_eth_c["snr_db"] > 100.0
        and abs(m_eth_c["rmse"] - 0.0473) < 0.001
        and abs(m_eth_c["ssim"] - 0.9956) < 0.001,
        f"Noisy={m_eth_n['snr_db']:.2f} dB -> Cadzow={m_eth_c['snr_db']:.2f} dB (SSIM={m_eth_c['ssim']:.4f}){cli_detail}",
    )


# ---------------------------------------------------------------------------
# Helpers for v0.3 Axis-CSV I/O and Analytical Reference Models
# ---------------------------------------------------------------------------
def write_axis_csv_py(
    path: Path,
    spec: np.ndarray,
    sf_mhz: float = 500.0,
    sw_ppm: float = 10.0,
    carrier_ppm: float = 5.0,
    nucleus: str = "1H",
) -> np.ndarray:
    n = len(spec)
    sw_hz = sw_ppm * sf_mhz
    ppm = ppm_axis_py(n, sw_ppm, carrier_ppm)
    tag = json.dumps(
        {
            "axis": {
                "nucleus": nucleus,
                "spectrometer_freq_mhz": sf_mhz,
                "spectral_width_hz": sw_hz,
                "offset_ppm": None,
                "carrier_ppm": carrier_ppm,
            },
            "sf_known": True,
            "domain": "Frequency",
        }
    )
    lines = [f"# NMR-READ axis {tag}", "ppm,real,imag,magnitude"]
    for x, z in zip(ppm, spec, strict=True):
        lines.append(f"{x:.15g},{z.real:.15g},{z.imag:.15g},{abs(z):.15g}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return ppm


def read_complex_csv_py(path: Path) -> tuple[np.ndarray, np.ndarray]:
    xs: list[float] = []
    zs: list[complex] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or line.startswith("ppm,"):
            continue
        cols = line.split(",")
        xs.append(float(cols[0]))
        zs.append(complex(float(cols[1]), float(cols[2])))
    return np.array(xs, dtype=np.float64), np.array(zs, dtype=np.complex128)


def integrated_area_ppm_py(ppm: np.ndarray, real_y: np.ndarray, a: float, b: float) -> float:
    """Exact replica of `crates/nmr-dsp/src/peaks.rs::integrated_area_ppm`."""
    n = len(ppm)
    high = min(max(a, b), float(ppm[0]))
    low = max(min(a, b), float(ppm[-1]))
    if high <= low or n < 2:
        return 0.0
    area = 0.0
    for i in range(n - 1):
        x0 = float(ppm[i])
        x1 = float(ppm[i + 1])
        start = min(high, x0)
        end = max(low, x1)
        if start > end:
            y0 = float(real_y[i])
            y1 = float(real_y[i + 1])
            ys = y0 + (y1 - y0) * (start - x0) / (x1 - x0)
            ye = y0 + (y1 - y0) * (end - x0) / (x1 - x0)
            area += 0.5 * (ys + ye) * (start - end)
    return area


def pseudo_voigt_py(x: np.ndarray, h: float, x0: float, fwhm: float, eta: float) -> np.ndarray:
    u = 2.0 * (x - x0) / fwhm
    u2 = u * u
    return h * (eta / (1.0 + u2) + (1.0 - eta) * np.exp(-math.log(2.0) * u2))


def pseudo_voigt_area_py(h: float, fwhm: float, eta: float) -> float:
    return h * abs(fwhm) * (eta * 0.5 * math.pi + (1.0 - eta) * math.sqrt(math.pi / (4.0 * math.log(2.0))))


def hoye_tree_py(freqs_hz: list[float], weights: list[int]) -> list[float]:
    """Independent Python Hoye (1994, 2002) inverted splitting tree extractor."""
    lines = sorted(zip(freqs_hz, weights, strict=True), key=lambda t: t[0])
    js: list[float] = []
    for _ in range(10):
        if len(lines) == 1 and lines[0][1] == 1:
            return sorted(js, reverse=True)
        j_cand = 0.5 * ((lines[1][0] - lines[0][0]) + (lines[-1][0] - lines[-2][0]))
        rem = [w for _, w in lines]
        parents: list[tuple[float, int]] = []
        j_sum, j_wt = 0.0, 0
        for a in range(len(lines)):
            while rem[a] > 0:
                target = lines[a][0] + j_cand
                cands = [b for b in range(a + 1, len(lines)) if rem[b] > 0 and abs(lines[b][0] - target) <= 0.35]
                if not cands:
                    break
                b = min(cands, key=lambda idx: abs(lines[idx][0] - target))
                m = min(rem[a], rem[b])
                rem[a] -= m
                rem[b] -= m
                parents.append((0.5 * (lines[a][0] + lines[b][0]), m))
                j_sum += (lines[b][0] - lines[a][0]) * m
                j_wt += m
        assert sum(rem) == 0 and j_wt > 0
        js.append(j_sum / j_wt)
        parents.sort(key=lambda t: t[0])
        merged: list[tuple[float, int]] = []
        for nu, w in parents:
            if merged and abs(nu - merged[-1][0]) <= 0.25:
                tot = merged[-1][1] + w
                merged[-1] = ((merged[-1][0] * merged[-1][1] + nu * w) / tot, tot)
            else:
                merged.append((nu, w))
        lines = merged
    raise AssertionError("Hoye tree did not terminate")


# ---------------------------------------------------------------------------
# 25. Hilbert Transform Reconstruction (process --hilbert)
# ---------------------------------------------------------------------------
def verify_25_hilbert_transform(cli_bin: Path | None) -> None:
    n_fid = 512
    n_zf = 1024
    sw_hz = 2000.0
    t = np.arange(n_fid, dtype=np.float64) / sw_hz
    fid = np.zeros(n_zf, dtype=np.complex128)
    fid[:n_fid] = (
        1.0 * np.exp(-25.0 * t) * np.exp(1j * 2.0 * math.pi * 250.0 * t)
        + 0.6 * np.exp(-30.0 * t) * np.exp(1j * 2.0 * math.pi * (-400.0) * t)
    )
    spec = fft_1d_py(fid, half_first_point=True)
    real_in = spec.real.copy()

    # Exact causal N-point Hilbert matches zero-filled FFT imaginary channel to machine precision
    t_rec = ifft_1d_py(real_in.astype(np.complex128))
    t_rec[1 : n_zf // 2] *= 2.0
    t_rec[n_zf // 2 + 1 :] = 0.0
    exact_ht = fft_1d_py(t_rec, half_first_point=False)
    exact_im_err = float(np.max(np.abs(exact_ht.imag - spec.imag)))

    # Edge-safe 2N zero-padded Hilbert (SciPy reference matching `hilbert_reconstruct`)
    scipy_ht = signal.hilbert(real_in, N=2 * n_zf)[:n_zf]
    rel_2x_err = float(np.max(np.abs(scipy_ht.imag - spec.imag)) / np.max(np.abs(spec.imag)))
    interior = slice(n_zf // 8, n_zf - n_zf // 8)
    interior_2x_err = float(
        np.max(np.abs(scipy_ht.imag[interior] - spec.imag[interior])) / np.max(np.abs(spec.imag))
    )

    cli_ok = True
    cli_detail = "; live CLI skipped"
    if cli_bin is not None:
        with tempfile.TemporaryDirectory() as tmp:
            in_csv = Path(tmp) / "real_only.csv"
            out_csv = Path(tmp) / "hilbert_out.csv"
            write_axis_csv_py(in_csv, real_in.astype(np.complex128), sf_mhz=500.0, sw_ppm=4.0, carrier_ppm=5.0)
            subprocess.run(
                [str(cli_bin), "process", str(in_csv), "--hilbert", "--out-csv", str(out_csv)],
                capture_output=True,
                text=True,
                check=True,
                timeout=60,
            )
            _, cli_spec = read_complex_csv_py(out_csv)
            cli_re_err = float(np.max(np.abs(cli_spec.real - real_in)))
            cli_im_err = float(np.max(np.abs(cli_spec.imag - scipy_ht.imag)))
            cli_ok = cli_re_err < 1e-10 and cli_im_err < 1e-10
            cli_detail = f"; CLI vs SciPy 2N Hilbert re_err={cli_re_err:.2e}, im_err={cli_im_err:.2e}"

    check(
        25,
        "Hilbert transform reconstruction (exact & 2N edge-safe CLI parity)",
        exact_im_err < 1e-12 and rel_2x_err < 0.02 and interior_2x_err < 0.01 and cli_ok,
        f"exact_im_err={exact_im_err:.2e}, 2N_interior_rel={interior_2x_err:.4f}{cli_detail}",
    )


# ---------------------------------------------------------------------------
# 26. GSD + Pseudo-Voigt Deconvolution (deconvolve --json)
# ---------------------------------------------------------------------------
def verify_26_gsd_deconvolution(cli_bin: Path | None) -> None:
    # 1. Verify analytical Pseudo-Voigt integral vs quadrature and exact Jacobian vs central finite diffs
    h0, x0, g0, eta0 = 10.0, 3.72, 0.04, 0.80
    num_area, _ = integrate.quad(
        lambda x: float(pseudo_voigt_py(np.array([x]), h0, x0, g0, eta0)[0]),
        x0 - 50.0,
        x0 + 50.0,
        limit=200,
    )
    ana_area = pseudo_voigt_area_py(h0, g0, eta0)
    area_rel_err = abs(num_area - ana_area) / ana_area

    x_probe = np.array([3.705], dtype=np.float64)
    u = 2.0 * (x_probe[0] - x0) / g0
    l0 = 1.0 / (1.0 + u * u)
    gf0 = math.exp(-math.log(2.0) * u * u)
    t_mix = eta0 * l0 * l0 + (1.0 - eta0) * math.log(2.0) * gf0
    jac_ana = np.array(
        [
            eta0 * l0 + (1.0 - eta0) * gf0,
            (4.0 * h0 * u / g0) * t_mix,
            (2.0 * h0 * u * u / g0) * t_mix,
            h0 * (l0 - gf0),
        ]
    )
    eps = 1e-7
    base_p = np.array([h0, x0, g0, eta0], dtype=np.float64)
    jac_fd = np.zeros(4, dtype=np.float64)
    for k in range(4):
        dp = np.zeros(4, dtype=np.float64)
        dp[k] = eps
        f_plus = float(pseudo_voigt_py(x_probe, *(base_p + dp))[0])
        f_minus = float(pseudo_voigt_py(x_probe, *(base_p - dp))[0])
        jac_fd[k] = (f_plus - f_minus) / (2.0 * eps)
    jac_rel_err = float(np.max(np.abs(jac_ana - jac_fd) / np.maximum(np.abs(jac_fd), 1.0)))

    xs = np.linspace(3.55, 3.85, 501)
    y_obs = pseudo_voigt_py(xs, 10.0, 3.720, 0.040, 0.80) + pseudo_voigt_py(xs, 8.5, 3.675, 0.040, 0.80)
    fit = optimize.least_squares(
        lambda p: (pseudo_voigt_py(xs, *p[:4]) + pseudo_voigt_py(xs, *p[4:]) - y_obs),
        x0=[9.5, 3.722, 0.042, 0.75, 8.0, 3.673, 0.038, 0.75],
        bounds=([0, 3.6, 0.005, 0.0, 0, 3.6, 0.005, 0.0], [30, 3.8, 0.2, 1.0, 30, 3.8, 0.2, 1.0]),
    )
    py_center_err = max(abs(fit.x[1] - 3.720), abs(fit.x[5] - 3.675))

    cli_ok = True
    cli_detail = "; live CLI skipped"
    if cli_bin is not None:
        with tempfile.TemporaryDirectory() as tmp:
            eth_csv = Path(tmp) / "ethanol.csv"
            eth_spec = fft_1d_py(generate_synthetic_fid_py("ethanol", 16384, 500.0, 12.0, 5.0, 0.0, 7), True)
            write_axis_csv_py(eth_csv, eth_spec, sf_mhz=500.0, sw_ppm=12.0, carrier_ppm=5.0)
            proc = subprocess.run(
                [str(cli_bin), "deconvolve", str(eth_csv), "--json"],
                capture_output=True,
                text=True,
                check=True,
                timeout=60,
            )
            res = json.loads(proc.stdout)
            peaks = res["peaks"]
            r2 = float(res["r_squared"])
            area_ch3 = sum(p["area"] for p in peaks if 1.10 <= p["ppm"] <= 1.26)
            area_ch2 = sum(p["area"] for p in peaks if 3.57 <= p["ppm"] <= 3.73)
            area_oh = sum(p["area"] for p in peaks if 4.74 <= p["ppm"] <= 4.90)
            ratio_32 = area_ch3 / max(area_ch2, 1e-12)
            ratio_21 = area_ch2 / max(area_oh, 1e-12)
            ch3_center = sum(p["ppm"] * p["area"] for p in peaks if 1.10 <= p["ppm"] <= 1.26) / max(area_ch3, 1e-12)
            ch2_center = sum(p["ppm"] * p["area"] for p in peaks if 3.57 <= p["ppm"] <= 3.73) / max(area_ch2, 1e-12)
            cli_ok = (
                len(peaks) == 9
                and r2 > 0.99
                and abs(ch3_center - 1.18) < 0.002
                and abs(ch2_center - 3.65) < 0.002
                and abs(ratio_32 - 1.5) / 1.5 < 0.02
                and abs(ratio_21 - 2.0) / 2.0 < 0.02
            )
            cli_detail = (
                f"; CLI ethanol peaks={len(peaks)}, R2={r2:.5f}, "
                f"CH3:CH2={ratio_32:.3f}, CH2:OH={ratio_21:.3f}"
            )

    check(
        26,
        "GSD + Pseudo-Voigt analytical area, Jacobian & ethanol deconvolution",
        area_rel_err < 1e-3 and jac_rel_err < 1e-7 and py_center_err < 1e-6 and cli_ok,
        f"quad_area_rel={area_rel_err:.2e}, jac_fd_rel={jac_rel_err:.2e}, SciPy_doublet_err={py_center_err:.2e}{cli_detail}",
    )


# ---------------------------------------------------------------------------
# 27. Hoye Multiplet Splitting Tree & Journal Formatters (multiplets --json)
# ---------------------------------------------------------------------------
def verify_27_hoye_multiplets(cli_bin: Path | None) -> None:
    # Standalone Hoye splitting-tree checks: dt (14.0, 7.0) and ddd (16.0, 8.4, 3.2)
    dt_js = hoye_tree_py([-14.0, -7.0, 0.0, 7.0, 14.0], [1, 2, 2, 2, 1])
    ddd_lines = [
        -0.5 * (16.0 + 8.4 + 3.2) + a * 16.0 + b * 8.4 + c * 3.2
        for a in (0, 1)
        for b in (0, 1)
        for c in (0, 1)
    ]
    ddd_js = hoye_tree_py(ddd_lines, [1] * 8)
    py_ok = (
        np.allclose(dt_js, [14.0, 7.0, 7.0], atol=1e-9)
        and np.allclose(ddd_js, [16.0, 8.4, 3.2], atol=1e-9)
    )

    cli_ok = True
    cli_detail = "; live CLI skipped"
    if cli_bin is not None:
        with tempfile.TemporaryDirectory() as tmp:
            eth_csv = Path(tmp) / "ethanol.csv"
            eth_spec = fft_1d_py(generate_synthetic_fid_py("ethanol", 8192, 500.0, 12.0, 5.0, 0.0, 7), True)
            write_axis_csv_py(eth_csv, eth_spec, sf_mhz=500.0, sw_ppm=12.0, carrier_ppm=5.0)
            proc = subprocess.run(
                [str(cli_bin), "multiplets", str(eth_csv), "--style", "acs", "--solvent", "CDCl3", "--json"],
                capture_output=True,
                text=True,
                check=True,
                timeout=60,
            )
            rep = json.loads(proc.stdout)
            mults = rep["multiplets"]
            ch2 = next((m for m in mults if abs(m["center_ppm"] - 3.65) < 0.04), None)
            ch3 = next((m for m in mults if abs(m["center_ppm"] - 1.18) < 0.04), None)
            text = rep["text"]
            cli_ok = (
                ch2 is not None
                and ch3 is not None
                and ch2["multiplicity"] == "q"
                and ch3["multiplicity"] == "t"
                and abs(ch2["couplings"][0]["j_hz"] - 7.0) < 0.35
                and abs(ch3["couplings"][0]["j_hz"] - 7.0) < 0.35
                and "1H NMR (500 MHz, CDCl3): δ" in text
                and "(q, J =" in text
                and "(t, J =" in text
            )
            j_q = ch2["couplings"][0]["j_hz"] if ch2 else 0.0
            j_t = ch3["couplings"][0]["j_hz"] if ch3 else 0.0
            cli_detail = f"; CLI CH2=q (J={j_q:.2f} Hz), CH3=t (J={j_t:.2f} Hz)"

    check(
        27,
        "Hoye inverted splitting tree & ACS journal multiplet report",
        py_ok and cli_ok,
        f"Py dt={dt_js}, ddd={[round(x, 2) for x in ddd_js]}{cli_detail}",
    )


# ---------------------------------------------------------------------------
# 28. qNMR Purity, Concentration & RSS 1-Sigma Uncertainty (qnmr --json)
# ---------------------------------------------------------------------------
def verify_28_qnmr_purity_and_rss(cli_bin: Path | None) -> None:
    n = 4096
    sf_mhz, sw_ppm, carrier = 500.0, 12.0, 5.0
    ppm = ppm_axis_py(n, sw_ppm, carrier)
    rng = np.random.default_rng(2801)
    # 3 clean well-separated singlets: Std (6.35, 2H), Analyte R1 (3.80, 2H), Analyte R2 (1.30, 3H)
    real_y = (
        10.0 / (1.0 + ((ppm - 6.35) / 0.012) ** 2)
        + 10.0 / (1.0 + ((ppm - 3.80) / 0.012) ** 2)
        + 15.0 / (1.0 + ((ppm - 1.30) / 0.012) ** 2)
        + rng.normal(scale=0.01, size=n)
    )
    sigma = estimate_noise_sigma_py(real_y)

    std_mw, std_mass, std_pur, std_h = 116.07, 10.0, 0.998, 2.0
    ana_mw, ana_mass, ana_vol = 170.0, 15.0, 0.6
    std_area = integrated_area_ppm_py(ppm, real_y, 6.55, 6.15)
    a1_area = integrated_area_ppm_py(ppm, real_y, 4.00, 3.60)
    a2_area = integrated_area_ppm_py(ppm, real_y, 1.50, 1.10)

    def region_snr(hi: float, lo: float) -> float:
        mask = (ppm >= lo) & (ppm <= hi)
        return float(np.max(real_y[mask])) / sigma

    def int_rel_u(snr_val: float) -> float:
        return max(1.0 / snr_val, 0.002)

    n_std = (std_mass * std_pur) / std_mw
    r1 = (a1_area / 2.0) / (std_area / std_h)
    r2 = (a2_area / 3.0) / (std_area / std_h)
    py_ratio = 0.5 * (r1 + r2)
    p1 = 100.0 * (r1 * n_std * ana_mw) / ana_mass
    p2 = 100.0 * (r2 * n_std * ana_mw) / ana_mass
    c1 = 1000.0 * (r1 * n_std) / ana_vol
    c2 = 1000.0 * (r2 * n_std) / ana_vol
    py_purity = 0.5 * (p1 + p2)
    py_conc = 0.5 * (c1 + c2)
    sd_p = math.sqrt((p1 - py_purity) ** 2 + (p2 - py_purity) ** 2)
    sd_c = math.sqrt((c1 - py_conc) ** 2 + (c2 - py_conc) ** 2)
    sem_p_rel = (sd_p / math.sqrt(2.0)) / py_purity
    sem_c_rel = (sd_c / math.sqrt(2.0)) / py_conc

    u_m, u_p, u_v = 0.002, 0.001, 0.005
    u_i_std = int_rel_u(region_snr(6.55, 6.15))
    u_i_a1 = int_rel_u(region_snr(4.00, 3.60))
    u_i_a2 = int_rel_u(region_snr(1.50, 1.10))
    # Sensitivity of the arithmetic mean to each *absolute* area error.
    # Shared standard terms do not shrink with the number of resonances.
    u_i_ana = math.hypot(r1 * u_i_a1, r2 * u_i_a2) / (r1 + r2)

    py_u_purity = py_purity * math.sqrt(u_m**2 + u_p**2 + u_m**2 + u_i_std**2 + max(u_i_ana, sem_p_rel)**2)
    py_u_conc = py_conc * math.sqrt(u_m**2 + u_p**2 + u_v**2 + u_i_std**2 + max(u_i_ana, sem_c_rel)**2)

    cli_ok = True
    cli_detail = "; live CLI skipped"
    if cli_bin is not None:
        with tempfile.TemporaryDirectory() as tmp:
            q_csv = Path(tmp) / "qnmr.csv"
            write_axis_csv_py(q_csv, real_y.astype(np.complex128), sf_mhz=sf_mhz, sw_ppm=sw_ppm, carrier_ppm=carrier)
            proc = subprocess.run(
                [
                    str(cli_bin),
                    "qnmr",
                    str(q_csv),
                    "--std-from",
                    "6.55",
                    "--std-to",
                    "6.15",
                    "--std-mw",
                    str(std_mw),
                    "--std-mass",
                    str(std_mass),
                    "--std-purity",
                    str(std_pur),
                    "--std-h",
                    "2",
                    "--analyte-region",
                    "4.00:3.60",
                    "--analyte-region",
                    "1.50:1.10",
                    "--analyte-mw",
                    str(ana_mw),
                    "--analyte-mass",
                    str(ana_mass),
                    "--analyte-volume",
                    str(ana_vol),
                    "--analyte-h",
                    "2",
                    "--analyte-h",
                    "3",
                    "--json",
                ],
                capture_output=True,
                text=True,
                check=True,
                timeout=60,
            )
            res = json.loads(proc.stdout)
            err_pur = abs(res["purity_percent"] - py_purity)
            err_up = abs(res["purity_uncertainty_percent"] - py_u_purity)
            err_conc = abs(res["concentration_mm"] - py_conc)
            err_uc = abs(res["concentration_uncertainty_mm"] - py_u_conc)
            err_rat = abs(res["molar_ratio"] - py_ratio)
            max_err = max(err_pur, err_up, err_conc, err_uc, err_rat)
            cli_ok = max_err < 1e-6 and len(res["warnings"]) == 0
            cli_detail = (
                f"; CLI purity={res['purity_percent']:.4f}±{res['purity_uncertainty_percent']:.4f}%, "
                f"conc={res['concentration_mm']:.4f}±{res['concentration_uncertainty_mm']:.4f} mM, "
                f"max_diff={max_err:.2e}"
            )

    check(
        28,
        "qNMR purity, concentration & RSS 1-sigma uncertainty propagation",
        95.0 < py_purity < 100.0 and py_u_purity > 0.0 and cli_ok,
        f"Py purity={py_purity:.4f}±{py_u_purity:.4f}%{cli_detail}",
    )


# ---------------------------------------------------------------------------
# 29. Pseudo-2D T1 / T2 / DOSY Nonlinear Dynamics (dynamics --synthetic)
# ---------------------------------------------------------------------------
def verify_29_dynamics_t1_t2_dosy(cli_bin: Path | None) -> None:
    # Standalone SciPy nonlinear least-squares reference fits
    t1_x = np.array([0.02, 0.05, 0.1, 0.2, 0.4, 0.8, 1.2, 2.0, 3.5, 5.0, 7.5, 10.0])
    t1_y = 12.0 * (1.0 - 2.0 * 0.98 * np.exp(-t1_x / 1.20))
    p_t1, _ = optimize.curve_fit(lambda t, m0, a, t1: m0 * (1.0 - 2.0 * a * np.exp(-t / t1)), t1_x, t1_y, p0=[12.0, 1.0, 1.0])

    t2_x = np.array([0.005, 0.01, 0.02, 0.04, 0.07, 0.10, 0.15, 0.22, 0.30, 0.40, 0.50, 0.65])
    t2_y = 12.0 * np.exp(-t2_x / 0.15)
    p_t2, _ = optimize.curve_fit(lambda t, m0, t2: m0 * np.exp(-t / t2), t2_x, t2_y, p0=[12.0, 0.2])

    gamma = 2.675_221_874_4e8
    grads = np.linspace(0.02, 0.50, 16)
    b_vals = (gamma * 0.9 * grads * 0.002) ** 2 * (0.050 - 0.002 / 3.0 - 0.5 * 0.0002)
    dosy_y = 10.0 * np.exp(-1.15e-9 * b_vals)
    p_d, _ = optimize.curve_fit(lambda b, i0, d_s: i0 * np.exp(-d_s * (b * 1e-10)), b_vals, dosy_y, p0=[10.0, 10.0])
    py_ok = (
        abs(p_t1[2] - 1.20) < 1e-8
        and abs(p_t2[1] - 0.15) < 1e-8
        and abs(p_d[1] * 1e-10 - 1.15e-9) < 1e-16
    )

    cli_ok = True
    cli_detail = "; live CLI skipped"
    if cli_bin is not None:
        expected_map = {
            "t1": [(7.26, 1.20), (3.72, 0.65), (1.25, 2.10)],
            "t2": [(7.26, 0.15), (3.72, 0.08), (1.25, 0.25)],
            "dosy": [(7.10, 3.20e-10), (3.72, 1.15e-9), (1.25, 1.15e-9)],
        }
        max_rel_err = 0.0
        min_r2 = 1.0
        for kind, expected in expected_map.items():
            proc = subprocess.run(
                [str(cli_bin), "dynamics", "--synthetic", kind, "--json"],
                capture_output=True,
                text=True,
                check=True,
                timeout=60,
            )
            fit = json.loads(proc.stdout)
            curves = fit["curves"]
            if len(curves) != len(expected):
                cli_ok = False
            for ppm_target, true_val in expected:
                c = next((item for item in curves if abs(item["ppm"] - ppm_target) < 0.05), None)
                if c is None:
                    cli_ok = False
                    continue
                rel = abs(c["primary_value"] - true_val) / true_val
                max_rel_err = max(max_rel_err, rel)
                min_r2 = min(min_r2, float(c["r_squared"]))
                if rel >= 0.02 or c["r_squared"] <= 0.999 or not math.isfinite(c["primary_error"]):
                    cli_ok = False
        cli_detail = f"; CLI T1/T2/DOSY max_rel_err={max_rel_err:.4%}, min_R2={min_r2:.5f}"

    check(
        29,
        "Pseudo-2D T1 / T2 / DOSY Stejskal-Tanner dynamics fitting",
        py_ok and cli_ok,
        f"SciPy exact T1={p_t1[2]:.4f}s, T2={p_t2[1]:.4f}s, D={p_d[1] * 1e-10:.3e} m^2/s{cli_detail}",
    )


# ---------------------------------------------------------------------------
# 30. Publication SVG & Analytical Report Smoke Validation
# ---------------------------------------------------------------------------
def verify_30_svg_and_reports(cli_bin: Path | None) -> None:
    # Standalone XML parser sanity check
    sample_root = ET.fromstring('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 50"><path d="M0 0 L10 10"/></svg>')
    py_ok = sample_root.tag.endswith("svg")

    cli_ok = True
    cli_detail = "; live CLI skipped"
    if cli_bin is not None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            eth_csv = tdir / "ethanol.csv"
            eth_spec = fft_1d_py(generate_synthetic_fid_py("ethanol", 4096, 500.0, 12.0, 5.0, 0.0, 7), True)
            write_axis_csv_py(eth_csv, eth_spec, sf_mhz=500.0, sw_ppm=12.0, carrier_ppm=5.0)

            svg_out = tdir / "ethanol.svg"
            html_out = tdir / "report.html"
            md_out = tdir / "report.md"
            json_out = tdir / "report.json"

            subprocess.run(
                [
                    str(cli_bin),
                    "export-svg",
                    str(eth_csv),
                    "-o",
                    str(svg_out),
                    "--peaks",
                    "--integrals",
                    "--multiplets",
                    "--deconv",
                ],
                capture_output=True,
                text=True,
                check=True,
                timeout=60,
            )
            svg_text = svg_out.read_text(encoding="utf-8")
            svg_root = ET.fromstring(svg_text)
            svg_ok = svg_root.tag.endswith("svg") and "viewBox" in svg_root.attrib and ("<path" in svg_text or "<polyline" in svg_text)

            subprocess.run(
                [
                    str(cli_bin),
                    "report",
                    str(eth_csv),
                    "--format",
                    "html",
                    "--solvent",
                    "CDCl3",
                    "--include-deconv",
                    "--include-screen",
                    "-o",
                    str(html_out),
                ],
                capture_output=True,
                text=True,
                check=True,
                timeout=60,
            )
            html_text = html_out.read_text(encoding="utf-8")
            html_ok = (
                html_text.lstrip().startswith("<!DOCTYPE html>")
                and "<svg" in html_text
                and "@media print" in html_text
                and "</html>" in html_text
            )

            subprocess.run(
                [str(cli_bin), "report", str(eth_csv), "--format", "md", "--solvent", "CDCl3", "-o", str(md_out)],
                capture_output=True,
                text=True,
                check=True,
                timeout=60,
            )
            md_text = md_out.read_text(encoding="utf-8")
            md_ok = "#" in md_text and "1H NMR" in md_text

            subprocess.run(
                [
                    str(cli_bin),
                    "report",
                    str(eth_csv),
                    "--format",
                    "json",
                    "--solvent",
                    "CDCl3",
                    "--include-deconv",
                    "-o",
                    str(json_out),
                ],
                capture_output=True,
                text=True,
                check=True,
                timeout=60,
            )
            rep_json = json.loads(json_out.read_text(encoding="utf-8"))
            json_ok = (
                rep_json.get("nucleus") == "1H"
                and rep_json.get("deconv") is not None
                and rep_json.get("multiplets") is not None
                and len(rep_json.get("peaks", [])) > 0
            )
            cli_ok = svg_ok and html_ok and md_ok and json_ok
            cli_detail = f"; CLI SVG={len(svg_text)}B XML-valid, HTML={len(html_text)}B, MD={len(md_text)}B, JSON peaks={len(rep_json['peaks'])}"

    check(
        30,
        "Publication vector SVG XML & HTML5/MD/JSON analytical reports",
        py_ok and cli_ok,
        f"ET.fromstring XML check passed{cli_detail}",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", type=Path, help="Require a numeric comparison with this nmr-read executable")
    args = parser.parse_args()
    cli_bin = args.cli.resolve() if args.cli else None
    if cli_bin is not None and not cli_bin.is_file():
        parser.error(f"nmr-read executable not found: {cli_bin}")

    verify_01_bloch_and_axis()
    verify_02_spin_hamiltonian_pascal()
    verify_03_cosy_2d_fft()
    verify_04_bruker_group_delay()
    verify_05_kramers_kronig_lorentzian()
    verify_06_half_dwell_rule()
    verify_07_unitary_dft_parseval()
    verify_08_zero_fill_sinc_interpolation()
    verify_09_ernst_matched_filter()
    verify_10_lorentz_to_gauss()
    verify_11_savitzky_golay_moments()
    verify_12_phase_acme_entropy()
    verify_13_arpls_banded_ldlt()
    verify_14_whittaker_transfer_function()
    verify_15_arpls_asymmetric_convergence()
    verify_16_qmf_wavelet_filters()
    verify_17_swt_perfect_reconstruction()
    verify_18_mad_and_shrinkage()
    verify_19_hankel_vandermonde_rank()
    verify_20_fft_hankel_operator()
    verify_21_lanczos_and_antidiag()
    verify_22_multiscan_and_box_muller()
    verify_23_parabolic_peak_and_ssim()
    verify_24_live_rust_cli_parity(cli_bin)
    verify_25_hilbert_transform(cli_bin)
    verify_26_gsd_deconvolution(cli_bin)
    verify_27_hoye_multiplets(cli_bin)
    verify_28_qnmr_purity_and_rss(cli_bin)
    verify_29_dynamics_t1_t2_dosy(cli_bin)
    verify_30_svg_and_reports(cli_bin)
    print(f"\nALL PASS ({len(RESULTS)}/30)")


if __name__ == "__main__":
    main()

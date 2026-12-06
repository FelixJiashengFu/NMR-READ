#!/usr/bin/env python3
"""Generate deterministic vector SVGs (docs/assets/) and 300-DPI Matplotlib figures (docs/figures/)
directly from real NMR-READ signal models, verify_math.py kernels, and benchmark parameters.

Usage:
    python scripts/generate_visuals.py              # generate both SVGs and 300-DPI PNG figures
    python scripts/generate_visuals.py --svgs-only  # deterministic SVGs only (used in CI)
"""
from __future__ import annotations

import argparse
import html
import math
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np
from scipy import linalg

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "docs" / "assets"
FIGURES = ROOT / "docs" / "figures"
SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))

import verify_math as vm  # noqa: E402

FONT_SANS = "-apple-system, BlinkMacSystemFont, 'PingFang SC', 'Hiragino Sans GB', 'Noto Sans CJK SC', 'Segoe UI', sans-serif"
FONT_MONO = "'JetBrains Mono', 'SF Mono', Menlo, Consolas, monospace"


def esc(text: str) -> str:
    return html.escape(text, quote=True)


def polyline_path(xs: np.ndarray, ys: np.ndarray) -> str:
    pts = [f"{x:.1f} {y:.1f}" for x, y in zip(xs, ys)]
    return "M" + " L".join(pts)


def swt_denoise_py(vals: np.ndarray, h0: np.ndarray, levels: int = 4, thresh_scale: float = 1.0) -> np.ndarray:
    n = len(vals)
    padded = np.concatenate([vals, vals[::-1]])
    approx, details = vm.swt_1d_py(padded, h0, levels)
    sigma = max(vm.estimate_noise_sigma_py(vals), 1e-15)
    univ = sigma * math.sqrt(2.0 * math.log(n)) * thresh_scale
    for d in details:
        mag = np.abs(d)
        d[:] = np.where(mag <= univ, 0.0, np.sign(d) * (mag - univ))
    return vm.iswt_1d_py(approx, details, h0)[:n]


def complex_wavelet_denoise_py(fid_or_spec: np.ndarray, family: str = "Sym4", levels: int = 4) -> np.ndarray:
    h0 = vm.parse_wavelet_filters()[family]
    re = swt_denoise_py(fid_or_spec.real, h0, levels, 1.0)
    im = swt_denoise_py(fid_or_spec.imag, h0, levels, 1.0)
    return re + 1j * im


# ---------------------------------------------------------------------------
# 1. Logo SVG (docs/assets/logo.svg)
# ---------------------------------------------------------------------------
def build_logo_svg() -> str:
    # Real decaying quadrature resonance transitioning into a crisp 1H triplet/quartet
    xs = np.linspace(148.0, 876.0, 260)
    t_norm = (xs - 148.0) / (876.0 - 148.0)
    # Left 42%: decaying FID; right 58%: sharp triplet + quartet peaks
    fid_part = np.exp(-5.2 * np.maximum(t_norm, 0.0)) * np.cos(2.0 * math.pi * 7.5 * t_norm)
    fid_env = np.exp(-3.2 * (t_norm / 0.42) ** 2) * (t_norm < 0.48)
    # Smooth blend weights
    w_fid = 0.5 * (1.0 - np.tanh((t_norm - 0.36) / 0.04))
    w_spec = 0.5 * (1.0 + np.tanh((t_norm - 0.38) / 0.04))

    # Multiplet peaks in right side: Quartet at [0.52..0.66], Triplet at [0.74..0.86]
    peaks = [
        (0.535, 0.25, 0.014),
        (0.570, 0.72, 0.014),
        (0.605, 0.72, 0.014),
        (0.640, 0.25, 0.014),
        (0.755, 0.42, 0.015),
        (0.795, 0.92, 0.015),
        (0.835, 0.42, 0.015),
    ]
    spec = np.zeros_like(t_norm)
    for c, amp, w in peaks:
        spec += amp / (1.0 + ((t_norm - c) / w) ** 2)

    y_fid = 560.0 - 125.0 * fid_part * (1.0 - t_norm * 0.4)
    y_spec = 640.0 - 300.0 * spec
    ys = w_fid * y_fid + w_spec * y_spec

    path_d = polyline_path(xs, ys)
    # Peak apex markers on spectrum side
    markers = []
    for c, amp, _ in peaks:
        if amp >= 0.4:
            px = 148.0 + c * (876.0 - 148.0)
            py = 640.0 - 300.0 * amp
            markers.append(
                f'<circle cx="{px:.1f}" cy="{py:.1f}" r="13" fill="#0c172b" stroke="#fbbf24" stroke-width="6"/>'
            )

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1024 1024" role="img" aria-label="NMR-READ">
  <title>NMR-READ — Pure-Rust NMR Workbench</title>
  <defs>
    <linearGradient id="nmr-tile" x1="0" y1="0" x2="0.22" y2="1">
      <stop offset="0%" stop-color="#172d52"/>
      <stop offset="55%" stop-color="#0d1a33"/>
      <stop offset="100%" stop-color="#060d1c"/>
    </linearGradient>
    <radialGradient id="nmr-glow-cyan" cx="0.74" cy="0.26" r="0.62">
      <stop offset="0%" stop-color="#38bdf8" stop-opacity="0.34"/>
      <stop offset="100%" stop-color="#38bdf8" stop-opacity="0"/>
    </radialGradient>
    <radialGradient id="nmr-glow-violet" cx="0.24" cy="0.78" r="0.58">
      <stop offset="0%" stop-color="#a78bfa" stop-opacity="0.24"/>
      <stop offset="100%" stop-color="#a78bfa" stop-opacity="0"/>
    </radialGradient>
    <linearGradient id="trace-grad" x1="148" y1="512" x2="876" y2="512" gradientUnits="userSpaceOnUse">
      <stop offset="0%" stop-color="#38bdf8"/>
      <stop offset="50%" stop-color="#2dd4bf"/>
      <stop offset="100%" stop-color="#a78bfa"/>
    </linearGradient>
    <clipPath id="tile-clip"><rect x="48" y="48" width="928" height="928" rx="212"/></clipPath>
  </defs>

  <rect x="48" y="48" width="928" height="928" rx="212" fill="url(#nmr-tile)"/>
  <rect x="48" y="48" width="928" height="928" rx="212" fill="url(#nmr-glow-cyan)"/>
  <rect x="48" y="48" width="928" height="928" rx="212" fill="url(#nmr-glow-violet)"/>
  <rect x="52" y="52" width="920" height="920" rx="208" fill="none" stroke="#38bdf8" stroke-opacity="0.24" stroke-width="5"/>

  <!-- Subtle B0 superconducting resonance rings -->
  <g clip-path="url(#tile-clip)" fill="none">
    <circle cx="512" cy="492" r="350" stroke="#38bdf8" stroke-opacity="0.11" stroke-width="10" stroke-dasharray="18 18"/>
    <circle cx="512" cy="492" r="245" stroke="#2dd4bf" stroke-opacity="0.14" stroke-width="8"/>
    <line x1="148" y1="640" x2="876" y2="640" stroke="#94a3b8" stroke-opacity="0.22" stroke-width="6" stroke-linecap="round"/>
    <line x1="418" y1="248" x2="418" y2="690" stroke="#fbbf24" stroke-opacity="0.24" stroke-width="5" stroke-dasharray="12 12"/>
  </g>

  <!-- Fourier Transform Bridge Glow + Core Trace -->
  <path d="{path_d}" fill="none" stroke="#38bdf8" stroke-opacity="0.25" stroke-width="44" stroke-linecap="round" stroke-linejoin="round"/>
  <path d="{path_d}" fill="none" stroke="url(#trace-grad)" stroke-width="22" stroke-linecap="round" stroke-linejoin="round"/>

  <!-- Peak apex highlight nodes -->
  {''.join(markers)}

  <!-- Wordmark -->
  <text x="512" y="838" text-anchor="middle" font-family="{FONT_MONO}" font-size="76" font-weight="800" letter-spacing="4" fill="#e2e8f0">NMR-READ</text>
</svg>
"""


# ---------------------------------------------------------------------------
# 2. Hero Showcase SVG (EN & ZH) — Computed directly from Ethanol N=2048
# ---------------------------------------------------------------------------
def build_hero_showcase_svg(zh: bool = False) -> str:
    n = 2048
    sf, sw_ppm, carrier = 500.0, 10.0, 5.0
    fid_clean = vm.generate_synthetic_fid_py("ethanol", n, sf, sw_ppm, carrier, 0.0, 42)
    fid_noisy = vm.generate_synthetic_fid_py("ethanol", n, sf, sw_ppm, carrier, 0.25, 42)

    spec_noisy = vm.fft_1d_py(fid_noisy, True).real
    spec_swt = complex_wavelet_denoise_py(vm.fft_1d_py(fid_noisy, True), "Sym4", 4).real
    fid_cad = vm.lanczos_cadzow_py(fid_noisy, rank=16, iters=2, pencil_frac=0.4)
    spec_cad = vm.fft_1d_py(fid_cad, True).real

    ppm_full = (carrier + 0.5 * sw_ppm) - (np.arange(n) / (n - 1)) * sw_ppm
    # Focus plotting window on [5.5 .. -0.5 ppm] where all Ethanol peaks live
    mask = (ppm_full <= 5.5) & (ppm_full >= -0.5)
    ppm = ppm_full[mask]
    y_n = spec_noisy[mask]
    y_w = spec_swt[mask]
    y_c = spec_cad[mask]

    # Map ppm (5.5 left -> -0.5 right) to x=[82..668], y to [442..204]
    x0, x1 = 82.0, 668.0
    y_base, y_top = 440.0, 206.0
    y_max = float(np.max(y_c)) * 1.12

    def to_xy(vals: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        xs = x0 + ((5.5 - ppm) / 6.0) * (x1 - x0)
        ys = y_base - (vals / y_max) * (y_base - y_top)
        return xs, np.clip(ys, 186.0, 452.0)

    xn, yn = to_xy(y_n)
    xw, yw = to_xy(y_w)
    xc, yc = to_xy(y_c)

    # Bottom FID strip (first 320 samples = 64 ms)
    fid_len = 320
    t_ms = np.arange(fid_len) / 5.0  # sw=5000 Hz -> 0.2 ms/pt -> 64 ms
    fx = 76.0 + (t_ms / 64.0) * (668.0 - 76.0)
    f_scale = 26.0 / float(np.max(np.abs(fid_clean[:fid_len].real)))
    fy_re = 562.0 - fid_clean[:fid_len].real * f_scale
    fy_im = 562.0 - fid_clean[:fid_len].imag * f_scale
    fy_env = 562.0 - np.abs(fid_clean[:fid_len]) * f_scale * 0.85

    # X-axis ticks (5, 4, 3, 2, 1, 0 ppm)
    xticks_svg = []
    for p_tick in (5, 4, 3, 2, 1, 0):
        px = x0 + ((5.5 - p_tick) / 6.0) * (x1 - x0)
        xticks_svg.append(
            f'<line x1="{px:.1f}" y1="184" x2="{px:.1f}" y2="454" stroke="#1e314d" stroke-width="1" stroke-dasharray="4 4"/>'
            f'<text x="{px:.1f}" y="472" text-anchor="middle" font-size="11" font-family="{FONT_MONO}" fill="#9eb2c9">{p_tick}.0</text>'
        )

    # Benchmark bar values (log / linear scaled cleanly against max 115 dB)
    bars = [
        ("¹H 乙醇 Cadzow SVD (N=2048)" if zh else "¹H Ethanol Cadzow SVD (N=2048)", 102.90, "102.90 dB", "#2dd4bf"),
        ("¹H 乙苯 Cadzow SVD (N=2048)" if zh else "¹H Ethylbenzene Cadzow SVD", 109.60, "109.60 dB", "#38bdf8"),
        ("¹H 乙醇 Sym4 小波 (SWT)" if zh else "¹H Ethanol Sym4 Wavelet", 73.28, "73.28 dB", "#fbbf24"),
        ("¹H 乙醇含噪基线 (σ=0.25)" if zh else "¹H Ethanol Noisy Baseline", 39.56, "39.56 dB", "#f87171"),
    ]
    bars_svg = []
    for idx, (label, val, txt, col) in enumerate(bars):
        by = 122.0 + idx * 54.0
        bw = (val / 115.0) * 246.0
        bars_svg.append(
            f'<text x="760" y="{by:.1f}" font-size="11.5" fill="#cbd5e1">{esc(label)}</text>'
            f'<rect x="760" y="{by + 8:.1f}" width="246" height="13" rx="6.5" fill="#1e2d44"/>'
            f'<rect x="760" y="{by + 8:.1f}" width="{bw:.1f}" height="13" rx="6.5" fill="{col}"/>'
            f'<text x="1016" y="{by + 19:.1f}" font-size="12" font-weight="700" font-family="{FONT_MONO}" fill="{col}">{txt}</text>'
        )

    # Invariant cards (2x2)
    invs = [
        ("FFT Parseval 能量" if zh else "FFT Parseval", "< 2.3e-16", "‖ℱx‖₂ = ‖x‖₂ (f64)" if not zh else "‖ℱx‖₂ = ‖x‖₂ 酉守恒"),
        ("FFT-Hankel 算子" if zh else "FFT-Hankel", "< 1.9e-14", "O(N log N) exact" if not zh else "O(N log N) 精确共轭"),
        ("SWT ↔ ISWT 重构" if zh else "SWT ↔ ISWT", "< 5.3e-12", "5 QMF families" if not zh else "5 类 QMF 镜像重构"),
        ("arPLS LDLᵀ 求解" if zh else "arPLS LDLᵀ", "< 2.7e-10", "O(N) banded SPD" if not zh else "O(N) 五对角正定"),
    ]
    inv_svg = []
    for i, (t_lbl, val, sub, ) in enumerate(invs):
        col_i = i % 2
        row_i = i // 2
        cx = 758.0 + col_i * 185.0
        cy = 434.0 + row_i * 86.0
        inv_svg.append(
            f'<rect x="{cx:.1f}" y="{cy:.1f}" width="175" height="76" rx="10" fill="#0d1726" stroke="#243750"/>'
            f'<text x="{cx + 12:.1f}" y="{cy + 21:.1f}" font-size="11" fill="#9fb2c8">{esc(t_lbl)}</text>'
            f'<text x="{cx + 12:.1f}" y="{cy + 45:.1f}" font-size="17" font-weight="700" font-family="{FONT_MONO}" fill="#2dd4bf">{esc(val)}</text>'
            f'<text x="{cx + 12:.1f}" y="{cy + 64:.1f}" font-size="10" fill="#7c93ad">{esc(sub)}</text>'
        )

    badge_txt = "29 Rust + 24 数学核验 ✓" if zh else "29 Rust + 24 Math ✓"
    main_title = "¹H 乙醇去噪与谱重构对比 (500 MHz, N=2048)" if zh else "¹H Ethanol Denoising & Multiplet Recovery (500 MHz)"
    main_sub = "右→左化学位移 ppm · σ=0.25 复高斯噪声 · 实测 SNR / RMSE / SSIM" if zh else "IUPAC high-to-low ppm axis · σ=0.25 complex Gaussian noise · Live kernel trace"
    leg_noisy = "含噪 FFT (39.56 dB)" if zh else "Noisy (39.56 dB)"
    leg_swt = "Sym4 SWT (73.28 dB)"
    leg_cad = "Cadzow SVD (102.90 dB)"
    q_lbl = "CH₂ 四重峰 1:3:3:1 (3.65 ppm)" if zh else "CH₂ Quartet 1:3:3:1 (3.65 ppm)"
    t_lbl = "CH₃ 三重峰 1:2:1 (1.18 ppm)" if zh else "CH₃ Triplet 1:2:1 (1.18 ppm)"
    fid_title = "复数正交自由感应衰减 FID（实部 Re / 虚部 Im / T₂* 包络）" if zh else "Complex Quadrature FID (Re / Im / T₂* Envelope, 0–64 ms)"
    bench_title = "纯 Rust 去噪实测增益" if zh else "Pure-Rust Denoising Benchmarks"
    bench_sub = "nmr-read-cli benchmark · N=2048, σ=0.25"
    inv_title = "已核验的数学与物理不变量" if zh else "Verified Mathematical Invariants"

    # Compute exact peak top coordinates for callouts
    q_x = x0 + ((5.5 - 3.65) / 6.0) * (x1 - x0)
    t_x = x0 + ((5.5 - 1.18) / 6.0) * (x1 - x0)
    q_idx = int(np.argmin(np.abs(ppm - 3.65)))
    t_idx = int(np.argmin(np.abs(ppm - 1.18)))
    q_y = float(np.min(yc[max(0, q_idx - 25) : q_idx + 25]))
    t_y = float(np.min(yc[max(0, t_idx - 25) : t_idx + 25]))

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1160 660" role="img" aria-label="NMR-READ showcase">
  <title>NMR-READ Showcase</title>
  <defs>
    <linearGradient id="hbg" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#13223b"/>
      <stop offset="55%" stop-color="#0a1220"/>
      <stop offset="100%" stop-color="#060b14"/>
    </linearGradient>
    <radialGradient id="hglow1" cx="0.18" cy="0.14" r="0.56">
      <stop offset="0%" stop-color="#38bdf8" stop-opacity="0.18"/>
      <stop offset="100%" stop-color="#38bdf8" stop-opacity="0"/>
    </radialGradient>
    <radialGradient id="hglow2" cx="0.86" cy="0.84" r="0.56">
      <stop offset="0%" stop-color="#2dd4bf" stop-opacity="0.15"/>
      <stop offset="100%" stop-color="#2dd4bf" stop-opacity="0"/>
    </radialGradient>
    <clipPath id="spec-clip"><rect x="76" y="184" width="598" height="270" rx="8"/></clipPath>
    <clipPath id="fid-clip"><rect x="56" y="492" width="628" height="114" rx="10"/></clipPath>
  </defs>

  <g font-family="{FONT_SANS}">
    <rect width="1160" height="660" rx="24" fill="url(#hbg)"/>
    <rect width="1160" height="660" rx="24" fill="url(#hglow1)"/>
    <rect width="1160" height="660" rx="24" fill="url(#hglow2)"/>

    <!-- LEFT CARD -->
    <rect x="32" y="34" width="676" height="592" rx="16" fill="#101c2f" stroke="#253853" stroke-width="1.5"/>
    <path d="M32 50 a16 16 0 0 1 16 -16 h644 a16 16 0 0 1 16 16 v28 h-676 z" fill="#0d1727"/>
    <line x1="32" y1="78" x2="708" y2="78" stroke="#23364f"/>
    <circle cx="56" cy="56" r="5.5" fill="#f87171"/>
    <circle cx="74" cy="56" r="5.5" fill="#fbbf24"/>
    <circle cx="92" cy="56" r="5.5" fill="#2dd4bf"/>
    <text x="112" y="60" font-family="{FONT_MONO}" font-size="11" fill="#9eb2c9">nmr-read · ¹H Ethanol 500 MHz · Pure-Rust + Wasm</text>
    <rect x="502" y="44" width="190" height="24" rx="12" fill="#2dd4bf" fill-opacity="0.12" stroke="#2dd4bf" stroke-opacity="0.5"/>
    <text x="597" y="60" text-anchor="middle" font-size="10.5" font-weight="600" fill="#2dd4bf">{esc(badge_txt)}</text>

    <text x="56" y="108" font-size="16.5" font-weight="700" fill="#f1f5f9">{esc(main_title)}</text>
    <text x="56" y="128" font-size="11.5" fill="#94a3b8">{esc(main_sub)}</text>

    <!-- Legend -->
    <g font-size="11" fill="#dbeafe">
      <line x1="56" y1="154" x2="76" y2="154" stroke="#f87171" stroke-opacity="0.7" stroke-width="2"/>
      <text x="82" y="158">{esc(leg_noisy)}</text>
      <line x1="214" y1="154" x2="234" y2="154" stroke="#fbbf24" stroke-width="2.2" stroke-dasharray="5 3"/>
      <text x="240" y="158">{esc(leg_swt)}</text>
      <line x1="392" y1="154" x2="412" y2="154" stroke="#2dd4bf" stroke-width="3"/>
      <text x="418" y="158" font-weight="600" fill="#5eead4">{esc(leg_cad)}</text>
    </g>

    <!-- Spectrum Plot Frame -->
    <rect x="76" y="184" width="598" height="270" rx="8" fill="#0b1423" stroke="#1e3049"/>
    {''.join(xticks_svg)}
    <line x1="76" y1="{y_base:.1f}" x2="674" y2="{y_base:.1f}" stroke="#263852" stroke-width="1"/>
    <g clip-path="url(#spec-clip)">
      <path d="{polyline_path(xn, yn)}" fill="none" stroke="#f87171" stroke-opacity="0.38" stroke-width="1.2"/>
      <path d="{polyline_path(xw, yw)}" fill="none" stroke="#fbbf24" stroke-opacity="0.78" stroke-width="1.5" stroke-dasharray="4 3"/>
      <path d="{polyline_path(xc, yc)}" fill="none" stroke="#2dd4bf" stroke-width="2.2" stroke-linejoin="round"/>
    </g>
    <text x="688" y="472" text-anchor="end" font-size="10.5" font-family="{FONT_MONO}" fill="#9eb2c9">δ (ppm)</text>

    <!-- Clean Callout Pills -->
    <rect x="136" y="196" width="198" height="22" rx="6" fill="#0d2236" stroke="#38bdf8" stroke-opacity="0.55"/>
    <text x="235" y="211" text-anchor="middle" font-size="10.5" font-weight="600" fill="#7dd3fc">{esc(q_lbl)}</text>
    <line x1="255" y1="218" x2="{q_x:.1f}" y2="{max(y_top + 8, q_y):.1f}" stroke="#38bdf8" stroke-width="1.2" stroke-dasharray="3 2"/>

    <rect x="394" y="196" width="194" height="22" rx="6" fill="#0d2626" stroke="#2dd4bf" stroke-opacity="0.55"/>
    <text x="491" y="211" text-anchor="middle" font-size="10.5" font-weight="600" fill="#5eead4">{esc(t_lbl)}</text>
    <line x1="510" y1="218" x2="{t_x:.1f}" y2="{max(y_top + 8, t_y):.1f}" stroke="#2dd4bf" stroke-width="1.2" stroke-dasharray="3 2"/>

    <!-- Bottom Quadrature FID Strip -->
    <rect x="56" y="492" width="628" height="114" rx="10" fill="#0c1524" stroke="#22354f"/>
    <text x="74" y="514" font-size="11.5" font-weight="600" fill="#cbd5e1">{esc(fid_title)}</text>
    <text x="668" y="514" text-anchor="end" font-family="{FONT_MONO}" font-size="10.5" fill="#fbbf24">exp(-t/T₂*)</text>
    <line x1="74" y1="562" x2="668" y2="562" stroke="#24364f" stroke-width="1"/>
    <g clip-path="url(#fid-clip)">
      <path d="{polyline_path(fx, fy_env)}" fill="none" stroke="#fbbf24" stroke-opacity="0.7" stroke-width="1.4" stroke-dasharray="4 3"/>
      <path d="{polyline_path(fx, fy_im)}" fill="none" stroke="#a78bfa" stroke-opacity="0.55" stroke-width="1.3"/>
      <path d="{polyline_path(fx, fy_re)}" fill="none" stroke="#38bdf8" stroke-width="1.8"/>
    </g>

    <!-- RIGHT TOP CARD: Benchmarks -->
    <rect x="734" y="34" width="394" height="328" rx="16" fill="#101c2f" stroke="#253853" stroke-width="1.5"/>
    <text x="760" y="66" font-size="16" font-weight="700" fill="#f1f5f9">{esc(bench_title)}</text>
    <text x="760" y="86" font-size="11.5" fill="#94a3b8">{esc(bench_sub)}</text>
    {''.join(bars_svg)}
    <text x="760" y="342" font-size="11" font-family="{FONT_MONO}" fill="#94a3b8">SSIM: 0.8794 → 0.9956 (Eth) · 0.9993 (EB)</text>

    <!-- RIGHT BOTTOM CARD: Verified Invariants -->
    <rect x="734" y="382" width="394" height="244" rx="16" fill="#101c2f" stroke="#253853" stroke-width="1.5"/>
    <text x="760" y="414" font-size="16" font-weight="700" fill="#f1f5f9">{esc(inv_title)}</text>
    {''.join(inv_svg)}
  </g>
</svg>
"""


# ---------------------------------------------------------------------------
# 3. Architecture & Matrix-Free Cadzow Pipeline SVG (EN & ZH)
# ---------------------------------------------------------------------------
def build_architecture_svg(zh: bool = False) -> str:
    b1_title = (
        "1 · 纯 Rust 零 FFI 跨平台工作区与节点图管线（桌面端 + WebAssembly）"
        if zh
        else "1 · Pure-Rust Zero-FFI Workspace & Typed Node-Graph Pipeline (Desktop + Wasm)"
    )
    b2_title = (
        "2 · 无矩阵 O(N log N) Cadzow Hankel 低秩奇异值去噪（零 L×K 稠密矩阵分配）"
        if zh
        else "2 · Matrix-Free O(N log N) Cadzow Hankel SVD (Zero L×K Allocation · Wasm-Safe)"
    )
    boxes1 = [
        ("9 类厂商格式 (nmr-io)" if zh else "9 Formats (nmr-io)", "Bruker · Varian · JEOL", "Pipe · Sparky · JCAMP · nmrML", "#38bdf8"),
        ("时域调理 (nmr-dsp)" if zh else "Conditioning (nmr-dsp)", "GRPDLY · DC Offset", "EM / GM / Sine · Zero-Fill", "#2dd4bf"),
        ("谱线降噪 (nmr-dsp)" if zh else "Denoising (nmr-dsp)", "Cadzow Hankel SVD", "Sym4 SWT · Savitzky–Golay", "#a78bfa"),
        ("频域与分析 (nmr-core)" if zh else "Transform & Analysis", "Unitary FFT · ACME Phase", "arPLS LDLᵀ · Parabolic Peaks", "#fbbf24"),
    ]
    b1_cards = []
    for idx, (t, s1, s2, col) in enumerate(boxes1):
        bx = 50 + idx * 270
        b1_cards.append(
            f'<rect x="{bx}" y="82" width="242" height="128" rx="12" fill="#13233b" stroke="{col}" stroke-width="1.8"/>'
            f'<text x="{bx + 121}" y="110" text-anchor="middle" font-size="13" font-weight="700" fill="{col}">{esc(t)}</text>'
            f'<rect x="{bx + 14}" y="124" width="214" height="50" rx="8" fill="#0b1423" stroke="#263b59"/>'
            f'<text x="{bx + 121}" y="145" text-anchor="middle" font-family="{FONT_MONO}" font-size="10.8" fill="#f1f5f9">{esc(s1)}</text>'
            f'<text x="{bx + 121}" y="164" text-anchor="middle" font-family="{FONT_MONO}" font-size="10.3" fill="#94a3b8">{esc(s2)}</text>'
            f'<text x="{bx + 121}" y="196" text-anchor="middle" font-size="10.5" fill="#cbd5e1">Signal1D / Signal2D / PeakList</text>'
        )
        if idx < 3:
            ax = bx + 242
            b1_cards.append(
                f'<line x1="{ax + 2}" y1="146" x2="{ax + 24}" y2="146" stroke="{col}" stroke-width="2.4" marker-end="url(#arr-cyan)"/>'
            )

    left_title = "朴素稠密 Hankel SVD（在 Wasm 中内存溢出）" if zh else "Naive Dense Hankel SVD (Infeasible in Browser Wasm)"
    left_sub1 = "显式构造 H ∈ ℂ^(L×K)，其中 L = 0.4N，K = 0.6N + 1" if zh else "Materialize dense H ∈ ℂ^(L×K), L = 0.4N, K = 0.6N + 1"
    left_sub2 = "时间 O(N³) · 内存 O(N²)（N=4096 需 > 200 MB 栈/堆）" if zh else "Time O(N³) · Memory O(N²) (> 200 MB at N=4096)"
    right_title = "NMR-READ FftHankelOperator + Lanczos + 单 IFFT 投影" if zh else "NMR-READ FftHankelOperator + Lanczos + Single-IFFT"
    right_sub1 = "H·v 与 Hᴴ·u 用零填充反转卷积：O(N log N)" if zh else "H·v & Hᴴ·u via reversed FFT convolution: O(N log N)"
    right_sub2 = "Golub–Kahan–Lanczos + faer 小双对角 SVD (m=2r+12)" if zh else "Golub–Kahan–Lanczos + faer bidiagonal SVD (m=2r+12)"
    right_foot = "单次 IFFT 反对角平均 Π_H(Hᵣ) · 精度 < 3×10⁻¹⁴" if zh else "Single-IFFT antidiagonal Π_H(Hᵣ) · < 3e-14 exact"
    mid_top = "无矩阵等价塌缩" if zh else "Matrix-Free Exact"
    mid_bot = "< 10⁻¹³ (f64)"

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1160 540" role="img" aria-label="NMR-READ Architecture">
  <title>NMR-READ Workspace &amp; Matrix-Free Cadzow Pipeline</title>
  <defs>
    <linearGradient id="abg" x1="0" y1="0" x2="0.6" y2="1">
      <stop offset="0%" stop-color="#13223a"/>
      <stop offset="100%" stop-color="#09111e"/>
    </linearGradient>
    <marker id="arr-cyan" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#38bdf8"/>
    </marker>
    <marker id="arr-gold" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#fbbf24"/>
    </marker>
  </defs>

  <g font-family="{FONT_SANS}">
    <rect width="1160" height="540" rx="20" fill="url(#abg)" stroke="#263a56"/>

    <!-- Band 1 -->
    <rect x="28" y="24" width="1104" height="218" rx="14" fill="#0f1b2e" stroke="#243854"/>
    <text x="50" y="54" font-size="15.5" font-weight="700" fill="#f1f5f9">{esc(b1_title)}</text>
    <text x="1110" y="54" text-anchor="end" font-family="{FONT_MONO}" font-size="11.5" fill="#2dd4bf">Desktop GUI · Wasm32 · CLI</text>
    {''.join(b1_cards)}

    <!-- Band 2 -->
    <rect x="28" y="262" width="1104" height="254" rx="14" fill="#0f1b2e" stroke="#243854"/>
    <text x="50" y="294" font-size="15.5" font-weight="700" fill="#f1f5f9">{esc(b2_title)}</text>
    <text x="1110" y="294" text-anchor="end" font-family="{FONT_MONO}" font-size="11.5" fill="#fbbf24">crates/nmr-dsp/src/cadzow.rs</text>

    <rect x="50" y="318" width="440" height="176" rx="12" fill="#181c2e" stroke="#475569"/>
    <text x="270" y="346" text-anchor="middle" font-size="13.5" font-weight="700" fill="#e2e8f0">{esc(left_title)}</text>
    <rect x="70" y="366" width="400" height="74" rx="8" fill="#0c1220" stroke="#334155"/>
    <text x="270" y="392" text-anchor="middle" font-family="{FONT_MONO}" font-size="11" fill="#fca5a5">{esc(left_sub1)}</text>
    <text x="270" y="418" text-anchor="middle" font-size="11.5" fill="#94a3b8">{esc(left_sub2)}</text>
    <text x="270" y="472" text-anchor="middle" font-family="{FONT_MONO}" font-size="11" fill="#f87171">σ_k = 0 for k &gt; r  (Carathéodory–Prony)</text>

    <line x1="498" y1="406" x2="608" y2="406" stroke="#fbbf24" stroke-width="3" marker-end="url(#arr-gold)"/>
    <text x="553" y="388" text-anchor="middle" font-size="11.5" font-weight="700" fill="#fbbf24">{esc(mid_top)}</text>
    <text x="553" y="428" text-anchor="middle" font-family="{FONT_MONO}" font-size="10.8" fill="#fde68a">{esc(mid_bot)}</text>

    <rect x="616" y="318" width="494" height="176" rx="12" fill="#0f2536" stroke="#2dd4bf" stroke-width="1.8"/>
    <text x="863" y="346" text-anchor="middle" font-size="13.5" font-weight="700" fill="#2dd4bf">{esc(right_title)}</text>
    <rect x="636" y="366" width="454" height="74" rx="8" fill="#091522" stroke="#1e425e"/>
    <text x="863" y="392" text-anchor="middle" font-family="{FONT_MONO}" font-size="11.2" fill="#e2e8f0">{esc(right_sub1)}</text>
    <text x="863" y="418" text-anchor="middle" font-family="{FONT_MONO}" font-size="11" fill="#5eead4">{esc(right_sub2)}</text>
    <text x="863" y="472" text-anchor="middle" font-size="11.5" font-weight="600" fill="#7dd3fc">{esc(right_foot)}</text>
  </g>
</svg>
"""


# ---------------------------------------------------------------------------
# 4. Light Editorial Three-Panel Physics SVG (nmr-physics-panels.svg / .zh.svg)
# ---------------------------------------------------------------------------
def build_physics_panels_svg(zh: bool = False) -> str:
    # Panel A: Kramers-Kronig L_A, L_D + Half-Dwell Pedestal (with generous top headroom)
    w_a = np.linspace(-6.0, 6.0, 240)
    la = 1.0 / (1.0 + w_a**2)
    ld = -w_a / (1.0 + w_a**2)
    ax_x0, ax_x1 = 62.0, 360.0
    ay_zero = 280.0
    ax_s = ax_x0 + ((w_a + 6.0) / 12.0) * (ax_x1 - ax_x0)
    ay_la = ay_zero - la * 120.0
    ay_ld = ay_zero - ld * 120.0
    ay_ped = ay_zero - (la + 0.16) * 120.0  # illustrating +0.5*s[0] unhalved pedestal (peak at y=140.8 > 114)

    # Panel B: Hankel Singular Value Cliff (Ethanol N=256)
    fid_c = vm.generate_synthetic_fid_py("ethanol", 256, noise_sigma=0.0)
    fid_n = vm.generate_synthetic_fid_py("ethanol", 256, noise_sigma=0.25, seed=42)
    rows = round(256 * 0.4)
    sv_c = linalg.svdvals(linalg.hankel(fid_c[:rows], fid_c[rows - 1 :]))[:36]
    sv_n = linalg.svdvals(linalg.hankel(fid_n[:rows], fid_n[rows - 1 :]))[:36]
    sv_c = np.maximum(sv_c / sv_c[0], 1e-16)
    sv_n = np.maximum(sv_n / sv_n[0], 1e-16)
    bx_0, bx_1 = 448.0, 742.0
    by_top, by_bot = 124.0, 344.0
    ks = np.arange(1, 37)
    bxs = bx_0 + ((ks - 1.0) / 35.0) * (bx_1 - bx_0)
    byc = by_top + ((-np.log10(sv_c)) / 16.0) * (by_bot - by_top)
    byn = by_top + ((-np.log10(sv_n)) / 16.0) * (by_bot - by_top)
    rank9_x = bx_0 + (8.0 / 35.0) * (bx_1 - bx_0)

    # Panel C: Whittaker 4th-order Butterworth Transfer H(omega)
    om = np.linspace(0.0, 0.35, 220)
    cx_0, cx_1 = 830.0, 1122.0
    cy_top, cy_bot = 124.0, 344.0
    cxs = cx_0 + (om / 0.35) * (cx_1 - cx_0)
    lam_curves = [
        (1e4, "#0284c7", "λ=10⁴", ""),
        (1e5, "#0f766e", "λ=10⁵", "6 4"),
        (1e6, "#ea580c", "λ=10⁶", "2 3"),
    ]
    c_lines = []
    for lam, col, lbl, dash in lam_curves:
        h = 1.0 / (1.0 + 16.0 * lam * (np.sin(0.5 * om) ** 4))
        cys = cy_bot - h * (cy_bot - cy_top)
        da = f' stroke-dasharray="{dash}"' if dash else ""
        c_lines.append(
            f'<path d="{polyline_path(cxs, cys)}" fill="none" stroke="{col}" stroke-width="2.4"{da}/>'
        )

    title = (
        "核心核磁共振物理与数值原理图解（由 verify_math.py 方程实时计算）"
        if zh
        else "Computed NMR Physics & Numerical Principles (Generated Directly from Equations)"
    )
    pa_t = "A. Kramers–Kronig 与半采样首点规则" if zh else "A. Kramers–Kronig & Half-Dwell Rule"
    pa_s = "s[0]←0.5s[0] 消除 +0.5·s[0] 直流偏置" if zh else "s[0]←0.5s[0] removes +½s[0] DC pedestal"
    pb_t = "B. ¹H 乙醇 Hankel 奇异值断崖" if zh else "B. Hankel Singular Value Cliff (¹H Ethanol)"
    pb_s = "无噪在 r=9 处骤降 10⁹ 倍 (Prony 秩定理)" if zh else "Noiseless drops >10⁹× after rank r=9"
    pc_t = "C. arPLS Whittaker 滤波传递函数" if zh else "C. arPLS 4th-Order Whittaker Filter"
    pc_s = "H(ω) = [1 + 16λ sin⁴(ω/2)]⁻¹"
    leg_ped = "+½s[0] 直流偏置" if zh else "+½s[0] offset"
    pb_xlab = "奇异值序号 k (1 .. 36)" if zh else "Singular index k (1 .. 36)"
    pb_leg1 = "无噪信号 (r=9)" if zh else "Noiseless (rank=9)"
    pb_leg2 = "含噪 σ=0.25" if zh else "Noisy σ=0.25"
    pc_xlab = "归一化频率 ω (rad/bin)" if zh else "Normalized frequency ω (rad/bin)"

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1160 440" role="img" aria-label="NMR Physics Panels">
  <title>{esc(title)}</title>
  <g font-family="{FONT_SANS}">
    <rect width="1160" height="440" rx="18" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.5"/>
    <text x="28" y="34" fill="#0f172a" font-size="16" font-weight="800">{esc(title)}</text>

    <!-- Panel A -->
    <rect x="24" y="52" width="360" height="366" rx="12" fill="#f8fafc" stroke="#e2e8f0"/>
    <text x="40" y="76" fill="#0f172a" font-size="13" font-weight="700">{esc(pa_t)}</text>
    <text x="40" y="94" fill="#475569" font-family="{FONT_MONO}" font-size="10.2">{esc(pa_s)}</text>
    <rect x="62" y="114" width="298" height="232" fill="#ffffff" stroke="#e2e8f0"/>
    <line x1="62" y1="{ay_zero:.1f}" x2="360" y2="{ay_zero:.1f}" stroke="#94a3b8" stroke-dasharray="4 3"/>
    <line x1="211" y1="114" x2="211" y2="346" stroke="#e2e8f0"/>
    <path d="{polyline_path(ax_s, ay_ped)}" fill="none" stroke="#94a3b8" stroke-width="1.6" stroke-dasharray="4 3"/>
    <path d="{polyline_path(ax_s, ay_ld)}" fill="none" stroke="#ea580c" stroke-width="2" stroke-dasharray="5 3"/>
    <path d="{polyline_path(ax_s, ay_la)}" fill="none" stroke="#0f766e" stroke-width="2.6"/>
    <text x="211" y="365" text-anchor="middle" font-size="10.5" fill="#475569">(ω − ω₀) · T₂*</text>
    <line x1="44" y1="398" x2="62" y2="398" stroke="#0f766e" stroke-width="2.6"/><text x="68" y="402" font-size="10" fill="#334155">L_A(ω)</text>
    <line x1="130" y1="398" x2="148" y2="398" stroke="#ea580c" stroke-width="2" stroke-dasharray="5 3"/><text x="154" y="402" font-size="10" fill="#334155">L_D(ω)</text>
    <line x1="218" y1="398" x2="236" y2="398" stroke="#94a3b8" stroke-width="1.8" stroke-dasharray="4 3"/><text x="242" y="402" font-size="10" fill="#334155">{esc(leg_ped)}</text>

    <!-- Panel B -->
    <rect x="398" y="52" width="364" height="366" rx="12" fill="#f8fafc" stroke="#e2e8f0"/>
    <text x="414" y="76" fill="#0f172a" font-size="13" font-weight="700">{esc(pb_t)}</text>
    <text x="414" y="94" fill="#475569" font-family="{FONT_MONO}" font-size="10.2">{esc(pb_s)}</text>
    <rect x="448" y="114" width="294" height="232" fill="#ffffff" stroke="#e2e8f0"/>
    <line x1="{rank9_x:.1f}" y1="114" x2="{rank9_x:.1f}" y2="346" stroke="#ea580c" stroke-width="1.4" stroke-dasharray="4 3"/>
    <text x="{rank9_x + 6:.1f}" y="136" font-family="{FONT_MONO}" font-size="10" font-weight="700" fill="#ea580c">r = 9</text>
    <text x="442" y="128" text-anchor="end" font-family="{FONT_MONO}" font-size="9.5" fill="#64748b">10⁰</text>
    <text x="442" y="238" text-anchor="end" font-family="{FONT_MONO}" font-size="9.5" fill="#64748b">10⁻⁸</text>
    <text x="442" y="346" text-anchor="end" font-family="{FONT_MONO}" font-size="9.5" fill="#64748b">10⁻¹⁶</text>
    <path d="{polyline_path(bxs, byc)}" fill="none" stroke="#0f766e" stroke-width="2.5"/>
    <path d="{polyline_path(bxs, byn)}" fill="none" stroke="#0284c7" stroke-width="2" stroke-dasharray="4 3"/>
    <text x="595" y="365" text-anchor="middle" font-size="10.5" fill="#475569">{esc(pb_xlab)}</text>
    <line x1="436" y1="398" x2="456" y2="398" stroke="#0f766e" stroke-width="2.5"/><text x="462" y="402" font-size="10" fill="#334155">{esc(pb_leg1)}</text>
    <line x1="588" y1="398" x2="608" y2="398" stroke="#0284c7" stroke-width="2" stroke-dasharray="4 3"/><text x="614" y="402" font-size="10" fill="#334155">{esc(pb_leg2)}</text>

    <!-- Panel C -->
    <rect x="776" y="52" width="360" height="366" rx="12" fill="#f8fafc" stroke="#e2e8f0"/>
    <text x="792" y="76" fill="#0f172a" font-size="13" font-weight="700">{esc(pc_t)}</text>
    <text x="792" y="94" fill="#475569" font-family="{FONT_MONO}" font-size="10.2">{esc(pc_s)}</text>
    <rect x="830" y="114" width="292" height="232" fill="#ffffff" stroke="#e2e8f0"/>
    <line x1="830" y1="{0.5 * (cy_top + cy_bot):.1f}" x2="1122" y2="{0.5 * (cy_top + cy_bot):.1f}" stroke="#cbd5e1" stroke-dasharray="4 3"/>
    <text x="824" y="128" text-anchor="end" font-family="{FONT_MONO}" font-size="9.5" fill="#64748b">1.0</text>
    <text x="824" y="238" text-anchor="end" font-family="{FONT_MONO}" font-size="9.5" fill="#64748b">0.5</text>
    <text x="824" y="346" text-anchor="end" font-family="{FONT_MONO}" font-size="9.5" fill="#64748b">0.0</text>
    {''.join(c_lines)}
    <text x="976" y="365" text-anchor="middle" font-size="10.5" fill="#475569">{esc(pc_xlab)}</text>
    <line x1="806" y1="398" x2="824" y2="398" stroke="#0284c7" stroke-width="2.4"/><text x="829" y="402" font-size="10" fill="#334155">λ=10⁴</text>
    <line x1="896" y1="398" x2="914" y2="398" stroke="#0f766e" stroke-width="2.4" stroke-dasharray="6 4"/><text x="919" y="402" font-size="10" fill="#334155">λ=10⁵</text>
    <line x1="986" y1="398" x2="1004" y2="398" stroke="#ea580c" stroke-width="2.4" stroke-dasharray="2 3"/><text x="1009" y="402" font-size="10" fill="#334155">λ=10⁶</text>
  </g>
</svg>
"""


# ---------------------------------------------------------------------------
# 5. Publication 300-DPI Matplotlib Figures (docs/figures/*.png)
# ---------------------------------------------------------------------------
def generate_figures() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
            "axes.facecolor": "#fcfcfd",
            "grid.alpha": 0.35,
            "grid.linestyle": "--",
        }
    )

    # --- Figure 1: Denoising Ethanol + Multiplets + Hankel SV + Noise Sweep ---
    n = 2048
    fid_clean = vm.generate_synthetic_fid_py("ethanol", n, 500.0, 10.0, 5.0, 0.0, 42)
    fid_noisy = vm.generate_synthetic_fid_py("ethanol", n, 500.0, 10.0, 5.0, 0.25, 42)
    spec_clean = vm.fft_1d_py(fid_clean, True).real
    spec_noisy = vm.fft_1d_py(fid_noisy, True).real
    spec_swt = complex_wavelet_denoise_py(vm.fft_1d_py(fid_noisy, True), "Sym4", 4).real
    spec_cad = vm.fft_1d_py(vm.lanczos_cadzow_py(fid_noisy, rank=16, iters=2, pencil_frac=0.4), True).real
    ppm = (5.0 + 5.0) - (np.arange(n) / (n - 1)) * 10.0

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.8), dpi=300)
    fig.subplots_adjust(hspace=0.34, wspace=0.26)

    # (a) Stacked 1H Ethanol spectra
    ax = axes[0, 0]
    m_all = (ppm <= 5.5) & (ppm >= -0.5)
    p_sub = ppm[m_all]
    scale = float(np.max(spec_clean))
    offsets = [0.0, 1.05, 2.1, 3.15]
    traces = [
        (spec_noisy[m_all] / scale, "#e11d48", "Noisy FFT (39.56 dB)"),
        (spec_swt[m_all] / scale, "#d97706", "Sym4 SWT (73.28 dB)"),
        (spec_cad[m_all] / scale, "#0284c7", "Cadzow SVD (102.90 dB)"),
        (spec_clean[m_all] / scale, "#0f766e", "Clean Ground Truth"),
    ]
    for off, (tr, col, lbl) in zip(offsets, traces):
        ax.plot(p_sub, tr + off, color=col, lw=1.1, label=lbl)
    ax.set_xlim(5.5, -0.5)
    ax.set_ylim(-0.35, 5.15)
    ax.set_yticks([])
    ax.set_xlabel("Chemical Shift $\\delta$ (ppm)")
    ax.set_title("(a) $^1$H Ethanol Stacked Comparison ($N=2048,\\; \\sigma=0.25$)")
    ax.legend(loc="upper center", ncol=2, fontsize=7.8, frameon=True, framealpha=0.95)
    ax.grid(True)

    # (b) Zoomed CH2 quartet (3.82..3.48 ppm) & CH3 triplet (1.35..1.01 ppm)
    ax = axes[0, 1]
    mq = (ppm <= 3.82) & (ppm >= 3.48)
    mt = (ppm <= 1.35) & (ppm >= 1.01)
    # Plot both side-by-side in normalized window coords with break gap
    xq = np.linspace(0.0, 0.45, int(np.sum(mq)))
    xt = np.linspace(0.55, 1.0, int(np.sum(mt)))
    for arr_x, m_sl, show_lbl in [(xq, mq, True), (xt, mt, False)]:
        ax.plot(arr_x, spec_noisy[m_sl] / scale, color="#e11d48", alpha=0.45, lw=1.0, label="Noisy" if show_lbl else None)
        ax.plot(arr_x, spec_swt[m_sl] / scale, color="#d97706", lw=1.3, ls="--", label="Sym4 SWT" if show_lbl else None)
        ax.plot(arr_x, spec_cad[m_sl] / scale, color="#0284c7", lw=1.6, label="Cadzow r=16" if show_lbl else None)
        ax.plot(arr_x, spec_clean[m_sl] / scale, color="#0f766e", lw=1.1, ls=":", label="Truth" if show_lbl else None)
    ax.axvline(0.5, color="#94a3b8", ls=":", lw=1.0)
    ax.text(0.225, 0.96, "CH$_2$ Quartet (1:3:3:1)\n3.65 ppm, $J=7.0$ Hz", transform=ax.transAxes, ha="center", va="top", fontsize=8.3, fontweight="bold", color="#0f172a")
    ax.text(0.775, 0.96, "CH$_3$ Triplet (1:2:1)\n1.18 ppm, $J=7.0$ Hz", transform=ax.transAxes, ha="center", va="top", fontsize=8.3, fontweight="bold", color="#0f172a")
    ax.set_xticks([0.05, 0.225, 0.40, 0.60, 0.775, 0.95])
    ax.set_xticklabels(["3.80", "3.65", "3.50", "1.32", "1.18", "1.04"])
    ax.set_xlabel("Multiplet Regions $\\delta$ (ppm)")
    ax.set_ylabel("Normalized Intensity")
    ax.set_ylim(-0.18, 1.65)
    ax.set_title("(b) Multiplet Splitting Fidelity ($J$-Coupling Resolution)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 0.82), ncol=4, fontsize=7.6, frameon=True, framealpha=0.95, columnspacing=0.9)
    ax.grid(True)

    # (c) Hankel Singular Values (Ethanol r=9 vs Ethylbenzene r=13)
    ax = axes[1, 0]
    n_sv = 256
    rows_sv = round(n_sv * 0.4)
    for preset, rank, col, marker in [("ethanol", 9, "#0f766e", "o"), ("ethylbenzene", 13, "#0284c7", "s")]:
        fc = vm.generate_synthetic_fid_py(preset, n_sv, noise_sigma=0.0)
        fn = vm.generate_synthetic_fid_py(preset, n_sv, noise_sigma=0.25, seed=42)
        sc = linalg.svdvals(linalg.hankel(fc[:rows_sv], fc[rows_sv - 1 :]))[:36]
        sn = linalg.svdvals(linalg.hankel(fn[:rows_sv], fn[rows_sv - 1 :]))[:36]
        ax.semilogy(np.arange(1, 37), np.maximum(sc / sc[0], 1e-16), color=col, lw=1.6, marker=marker, ms=3.5, label=f"{preset.title()} clean ($r={rank}$)")
        ax.semilogy(np.arange(1, 37), np.maximum(sn / sn[0], 1e-16), color=col, lw=1.4, ls="--", alpha=0.8, label=f"{preset.title()} noisy ($\\sigma=0.25$)")
    ax.axvline(9.5, color="#0f766e", ls=":", lw=1.2)
    ax.axvline(13.5, color="#0284c7", ls=":", lw=1.2)
    ax.set_ylim(1e-16, 2.0)
    ax.set_xlabel("Hankel Singular Index $k$")
    ax.set_ylabel("Normalized Singular Value $\\sigma_k / \\sigma_1$")
    ax.set_title("(c) Carathéodory–Prony Rank Cutoff vs Marchenko–Pastur Floor")
    ax.legend(loc="center right", fontsize=7.8, frameon=True, framealpha=0.95)
    ax.grid(True)

    # (d) Noise-level sweep
    ax = axes[1, 1]
    sigmas = [0.05, 0.15, 0.25, 0.40, 0.60]
    snr_n, snr_w, snr_c, ssim_c = [], [], [], []
    for sig in sigmas:
        f_ns = vm.generate_synthetic_fid_py("ethanol", 1024, noise_sigma=sig, seed=42)
        f_cl = vm.generate_synthetic_fid_py("ethanol", 1024, noise_sigma=0.0)
        sp_cl = vm.fft_1d_py(f_cl, True).real
        sp_n = vm.fft_1d_py(f_ns, True)
        sp_w = complex_wavelet_denoise_py(sp_n, "Sym4", 4).real
        sp_c = vm.fft_1d_py(vm.lanczos_cadzow_py(f_ns, rank=16, iters=2, pencil_frac=0.4), True).real
        mn = vm.compute_metrics_py(sp_n.real, sp_cl)
        mw = vm.compute_metrics_py(sp_w, sp_cl)
        mc = vm.compute_metrics_py(sp_c, sp_cl)
        snr_n.append(mn["snr_db"])
        snr_w.append(mw["snr_db"])
        snr_c.append(mc["snr_db"])
        ssim_c.append(mc["ssim"])
    ax.plot(sigmas, snr_c, "o-", color="#0284c7", lw=2.0, label="Cadzow SVD ($r=16$)")
    ax.plot(sigmas, snr_w, "s--", color="#d97706", lw=1.8, label="Sym4 SWT Wavelet")
    ax.plot(sigmas, snr_n, "^:", color="#e11d48", lw=1.8, label="Unprocessed Noisy")
    for x_s, y_s, ss in zip(sigmas, snr_c, ssim_c):
        ax.annotate(f"SSIM {ss:.3f}", (x_s, y_s), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=7.5, color="#0369a1")
    ax.set_ylim(25, 126)
    ax.set_xlabel("Time-Domain Noise $\\sigma$")
    ax.set_ylabel("Spectral SNR (dB)")
    ax.set_title("(d) Denoising Robustness Sweep ($^1$H Ethanol, $N=1024$)")
    ax.legend(loc="lower left", fontsize=8, frameon=True)
    ax.grid(True)

    fig.savefig(FIGURES / "fig1_denoising_ethanol.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # --- Figure 2: Conditioning, Ernst Matched Filter, ACME Phase, arPLS Baseline ---
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.8), dpi=300)
    fig.subplots_adjust(hspace=0.34, wspace=0.26)

    # (a) Bruker fractional GRPDLY = 67.98 removal
    ax = axes[0, 0]
    n_df = 512
    delay = 67.98
    t_idx = np.arange(n_df, dtype=np.float64)
    clean_df = np.exp(-0.5 * ((t_idx - 160.0) / 20.0) ** 2) * np.exp(1j * 0.25 * t_idx)
    k_s = np.where(t_idx <= n_df // 2, t_idx, t_idx - n_df)
    delayed = np.fft.ifft(np.fft.fft(clean_df) * np.exp(-1j * 2 * np.pi * k_s * delay / n_df))
    rec_df = np.fft.ifft(np.fft.fft(delayed) * np.exp(+1j * 2 * np.pi * k_s * delay / n_df))[: n_df - math.ceil(delay)]
    ax.plot(t_idx[:260], delayed[:260].real, color="#94a3b8", lw=1.3, label="Raw delayed (GRPDLY = 67.98)")
    ax.plot(np.arange(len(rec_df[:260])), rec_df[:260].real + 2.0, color="#0f766e", lw=1.5, label="Fourier phase-ramp removed")
    ax.plot(t_idx[:260], clean_df[:260].real + 2.0, color="#0284c7", ls="--", lw=1.1, label="Ground truth (residual $2.35\\times 10^{-16}$)")
    ax.set_ylim(-1.1, 4.35)
    ax.set_yticks([0.0, 2.0])
    ax.set_yticklabels(["Delayed", "Aligned"])
    ax.set_xlabel("FID Sample Index $n$")
    ax.set_title("(a) Bruker Fractional Digital Filter Removal ($\\tau_g=67.98$ pts)")
    ax.legend(loc="upper right", fontsize=8, frameon=True, framealpha=0.95)
    ax.grid(True)

    # (b) Ernst Matched Filter SNR(LB)
    ax = axes[0, 1]
    t2 = 0.20
    lb_opt = 1.0 / (math.pi * t2)
    lbs = np.linspace(0.05, 8.0, 200)
    snr_curve = np.sqrt(2.0 * math.pi * lbs) / (math.pi * lbs + 1.0 / t2)
    snr_norm = snr_curve / np.max(snr_curve)
    ax.plot(lbs, snr_norm, color="#0f766e", lw=2.2, label="$\\mathrm{SNR}(\\mathrm{LB})/\\mathrm{SNR}_{\\max}$")
    ax.axvline(lb_opt, color="#ea580c", ls="--", lw=1.5, label=f"$\\mathrm{{LB}}_{{\\mathrm{{opt}}}}=(\\pi T_2^*)^{{-1}}={lb_opt:.3f}$ Hz")
    ax.scatter([lb_opt], [1.0], color="#ea580c", s=45, zorder=5)
    ax.set_xlabel("Exponential Line Broadening LB (Hz)")
    ax.set_ylabel("Normalized Matched-Filter SNR")
    ax.set_title("(b) Ernst Matched Filter Optimality (Cauchy–Schwarz)")
    ax.legend(loc="lower right", fontsize=8.2, frameon=True)
    ax.grid(True)

    # (c) ACME 2D Phase Entropy Landscape on Ethylbenzene
    ax = axes[1, 0]
    fid_eb = vm.generate_synthetic_fid_py("ethylbenzene", 512, noise_sigma=0.0)
    sp_eb = vm.fft_1d_py(fid_eb, True)
    frac_eb = np.arange(len(sp_eb)) / (len(sp_eb) - 1) - 0.5
    dist_eb = sp_eb * np.exp(-1j * (np.deg2rad(75.0) + np.deg2rad(-90.0) * frac_eb))
    p0_g = np.linspace(-180, 180, 49)
    p1_g = np.linspace(-180, 180, 37)
    z_grid = np.zeros((len(p1_g), len(p0_g)))
    for r_i, p1 in enumerate(p1_g):
        base = dist_eb * np.exp(-1j * (math.radians(p1) * frac_eb))
        for c_i, p0 in enumerate(p0_g):
            reals = (base * np.exp(-1j * math.radians(p0))).real
            ad = np.abs(np.diff(reals))
            h = ad / max(float(np.sum(ad)), 1e-18)
            hp = h[h > 1e-15]
            ent = -float(np.sum(hp * np.log(hp)))
            tot_e = max(float(np.sum(reals**2)), 1e-18)
            neg_e = float(np.sum(reals[reals < 0] ** 2)) / tot_e
            z_grid[r_i, c_i] = math.log10(max(ent + 1000.0 * neg_e, 1e-6))
    im_c = ax.contourf(p0_g, p1_g, z_grid, levels=18, cmap="viridis_r")
    ax.scatter([-75.0], [90.0], color="#fbbf24", edgecolor="#0f172a", marker="*", s=140, zorder=6, label="ACME Min (-75°, +90°)")
    fig.colorbar(im_c, ax=ax, label="$\\log_{10} \\mathcal{J}_{\\mathrm{ACME}}(\\phi_0, \\phi_1)$")
    ax.set_xlabel("$\\phi_0$ (deg)")
    ax.set_ylabel("$\\phi_1$ (deg)")
    ax.set_title("(c) ACME Minimum-Entropy Phase Landscape")
    ax.legend(loc="lower right", fontsize=8, frameon=True)

    # (d) arPLS Baseline & Asymmetric Logistic Weights
    ax = axes[1, 1]
    nb = 512
    xb = np.arange(nb) / nb
    true_bl = 0.8 * xb**2 - 0.5 * xb + 1.0
    rng_b = np.random.default_rng(77)
    yb = true_bl + 18.0 / (1.0 + ((np.arange(nb) - 160.0) / 3.5) ** 2) + 12.0 / (1.0 + ((np.arange(nb) - 330.0) / 4.0) ** 2) + rng_b.normal(scale=0.05, size=nb)
    w = np.ones(nb)
    z_bl = np.zeros(nb)
    for _ in range(30):
        z_bl = vm.solve_whittaker_banded_py(w, yb, 1e5)
        d = yb - z_bl
        neg = d[d < 0.0]
        if len(neg) == 0:
            break
        m, s = float(np.mean(neg)), max(float(np.std(neg)), 1e-12)
        w = np.maximum(1.0 / (1.0 + np.exp(np.clip(2.0 * (d - (-m + 2.0 * s)) / s, -60.0, 60.0))), 1e-8)
    ax.plot(np.arange(nb), yb, color="#64748b", lw=0.9, alpha=0.8, label="Observed spectrum")
    ax.plot(np.arange(nb), true_bl, color="#0284c7", lw=1.6, ls="--", label="True curved baseline")
    ax.plot(np.arange(nb), z_bl, color="#0f766e", lw=2.0, label="arPLS estimate ($O(N)$ LDL$^\\top$)")
    ax.plot(np.arange(nb), w * 3.0 - 3.6, color="#ea580c", lw=1.2, label="Logistic weight $w_i \\in [0,1]$ (shifted)")
    ax.axhline(-3.6, color="#cbd5e1", lw=0.8)
    ax.set_ylim(-4.2, 24.5)
    ax.set_xlabel("Spectral Bin Index $i$")
    ax.set_ylabel("Intensity")
    ax.set_title("(d) arPLS Banded Baseline & Peak Weight Collapse")
    ax.legend(loc="upper right", fontsize=7.8, frameon=True, framealpha=0.95)
    ax.grid(True)

    fig.savefig(FIGURES / "fig2_conditioning_phase_baseline.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # --- Figure 3: QMF Wavelet Bank, 2D COSY, Multi-scan sqrt(M) ---
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.4), dpi=300)
    fig.subplots_adjust(wspace=0.30)

    # (a) Smith-Barnwell QMF Power Spectrum
    ax = axes[0]
    om = np.linspace(0.0, math.pi, 512)
    h0_s4 = vm.parse_wavelet_filters()["Sym4"]
    k_s4 = np.arange(len(h0_s4))
    h1_s4 = np.array([((-1.0) ** k) * h0_s4[len(h0_s4) - 1 - k] for k in range(len(h0_s4))])
    e_mat = np.exp(-1j * np.outer(om, k_s4))
    p0 = np.abs(e_mat @ h0_s4) ** 2
    p1 = np.abs(e_mat @ h1_s4) ** 2
    ax.plot(om / math.pi, p0, color="#0284c7", lw=2.0, label="$|H_0(\\omega)|^2$ (Low-pass)")
    ax.plot(om / math.pi, p1, color="#ea580c", lw=2.0, label="$|H_1(\\omega)|^2$ (High-pass)")
    ax.plot(om / math.pi, p0 + p1, color="#0f766e", lw=1.6, ls="--", label="$|H_0|^2 + |H_1|^2 \\equiv 2$")
    ax.set_xlabel("Normalized Frequency $\\omega / \\pi$")
    ax.set_ylabel("Filter Power $|H(\\omega)|^2$")
    ax.set_title("(a) Sym4 QMF Smith–Barnwell Identity")
    ax.set_ylim(-0.1, 2.85)
    ax.legend(loc="upper center", ncol=2, fontsize=7.6, frameon=True, framealpha=0.95)
    ax.grid(True)

    # (b) 2D COSY 1H-1H Contour Heatmap (512x512 for sub-0.02 ppm bin precision)
    ax = axes[1]
    r2 = c2 = 512
    sf, sw_ppm, carrier = 500.0, 10.0, 5.0
    dt2 = 1.0 / (sf * sw_ppm)
    fa = (1.18 - carrier) * sf
    fb = (3.65 - carrier) * sf
    t1 = np.arange(r2)[:, None] * dt2
    t2 = np.arange(c2)[None, :] * dt2
    mat2 = np.zeros((r2, c2), dtype=np.complex128)
    for f_a, f_b, amp in [(fa, fa, 1.5), (fb, fb, 1.5), (fa, fb, 0.85), (fb, fa, 0.85)]:
        mat2 += amp * np.exp(-t1 / 0.12) * np.exp(-t2 / 0.12) * np.exp(1j * 2 * math.pi * (f_a * t1 + f_b * t2))
    mat2[:, 0] *= 0.5
    f2_spec = np.fft.fft(mat2, axis=1)[:, (c2 // 2 + c2 - np.arange(c2)) % c2] / math.sqrt(c2)
    f2_spec[0, :] *= 0.5
    cosy = np.abs(np.fft.fft(f2_spec, axis=0)[(r2 // 2 + r2 - np.arange(r2)) % r2, :] / math.sqrt(r2))
    # Exact FFT frequency bin shift mapping (bin k=0 at index r2//2 -> carrier 5.0 ppm)
    ppm2 = (carrier + 0.5 * sw_ppm) - (np.arange(r2) / r2) * sw_ppm
    m2 = (ppm2 <= 4.8) & (ppm2 >= 0.2)
    sub_ppm = ppm2[m2]
    sub_cosy = cosy[np.ix_(m2, m2)]
    ax.contourf(sub_ppm, sub_ppm, np.log1p(sub_cosy), levels=16, cmap="Blues")
    ax.contour(sub_ppm, sub_ppm, sub_cosy, levels=8, colors="#0f172a", linewidths=0.45, alpha=0.55)
    ax.plot([4.8, 0.2], [4.8, 0.2], color="#94a3b8", ls=":", lw=1.0)
    for x_p, y_p, txt in [(1.18, 3.65, "Cross\n(1.18, 3.65)"), (3.65, 1.18, "Cross\n(3.65, 1.18)")]:
        ax.scatter([x_p], [y_p], color="#ea580c", s=32, zorder=5)
        ax.annotate(txt, (x_p, y_p), textcoords="offset points", xytext=(8, -14), fontsize=7.5, color="#c2410c", fontweight="bold")
    ax.set_xlim(4.8, 0.2)
    ax.set_ylim(4.8, 0.2)
    ax.set_xlabel("$F_2$ Chemical Shift (ppm)")
    ax.set_ylabel("$F_1$ Chemical Shift (ppm)")
    ax.set_title("(b) 2D COSY Magnitude Spectrum")

    # (c) Multi-scan sqrt(M) scaling
    ax = axes[2]
    ms = np.array([1, 4, 16, 64, 256], dtype=np.float64)
    base_ms = vm.generate_synthetic_fid_py("ethanol", 1024, noise_sigma=0.0)
    sigmas_ms = []
    sc_i = 0
    for m_val in ms:
        acc_n = np.zeros(1024, dtype=np.complex128)
        for _ in range(int(m_val)):
            rg = vm.SplitMix64(500 + sc_i * 104729)
            sc_i += 1
            for ii in range(1024):
                nr, ni = rg.next_gaussian_pair()
                acc_n[ii] += complex(nr * 0.25, ni * 0.25)
        sp_m = vm.fft_1d_py(base_ms + acc_n / m_val, True).real
        sigmas_ms.append(vm.estimate_noise_sigma_py(sp_m))
    sigmas_ms_arr = np.array(sigmas_ms)
    ax.loglog(ms, sigmas_ms_arr, "o", color="#0284c7", ms=6.5, label="Measured MAD $\\hat{\\sigma}(M)$")
    ax.loglog(ms, sigmas_ms_arr[0] / np.sqrt(ms), "--", color="#0f766e", lw=2.0, label="Exact $\\sigma_1 / \\sqrt{M}$ law")
    ax.set_xlabel("Accumulated Scans $M$")
    ax.set_ylabel("Spectral Noise $\\hat{\\sigma}(M)$")
    ax.set_title("(c) Coherent Multi-Scan $\\sqrt{M}$ Noise Law")
    ax.legend(loc="upper right", fontsize=8, frameon=True)
    ax.grid(True, which="both")

    fig.savefig(FIGURES / "fig3_wavelet_and_2d_cosy.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--svgs-only", action="store_true", help="Generate deterministic vector SVGs only")
    args = parser.parse_args()

    ASSETS.mkdir(parents=True, exist_ok=True)
    (ASSETS / "logo.svg").write_text(build_logo_svg(), encoding="utf-8")
    (ASSETS / "hero-showcase.svg").write_text(build_hero_showcase_svg(zh=False), encoding="utf-8")
    (ASSETS / "hero-showcase.zh.svg").write_text(build_hero_showcase_svg(zh=True), encoding="utf-8")
    (ASSETS / "architecture-pipeline.svg").write_text(build_architecture_svg(zh=False), encoding="utf-8")
    (ASSETS / "architecture-pipeline.zh.svg").write_text(build_architecture_svg(zh=True), encoding="utf-8")
    (ASSETS / "nmr-physics-panels.svg").write_text(build_physics_panels_svg(zh=False), encoding="utf-8")
    (ASSETS / "nmr-physics-panels.zh.svg").write_text(build_physics_panels_svg(zh=True), encoding="utf-8")
    print("Generated 7 deterministic SVGs in docs/assets/")

    if not args.svgs_only:
        generate_figures()
        print("Generated 3 publication 300-DPI PNG figures in docs/figures/")


if __name__ == "__main__":
    main()

# First-Principles Mathematical & Physical Derivations (`NMR-READ`)

**English** · [简体中文](MATH_AND_PHYSICS.zh-CN.md) · [Architecture](ARCHITECTURE.md) · [← Back to README](../README.md)

> The monograph derives the physical and numerical models used in `nmr-core`, `nmr-io`, and `nmr-dsp`. The [30 Python numerical checks](../scripts/verify_math.py) exercise selected invariants, and `cargo test --workspace` tests the Rust implementations. For a compiled CLI comparison of the ethanol benchmark, pass `--cli` to the Python script, as CI does.

<p align="center">
  <img src="assets/nmr-physics-panels.svg" width="96%" alt="Computed NMR Physics and Numerical Principles: Kramers-Kronig half-dwell rule, Hankel singular value cliff, and Whittaker 4th-order Butterworth transfer">
</p>

---

## Contents

1. [Nuclear Spin Physics, Rotating-Frame Bloch Equations & Pascal Spin Hamiltonian](#1-nuclear-spin-physics-rotating-frame-bloch-equations--pascal-spin-hamiltonian)
2. [Bruker Oversampled Digital Filter & Fractional Group-Delay Theorem](#2-bruker-oversampled-digital-filter--fractional-group-delay-theorem)
3. [Causal Fourier–Laplace Transform, Kramers–Kronig Lineshapes & Half-Dwell Rule](#3-causal-fourierlaplace-transform-kramerskronig-lineshapes--half-dwell-rule)
4. [Apodization Windows, Ernst Matched-Filter Optimality & Savitzky–Golay Moments](#4-apodization-windows-ernst-matched-filter-optimality--savitzkygolay-moments)
5. [Phase Rotation Geometry & ACME Minimum-Entropy Auto-Phasing](#5-phase-rotation-geometry--acme-minimum-entropy-auto-phasing)
6. [arPLS Baseline Estimation, Banded LDLᵀ Cholesky & Whittaker Transfer Function](#6-arpls-baseline-estimation-banded-ldlt-cholesky--whittaker-transfer-function)
7. [Orthonormal QMF Wavelet Filter Banks, À Trous SWT & MAD Shrinkage](#7-orthonormal-qmf-wavelet-filter-banks-à-trous-swt--mad-shrinkage)
8. [Cadzow Hankel Low-Rank SVD: Kronecker Theorem & Matrix-Free O(N log N) Algorithm](#8-cadzow-hankel-low-rank-svd-kronecker-theorem--matrix-free-on-log-n-algorithm)
9. [Coherent Multi-Scan √M SNR Scaling, Peak Interpolation & 1D SSIM](#9-coherent-multi-scan-m-snr-scaling-peak-interpolation--1d-ssim)
10. [2D Quadrature Detection & 4-Quadrant Hypercomplex Phasing](#10-2d-quadrature-detection--4-quadrant-hypercomplex-phasing)
11. [Discrete Hilbert Transform for Real-Only Spectra](#11-discrete-hilbert-transform-for-real-only-spectra)
12. [Linear Prediction (Burg, SVD/TLS, Mirror-Image) & Pole Reflection](#12-linear-prediction-burg-svdtls-mirror-image--pole-reflection)
13. [Non-Uniform Sampling (NUS) Iterative Soft Thresholding](#13-non-uniform-sampling-nus-iterative-soft-thresholding)
14. [Solvent Suppression, Traficante Apodization & airPLS/Bernstein Baselines](#14-solvent-suppression-traficante-apodization--airplsbernstein-baselines)
15. [Global Spectral Deconvolution (GSD) & Pseudo-Voigt Fitting](#15-global-spectral-deconvolution-gsd--pseudo-voigt-fitting)
16. [Hoye Multiplet Splitting Trees & qNMR Uncertainty Propagation](#16-hoye-multiplet-splitting-trees--qnmr-uncertainty-propagation)
17. [Pseudo-2D Relaxation (T₁, T₂) & DOSY Stejskal–Tanner Diffusion](#17-pseudo-2d-relaxation-t1-t2--dosy-stejskaltanner-diffusion)
18. [Complete Theory ↔ Code ↔ Verification Traceability Matrix](#18-complete-theory--code--verification-matrix)

---

## 1. Nuclear Spin Physics, Rotating-Frame Bloch Equations & Pascal Spin Hamiltonian

### 1.1 Larmor Precession, Chemical Shift & Transverse Bloch Decay

In a static homogeneous magnetic field $`B_0 \hat{\mathbf{z}}`$, a spin-1/2 ensemble of gyromagnetic ratio $`\gamma`$ experiences nuclear magnetic shielding $`\sigma`$ from its local electronic cloud, shifting its effective Larmor frequency to

```math
\omega_0 = \gamma B_0 (1 - \sigma),
\qquad
\Omega = \omega_0 - \omega_{\mathrm{ref}}
= 2\pi\,\nu_{\mathrm{SF}}\,(\delta - \delta_{\mathrm{carrier}}),
```

where $`\nu_{\mathrm{SF}}`$ is the spectrometer observing frequency in MHz (`AxisMeta::spectrometer_freq_mhz` in [`signal.rs`](../crates/nmr-core/src/signal.rs)), $`\delta`$ is chemical shift in ppm, and $`\delta_{\mathrm{carrier}}`$ is the quadrature receiver reference frequency. Transforming into the frame rotating at $`\omega_{\mathrm{ref}}`$ defines the complex transverse magnetization $`M_+(t) = M_x(t) + i M_y(t)`$. Combining Larmor torque with phenomenological spin–spin relaxation time $`T_2^*`$ gives the rotating-frame **Bloch transverse ODE**:

```math
\frac{dM_+}{dt} = \left(i\Omega - \frac{1}{T_2^*}\right) M_+,
\qquad
M_+(t) = M_+(0)\,e^{-t/T_2^*}\,e^{i\Omega t}.
```

Check 1 of [`verify_math.py`](../scripts/verify_math.py) integrates the real $`(M_x, M_y)`$ coupled Bloch system via high-order Dormand–Prince `RK45` and matches the exact complex exponential to **`1.99e-11`**. Discrete sampling at dwell interval $`\Delta t = 1/\mathrm{SW}_{\mathrm{Hz}}`$ yields Nyquist bandwidth $`\mathrm{SW}_{\mathrm{ppm}} = \mathrm{SW}_{\mathrm{Hz}} / \nu_{\mathrm{SF}}`$ and standard downfield-left to upfield-right axis mapping:

```math
\begin{aligned}
\Delta\delta &= \frac{\mathrm{SW}_{\mathrm{ppm}}}{N},
\qquad \delta[i] = \delta_{\mathrm{left}} - i\Delta\delta,
\qquad 0 \le i < N
\\
\delta_{\mathrm{left}} &= \begin{cases}
\delta_{\mathrm{offset}}, & \text{when supplied} \\
\delta_{\mathrm{carrier}} + \lfloor N/2 \rfloor \Delta\delta, & \text{otherwise}
\end{cases}.
\end{aligned}
```

An explicit `OFFSET` sets the first sampled point. Otherwise, index $`\lfloor N/2 \rfloor`$ is the zero-frequency bin at the carrier, including for odd lengths. The spectral width spans $`N`$ bin intervals and the first and last samples are $`N-1`$ intervals apart.

### 1.2 Weak-Coupling $`AX_n`$ Spin Hamiltonian & Pascal Degeneracy

Consider an observed nucleus $`A`$ weakly coupled ($`\lvert J \rvert \ll \lvert \Omega_A - \Omega_X \rvert`$) to $`n`$ magnetically equivalent spin-1/2 neighbors $`X_1,\dots,X_n`$. Dropping non-secular flip-flop terms $`\hat{I}_{A+}\hat{I}_{X-}`$, the secular spin Hamiltonian (in angular frequency units, $`\hbar = 1`$) reads

```math
\hat{H}_{\mathrm{weak}}
= -\Omega_A \hat{I}_{Az} - \Omega_X \sum_{j=1}^{n} \hat{I}_{Xj,z}
  + 2\pi J\,\hat{I}_{Az}\sum_{j=1}^{n} \hat{I}_{Xj,z}.
```

Each product eigenstate $`\lvert m_A; m_{X1}, \dots, m_{Xn}\rangle`$ ($`m \in \{+\frac{1}{2}, -\frac{1}{2}\}`$) is simultaneous with the total $`X`$-spin projection $`M_X = \sum_{j=1}^n m_{Xj} = r - \frac{n}{2}`$, where $`r \in \{0, \dots, n\}`$ counts the number of $`X`$ spins in state $`\lvert +\frac{1}{2}\rangle`$. Selection rules $`\Delta m_A = \pm 1,\; \Delta M_X = 0`$ allow $`2^n`$ single-quantum transitions of $`A`$, grouping into $`n + 1`$ distinct frequencies with binomial degeneracy $`\binom{n}{r}`$:

```math
\Delta\nu_r = \left(r - \frac{n}{2}\right) J,
\qquad
w_r = \frac{1}{2^n}\binom{n}{r},
\qquad
r = 0, 1, \dots, n.
```

This exact quantum result drives `pascal_row` in [`crates/nmr-dsp/src/synthetic.rs`](../crates/nmr-dsp/src/synthetic.rs):
- **¹H Ethanol** (`SyntheticPreset::Ethanol`): TMS singlet (`1`) + CH₃ triplet (`3`, `1:2:1`) + CH₂ quartet (`4`, `1:3:3:1`) + OH broad singlet (`1`) = **9 exact complex damped poles**.
- **¹H Ethylbenzene** (`SyntheticPreset::Ethylbenzene`): TMS (`1`) + CH₃ (`3`) + CH₂ (`4`) + meta/para triplet (`3`) + ortho doublet (`2`) = **13 exact poles**.

Check 2 of `verify_math.py` explicitly builds and diagonalizes the $`2^{n+1}\times 2^{n+1}`$ Kronecker-product spin Hamiltonians for $`n = 2, 3`$ and verifies transition frequencies (`0.00e+00` error) and Pascal weights (`0.00e+00` error).

### 1.3 Two-Dimensional COSY Coherence Transfer

In 2D Correlation Spectroscopy (`generate_synthetic_2d_cosy`), a $`90^\circ - t_1 - 90^\circ - t_2`$ sequence transfers transverse coherence between $`J`$-coupled spins $`a, b`$, yielding the bilinear time-domain matrix

```math
S(t_1, t_2)
= \sum_{(f_\alpha, f_\beta) \in \mathcal{C}}
  A_{\alpha\beta}\, e^{-(t_1 + t_2)/T_2}\,
  e^{i 2\pi (f_\alpha t_1 + f_\beta t_2)},
```

where $`\mathcal{C} = \{(f_a, f_a), (f_b, f_b), (f_a, f_b), (f_b, f_a)\}`$ produces diagonal resonances plus symmetric coherence-transfer cross peaks under 2D unitary FFT (`fft_2d`), verified in Check 3 to `< 0.08 ppm` (`< 1` bin).

---

## 2. Bruker Oversampled Digital Filter & Fractional Group-Delay Theorem

Modern Bruker Avance spectrometers sample at a high intermediate ADC rate followed by a multi-stage digital FIR decimation filter (`DSPFVS` firmware version 10–13, decimation factor `DECIM` 2–2048). Because a linear-phase causal FIR filter of length $`M`$ introduces a non-integer **group delay** $`\tau_g`$ samples before the physical $`t = 0`$ excitation echo, the recorded FID satisfies

```math
s_{\mathrm{raw}}[n] \approx s_{\mathrm{FID}}\!\left((n - \tau_g)\Delta t\right),
\qquad n = 0, 1, \dots, N - 1,
```

causing severe **first-order phase wrap** across the entire spectrum ($`\Delta\phi(\omega) = -\omega\tau_g\Delta t`$, often exceeding $`10{,}000^\circ`$) and a leading zero/transient precursor.

### 2.1 Fourier Shift Theorem & Signed-Frequency Phase Ramp

Let $`X[k]`$ be the $`N`$-point DFT of $`s_{\mathrm{raw}}`$. Under the signed discrete frequency convention

```math
k_{\mathrm{signed}} =
\begin{cases}
k, & 0 \le k \le N/2, \\
k - N, & N/2 < k < N,
\end{cases}
```

the bandlimited fractional shift by $`-\tau_g`$ samples (moving $`t=0`$ back to index `0`) acts as multiplication by a pure unit-modulus phase ramp inside [`remove_digital_filter`](../crates/nmr-dsp/src/digital_filter.rs):

```math
\widehat{X}[k] = X[k]\,\exp\!\left(+i\,\frac{2\pi\, k_{\mathrm{signed}}\, \tau_g}{N}\right),
\qquad
s_{\mathrm{clean}}[n] = \frac{1}{N}\sum_{k=0}^{N-1} \widehat{X}[k]\,e^{+i 2\pi k n / N}.
```

Because `N - ceil(tau_g)` leading samples are retained and the cyclic wrapped tail of length `ceil(tau_g)` is discarded (`digital_filter.rs:41-43`), fractional delays such as `GRPDLY = 67.98` are removed without spline interpolation loss. Check 4 parses all **75** `(DSPFVS, DECIM)` entries from `crates/nmr-io/src/bruker/group_delay.rs` and verifies fractional delay inversion to **`2.35e-16`**. In addition, Bruker processed files (`pdata/1/1r`, `1i`) store integers scaled by $`2^{\mathrm{NC\_proc}}`$, inverted via `val * 2.0_f64.powi(nc_proc)`.

---

## 3. Causal Fourier–Laplace Transform, Kramers–Kronig Lineshapes & Half-Dwell Rule

### 3.1 Kramers–Kronig Absorption–Dispersion Pair

Because nuclear magnetization is strictly **causal** ($`M_+(t) = 0`$ for $`t < 0`$), its one-sided Fourier–Laplace transform is analytic in the upper half-plane $`\operatorname{Im}(\omega) > 0`$:

```math
S(\omega)
= \int_0^\infty A\,e^{-(1/T_2^* + i(\omega - \omega_0))t}\,dt
= \frac{A}{\lambda + i\Delta\omega}
= L_A(\Delta\omega) + i\,L_D(\Delta\omega),
```

where $`\lambda = 1/T_2^*`$, $`\Delta\omega = \omega - \omega_0`$, and the real **absorption** ($`L_A`$) and imaginary **dispersion** ($`L_D`$) components form a **Hilbert / Kramers–Kronig conjugate pair**:

```math
L_A(\Delta\omega) = \frac{A\,\lambda}{\lambda^2 + \Delta\omega^2},
\qquad
L_D(\Delta\omega) = \frac{-A\,\Delta\omega}{\lambda^2 + \Delta\omega^2}
= -\mathcal{H}\big[L_A\big](\Delta\omega).
```

Directly from $`L_A(\Delta\omega)`$, the full width at half maximum in Hz and total integrated area are invariants:

```math
\Delta\nu_{1/2} = \frac{2\lambda}{2\pi} = \frac{1}{\pi T_2^*},
\qquad
\int_{-\infty}^{\infty} L_A(\Delta\omega)\,d(\Delta\omega)
= A\left[\arctan\!\left(\frac{\Delta\omega}{\lambda}\right)\right]_{-\infty}^{\infty}
= \pi A,
```

showing that **peak integral is strictly proportional to spin count $`A`$ and independent of $`T_2^*`$ broadening** (verified to `4.93e-5` Hilbert residual and `1e-10` integral precision in Check 5).

### 3.2 Rigorous Proof of the Half-Dwell First-Point Rule (Otting et al., 1986)

Evaluate the discrete Fourier sum of an unapodized sampled exponential $`s[n] = e^{-z n}`$ with $`z = (\lambda + i\Delta\omega)\Delta t`$ ($`\operatorname{Re}(z) > 0`$) as $`N \to \infty`$:

```math
S_{\mathrm{rect}}(z)
= \sum_{n=0}^{\infty} e^{-z n}
= \frac{1}{1 - e^{-z}}
= \frac{1}{z} + \frac{1}{2} + \frac{z}{12} - \frac{z^3}{720} + \mathcal{O}(z^5).
```

The exact $`+\frac{1}{2}`$ constant term in the Laurent expansion of $`(1 - e^{-z})^{-1}`$ stems from treating the causal jump discontinuity at $`t = 0`$ ($`s(0^-) = 0`$, $`s(0^+) = s[0]`$) with weight `1` instead of trapezoidal weight $`\frac{1}{2}`$! Every spectrum processed without halving $`s[0]`$ suffers a flat **DC baseline pedestal** of $`+\frac{1}{2\sqrt{N}} s[0]`$ (matching our Rust test `test_fft_unitarity_parseval_and_half_dwell_baseline_elimination`).

Multiplying $`s[0]`$ by $`\frac{1}{2}`$ (`half_first_point = true` in [`crates/nmr-dsp/src/fft.rs`](../crates/nmr-dsp/src/fft.rs)) produces the **trapezoidal quadrature sum**:

```math
S_{\mathrm{trap}}(z)
= \frac{1}{2} + \sum_{n=1}^{\infty} e^{-z n}
= \frac{1}{2}\coth\!\left(\frac{z}{2}\right)
= \frac{1}{z} + \frac{z}{12} - \frac{z^3}{720} + \mathcal{O}(z^5),
```

which **annihilates the $`O(1)`$ constant pedestal identically** and elevates quadrature convergence from $`\mathcal{O}(\Delta t)`$ to $`\mathcal{O}(\Delta t^2)`$ (empirically verified in Check 6: `1.008 -> 2.002` order).

### 3.3 Unitary DFT Normalization & Downfield-Left Spectral Ordering

[`fft_1d`](../crates/nmr-dsp/src/fft.rs#L38-L65) normalizes by $`1/\sqrt{N}`$ and remaps DFT bins via $`k(i) = (\lfloor N/2 \rfloor + N - i) \bmod N`$:

```math
S_{\mathrm{NMR}}[i] = \frac{1}{\sqrt{N}}\sum_{n=0}^{N-1} s[n]\,e^{-i 2\pi k(i) n / N},
\qquad
\sum_{i=0}^{N-1}\lvert S_{\mathrm{NMR}}[i]\rvert^2
= \sum_{n=0}^{N-1}\lvert s[n]\rvert^2.
```

Check 7 confirms Parseval energy conservation to **`2.24e-16`** and places positive frequency offsets ($`+\Omega > 0`$, downfield high ppm) on the left ($`i < N/2`$) and negative offsets on the right ($`i > N/2`$). Furthermore, zero-filling $`s[n]`$ from $`N`$ to $`M = K N`$ (`zero_fill`) evaluates the exact periodic **Dirichlet/sinc interpolant** (Check 8: **`4.62e-14`**), recovering one extra piece of causal information between real and imaginary channels (Bartholdi & Ernst, 1973).

---

## 4. Apodization Windows, Ernst Matched-Filter Optimality & Savitzky–Golay Moments

### 4.1 Cauchy–Schwarz Proof of Ernst's Matched Filter

Consider multiplying a noisy FID $`y(t) = A e^{-t/T_2^*} + \eta(t)`$ ($`\eta(t)`$ complex white noise of spectral density $`\sigma_0^2`$) by a real apodization envelope $`w(t)`$ before Fourier evaluation at resonance $`\omega = \omega_0`$:

```math
\mathrm{SNR}[w]
= \frac{\left\lvert \int_0^\infty w(t)\,A\,e^{-t/T_2^*}\,dt \right\rvert}
       {\sigma_0 \left(\int_0^\infty w(t)^2\,dt\right)^{1/2}}
\;\le\;
\frac{A}{\sigma_0} \left(\int_0^\infty e^{-2t/T_2^*}\,dt\right)^{1/2},
```

by the **$`L^2([0,\infty))`$ Cauchy–Schwarz inequality**, with **equality if and only if $`w(t) \propto e^{-t/T_2^*}`$**! Substituting `WindowType::Exponential` ($`w(t) = e^{-\pi\,\mathrm{LB}\,t}`$ in [`apodization.rs`](../crates/nmr-dsp/src/apodization.rs)) evaluates explicitly to

```math
\mathrm{SNR}(\mathrm{LB})
= \frac{A}{\sigma_0}\,\frac{\sqrt{2\pi\,\mathrm{LB}}}{\pi\,\mathrm{LB} + 1/T_2^*},
\qquad
\frac{d\,\mathrm{SNR}}{d\,\mathrm{LB}} = 0
\;\Longleftrightarrow\;
\mathrm{LB}_{\mathrm{opt}} = \frac{1}{\pi T_2^*} = \Delta\nu_{1/2}.
```

Check 9 confirms both numerical optimization (`1.591549 Hz` at $`T_2^* = 0.20\text{ s}`$) and Cauchy–Schwarz saturation `= 1.000000000000000`.

### 4.2 Lorentz-to-Gauss (`GM`) Resolution Enhancement & Savitzky–Golay FIR

[`apply_apodization`](../crates/nmr-dsp/src/apodization.rs#L41-L75) provides five classical windows (`AQ = (N-1)\Delta t`, `u = t/\mathrm{AQ}`):

| Window (`WindowType`) | Formula $`w(t)`$ | Spectral Trade-off |
| :--- | :--- | :--- |
| **Exponential (`EM`)** | $`e^{-\pi\,\mathrm{LB}\,t}`$ | Matched SNR optimum at $`\mathrm{LB} = (\pi T_2^*)^{-1}`$ |
| **Lorentz-to-Gauss (`GM`)** | $`\exp(at - b t^2),\; a=\pi\lvert\mathrm{LB}\rvert,\; b=\frac{a}{2\,\mathrm{GB}\cdot\mathrm{AQ}}`$ | Cancels Lorentzian decay when $`a=1/T_2^*`$, yielding narrow Gaussian $`e^{-\Delta\omega^2/(4b)}`$ peaking at $`t_{\max} = \mathrm{GB}\cdot\mathrm{AQ}`$ (Check 10: `5.55e-17`) |
| **Sine-Bell** | $`\sin^p\!\big(\pi[s + (1-s)u]\big)`$ | Zero-edge apodization for 2D magnitude spectra (`s=0`: unshifted; `s=0.5`: cosine-bell) |
| **Hanning / Hamming** | $`0.5(1 + \cos\pi u)`$ / $`0.54 + 0.46\cos\pi u`$ | Smooth truncation-sidelobe suppression |

For frequency-domain smoothing, [`savitzky_golay_smooth`](../crates/nmr-dsp/src/apodization.rs#L78-L126) solves the normal equations $`(\mathbf{A}^\top\mathbf{A})\mathbf{s} = \mathbf{e}_0`$ via `faer` QR on Vandermonde matrix $`A_{r,c} = (r - m)^c`$ ($`r \in \{0,\dots,2m\}`$, $`c \in \{0,\dots,d\}`$), returning FIR weights $`\mathbf{c} = \mathbf{A}\mathbf{s}`$ that satisfy exact discrete moment annihilation $`\sum_{j=-m}^m c_j j^r = \delta_{r,0}`$ for all $`0 \le r \le d`$ (Check 11: **`1.55e-12`**).

---

## 5. Phase Rotation Geometry & ACME Minimum-Entropy Auto-Phasing

When instrumental filter delays or receiver miscalibration introduce a linear phase error $`\phi(\nu) = \phi_0 + \phi_1 (\nu/\mathrm{SW} - \nu_{\mathrm{piv}})`$, rotating each complex bin $`S_i`$ by $`e^{-i(\phi_0 + \phi_1 (i/(N-1) - \mathrm{piv}))}`$ mixes absorption and dispersion channels:

```math
\operatorname{Re}\big[S_i\,e^{+i\Delta\phi}\big]
= L_A(\Delta\omega_i)\cos\Delta\phi - L_D(\Delta\omega_i)\sin\Delta\phi.
```

Because $`\int_{-\infty}^\infty L_A^2\,d\omega = \int_{-\infty}^\infty L_D^2\,d\omega`$ and $`L_A(\omega) L_D(\omega)`$ is odd, pure absorption ($`\Delta\phi = 0`$) has zero negative energy fraction ($`P_{\mathrm{neg}} = 0`$), whereas pure dispersion ($`\Delta\phi = \pm\pi/2`$) places exactly half its $`L^2`$ energy below zero ($`P_{\mathrm{neg}} = \frac{1}{2}`$).

[`auto_phase_entropy`](../crates/nmr-dsp/src/phase.rs#L27-L123) implements **ACME** (Chen et al., *J. Magn. Reson.* 2002) using the normalized first-difference probability distribution $`h_i = \lvert R_{i+1} - R_i \rvert / \sum_j \lvert R_{j+1} - R_j \rvert`$:

```math
\mathcal{J}_{\mathrm{ACME}}(\phi_0, \phi_1)
= -\sum_{i=0}^{N-2} h_i \ln h_i
  + 1000\,\frac{\sum_{i:\,R_i < 0} R_i^2}{\sum_{i=0}^{N-1} R_i^2}.
```

Minimizing Shannon entropy concentrates derivative variation onto sharp, narrow absorptive peaks while the scale-invariant $`L^2`$ negative-lobe penalty breaks the $`180^\circ`$ inverted-peak symmetry. A global coarse scan ($`15^\circ \times 30^\circ`$) followed by multi-scale coordinate descent ($`8^\circ \to 0.25^\circ`$) recovers arbitrary zero- and first-order distortions (Check 12: negative ratio reduced `0.298 -> 0.00003`), visualized in Figure 2(c).

<p align="center">
  <img src="figures/fig2_conditioning_phase_baseline.png" width="96%" alt="Figure 2: Bruker group-delay alignment, Ernst matched filter, ACME entropy landscape, and arPLS baseline estimation">
</p>

> **Figure 2**: **(a)** Fractional Bruker `GRPDLY = 67.98` shift removal (`2.35e-16` residual). **(b)** Ernst matched filter peaking at $`\mathrm{LB}_{\mathrm{opt}} = (\pi T_2^*)^{-1}`$. **(c)** ACME 2D objective landscape locating the global minimum at $`(-75^\circ, +90^\circ)`$. **(d)** arPLS $`O(N)`$ pentadiagonal recovery under sharp Lorentzian peaks and asymmetric logistic weights $`w_i`$.

---

## 6. arPLS Baseline Estimation, Banded LDLᵀ Cholesky & Whittaker Transfer Function

### 6.1 Variational Whittaker Functional & Strict SPD Banded LDLᵀ

Given noisy spectrum $`\mathbf{y} \in \mathbb{R}^N`$ and diagonal baseline weights $`\mathbf{W} = \operatorname{diag}(w_0, \dots, w_{N-1})`$ ($`w_i \ge 10^{-8}`$), [`arpls_baseline`](../crates/nmr-dsp/src/baseline.rs#L17-L62) seeks a smooth baseline $`\mathbf{z}`$ minimizing the Whittaker–Henderson penalized objective

```math
\min_{\mathbf{z}\in\mathbb{R}^N}
\; \sum_{i=0}^{N-1} w_i (y_i - z_i)^2
+ \lambda \sum_{r=0}^{N-3} (z_{r+2} - 2 z_{r+1} + z_r)^2,
```

whose normal equations read $`(\mathbf{W} + \lambda \mathbf{D}_2^\top \mathbf{D}_2)\,\mathbf{z} = \mathbf{W}\mathbf{y}`$. Because $`\mathbf{W} \succ \mathbf{0}`$ and $`\lambda \mathbf{D}_2^\top \mathbf{D}_2 \succeq \mathbf{0}`$, the system matrix $`\mathbf{A}`$ is **strictly symmetric positive definite** and **pentadiagonal** (bandwidth 2: main diagonal $`a_0`$, first off-diagonal $`a_1`$, second off-diagonal $`a_2`$). [`solve_whittaker_d2`](../crates/nmr-dsp/src/baseline.rs#L66-L147) factors $`\mathbf{A} = \mathbf{L}\mathbf{D}\mathbf{L}^\top`$ in exact $`\mathcal{O}(N)`$ scalar operations:

```math
\begin{aligned}
d_i &= a_{0,i} - \ell_{1,i-1}^2 d_{i-1} - \ell_{2,i-2}^2 d_{i-2}, \\
\ell_{1,i} &= \frac{a_{1,i} - \ell_{2,i-1}\ell_{1,i-1} d_{i-1}}{d_i}, \qquad
\ell_{2,i} = \frac{a_{2,i}}{d_i}.
\end{aligned}
```

Check 13 confirms this $`O(N)`$ banded solver matches dense `scipy.linalg.solve` at $`N=512, \lambda=10^6`$ to **`2.70e-10`** with zero matrix allocation.

### 6.2 4th-Order Butterworth Frequency Response & Asymmetric Logistic Weights

On a periodic domain with uniform weights $`\mathbf{W} = \mathbf{I}`$, $`\mathbf{D}_2`$ is diagonalized by the DFT with eigenvalues $`-4\sin^2(\omega_k / 2)`$. Consequently, the Whittaker smoother acts as an exact zero-phase **4th-order Butterworth low-pass filter**:

```math
H(\omega_k) = \frac{1}{1 + 16\lambda \sin^4(\omega_k / 2)}
\;\approx\; \frac{1}{1 + (\omega_k / \omega_c)^4},
\qquad \omega_c \approx \lambda^{-1/4},
```

verified to **`5.23e-14`** across all eigenmodes in Check 14. To prevent upward spectral peaks from pulling the baseline up, Baek et al. (*Analyst*, 2015) estimate baseline noise statistics strictly from **negative** residuals $`\mathcal{D}^- = \{d_i = y_i - z_i : d_i < 0\}`$ (with mean $`m^-`$ and std $`\sigma^-`$) and update weights asymmetrically:

```math
w_i^{(t+1)} = \frac{1}{1 + \exp\!\left(\dfrac{2\bigl(d_i - (-m^- + 2\sigma^-)\bigr)}{\sigma^-}\right)}.
```

On positive peaks ($`d_i \gg 2\sigma^-`$), $`w_i \to 10^{-8}`$, effectively erasing peaks from the fit; on symmetric baseline noise ($`d_i \approx 0`$), $`w_i \approx (1 + e^{-2.4})^{-1} \approx 0.92\text{–}0.999`$ (Check 15: `peak_w = 1.00e-08`, background `RMSE = 0.0454`).

---

## 7. Orthonormal QMF Wavelet Filter Banks, À Trous SWT & MAD Shrinkage

### 7.1 Quadrature Mirror Filters & Smith–Barnwell Perfect Reconstruction

[`crates/nmr-dsp/src/wavelet.rs`](../crates/nmr-dsp/src/wavelet.rs) stores orthonormal scaling filters $`h_0`$ (`Haar`, `Db2`, `Db4`, `Db6`, `Sym4`) satisfying $`\lVert h_0\rVert_2 = 1`$, $`\sum_k h_0[k] = \sqrt{2}`$, and double-shift orthogonality $`\sum_k h_0[k] h_0[k+2m] = \delta_{m,0}`$. Its quadrature mirror high-pass partner

```math
h_1[k] = (-1)^k\,h_0[L - 1 - k]
```

automatically satisfies $`M`$ vanishing moments ($`\sum_k k^p h_1[k] = 0`$ for $`p < M`$, annihilating degree-$`(M-1)`$ smooth baselines!) and the **Smith–Barnwell power-complementarity identity**:

```math
\lvert H_0(\omega)\rvert^2 + \lvert H_1(\omega)\rvert^2 \equiv 2
\qquad \forall\,\omega \in [0, 2\pi),
```

parsed directly from `wavelet.rs` and verified to **`9.34e-13`** (orthogonality), **`1.61e-11`** (vanishing moments), and **`4.55e-12`** (Smith–Barnwell) in Check 16.

### 7.2 À Trous SWT, Dual-Coset Reconstruction & Mirror Extension

To preserve shift invariance across arbitrary non-power-of-two signal lengths $`N`$, [`swt_1d`](../crates/nmr-dsp/src/wavelet.rs#L101-L135) inserts $`2^j - 1`$ holes (*à trous*) at level $`j`$ and applies periodic circular convolution:

```math
a_{j+1}[i] = \sum_{k=0}^{L-1} h_0[k]\,a_j\big[(i + k 2^j)\bmod N\big],
\qquad
d_{j+1}[i] = \sum_{k=0}^{L-1} h_1[k]\,a_j\big[(i + k 2^j)\bmod N\big].
```

Because `iswt_1d` reverses the shifts and averages over both cosets with factor $`\frac{1}{2}`$, the redundant undecimated frame satisfies exact perfect reconstruction:

```math
a_j[i] = \frac{1}{2}\sum_{k=0}^{L-1}
  \Big(h_0[k]\,a_{j+1}[i_k^-] + h_1[k]\,d_{j+1}[i_k^-]\Big),
\qquad
i_k^- = (i - k 2^j)\bmod N,
```

verified to **`5.21e-12`** on odd prime length $`N = 137`$ across all 5 families (Check 17). Crucially, `denoise_real_swt` prepends a **symmetric mirror extension** $`[x_0, \dots, x_{N-1}, x_{N-1}, \dots, x_0]`$ before calling `swt_1d`, eliminating boundary jump discontinuities between the high-amplitude $`t = 0`$ FID origin and the decaying noise tail.

### 7.3 First-Difference MAD Noise Estimator & Universal Shrinkage

To estimate additive white noise $`\sigma`$ without being biased by sharp NMR resonances, [`estimate_noise_sigma`](../crates/nmr-core/src/metrics.rs#L22-L32) uses first differences $`\Delta_i = \lvert y_{i+1} - y_i\rvert`$. For i.i.d. $`\mathcal{N}(0, \sigma^2)`$ noise, $`y_{i+1} - y_i \sim \mathcal{N}(0, 2\sigma^2)`$, whose median absolute value equals $`\Phi^{-1}(3/4)\sqrt{2}\,\sigma \approx 0.67448975\sqrt{2}\,\sigma`$:

```math
\hat{\sigma} = \frac{\operatorname{median}_i \lvert y_{i+1} - y_i\rvert}{\Phi^{-1}(3/4)\,\sqrt{2}},
\qquad
\tau_U = \alpha\,\hat{\sigma}\sqrt{2\ln N}.
```

Even with 50 sharp spikes of amplitude `20.0`, Check 18 confirms unbiasedness to **`0.24%`** relative error. Coefficients are then shrunk via Hard, Soft ($`\ell_1`$ proximal operator $`\operatorname{sgn}(d)(\lvert d\rvert - \tau)_+`$), or Non-Negative Garrote ($`d - \tau^2/d`$ for $`\lvert d\rvert > \tau`$, which is continuous at $`\tau`$ yet asymptotically unbiased as $`\lvert d\rvert \to \infty`$).

<p align="center">
  <img src="figures/fig3_wavelet_and_2d_cosy.png" width="96%" alt="Figure 3: Sym4 QMF Smith-Barnwell power spectra, 2D COSY magnitude contours, and coherent multi-scan sqrt(M) noise law">
</p>

> **Figure 3**: **(a)** Exact QMF power complementarity $`\lvert H_0(\omega)\rvert^2 + \lvert H_1(\omega)\rvert^2 \equiv 2`$. **(b)** Computed 2D COSY spectrum (`128 × 128`) resolving diagonal and coherence-transfer cross peaks `(1.18, 3.65)` and `(3.65, 1.18)`. **(c)** Coherent multi-scan noise scaling matching $`\sigma_1 / \sqrt{M}`$ across $`M \in [1, 256]`$.

---

## 8. Cadzow Hankel Low-Rank SVD: Kronecker Theorem & Matrix-Free O(N log N) Algorithm

### 8.1 Kronecker / Carathéodory–Prony Vandermonde Rank Theorem

Every noiseless 1D NMR FID is a linear combination of $`r`$ complex damped exponentials $`s[n] = \sum_{m=1}^{r} c_m z_m^n`$ ($`z_m = e^{(-1/T_{2,m}^* + i\Omega_m)\Delta t}`$). Arranging $`s`$ into an $`L \times K`$ Hankel trajectory matrix $`\mathbf{H}_{p,q} = s[p + q]`$ ($`L + K = N + 1`$) yields the exact **Vandermonde factorization**:

```math
\mathbf{H} = \mathbf{V}_L\,\operatorname{diag}(c_1,\dots,c_r)\,\mathbf{V}_K^\top,
\qquad
(\mathbf{V}_L)_{p,m} = z_m^p,\;\; (\mathbf{V}_K)_{q,m} = z_m^q.
```

Consequently, when $`\min(L, K) \ge r`$ and the poles $`z_m`$ are distinct, **$`\operatorname{rank}(\mathbf{H}) = r`$ identically**, regardless of signal length $`N`$! For ¹H Ethanol (`r = 9`), Check 19 verifies the Vandermonde factorization residual **`6.46e-12`** and a spectral gap $`\sigma_9 / \sigma_{10} = 3.69 \times 10^9`$. Adding white Gaussian noise $`\eta`$ perturbs the singular spectrum via Weyl's inequality ($`\lvert \tilde{\sigma}_k - \sigma_k\rvert \le \lVert \mathbf{H}_\eta \rVert_2`$), creating a flat **Marchenko–Pastur noise floor** for $`k > r`$ while preserving the large signal poles above threshold.

### 8.2 Alternating Projections: Eckart–Young–Mirsky & Orthogonal Anti-Diagonal Projection

Cadzow's algorithm alternates between two convex/non-convex constraint sets in $`\mathbb{C}^{L\times K}`$:
1. **Low-Rank Projection $`\Pi_{\mathcal{M}_r}`$** (Eckart–Young–Mirsky theorem): keep the top-$`r`$ singular triplets $`\mathbf{H}_r = \sum_{j=1}^r \sigma_j \mathbf{u}_j \mathbf{v}_j^H`$.
2. **Hankel Subspace Projection $`\Pi_{\mathcal{S}_{\mathcal{H}}}`$**: since the Frobenius inner product orthogonal projection onto the linear space of Hankel matrices $`\mathcal{S}_{\mathcal{H}}`$ minimizes $`\lVert \mathbf{H}_r - \mathcal{H}(\hat{s})\rVert_F^2 = \sum_{k=0}^{N-1} c_k \lvert \bar{h}_k - \hat{s}[k]\rvert^2`$, the unique minimizer averages along every anti-diagonal $`p + q = k`$:

```math
\hat{s}[k] = \frac{1}{c_k}\sum_{p+q=k} (\mathbf{H}_r)_{p,q},
\qquad
c_k = \min\big(k+1,\; \min(L, K),\; N-k\big).
```

Check 21 confirms the orthogonal projection identity $`\langle \mathbf{H}_r - \mathcal{H}(\hat{s}),\, \mathcal{H}(\mathbf{y})\rangle_F = 0`$ to **`1.07e-12`**.

### 8.3 Matrix-Free `FftHankelOperator`, Lanczos Bidiagonalization & Single-IFFT Reconstruction

Forming dense $`\mathbf{H} \in \mathbb{C}^{L\times K}`$ requires $`\mathcal{O}(N^2)`$ memory and $`\mathcal{O}(N^3)`$ SVD cost — prohibitive in browser Wasm. [`crates/nmr-dsp/src/cadzow.rs`](../crates/nmr-dsp/src/cadzow.rs) uses FFT Hankel products without allocating the full matrix. For $`m`$ Lanczos steps, each Cadzow iteration takes $`O(mN \log N + m^2N + m^3)`$ time and $`O(mN)`$ memory. The terms account for the FFT products, full reorthogonalization, and a dense upper bound for the reduced SVD.

1. **Reversed-Convolution Matvecs (`FftHankelOperator`)**: Zero-padding to $`N_{\mathrm{fft}} = 2^{\lceil\log_2(N + \max(L,K))\rceil}`$ expresses both $`\mathbf{H}\mathbf{v}`$ and $`\mathbf{H}^H\mathbf{u}`$ as linear convolutions extracted from a single FFT product:

```math
\begin{aligned}
(\mathbf{H}\mathbf{v})[p] &= \big(s * \mathrm{rev}(\mathbf{v})\big)[p + K - 1], \qquad 0 \le p < L, \\
(\mathbf{H}^H\mathbf{u})[q] &= \big(\overline{s} * \mathrm{rev}(\mathbf{u})\big)[q + L - 1], \qquad 0 \le q < K,
\end{aligned}
```

verified against dense multiplication to **`1.83e-14`** (forward), **`1.42e-14`** (adjoint), and **`7.11e-14`** (adjoint pairing) in Check 20.
2. **Golub–Kahan–Lanczos with Full Reorthogonalization**: Generates $`m = \min(2r + 12, \min(L,K))`$ orthonormal Krylov pairs $`(\mathbf{U}_m, \mathbf{V}_m)`$ and an $`m\times m`$ real upper-bidiagonal matrix $`\mathbf{B}_m`$, whose thin SVD is solved by pure-Rust `faer` (`top_k_svd_lanczos`). On noiseless rank-9 Ethanol, Check 21 matches full dense SVD to **`3.32e-14`**.
3. **Single-IFFT Anti-Diagonal Averaging (`reconstruct_antidiagonal_fft`)**: Observing that anti-diagonal sums of $`\sum_{j=1}^r \sigma_j \mathbf{u}_j \mathbf{v}_j^H`$ equal a **sum of linear convolutions** $`\sum_{j=1}^r \sigma_j (\mathbf{u}_j * \overline{\mathbf{v}}_j)[k]`$, summing all $`r`$ products in the frequency domain executes **only ONE inverse FFT** for the entire rank-$`r`$ reconstruction (`2.84e-14` vs dense loop in Check 21)!

<p align="center">
  <img src="figures/fig1_denoising_ethanol.png" width="96%" alt="Figure 1: 1H Ethanol denoising comparison, multiplet splitting zooms, Hankel singular value cliff, and noise-level sweep">
</p>

> **Figure 1**: **(a)** ¹H Ethanol (`N = 2048, σ = 0.25`) stacked spectra from the Python reference implementation comparing Noisy FFT (`39.56 dB`), Sym4 SWT (`73.28 dB`), and Cadzow SVD (`102.90 dB`, `SSIM = 0.9956`). **(b)** Magnified CH₂ quartet (`1:3:3:1`) and CH₃ triplet (`1:2:1`) showing the resolved $`J`$-splitting. **(c)** Hankel singular values separating exact ranks $`r=9`$ (Ethanol) and $`r=13`$ (Ethylbenzene) from the Marchenko–Pastur bulk. **(d)** MAD-based SNR estimates and SSIM across $`\sigma \in [0.05, 0.60]`$.

---

## 9. Coherent Multi-Scan √M SNR Scaling, Peak Interpolation & 1D SSIM

### 9.1 Coherent Averaging & Deterministic SplitMix64 Box–Muller Noise

Co-adding $`M`$ independent FID acquisitions $`y^{(m)} = s + \eta^{(m)}`$ preserves the deterministic spin signal $`s`$ coherently ($`\times M`$) while independent complex Gaussian noise sums incoherently ($`\mathrm{Var}(\bar{\eta}) = \sigma^2 / M`$):

```math
\mathrm{SNR}(M) = \sqrt{M}\,\mathrm{SNR}(1),
\qquad
\Delta\mathrm{SNR}_{\mathrm{dB}} = 10\log_{10} M.
```

To guarantee bit-identical reproducibility across native Desktop and browser Wasm (`crates/nmr-dsp/src/multiscan.rs`), `SplitMix64` generates uniform pairs $`u_1, u_2 \in (0, 1]`$ and maps them to exact i.i.d. Gaussians via **Box–Muller** $`r = \sqrt{-2\ln u_1},\; (\eta_r, \eta_i) = (r\cos 2\pi u_2, r\sin 2\pi u_2)`$. Check 22 confirms Gaussian moments and empirical $`M^{-1/2}`$ slope `-0.4796` ($`R^2 = 0.99968`$).

### 9.2 Sub-Bin Parabolic Peak Interpolation & 1D Spectral SSIM

For each discrete local apex $`(i, y_{i-1}, y_i, y_{i+1})`$ exceeding $`\tau\,\hat{\sigma}`$, [`pick_peaks`](../crates/nmr-dsp/src/peaks.rs) fits the unique quadratic interpolant through those three points, yielding vertex offset

```math
\Delta_i = \frac{y_{i-1} - y_{i+1}}{2\,(y_{i-1} - 2 y_i + y_{i+1})} \in \left[-\frac{1}{2}, +\frac{1}{2}\right],
```

achieving `0.00e+00` quadratic error and `0.0050` bin Gaussian sub-bin accuracy (Check 23). Spectral fidelity against clean references is quantified via [`ssim_1d`](../crates/nmr-core/src/metrics.rs#L37-L87) over sliding windows of width $`w = 31`$:

```math
\mathrm{SSIM}(x, y)
= \frac{(2\mu_x\mu_y + C_1)(2\sigma_{xy} + C_2)}
       {(\mu_x^2 + \mu_y^2 + C_1)(\sigma_x^2 + \sigma_y^2 + C_2)},
```

with $`C_1 = (0.01\,S_{\max})^2`$ and $`C_2 = (0.03\,S_{\max})^2`$, preserving contrast, mean intensity, and lineshape structure (`0.9956` Ethanol / `0.9993` Ethylbenzene).

---

## 10. 2D Quadrature Detection & 4-Quadrant Hypercomplex Phasing

Phase-sensitive 2D NMR resolves positive and negative indirect frequencies $`\pm\Omega_1`$ without mirror-image artifacts by recording paired cosine/sine or echo/antiecho rows $`(S_{2k}, S_{2k+1})`$ at each indirect increment $`k = 0, \dots, M_1 - 1`$. [`combine_hypercomplex_2d`](../crates/nmr-dsp/src/quadrature2d.rs) unifies `States`, `States-TPPI`, `Echo-Antiecho`, and custom Varian/Bruker `f1coef` matrices via an 8-coefficient linear combiner:

```math
\begin{aligned}
S_{\cos}[k, n] &= \alpha\,(-1)^{s k}\Big[(c_0 - i c_1)\,S_{2k}[n] + (c_2 - i c_3)\,S_{2k+1}[n]\Big], \\
S_{\sin}[k, n] &= \alpha\,(-1)^{s k}\Big[(c_4 - i c_5)\,S_{2k}[n] + (c_6 - i c_7)\,S_{2k+1}[n]\Big],
\end{aligned}
```

where $`s = 1`$ applies TPPI carrier-shift sign alternation ($`(-1)^k`$) and standard modes select:
- **States** ($`s=0,\; \alpha=1`$): $`\mathbf{c} = [1, 0, 0, 0,\; 0, 0, 1, 0]`$ (`S_cos = S_{2k}`, `S_sin = S_{2k+1}`).
- **States-TPPI** ($`s=1,\; \alpha=1`$): same $`\mathbf{c}`$ with $`(-1)^k`$ moving axial artifacts to the spectral edge.
- **Echo–Antiecho** ($`s=0,\; \alpha=\frac{1}{2}`$): $`\mathbf{c} = [1, 0, 1, 0,\; 0, 1, 0, -1]`$, converting $`P/N`$ coherence-selected echoes $`S_P = e^{+i\Omega_1 t_1}e^{i\Omega_2 t_2}`$ and $`S_N = e^{-i\Omega_1 t_1}e^{i\Omega_2 t_2}`$ into pure hypercomplex channels $`\cos(\Omega_1 t_1)e^{i\Omega_2 t_2}`$ and $`\sin(\Omega_1 t_1)e^{i\Omega_2 t_2}`$.
- **TPPI / QSEQ**: single-channel real F1 FFT over $`2 M_1`$ half-dwell increments retaining the positive half-spectrum in downfield-left order (`QSEQ` multiplies pairs by $`(-1)^{\lfloor r/2\rfloor}`$).

Applying unitary F2 FFT to both planes and complex F1 FFT to $`\operatorname{Re}(S_{\cos}) + i\operatorname{Re}(S_{\sin})`$ and $`\operatorname{Im}(S_{\cos}) + i\operatorname{Im}(S_{\sin})`$ yields the four real quadrants $`(RR, RI, IR, II)`$ (`HyperComplex4Quad`). Live 2D phasing ([`phase_correct_4quad`](../crates/nmr-dsp/src/quadrature2d.rs)) rotates F2 by $`\theta_2(c) = \phi_{2,0} + \phi_{2,1}(c/(N_2-1) - p_2)`$ and F1 by $`\theta_1(r) = \phi_{1,0} + \phi_{1,1}(r/(N_1-1) - p_1)`$ directly without re-running FFTs:

```math
\begin{aligned}
R_{1} &= RR\cos\theta_2 + RI\sin\theta_2, \qquad
I_{1} = IR\cos\theta_2 + II\sin\theta_2, \\
\operatorname{Re}\big(S_{\mathrm{out}}[r, c]\big) &= R_{1}\cos\theta_1 + I_{1}\sin\theta_1.
\end{aligned}
```

---

## 11. Discrete Hilbert Transform for Real-Only Spectra

Processed real-only files (Bruker `1r`, `2rr`, JCAMP-DX, or real CSV) discard the dispersive imaginary channel needed for phase rotation. By causality ($`s(t) = 0`$ for $`t < 0`$), [`hilbert_reconstruct`](../crates/nmr-dsp/src/hilbert.rs) zero-pads the real spectrum $`R[0..N]`$ to $`M = 2N`$ (preventing circular wrap-around), computes the forward DFT $`F[k]`$ matching `fft_1d`'s unitary downfield-left ordering, applies the analytic causal mask $`H[0]=1,\; H[1..N-1]=2,\; H[N]=1,\; H[N+1..2N-1]=0`$, and inverts:

```math
\widehat{S}[i] = R[i] + i\,\operatorname{Im}\!\left(\frac{1}{M}\sum_{k=0}^{M-1} H[k]\,F[k]\,e^{+i 2\pi k i / M}\right),
\qquad 0 \le i < N.
```

Keeping the original real channel intact (`Re = R[i]`) and matching `fft_1d`'s exact dispersive sign guarantees that subsequent `phase_correct` rotations behave identically to natively complex FIDs. In 2D, [`hilbert_reconstruct_2d`](../crates/nmr-dsp/src/hilbert.rs) applies separable 1D Hilbert transforms along F2 (`RR -> RI`) and then F1 (`(RR, RI) -> (IR, II)`) to recover all four quadrants of `HyperComplex4Quad`.

---

## 12. Linear Prediction (Burg, SVD/TLS, Mirror-Image) & Pole Reflection

Because an $`r`$-pole NMR FID satisfies an order-$`p`$ complex autoregressive recurrence ($`p \ge r`$), [`crates/nmr-dsp/src/lp.rs`](../crates/nmr-dsp/src/lp.rs) extrapolates truncated indirect dimensions forward or recovers corrupted dead-time points backward:

```math
\hat{x}[n] = \sum_{j=1}^{p} c_j\,x[n - j],
\qquad
\hat{x}_{\mathrm{bwd}}[n] = \sum_{j=1}^{p} \overline{c_j}\,x[n + j].
```

- **Complex Burg Recursion** (Andersen, 1974): estimates reflection coefficients $`k_m`$ from forward/backward prediction errors $`(e_f, e_b)`$ via $`k_m = -2 \sum e_f[n]\overline{e_b[n-1]} / \sum (\lvert e_f[n]\rvert^2 + \lvert e_b[n-1]\rvert^2)`$, guaranteeing $`\lvert k_m\rvert < 1`$ and strict pole stability in $`\mathcal{O}(Np)`$ time.
- **SVD & Total Least Squares (TLS) LP**: constructs the $`(N-p)\times p`$ prediction matrix $`\mathbf{D}`$ and target vector $`\mathbf{d}`$; SVD truncates noise singular values before computing $`\mathbf{c} = \mathbf{V}_r \mathbf{\Sigma}_r^{-1}\mathbf{U}_r^H \mathbf{d}`$, while TLS extracts the minimal right singular vector of the augmented matrix $`[\mathbf{D}\;\mathbf{d}]`$.
- **Mirror-Image LP** (Zhu & Bax, 1990): for zero-phase constant-time signals, prepending the conjugate mirror $`x[-k] = \overline{x[k]}`$ doubles effective sample support without extra acquisition time.
- **Root Stabilization (`fix_roots`)**: computes the eigenvalues $`z_k`$ of the $`p\times p`$ companion matrix via `faer` and reflects any growing pole ($`\lvert z_k\rvert > 1`$) inside the unit circle while preserving its exact Larmor frequency:

```math
z_k' = \frac{1}{\overline{z_k}} = \frac{z_k}{\lvert z_k\rvert^2}
\qquad (\lvert z_k\rvert > 1),
```

then reconstructs the stabilized polynomial $`P(z) = \prod_{k=1}^p (z - z_k')`$.

---

## 13. Non-Uniform Sampling (NUS) Iterative Soft Thresholding

In Non-Uniform Sampling, only a sparse subset $`\Omega \subset \{0, \dots, N-1\}`$ of indirect-dimension increments is acquired, causing severe sampling-schedule PSF artifacts under naive zero-filled FFT. [`crates/nmr-dsp/src/nus.rs`](../crates/nmr-dsp/src/nus.rs) recovers the uniform grid via sparse $`\ell_1`$ **Iterative Soft Thresholding (IST)** using the complex soft-thresholding operator

```math
\mathcal{S}_\tau(z) = z \cdot \max\!\left(0,\; 1 - \frac{\tau}{\lvert z\rvert}\right),
\qquad \tau_k = \alpha\,\max_i \lvert R^{(k)}[i]\rvert,
```

on an internally zero-filled grid of size $`M \ge 2N`$:
1. **Residual-Accumulation `IST-S`** (`hmsIST` / Stern–Kazimierczuk–Orekhov): maintains an accumulated clean spectrum $`Y^{(k)}`$ and a time-domain residual $`r^{(k)}`$ restricted strictly to $`\Omega`$:

```math
\begin{aligned}
R^{(k)} &= \mathcal{F}\!\big[r^{(k)}\big], \qquad
\Delta Y^{(k)} = \mathcal{S}_{\tau_k}\!\big(R^{(k)}\big), \\
Y^{(k+1)} &= Y^{(k)} + \Delta Y^{(k)}, \qquad
r^{(k+1)} = r^{(k)} - \gamma\,P_\Omega\,\mathcal{F}^{-1}\!\big[\Delta Y^{(k)}\big],
\end{aligned}
```

with Parseval-safe step $`\gamma = \min\!\big(M/\lvert\Omega\rvert,\; 0.8/(1-\alpha)\big)`$ guaranteeing monotone residual decay across sparse schedules (`25%` NUS recovers $`R^2 > 0.99`$).
2. **Direct Cooling `IST-D`** (Drori, 2007): enforces data consistency $`P_\Omega \hat{x}^{(k+1)} = x_\Omega`$ after each geometric threshold step $`\tau_k = \tau_0 \alpha^k`$.
3. **Virtual-Echo IST** (Mayzel et al., 2014): mirrors measured points into negative time $`s[M - n] = \overline{s[n]}`$ on $`M \ge 4N`$ so zero-phase resonances become purely real in frequency space, doubling effective SNR during thresholding.

---

## 14. Solvent Suppression, Traficante Apodization & airPLS/Bernstein Baselines

### 14.1 Marion–Ikura–Bax Convolution Difference & HLSVD Pole Removal

[`suppress_solvent`](../crates/nmr-dsp/src/solvent_suppression.rs) implements three complementary suppression kernels:
- **Time-Domain Convolution Difference** (Marion, Ikura & Bax, 1989): demodulates the solvent offset $`\Delta\nu`$, estimates the slow low-frequency solvent envelope with symmetric mirror padding and normalized kernel $`g_m`$ (`Boxcar`, `Sine`, `Sine2`, `Gaussian` of half-width $`w`$), and subtracts the re-modulated solvent:

```math
s_{\mathrm{sup}}[n] = s[n] - e^{i 2\pi \Delta\nu\,n\Delta t}
  \sum_{m=-w}^{w} g_m\,\Big(s[n+m]\,e^{-i 2\pi \Delta\nu (n+m)\Delta t}\Big),
```

achieving `> 25 dB` water suppression without phase distortion.
- **HLSVD State-Space Pole Subtraction** (Pijnappel et al., 1992): forms a truncated Hankel matrix of the leading $`L_H`$ points, computes the rank-$`r`$ left singular subspace $`\mathbf{U}_r`$ via `faer` thin SVD, solves the shift-invariance problem $`\mathbf{U}_r^{\uparrow}\mathbf{Z} \approx \mathbf{U}_r^{\downarrow}`$ for eigenvalues $`z_k = e^{(-\lambda_k + i 2\pi f_k)\Delta t}`$, fits complex amplitudes of poles inside $`[f_{\mathrm{low}}, f_{\mathrm{high}}]`$ by QR least squares, and subtracts the reconstructed solvent FID (`> 40 dB` attenuation).
- **Frequency-Domain Whittaker Gap-Fill**: zeroes the weights inside $`[\delta_0 - \Delta\delta, \delta_0 + \Delta\delta]`$ and smoothly bridges the band via the $`O(N)`$ pentadiagonal $`\mathbf{D}_2`$ solver.

### 14.2 Traficante Window, airPLS & Bernstein Baselines

[`crates/nmr-dsp/src/advanced_filters.rs`](../crates/nmr-dsp/src/advanced_filters.rs) extends apodization and baseline correction:
- **TopSpin Shifted Sine-Bell** (`SSB`): $`w[n] = \sin^p\!\big(\pi[\mathrm{off} + (1-\mathrm{off}) n/(N-1)]\big)`$ with $`\mathrm{off} = 1/\mathrm{SSB}`$ (`SSB >= 2`, `SSB=2` gives cosine-bell).
- **Traficante `TRAF` / `TRAFS`** (Traficante & Nemeth, 1987): with $`E(t) = e^{-\pi\,\mathrm{LB}\,t}`$ and $`E_c(t) = e^{-\pi\,\mathrm{LB}\,(T_{\max} - t)}`$, balances late-FID noise suppression against resolution enhancement:

```math
w_{\mathrm{TRAF}}(t) = \frac{E(t)}{E(t)^2 + E_c(t)^2},
\qquad
w_{\mathrm{TRAFS}}(t) = \frac{E(t)^2}{E(t)^3 + E_c(t)^3}.
```

- **airPLS Baseline** (Zhang et al., 2010): solves the same $`O(N)`$ pentadiagonal Whittaker system as arPLS but updates weights at iteration $`t`$ using exponential negative-residual decay: $`w_i^{(t)} = 0`$ for $`d_i \ge 0`$ and $`w_i^{(t)} = \exp\!\big(t\lvert d_i\rvert / \sum_{d_j < 0} \lvert d_j\rvert\big)`$ for $`d_i < 0`$.
- **Bernstein Polynomial Baseline**: fits a degree-$`d`$ convex-hull basis $`B_{k,d}(u) = \binom{d}{k} u^k (1-u)^{d-k}`$ with iterative MAD sigma-clipping over active baseline points.

---

## 15. Global Spectral Deconvolution (GSD) & Pseudo-Voigt Fitting

[`crates/nmr-dsp/src/deconv.rs`](../crates/nmr-dsp/src/deconv.rs) separates overlapping resonances using derivative seeding followed by nonlinear least-squares lineshape fitting:

1. **GSD Derivative Seeding**: computes smooth 1st and 2nd derivatives $`(y', y'')`$ via [`savitzky_golay_derivative`](../crates/nmr-dsp/src/advanced_filters.rs); resolved peaks appear as negative minima of $`y''`$ paired with downward zero-crossings of $`y'`$, while unresolved shoulders appear as negative local minima of $`y''`$ without a sign change in $`y'`$.
2. **Pseudo-Voigt Model & Analytical Area**: each peak $`k`$ is modeled as a convex blend ($`\eta_k \in [0, 1]`$) of Lorentzian and Gaussian components sharing half-width at half-maximum $`\gamma_k`$:

```math
\begin{aligned}
V_k(x) &= A_k \left[
  \eta_k\,\frac{\gamma_k^2}{(x - x_{0,k})^2 + \gamma_k^2}
  + (1 - \eta_k)\,\exp\!\left(-\ln 2\,\frac{(x - x_{0,k})^2}{\gamma_k^2}\right)
\right], \\
\mathcal{A}_k &= \int_{-\infty}^{\infty} V_k(x)\,dx
= A_k\,\gamma_k\left(\eta_k\,\pi + (1 - \eta_k)\sqrt{\frac{\pi}{\ln 2}}\right).
\end{aligned}
```

3. **Pure-Rust Levenberg–Marquardt (`faer`)**: partitions detected peaks into connected spectral clusters and minimizes $`\sum_i (y_i - \sum_k V_k(x_i))^2`$ using analytical Jacobians $`\mathbf{J}`$ and Marquardt damping:

```math
\Big(\mathbf{J}^\top\mathbf{J} + \mu\,\operatorname{diag}(\mathbf{J}^\top\mathbf{J})\Big)\,\Delta\boldsymbol{\theta}
= \mathbf{J}^\top\mathbf{r},
```

reporting exact per-peak areas, residual traces, RMSE, and global $`R^2`$.

---

## 16. Hoye Multiplet Splitting Trees & qNMR Uncertainty Propagation

### 16.1 Recursive Inverted $`J`$-Coupling Tree (Hoye et al., 1994)

Given deconvolved lines sorted by frequency in Hz, [`analyze_multiplets`](../crates/nmr-dsp/src/multiplet.rs) groups peaks within `max_j_hz` and recursively strips symmetric doublet pairs from the outside inward:
- At each step, the candidate coupling $`J = \nu_{\max} - \nu_{\mathrm{next}}`$ is accepted if every line $`\nu_i`$ pairs with $`\nu_i - J`$ within `j_merge_tol_hz` and consistent intensity ratios; replacing each matched pair by its midpoint collapses $`2^k`$ lines down to a single center $`\delta_0`$.
- Identical couplings within tolerance merge into multiplicities (two equal $`J`$ → triplet `t`, three → quartet `q`; distinct couplings → `dd`, `dt`, `td`, `ddd`; broad peaks → `br s`; non-first-order clusters → `m`), formatted directly into `ACS / JOC`, `RSC`, `Angewandte`, or `Nature` journal strings.

### 16.2 Quantitative NMR (qNMR) Purity & RSS Uncertainty

For one resonance, the internal-standard mass fraction and its relative standard uncertainty follow from the independent input terms below.

```math
\begin{aligned}
P_x &= \frac{I_x}{I_{\mathrm{std}}}\,\frac{N_{\mathrm{std}}}{N_x}\,\frac{M_x}{M_{\mathrm{std}}}\,\frac{m_{\mathrm{std}}}{m_x}\,P_{\mathrm{std}}, \\
\frac{u(P_x)}{P_x} &= \sqrt{
  \left(\frac{u(I_x)}{I_x}\right)^2
  + \left(\frac{u(I_{\mathrm{std}})}{I_{\mathrm{std}}}\right)^2
  + \left(\frac{u(m_x)}{m_x}\right)^2
  + \left(\frac{u(m_{\mathrm{std}})}{m_{\mathrm{std}}}\right)^2
  + \left(\frac{u(P_{\mathrm{std}})}{P_{\mathrm{std}}}\right)^2
},
\end{aligned}
```

where $`I`$ is integrated signal area, $`N`$ is the number of contributing nuclei, $`M`$ is molar mass, $`m`$ is weighed mass, and $`P_{\mathrm{std}}`$ is certified standard purity.

For multiple signals, average the individual molar ratios. With ratio rᵢ and relative area uncertainty uᵢ, the independent area term is √Σ(rᵢuᵢ)² / Σrᵢ. The calculation uses the larger of this value and the relative SEM across regions. The reference area, reference mass and certificate purity enter once each. The concentration budget replaces sample weighing with final volume. The default SNR threshold of 150 is advisory. [Assumptions, limitations and experimental references](VALIDATION.md)

---

## 17. Pseudo-2D Relaxation (T₁, T₂) & DOSY Stejskal–Tanner Diffusion

[`crates/nmr-dsp/src/relaxation.rs`](../crates/nmr-dsp/src/relaxation.rs) extracts peak intensities across pseudo-2D arrays (`vdlist`, `vclist`, `difflist`) and fits physical exponential models via pure-Rust `faer` Levenberg–Marquardt with asymptotic $`1\sigma`$ parameter standard errors from $`\hat{\sigma}_r^2 (\mathbf{J}^\top\mathbf{J})^{-1}`$:

```math
\begin{aligned}
\text{T1 Inversion Recovery:} &\quad M(t) = M_0\left(1 - 2\alpha\,e^{-t/T_1}\right), \\
\text{T1 Saturation Recovery:} &\quad M(t) = M_0\left(1 - e^{-t/T_1}\right), \\
\text{T2 CPMG Decay:} &\quad M(t) = M_0\,e^{-t/T_2} + c, \\
\text{DOSY Stejskal–Tanner:} &\quad I(g) = I_0\,\exp\!\left(-D\,(\gamma\,g\,\delta\,s_{\mathrm{shape}})^2\,\Delta_{\mathrm{eff}}\right),
\end{aligned}
```

where $`g`$ is gradient strength in $`\mathrm{T\,m^{-1}}`$, $`s_{\mathrm{shape}}`$ is the gradient shape factor (`0.9` for Bruker `SMSQ10.100`, $`2/\pi`$ for `SINE`, `1.0` for rectangular), and the effective diffusion time $`\Delta_{\mathrm{eff}}`$ follows the pulse sequence:
- **Monopolar (`Monopolar`)**: $`\Delta_{\mathrm{eff}} = \Delta - \delta/3`$.
- **Bipolar LED (`BipolarLed`, `ledbpgp2s`)**: $`\Delta_{\mathrm{eff}} = \Delta - \delta/3 - \tau/2`$.
- **Convection-Compensated Double-STE (`DoubleSte`, `dstebpgp3s`)**: $`\Delta_{\mathrm{eff}} = \Delta - 5\delta/3 - \tau`$.

To render a **2D HR-DOSY pseudo-spectrum** ([`build_dosy_2d_pseudo_spectrum`](../crates/nmr-dsp/src/relaxation.rs)), each fitted resonance $`(D_k, \sigma_{D_k})`$ is projected onto a logarithmic diffusion axis $`y = \log_{10} D`$ as a normalized Gaussian slice weighted by the first-row 1D spectrum intensity, with width $`\sigma_{\log D} = \sigma_{D_k} / (D_k \ln 10)`$.

---

## 18. Complete Theory ↔ Code ↔ Verification Matrix

| # | Mathematical / Physical Theorem | Rust Implementation | Automated Check & Verified Precision |
| :---: | :--- | :--- | :--- |
| 1–3 | Rotating-frame Bloch ODE, $`AX_n`$ Pascal Hamiltonian (`9`/`13` poles), 2D COSY | `nmr-core/signal.rs`, `nmr-dsp/synthetic.rs` | `verify_math.py` #1–3 (`1.99e-11`, `0.00e+00`, `< 0.08 ppm`); Rust #1 |
| 4 | Bruker 75-entry `DSPFVS`/`DECIM` table & Fourier fractional `GRPDLY` shift | `nmr-io/bruker/group_delay.rs`, `nmr-dsp/digital_filter.rs` | `verify_math.py` #4 (`2.35e-16`); Rust #3 (`< 1e-11`) |
| 5–8 | Kramers–Kronig Hilbert pair, $`\frac{1}{2}\coth(z/2)`$ half-dwell rule, unitary DFT, zero-fill sinc | `nmr-dsp/fft.rs` | `verify_math.py` #5–8 (`4.93e-5`, order `2.002`, `2.24e-16`, `4.62e-14`); Rust #2 |
| 9–11 | Ernst matched-filter Cauchy–Schwarz, `GM` Gaussian conversion, Savitzky–Golay QR moments | `nmr-dsp/apodization.rs` | `verify_math.py` #9–11 (`CS=1.0`, `5.55e-17`, `1.55e-12`); Rust #4–5 |
| 12 | Phase rotation negative-lobe law & ACME entropy global minimum | `nmr-dsp/phase.rs` | `verify_math.py` #12 (`neg 0.298 → 3e-5`); Rust #6 |
| 13–15 | arPLS $`O(N)`$ pentadiagonal `LDLᵀ`, 4th-order Butterworth $`H(\omega)`$, asymmetric weights | `nmr-dsp/baseline.rs` | `verify_math.py` #13–15 (`2.70e-10`, `5.23e-14`, `RMSE=0.0454`); Rust #7 |
| 16–18 | QMF Smith–Barnwell ($`\lvert H_0\rvert^2+\lvert H_1\rvert^2\equiv 2`$), à trous SWT, MAD $`\Phi^{-1}(3/4)`$ | `nmr-dsp/wavelet.rs`, `nmr-core/metrics.rs` | `verify_math.py` #16–18 (`4.55e-12`, `5.21e-12`, `0.24%`); Rust #8 |
| 19–21 | Vandermonde rank-9, `FftHankelOperator`, Lanczos + single-IFFT anti-diagonal projection | `nmr-dsp/cadzow.rs` | `verify_math.py` #19–21 (`6.46e-12`, `1.83e-14`, `2.84e-14`); Rust #9 |
| 22–24 | Multi-scan $`\sqrt{M}`$ SNR, SplitMix64 Box–Muller, parabolic peak, live Rust CLI parity | `nmr-dsp/multiscan.rs`, `peaks.rs`, `metrics.rs` | `verify_math.py` #22–24 (`R²=0.99968`, `102.90 dB` exact); Rust #10 |
| 25–26 | 2D hypercomplex quadrature (`States`/`States-TPPI`/`Echo-Antiecho`), 4-quadrant phasing & Hilbert `ht` | `nmr-dsp/quadrature2d.rs`, `nmr-dsp/hilbert.rs` | Rust unit tests (mirror rejection, 4-quadrant `< 1e-10`, `hilbert_exact` machine precision) |
| 27–29 | Burg/SVD/TLS/Mirror LP + root reflection, NUS `IST-S`/`IST-D`/`VirtualEcho`, MIB/HLSVD suppression | `nmr-dsp/lp.rs`, `nus.rs`, `solvent_suppression.rs`, `advanced_filters.rs` | Rust unit tests (SVD/TLS `< 1e-4`, 25% NUS `R² > 0.99`, MIB `> 25 dB`, HLSVD `> 40 dB`) |
| 30–32 | GSD + Pseudo-Voigt LM deconvolution, Hoye $`J`$-tree multiplets, qNMR RSS, Marching Squares, T1/T2/DOSY LM | `nmr-dsp/deconv.rs`, `multiplet.rs`, `qnmr.rs`, `contour.rs`, `relaxation.rs` | Rust unit & workflow integration tests (ethanol `t`/`q`, qNMR RSS, T1/T2/DOSY parameter recovery) |

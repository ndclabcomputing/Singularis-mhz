<div align="center">

# 🌌 SINGULARIS (`singularis-mhz`)

**S**imulating **I**nspiral **N**onlinear-dynamics, **G**ravitational-wave **U**ncertainty, **L**indblad **A**mplification & **R**ate-**I**nduced **S**ensitivity

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25167308.svg)](https://doi.org/10.5281/zenodo.25167308)
[![Julia](https://img.shields.io/badge/Julia-1.10%2B-9558B2?logo=julia&logoColor=white)](https://julialang.org/)
[![CUDA](https://img.shields.io/badge/CUDA-12.x%20GPU-76B900?logo=nvidia&logoColor=white)](https://cuda.juliagpu.org/)
[![Band](https://img.shields.io/badge/GW%20Band-0.1%E2%80%93100%20mHz-0A66C2)](#3-millihertz-observational-bridge-lisa-taiji--tianqin)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

*GPU-accelerated Julia/CUDA suite for **chaotic quantum metrology**, **rate-induced tipping (R-tipping)**, and **Wada basin diagnostics** in inspiralling supermassive black hole binaries, built for the **LISA–Taiji–TianQin** millihertz network.*

[Overview](#-scientific-pillars) •
[Architecture](#-pipeline-architecture) •
[Quickstart](#-quickstart) •
[Outputs](#-simulation-blocks--outputs) •
[Audit](#-numerical-convergence--reproducibility) •
[Citation](#-citation)

</div>

---

> [!NOTE]
> **Accompanying Manuscript:**
> *Chaotic Quantum Metrology and Rate-Induced Tipping in Inspiralling Massive Black Hole Binaries: Implications for the LISA–Taiji–TianQin Network*
> Submitted to **Science China Physics, Mechanics & Astronomy (SCPMA)**.

---

## ✨ Why SINGULARIS?

In inspiralling supermassive black hole binaries ($M \sim 10^5\text{--}10^7\,M_\odot$), relativistic chaos and non-autonomous orbital decay do not merely act as decorrelating noise—they carve **fractal Wada boundaries** and trigger **rate-induced tipping** where Quantum Fisher Information ($\mathcal{F}_Q$) exhibits critical divergences.

`SINGULARIS` integrates $10^6$ coupled relativistic-quantum trajectories directly on NVIDIA GPUs in double precision (`Float64`) with zero dynamic GPU allocations, bridging strong-field general relativity, open quantum systems, and space-based gravitational-wave astronomy.

---

## 🔬 Scientific Pillars

### 1. Non-Autonomous Relativistic Dynamics & R-Tipping (`1PN + 2.5PN`)
* Coupled evolution of binary semimajor axis $a(t)$ and eccentricity $e(t)$ under **Peters–Mathews 2.5PN** radiation reaction, **1PN** pericenter advance, and **Lense–Thirring** spin–orbit frame dragging.
* High-resolution ($1000 \times 1000$) **snapshot basins** across the inspiral, tracking the Daza Wada parameter $W$, boundary fractal dimension $d_B(t) = 2 - \alpha(t)$, and the critical decay rate $r_{\mathrm{crit}} = |da/dt|_{\mathrm{crit}}$ separating *tracking* from *tipping*.

### 2. Proper-Time Open Quantum Metrology (`GKSL + QFI`)
* Covariant **Gorini–Kossakowski–Sudarshan–Lindblad (GKSL)** master equation synchronized with the probe's relativistic proper time $d\tau/dt$.
* Computes **Quantum Fisher Information** $\mathcal{F}_Q(\theta)$ via Uhlmann–Bures fidelity for source parameters $\theta \in \{M_c, \chi, e_0\}$ alongside local Lyapunov exponents $\lambda_{\mathrm{loc}}$, validating the fractal scaling law:

$$
\mathcal{F}_Q \sim \exp(2\lambda_{\mathrm{loc}}\tau)\cdot d^{-(1-\alpha)}
$$

* Maps the 2D **chaos-versus-decoherence** survival window $(\gamma, \tau_{\mathrm{dec}})$ via the metrological gain ratio $\mathcal{F}_Q(\gamma)/\mathcal{F}_Q^{\mathrm{reg}}$.

### 3. Millihertz Observational Bridge (`LISA · Taiji · TianQin`)
* Projects geometrized ($G=c=1$) dynamics into the observable millihertz band ($10^{-4}\text{--}10^{-1}\ \mathrm{Hz}$).
* Implements nominal noise Power Spectral Density curves $S_n(f)$ and computes the classical **Fisher Information Matrix** $F_{ij}$ and covariance ellipses $(\Delta M_c/M_c \text{ vs. } \Delta\chi)$:

| Mission | Arm Length $L$ | Peak Sensitivity Band | Role in Network |
| :--- | :---: | :---: | :--- |
| **LISA** | $2.5 \times 10^6\ \mathrm{km}$ | $0.5\text{--}10\ \mathrm{mHz}$ | Heliocentric baseline |
| **Taiji** | $3.0 \times 10^6\ \mathrm{km}$ | $0.1\text{--}10\ \mathrm{mHz}$ | Enhanced low-frequency reach |
| **TianQin** | $\sqrt{3} \times 10^5\ \mathrm{km}$ | $10\text{--}100\ \mathrm{mHz}$ | Geocentric high-frequency precision |
| **Combined Network** | Joint Array | $0.1\text{--}100\ \mathrm{mHz}$ | Degeneracy breaking & synergistic gain |

---

## 🧩 Pipeline Architecture

```mermaid
flowchart LR
    A[1PN + Lense-Thirring<br/>+ 2.5PN Peters-Mathews] --> B[Snapshot Basins<br/>Wada W & r_crit]
    A --> C[Proper-Time GKSL<br/>dτ/dt GPU Solver]
    C --> D[Uhlmann-Bures QFI<br/>F_Q vs λ_loc]
    C --> E[Chaos vs Decoherence<br/>2D Sweep γ, τ_dec]
    D --> F[LISA · Taiji · TianQin<br/>Fisher Matrix & Ellipses]
```

### Repository Layout

```text
singularis-mhz/
├── README.md
├── LICENSE                          # MIT License
├── Project.toml                     # Julia environment & dependencies
├── src/
│   └── singularis_scpma_cuda.jl     # Complete 5-block Julia/CUDA simulation suite
├── scripts/
│   └── plot_scpma_panels.py         # Publication-grade plotting (Figs. 1–4, 300–600 DPI)
└── results_scpma/                   # Generated .bin and .csv outputs (git-ignored)
```

---

## 🚀 Quickstart

### Requirements
* **GPU:** NVIDIA GPU with CUDA Compute Capability $\ge 7.0$ (`Float64` support recommended)
* **Software:** Julia `1.10+`, CUDA Toolkit `12.x`, and Python `3.9+` *(optional, for plotting)*

### Installation

```bash
git clone https://github.com/<your-username>/singularis-mhz.git
cd singularis-mhz

# Install Julia dependencies
julia -e 'using Pkg; Pkg.add(["CUDA", "LinearAlgebra", "Statistics", "DelimitedFiles", "Printf"])'

# (Optional) Install Python plotting dependencies
pip install numpy matplotlib scipy
```

### Run the Full 5-Block GPU Suite

```bash
julia --threads=auto src/singularis_scpma_cuda.jl
```

---

## 📊 Simulation Blocks & Outputs

All numerical outputs are automatically saved to `./results_scpma/`:

| Block | Output Files | Scientific Deliverable |
| :---: | :--- | :--- |
| **1** | `fig1_snapshot_t{1,2,3}.bin`<br/>`fig1_snapshot_metrics.csv`<br/>`fig1_rtipping_sweep.csv` | $1000\times 1000$ snapshot basins at $t_1, t_2, t_3$, fractal metrics $(W, \alpha, d_B)$, and R-tipping sweep for $r_{\mathrm{crit}}$. |
| **2** | `fig2_qfi_mc.bin`<br/>`fig2_qfi_chi.bin`<br/>`fig2_lyap_loc.bin` | $1000\times 1000$ maps of $\mathcal{F}_Q(M_c)$, $\mathcal{F}_Q(\chi)$, and local Lyapunov exponent $\lambda_{\mathrm{loc}}$. |
| **3** | `fig3_gamma_axes.csv`<br/>`fig3_T_axes.csv`<br/>`fig3_gain_ratio.csv` | 2D chaos-vs-decoherence sweep measuring the metrological gain ratio $\mathcal{F}_Q(\gamma)/\mathcal{F}_Q^{\mathrm{reg}}$. |
| **4** | `fig4_noise_asd.csv`<br/>`fig4_cov_{LISA,Taiji,TianQin,Network}.csv` | Noise ASD curves $\sqrt{S_n(f)}$ and $3\times 3$ classical covariance matrices $\Sigma = F^{-1}$ for $\{M_c, \chi, e_0\}$. |
| **5** | `audit_rk4_dt.csv`<br/>`audit_qfi_de.csv`<br/>`audit_wada_wr.csv` | Automated convergence audit for RK4 step $\Delta t$, QFI step $\delta\epsilon$, and Wada radius $w_r$. |

---

## ✅ Numerical Convergence & Reproducibility

Block 5 runs an automated verification suite aligned with **SCPMA** editorial standards:

- [x] **Integrator stability:** RK4 time-step refinement across $\Delta t \in \{0.025, 0.0125, 0.00625\}\ t_g$.
- [x] **QFI finite-difference robustness:** Centered-difference stability across $\delta\epsilon \in [10^{-5}, 10^{-3}]$.
- [x] **Topological invariance:** Sensitivity of the Daza Wada merging parameter $W$ to neighborhood radius $w_r \in \{2, 3, 4\}$.

---

## 📖 Citation

If you use `SINGULARIS` in your research, please cite the Zenodo software archive ([`10.5281/zenodo.25167308`](https://doi.org/10.5281/zenodo.25167308)) and the accompanying paper:

```bibtex
@software{Ribeiro2026SingularisCode,
  author    = {Ribeiro, Mauricio A. and Martins, Rafaela R.},
  title     = {{SINGULARIS}: Chaotic Quantum Metrology and Rate-Induced Tipping in Inspiralling Massive Black Hole Binaries},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25167308},
  url       = {https://doi.org/10.5281/zenodo.25167308}
}

@article{Ribeiro2026Singularis,
  title   = {Chaotic Quantum Metrology and Rate-Induced Tipping in Inspiralling Massive Black Hole Binaries: Implications for the LISA--Taiji--TianQin Network},
  author  = {Ribeiro, Mauricio A. and Martins, Rafaela R.},
  journal = {Science China Physics, Mechanics \& Astronomy},
  year    = {2026},
  note    = {Software archived on Zenodo: \url{https://doi.org/10.5281/zenodo.25167308}}
}
```

---

## 📄 License

Released under the **MIT License** — see [LICENSE](LICENSE) for details.

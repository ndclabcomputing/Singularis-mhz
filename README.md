# SINGULARIS (`singularis-mhz`)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25167308.svg)](https://doi.org/10.5281/zenodo.25167308)

**S**imulating **I**nspiral **N**onlinear-dynamics, **G**ravitational-wave **U**ncertainty, **L**indblad **A**mplification & **R**ate-**I**nduced **S**ensitivity

GPU-accelerated Julia/CUDA simulation suite for **chaotic quantum metrology**, **rate-induced tipping (R-tipping)**, and **Wada basin diagnostics** in inspiralling supermassive black hole binaries (SMBHBs), tailored to the **LISA–Taiji–TianQin** millihertz gravitational-wave network.

This repository provides the complete numerical pipeline and reproducibility scripts accompanying the manuscript:

> **Chaotic Quantum Metrology and Rate-Induced Tipping in Inspiralling Massive Black Hole Binaries: Implications for the LISA–Taiji–TianQin Network**
>
> *Submitted to Science China Physics, Mechanics & Astronomy (SCPMA)*

## Scientific Overview

`SINGULARIS` bridges three domains of theoretical and computational physics:

1. **Non-Autonomous Relativistic Dynamics & Rate-Induced Tipping (1PN + 2.5PN):**

   Coupled evolution of the binary semimajor axis $a(t)$ and eccentricity $e(t)$ under Peters–Mathews 2.5PN gravitational-wave radiation reaction, 1PN pericenter advance, and Lense–Thirring spin–orbit frame dragging. The suite maps $1000 \times 1000$ *snapshot basins* across the inspiral, extracts the Wada parameter $W$ and boundary fractal dimension $d_B(t) = 2 - \alpha(t)$, and identifies the critical decay rate $r_{\mathrm{crit}} = \vert{}da/dt\vert{}_{\mathrm{crit}}$ governing the *tracking* $\to$ *tipping* transition.

2. **Proper-Time Open Quantum Metrology (GKSL + QFI):**

   Covariant integration of the Gorini–Kossakowski–Sudarshan–Lindblad (GKSL) master equation synchronized with the probe's proper time $d\tau/dt$. Evaluates the Quantum Fisher Information (QFI) $\mathcal{F}_Q(\theta)$ via Uhlmann–Bures fidelity for astrophysical source parameters $\theta \in \{M_c, \chi, e_0\}$ alongside local Lyapunov exponents $\lambda_{\mathrm{loc}}$, testing the fractal scaling law:
   

   $$
   \mathcal{F}_Q \sim \exp(2\lambda_{\mathrm{loc}}\tau)\cdot d^{-(1-\alpha)}
   $$

   
   and mapping the 2D chaos-versus-decoherence survival window $(\gamma, \tau_{\mathrm{dec}})$.

3. **Millihertz Observational Bridge (LISA, Taiji & TianQin):**

   Projects geometrized-unit ($G = c = 1$) dynamics into the observable millihertz band ($10^{-4}$–$10^{-1}\ \mathrm{Hz}$) for $M \sim 10^5$–$10^7\ M_\odot$ binaries. Implements nominal power spectral density noise curves $S_n(f)$ for **LISA** ($L = 2.5\times 10^6\ \mathrm{km}$), **Taiji** ($L = 3.0\times 10^6\ \mathrm{km}$), **TianQin** ($L = \sqrt{3}\times 10^5\ \mathrm{km}$), and the combined network, computing the classical Fisher Information Matrix $F_{ij}$ and parameter covariance ellipses $(\Delta M_c/M_c \text{ vs. } \Delta\chi)$.

## Repository Structure

```
singularis-mhz/
├── README.md
├── LICENSE                          # MIT License
├── Project.toml                     # Julia environment & dependencies
├── src/
│   └── singularis_scpma_cuda.jl     # Complete 5-block Julia/CUDA simulation suite
├── scripts/
│   └── plot_scpma_panels.py         # Publication-grade plotting (Figs. 1–4, 300–600 DPI)
└── results_scpma/                   # Generated .bin and .csv outputs (ignored by git)

```

## Requirements & Installation

### Hardware

* NVIDIA GPU with CUDA Compute Capability $\ge 7.0$ (double-precision `Float64` support recommended).

* Tested with Julia 1.10+ and CUDA Toolkit 12.x.

### Setup

Clone the repository and instantiate the Julia environment:

```
git clone https://github.com/<your-username>/singularis-mhz.git
cd singularis-mhz

```

Install the required Julia packages:

```
julia -e 'using Pkg; Pkg.add(["CUDA", "LinearAlgebra", "Statistics", "DelimitedFiles", "Printf"])'

```

*(Optional, for plotting)* Install Python dependencies:

```
pip install numpy matplotlib scipy

```

## Usage

Run the complete 5-block GPU simulation pipeline:

```
julia --threads=auto src/singularis_scpma_cuda.jl

```

All outputs are automatically written to `./results_scpma/`:

| Block | Output Files | Description | 
| ----- | ----- | ----- | 
| **Block 1** | `fig1_snapshot_t{1,2,3}.bin`, `fig1_snapshot_metrics.csv`, `fig1_rtipping_sweep.csv` | $1000\times 1000$ snapshot basins at $t_1, t_2, t_3$, fractal metrics $(W, \alpha, d_B)$, and R-tipping sweep for $r_{\mathrm{crit}}$. | 
| **Block 2** | `fig2_qfi_mc.bin`, `fig2_qfi_chi.bin`, `fig2_lyap_loc.bin` | $1000\times 1000$ maps of $\mathcal{F}_Q(M_c)$, $\mathcal{F}_Q(\chi)$, and local Lyapunov exponent $\lambda_{\mathrm{loc}}$. | 
| **Block 3** | `fig3_gamma_axes.csv`, `fig3_T_axes.csv`, `fig3_gain_ratio.csv` | 2D chaos-vs-decoherence sweep measuring the metrological gain ratio $\mathcal{F}_Q(\gamma)/\mathcal{F}_Q^{\mathrm{reg}}$. | 
| **Block 4** | `fig4_noise_asd.csv`, `fig4_cov_{LISA,Taiji,TianQin,Network}.csv` | Noise ASD curves $\sqrt{S_n(f)}$ and $3\times 3$ classical covariance matrices $\Sigma = F^{-1}$ for $\{M_c, \chi, e_0\}$. | 
| **Block 5** | `audit_rk4_dt.csv`, `audit_qfi_de.csv`, `audit_wada_wr.csv` | Numerical convergence audit for RK4 step $\Delta t$, QFI finite-difference step $\delta\epsilon$, and Wada radius $w_r$. | 

## Numerical Convergence & Reproducibility

Block 5 executes an automated convergence checklist aligned with SCPMA editorial standards:

* **Integrator stability:** RK4 time-step refinement across $\Delta t \in \{0.025, 0.0125, 0.00625\}\ t_g$.

* **QFI finite-difference robustness:** Centered-difference stability across $\delta\epsilon \in [10^{-5}, 10^{-3}]$.

* **Topological invariance:** Sensitivity of the Daza Wada merging parameter $W$ to neighborhood radius $w_r \in \{2, 3, 4\}$.

## Citation

If you use `SINGULARIS` or its numerical routines in your research, please cite the software archive on Zenodo (`10.5281/zenodo.25167308`) and the accompanying manuscript:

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

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

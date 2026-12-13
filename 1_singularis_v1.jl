#!/usr/bin/env julia
# ==============================================================================
# SCPMA Simulation Suite (Julia/CUDA)
# "Chaotic Quantum Metrology and Rate-Induced Tipping in Inspiralling
#  Massive Black Hole Binaries: Implications for the LISA-Taiji-TianQin Network"
#
# Blocos:
#   1. Dinâmica 1PN + Lense-Thirring + Peters-Mathews 2.5PN (a(t), e(t)),
#      Snapshot Basins (t1, t2, t3), Wada (W), d_B = 2 - alpha e limiar r_crit.
#   2. GKSL em tempo próprio (dτ/dt), QFI via fidelidade de Uhlmann/Bures para
#      θ ∈ {M_c, χ} e Expoente de Lyapunov Local (λ_loc) em grade 1000x1000.
#   3. Varredura 2D (γ, τ_dec): Caos vs. Decoerência (F_Q(γ) / F_Q^reg).
#   4. Ponte Observacional: LISA, Taiji, TianQin, Rede Combinada, Matriz de
#      Fisher Clássica F_ij e elipses de covariância (ΔM_c/M_c vs Δχ).
#   5. Auditoria de Convergência: RK4 (Δt), QFI (δε) e Wada (w_r).
# ==============================================================================

using CUDA
using LinearAlgebra
using Statistics
using DelimitedFiles
using Printf

const OUTDIR = "results_scpma"
mkpath(OUTDIR)

# ==============================================================================
# ESTRUTURA DE PARÂMETROS FÍSICOS (UNIDADES GEOMÉTRICAS G = M = c = ħ = 1)
# ==============================================================================
struct SimParams
    qm::Float64       # Razão de massas m2/m1
    m1::Float64       # Massa primária
    m2::Float64       # Massa secundária
    eta::Float64      # Razão simétrica m1*m2
    chi1::Float64     # Spin adimensional BH 1
    chi2::Float64     # Spin adimensional BH 2
    a0::Float64       # Semieixo maior inicial (r_g)
    e0::Float64       # Excentricidade inicial
    a_merger::Float64 # Corte de fusão (r_g)
    r_cap1::Float64   # Raio de captura BH 1
    r_cap2::Float64   # Raio de captura BH 2
    r_esc::Float64    # Raio de escape
    r_ref::Float64    # Raio fiducial do disco ADAF
    h_asp::Float64    # Razão de aspecto H/r
    s_exp::Float64    # Expoente radial de densidade
    p_exp::Float64    # Expoente radial de temperatura
    n0::Float64       # Densidade fiducial
    T0::Float64       # Temperatura fiducial
    Bpol::Float64     # Campo poloidal
    Btor::Float64     # Campo toroidal
    qtilde::Float64   # Acoplamento magnético q B0 / m_A
    gfac::Float64     # Fator giromagnético
    nu0::Float64      # Arrasto colisional
    g_phi::Float64    # Taxa de pure dephasing γ_φ
    g_rel::Float64    # Taxa de relaxamento térmico γ_rel
    eps_rr::Float64   # Fator de escala de reação de radiação (1.0 = 2.5PN)
end

function default_params(; qm=0.65, chi1=0.75, chi2=0.55, a0=11.5, e0=0.12,
                        g_phi=0.042, g_rel=0.0105, eps_rr=1.0)
    m1 = 1.0 / (1.0 + qm)
    m2 = qm / (1.0 + qm)
    eta = m1 * m2
    return SimParams(
        qm, m1, m2, eta, chi1, chi2, a0, e0, 5.2,
        1.70, 1.10, 65.0, 6.0, 0.35, 1.5, 1.0,
        1.0, 0.25, 1.0, 0.70, 0.48, 2.0023, 2.2e-3,
        g_phi, g_rel, eps_rr
    )
end

# ==============================================================================
# FUNÇÕES DEVICE (GPU): DINÂMICA ORBITAL 1PN + LENSE-THIRRING + 2.5PN (a, e)
# ==============================================================================

# Equações de Peters-Mathews 2.5PN acopladas para da/dt e de/dt + fase 1PN
@inline function binary_derivatives(a::Float64, e::Float64, p::SimParams)
    e2 = e * e
    om_e2 = max(1.0 - e2, 1e-8)
    fe = (1.0 + (73.0/24.0)*e2 + (37.0/96.0)*e2*e2) / (om_e2^3.5)
    ge = (1.0 + (121.0/304.0)*e2) / (om_e2^2.5)

    dadt = -p.eps_rr * (64.0/5.0) * p.eta * fe / (a*a*a)
    dedt = -p.eps_rr * (304.0/15.0) * p.eta * e * ge / (a*a*a*a)
    dphidt = (a^(-1.5)) * (1.0 + (3.0 - p.eta) / (2.0 * a))
    return dadt, dedt, dphidt
end

# Avalia campo gravitacional, plasma ADAF, aceleração e precessão de spin
@inline function eval_fields_and_rhs(
    rx::Float64, ry::Float64, rz::Float64,
    vx::Float64, vy::Float64, vz::Float64,
    Px::Float64, Py::Float64, Pz::Float64,
    a::Float64, e::Float64, phi::Float64, p::SimParams
)
    # Posição instantânea da binária com excentricidade e(t)
    r_orb = a * (1.0 - e * e) / (1.0 + e * cos(phi))
    cphi = cos(phi); sphi = sin(phi)
    x1 = -p.m2 * r_orb * cphi; y1 = -p.m2 * r_orb * sphi
    x2 =  p.m1 * r_orb * cphi; y2 =  p.m1 * r_orb * sphi

    _, _, omega_b = binary_derivatives(a, e, p)
    vx1 =  p.m2 * r_orb * omega_b * sphi; vy1 = -p.m2 * r_orb * omega_b * cphi
    vx2 = -p.m1 * r_orb * omega_b * sphi; vy2 =  p.m1 * r_orb * omega_b * cphi

    # Deslocamentos até BH1 e BH2
    dx1 = rx - x1; dy1 = ry - y1; dz1 = rz
    dx2 = rx - x2; dy2 = ry - y2; dz2 = rz
    d1 = sqrt(dx1*dx1 + dy1*dy1 + dz1*dz1 + 1e-12)
    d2 = sqrt(dx2*dx2 + dy2*dy2 + dz2*dz2 + 1e-12)
    r  = sqrt(rx*rx + ry*ry + rz*rz + 1e-12)

    # Potencial efetivo e gravitomagnético (Lense-Thirring)
    Phi_eff = p.m1 / d1 + p.m2 / d2
    J1z = p.chi1 * p.m1 * p.m1
    J2z = p.chi2 * p.m2 * p.m2

    # h = sum 2 (J_i x d_i) / d_i^3 ; J_i along z => J x d = (-Jz*dy, Jz*dx, 0)
    hx = 2.0 * (-J1z * dy1 / (d1*d1*d1) - J2z * dy2 / (d2*d2*d2))
    hy = 2.0 * ( J1z * dx1 / (d1*d1*d1) + J2z * dx2 / (d2*d2*d2))

    v2 = vx*vx + vy*vy + vz*vz
    hdotv = hx*vx + hy*vy

    # Fator de lapso dτ/dt (com proteção timelike)
    lapse2 = max(1.0 - 2.0*Phi_eff - v2 + 2.0*hdotv, 1e-6)
    dtaudt = sqrt(lapse2)
    gammaA = 1.0 / sqrt(max(1.0 - v2, 1e-6))

    # Aceleração 1PN (EIH simplificada em coordenadas harmônicas)
    v1sq = vx1*vx1 + vy1*vy1
    v2sq = vx2*vx2 + vy2*vy2
    vdv1 = vx*vx1 + vy*vy1
    vdv2 = vx*vx2 + vy*vy2

    c1 = 1.0 - 4.0*Phi_eff - p.m2/r_orb + v2 + 2.0*v1sq - 4.0*vdv1
    c2 = 1.0 - 4.0*Phi_eff - p.m1/r_orb + v2 + 2.0*v2sq - 4.0*vdv2

    d1_dot_v = dx1*(4.0*vx - 3.0*vx1) + dy1*(4.0*vy - 3.0*vy1) + dz1*(4.0*vz)
    d2_dot_v = dx2*(4.0*vx - 3.0*vx2) + dy2*(4.0*vy - 3.0*vy2) + dz2*(4.0*vz)

    ax = -(p.m1/(d1^3))*dx1*c1 - (p.m2/(d2^3))*dx2*c2 +
          (p.m1/(d1^3))*d1_dot_v*(vx - vx1) + (p.m2/(d2^3))*d2_dot_v*(vx - vx2)
    ay = -(p.m1/(d1^3))*dy1*c1 - (p.m2/(d2^3))*dy2*c2 +
          (p.m1/(d1^3))*d1_dot_v*(vy - vy1) + (p.m2/(d2^3))*d2_dot_v*(vy - vy2)
    az = -(p.m1/(d1^3))*dz1*c1 - (p.m2/(d2^3))*dz2*c2 +
          (p.m1/(d1^3))*d1_dot_v*vz + (p.m2/(d2^3))*d2_dot_v*vz

    # Aceleração Lense-Thirring
    # (2/d^3) [ 3(J.d)/d^2 (d x v) + (v x J) ]
    f1 = 3.0 * (J1z * dz1) / (d1*d1)
    f2 = 3.0 * (J2z * dz2) / (d2*d2)
    ax += (2.0/(d1^3))*(f1*(dy1*vz - dz1*vy) + vy*J1z) + (2.0/(d2^3))*(f2*(dy2*vz - dz2*vy) + vy*J2z)
    ay += (2.0/(d1^3))*(f1*(dz1*vx - dx1*vz) - vx*J1z) + (2.0/(d2^3))*(f2*(dz2*vx - dx2*vz) - vx*J2z)
    az += (2.0/(d1^3))*(f1*(dx1*vy - dy1*vx))          + (2.0/(d2^3))*(f2*(dx2*vy - dy2*vx))

    # Amortecimento 2.5PN efetivo (Burke-Thorne / Iyer-Will)
    rdotv = rx*vx + ry*vy + rz*vz
    pref25 = -p.eps_rr * (8.0 * p.eta) / (5.0 * r*r*r)
    ax += pref25 * ((3.0*v2 + 2.0/r)*vx - rdotv*rx/(r*r))
    ay += pref25 * ((3.0*v2 + 2.0/r)*vy - rdotv*ry/(r*r))
    az += pref25 * ((3.0*v2 + 2.0/r)*vz - rdotv*rz/(r*r))

    # Perfil de plasma ADAF + cavidade de maré r_cav(t) = 2 a(t)
    fcav = 1.0 / (1.0 + exp(-(r - 2.0*a) / (0.35*a)))
    Hr = p.h_asp * r
    z_gauss = exp(-rz*rz / (2.0 * Hr * Hr))
    ne_disk = fcav * ((p.r_ref / r)^p.s_exp) * z_gauss
    ne_mini = 0.35*p.m1*exp(-d1*d1/(0.405*a*a) - rz*rz/(0.125*d1*d1 + 1e-8)) +
              0.35*p.m2*exp(-d2*d2/(0.405*a*a) - rz*rz/(0.125*d2*d2 + 1e-8))
    ne = p.n0 * (ne_disk + ne_mini)
    Tpl = p.T0 * ((p.r_ref / r)^p.p_exp) * (1.0 + 0.4*(1.0 - fcav))

    # Campo magnético (poloidal + toroidal)
    rr3 = (p.r_ref / r)^3
    Bx = p.Bpol * rr3 * (3.0*rx*rz/(r*r))
    By = p.Bpol * rr3 * (3.0*ry*rz/(r*r))
    Bz = p.Bpol * rr3 * (3.0*rz*rz/(r*r) - 1.0)

    r_cyl = sqrt(rx*rx + ry*ry + 1e-12)
    Btor_mag = p.Btor * fcav * ((p.r_ref / r)^2) * z_gauss
    Bx += -Btor_mag * (ry / r_cyl)
    By +=  Btor_mag * (rx / r_cyl)

    # Velocidade quasi-Kepleriana do plasma e arrasto
    vpl_mag = (r^(-0.5)) * z_gauss
    vplx = -vpl_mag * (ry / r_cyl)
    vply =  vpl_mag * (rx / r_cyl)

    # Força de Lorentz (E = -v_pl x B) e arrasto colisional
    Ex = -(vply*Bz)
    Ey =  (vplx*Bz)
    Ez = -(vplx*By - vply*Bx)
    Edotv = Ex*vx + Ey*vy + Ez*vz

    ax += (p.qtilde / gammaA) * (Ex + (vy*Bz - vz*By) - Edotv*vx) - (p.nu0 / gammaA)*ne*(vx - vplx)
    ay += (p.qtilde / gammaA) * (Ey + (vz*Bx - vx*Bz) - Edotv*vy) - (p.nu0 / gammaA)*ne*(vy - vply)
    az += (p.qtilde / gammaA) * (Ez + (vx*By - vy*Bx) - Edotv*vz) - (p.nu0 / gammaA)*ne*vz

    # Precessão de spin total Ω_tot^(τ) = Ω_BMT + Ω_geo + Ω_LT
    g_half = 0.5 * p.gfac
    Ox = -p.qtilde * (gammaA*(g_half - 1.0 + 1.0/gammaA)*Bx) +
          1.5*(p.m1/(d1^3))*(dy1*vz - dz1*vy) + 1.5*(p.m2/(d2^3))*(dy2*vz - dz2*vy) +
          (1.0/(d1^3))*(3.0*J1z*dz1*dx1/(d1*d1)) + (1.0/(d2^3))*(3.0*J2z*dz2*dx2/(d2*d2))
    Oy = -p.qtilde * (gammaA*(g_half - 1.0 + 1.0/gammaA)*By) +
          1.5*(p.m1/(d1^3))*(dz1*vx - dx1*vz) + 1.5*(p.m2/(d2^3))*(dz2*vx - dx2*vz) +
          (1.0/(d1^3))*(3.0*J1z*dz1*dy1/(d1*d1)) + (1.0/(d2^3))*(3.0*J2z*dz2*dy2/(d2*d2))
    Oz = -p.qtilde * (gammaA*(g_half - 1.0 + 1.0/gammaA)*Bz) +
          1.5*(p.m1/(d1^3))*(dx1*vy - dy1*vx) + 1.5*(p.m2/(d2^3))*(dx2*vy - dy2*vx) +
          (1.0/(d1^3))*(3.0*J1z*dz1*dz1/(d1*d1) - J1z) + (1.0/(d2^3))*(3.0*J2z*dz2*dz2/(d2*d2) - J2z)

    # Dinâmica GKSL em tempo próprio na representação de Bloch dP/dt = (dτ/dt)[Ω×P - R_dep(P - P_eq)]
    Omag = sqrt(Ox*Ox + Oy*Oy + Oz*Oz + 1e-16)
    nx = Ox / Omag; ny = Oy / Omag; nz = Oz / Omag

    x_th = min(Omag / max(Tpl, 1e-6), 50.0)
    nth = 1.0 / max(exp(x_th) - 1.0, 1e-12)
    G1 = p.g_rel * ne * (2.0*nth + 1.0)
    G2 = 2.0 * p.g_phi * ne + 0.5 * G1
    pinf = -tanh(0.5 * x_th)

    P_par = Px*nx + Py*ny + Pz*nz
    dPx = dtaudt * ((Oy*Pz - Oz*Py) - G2*(Px - P_par*nx) - G1*(P_par - pinf)*nx)
    dPy = dtaudt * ((Oz*Px - Ox*Pz) - G2*(Py - P_par*ny) - G1*(P_par - pinf)*ny)
    dPz = dtaudt * ((Ox*Py - Oy*Px) - G2*(Pz - P_par*nz) - G1*(P_par - pinf)*nz)

    return vx, vy, vz, ax, ay, az, dPx, dPy, dPz, d1, d2, r
end

# Um passo RK4 acoplado (partícula + Bloch + binária a(t), e(t), phi(t))
@inline function rk4_step(
    rx, ry, rz, vx, vy, vz, Px, Py, Pz, a, e, phi, dt, p::SimParams
)
    k1_rx, k1_ry, k1_rz, k1_vx, k1_vy, k1_vz, k1_Px, k1_Py, k1_Pz, _, _, _ =
        eval_fields_and_rhs(rx, ry, rz, vx, vy, vz, Px, Py, Pz, a, e, phi, p)
    k1_a, k1_e, k1_phi = binary_derivatives(a, e, p)

    hdt = 0.5 * dt
    k2_rx, k2_ry, k2_rz, k2_vx, k2_vy, k2_vz, k2_Px, k2_Py, k2_Pz, _, _, _ =
        eval_fields_and_rhs(
            rx+hdt*k1_rx, ry+hdt*k1_ry, rz+hdt*k1_rz,
            vx+hdt*k1_vx, vy+hdt*k1_vy, vz+hdt*k1_vz,
            Px+hdt*k1_Px, Py+hdt*k1_Py, Pz+hdt*k1_Pz,
            max(a+hdt*k1_a, p.a_merger), max(e+hdt*k1_e, 0.0), phi+hdt*k1_phi, p)
    k2_a, k2_e, k2_phi = binary_derivatives(max(a+hdt*k1_a, p.a_merger), max(e+hdt*k1_e, 0.0), p)

    k3_rx, k3_ry, k3_rz, k3_vx, k3_vy, k3_vz, k3_Px, k3_Py, k3_Pz, _, _, _ =
        eval_fields_and_rhs(
            rx+hdt*k2_rx, ry+hdt*k2_ry, rz+hdt*k2_rz,
            vx+hdt*k2_vx, vy+hdt*k2_vy, vz+hdt*k2_vz,
            Px+hdt*k2_Px, Py+hdt*k2_Py, Pz+hdt*k2_Pz,
            max(a+hdt*k2_a, p.a_merger), max(e+hdt*k2_e, 0.0), phi+hdt*k2_phi, p)
    k3_a, k3_e, k3_phi = binary_derivatives(max(a+hdt*k2_a, p.a_merger), max(e+hdt*k2_e, 0.0), p)

    k4_rx, k4_ry, k4_rz, k4_vx, k4_vy, k4_vz, k4_Px, k4_Py, k4_Pz, d1, d2, r =
        eval_fields_and_rhs(
            rx+dt*k3_rx, ry+dt*k3_ry, rz+dt*k3_rz,
            vx+dt*k3_vx, vy+dt*k3_vy, vz+dt*k3_vz,
            Px+dt*k3_Px, Py+dt*k3_Py, Pz+dt*k3_Pz,
            max(a+dt*k3_a, p.a_merger), max(e+dt*k3_e, 0.0), phi+dt*k3_phi, p)
    k4_a, k4_e, k4_phi = binary_derivatives(max(a+dt*k3_a, p.a_merger), max(e+dt*k3_e, 0.0), p)

    c = dt / 6.0
    rx += c*(k1_rx + 2.0*k2_rx + 2.0*k3_rx + k4_rx)
    ry += c*(k1_ry + 2.0*k2_ry + 2.0*k3_ry + k4_ry)
    rz += c*(k1_rz + 2.0*k2_rz + 2.0*k3_rz + k4_rz)
    vx += c*(k1_vx + 2.0*k2_vx + 2.0*k3_vx + k4_vx)
    vy += c*(k1_vy + 2.0*k2_vy + 2.0*k3_vy + k4_vy)
    vz += c*(k1_vz + 2.0*k2_vz + 2.0*k3_vz + k4_vz)
    Px += c*(k1_Px + 2.0*k2_Px + 2.0*k3_Px + k4_Px)
    Py += c*(k1_Py + 2.0*k2_Py + 2.0*k3_Py + k4_Py)
    Pz += c*(k1_Pz + 2.0*k2_Pz + 2.0*k3_Pz + k4_Pz)
    a   = max(a + c*(k1_a + 2.0*k2_a + 2.0*k3_a + k4_a), p.a_merger)
    e   = max(e + c*(k1_e + 2.0*k2_e + 2.0*k3_e + k4_e), 0.0)
    phi += c*(k1_phi + 2.0*k2_phi + 2.0*k3_phi + k4_phi)

    return rx, ry, rz, vx, vy, vz, Px, Py, Pz, a, e, phi, d1, d2, r
end

# Integra uma trajetória completa retornando (outcome, Px, Py, Pz, rx, ry, rz)
@inline function integrate_trajectory(r0::Float64, z0::Float64, p::SimParams,
                                      nsteps::Int32, dt::Float64)
    rx = r0; ry = 0.0; rz = z0
    rsph = sqrt(r0*r0 + z0*z0)
    vx = 0.0
    vy = 0.93 / sqrt(max(rsph, 4.0))
    vz = 0.07 * z0 / max(rsph, 1.0)
    # Estado inicial quântico: |+x> (coerência máxima no plano equatorial)
    Px = 1.0; Py = 0.0; Pz = 0.0
    a = p.a0; e = p.e0; phi = 0.0

    outcome = Int32(3) # 1: cap BH1, 2: cap BH2, 3: disk trapped, 4: jet escape
    for step in Int32(1):nsteps
        rx, ry, rz, vx, vy, vz, Px, Py, Pz, a, e, phi, d1, d2, r =
            rk4_step(rx, ry, rz, vx, vy, vz, Px, Py, Pz, a, e, phi, dt, p)
        if d1 <= p.r_cap1
            outcome = Int32(1); break
        elseif d2 <= p.r_cap2
            outcome = Int32(2); break
        elseif r >= p.r_esc
            outcome = Int32(4); break
        end
    end
    return outcome, Px, Py, Pz, rx, ry, rz
end

# Fidelidade de Uhlmann exata para 1 qubit na representação de Bloch + QFI via Bures
@inline function qfi_bures(Ppx, Ppy, Ppz, Pmx, Pmy, Pmz, de::Float64)
    np2 = min(Ppx*Ppx + Ppy*Ppy + Ppz*Ppz, 1.0)
    nm2 = min(Pmx*Pmx + Pmy*Pmy + Pmz*Pmz, 1.0)
    dotP = Ppx*Pmx + Ppy*Pmy + Ppz*Pmz
    F = 0.5 * (1.0 + dotP + sqrt(max(1.0 - np2, 0.0) * max(1.0 - nm2, 0.0)))
    F = min(max(F, 0.0), 1.0)
    return 4.0 * (1.0 - sqrt(F)) / (de * de)
end

# ==============================================================================
# KERNELS CUDA
# ==============================================================================

# Kernel Bloco 1: Snapshot Basin
function kernel_basin!(out_basin, r_grid, z_grid, p::SimParams, nsteps::Int32, dt::Float64)
    ix = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    iz = (blockIdx().y - 1) * blockDim().y + threadIdx().y
    if ix <= length(r_grid) && iz <= length(z_grid)
        outcome, _, _, _, _, _, _ = integrate_trajectory(r_grid[ix], z_grid[iz], p, nsteps, dt)
        out_basin[ix, iz] = outcome
    end
    return nothing
end

# Kernel Bloco 2: QFI(M_c), QFI(χ) e Lyapunov Local λ_loc na grade 1000x1000
function kernel_qfi_lyapunov!(
    out_qfi_mc, out_qfi_chi, out_lyap,
    r_grid, z_grid, p::SimParams, nsteps::Int32, dt::Float64, de::Float64
)
    ix = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    iz = (blockIdx().y - 1) * blockDim().y + threadIdx().y
    if ix <= length(r_grid) && iz <= length(z_grid)
        r0 = r_grid[ix]; z0 = z_grid[iz]
        T_tot = Float64(nsteps) * dt

        # 1) QFI em relação à massa de chirp M_c (parametrização via qm / η)
        p_mc_p = SimParams(p.qm + 0.5*de, 1.0/(1.0+p.qm+0.5*de), (p.qm+0.5*de)/(1.0+p.qm+0.5*de),
                           (p.qm+0.5*de)/(1.0+p.qm+0.5*de)^2, p.chi1, p.chi2, p.a0, p.e0, p.a_merger,
                           p.r_cap1, p.r_cap2, p.r_esc, p.r_ref, p.h_asp, p.s_exp, p.p_exp, p.n0, p.T0,
                           p.Bpol, p.Btor, p.qtilde, p.gfac, p.nu0, p.g_phi, p.g_rel, p.eps_rr)
        p_mc_m = SimParams(p.qm - 0.5*de, 1.0/(1.0+p.qm-0.5*de), (p.qm-0.5*de)/(1.0+p.qm-0.5*de),
                           (p.qm-0.5*de)/(1.0+p.qm-0.5*de)^2, p.chi1, p.chi2, p.a0, p.e0, p.a_merger,
                           p.r_cap1, p.r_cap2, p.r_esc, p.r_ref, p.h_asp, p.s_exp, p.p_exp, p.n0, p.T0,
                           p.Bpol, p.Btor, p.qtilde, p.gfac, p.nu0, p.g_phi, p.g_rel, p.eps_rr)

        _, Ppx, Ppy, Ppz, _, _, _ = integrate_trajectory(r0, z0, p_mc_p, nsteps, dt)
        _, Pmx, Pmy, Pmz, _, _, _ = integrate_trajectory(r0, z0, p_mc_m, nsteps, dt)
        out_qfi_mc[ix, iz] = qfi_bures(Ppx, Ppy, Ppz, Pmx, Pmy, Pmz, de)

        # 2) QFI em relação ao spin efetivo χ
        p_ch_p = SimParams(p.qm, p.m1, p.m2, p.eta, p.chi1+0.5*de, p.chi2+0.5*de, p.a0, p.e0, p.a_merger,
                           p.r_cap1, p.r_cap2, p.r_esc, p.r_ref, p.h_asp, p.s_exp, p.p_exp, p.n0, p.T0,
                           p.Bpol, p.Btor, p.qtilde, p.gfac, p.nu0, p.g_phi, p.g_rel, p.eps_rr)
        p_ch_m = SimParams(p.qm, p.m1, p.m2, p.eta, p.chi1-0.5*de, p.chi2-0.5*de, p.a0, p.e0, p.a_merger,
                           p.r_cap1, p.r_cap2, p.r_esc, p.r_ref, p.h_asp, p.s_exp, p.p_exp, p.n0, p.T0,
                           p.Bpol, p.Btor, p.qtilde, p.gfac, p.nu0, p.g_phi, p.g_rel, p.eps_rr)

        _, Ppx2, Ppy2, Ppz2, _, _, _ = integrate_trajectory(r0, z0, p_ch_p, nsteps, dt)
        _, Pmx2, Pmy2, Pmz2, _, _, _ = integrate_trajectory(r0, z0, p_ch_m, nsteps, dt)
        out_qfi_chi[ix, iz] = qfi_bures(Ppx2, Ppy2, Ppz2, Pmx2, Pmy2, Pmz2, de)

        # 3) Expoente de Lyapunov local λ_loc (separação de trajetória vizinha δ0 = 1e-6)
        d0 = 1e-6
        _, _, _, _, rx1, ry1, rz1 = integrate_trajectory(r0, z0, p, nsteps, dt)
        _, _, _, _, rx2, ry2, rz2 = integrate_trajectory(r0 + d0, z0, p, nsteps, dt)
        df = sqrt((rx2-rx1)^2 + (ry2-ry1)^2 + (rz2-rz1)^2 + 1e-18)
        out_lyap[ix, iz] = max(log(df / d0) / T_tot, 0.0)
    end
    return nothing
end

# ==============================================================================
# DIAGNÓSTICOS FRACTAIS (CPU): WADA (W_Daza) E DIMENSÃO FRACTAL d_B = 2 - α
# ==============================================================================
function compute_fractal_metrics(basin::Matrix{Int32}; wr::Int=3)
    Nx, Nz = size(basin)
    # Expoente de incerteza α via regressão log-log f(ε) ∝ ε^α
    scales = [1, 2, 4, 8]
    f_eps = zeros(Float64, length(scales))
    for (idx, s) in enumerate(scales)
        uncertain = 0
        total = 0
        for j in 1:Nz, i in (1+s):(Nx-s)
            total += 1
            if basin[i-s, j] != basin[i+s, j]
                uncertain += 1
            end
        end
        f_eps[idx] = uncertain / max(total, 1)
    end
    lx = log.(Float64.(scales))
    ly = log.(max.(f_eps, 1e-12))
    alpha = cov(lx, ly) / var(lx)
    dB = 2.0 - alpha

    # Parâmetro de Wada (merging simplificado em vizinhança de raio wr)
    active = unique(basin)
    Nact = length(active)
    if Nact < 3
        return 0.0, alpha, dB
    end
    wada_hits = 0
    boundary_pts = 0
    for j in (1+wr):(Nz-wr), i in (1+wr):(Nx-wr)
        c = basin[i, j]
        is_bnd = (basin[i-1,j]!=c || basin[i+1,j]!=c || basin[i,j-1]!=c || basin[i,j+1]!=c)
        if is_bnd
            boundary_pts += 1
            # Verifica se há pelo menos 3 bacias distintas na bola de raio wr
            seen_mask = 0
            for dj in -wr:wr, di in -wr:wr
                seen_mask |= (1 << (basin[i+di, j+dj] - 1))
            end
            if count_ones(seen_mask) >= 3
                wada_hits += 1
            end
        end
    end
    W_daza = wada_hits / max(boundary_pts, 1)
    return W_daza, alpha, dB
end

# ==============================================================================
# BLOCO 1: SNAPSHOT BASINS (t1, t2, t3) E LIMIAR r_crit
# ==============================================================================
function run_block1(; N=1000, dt=0.025)
    println("\n[BLOCO 1] Snapshot Basins (1000x1000) & Rate-Induced Tipping...")
    r_grid = CuArray(collect(range(3.5, 28.0, length=N)))
    z_grid = CuArray(collect(range(-11.0, 11.0, length=N)))
    threads = (16, 16)
    blocks  = (cld(N, 16), cld(N, 16))
    p = default_params(eps_rr=1.0)

    # Três snapshots ao longo do inspiral: t1=120, t2=240, t3=360 t_g
    t_snaps = [120.0, 240.0, 360.0]
    metrics_rows = []
    for (idx, Tmax) in enumerate(t_snaps)
        d_basin = CUDA.zeros(Int32, N, N)
        nsteps = Int32(round(Tmax / dt))
        @cuda threads=threads blocks=blocks kernel_basin!(d_basin, r_grid, z_grid, p, nsteps, dt)
        CUDA.synchronize()
        h_basin = Array(d_basin)
        write(joinpath(OUTDIR, "fig1_snapshot_t$(idx).bin"), h_basin)
        W, alpha, dB = compute_fractal_metrics(h_basin; wr=3)
        @printf("  Snapshot t%d = %.1f: W = %.4f, alpha = %.4f, d_B = %.4f\n", idx, Tmax, W, alpha, dB)
        push!(metrics_rows, [Tmax W alpha dB])
    end
    writedlm(joinpath(OUTDIR, "fig1_snapshot_metrics.csv"), vcat(metrics_rows...), ',')

    # Varredura de taxa |da/dt| via eps_rr ∈ [0.0, 2.0] em grade 400x400 para achar r_crit
    println("  Varrendo taxa |da/dt| para identificação de r_crit...")
    N_sw = 400
    r_sw = CuArray(collect(range(3.5, 28.0, length=N_sw)))
    z_sw = CuArray(collect(range(-11.0, 11.0, length=N_sw)))
    blk_sw = (cld(N_sw, 16), cld(N_sw, 16))
    nsteps_sw = Int32(round(360.0 / dt))

    # Baseline quase-estático (eps_rr = 0.0)
    d_base = CUDA.zeros(Int32, N_sw, N_sw)
    @cuda threads=threads blocks=blk_sw kernel_basin!(d_base, r_sw, z_sw, default_params(eps_rr=0.0), nsteps_sw, dt)
    CUDA.synchronize()
    h_base = Array(d_base)

    eps_vals = collect(range(0.0, 2.0, length=21))
    tip_rows = []
    for er in eps_vals
        p_er = default_params(eps_rr=er)
        dadt0, _, _ = binary_derivatives(p_er.a0, p_er.e0, p_er)
        d_cur = CUDA.zeros(Int32, N_sw, N_sw)
        @cuda threads=threads blocks=blk_sw kernel_basin!(d_cur, r_sw, z_sw, p_er, nsteps_sw, dt)
        CUDA.synchronize()
        h_cur = Array(d_cur)
        delta_tip = mean(h_cur .!= h_base)
        push!(tip_rows, [er abs(dadt0) delta_tip])
    end
    writedlm(joinpath(OUTDIR, "fig1_rtipping_sweep.csv"), vcat(tip_rows...), ',')
    println("  [OK] Bloco 1 concluído.")
end

# ==============================================================================
# BLOCO 2: MAPAS DE QFI (M_c, χ) E LYAPUNOV LOCAL (1000x1000)
# ==============================================================================
function run_block2(; N=1000, dt=0.025, de=1e-4)
    println("\n[BLOCO 2] Mapas de QFI(M_c), QFI(χ) e λ_loc (1000x1000)...")
    r_grid = CuArray(collect(range(3.5, 28.0, length=N)))
    z_grid = CuArray(collect(range(-11.0, 11.0, length=N)))
    threads = (16, 16)
    blocks  = (cld(N, 16), cld(N, 16))
    p = default_params(eps_rr=1.0)
    nsteps = Int32(round(360.0 / dt))

    d_qfi_mc  = CUDA.zeros(Float64, N, N)
    d_qfi_chi = CUDA.zeros(Float64, N, N)
    d_lyap    = CUDA.zeros(Float64, N, N)

    @cuda threads=threads blocks=blocks kernel_qfi_lyapunov!(
        d_qfi_mc, d_qfi_chi, d_lyap, r_grid, z_grid, p, nsteps, dt, de
    )
    CUDA.synchronize()

    write(joinpath(OUTDIR, "fig2_qfi_mc.bin"), Array(d_qfi_mc))
    write(joinpath(OUTDIR, "fig2_qfi_chi.bin"), Array(d_qfi_chi))
    write(joinpath(OUTDIR, "fig2_lyap_loc.bin"), Array(d_lyap))
    println("  [OK] Bloco 2 concluído.")
end

# ==============================================================================
# BLOCO 3: CAOS VS. DECOERÊNCIA — VARREDURA 2D (γ, τ_dec)
# ==============================================================================
function run_block3(; dt=0.025, de=1e-4)
    println("\n[BLOCO 3] Varredura 2D Caos vs. Decoerência (γ vs τ_dec)...")
    # Compara 64 órbitas na crista caótica (r0 ∈ [5.5, 9.5], z0 ≈ 2.2) vs 64 regulares (r0 ∈ [18, 25])
    N_orb = 64
    r_chaos = CuArray(collect(range(5.5, 9.5, length=N_orb)))
    z_chaos = CuArray(fill(2.2, N_orb))
    r_reg   = CuArray(collect(range(18.0, 25.0, length=N_orb)))
    z_reg   = CuArray(fill(0.5, N_orb))

    gamma_vals = 10.0 .^ range(-4.0, -0.5, length=25)
    T_vals     = collect(range(60.0, 360.0, length=20)) # Proxy para janela temporal / τ_dec

    gain_matrix = zeros(Float64, length(gamma_vals), length(T_vals))
    threads = (16, 16)
    blocks  = (cld(N_orb, 16), cld(N_orb, 16))

    for (ig, g) in enumerate(gamma_vals), (it, Tmax) in enumerate(T_vals)
        p = default_params(g_phi=g, g_rel=0.25*g, eps_rr=1.0)
        nsteps = Int32(round(Tmax / dt))

        d_qc = CUDA.zeros(Float64, N_orb, N_orb)
        d_qr = CUDA.zeros(Float64, N_orb, N_orb)
        d_tmp1 = CUDA.zeros(Float64, N_orb, N_orb)
        d_tmp2 = CUDA.zeros(Float64, N_orb, N_orb)

        @cuda threads=threads blocks=blocks kernel_qfi_lyapunov!(d_qc, d_tmp1, d_tmp2, r_chaos, z_chaos, p, nsteps, dt, de)
        @cuda threads=threads blocks=blocks kernel_qfi_lyapunov!(d_qr, d_tmp1, d_tmp2, r_reg, z_reg, p, nsteps, dt, de)
        CUDA.synchronize()

        mean_c = mean(Array(d_qc))
        mean_r = max(mean(Array(d_qr)), 1e-12)
        gain_matrix[ig, it] = mean_c / mean_r
    end

    writedlm(joinpath(OUTDIR, "fig3_gamma_axes.csv"), gamma_vals, ',')
    writedlm(joinpath(OUTDIR, "fig3_T_axes.csv"), T_vals, ',')
    writedlm(joinpath(OUTDIR, "fig3_gain_ratio.csv"), gain_matrix, ',')
    println("  [OK] Bloco 3 concluído.")
end

# ==============================================================================
# BLOCO 4: PONTE OBSERVACIONAL — LISA, TAIJI, TIANQIN E REDE COMBINADA
# ==============================================================================
# Curvas nominais S_n(f) [Hz^-1] baseadas em Robson+2019 (LISA), Ruan+2020 (Taiji), Luo+2016 (TianQin)
function Sn_LISA(f::Float64)
    L = 2.5e9 # m
    fstar = 19.09e-3
    Poms = (1.5e-11)^2 * (1.0 + (2e-3/f)^4)
    Pacc = (3e-15)^2 * (1.0 + (0.4e-3/f)^2) * (1.0 + (f/8e-3)^4)
    return (10.0 / (3.0 * L^2)) * (Poms + 2.0*(1.0 + cos(f/fstar)^2)*Pacc / (2π*f)^4) * (1.0 + 0.6*(f/fstar)^2)
end

function Sn_Taiji(f::Float64)
    L = 3.0e9 # m
    fstar = 15.90e-3
    Poms = (8.0e-12)^2 * (1.0 + (2e-3/f)^4)
    Pacc = (3e-15)^2 * (1.0 + (0.4e-3/f)^2) * (1.0 + (f/8e-3)^4)
    return (10.0 / (3.0 * L^2)) * (Poms + 2.0*(1.0 + cos(f/fstar)^2)*Pacc / (2π*f)^4) * (1.0 + 0.6*(f/fstar)^2)
end

function Sn_TianQin(f::Float64)
    L = sqrt(3.0) * 1.0e8 # m
    fstar = 0.275
    Sx = (1.0e-12)^2
    Sa = (1.0e-15)^2 * (1.0 + 0.1e-3/f)
    return (10.0 / (3.0 * L^2)) * (Sx + 4.0*Sa / ((2π*f)^4) * (1.0 + 1e-4/f)) * (1.0 + 0.6*(f/fstar)^2)
end

# Forma de onda inspiralling TaylorF2 (2PN + spin efetivo χ + excentricidade e0)
function waveform_h(f::Float64, Mc_sol::Float64, chi::Float64, e0::Float64; DL_Gpc=1.0)
    G_c3 = 4.925490947e-6 # GM_sun / c^3 [s]
    Mc = Mc_sol * G_c3
    # Amplitude simplificada (fator de distância normalizado para SNR típico de SMBHB)
    A = 1.0e-20 * (Mc_sol / 1e6)^(5/6) / DL_Gpc
    v = (π * Mc * f)^(1/3)
    # Fase 2PN + termo spin-órbita (1.5PN) + correção excêntrica líder (-2355/1462 e0^2 (f0/f)^(19/9))
    f0 = 1e-4
    beta_spin = (113.0/12.0) * chi
    Psi = (3.0 / (128.0 * v^5)) * (1.0 + (20.0/9.0)*(743.0/336.0)*v^2 - (16π - 4.0*beta_spin)*v^3) -
          (2355.0/1462.0) * (e0^2) * (f0 / f)^(19/9) * (3.0 / (128.0 * v^5))
    return A * (f^(-7/6)) * exp(im * Psi)
end

function compute_fisher_matrix(Sn_func, Mc_sol, chi, e0; fmin=1e-4, fmax=1e-1, Nf=4000)
    freqs = 10.0 .^ range(log10(fmin), log10(fmax), length=Nf)
    θ = [Mc_sol, chi, e0]
    dθ = [Mc_sol*1e-6, 1e-5, 1e-5]
    F = zeros(Float64, 3, 3)

    for k in 1:(Nf-1)
        f = 0.5 * (freqs[k] + freqs[k+1])
        df = freqs[k+1] - freqs[k]
        Sn = Sn_func(f)
        dh = zeros(ComplexF64, 3)
        for i in 1:3
            θp = copy(θ); θp[i] += 0.5*dθ[i]
            θm = copy(θ); θm[i] -= 0.5*dθ[i]
            dh[i] = (waveform_h(f, θp[1], θp[2], θp[3]) - waveform_h(f, θm[1], θm[2], θm[3])) / dθ[i]
        end
        for i in 1:3, j in 1:3
            F[i, j] += 4.0 * real(conj(dh[i]) * dh[j]) / Sn * df
        end
    end
    return F
end

function run_block4()
    println("\n[BLOCO 4] Análise Observacional: LISA, Taiji, TianQin e Rede Conjunta...")
    freqs = 10.0 .^ range(-4.0, -1.0, length=500)
    sn_table = hcat(freqs, sqrt.(Sn_LISA.(freqs)), sqrt.(Sn_Taiji.(freqs)), sqrt.(Sn_TianQin.(freqs)))
    writedlm(joinpath(OUTDIR, "fig4_noise_asd.csv"), sn_table, ',')

    # Sistema alvo: SMBHB M_c = 1e6 M_sun, χ = 0.65, e0 = 0.12
    Mc_sol = 1.0e6; chi = 0.65; e0 = 0.12
    F_lisa    = compute_fisher_matrix(Sn_LISA, Mc_sol, chi, e0)
    F_taiji   = compute_fisher_matrix(Sn_Taiji, Mc_sol, chi, e0)
    F_tianqin = compute_fisher_matrix(Sn_TianQin, Mc_sol, chi, e0)
    F_net     = F_lisa + F_taiji + F_tianqin # Rede combinada (soma das matrizes de Fisher)

    # Salva matrizes de covariância Σ = F^-1
    for (name, Fmat) in [("LISA", F_lisa), ("Taiji", F_taiji), ("TianQin", F_tianqin), ("Network", F_net)]
        Σ = inv(Fmat)
        writedlm(joinpath(OUTDIR, "fig4_cov_$(name).csv"), Σ, ',')
        @printf("  %-8s -> ΔM_c/M_c = %.3e, Δχ = %.3e, Δe0 = %.3e\n",
                name, sqrt(Σ[1,1])/Mc_sol, sqrt(Σ[2,2]), sqrt(Σ[3,3]))
    end
    println("  [OK] Bloco 4 concluído.")
end

# ==============================================================================
# BLOCO 5: AUDITORIA DE CONVERGÊNCIA (RK4 Δt, QFI δε, WADA w_r)
# ==============================================================================
function run_block5()
    println("\n[BLOCO 5] Auditoria de Convergência Numérica (SCPMA)...")
    p = default_params(eps_rr=1.0)
    N_aud = 256
    r_grid = CuArray(collect(range(3.5, 28.0, length=N_aud)))
    z_grid = CuArray(collect(range(-11.0, 11.0, length=N_aud)))
    threads = (16, 16); blocks = (cld(N_aud, 16), cld(N_aud, 16))

    # 1) Teste de passo RK4 Δt
    dts = [0.025, 0.0125, 0.00625]
    dt_rows = []
    basins_dt = Matrix{Int32}[]
    for dt in dts
        d_b = CUDA.zeros(Int32, N_aud, N_aud)
        @cuda threads=threads blocks=blocks kernel_basin!(d_b, r_grid, z_grid, p, Int32(round(360.0/dt)), dt)
        CUDA.synchronize()
        hb = Array(d_b)
        push!(basins_dt, hb)
        W, alpha, dB = compute_fractal_metrics(hb; wr=3)
        push!(dt_rows, [dt W alpha dB])
    end
    writedlm(joinpath(OUTDIR, "audit_rk4_dt.csv"), vcat(dt_rows...), ',')

    # 2) Teste de estabilidade da derivada finita QFI δε ∈ [1e-5, 1e-3]
    des = [1e-5, 1e-4, 1e-3]
    de_rows = []
    for de in des
        d_q = CUDA.zeros(Float64, N_aud, N_aud)
        d_t1 = CUDA.zeros(Float64, N_aud, N_aud)
        d_t2 = CUDA.zeros(Float64, N_aud, N_aud)
        @cuda threads=threads blocks=blocks kernel_qfi_lyapunov!(d_q, d_t1, d_t2, r_grid, z_grid, p, Int32(round(360.0/0.025)), 0.025, de)
        CUDA.synchronize()
        hq = Array(d_q)
        push!(de_rows, [de mean(log10.(1.0 .+ hq)) maximum(log10.(1.0 .+ hq))])
    end
    writedlm(joinpath(OUTDIR, "audit_qfi_de.csv"), vcat(de_rows...), ',')

    # 3) Sensibilidade do raio de Wada w_r
    wr_rows = []
    for wr in [2, 3, 4]
        W, alpha, dB = compute_fractal_metrics(basins_dt[1]; wr=wr)
        push!(wr_rows, [wr W alpha dB])
    end
    writedlm(joinpath(OUTDIR, "audit_wada_wr.csv"), vcat(wr_rows...), ',')
    println("  [OK] Bloco 5 concluído.")
end

# ==============================================================================
# EXECUÇÃO PRINCIPAL
# ==============================================================================
function main()
    println("=== Iniciando Suíte SCPMA em GPU: ", CUDA.name(CUDA.device()), " ===")
    run_block1()
    run_block2()
    run_block3()
    run_block4()
    run_block5()
    println("\n=== TODOS OS 5 BLOCOS CONCLUÍDOS! Arquivos salvos em ./$OUTDIR ===")
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end

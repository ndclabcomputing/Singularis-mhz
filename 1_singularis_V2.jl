#!/usr/bin/env julia
# ==============================================================================
# SINGULARIS v3.0 — Audited & Corrected SCPMA Simulation Suite (Julia/CUDA)
#
# Audit Fixes Applied:
#   1. [CRITICAL] Removed unphysical binary 2.5PN radiation-reaction damping
#      (a_2.5PN proportional to eta) from the test-particle EOM. 2.5PN GW
#      dissipation now acts EXCLUSIVELY on the binary orbital elements a(t), e(t).
#   2. [MAJOR] Regularized infrared frequency floor Omega_min = 1e-4 in the
#      GKSL thermal bath occupancy n_th to prevent divergence at magnetic nulls.
#   3. Preserved full EIH 1PN, Lense-Thirring, ADAF + minidisk dipoles (B_dip,i),
#      true inspiral snapshot epochs, extended gamma_phi sweep, and convergence audit.
# ==============================================================================

using CUDA
using LinearAlgebra
using Statistics
using DelimitedFiles
using Printf

const OUTDIR = "results_scpma_v3"
mkpath(OUTDIR)

struct SimParams
    qm::Float64
    m1::Float64
    m2::Float64
    eta::Float64
    chi1::Float64
    chi2::Float64
    a0::Float64
    e0::Float64
    a_merger::Float64
    r_cap1::Float64
    r_cap2::Float64
    r_esc::Float64
    r_ref::Float64
    h_asp::Float64
    s_exp::Float64
    p_exp::Float64
    n0::Float64
    T0::Float64
    Bpol::Float64
    Btor::Float64
    qtilde::Float64
    gfac::Float64
    nu0::Float64
    g_phi::Float64
    g_rel::Float64
    eps_rr::Float64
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

function evolve_binary_to_time(T_target::Float64, p::SimParams; dt=0.05)
    a = p.a0; e = p.e0; phi = 0.0
    nsteps = Int(round(T_target / dt))
    for _ in 1:nsteps
        k1a, k1e, k1p = binary_derivatives(a, e, p)
        a2 = max(a + 0.5*dt*k1a, p.a_merger); e2 = max(e + 0.5*dt*k1e, 0.0)
        k2a, k2e, k2p = binary_derivatives(a2, e2, p)
        a3 = max(a + 0.5*dt*k2a, p.a_merger); e3 = max(e + 0.5*dt*k2e, 0.0)
        k3a, k3e, k3p = binary_derivatives(a3, e3, p)
        a4 = max(a + dt*k3a, p.a_merger); e4 = max(e + dt*k3e, 0.0)
        k4a, k4e, k4p = binary_derivatives(a4, e4, p)

        a = max(a + (dt/6.0)*(k1a + 2.0*k2a + 2.0*k3a + k4a), p.a_merger)
        e = max(e + (dt/6.0)*(k1e + 2.0*k2e + 2.0*k3e + k4e), 0.0)
        phi += (dt/6.0)*(k1p + 2.0*k2p + 2.0*k3p + k4p)
    end
    return a, e, phi
end

@inline function eval_fields_and_rhs(
    rx::Float64, ry::Float64, rz::Float64,
    vx::Float64, vy::Float64, vz::Float64,
    Px::Float64, Py::Float64, Pz::Float64,
    a::Float64, e::Float64, phi::Float64, p::SimParams
)
    r_orb = a * (1.0 - e * e) / (1.0 + e * cos(phi))
    cphi = cos(phi); sphi = sin(phi)
    x1 = -p.m2 * r_orb * cphi; y1 = -p.m2 * r_orb * sphi
    x2 =  p.m1 * r_orb * cphi; y2 =  p.m1 * r_orb * sphi

    _, _, omega_b = binary_derivatives(a, e, p)
    vx1 =  p.m2 * r_orb * omega_b * sphi; vy1 = -p.m2 * r_orb * omega_b * cphi
    vx2 = -p.m1 * r_orb * omega_b * sphi; vy2 =  p.m1 * r_orb * omega_b * cphi

    r12 = max(r_orb, 1e-6)
    inv_r12_3 = 1.0 / (r12 * r12 * r12)
    a1x = -p.m2 * (x1 - x2) * inv_r12_3; a1y = -p.m2 * (y1 - y2) * inv_r12_3
    a2x = -p.m1 * (x2 - x1) * inv_r12_3; a2y = -p.m1 * (y2 - y1) * inv_r12_3

    dx1 = rx - x1; dy1 = ry - y1; dz1 = rz
    dx2 = rx - x2; dy2 = ry - y2; dz2 = rz
    d1 = sqrt(dx1*dx1 + dy1*dy1 + dz1*dz1 + 1e-12)
    d2 = sqrt(dx2*dx2 + dy2*dy2 + dz2*dz2 + 1e-12)
    r  = sqrt(rx*rx + ry*ry + rz*rz + 1e-12)

    Phi_eff = p.m1 / d1 + p.m2 / d2
    J1z = p.chi1 * p.m1 * p.m1
    J2z = p.chi2 * p.m2 * p.m2

    hx = 2.0 * (-J1z * dy1 / (d1*d1*d1) - J2z * dy2 / (d2*d2*d2))
    hy = 2.0 * ( J1z * dx1 / (d1*d1*d1) + J2z * dx2 / (d2*d2*d2))

    v2 = vx*vx + vy*vy + vz*vz
    hdotv = hx*vx + hy*vy

    lapse2 = max(1.0 - 2.0*Phi_eff - v2 + 2.0*hdotv, 1e-6)
    dtaudt = sqrt(lapse2)
    gammaA = 1.0 / sqrt(max(1.0 - v2, 1e-6))

    # Full EIH 1PN test-particle acceleration
    v1sq = vx1*vx1 + vy1*vy1
    v2sq = vx2*vx2 + vy2*vy2
    vdv1 = vx*vx1 + vy*vy1
    vdv2 = vx*vx2 + vy*vy2
    d1_dot_v1 = (dx1*vx1 + dy1*vy1) / d1
    d2_dot_v2 = (dx2*vx2 + dy2*vy2) / d2
    d1_dot_a1 = dx1*a1x + dy1*a1y
    d2_dot_a2 = dx2*a2x + dy2*a2y

    c1 = 1.0 - 4.0*Phi_eff - p.m2/r12 + v2 + 2.0*v1sq - 4.0*vdv1 - 1.5*d1_dot_v1^2 + 0.5*d1_dot_a1
    c2 = 1.0 - 4.0*Phi_eff - p.m1/r12 + v2 + 2.0*v2sq - 4.0*vdv2 - 1.5*d2_dot_v2^2 + 0.5*d2_dot_a2

    d1_dot_v = dx1*(4.0*vx - 3.0*vx1) + dy1*(4.0*vy - 3.0*vy1) + dz1*(4.0*vz)
    d2_dot_v = dx2*(4.0*vx - 3.0*vx2) + dy2*(4.0*vy - 3.0*vy2) + dz2*(4.0*vz)

    ax = -(p.m1/(d1^3))*dx1*c1 - (p.m2/(d2^3))*dx2*c2 +
          (p.m1/(d1^3))*d1_dot_v*(vx - vx1) + (p.m2/(d2^3))*d2_dot_v*(vx - vx2) +
          3.5*((p.m1/d1)*a1x + (p.m2/d2)*a2x)
    ay = -(p.m1/(d1^3))*dy1*c1 - (p.m2/(d2^3))*dy2*c2 +
          (p.m1/(d1^3))*d1_dot_v*(vy - vy1) + (p.m2/(d2^3))*d2_dot_v*(vy - vy2) +
          3.5*((p.m1/d1)*a1y + (p.m2/d2)*a2y)
    az = -(p.m1/(d1^3))*dz1*c1 - (p.m2/(d2^3))*dz2*c2 +
          (p.m1/(d1^3))*d1_dot_v*vz + (p.m2/(d2^3))*d2_dot_v*vz

    # Gravitomagnetic Lense-Thirring acceleration
    f1 = 3.0 * (J1z * dz1) / (d1*d1)
    f2 = 3.0 * (J2z * dz2) / (d2*d2)
    ax += (2.0/(d1^3))*(f1*(dy1*vz - dz1*vy) + vy*J1z) + (2.0/(d2^3))*(f2*(dy2*vz - dz2*vy) + vy*J2z)
    ay += (2.0/(d1^3))*(f1*(dz1*vx - dx1*vz) - vx*J1z) + (2.0/(d2^3))*(f2*(dz2*vx - dx2*vz) - vx*J2z)
    az += (2.0/(d1^3))*(f1*(dx1*vy - dy1*vx))          + (2.0/(d2^3))*(f2*(dx2*vy - dy2*vx))

    # [AUDIT FIX] Unphysical test-particle a_2.5PN removed.
    # 2.5PN GW radiation reaction acts strictly on binary a(t), e(t).

    # Phenomenological ADAF plasma density & temperature + tidal cavity r_cav(t) = 2 a(t)
    fcav = 1.0 / (1.0 + exp(-(r - 2.0*a) / (0.35*a)))
    Hr = p.h_asp * r
    z_gauss = exp(-rz*rz / (2.0 * Hr * Hr))
    ne_disk = fcav * ((p.r_ref / r)^p.s_exp) * z_gauss
    ne_mini = 0.35*p.m1*exp(-d1*d1/(0.405*a*a) - rz*rz/(0.125*d1*d1 + 1e-8)) +
              0.35*p.m2*exp(-d2*d2/(0.405*a*a) - rz*rz/(0.125*d2*d2 + 1e-8))
    ne = p.n0 * (ne_disk + ne_mini)
    Tpl = p.T0 * ((p.r_ref / r)^p.p_exp) * (1.0 + 0.4*(1.0 - fcav))

    # Normalized divergence-free magnetic field (poloidal + toroidal + minidisk dipoles)
    rr3 = (p.r_ref / r)^3
    Bx = p.Bpol * rr3 * (3.0*rx*rz/(r*r))
    By = p.Bpol * rr3 * (3.0*ry*rz/(r*r))
    Bz = p.Bpol * rr3 * (3.0*rz*rz/(r*r) - 1.0)

    r_cyl = sqrt(rx*rx + ry*ry + 1e-12)
    Btor_mag = p.Btor * fcav * ((p.r_ref / r)^2) * z_gauss
    Bx += -Btor_mag * (ry / r_cyl)
    By +=  Btor_mag * (rx / r_cyl)

    d1b = max(d1, 0.8)
    d2b = max(d2, 0.8)
    pref_dip1 = 0.45 * p.Bpol * p.m1 * ((p.r_ref / d1b)^3)
    pref_dip2 = 0.45 * p.Bpol * p.m2 * ((p.r_ref / d2b)^3)
    Bx += pref_dip1 * (3.0*dx1*dz1/(d1b*d1b)) + pref_dip2 * (3.0*dx2*dz2/(d2b*d2b))
    By += pref_dip1 * (3.0*dy1*dz1/(d1b*d1b)) + pref_dip2 * (3.0*dy2*dz2/(d2b*d2b))
    Bz += pref_dip1 * (3.0*dz1*dz1/(d1b*d1b) - 1.0) + pref_dip2 * (3.0*dz2*dz2/(d2b*d2b) - 1.0)

    # Ideal-MHD corotation electric field E = -v_pl x B & collisional drag
    vpl_mag = (r^(-0.5)) * z_gauss
    vplx = -vpl_mag * (ry / r_cyl)
    vply =  vpl_mag * (rx / r_cyl)

    Ex = -(vply*Bz)
    Ey =  (vplx*Bz)
    Ez = -(vplx*By - vply*Bx)
    Edotv = Ex*vx + Ey*vy + Ez*vz

    ax += (p.qtilde / gammaA) * (Ex + (vy*Bz - vz*By) - Edotv*vx) - (p.nu0 / gammaA)*ne*(vx - vplx)
    ay += (p.qtilde / gammaA) * (Ey + (vz*Bx - vx*Bz) - Edotv*vy) - (p.nu0 / gammaA)*ne*(vy - vply)
    az += (p.qtilde / gammaA) * (Ez + (vx*By - vy*Bx) - Edotv*vz) - (p.nu0 / gammaA)*ne*vz

    # Full proper-time spin precession Omega_tot^(tau) = Omega_BMT + Omega_geo + Omega_LT
    g_half = 0.5 * p.gfac
    vdotB = vx*Bx + vy*By + vz*Bz
    vxEx = vy*Ez - vz*Ey
    vxEy = vz*Ex - vx*Ez
    vxEz = vx*Ey - vy*Ex

    c_B  = gammaA * (g_half - 1.0 + 1.0/gammaA)
    c_vB = (g_half - 1.0) * (gammaA*gammaA) / (gammaA + 1.0)
    c_vE = gammaA * (g_half - gammaA / (gammaA + 1.0))

    Ox = -p.qtilde * (c_B*Bx - c_vB*vdotB*vx - c_vE*vxEx) +
          1.5*(p.m1/(d1^3))*(dy1*vz - dz1*vy) + 1.5*(p.m2/(d2^3))*(dy2*vz - dz2*vy) +
          (1.0/(d1^3))*(3.0*J1z*dz1*dx1/(d1*d1)) + (1.0/(d2^3))*(3.0*J2z*dz2*dx2/(d2*d2))
    Oy = -p.qtilde * (c_B*By - c_vB*vdotB*vy - c_vE*vxEy) +
          1.5*(p.m1/(d1^3))*(dz1*vx - dx1*vz) + 1.5*(p.m2/(d2^3))*(dz2*vx - dx2*vz) +
          (1.0/(d1^3))*(3.0*J1z*dz1*dy1/(d1*d1)) + (1.0/(d2^3))*(3.0*J2z*dz2*dy2/(d2*d2))
    Oz = -p.qtilde * (c_B*Bz - c_vB*vdotB*vz - c_vE*vxEz) +
          1.5*(p.m1/(d1^3))*(dx1*vy - dy1*vx) + 1.5*(p.m2/(d2^3))*(dx2*vy - dy2*vx) +
          (1.0/(d1^3))*(3.0*J1z*dz1*dz1/(d1*d1) - J1z) + (1.0/(d2^3))*(3.0*J2z*dz2*dz2/(d2*d2) - J2z)

    # Proper-time GKSL dynamics with IR-regularized thermal bath (Omega_min = 1e-4)
    Omag = sqrt(Ox*Ox + Oy*Oy + Oz*Oz + 1e-16)
    nx = Ox / Omag; ny = Oy / Omag; nz = Oz / Omag
    Oreg = max(Omag, 1e-4)

    x_th = min(Oreg / max(Tpl, 1e-6), 50.0)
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

@inline function rk4_step(
    rx, ry, rz, vx, vy, vz, Px, Py, Pz, a, e, phi, dt, p::SimParams
)
    k1_rx, k1_ry, k1_rz, k1_vx, k1_vy, k1_vz, k1_Px, k1_Py, k1_Pz, _, _, _ =
        eval_fields_and_rhs(rx, ry, rz, vx, vy, vz, Px, Py, Pz, a, e, phi, p)
    k1_a, k1_e, k1_phi = binary_derivatives(a, e, p)

    hdt = 0.5 * dt
    a2 = max(a + hdt*k1_a, p.a_merger); e2 = max(e + hdt*k1_e, 0.0)
    k2_rx, k2_ry, k2_rz, k2_vx, k2_vy, k2_vz, k2_Px, k2_Py, k2_Pz, _, _, _ =
        eval_fields_and_rhs(
            rx+hdt*k1_rx, ry+hdt*k1_ry, rz+hdt*k1_rz,
            vx+hdt*k1_vx, vy+hdt*k1_vy, vz+hdt*k1_vz,
            Px+hdt*k1_Px, Py+hdt*k1_Py, Pz+hdt*k1_Pz,
            a2, e2, phi+hdt*k1_phi, p)
    k2_a, k2_e, k2_phi = binary_derivatives(a2, e2, p)

    a3 = max(a + hdt*k2_a, p.a_merger); e3 = max(e + hdt*k2_e, 0.0)
    k3_rx, k3_ry, k3_rz, k3_vx, k3_vy, k3_vz, k3_Px, k3_Py, k3_Pz, _, _, _ =
        eval_fields_and_rhs(
            rx+hdt*k2_rx, ry+hdt*k2_ry, rz+hdt*k2_rz,
            vx+hdt*k2_vx, vy+hdt*k2_vy, vz+hdt*k2_vz,
            Px+hdt*k2_Px, Py+hdt*k2_Py, Pz+hdt*k2_Pz,
            a3, e3, phi+hdt*k2_phi, p)
    k3_a, k3_e, k3_phi = binary_derivatives(a3, e3, p)

    a4 = max(a + dt*k3_a, p.a_merger); e4 = max(e + dt*k3_e, 0.0)
    k4_rx, k4_ry, k4_rz, k4_vx, k4_vy, k4_vz, k4_Px, k4_Py, k4_Pz, d1, d2, r =
        eval_fields_and_rhs(
            rx+dt*k3_rx, ry+dt*k3_ry, rz+dt*k3_rz,
            vx+dt*k3_vx, vy+dt*k3_vy, vz+dt*k3_vz,
            Px+dt*k3_Px, Py+dt*k3_Py, Pz+dt*k3_Pz,
            a4, e4, phi+dt*k3_phi, p)
    k4_a, k4_e, k4_phi = binary_derivatives(a4, e4, p)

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

@inline function integrate_trajectory(r0::Float64, z0::Float64, p::SimParams,
                                      nsteps::Int32, dt::Float64)
    rx = r0; ry = 0.0; rz = z0
    rsph = sqrt(r0*r0 + z0*z0)
    vx = 0.0
    vy = 0.93 / sqrt(max(rsph, 4.0))
    vz = 0.07 * z0 / max(rsph, 1.0)
    Px = 1.0; Py = 0.0; Pz = 0.0
    a = p.a0; e = p.e0; phi = 0.0

    outcome = Int32(3)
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

@inline function qfi_bures(Ppx, Ppy, Ppz, Pmx, Pmy, Pmz, de::Float64)
    np2 = min(Ppx*Ppx + Ppy*Ppy + Ppz*Ppz, 1.0)
    nm2 = min(Pmx*Pmx + Pmy*Pmy + Pmz*Pmz, 1.0)
    dotP = Ppx*Pmx + Ppy*Pmy + Ppz*Pmz
    F = 0.5 * (1.0 + dotP + sqrt(max(1.0 - np2, 0.0) * max(1.0 - nm2, 0.0)))
    F = min(max(F, 0.0), 1.0)
    return 4.0 * (1.0 - sqrt(F)) / (de * de)
end

function kernel_basin!(out_basin, r_grid, z_grid, p::SimParams, nsteps::Int32, dt::Float64)
    ix = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    iz = (blockIdx().y - 1) * blockDim().y + threadIdx().y
    if ix <= length(r_grid) && iz <= length(z_grid)
        outcome, _, _, _, _, _, _ = integrate_trajectory(r_grid[ix], z_grid[iz], p, nsteps, dt)
        out_basin[ix, iz] = outcome
    end
    return nothing
end

function kernel_qfi_lyapunov!(
    out_qfi_mc, out_qfi_chi, out_lyap,
    r_grid, z_grid, p::SimParams, nsteps::Int32, dt::Float64, de::Float64
)
    ix = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    iz = (blockIdx().y - 1) * blockDim().y + threadIdx().y
    if ix <= length(r_grid) && iz <= length(z_grid)
        r0 = r_grid[ix]; z0 = z_grid[iz]
        T_tot = Float64(nsteps) * dt

        qmp = p.qm + 0.5*de; qmm = p.qm - 0.5*de
        p_mc_p = SimParams(qmp, 1.0/(1.0+qmp), qmp/(1.0+qmp), qmp/(1.0+qmp)^2,
                           p.chi1, p.chi2, p.a0, p.e0, p.a_merger,
                           p.r_cap1, p.r_cap2, p.r_esc, p.r_ref, p.h_asp, p.s_exp, p.p_exp, p.n0, p.T0,
                           p.Bpol, p.Btor, p.qtilde, p.gfac, p.nu0, p.g_phi, p.g_rel, p.eps_rr)
        p_mc_m = SimParams(qmm, 1.0/(1.0+qmm), qmm/(1.0+qmm), qmm/(1.0+qmm)^2,
                           p.chi1, p.chi2, p.a0, p.e0, p.a_merger,
                           p.r_cap1, p.r_cap2, p.r_esc, p.r_ref, p.h_asp, p.s_exp, p.p_exp, p.n0, p.T0,
                           p.Bpol, p.Btor, p.qtilde, p.gfac, p.nu0, p.g_phi, p.g_rel, p.eps_rr)

        _, Ppx, Ppy, Ppz, _, _, _ = integrate_trajectory(r0, z0, p_mc_p, nsteps, dt)
        _, Pmx, Pmy, Pmz, _, _, _ = integrate_trajectory(r0, z0, p_mc_m, nsteps, dt)
        out_qfi_mc[ix, iz] = qfi_bures(Ppx, Ppy, Ppz, Pmx, Pmy, Pmz, de)

        p_ch_p = SimParams(p.qm, p.m1, p.m2, p.eta, p.chi1+0.5*de, p.chi2+0.5*de, p.a0, p.e0, p.a_merger,
                           p.r_cap1, p.r_cap2, p.r_esc, p.r_ref, p.h_asp, p.s_exp, p.p_exp, p.n0, p.T0,
                           p.Bpol, p.Btor, p.qtilde, p.gfac, p.nu0, p.g_phi, p.g_rel, p.eps_rr)
        p_ch_m = SimParams(p.qm, p.m1, p.m2, p.eta, p.chi1-0.5*de, p.chi2-0.5*de, p.a0, p.e0, p.a_merger,
                           p.r_cap1, p.r_cap2, p.r_esc, p.r_ref, p.h_asp, p.s_exp, p.p_exp, p.n0, p.T0,
                           p.Bpol, p.Btor, p.qtilde, p.gfac, p.nu0, p.g_phi, p.g_rel, p.eps_rr)

        _, Ppx2, Ppy2, Ppz2, _, _, _ = integrate_trajectory(r0, z0, p_ch_p, nsteps, dt)
        _, Pmx2, Pmy2, Pmz2, _, _, _ = integrate_trajectory(r0, z0, p_ch_m, nsteps, dt)
        out_qfi_chi[ix, iz] = qfi_bures(Ppx2, Ppy2, Ppz2, Pmx2, Pmy2, Pmz2, de)

        d0 = 1e-6
        _, _, _, _, rx1, ry1, rz1 = integrate_trajectory(r0, z0, p, nsteps, dt)
        _, _, _, _, rx2, ry2, rz2 = integrate_trajectory(r0 + d0, z0, p, nsteps, dt)
        df = sqrt((rx2-rx1)^2 + (ry2-ry1)^2 + (rz2-rz1)^2 + 1e-18)
        out_lyap[ix, iz] = max(log(df / d0) / T_tot, 0.0)
    end
    return nothing
end

function compute_fractal_metrics(basin::Matrix{Int32}; wr::Int=3)
    Nx, Nz = size(basin)
    scales = [1, 2, 4, 8]
    f_eps = zeros(Float64, length(scales))
    for (idx, s) in enumerate(scales)
        uncertain = 0; total = 0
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

    if length(unique(basin)) < 3
        return 0.0, alpha, dB
    end
    wada_hits = 0; boundary_pts = 0
    for j in (1+wr):(Nz-wr), i in (1+wr):(Nx-wr)
        c = basin[i, j]
        if (basin[i-1,j]!=c || basin[i+1,j]!=c || basin[i,j-1]!=c || basin[i,j+1]!=c)
            boundary_pts += 1
            seen_mask = 0
            for dj in -wr:wr, di in -wr:wr
                seen_mask |= (1 << (basin[i+di, j+dj] - 1))
            end
            if count_ones(seen_mask) >= 3
                wada_hits += 1
            end
        end
    end
    return wada_hits / max(boundary_pts, 1), alpha, dB
end

function run_block1(; N=1000, dt=0.025, Tmax=360.0)
    println("\n[BLOCK 1] Finite-Time Snapshot Basins (1000x1000) & Rate-Induced Tipping...")
    r_grid = CuArray(collect(range(3.5, 28.0, length=N)))
    z_grid = CuArray(collect(range(-11.0, 11.0, length=N)))
    threads = (16, 16); blocks = (cld(N, 16), cld(N, 16))
    p_base = default_params(eps_rr=1.0)
    nsteps = Int32(round(Tmax / dt))

    t_epochs = [0.0, 1100.0, 1650.0]
    metrics_rows = []
    for (idx, t_ep) in enumerate(t_epochs)
        a_ep, e_ep, _ = evolve_binary_to_time(t_ep, p_base)
        p_snap = default_params(a0=a_ep, e0=e_ep, eps_rr=1.0)
        d_basin = CUDA.zeros(Int32, N, N)
        @cuda threads=threads blocks=blocks kernel_basin!(d_basin, r_grid, z_grid, p_snap, nsteps, dt)
        CUDA.synchronize()
        h_basin = Array(d_basin)
        write(joinpath(OUTDIR, "fig1_snapshot_t$(idx).bin"), h_basin)
        W, alpha, dB = compute_fractal_metrics(h_basin; wr=3)
        @printf("  Epoch %d (t=%.0f t_g, a=%.2f r_g, e=%.3f): W=%.4f, alpha=%.4f, d_B=%.4f\n",
                idx, t_ep, a_ep, e_ep, W, alpha, dB)
        push!(metrics_rows, [t_ep a_ep e_ep W alpha dB])
    end
    writedlm(joinpath(OUTDIR, "fig1_snapshot_metrics.csv"), vcat(metrics_rows...), ',')

    N_sw = 400
    r_sw = CuArray(collect(range(3.5, 28.0, length=N_sw)))
    z_sw = CuArray(collect(range(-11.0, 11.0, length=N_sw)))
    blk_sw = (cld(N_sw, 16), cld(N_sw, 16))

    d_base = CUDA.zeros(Int32, N_sw, N_sw)
    @cuda threads=threads blocks=blk_sw kernel_basin!(d_base, r_sw, z_sw, default_params(eps_rr=0.0), nsteps, dt)
    CUDA.synchronize()
    h_base = Array(d_base)

    eps_vals = sort(unique(vcat(0.0, 10.0 .^ range(-2.0, 1.0, length=25), 1.0)))
    tip_rows = []
    for er in eps_vals
        p_er = default_params(eps_rr=er)
        dadt0, _, _ = binary_derivatives(p_er.a0, p_er.e0, p_er)
        d_cur = CUDA.zeros(Int32, N_sw, N_sw)
        @cuda threads=threads blocks=blk_sw kernel_basin!(d_cur, r_sw, z_sw, p_er, nsteps, dt)
        CUDA.synchronize()
        push!(tip_rows, [er abs(dadt0) mean(Array(d_cur) .!= h_base)])
    end
    writedlm(joinpath(OUTDIR, "fig1_rtipping_sweep.csv"), vcat(tip_rows...), ',')
    println("  [OK] Block 1 complete.")
end

function run_block2(; N=1000, dt=0.025, de=1e-4, Tmax=360.0)
    println("\n[BLOCK 2] Computing QFI(M_c), QFI(chi), and lambda_loc (1000x1000)...")
    r_grid = CuArray(collect(range(3.5, 28.0, length=N)))
    z_grid = CuArray(collect(range(-11.0, 11.0, length=N)))
    threads = (16, 16); blocks = (cld(N, 16), cld(N, 16))
    p = default_params(eps_rr=1.0)
    nsteps = Int32(round(Tmax / dt))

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
    println("  [OK] Block 2 complete.")
end

function run_block3(; dt=0.025, de=1e-4)
    println("\n[BLOCK 3] Extended 2D Chaos vs. Decoherence Sweep...")
    N_orb = 64
    r_chaos = CuArray(collect(range(5.5, 9.5, length=N_orb)))
    z_chaos = CuArray(fill(2.2, N_orb))
    r_reg   = CuArray(collect(range(18.0, 25.0, length=N_orb)))
    z_reg   = CuArray(fill(0.5, N_orb))

    gamma_vals = 10.0 .^ range(-4.0, 1.5, length=32)
    T_vals     = collect(range(60.0, 360.0, length=20))

    gain_matrix = zeros(Float64, length(gamma_vals), length(T_vals))
    threads = (16, 16); blocks = (cld(N_orb, 16), cld(N_orb, 16))

    for (ig, g) in enumerate(gamma_vals), (it, Tmax) in enumerate(T_vals)
        p = default_params(g_phi=g, g_rel=0.25*g, eps_rr=1.0)
        nsteps = Int32(round(Tmax / dt))

        d_qc   = CUDA.zeros(Float64, N_orb, N_orb)
        d_qr   = CUDA.zeros(Float64, N_orb, N_orb)
        d_tmp1 = CUDA.zeros(Float64, N_orb, N_orb)
        d_tmp2 = CUDA.zeros(Float64, N_orb, N_orb)

        @cuda threads=threads blocks=blocks kernel_qfi_lyapunov!(d_qc, d_tmp1, d_tmp2, r_chaos, z_chaos, p, nsteps, dt, de)
        @cuda threads=threads blocks=blocks kernel_qfi_lyapunov!(d_qr, d_tmp1, d_tmp2, r_reg, z_reg, p, nsteps, dt, de)
        CUDA.synchronize()

        gain_matrix[ig, it] = mean(Array(d_qc)) / max(mean(Array(d_qr)), 1e-12)
    end

    writedlm(joinpath(OUTDIR, "fig3_gamma_axes.csv"), gamma_vals, ',')
    writedlm(joinpath(OUTDIR, "fig3_T_axes.csv"), T_vals, ',')
    writedlm(joinpath(OUTDIR, "fig3_gain_ratio.csv"), gain_matrix, ',')
    println("  [OK] Block 3 complete.")
end

function Sn_LISA(f::Float64)
    L = 2.5e9; fstar = 19.09e-3
    Poms = (1.5e-11)^2 * (1.0 + (2e-3/f)^4)
    Pacc = (3e-15)^2 * (1.0 + (0.4e-3/f)^2) * (1.0 + (f/8e-3)^4)
    return (10.0 / (3.0 * L^2)) * (Poms + 2.0*(1.0 + cos(f/fstar)^2)*Pacc / (2π*f)^4) * (1.0 + 0.6*(f/fstar)^2)
end

function Sn_Taiji(f::Float64)
    L = 3.0e9; fstar = 15.90e-3
    Poms = (8.0e-12)^2 * (1.0 + (2e-3/f)^4)
    Pacc = (3e-15)^2 * (1.0 + (0.4e-3/f)^2) * (1.0 + (f/8e-3)^4)
    return (10.0 / (3.0 * L^2)) * (Poms + 2.0*(1.0 + cos(f/fstar)^2)*Pacc / (2π*f)^4) * (1.0 + 0.6*(f/fstar)^2)
end

function Sn_TianQin(f::Float64)
    L = sqrt(3.0) * 1.0e8; fstar = 0.275
    Sx = (1.0e-12)^2
    Sa = (1.0e-15)^2 * (1.0 + 0.1e-3/f)
    return (10.0 / (3.0 * L^2)) * (Sx + 4.0*Sa / ((2π*f)^4) * (1.0 + 1e-4/f)) * (1.0 + 0.6*(f/fstar)^2)
end

function waveform_h(f::Float64, Mc_sol::Float64, chi::Float64, e0::Float64; DL_Gpc=1.0)
    G_c3 = 4.925490947e-6
    Mc = Mc_sol * G_c3
    A = 1.0e-20 * (Mc_sol / 1e6)^(5/6) / DL_Gpc
    v = (π * Mc * f)^(1/3)
    f0 = 1e-4; beta_spin = (113.0/12.0) * chi
    Psi = (3.0 / (128.0 * v^5)) * (1.0 + (20.0/9.0)*(743.0/336.0)*v^2 - (16π - 4.0*beta_spin)*v^3) -
          (2355.0/1462.0) * (e0^2) * (f0 / f)^(19/9) * (3.0 / (128.0 * v^5))
    return A * (f^(-7/6)) * exp(im * Psi)
end

function compute_fisher_matrix(Sn_func, Mc_sol, chi, e0; fmin=1e-4, fmax=1e-1, Nf=4000)
    freqs = 10.0 .^ range(log10(fmin), log10(fmax), length=Nf)
    θ = [Mc_sol, chi, e0]; dθ = [Mc_sol*1e-6, 1e-5, 1e-5]
    F = zeros(Float64, 3, 3)
    for k in 1:(Nf-1)
        f = 0.5 * (freqs[k] + freqs[k+1]); df = freqs[k+1] - freqs[k]; Sn = Sn_func(f)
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
    println("\n[BLOCK 4] Observational Analysis: LISA, Taiji, TianQin & Joint Network...")
    freqs = 10.0 .^ range(-4.0, -1.0, length=500)
    sn_table = hcat(freqs, sqrt.(Sn_LISA.(freqs)), sqrt.(Sn_Taiji.(freqs)), sqrt.(Sn_TianQin.(freqs)))
    writedlm(joinpath(OUTDIR, "fig4_noise_asd.csv"), sn_table, ',')

    Mc_sol = 1.0e6; chi = 0.65; e0 = 0.12
    F_lisa    = compute_fisher_matrix(Sn_LISA, Mc_sol, chi, e0)
    F_taiji   = compute_fisher_matrix(Sn_Taiji, Mc_sol, chi, e0)
    F_tianqin = compute_fisher_matrix(Sn_TianQin, Mc_sol, chi, e0)
    F_net     = F_lisa + F_taiji + F_tianqin

    for (name, Fmat) in [("LISA", F_lisa), ("Taiji", F_taiji), ("TianQin", F_tianqin), ("Network", F_net)]
        Σ = inv(Fmat)
        writedlm(joinpath(OUTDIR, "fig4_cov_$(name).csv"), Σ, ',')
        @printf("  %-8s -> ΔM_c/M_c = %.3e, Δχ = %.3e, Δe0 = %.3e\n",
                name, sqrt(Σ[1,1])/Mc_sol, sqrt(Σ[2,2]), sqrt(Σ[3,3]))
    end
    println("  [OK] Block 4 complete.")
end

function run_block5()
    println("\n[BLOCK 5] Numerical Convergence Audit (SCPMA)...")
    p = default_params(eps_rr=1.0)
    N_aud = 256
    r_grid = CuArray(collect(range(3.5, 28.0, length=N_aud)))
    z_grid = CuArray(collect(range(-11.0, 11.0, length=N_aud)))
    threads = (16, 16); blocks = (cld(N_aud, 16), cld(N_aud, 16))

    dts = [0.025, 0.0125, 0.00625]
    dt_rows = []; basins_dt = Matrix{Int32}[]
    for dt in dts
        d_b = CUDA.zeros(Int32, N_aud, N_aud)
        @cuda threads=threads blocks=blocks kernel_basin!(d_b, r_grid, z_grid, p, Int32(round(360.0/dt)), dt)
        CUDA.synchronize()
        hb = Array(d_b); push!(basins_dt, hb)
        W, alpha, dB = compute_fractal_metrics(hb; wr=3)
        push!(dt_rows, [dt W alpha dB])
    end
    writedlm(joinpath(OUTDIR, "audit_rk4_dt.csv"), vcat(dt_rows...), ',')

    des = [1e-5, 1e-4, 1e-3]
    de_rows = []
    for de in des
        d_q = CUDA.zeros(Float64, N_aud, N_aud)
        d_t1 = CUDA.zeros(Float64, N_aud, N_aud)
        d_t2 = CUDA.zeros(Float64, N_aud, N_aud)
        @cuda threads=threads blocks=blocks kernel_qfi_lyapunov!(d_q, d_t1, d_t2, r_grid, z_grid, p, Int32(round(360.0/0.025)), 0.025, de)
        CUDA.synchronize()
        lq = vec(log10.(1.0 .+ max.(Array(d_q), 0.0)))
        push!(de_rows, [de mean(lq) quantile(lq, 0.90) quantile(lq, 0.95) maximum(lq)])
    end
    writedlm(joinpath(OUTDIR, "audit_qfi_de.csv"), vcat(de_rows...), ',')

    wr_rows = []
    for wr in [2, 3, 4]
        W, alpha, dB = compute_fractal_metrics(basins_dt[1]; wr=wr)
        push!(wr_rows, [wr W alpha dB])
    end
    writedlm(joinpath(OUTDIR, "audit_wada_wr.csv"), vcat(wr_rows...), ',')
    println("  [OK] Block 5 complete.")
end

function main()
    println("=== Starting SINGULARIS v3.0 (Audited) on GPU: ", CUDA.name(CUDA.device()), " ===")
    run_block1()
    run_block2()
    run_block3()
    run_block4()
    run_block5()
    println("\n=== ALL 5 BLOCKS COMPLETE! Outputs saved in ./$OUTDIR ===")
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end

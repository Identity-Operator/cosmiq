//! uᵢ = exp(-i hᵢ τ) in closed form (`_hamiltonian.single_atom_u`) for every rotation weight,
//! and its vector-Jacobian product in (Ω, φ, Δ): what `_split.scheme_u` and `_Rebuilt`'s
//! rebuilt graph compute with ~40 torch ops a piece, in one loop.
//!
//! u = e^{iΔτ/2} (C I - i σ K), K = [[Δ/2, x̄], [x, -Δ/2]], x = Ω e^{iφ}/2,
//! s = (Ω² + Δ²) τ²/4, C = cos √s, S = sin √s / √s, σ = τ S; below s = 1e-2 C and S are the
//! torch code's Taylor polynomials (and their derivatives those polynomials' derivatives).

use super::arr::{ro, rw};
use super::{C, cmul};
use numpy::{PyReadonlyArrayDyn, PyReadwriteArrayDyn};
use pyo3::prelude::*;

const SERIES_BELOW: f64 = 1e-2;

/// (C, S, dC/ds, dS/ds)
#[inline(always)]
fn cos_sinc(s: f64) -> (f64, f64, f64, f64) {
    if s < SERIES_BELOW {
        // C = 1 - s/2 (1 - s/12 (1 - s/30 (1 - s/56)))
        let c = 1.0 - s / 2.0 * (1.0 - s / 12.0 * (1.0 - s / 30.0 * (1.0 - s / 56.0)));
        let sn = 1.0 - s / 6.0 * (1.0 - s / 20.0 * (1.0 - s / 42.0 * (1.0 - s / 72.0)));
        // expanded: C = 1 - s/2 + s²/24 - s³/720 + s⁴/40320
        let dc = -0.5 + s / 12.0 - s * s / 240.0 + s * s * s / 10080.0;
        // S = 1 - s/6 + s²/120 - s³/5040 + s⁴/362880
        let ds = -1.0 / 6.0 + s / 60.0 - s * s / 1680.0 + s * s * s / 90720.0;
        (c, sn, dc, ds)
    } else {
        let r = s.sqrt();
        let (c, sn) = (r.cos(), r.sin() / r);
        (c, sn, -sn / 2.0, (c - sn) / (2.0 * s))
    }
}

/// u's four entries (row-major) at one (Ω, φ, Δ, τ).
#[inline(always)]
fn entries(om: f64, phi: f64, de: f64, tau: f64) -> [C; 4] {
    let s = (om * om + de * de) / 4.0 * tau * tau;
    let (c, sn, _, _) = cos_sinc(s);
    let sigma = tau * sn;
    let (xr, xi) = (om / 2.0 * phi.cos(), om / 2.0 * phi.sin());
    let half = de / 2.0;
    let a = [
        C {
            re: c,
            im: -sigma * half,
        },
        C {
            re: -sigma * xi,
            im: -sigma * xr,
        },
        C {
            re: sigma * xi,
            im: -sigma * xr,
        },
        C {
            re: c,
            im: sigma * half,
        },
    ];
    let ang = half * tau;
    let g = C {
        re: ang.cos(),
        im: ang.sin(),
    };
    [cmul(a[0], g), cmul(a[1], g), cmul(a[2], g), cmul(a[3], g)]
}

/// Re sum conj(bar) * d for four entries.
#[inline(always)]
fn dot(bar: &[C; 4], d: &[C; 4]) -> f64 {
    (0..4)
        .map(|e| bar[e].re * d[e].re + bar[e].im * d[e].im)
        .sum()
}

/// (dL/dΩ, dL/dφ, dL/dΔ) at one entry, from u's cotangent `bar` (torch's convention).
#[inline(always)]
fn vjp(om: f64, phi: f64, de: f64, tau: f64, bar: &[C; 4]) -> (f64, f64, f64) {
    let s = (om * om + de * de) / 4.0 * tau * tau;
    let (c, sn, dc, dsn) = cos_sinc(s);
    let sigma = tau * sn;
    let (cp, sp) = (phi.cos(), phi.sin());
    let (xr, xi) = (om / 2.0 * cp, om / 2.0 * sp);
    let half = de / 2.0;
    let ang = half * tau;
    let g = C {
        re: ang.cos(),
        im: ang.sin(),
    };
    let gm = |a: [C; 4]| [cmul(a[0], g), cmul(a[1], g), cmul(a[2], g), cmul(a[3], g)];
    // dΩ: through s (ds/dΩ = Ω τ²/2) and x
    let (dso, dsd) = (om * tau * tau / 2.0, de * tau * tau / 2.0);
    let (dco, dsg_o) = (dc * dso, tau * dsn * dso);
    let (dxr, dxi) = (cp / 2.0, sp / 2.0);
    let d_om = gm([
        C {
            re: dco,
            im: -dsg_o * half,
        },
        C {
            re: -dsg_o * xi - sigma * dxi,
            im: -dsg_o * xr - sigma * dxr,
        },
        C {
            re: dsg_o * xi + sigma * dxi,
            im: -dsg_o * xr - sigma * dxr,
        },
        C {
            re: dco,
            im: dsg_o * half,
        },
    ]);
    // dΔ: through s, the diagonal's Δ/2, and the global phase e^{iΔτ/2}
    let (dcd, dsg_d) = (dc * dsd, tau * dsn * dsd);
    let a = [
        C {
            re: c,
            im: -sigma * half,
        },
        C {
            re: -sigma * xi,
            im: -sigma * xr,
        },
        C {
            re: sigma * xi,
            im: -sigma * xr,
        },
        C {
            re: c,
            im: sigma * half,
        },
    ];
    let da = [
        C {
            re: dcd,
            im: -(dsg_d * half + sigma / 2.0),
        },
        C {
            re: -dsg_d * xi,
            im: -dsg_d * xr,
        },
        C {
            re: dsg_d * xi,
            im: -dsg_d * xr,
        },
        C {
            re: dcd,
            im: dsg_d * half + sigma / 2.0,
        },
    ];
    let ig = C {
        re: -tau / 2.0 * g.im,
        im: tau / 2.0 * g.re,
    }; // d g / dΔ = i τ/2 g
    let d_de: [C; 4] = std::array::from_fn(|e| {
        let x = cmul(da[e], g);
        let y = cmul(a[e], ig);
        C {
            re: x.re + y.re,
            im: x.im + y.im,
        }
    });
    // dφ: x' = i x
    let d_phi = gm([
        C::default(),
        C {
            re: -sigma * xr,
            im: sigma * xi,
        },
        C {
            re: sigma * xr,
            im: sigma * xi,
        },
        C::default(),
    ]);
    (dot(bar, &d_om), dot(bar, &d_phi), dot(bar, &d_de))
}

/// u [W, B, n_t, N, 2, 2] from omega, detuning [B, n_t, N] and phase [B, n_t] (float64), for
/// τ = taus[w].
#[allow(clippy::too_many_arguments)]
#[pyfunction]
pub(crate) fn scheme_u(
    omega: PyReadonlyArrayDyn<'_, f64>,
    phase: PyReadonlyArrayDyn<'_, f64>,
    detuning: PyReadonlyArrayDyn<'_, f64>,
    b: usize,
    t: usize,
    n: usize,
    taus: Vec<f64>,
    mut out: PyReadwriteArrayDyn<'_, C>,
) -> PyResult<()> {
    let per = b * t * n;
    let (om, ph, de) = (
        ro(&omega, "omega", per)?,
        ro(&phase, "phase", b * t)?,
        ro(&detuning, "detuning", per)?,
    );
    let o = rw(&mut out, "out", 4 * taus.len() * per)?;
    for (w, &tau) in taus.iter().enumerate() {
        for e in 0..per {
            let u = entries(om[e], ph[e / n], de[e], tau);
            o[4 * (w * per + e)..4 * (w * per + e) + 4].copy_from_slice(&u);
        }
    }
    Ok(())
}

/// The cotangents of omega, phase and detuning from u's (`scheme_u`'s shapes); an output that
/// isn't needed is None. g_phase is added to.
#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (omega, phase, detuning, b, t, n, taus, grad_u, g_omega, g_phase, g_detuning))]
pub(crate) fn scheme_u_vjp(
    omega: PyReadonlyArrayDyn<'_, f64>,
    phase: PyReadonlyArrayDyn<'_, f64>,
    detuning: PyReadonlyArrayDyn<'_, f64>,
    b: usize,
    t: usize,
    n: usize,
    taus: Vec<f64>,
    grad_u: PyReadonlyArrayDyn<'_, C>,
    g_omega: Option<PyReadwriteArrayDyn<'_, f64>>,
    g_phase: Option<PyReadwriteArrayDyn<'_, f64>>,
    g_detuning: Option<PyReadwriteArrayDyn<'_, f64>>,
) -> PyResult<()> {
    let per = b * t * n;
    let (om, ph, de) = (
        ro(&omega, "omega", per)?,
        ro(&phase, "phase", b * t)?,
        ro(&detuning, "detuning", per)?,
    );
    let gu = ro(&grad_u, "grad_u", 4 * taus.len() * per)?;
    let (mut g_omega, mut g_phase, mut g_detuning) = (g_omega, g_phase, g_detuning);
    let mut go = match g_omega.as_mut() {
        Some(a) => Some(rw(a, "g_omega", per)?),
        None => None,
    };
    let mut gp = match g_phase.as_mut() {
        Some(a) => Some(rw(a, "g_phase", b * t)?),
        None => None,
    };
    let mut gd = match g_detuning.as_mut() {
        Some(a) => Some(rw(a, "g_detuning", per)?),
        None => None,
    };
    for e in 0..per {
        let (mut so, mut sp, mut sd) = (0.0, 0.0, 0.0);
        for (w, &tau) in taus.iter().enumerate() {
            let k = 4 * (w * per + e);
            let bar = [gu[k], gu[k + 1], gu[k + 2], gu[k + 3]];
            let (a, p, d) = vjp(om[e], ph[e / n], de[e], tau, &bar);
            so += a;
            sp += p;
            sd += d;
        }
        if let Some(g) = go.as_deref_mut() {
            g[e] = so;
        }
        if let Some(g) = gp.as_deref_mut() {
            g[e / n] += sp;
        }
        if let Some(g) = gd.as_deref_mut() {
            g[e] = sd;
        }
    }
    Ok(())
}

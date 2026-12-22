//! `dense`'s cell products from each cell's eigendecomposition H = Q diag(λ) Q^H (Hermitian;
//! `torch.linalg.eigh` makes them, one batched call): ψ ← Q e^{-iλ dt} Q^H ψ cell by cell, and
//! the exact gradient by Daleckii-Krein. With x a cell's input and ȳ its output's cotangent,
//! Ū = ȳ x^H is rank one, so B = Q^H Ū Q = a b^H with a = Q^H ȳ, b = Q^H x, and
//! H̄ = Q (conj(Γ) ∘ a b^H) Q^H, Γ_jk = (e_j - e_k)/(λ_j - λ_k) (f'(λ) when equal),
//! e = e^{-iλ dt}. The atoms' 2x2 cotangents are H̄'s partial traces.

use super::{cadd, cmul, conj, C};
use pyo3::prelude::*;
use rayon::prelude::*;

#[inline(always)]
fn cis(a: f64) -> C {
    C { re: a.cos(), im: a.sin() }
}

/// out = Q^H x (q is D x D row-major)
fn qh_x(q: &[C], x: &[C], d: usize, out: &mut [C]) {
    for j in 0..d {
        let mut s = C::default();
        for r in 0..d {
            s = cadd(s, cmul(conj(q[r * d + j]), x[r]));
        }
        out[j] = s;
    }
}
/// out = Q y
fn q_y(q: &[C], y: &[C], d: usize, out: &mut [C]) {
    for r in 0..d {
        let mut s = C::default();
        for j in 0..d {
            s = cadd(s, cmul(q[r * d + j], y[j]));
        }
        out[r] = s;
    }
}

struct Cells<'a> {
    q: &'a [C],
    lam: &'a [f64],
    d: usize,
    dt: f64,
    /// how many times each cell is applied in a row (a run of identical cells is one cell,
    /// applied `count` times: the same products as applying each of them)
    counts: &'a [f64],
}
impl Cells<'_> {
    fn q(&self, c: usize) -> &[C] {
        &self.q[c * self.d * self.d..(c + 1) * self.d * self.d]
    }
    fn lam(&self, c: usize) -> &[f64] {
        &self.lam[c * self.d..(c + 1) * self.d]
    }
    /// x <- U_c x (or U_c^H x)
    fn apply(&self, c: usize, x: &mut [C], tmp: &mut [C], adjoint: bool) {
        let (q, lam, d) = (self.q(c), self.lam(c), self.d);
        qh_x(q, x, d, tmp);
        let sg = if adjoint { 1.0 } else { -1.0 };
        for j in 0..d {
            tmp[j] = cmul(tmp[j], cis(sg * lam[j] * self.dt));
        }
        q_y(q, tmp, d, x);
    }
}

/// Rows r (batch) of cells: x [B, D] in place through cells 0..T; with `states` [B, T, D],
/// each cell's input is kept.
#[allow(clippy::too_many_arguments)]
#[pyfunction]
pub(crate) fn dense_forward(py: Python<'_>, q: usize, lam: usize, b: usize, t: usize, d: usize, dt: f64, x: usize, states: usize, counts: Vec<f64>) {
    py.allow_threads(|| unsafe {
        (0..b).into_par_iter().for_each(|r| {
            let cells = Cells {
                q: std::slice::from_raw_parts((q as *const C).add(r * t * d * d), t * d * d),
                lam: std::slice::from_raw_parts((lam as *const f64).add(r * t * d), t * d),
                d,
                dt,
                counts: &counts,
            };
            let xs = std::slice::from_raw_parts_mut((x as *mut C).add(r * d), d);
            let mut tmp = vec![C::default(); d];
            for c in 0..t {
                if states != 0 {
                    let s = std::slice::from_raw_parts_mut((states as *mut C).add((r * t + c) * d), d);
                    s.copy_from_slice(xs);
                }
                let times = cells.counts.get(c).map_or(1, |&k| k as usize);
                for _ in 0..times {
                    cells.apply(c, xs, &mut tmp, false);
                }
            }
        });
    });
}

/// The reverse sweep: bar [B, D] (ψ(T)'s cotangent, overwritten with ψ0's), states [B, T, D]
/// (each cell's input), and g [B, T, N, 2, 2]: H̄'s partial trace per atom (atom i is bit
/// N-1-i).
#[allow(clippy::too_many_arguments)]
#[pyfunction]
pub(crate) fn dense_backward(py: Python<'_>, q: usize, lam: usize, b: usize, t: usize, d: usize, n: usize, dt: f64, states: usize, bar: usize, g: usize) {
    py.allow_threads(|| unsafe {
        (0..b).into_par_iter().for_each(|r| {
            let cells = Cells {
                q: std::slice::from_raw_parts((q as *const C).add(r * t * d * d), t * d * d),
                lam: std::slice::from_raw_parts((lam as *const f64).add(r * t * d), t * d),
                d,
                dt,
                counts: &[],
            };
            let yb = std::slice::from_raw_parts_mut((bar as *mut C).add(r * d), d);
            let (mut a, mut bv, mut tmp) = (vec![C::default(); d], vec![C::default(); d], vec![C::default(); d]);
            let mut m = vec![C::default(); d * d];
            let mut hb = vec![C::default(); d * d];
            for c in (0..t).rev() {
                let x = std::slice::from_raw_parts((states as *const C).add((r * t + c) * d), d);
                let (qc, lc) = (cells.q(c), cells.lam(c));
                qh_x(qc, yb, d, &mut a);
                qh_x(qc, x, d, &mut bv);
                let e: Vec<C> = lc.iter().map(|&l| cis(-l * dt)).collect();
                // M = conj(Γ) ∘ a b^H
                for j in 0..d {
                    for k in 0..d {
                        let dl = lc[j] - lc[k];
                        let gamma = if dl.abs() > 1e-9 * (1.0 + lc[j].abs()) {
                            let num = C { re: e[j].re - e[k].re, im: e[j].im - e[k].im };
                            C { re: num.re / dl, im: num.im / dl }
                        } else {
                            // f'(λ) = -i dt e^{-iλ dt}, at the midpoint
                            let em = cis(-0.5 * (lc[j] + lc[k]) * dt);
                            C { re: dt * em.im, im: -dt * em.re }
                        };
                        m[j * d + k] = cmul(conj(gamma), cmul(a[j], conj(bv[k])));
                    }
                }
                // H̄ = Q M Q^H
                for i in 0..d {
                    for k in 0..d {
                        let mut s = C::default();
                        for j in 0..d {
                            s = cadd(s, cmul(qc[i * d + j], m[j * d + k]));
                        }
                        tmp[k] = s;
                    }
                    for l in 0..d {
                        let mut s = C::default();
                        for k in 0..d {
                            s = cadd(s, cmul(tmp[k], conj(qc[l * d + k])));
                        }
                        hb[i * d + l] = s;
                    }
                }
                // partial traces: atom i (bit p = n-1-i): G[a][b] = sum_rest H̄[rest|a, rest|b]
                let go = (g as *mut C).add(((r * t + c) * n) * 4);
                for i in 0..n {
                    let bit = 1usize << (n - 1 - i);
                    let mut gm = [C::default(); 4];
                    for x0 in 0..d {
                        if x0 & bit != 0 {
                            continue;
                        }
                        let x1 = x0 | bit;
                        gm[0] = cadd(gm[0], hb[x0 * d + x0]);
                        gm[1] = cadd(gm[1], hb[x0 * d + x1]);
                        gm[2] = cadd(gm[2], hb[x1 * d + x0]);
                        gm[3] = cadd(gm[3], hb[x1 * d + x1]);
                    }
                    for e2 in 0..4 {
                        *go.add(i * 4 + e2) = gm[e2];
                    }
                }
                // ȳ <- U^H ȳ
                cells.apply(c, yb, &mut tmp, true);
            }
        });
    });
}

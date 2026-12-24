//! `method="density_matrix"`'s forward run (`_density.Density._forward`), every cell in one
//! call: rho [R, D²] row-major as a 2N-atom state (ket bits high, bra bits low), per cell
//! D(τ/2), then per substep P½ · (⊗uᵢ ⊗ ⊗ūᵢ) · P½ and D(τ) (D(τ/2) after the last), then the
//! cell's losses. D is `Channel.apply_`: a multiplicative table, then each relaxing atom's
//! transfer gg += w·rr, then the atoms applied one by one (`damp_`).

use super::arr::{check, ro, rw};
use super::{C, cadd, cmul};
use numpy::{PyReadonlyArrayDyn, PyReadwriteArrayDyn};
use pyo3::prelude::*;
use rayon::prelude::*;

const PAR: usize = 1 << 15;

#[derive(Clone, Copy)]
struct Ptr(*mut C);
unsafe impl Send for Ptr {}
unsafe impl Sync for Ptr {}
impl Ptr {
    /// The pointer (a method, so a closure captures the Send + Sync wrapper, not the field).
    #[inline(always)]
    fn get(self) -> *mut C {
        self.0
    }
}

/// y = g x on the pairs of bit q, over x[0..len).
unsafe fn gate(x: *mut C, len: usize, q: usize, g: [C; 4]) {
    let s = 1usize << q;
    let body = move |p: Ptr, base: usize| {
        for t in 0..s {
            let (pa, pb) = (p.0.add(base + t), p.0.add(base + t + s));
            let (a, b) = (*pa, *pb);
            *pa = cadd(cmul(g[0], a), cmul(g[1], b));
            *pb = cadd(cmul(g[2], a), cmul(g[3], b));
        }
    };
    let p = Ptr(x);
    let blocks = len / (2 * s);
    if len >= PAR && blocks >= 64 {
        (0..blocks).into_par_iter().for_each(|k| body(p, k * 2 * s));
    } else if len >= PAR {
        // few, long blocks: split each block's t range
        for k in 0..blocks {
            let base = k * 2 * s;
            (0..s).into_par_iter().with_min_len(4096).for_each(|t| {
                let p = p.get();
                let (pa, pb) = (p.add(base + t), p.add(base + t + s));
                let (a, b) = (*pa, *pb);
                *pa = cadd(cmul(g[0], a), cmul(g[1], b));
                *pb = cadd(cmul(g[2], a), cmul(g[3], b));
            });
        }
    } else {
        for k in 0..blocks {
            body(p, k * 2 * s);
        }
    }
}

unsafe fn mul_c(x: *mut C, p: *const C, len: usize) {
    let (xp, pp) = (Ptr(x), Ptr(p as *mut C));
    let f = move |i: usize| {
        let (xp, pp) = (xp, pp);
        *xp.0.add(i) = cmul(*xp.0.add(i), *pp.0.add(i));
    };
    if len >= PAR {
        (0..len).into_par_iter().with_min_len(4096).for_each(f);
    } else {
        (0..len).for_each(f);
    }
}

/// One channel D(t), as `Channel.apply_` holds it.
struct Channel {
    mask: Option<Vec<f64>>,
    transfers: Vec<(usize, f64)>,
    explicit: Vec<(usize, f64, f64)>,
}

/// (ket bit, bra bit) of atom i among 2N, as rho's index bits.
fn bits(n: usize, i: usize) -> (usize, usize) {
    (2 * n - 1 - i, n - 1 - i)
}

/// The four entries of atom i's (ket, bra) pair: calls f(gg, gr, rg, rr) on every quadruple.
unsafe fn quads(x: *mut C, n: usize, i: usize, f: impl Fn(*mut C, *mut C, *mut C, *mut C) + Sync) {
    let (bk, bb) = bits(n, i);
    let (mk, mb) = (1usize << bk, 1usize << bb);
    let len = 1usize << (2 * n);
    let p = Ptr(x);
    let run = |idx: usize| {
        let p = p.get();
        if idx & mk == 0 && idx & mb == 0 {
            f(
                p.add(idx),
                p.add(idx | mb),
                p.add(idx | mk),
                p.add(idx | mk | mb),
            );
        }
    };
    if len >= PAR {
        (0..len).into_par_iter().with_min_len(4096).for_each(run);
    } else {
        (0..len).for_each(run);
    }
}

unsafe fn damp(x: *mut C, n: usize, i: usize, keep: f64, coh: f64) {
    quads(x, n, i, |gg, gr, rg, rr| {
        let r = *rr;
        *gg = C {
            re: (*gg).re + (1.0 - keep) * r.re,
            im: (*gg).im + (1.0 - keep) * r.im,
        };
        *rr = C {
            re: r.re * keep,
            im: r.im * keep,
        };
        *gr = C {
            re: (*gr).re * coh,
            im: (*gr).im * coh,
        };
        *rg = C {
            re: (*rg).re * coh,
            im: (*rg).im * coh,
        };
    });
}

impl Channel {
    unsafe fn apply(&self, x: *mut C, n: usize) {
        let len = 1usize << (2 * n);
        if let Some(m) = &self.mask {
            let (xp, mp) = (Ptr(x), m.as_ptr() as usize);
            let f = move |i: usize| {
                let xp = xp;
                let mv = *(mp as *const f64).add(i);
                let v = *xp.0.add(i);
                *xp.0.add(i) = C {
                    re: v.re * mv,
                    im: v.im * mv,
                };
            };
            if len >= PAR {
                (0..len).into_par_iter().with_min_len(4096).for_each(f);
            } else {
                (0..len).for_each(f);
            }
        }
        for &(i, w) in &self.transfers {
            quads(x, n, i, |gg, _, _, rr| {
                let r = *rr;
                *gg = C {
                    re: (*gg).re + w * r.re,
                    im: (*gg).im + w * r.im,
                };
            });
        }
        for &(i, keep, coh) in &self.explicit {
            damp(x, n, i, keep, coh);
        }
    }
}

fn channel(
    mask: Option<&[f64]>,
    transfers: Vec<(usize, f64)>,
    explicit: Vec<(usize, f64, f64)>,
) -> Channel {
    Channel {
        mask: mask.map(|m| m.to_vec()),
        transfers,
        explicit,
    }
}

type ChannelArgs<'py> = (
    Option<PyReadonlyArrayDyn<'py, f64>>,
    Vec<(usize, f64)>,
    Vec<(usize, f64, f64)>,
);

/// rho [R, D²] in place through every cell. u: [R, n_t, 2N, 2, 2] (uᵢ then ūᵢ); half: the
/// half phases [P, D²] (row r takes P == 1 ? 0 : r); ends and inner: D(τ/2) and D(τ) as
/// (mask [D²] or None, transfers, explicit); loss: [R, N] int64 (the cell after which atom i
/// is lost, or anything out of range), or None.
#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (rho, rows, n, u, cells, n_sub, half, half_rows, ends, inner, loss))]
pub(crate) fn dm_forward(
    py: Python<'_>,
    mut rho: PyReadwriteArrayDyn<'_, C>,
    rows: usize,
    n: usize,
    u: PyReadonlyArrayDyn<'_, C>,
    cells: usize,
    n_sub: usize,
    half: PyReadonlyArrayDyn<'_, C>,
    half_rows: usize,
    ends: ChannelArgs<'_>,
    inner: ChannelArgs<'_>,
    loss: Option<PyReadonlyArrayDyn<'_, i64>>,
) -> PyResult<()> {
    check((1..=12).contains(&n), "n must be 1..=12")?;
    check(
        half_rows == 1 || half_rows == rows,
        "half phases: one row, or one per row",
    )?;
    let len = 1usize << (2 * n);
    let atoms2 = 2 * n;
    let xs = rw(&mut rho, "rho", rows * len)?;
    let us = ro(&u, "u", rows * cells * atoms2 * 4)?;
    let hs = ro(&half, "half", half_rows * len)?;
    let mut parts = Vec::new();
    for (name, c) in [("ends", &ends), ("inner", &inner)] {
        let mask = match &c.0 {
            Some(m) => Some(ro(m, name, len)?),
            None => None,
        };
        check(
            c.1.iter().all(|&(i, _)| i < n) && c.2.iter().all(|&(i, _, _)| i < n),
            "a channel's atom is out of range",
        )?;
        parts.push(channel(mask, c.1.clone(), c.2.clone()));
    }
    let inner_ch = parts.pop().unwrap();
    let ends_ch = parts.pop().unwrap();
    let ls = match &loss {
        Some(l) => Some(ro(l, "loss", rows * n)?),
        None => None,
    };
    let x0 = Ptr(xs.as_mut_ptr());
    py.allow_threads(|| {
        crate::pooled(|| {
            let row = |r: usize| unsafe {
                let x = x0.get().add(r * len);
                let h = hs[if half_rows == 1 { 0 } else { r * len }..].as_ptr();
                for c in 0..cells {
                    let ub =
                        &us[((r * cells + c) * atoms2) * 4..((r * cells + c + 1) * atoms2) * 4];
                    let gates: Vec<[C; 4]> = ub
                        .chunks_exact(4)
                        .map(|g| [g[0], g[1], g[2], g[3]])
                        .collect();
                    ends_ch.apply(x, n);
                    for s in 0..n_sub {
                        mul_c(x, h, len);
                        for (j, g) in gates.iter().enumerate() {
                            gate(x, len, atoms2 - 1 - j, *g);
                        }
                        mul_c(x, h, len);
                        if s + 1 < n_sub {
                            inner_ch.apply(x, n)
                        } else {
                            ends_ch.apply(x, n)
                        }
                    }
                    if let Some(l) = ls {
                        for i in 0..n {
                            if l[r * n + i] == c as i64 {
                                damp(x, n, i, 0.0, 0.0);
                            }
                        }
                    }
                }
            };
            if len >= PAR || rows == 1 {
                (0..rows).for_each(row);
            } else {
                (0..rows).into_par_iter().for_each(row);
            }
        })
    });
    Ok(())
}

//! `method="density_matrix"`'s forward run (`_density.Density._forward`), every cell in one
//! call: rho [R, D²] row-major as a 2N-atom state (ket bits high, bra bits low), per cell
//! D(τ/2), then per substep P½ · (⊗uᵢ ⊗ ⊗ūᵢ) · P½ and D(τ) (D(τ/2) after the last), then the
//! cell's losses. D is `Channel.apply_`: a multiplicative table, then each relaxing atom's
//! transfer gg += w·rr, then the atoms applied one by one (`damp_`).

use super::{cadd, cmul, C};
use pyo3::prelude::*;
use rayon::prelude::*;

const PAR: usize = 1 << 15;

#[derive(Clone, Copy)]
struct Ptr(*mut C);
unsafe impl Send for Ptr {}
unsafe impl Sync for Ptr {}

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
                let p = p;
                let (pa, pb) = (p.0.add(base + t), p.0.add(base + t + s));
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
        let p = p;
        if idx & mk == 0 && idx & mb == 0 {
            f(p.0.add(idx), p.0.add(idx | mb), p.0.add(idx | mk), p.0.add(idx | mk | mb));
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
        *gg = C { re: (*gg).re + (1.0 - keep) * r.re, im: (*gg).im + (1.0 - keep) * r.im };
        *rr = C { re: r.re * keep, im: r.im * keep };
        *gr = C { re: (*gr).re * coh, im: (*gr).im * coh };
        *rg = C { re: (*rg).re * coh, im: (*rg).im * coh };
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
                *xp.0.add(i) = C { re: v.re * mv, im: v.im * mv };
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
                *gg = C { re: (*gg).re + w * r.re, im: (*gg).im + w * r.im };
            });
        }
        for &(i, keep, coh) in &self.explicit {
            damp(x, n, i, keep, coh);
        }
    }
}

unsafe fn channel(mask: usize, len: usize, transfers: Vec<(usize, f64)>, explicit: Vec<(usize, f64, f64)>) -> Channel {
    Channel {
        mask: if mask == 0 { None } else { Some(std::slice::from_raw_parts(mask as *const f64, len).to_vec()) },
        transfers,
        explicit,
    }
}

/// rho [R, D²] in place through every cell. u: [R, n_t, 2N, 2, 2] (uᵢ then ūᵢ); half: the
/// half phases [P, D²] (row r takes P == 1 ? 0 : r); ends and inner: D(τ/2) and D(τ);
/// loss: [R, N] int64 (the cell after which atom i is lost, or anything out of range), or 0.
#[allow(clippy::too_many_arguments)]
#[pyfunction]
pub(crate) fn dm_forward(
    py: Python<'_>, rho: usize, rows: usize, n: usize, u: usize, cells: usize, n_sub: usize,
    half: usize, half_rows: usize,
    ends: (usize, Vec<(usize, f64)>, Vec<(usize, f64, f64)>),
    inner: (usize, Vec<(usize, f64)>, Vec<(usize, f64, f64)>),
    loss: usize,
) {
    let len = 1usize << (2 * n);
    py.allow_threads(|| unsafe {
        let ends = channel(ends.0, len, ends.1, ends.2);
        let inner = channel(inner.0, len, inner.1, inner.2);
        let atoms2 = 2 * n;
        let row = |r: usize| {
            let x = (rho as *mut C).add(r * len);
            let h = (half as *const C).add(if half_rows == 1 { 0 } else { r * len });
            for c in 0..cells {
                let ub = (u as *const C).add(((r * cells + c) * atoms2) * 4);
                let gates: Vec<[C; 4]> = (0..atoms2).map(|j| [*ub.add(4 * j), *ub.add(4 * j + 1), *ub.add(4 * j + 2), *ub.add(4 * j + 3)]).collect();
                ends.apply(x, n);
                for s in 0..n_sub {
                    mul_c(x, h, len);
                    for (j, g) in gates.iter().enumerate() {
                        gate(x, len, atoms2 - 1 - j, *g);
                    }
                    mul_c(x, h, len);
                    if s + 1 < n_sub { inner.apply(x, n) } else { ends.apply(x, n) }
                }
                if loss != 0 {
                    for i in 0..n {
                        if *(loss as *const i64).add(r * n + i) == c as i64 {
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
    });
}

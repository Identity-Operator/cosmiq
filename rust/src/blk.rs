//! The blockade fast mode's cells (`_blockade.Subspace.step`, `chebyshev`, `evolve`), native.
//!
//! Per cell: H_eff's coefficients at (Omega, Delta_eff) (`coefficients`), a Gershgorin interval
//! (`bounds`), and exp(-i H dt) by the Chebyshev series to |J_k| < 1e-13 (`chebyshev`, `series`,
//! `bessel_j`), each the torch code's formula. The gradient is reverse-mode through the
//! Chebyshev recurrence (the interval held fixed, as autograd sees it there), with the
//! coefficients' derivatives in (Omega, Delta_eff) carried forward as dual numbers, so a cell's
//! cotangents come out as two numbers, with no graph and no checkpointing. The states between
//! cells are stored when they fit, and otherwise rebuilt by the exact reverse step.

use super::arr::{check, ro, ro_all, rw};
use super::{C, cadd, cmul, conj};
use numpy::{PyReadonlyArrayDyn, PyReadwriteArrayDyn};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

const CHEB_TOL: f64 = 1e-13;
/// Rows from which a product splits across threads.
const PAR_ROWS: usize = 1 << 12;
/// Rows a thread takes at once.
const CHUNK: usize = 1024;

// ------------------------------------------------------------------ dual numbers

/// A value and its derivatives in h = Omega/2 and in Delta_eff.
#[derive(Clone, Copy, Default)]
struct Du {
    v: f64,
    h: f64,
    d: f64,
}
impl Du {
    fn c(v: f64) -> Du {
        Du { v, h: 0.0, d: 0.0 }
    }
    fn add(self, o: Du) -> Du {
        Du {
            v: self.v + o.v,
            h: self.h + o.h,
            d: self.d + o.d,
        }
    }
    fn mul(self, o: Du) -> Du {
        Du {
            v: self.v * o.v,
            h: self.h * o.v + self.v * o.h,
            d: self.d * o.v + self.v * o.d,
        }
    }
    fn scale(self, s: f64) -> Du {
        Du {
            v: self.v * s,
            h: self.h * s,
            d: self.d * s,
        }
    }
    fn recip(self) -> Du {
        let r = 1.0 / self.v;
        Du {
            v: r,
            h: -self.h * r * r,
            d: -self.d * r * r,
        }
    }
}

trait Num: Copy + Default + Send + Sync {
    fn c(v: f64) -> Self;
    fn add(self, o: Self) -> Self;
    fn mul(self, o: Self) -> Self;
    fn scale(self, s: f64) -> Self;
    fn recip(self) -> Self;
}
impl Num for f64 {
    #[inline(always)]
    fn c(v: f64) -> f64 {
        v
    }
    #[inline(always)]
    fn add(self, o: f64) -> f64 {
        self + o
    }
    #[inline(always)]
    fn mul(self, o: f64) -> f64 {
        self * o
    }
    #[inline(always)]
    fn scale(self, s: f64) -> f64 {
        self * s
    }
    #[inline(always)]
    fn recip(self) -> f64 {
        1.0 / self
    }
}
impl Num for Du {
    #[inline(always)]
    fn c(v: f64) -> Du {
        Du::c(v)
    }
    #[inline(always)]
    fn add(self, o: Du) -> Du {
        Du::add(self, o)
    }
    #[inline(always)]
    fn mul(self, o: Du) -> Du {
        Du::mul(self, o)
    }
    #[inline(always)]
    fn scale(self, s: f64) -> Du {
        Du::scale(self, s)
    }
    #[inline(always)]
    fn recip(self) -> Du {
        Du::recip(self)
    }
}

/// Buffers `coefficients` reuses.
#[derive(Default)]
struct Scratch<T> {
    inv1: Vec<T>,
    s2: Vec<T>,
    m: Vec<T>,
}

// ------------------------------------------------------------------ the subspace

pub(crate) struct Sub {
    d1: usize,
    wq: Vec<f64>,
    vd: Vec<f64>,
    pop: Vec<f64>,
    s1a: Vec<usize>,
    s1de: Vec<f64>,
    s1w: Option<Vec<f64>>,
    h2_e1: Vec<usize>,
    h2_e2: Vec<usize>,
    h2_pos: Vec<usize>,
    s2_ex: Vec<usize>,
    s2_ey: Vec<usize>,
    s2_sx: Vec<f64>,
    s2_sy: Vec<f64>,
    s2_de: Vec<f64>,
    s2_dpop: Vec<f64>,
    s2w: Option<Vec<f64>>,
    t_s2: Vec<usize>,
    t_w: Option<Vec<f64>>,
    t_m: Vec<usize>,
    nnz_m: usize,
    m_pos: Vec<usize>,
    m_pos_t: Vec<usize>,
    nnz: usize,
    crow: Vec<usize>,
    #[allow(dead_code)]
    col: Vec<u32>,
    wdeg: Vec<f64>,
    /// H's off-diagonal as one CSR: the SW entries and the drive's flips within P (flips to
    /// the sentinel dropped: it stays 0). kind < nnz: SW entry `kind`; else the flip of bit
    /// kind - nnz, valued h * w_q.
    ccrow: Vec<usize>,
    ccol: Vec<u32>,
    ckind: Vec<u32>,
}

fn idx(a: &[i64], name: &str) -> PyResult<Vec<usize>> {
    a.iter()
        .map(|&x| {
            usize::try_from(x).map_err(|_| {
                PyValueError::new_err(format!("cosmiq._rs: {name} has a negative index"))
            })
        })
        .collect()
}

/// The subspace's index arrays in `_rust_blockade.INTS`' order.
const INTS: usize = 13;
/// Its float arrays in `_rust_blockade.FLOATS`' order (s1w, s2w and t_w may be None).
const FLOATS: usize = 12;

impl Sub {
    /// From the subspace's arrays, checked: the CSR and the flip table must index within the
    /// subspace (the matrix-vector product reads them unchecked).
    fn new(
        n: usize,
        d1: usize,
        nnz_m: usize,
        ints: &[&[i64]],
        floats: &[Option<&[f64]>],
    ) -> PyResult<Sub> {
        check(
            ints.len() == INTS && floats.len() == FLOATS,
            "blockade arrays: wrong count",
        )?;
        check(d1 >= 1, "an empty subspace")?;
        let need = |k: usize, name: &str| -> PyResult<Vec<f64>> {
            floats[k]
                .map(|f| f.to_vec())
                .ok_or_else(|| PyValueError::new_err(format!("cosmiq._rs: {name} is required")))
        };
        let tab: Vec<u32> = idx(ints[0], "tab")?.iter().map(|&x| x as u32).collect();
        let crow = idx(ints[11], "crow")?;
        let col: Vec<u32> = idx(ints[12], "col")?.iter().map(|&x| x as u32).collect();
        check(
            tab.len() == n * d1 && tab.iter().all(|&x| (x as usize) < d1),
            "tab must be [N, d1] within the subspace",
        )?;
        check(
            crow.len() == d1 + 1 && crow[0] == 0 && crow.windows(2).all(|w| w[0] <= w[1]),
            "crow must be a CSR row index",
        )?;
        check(
            crow[d1] == col.len() && col.iter().all(|&x| (x as usize) < d1),
            "col must index within the subspace",
        )?;
        let nnz = col.len();
        let dp = d1 - 1;
        let (mut ccrow, mut ccol, mut ckind) = (vec![0usize], Vec::new(), Vec::new());
        for r in 0..d1 {
            for e in crow[r]..crow[r + 1] {
                ccol.push(col[e]);
                ckind.push(e as u32);
            }
            for q in 0..n {
                let t = tab[q * d1 + r];
                if t as usize != dp && r != dp {
                    ccol.push(t);
                    ckind.push((nnz + q) as u32);
                }
            }
            ccrow.push(ccol.len());
        }
        let sub = Sub {
            d1,
            wq: need(0, "wq")?,
            vd: need(1, "vd")?,
            pop: need(2, "pop")?,
            s1a: idx(ints[1], "s1a")?,
            s1de: need(3, "s1de")?,
            s1w: floats[4].map(|f| f.to_vec()),
            h2_e1: idx(ints[2], "h2_e1")?,
            h2_e2: idx(ints[3], "h2_e2")?,
            h2_pos: idx(ints[4], "h2_pos")?,
            s2_ex: idx(ints[5], "s2_ex")?,
            s2_ey: idx(ints[6], "s2_ey")?,
            s2_sx: need(5, "s2_sx")?,
            s2_sy: need(6, "s2_sy")?,
            s2_de: need(7, "s2_de")?,
            s2_dpop: need(8, "s2_dpop")?,
            s2w: floats[9].map(|f| f.to_vec()),
            t_s2: idx(ints[7], "t_s2")?,
            t_w: floats[10].map(|f| f.to_vec()),
            t_m: idx(ints[8], "t_m")?,
            nnz_m,
            m_pos: idx(ints[9], "m_pos")?,
            m_pos_t: idx(ints[10], "m_pos_t")?,
            nnz,
            crow,
            col,
            wdeg: need(11, "wdeg")?,
            ccrow,
            ccol,
            ckind,
        };
        check(
            sub.wq.len() == n && sub.vd.len() == d1 && sub.pop.len() == d1 && sub.wdeg.len() == d1,
            "wq [N], vd, pop and wdeg [d1]",
        )?;
        Ok(sub)
    }

    /// H_eff's diagonal [d1] and off-diagonal values [nnz] at (Omega, Delta_eff)
    /// (`Subspace.coefficients`); with T = Du, their derivatives in h and Delta_eff too.
    fn coefficients<T: Num>(
        &self,
        h: T,
        de: T,
        d: &mut Vec<T>,
        w: &mut Vec<T>,
        sc: &mut Scratch<T>,
    ) {
        let hh = h.mul(h);
        sc.inv1.clear();
        sc.inv1
            .extend(self.s1de.iter().map(|&s| de.add(T::c(-s)).recip()));
        let inv1 = &sc.inv1;
        d.clear();
        d.extend(
            self.vd
                .iter()
                .zip(&self.pop)
                .map(|(&v, &p)| T::c(v).add(de.scale(-p))),
        );
        for (s, &a) in self.s1a.iter().enumerate() {
            let mut sh = inv1[s];
            if let Some(w) = &self.s1w {
                sh = sh.scale(w[s] * w[s]);
            }
            d[a] = d[a].add(hh.mul(sh));
        }
        w.clear();
        w.resize(self.nnz, T::default());
        let hh2 = hh.scale(0.5);
        for e in 0..self.h2_e1.len() {
            let (e1, e2) = (self.h2_e1[e], self.h2_e2[e]);
            let mut val = hh2.mul(inv1[e1].add(inv1[e2]));
            if let Some(sw) = &self.s1w {
                val = val.scale(sw[e1] * sw[e2]);
            }
            let p = self.h2_pos[e];
            w[p] = w[p].add(val);
        }
        let hhh = hh.mul(h);
        sc.s2.clear();
        for s in 0..self.s2_ex.len() {
            let num = inv1[self.s2_ex[s]]
                .scale(self.s2_sx[s])
                .add(inv1[self.s2_ey[s]].scale(self.s2_sy[s]));
            let den = de.scale(self.s2_dpop[s]).add(T::c(-self.s2_de[s]));
            let mut v = hhh.mul(num).mul(den.recip());
            if let Some(sw) = &self.s2w {
                v = v.scale(sw[s]);
            }
            sc.s2.push(v);
        }
        sc.m.clear();
        sc.m.resize(self.nnz_m, T::default());
        for (t, &s) in self.t_s2.iter().enumerate() {
            let mut c = sc.s2[s];
            if let Some(tw) = &self.t_w {
                c = c.scale(tw[t]);
            }
            let j = self.t_m[t];
            sc.m[j] = sc.m[j].add(c);
        }
        for (j, mj) in sc.m.iter().enumerate() {
            let half = mj.scale(0.5);
            w[self.m_pos[j]] = w[self.m_pos[j]].add(half);
            w[self.m_pos_t[j]] = w[self.m_pos_t[j]].add(half);
        }
    }

    /// Gershgorin's interval (`Subspace.bounds`).
    fn bounds(&self, om: f64, d: &[f64], w: &[f64]) -> (f64, f64) {
        let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
        for i in 0..self.d1 {
            let mut r = 0.0;
            for e in self.crow[i]..self.crow[i + 1] {
                r += w[e].abs();
            }
            r += (om / 2.0) * self.wdeg[i];
            lo = lo.min(d[i] - r);
            hi = hi.max(d[i] + r);
        }
        (lo, hi)
    }

    /// The combined CSR's values for one cell: W's entries, then h * w_q for the flips.
    fn values(&self, h: f64, w: &[f64], out: &mut Vec<f64>) {
        out.clear();
        out.extend(self.ckind.iter().map(|&k| {
            let k = k as usize;
            if k < self.nnz {
                w[k]
            } else {
                h * self.wq[k - self.nnz]
            }
        }));
    }
}

/// Rows from `lo`: out[i] = s * ((d[i] - c) v[i] + sum_e val[e] v[col[e]]).
#[inline(always)]
fn rows_apply(
    sub: &Sub,
    d: &[f64],
    val: &[f64],
    c: f64,
    s: f64,
    v: &[C],
    lo: usize,
    out: &mut [C],
) {
    for (k, o) in out.iter_mut().enumerate() {
        let i = lo + k;
        let di = d[i] - c;
        let (mut re, mut im) = (di * v[i].re, di * v[i].im);
        unsafe {
            for e in *sub.ccrow.get_unchecked(i)..*sub.ccrow.get_unchecked(i + 1) {
                let x = *v.get_unchecked(*sub.ccol.get_unchecked(e) as usize);
                let a = *val.get_unchecked(e);
                re += a * x.re;
                im += a * x.im;
            }
        }
        *o = C {
            re: re * s,
            im: im * s,
        };
    }
}

// ------------------------------------------------------------------ the series

fn bessel_j(count: usize, z: f64) -> Vec<f64> {
    let base = (count as f64).max(z);
    let mut m = base as usize + 40 + (40.0 * base).sqrt() as usize;
    m += m % 2;
    let mut j = vec![0.0; m + 2];
    j[m] = 1e-30;
    for k in (1..=m).rev() {
        j[k - 1] = 2.0 * k as f64 / z * j[k] - j[k + 1];
        if j[k - 1].abs() > 1e250 {
            for x in j[k - 1..].iter_mut() {
                *x *= 1e-250;
            }
        }
    }
    let norm = j[0] + 2.0 * j[2..].iter().step_by(2).sum::<f64>();
    j[..count].iter().map(|x| x / norm).collect()
}

/// (J_0 .. J_last, last): `series`.
fn series(z: f64) -> (Vec<f64>, usize) {
    let count = (z + 12.0 * z.max(1.0).powf(1.0 / 3.0) + 30.0) as usize;
    let c = bessel_j(count, z);
    let small: Vec<bool> = c.iter().map(|x| x.abs() < CHEB_TOL).collect();
    let floor = z as usize + 1;
    let last = (0..count)
        .find(|&k| k >= floor && small[k] && (k + 1 >= count || small[k + 1]))
        .unwrap_or(count - 1);
    (c, last)
}

/// One cell's operator: H's values, its interval and its series.
struct Cell {
    d: Vec<f64>,
    val: Vec<f64>,
    dd: Vec<Du>,
    wd: Vec<Du>,
    c: f64,
    r: f64,
    alpha: Vec<C>,
    phase: C,
}

impl Cell {
    fn new(sub: &Sub, om: f64, de: f64, dt: f64, sign: f64, duals: bool) -> Cell {
        let (mut dd, mut wd) = (Vec::new(), Vec::new());
        let (d, w): (Vec<f64>, Vec<f64>) = if duals {
            sub.coefficients(
                Du {
                    v: om / 2.0,
                    h: 1.0,
                    d: 0.0,
                },
                Du {
                    v: de,
                    h: 0.0,
                    d: 1.0,
                },
                &mut dd,
                &mut wd,
                &mut Scratch::default(),
            );
            (
                dd.iter().map(|x| x.v).collect(),
                wd.iter().map(|x| x.v).collect(),
            )
        } else {
            let (mut d, mut w) = (Vec::new(), Vec::new());
            sub.coefficients(om / 2.0, de, &mut d, &mut w, &mut Scratch::default());
            (d, w)
        };
        let (lo, hi) = sub.bounds(om, &d, &w);
        let c = 0.5 * (hi + lo);
        let r = 0.5 * (hi - lo) + 1e-9;
        let (j, last) = series(r * dt);
        let mi = [
            C { re: 1.0, im: 0.0 },
            C { re: 0.0, im: -sign },
            C { re: -1.0, im: 0.0 },
            C { re: 0.0, im: sign },
        ];
        let mut val = Vec::new();
        sub.values(om / 2.0, &w, &mut val);
        let alpha = (0..=last)
            .map(|k| {
                if k == 0 {
                    C { re: j[0], im: 0.0 }
                } else {
                    let m = mi[k % 4];
                    C {
                        re: 2.0 * m.re * j[k],
                        im: 2.0 * m.im * j[k],
                    }
                }
            })
            .collect();
        let a = -sign * c * dt;
        Cell {
            d,
            val,
            dd,
            wd,
            c,
            r,
            alpha,
            phase: C {
                re: a.cos(),
                im: a.sin(),
            },
        }
    }

    /// out = A v, A = (H - c) / r, times `scale`.
    fn apply(&self, sub: &Sub, v: &[C], out: &mut [C], scale: f64) {
        let s = scale / self.r;
        if sub.d1 >= PAR_ROWS {
            out.par_chunks_mut(CHUNK)
                .enumerate()
                .for_each(|(k, o)| rows_apply(sub, &self.d, &self.val, self.c, s, v, k * CHUNK, o));
        } else {
            rows_apply(sub, &self.d, &self.val, self.c, s, v, 0, out);
        }
    }

    /// psi <- phase * sum_k alpha_k T_k(A) psi; with `keep`, the T_k(A) psi are left there.
    fn run(&self, sub: &Sub, psi: &mut [C], keep: Option<&mut Vec<Vec<C>>>) {
        let d1 = psi.len();
        let last = self.alpha.len() - 1;
        let mut out: Vec<C> = psi.iter().map(|x| cmul(*x, self.alpha[0])).collect();
        let mut t0 = psi.to_vec();
        let mut t1 = vec![C::default(); d1];
        self.apply(sub, &t0, &mut t1, 1.0);
        axpy(&mut out, self.alpha[1], &t1);
        let mut kept = keep;
        if let Some(k) = kept.as_deref_mut() {
            k.clear();
            k.push(t0.clone());
            k.push(t1.clone());
        }
        let mut t2 = vec![C::default(); d1];
        for k in 2..=last {
            self.apply(sub, &t1, &mut t2, 2.0);
            for (a, b) in t2.iter_mut().zip(&t0) {
                a.re -= b.re;
                a.im -= b.im;
            }
            axpy(&mut out, self.alpha[k], &t2);
            if let Some(kv) = kept.as_deref_mut() {
                kv.push(t2.clone());
            }
            std::mem::swap(&mut t0, &mut t1);
            std::mem::swap(&mut t1, &mut t2);
        }
        for (p, o) in psi.iter_mut().zip(&out) {
            *p = cmul(*o, self.phase);
        }
    }

    /// The cell's vector-Jacobian product: given its input `a` and the cotangent `bar` of its
    /// output, `bar` becomes a's cotangent; returns the cotangents of (Omega, Delta_eff).
    fn vjp(&self, sub: &Sub, a: &[C], bar: &mut [C], ts: &mut Vec<Vec<C>>) -> (f64, f64) {
        let d1 = a.len();
        let mut psi = a.to_vec();
        self.run(sub, &mut psi, Some(ts));
        let last = self.alpha.len() - 1;
        let ybar: Vec<C> = bar.iter().map(|x| cmul(conj(self.phase), *x)).collect();
        let mut tb: Vec<Vec<C>> = (0..=last)
            .map(|k| ybar.iter().map(|y| cmul(conj(self.alpha[k]), *y)).collect())
            .collect();
        // dL/dH by entry (times r): the diagonal and the combined CSR's entries
        let mut gd = vec![0.0; d1];
        let mut gc = vec![0.0; sub.ccol.len()];
        let mut tmp = vec![C::default(); d1];
        for k in (1..=last).rev() {
            let m = if k >= 2 { 2.0 } else { 1.0 };
            {
                let (tbk, prev) = (&tb[k], &ts[k - 1]);
                let s = m / self.r;
                let body =
                    |lo: usize, out: &mut [C], gdc: &mut [f64], gcc: &mut [f64], e0: usize| {
                        for (j, o) in out.iter_mut().enumerate() {
                            let i = lo + j;
                            let (t, p) = (tbk[i], prev[i]);
                            gdc[j] += m * (t.re * p.re + t.im * p.im);
                            let di = self.d[i] - self.c;
                            let (mut re, mut im) = (di * t.re, di * t.im);
                            for e in sub.ccrow[i]..sub.ccrow[i + 1] {
                                let col = sub.ccol[e] as usize;
                                let (x, q) = (tbk[col], prev[col]);
                                re += self.val[e] * x.re;
                                im += self.val[e] * x.im;
                                gcc[e - e0] += m * (t.re * q.re + t.im * q.im);
                            }
                            *o = C {
                                re: re * s,
                                im: im * s,
                            };
                        }
                    };
                if sub.d1 >= PAR_ROWS {
                    // split rows, and the matching ranges of gd and gc
                    let mut parts: Vec<(usize, &mut [C], &mut [f64], &mut [f64], usize)> =
                        Vec::new();
                    let (mut out_rest, mut gd_rest, mut gc_rest) =
                        (&mut tmp[..], &mut gd[..], &mut gc[..]);
                    let mut lo = 0;
                    while lo < d1 {
                        let hi = (lo + CHUNK).min(d1);
                        let (o, or) = std::mem::take(&mut out_rest).split_at_mut(hi - lo);
                        let (g, gr) = std::mem::take(&mut gd_rest).split_at_mut(hi - lo);
                        let ne = sub.ccrow[hi] - sub.ccrow[lo];
                        let (c, cr) = std::mem::take(&mut gc_rest).split_at_mut(ne);
                        parts.push((lo, o, g, c, sub.ccrow[lo]));
                        out_rest = or;
                        gd_rest = gr;
                        gc_rest = cr;
                        lo = hi;
                    }
                    parts
                        .into_par_iter()
                        .for_each(|(lo, o, g, c, e0)| body(lo, o, g, c, e0));
                } else {
                    body(0, &mut tmp, &mut gd, &mut gc, 0);
                }
            }
            let (head, tail) = tb.split_at_mut(k);
            let tbk = &tail[0];
            for (x, y) in head[k - 1].iter_mut().zip(&tmp) {
                *x = cadd(*x, *y);
            }
            if k >= 2 {
                for (x, y) in head[k - 2].iter_mut().zip(tbk) {
                    x.re -= y.re;
                    x.im -= y.im;
                }
            }
        }
        bar.copy_from_slice(&tb[0]);
        // H = h D + diag(d) + W, A = (H - c) / r; d, w depend on (h, Delta_eff); h = Omega / 2
        let (mut dh, mut dde) = (0.0, 0.0);
        for i in 0..d1 {
            dh += gd[i] * self.dd[i].h;
            dde += gd[i] * self.dd[i].d;
        }
        for (e, &kind) in sub.ckind.iter().enumerate() {
            let kind = kind as usize;
            if kind < sub.nnz {
                dh += gc[e] * self.wd[kind].h;
                dde += gc[e] * self.wd[kind].d;
            } else {
                dh += gc[e] * sub.wq[kind - sub.nnz];
            }
        }
        let inv = 1.0 / self.r;
        (0.5 * dh * inv, dde * inv)
    }
}

fn axpy(out: &mut [C], a: C, x: &[C]) {
    for (o, v) in out.iter_mut().zip(x) {
        *o = cadd(*o, cmul(a, *v));
    }
}

fn kick(v: &mut [C], pop: &[f64], dphi: f64, sign: f64) {
    for (x, &p) in v.iter_mut().zip(pop) {
        let a = -sign * dphi * p;
        *x = cmul(
            *x,
            C {
                re: a.cos(),
                im: a.sin(),
            },
        );
    }
}

// ------------------------------------------------------------------ python

type Ints<'py> = Vec<PyReadonlyArrayDyn<'py, i64>>;
type Floats<'py> = Vec<Option<PyReadonlyArrayDyn<'py, f64>>>;

fn sub_of(
    n: usize,
    d1: usize,
    nnz_m: usize,
    ints: &Ints<'_>,
    floats: &Floats<'_>,
) -> PyResult<Sub> {
    let mut is = Vec::with_capacity(ints.len());
    for (k, a) in ints.iter().enumerate() {
        is.push(ro_all(a, &format!("blockade int array {k}"))?);
    }
    let mut fs = Vec::with_capacity(floats.len());
    for (k, a) in floats.iter().enumerate() {
        fs.push(match a {
            Some(a) => Some(ro_all(a, &format!("blockade float array {k}"))?),
            None => None,
        });
    }
    Sub::new(n, d1, nnz_m, &is, &fs)
}

/// chi [d1] (complex128) through every cell in place; with `states` [n_t, d1], each cell's
/// input (after its kick) is kept.
#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (n, d1, nnz_m, ints, floats, omega, deff, kicks, dt, chi, states))]
pub(crate) fn blk_forward(
    py: Python<'_>,
    n: usize,
    d1: usize,
    nnz_m: usize,
    ints: Ints<'_>,
    floats: Floats<'_>,
    omega: Vec<f64>,
    deff: Vec<f64>,
    kicks: Vec<f64>,
    dt: f64,
    mut chi: PyReadwriteArrayDyn<'_, C>,
    states: Option<PyReadwriteArrayDyn<'_, C>>,
) -> PyResult<()> {
    let sub = sub_of(n, d1, nnz_m, &ints, &floats)?;
    let cells = omega.len();
    check(
        deff.len() == cells && kicks.len() == cells,
        "omega, deff and kicks: one per cell",
    )?;
    let v = rw(&mut chi, "chi", d1)?;
    let mut states = states;
    let mut st = match states.as_mut() {
        Some(a) => Some(rw(a, "states", cells * d1)?),
        None => None,
    };
    py.allow_threads(|| {
        crate::pooled(|| {
            for k in 0..cells {
                if kicks[k] != 0.0 {
                    kick(v, &sub.pop, kicks[k], 1.0);
                }
                if let Some(s) = st.as_deref_mut() {
                    s[k * d1..(k + 1) * d1].copy_from_slice(v);
                }
                Cell::new(&sub, omega[k], deff[k], dt, 1.0, false).run(&sub, v, None);
            }
        })
    });
    Ok(())
}

/// The reverse sweep: chi (the final state, overwritten), bar (its cotangent, overwritten with
/// the initial state's), states (each cell's input, or None to rebuild them); writes the
/// cotangents of omega and deff [n_t].
#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (n, d1, nnz_m, ints, floats, omega, deff, kicks, dt, chi, bar, states, grad_omega, grad_deff))]
pub(crate) fn blk_backward(
    py: Python<'_>,
    n: usize,
    d1: usize,
    nnz_m: usize,
    ints: Ints<'_>,
    floats: Floats<'_>,
    omega: Vec<f64>,
    deff: Vec<f64>,
    kicks: Vec<f64>,
    dt: f64,
    mut chi: PyReadwriteArrayDyn<'_, C>,
    mut bar: PyReadwriteArrayDyn<'_, C>,
    states: Option<PyReadonlyArrayDyn<'_, C>>,
    mut grad_omega: PyReadwriteArrayDyn<'_, f64>,
    mut grad_deff: PyReadwriteArrayDyn<'_, f64>,
) -> PyResult<()> {
    let sub = sub_of(n, d1, nnz_m, &ints, &floats)?;
    let cells = omega.len();
    check(
        deff.len() == cells && kicks.len() == cells,
        "omega, deff and kicks: one per cell",
    )?;
    let s = rw(&mut chi, "chi", d1)?;
    let b = rw(&mut bar, "bar", d1)?;
    let kept = match &states {
        Some(a) => Some(ro(a, "states", cells * d1)?),
        None => None,
    };
    let go = rw(&mut grad_omega, "grad_omega", cells)?;
    let gd = rw(&mut grad_deff, "grad_deff", cells)?;
    py.allow_threads(|| {
        crate::pooled(|| {
            let mut ts = Vec::new();
            for k in (0..cells).rev() {
                let cell = Cell::new(&sub, omega[k], deff[k], dt, 1.0, true);
                // the cell's input (after its kick)
                let mut a: Vec<C> = if let Some(st) = kept {
                    st[k * d1..(k + 1) * d1].to_vec()
                } else {
                    let mut a = s.to_vec();
                    Cell::new(&sub, omega[k], deff[k], dt, -1.0, false).run(&sub, &mut a, None);
                    a
                };
                let (o, e) = cell.vjp(&sub, &a, b, &mut ts);
                go[k] = o;
                gd[k] = e;
                if kicks[k] != 0.0 {
                    kick(&mut a, &sub.pop, kicks[k], -1.0);
                    kick(b, &sub.pop, kicks[k], -1.0);
                }
                s.copy_from_slice(&a);
            }
        })
    });
    Ok(())
}

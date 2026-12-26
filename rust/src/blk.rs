//! The blockade fast mode's cells (`_blockade.Subspace.step`, `chebyshev`, `evolve`), native.
//!
//! Per cell: H_eff's coefficients at (Omega, Delta_eff) (`coefficients`), a Gershgorin interval
//! (`bounds`), and exp(-i H dt) by the Chebyshev series to |J_k| < 1e-13 (`chebyshev`, `series`,
//! `bessel_j`), each the torch code's formula. The gradient is reverse-mode through the
//! Chebyshev recurrence (the interval held fixed, as autograd sees it there), with the
//! coefficients' derivatives in (Omega, Delta_eff) carried forward as dual numbers, so a cell's
//! cotangents come out as two numbers, with no graph and no checkpointing. The states between
//! cells are stored when they fit, and otherwise rebuilt by the exact reverse step.
//!
//! Every pass over the subspace goes to threads in fixed chunks of rows (or entries), from
//! `PAR_ROWS` rows on: the coefficients' scatter-adds by output range (`Buckets`, each entry's
//! terms in the scatter's order), the interval, and each Chebyshev term in
//! one pass (the product, the recurrence's subtraction and the series' sum, `term_rows`; in
//! the reverse sweep the product and both updates of the cotangents, `back_rows`). Each entry
//! is one thread's, computed as one after another would, so the bits don't depend on the
//! thread count. The buffers are kept from cell to cell.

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

/// `coefficients`' outputs and intermediates, kept from cell to cell (no allocation a cell).
#[derive(Default)]
struct Coef<T> {
    d: Vec<T>,
    w: Vec<T>,
    inv1: Vec<T>,
    s2: Vec<T>,
    m: Vec<T>,
}

/// out[i] = f(i) for every i; with `par`, in fixed chunks across threads. Each entry is its
/// own computation, so the bits don't depend on `par` or on the thread count.
#[inline(always)]
fn fill<T: Send>(out: &mut [T], par: bool, f: impl Fn(usize) -> T + Sync) {
    if par {
        out.par_chunks_mut(CHUNK).enumerate().for_each(|(c, o)| {
            for (k, x) in o.iter_mut().enumerate() {
                *x = f(c * CHUNK + k);
            }
        });
    } else {
        for (i, x) in out.iter_mut().enumerate() {
            *x = f(i);
        }
    }
}

/// A scatter-add `out[target[k]] += term(k)` (k in order) in buckets: the outputs in ranges of
/// `BUCKET` entries, and each range's terms in their order (a stable counting sort by range).
/// A bucket's adds land in its own range, in cache, and each output gets its terms in the
/// scatter's order: the scatter's bits, whichever thread runs which bucket. `perm` gives the
/// bucketed order (source k of bucket b is perm[at[b] + i]); `tgt` the outputs, by range.
struct Buckets {
    at: Vec<usize>,
    perm: Vec<u32>,
    tgt: Vec<u32>,
}

/// Outputs per bucket: 2^14 entries (128 KiB of f64, 384 KiB of duals).
const BUCKET: usize = 1 << 14;

impl Buckets {
    /// From `targets` (term k's output, k = 0, 1, ...), each below `outputs`.
    fn new(targets: &[usize], outputs: usize, name: &str) -> PyResult<Buckets> {
        check(
            targets.iter().all(|&t| t < outputs),
            &format!("{name} must index within its output"),
        )?;
        check(
            targets.len() <= u32::MAX as usize && outputs <= u32::MAX as usize,
            "blockade: too many terms",
        )?;
        let nb = outputs.div_ceil(BUCKET);
        let mut at = vec![0usize; nb + 1];
        for &t in targets {
            at[t / BUCKET + 1] += 1;
        }
        for b in 0..nb {
            at[b + 1] += at[b];
        }
        let mut next = at.clone();
        let (mut perm, mut tgt) = (vec![0u32; targets.len()], vec![0u32; targets.len()]);
        for (k, &t) in targets.iter().enumerate() {
            let b = t / BUCKET;
            perm[next[b]] = k as u32;
            tgt[next[b]] = t as u32;
            next[b] += 1;
        }
        Ok(Buckets { at, perm, tgt })
    }

    /// `x` (one entry per term, in the terms' order) in the bucketed order.
    fn permuted<T: Copy>(&self, x: &[T]) -> Vec<T> {
        self.perm.iter().map(|&k| x[k as usize]).collect()
    }

    #[inline(always)]
    fn range(&self, b: usize) -> std::ops::Range<usize> {
        self.at[b]..self.at[b + 1]
    }
}

/// body(b, out's range b) for every bucket b (output ranges of `BUCKET`), on threads with
/// `par`.
#[inline(always)]
fn by_bucket<T: Send>(out: &mut [T], par: bool, body: impl Fn(usize, &mut [T]) + Sync) {
    if par {
        out.par_chunks_mut(BUCKET)
            .enumerate()
            .for_each(|(b, o)| body(b, o));
    } else {
        for (b, o) in out.chunks_mut(BUCKET).enumerate() {
            body(b, o);
        }
    }
}

/// Bucket b's terms of `bk`, in order: o[tgt[k] - b BUCKET] += add(k) (o is range b).
#[inline(always)]
fn add_terms<T: Num>(o: &mut [T], b: usize, bk: &Buckets, add: impl Fn(usize) -> T) {
    let lo = b * BUCKET;
    for k in bk.range(b) {
        let t = bk.tgt[k] as usize - lo;
        o[t] = o[t].add(add(k));
    }
}

// ------------------------------------------------------------------ the subspace

pub(crate) struct Sub {
    d1: usize,
    wq: Vec<f64>,
    vd: Vec<f64>,
    pop: Vec<f64>,
    s1de: Vec<f64>,
    s1w: Option<Vec<f64>>,
    s2_ex: Vec<usize>,
    s2_ey: Vec<usize>,
    s2_sx: Vec<f64>,
    s2_sy: Vec<f64>,
    s2_de: Vec<f64>,
    s2_dpop: Vec<f64>,
    s2w: Option<Vec<f64>>,
    nnz_m: usize,
    /// The coefficients' scatter-adds, bucketed: d's S1 terms (into rows, `s1a`), w's
    /// second-order terms (into entries, `h2_pos`), m's triples (`t_m`) and w's halves of m
    /// (`m_pos` then `m_pos_t` for each j: term 2j + side); with each term's inputs in the
    /// bucketed order (`h2`: e1 and e2; `t`: the S2 entry and t_w; `wm`: j).
    d_b: Buckets,
    h2_b: Buckets,
    h2_e: Vec<(u32, u32)>,
    t_b: Buckets,
    t_s2: Vec<u32>,
    t_w: Option<Vec<f64>>,
    wm_b: Buckets,
    wm_j: Vec<u32>,
    nnz: usize,
    crow: Vec<usize>,
    wdeg: Vec<f64>,
    /// H's off-diagonal, row by row: the SW entries (`crow`, `col`, valued w), then the drive's
    /// flips within P (`frow`, `fcol`, `fq`: the flip of atom fq to fcol, valued h * w_q;
    /// flips to the sentinel dropped: it stays 0).
    col: Vec<u32>,
    frow: Vec<usize>,
    fcol: Vec<u32>,
    fq: Vec<u8>,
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
    /// subspace (the matrix-vector product reads them unchecked), and every other index
    /// within the array it reads.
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
        check(n <= 255, "at most 255 atoms")?;
        let nnz = col.len();
        let dp = d1 - 1;
        let (mut frow, mut fcol, mut fq) = (vec![0usize], Vec::new(), Vec::new());
        for r in 0..d1 {
            for q in 0..n {
                let t = tab[q * d1 + r];
                if t as usize != dp && r != dp {
                    fcol.push(t);
                    fq.push(q as u8);
                }
            }
            frow.push(fcol.len());
        }
        let s1a = idx(ints[1], "s1a")?;
        let (h2_e1, h2_e2) = (idx(ints[2], "h2_e1")?, idx(ints[3], "h2_e2")?);
        let h2_pos = idx(ints[4], "h2_pos")?;
        let t_s2 = idx(ints[7], "t_s2")?;
        let t_m = idx(ints[8], "t_m")?;
        let (m_pos, m_pos_t) = (idx(ints[9], "m_pos")?, idx(ints[10], "m_pos_t")?);
        check(
            m_pos.len() == nnz_m && m_pos_t.len() == nnz_m,
            "m_pos and m_pos_t: one per third-order entry",
        )?;
        let s1de = need(3, "s1de")?;
        let s2_ex = idx(ints[5], "s2_ex")?;
        let (ns1, ns2, ns3) = (s1de.len(), s2_ex.len(), t_s2.len());
        check(s1a.len() == ns1, "s1a and s1de: one per S1 entry")?;
        check(
            h2_e1.len() == h2_pos.len()
                && h2_e2.len() == h2_pos.len()
                && h2_e1.iter().chain(&h2_e2).all(|&e| e < ns1),
            "h2_e1, h2_e2 and h2_pos: one per second-order path, within S1",
        )?;
        check(
            t_m.len() == ns3 && t_s2.iter().all(|&s| s < ns2),
            "t_s2 and t_m: one per triple, within S2",
        )?;
        let t_w = floats[10].map(|f| f.to_vec());
        check(
            t_w.as_ref().is_none_or(|w| w.len() == ns3),
            "t_w: one per triple",
        )?;
        let sides: Vec<usize> = m_pos
            .iter()
            .zip(&m_pos_t)
            .flat_map(|(&a, &b)| [a, b])
            .collect();
        let (d_b, h2_b) = (
            Buckets::new(&s1a, d1, "s1a")?,
            Buckets::new(&h2_pos, nnz, "h2_pos")?,
        );
        let (t_b, wm_b) = (
            Buckets::new(&t_m, nnz_m, "t_m")?,
            Buckets::new(&sides, nnz, "m_pos and m_pos_t")?,
        );
        let h2_pairs: Vec<(u32, u32)> = h2_e1
            .iter()
            .zip(&h2_e2)
            .map(|(&a, &b)| (a as u32, b as u32))
            .collect();
        let t_s2: Vec<u32> = t_s2.iter().map(|&s| s as u32).collect();
        let sub = Sub {
            d1,
            wq: need(0, "wq")?,
            vd: need(1, "vd")?,
            pop: need(2, "pop")?,
            s1de,
            s1w: floats[4].map(|f| f.to_vec()),
            s2_ex,
            s2_ey: idx(ints[6], "s2_ey")?,
            s2_sx: need(5, "s2_sx")?,
            s2_sy: need(6, "s2_sy")?,
            s2_de: need(7, "s2_de")?,
            s2_dpop: need(8, "s2_dpop")?,
            s2w: floats[9].map(|f| f.to_vec()),
            nnz_m,
            h2_e: h2_b.permuted(&h2_pairs),
            t_s2: t_b.permuted(&t_s2),
            t_w: t_w.map(|w| t_b.permuted(&w)),
            wm_j: wm_b.perm.iter().map(|&k| k >> 1).collect(),
            d_b,
            h2_b,
            t_b,
            wm_b,
            nnz,
            crow,
            wdeg: need(11, "wdeg")?,
            col,
            frow,
            fcol,
            fq,
        };
        check(
            sub.wq.len() == n && sub.vd.len() == d1 && sub.pop.len() == d1 && sub.wdeg.len() == d1,
            "wq [N], vd, pop and wdeg [d1]",
        )?;
        check(
            [&sub.s2_sx, &sub.s2_sy, &sub.s2_de, &sub.s2_dpop]
                .iter()
                .all(|a| a.len() == ns2)
                && sub.s2_ey.len() == ns2
                && sub.s2_ex.iter().chain(&sub.s2_ey).all(|&e| e < ns1),
            "the S2 arrays: one per S2 entry, within S1",
        )?;
        check(
            sub.s1w.as_ref().is_none_or(|w| w.len() == ns1)
                && sub.s2w.as_ref().is_none_or(|w| w.len() == ns2),
            "s1w and s2w: one per S1 entry and S2 entry",
        )?;
        Ok(sub)
    }

    /// Whether the per-entry loops go to threads (by the subspace's size alone).
    fn par(&self) -> bool {
        self.d1 >= PAR_ROWS
    }

    /// H_eff's diagonal [d1] and off-diagonal values [nnz] at (Omega, Delta_eff)
    /// (`Subspace.coefficients`) into c.d and c.w; with T = Du, their derivatives in h and
    /// Delta_eff too. Each entry sums its terms in the torch code's scatter order (`Buckets`).
    fn coefficients<T: Num>(&self, h: T, de: T, c: &mut Coef<T>) {
        let par = self.par();
        let hh = h.mul(h);
        c.inv1.resize(self.s1de.len(), T::default());
        fill(&mut c.inv1, par, |s| de.add(T::c(-self.s1de[s])).recip());
        let inv1 = &c.inv1;
        c.d.resize(self.d1, T::default());
        let d_term = |k: usize| {
            let s = self.d_b.perm[k] as usize;
            let mut sh = inv1[s];
            if let Some(w) = &self.s1w {
                sh = sh.scale(w[s] * w[s]);
            }
            hh.mul(sh)
        };
        by_bucket(&mut c.d, par, |b, o| {
            for (j, x) in o.iter_mut().enumerate() {
                let i = b * BUCKET + j;
                *x = T::c(self.vd[i]).add(de.scale(-self.pop[i]));
            }
            add_terms(o, b, &self.d_b, d_term);
        });
        let hhh = hh.mul(h);
        c.s2.resize(self.s2_ex.len(), T::default());
        fill(&mut c.s2, par, |s| {
            let num = inv1[self.s2_ex[s]]
                .scale(self.s2_sx[s])
                .add(inv1[self.s2_ey[s]].scale(self.s2_sy[s]));
            let den = de.scale(self.s2_dpop[s]).add(T::c(-self.s2_de[s]));
            let mut v = hhh.mul(num).mul(den.recip());
            if let Some(sw) = &self.s2w {
                v = v.scale(sw[s]);
            }
            v
        });
        let s2 = &c.s2;
        c.m.resize(self.nnz_m, T::default());
        let t_term = |k: usize| {
            let v = s2[self.t_s2[k] as usize];
            match &self.t_w {
                Some(tw) => v.scale(tw[k]),
                None => v,
            }
        };
        by_bucket(&mut c.m, par, |b, o| {
            o.fill(T::default());
            add_terms(o, b, &self.t_b, t_term);
        });
        let m = &c.m;
        let hh2 = hh.scale(0.5);
        c.w.resize(self.nnz, T::default());
        let h2_term = |k: usize| {
            let (e1, e2) = self.h2_e[k];
            let (e1, e2) = (e1 as usize, e2 as usize);
            let val = hh2.mul(inv1[e1].add(inv1[e2]));
            match &self.s1w {
                Some(sw) => val.scale(sw[e1] * sw[e2]),
                None => val,
            }
        };
        let m_term = |k: usize| m[self.wm_j[k] as usize].scale(0.5);
        by_bucket(&mut c.w, par, |b, o| {
            o.fill(T::default());
            add_terms(o, b, &self.h2_b, h2_term);
            add_terms(o, b, &self.wm_b, m_term);
        });
    }

    /// Gershgorin's interval (`Subspace.bounds`): rows in fixed chunks, each chunk's extremes
    /// in row order, then the chunks' in order.
    fn bounds(&self, om: f64, d: &[f64], w: &[f64]) -> (f64, f64) {
        let fold = |lo: usize, hi: usize| {
            let (mut a, mut b) = (f64::INFINITY, f64::NEG_INFINITY);
            for i in lo..hi {
                let mut r = 0.0;
                for e in self.crow[i]..self.crow[i + 1] {
                    r += w[e].abs();
                }
                r += (om / 2.0) * self.wdeg[i];
                a = a.min(d[i] - r);
                b = b.max(d[i] + r);
            }
            (a, b)
        };
        if !self.par() {
            return fold(0, self.d1);
        }
        let parts: Vec<(f64, f64)> = (0..self.d1.div_ceil(CHUNK))
            .into_par_iter()
            .map(|c| fold(c * CHUNK, ((c + 1) * CHUNK).min(self.d1)))
            .collect();
        parts
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &(x, y)| {
                (a.min(x), b.max(y))
            })
    }
}

/// Rows [lo, lo + len) of one Chebyshev term: x = s ((d - c) v + W v), W's SW entries then
/// its flips row by row (the torch code's one CSR, in its order), y the term's rows. With
/// `minus`, y holds T_{k-1}'s rows and becomes x - T_{k-1} (T_{k+1} = 2 A T_k - T_{k-1}, in
/// T_{k-1}'s place); then out += a y.
#[inline(always)]
fn term_rows(
    sub: &Sub,
    cell: &Cell,
    s: f64,
    v: &[C],
    lo: usize,
    y: &mut [C],
    minus: bool,
    out: &mut [C],
    a: C,
) {
    let (d, w, hw, c) = (&cell.d, &cell.w, &cell.hw, cell.c);
    for (k, (yk, ok)) in y.iter_mut().zip(out.iter_mut()).enumerate() {
        let i = lo + k;
        let di = d[i] - c;
        let (mut re, mut im) = (di * v[i].re, di * v[i].im);
        unsafe {
            for e in *sub.crow.get_unchecked(i)..*sub.crow.get_unchecked(i + 1) {
                let x = *v.get_unchecked(*sub.col.get_unchecked(e) as usize);
                let av = *w.get_unchecked(e);
                re += av * x.re;
                im += av * x.im;
            }
            for f in *sub.frow.get_unchecked(i)..*sub.frow.get_unchecked(i + 1) {
                let x = *v.get_unchecked(*sub.fcol.get_unchecked(f) as usize);
                let av = *hw.get_unchecked(*sub.fq.get_unchecked(f) as usize);
                re += av * x.re;
                im += av * x.im;
            }
        }
        let mut t = C {
            re: re * s,
            im: im * s,
        };
        if minus {
            t.re -= yk.re;
            t.im -= yk.im;
        }
        *yk = t;
        *ok = cadd(*ok, cmul(a, t));
    }
}

/// One chunk of rows' cotangents in the reverse sweep: of the diagonal (`gd`, from row lo),
/// of the SW entries (`gs`, from entry crow[lo]) and of the flips (`gf`, from frow[lo]).
struct Grads<'a> {
    gd: &'a mut [f64],
    gs: &'a mut [f64],
    gf: &'a mut [f64],
}

/// Rows of the reverse recurrence's product for term k (`Cell::vjp`): x = s ((d - c) t +
/// W t) for t = T̄_k, into T̄_{k-1} (`up`); T̄_{k-2} -= T̄_k (`down`, k >= 2); and the
/// cotangents of the diagonal and of W's entries (`g`).
#[inline(always)]
fn back_rows(
    sub: &Sub,
    cell: &Cell,
    m: f64,
    tbk: &[C],
    prev: &[C],
    lo: usize,
    up: &mut [C],
    down: Option<&mut [C]>,
    g: Grads<'_>,
) {
    let s = m / cell.r;
    let (es0, ef0) = (sub.crow[lo], sub.frow[lo]);
    for (j, o) in up.iter_mut().enumerate() {
        let i = lo + j;
        let (t, p) = (tbk[i], prev[i]);
        g.gd[j] += m * (t.re * p.re + t.im * p.im);
        let di = cell.d[i] - cell.c;
        let (mut re, mut im) = (di * t.re, di * t.im);
        for e in sub.crow[i]..sub.crow[i + 1] {
            let col = sub.col[e] as usize;
            let (x, q) = (tbk[col], prev[col]);
            re += cell.w[e] * x.re;
            im += cell.w[e] * x.im;
            g.gs[e - es0] += m * (t.re * q.re + t.im * q.im);
        }
        for f in sub.frow[i]..sub.frow[i + 1] {
            let col = sub.fcol[f] as usize;
            let (x, q) = (tbk[col], prev[col]);
            let a = cell.hw[sub.fq[f] as usize];
            re += a * x.re;
            im += a * x.im;
            g.gf[f - ef0] += m * (t.re * q.re + t.im * q.im);
        }
        *o = cadd(
            *o,
            C {
                re: re * s,
                im: im * s,
            },
        );
    }
    if let Some(dn) = down {
        for (j, x) in dn.iter_mut().enumerate() {
            let y = tbk[lo + j];
            x.re -= y.re;
            x.im -= y.im;
        }
    }
}

/// The row passes, compiled per instruction set (the crate is built for the baseline CPU):
/// each leaf inlines its pass. No FMA contraction and no reordered sums, so every leaf gives
/// the same bits.
#[derive(Clone, Copy)]
struct Kern {
    term_rows: unsafe fn(&Sub, &Cell, f64, &[C], usize, &mut [C], bool, &mut [C], C),
    back_rows:
        unsafe fn(&Sub, &Cell, f64, &[C], &[C], usize, &mut [C], Option<&mut [C]>, Grads<'_>),
}

macro_rules! blk_kern {
    ($modname:ident $(, $feat:literal)?) => {
        mod $modname {
            use super::*;
            $(#[target_feature(enable = $feat)])?
            unsafe fn term_rows(sub: &Sub, cell: &Cell, s: f64, v: &[C], lo: usize, y: &mut [C], minus: bool, out: &mut [C], a: C) {
                super::term_rows(sub, cell, s, v, lo, y, minus, out, a)
            }
            $(#[target_feature(enable = $feat)])?
            unsafe fn back_rows(sub: &Sub, cell: &Cell, m: f64, tbk: &[C], prev: &[C], lo: usize, up: &mut [C], down: Option<&mut [C]>, g: Grads<'_>) {
                super::back_rows(sub, cell, m, tbk, prev, lo, up, down, g)
            }
            pub(super) const KERN: Kern = Kern { term_rows, back_rows };
        }
    };
}
blk_kern!(b_scalar);
#[cfg(target_arch = "x86_64")]
blk_kern!(b_avx2, "avx2,fma");

/// The leaf for the CPU. An AVX-512 build of the row passes gained nothing on Ice Lake in
/// forward runs and was slower in gradients (notes/rust-step5), so AVX-512 CPUs run AVX2's.
fn kern() -> &'static Kern {
    match super::isa() {
        #[cfg(target_arch = "x86_64")]
        super::Isa::Avx2 | super::Isa::Avx512 => &b_avx2::KERN,
        super::Isa::Scalar => &b_scalar::KERN,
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

/// One cell's operator: H's values, its interval and its series; its buffers are kept from
/// cell to cell (`set`).
#[derive(Default)]
struct Cell {
    d: Vec<f64>,
    w: Vec<f64>,
    /// h * w_q by atom: the flips' values
    hw: Vec<f64>,
    c: f64,
    r: f64,
    alpha: Vec<C>,
    phase: C,
    coef: Coef<f64>,
    /// with duals: d's and w's derivatives too (`coef_du.d`, `coef_du.w`)
    coef_du: Coef<Du>,
}

/// The vectors a cell's run and its vector-Jacobian product use, kept from cell to cell.
struct Work {
    kn: &'static Kern,
    t0: Vec<C>,
    t1: Vec<C>,
    out: Vec<C>,
    psi: Vec<C>,
    ybar: Vec<C>,
    /// the run's T_k(A) psi (vjp) and their cotangents
    ts: Vec<Vec<C>>,
    tb: Vec<Vec<C>>,
    gd: Vec<f64>,
    gs: Vec<f64>,
    gf: Vec<f64>,
}

impl Work {
    fn new() -> Work {
        Work {
            kn: kern(),
            t0: Vec::new(),
            t1: Vec::new(),
            out: Vec::new(),
            psi: Vec::new(),
            ybar: Vec::new(),
            ts: Vec::new(),
            tb: Vec::new(),
            gd: Vec::new(),
            gs: Vec::new(),
            gf: Vec::new(),
        }
    }
}

/// v[i] = src's copy, reusing v's place when it has one.
fn keep_at(v: &mut Vec<Vec<C>>, i: usize, src: &[C]) {
    if i < v.len() {
        v[i].clear();
        v[i].extend_from_slice(src);
    } else {
        v.push(src.to_vec());
    }
}

impl Cell {
    fn set(&mut self, sub: &Sub, om: f64, de: f64, dt: f64, sign: f64, duals: bool) {
        let par = sub.par();
        if duals {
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
                &mut self.coef_du,
            );
            let (dd, wd) = (&self.coef_du.d, &self.coef_du.w);
            self.d.resize(dd.len(), 0.0);
            fill(&mut self.d, par, |i| dd[i].v);
            self.w.resize(wd.len(), 0.0);
            fill(&mut self.w, par, |e| wd[e].v);
        } else {
            sub.coefficients(om / 2.0, de, &mut self.coef);
            std::mem::swap(&mut self.d, &mut self.coef.d);
            std::mem::swap(&mut self.w, &mut self.coef.w);
        }
        let (lo, hi) = sub.bounds(om, &self.d, &self.w);
        let c = 0.5 * (hi + lo);
        let r = 0.5 * (hi - lo) + 1e-9;
        let (j, last) = series(r * dt);
        let mi = [
            C { re: 1.0, im: 0.0 },
            C { re: 0.0, im: -sign },
            C { re: -1.0, im: 0.0 },
            C { re: 0.0, im: sign },
        ];
        self.hw.clear();
        self.hw.extend(sub.wq.iter().map(|&q| om / 2.0 * q));
        self.alpha.clear();
        self.alpha.extend((0..=last).map(|k| {
            if k == 0 {
                C { re: j[0], im: 0.0 }
            } else {
                let m = mi[k % 4];
                C {
                    re: 2.0 * m.re * j[k],
                    im: 2.0 * m.im * j[k],
                }
            }
        }));
        let a = -sign * c * dt;
        self.c = c;
        self.r = r;
        self.phase = C {
            re: a.cos(),
            im: a.sin(),
        };
    }

    /// One Chebyshev term (`term_rows`) over every row, in fixed chunks across threads.
    fn term(
        &self,
        kn: &Kern,
        sub: &Sub,
        v: &[C],
        y: &mut [C],
        minus: bool,
        scale: f64,
        out: &mut [C],
        a: C,
    ) {
        let s = scale / self.r;
        if sub.par() {
            y.par_chunks_mut(CHUNK)
                .zip(out.par_chunks_mut(CHUNK))
                .enumerate()
                .for_each(|(k, (yc, oc))| unsafe {
                    (kn.term_rows)(sub, self, s, v, k * CHUNK, yc, minus, oc, a)
                });
        } else {
            unsafe { (kn.term_rows)(sub, self, s, v, 0, y, minus, out, a) };
        }
    }

    /// psi <- phase * sum_k alpha_k T_k(A) psi, A = (H - c) / r; with `keep`, the T_k(A) psi
    /// are left in w.ts.
    fn run(&self, sub: &Sub, psi: &mut [C], keep: bool, w: &mut Work) {
        let (d1, par) = (psi.len(), sub.par());
        let last = self.alpha.len() - 1;
        let kn = w.kn;
        let Work {
            t0, t1, out, ts, ..
        } = w;
        out.resize(d1, C::default());
        t0.resize(d1, C::default());
        t1.resize(d1, C::default());
        let a0 = self.alpha[0];
        fill(out, par, |i| cmul(psi[i], a0));
        t0.copy_from_slice(psi);
        self.term(kn, sub, t0, t1, false, 1.0, out, self.alpha[1]);
        if keep {
            keep_at(ts, 0, t0);
            keep_at(ts, 1, t1);
        }
        for k in 2..=last {
            // T_k into T_{k-2}'s place, then the two swap: t0 = T_{k-1}, t1 = T_k
            self.term(kn, sub, t1, t0, true, 2.0, out, self.alpha[k]);
            if keep {
                keep_at(ts, k, t0);
            }
            std::mem::swap(t0, t1);
        }
        let ph = self.phase;
        fill(psi, par, |i| cmul(out[i], ph));
    }

    /// The cell's vector-Jacobian product: given its input `a` and the cotangent `bar` of its
    /// output, `bar` becomes a's cotangent; returns the cotangents of (Omega, Delta_eff).
    fn vjp(&self, sub: &Sub, a: &[C], bar: &mut [C], w: &mut Work) -> (f64, f64) {
        let (d1, par) = (a.len(), sub.par());
        let mut psi = std::mem::take(&mut w.psi);
        psi.clear();
        psi.extend_from_slice(a);
        self.run(sub, &mut psi, true, w);
        w.psi = psi;
        let last = self.alpha.len() - 1;
        let ph = conj(self.phase);
        w.ybar.resize(d1, C::default());
        fill(&mut w.ybar, par, |i| cmul(ph, bar[i]));
        while w.tb.len() <= last {
            w.tb.push(Vec::new());
        }
        let ybar = &w.ybar;
        for k in 0..=last {
            let ak = conj(self.alpha[k]);
            w.tb[k].resize(d1, C::default());
            fill(&mut w.tb[k], par, |i| cmul(ak, ybar[i]));
        }
        // dL/dH by entry (times r): the diagonal and the combined CSR's entries
        w.gd.clear();
        w.gd.resize(d1, 0.0);
        w.gs.clear();
        w.gs.resize(sub.col.len(), 0.0);
        w.gf.clear();
        w.gf.resize(sub.fcol.len(), 0.0);
        for k in (1..=last).rev() {
            let m = if k >= 2 { 2.0 } else { 1.0 };
            let (head, tail) = w.tb.split_at_mut(k);
            let tbk = &tail[0];
            let (up, mut down) = if k >= 2 {
                let (h2, h1) = head.split_at_mut(k - 1);
                (&mut h1[0][..d1], Some(&mut h2[k - 2][..d1]))
            } else {
                (&mut head[0][..d1], None)
            };
            let prev = &w.ts[k - 1];
            if par {
                // split rows, and the matching ranges of gd, gs and gf
                let mut parts = Vec::with_capacity(d1.div_ceil(CHUNK));
                let mut up_rest = up;
                let (mut gd_rest, mut gs_rest, mut gf_rest) =
                    (&mut w.gd[..], &mut w.gs[..], &mut w.gf[..]);
                let mut dn_rest = down.take();
                let mut lo = 0;
                while lo < d1 {
                    let hi = (lo + CHUNK).min(d1);
                    let (u, ur) = std::mem::take(&mut up_rest).split_at_mut(hi - lo);
                    let (gd, gdr) = std::mem::take(&mut gd_rest).split_at_mut(hi - lo);
                    let ns = sub.crow[hi] - sub.crow[lo];
                    let (gs, gsr) = std::mem::take(&mut gs_rest).split_at_mut(ns);
                    let nf = sub.frow[hi] - sub.frow[lo];
                    let (gf, gfr) = std::mem::take(&mut gf_rest).split_at_mut(nf);
                    let dn = match dn_rest.take() {
                        Some(x) => {
                            let (dd, dr) = x.split_at_mut(hi - lo);
                            dn_rest = Some(dr);
                            Some(dd)
                        }
                        None => None,
                    };
                    parts.push((lo, u, dn, Grads { gd, gs, gf }));
                    up_rest = ur;
                    gd_rest = gdr;
                    gs_rest = gsr;
                    gf_rest = gfr;
                    lo = hi;
                }
                let kn = w.kn;
                parts.into_par_iter().for_each(|(lo, u, dn, g)| unsafe {
                    (kn.back_rows)(sub, self, m, tbk, prev, lo, u, dn, g)
                });
            } else {
                let g = Grads {
                    gd: &mut w.gd,
                    gs: &mut w.gs,
                    gf: &mut w.gf,
                };
                unsafe { (w.kn.back_rows)(sub, self, m, tbk, prev, 0, up, down, g) };
            }
        }
        bar.copy_from_slice(&w.tb[0][..d1]);
        // H = h D + diag(d) + W, A = (H - c) / r; d, w depend on (h, Delta_eff); h = Omega / 2
        let (dd, wd) = (&self.coef_du.d, &self.coef_du.w);
        let (gd, gs, gf) = (&w.gd, &w.gs, &w.gf);
        let (mut dh, mut dde) = (0.0, 0.0);
        for i in 0..d1 {
            dh += gd[i] * dd[i].h;
            dde += gd[i] * dd[i].d;
        }
        // W's entries row by row, the SW entries then the flips (the torch code's CSR order)
        for i in 0..d1 {
            for e in sub.crow[i]..sub.crow[i + 1] {
                dh += gs[e] * wd[e].h;
                dde += gs[e] * wd[e].d;
            }
            for f in sub.frow[i]..sub.frow[i + 1] {
                dh += gf[f] * sub.wq[sub.fq[f] as usize];
            }
        }
        let inv = 1.0 / self.r;
        (0.5 * dh * inv, dde * inv)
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
            let (mut cell, mut w) = (Cell::default(), Work::new());
            for k in 0..cells {
                if kicks[k] != 0.0 {
                    kick(v, &sub.pop, kicks[k], 1.0);
                }
                if let Some(s) = st.as_deref_mut() {
                    s[k * d1..(k + 1) * d1].copy_from_slice(v);
                }
                cell.set(&sub, omega[k], deff[k], dt, 1.0, false);
                cell.run(&sub, v, false, &mut w);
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
            let (mut cell, mut back, mut w) = (Cell::default(), Cell::default(), Work::new());
            let mut a: Vec<C> = Vec::with_capacity(d1);
            for k in (0..cells).rev() {
                cell.set(&sub, omega[k], deff[k], dt, 1.0, true);
                // the cell's input (after its kick)
                a.clear();
                if let Some(st) = kept {
                    a.extend_from_slice(&st[k * d1..(k + 1) * d1]);
                } else {
                    a.extend_from_slice(s);
                    back.set(&sub, omega[k], deff[k], dt, -1.0, false);
                    back.run(&sub, &mut a, false, &mut w);
                }
                let (o, e) = cell.vjp(&sub, &a, b, &mut w);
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

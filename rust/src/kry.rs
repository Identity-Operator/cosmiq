//! `krylov`, natively: a whole run's cells, each exp(-i·H·dt)·ψ by Lanczos for every row, in
//! one call. The algorithm is `_krylov.evolve_krylov`'s, step for step: per cell, every row's
//! Lanczos stops at the first dimension m whose a posteriori estimate β₀·β_m·|[e^{-i·h·T_m}·e₁]_m|
//! (Saad 1992) is within the piece's share of `tol`; a cell some row can't resolve within
//! `m_max` is split into twice the pieces (all rows), up to `max_pieces`; after a cell that
//! needed few vectors the next starts from half the pieces. The estimate summed over pieces and
//! cells (each piece's largest row), the exponentials and each cell's pieces come back.
//!
//! First principles. A cell's H = Σᵢ hᵢ + diag(V) has one laser phase φ for every atom (per row
//! and cell), so H = P·H_r·P^H exactly, with P = diag(e^{iφ·|x|}) (|x| the excitation count) and
//! H_r real symmetric: V(x) - Σᵢ Δᵢxᵢ on the diagonal, Ωᵢ/2 on every single flip (as `dense_eig`
//! says). Lanczos on (H, ψ) and on (H_r, P^H·ψ) build the same α, β and coefficients in exact
//! arithmetic, the basis vectors differing by P. So the state is held in the frame of the
//! current cell's φ (one pass when φ changes, none when it doesn't), and H_r·w is a real matrix
//! on complex vectors: (re, im) pairs scaled by real numbers, half the arithmetic of the
//! complex flips, and plain streams of f64 for the vector units.
//!
//! H_r·w is a gather: out[x] = d[x]·w[x] + Σᵢ (Ωᵢ/2)·w[x ⊕ bitᵢ], atom by atom in `_krylov`'s
//! order. Each output amplitude is computed by one thread from read-only inputs, so the apply
//! has no reduction at all. The inner products and norms are sums over fixed chunks of `CH`
//! amplitudes (four fixed partial sums each, `dense_eig::dot`), then the chunks' sums in chunk
//! order: the same bits whatever the thread count, and whether a row's chunks run in parallel
//! (rows of at least `PAR` amplitudes) or not. Rows run in parallel with each other; they share
//! only the pieces count, decided after every row's piece.
//!
//! The tridiagonal's exponential e^{-i·h·T}·e₁ is computed so that its last entry, which the
//! estimate reads, is accurate relative to its own size (`tri_exp`): torch's eigh gives it to
//! about eps in absolute terms only, a relative noise of 1e-4 or more at a stop. So the estimate
//! is the torch path's quantity without that noise. No fused multiply-add is used anywhere
//! (Rust never contracts a*b+c), so the portable and AVX2 leaves give the same bits.
//! State layout: complex128 as (re, im) f64 pairs, row-major [B, D], atom i is bit N-1-i.

use numpy::{PyReadonlyArrayDyn, PyReadwriteArrayDyn};
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use rayon::prelude::*;

use crate::C;
use crate::arr::{check, ro, ro_all, rw};
use crate::dense_eig::{Eig, dot, ql, rotate_n, rotate_t};

/// Amplitudes per chunk: the unit of every pass and of every partial sum.
const CH: usize = 1 << 12;
/// A row of at least this many amplitudes runs each pass over its chunks in parallel.
const PAR: usize = 1 << 14;
/// The largest Krylov dimension the call takes (QL's rotations index rows as u8).
const M_LIMIT: usize = 64;
/// The most atoms the call takes.
const N_LIMIT: usize = 30;
/// The most Taylor substeps of a tridiagonal's exponential (`tri_exp`).
const Q_MAX: usize = 256;

// ------------------------------------------------------------------ the chunk passes

/// The cell's diagonal for one row, each value twice (re, im): Σ_t (-Δ_t)·s_t(x) by
/// `_hamiltonian.bit_sum`'s doubling (the last atom first), then + V(x).
#[inline(always)]
fn diag_row(dg: &mut [f64], de: &[f64], v: &[f64], tmp: &mut [f64]) {
    let n = de.len();
    let d = 1usize << n;
    tmp[0] = 0.0;
    let mut size = 1;
    for t in (0..n).rev() {
        let w = -de[t];
        let (lo, hi) = tmp.split_at_mut(size);
        for (h, l) in hi[..size].iter_mut().zip(lo.iter()) {
            *h = *l + w;
        }
        size *= 2;
    }
    for x in 0..d {
        let value = tmp[x] + v[x];
        dg[2 * x] = value;
        dg[2 * x + 1] = value;
    }
}

/// x[t] *= e^{iθ·|x0 + t|} on a chunk, `table[k]` = (cos kθ, sin kθ).
#[inline(always)]
fn frame(x: &mut [f64], x0: usize, table: &[(f64, f64)]) {
    for (t, p) in x.chunks_exact_mut(2).enumerate() {
        let (c, s) = table[(x0 + t).count_ones() as usize];
        let (re, im) = (p[0], p[1]);
        p[0] = re * c - im * s;
        p[1] = re * s + im * c;
    }
}

/// Σ x² over a chunk.
#[inline(always)]
fn sq(x: &[f64]) -> f64 {
    dot(x, x)
}

/// o = x / scale on a chunk (the first basis vector).
#[inline(always)]
fn start(o: &mut [f64], x: &[f64], scale: f64) {
    for (a, b) in o.iter_mut().zip(x) {
        *a = *b / scale;
    }
}

/// o = H_r·v - β_prev·v_prev on the chunk of amplitudes x0.., and Σ v·o over it.
#[inline(always)]
fn pass_a(
    o: &mut [f64],
    x0: usize,
    v: &[f64],
    prev: Option<&[f64]>,
    beta_prev: f64,
    dg: &[f64],
    om: &[f64],
) -> f64 {
    let n = om.len();
    let len = o.len() / 2;
    let (a0, a1) = (2 * x0, 2 * (x0 + len));
    let vc = &v[a0..a1];
    for ((y, &w), &g) in o.iter_mut().zip(vc).zip(&dg[a0..a1]) {
        *y = g * w;
    }
    for (i, &c) in om.iter().enumerate() {
        let m = 1usize << (n - 1 - i);
        if m >= len {
            // the partner amplitudes are the whole chunk x0 ⊕ m
            let p = 2 * (x0 ^ m);
            for (y, &w) in o.iter_mut().zip(&v[p..p + 2 * len]) {
                *y += c * w;
            }
        } else {
            let w2 = 2 * m;
            for (ob, vb) in o.chunks_exact_mut(2 * w2).zip(vc.chunks_exact(2 * w2)) {
                let (olo, ohi) = ob.split_at_mut(w2);
                let (vlo, vhi) = vb.split_at(w2);
                for (y, &w) in olo.iter_mut().zip(vhi) {
                    *y += c * w;
                }
                for (y, &w) in ohi.iter_mut().zip(vlo) {
                    *y += c * w;
                }
            }
        }
    }
    if let Some(p) = prev {
        for (y, &w) in o.iter_mut().zip(&p[a0..a1]) {
            *y -= beta_prev * w;
        }
    }
    dot(vc, o)
}

/// o -= α·v on the chunk, and Σ o² over it.
#[inline(always)]
fn pass_b(o: &mut [f64], v: &[f64], alpha: f64) -> f64 {
    for (y, &w) in o.iter_mut().zip(v) {
        *y -= alpha * w;
    }
    dot(o, o)
}

/// o *= s on the chunk.
#[inline(always)]
fn pass_c(o: &mut [f64], s: f64) {
    for y in o.iter_mut() {
        *y *= s;
    }
}

/// o = Σ_k w_k·v_k on the chunk of amplitudes x0.., the k-th basis vector at `basis[k·2D..]`.
#[inline(always)]
fn combine(o: &mut [f64], x0: usize, basis: &[f64], d: usize, wr: &[f64], wi: &[f64]) {
    let len = o.len() / 2;
    o.fill(0.0);
    for (k, (&a, &b)) in wr.iter().zip(wi).enumerate() {
        let base = 2 * (k * d + x0);
        let vk = &basis[base..base + 2 * len];
        for (y, w) in o.chunks_exact_mut(2).zip(vk.chunks_exact(2)) {
            y[0] += a * w[0] - b * w[1];
            y[1] += a * w[1] + b * w[0];
        }
    }
}

// ------------------------------------------------------------------ per-ISA leaves

#[derive(Clone, Copy)]
struct Kern {
    diag_row: unsafe fn(&mut [f64], &[f64], &[f64], &mut [f64]),
    frame: unsafe fn(&mut [f64], usize, &[(f64, f64)]),
    sq: unsafe fn(&[f64]) -> f64,
    start: unsafe fn(&mut [f64], &[f64], f64),
    pass_a: unsafe fn(&mut [f64], usize, &[f64], Option<&[f64]>, f64, &[f64], &[f64]) -> f64,
    pass_b: unsafe fn(&mut [f64], &[f64], f64) -> f64,
    pass_c: unsafe fn(&mut [f64], f64),
    combine: unsafe fn(&mut [f64], usize, &[f64], usize, &[f64], &[f64]),
}

/// Each pass compiled per ISA: the leaf inlines everything it does.
macro_rules! kry_kern {
    ($modname:ident $(, $feat:literal)?) => {
        mod $modname {
            use super::*;
            $(#[target_feature(enable = $feat)])?
            unsafe fn diag_row(g: &mut [f64], de: &[f64], v: &[f64], t: &mut [f64]) {
                super::diag_row(g, de, v, t)
            }
            $(#[target_feature(enable = $feat)])?
            unsafe fn frame(x: &mut [f64], x0: usize, t: &[(f64, f64)]) {
                super::frame(x, x0, t)
            }
            $(#[target_feature(enable = $feat)])?
            unsafe fn sq(x: &[f64]) -> f64 {
                super::sq(x)
            }
            $(#[target_feature(enable = $feat)])?
            unsafe fn start(o: &mut [f64], x: &[f64], s: f64) {
                super::start(o, x, s)
            }
            $(#[target_feature(enable = $feat)])?
            unsafe fn pass_a(o: &mut [f64], x0: usize, v: &[f64], p: Option<&[f64]>, b: f64, g: &[f64], om: &[f64]) -> f64 {
                super::pass_a(o, x0, v, p, b, g, om)
            }
            $(#[target_feature(enable = $feat)])?
            unsafe fn pass_b(o: &mut [f64], v: &[f64], a: f64) -> f64 {
                super::pass_b(o, v, a)
            }
            $(#[target_feature(enable = $feat)])?
            unsafe fn pass_c(o: &mut [f64], s: f64) {
                super::pass_c(o, s)
            }
            $(#[target_feature(enable = $feat)])?
            unsafe fn combine(o: &mut [f64], x0: usize, b: &[f64], d: usize, wr: &[f64], wi: &[f64]) {
                super::combine(o, x0, b, d, wr, wi)
            }
            pub(super) const KERN: Kern = Kern { diag_row, frame, sq, start, pass_a, pass_b, pass_c, combine };
        }
    };
}
kry_kern!(k_scalar);
#[cfg(target_arch = "x86_64")]
kry_kern!(k_avx2, "avx2,fma");

fn kern() -> &'static Kern {
    match crate::isa() {
        // No AVX-512 leaf here: the AVX2 table (as dense's), the same bits as the others.
        #[cfg(target_arch = "x86_64")]
        crate::Isa::Avx2 | crate::Isa::Avx512 => &k_avx2::KERN,
        crate::Isa::Scalar => &k_scalar::KERN,
    }
}

// ------------------------------------------------------------------ one row

/// `f(x0, chunk)` over a row's chunks of `CH` amplitudes (in parallel when `par`), each
/// chunk's value into `parts`; their sum in chunk order.
fn over<F>(o: &mut [f64], parts: &mut [f64], par: bool, f: F) -> f64
where
    F: Fn(usize, &mut [f64]) -> f64 + Send + Sync,
{
    if par {
        o.par_chunks_mut(2 * CH)
            .zip(parts.par_iter_mut())
            .enumerate()
            .for_each(|(c, (oc, p))| *p = f(c * CH, oc));
    } else {
        for (c, (oc, p)) in o.chunks_mut(2 * CH).zip(parts.iter_mut()).enumerate() {
            *p = f(c * CH, oc);
        }
    }
    parts.iter().fold(0.0, |s, &p| s + p)
}

/// e^{-i·h·T}·e₁ for the tridiagonal T (diagonal `alpha`, off-diagonal `beta`, one shorter)
/// into (re, im); false if T or h is not finite, or QL did not converge.
///
/// Why not only the eigendecomposition `_krylov` takes: its entries are accurate to about eps
/// in absolute terms, and the estimate reads the last one, about 1e-12 at a stop, so the
/// estimate would carry a relative rounding noise of 1e-4 or more. With σ the centre of T's
/// Gershgorin interval and w = h·(its half-width), q = ⌈2w⌉ substeps of the Taylor polynomial
/// of -i·(h/q)·(T - σ) (each of norm at most 1/2), to degree m + 20, give every entry to a few
/// eps relative to its own size where the entries decay along the band (the regime where
/// Lanczos stops): no term there is cancelled by a larger one. Then the phase e^{-i·h·σ}.
/// Past `Q_MAX` substeps (h·‖T‖ far beyond what m <= 64 vectors resolve) it falls back on the
/// eigendecomposition (`dense_eig`'s implicit QL: Z·e^{-i·h·Λ}·Z^T·e₁), as torch's eigh does.
fn tri_exp(alpha: &[f64], beta: &[f64], h: f64, re: &mut [f64], im: &mut [f64]) -> bool {
    let m = alpha.len();
    if !(h.is_finite() && alpha.iter().chain(beta).all(|x| x.is_finite())) {
        return false;
    }
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for i in 0..m {
        let below = if i > 0 { beta[i - 1].abs() } else { 0.0 };
        let above = if i + 1 < m { beta[i].abs() } else { 0.0 };
        lo = lo.min(alpha[i] - below - above);
        hi = hi.max(alpha[i] + below + above);
    }
    let sigma = 0.5 * (lo + hi);
    let q = (h.abs() * (hi - lo)).ceil().max(1.0);
    if q <= Q_MAX as f64 {
        taylor(alpha, beta, sigma, h / q, q as usize, re, im);
        let (s, c) = (-h * sigma).sin_cos();
        for (a, b) in re.iter_mut().zip(im.iter_mut()) {
            let (x, y) = (*a, *b);
            *a = x * c - y * s;
            *b = x * s + y * c;
        }
        return true;
    }
    // rare (a cell far too long for its vectors), so its buffers are made here
    let mut eig = Eig::new(m);
    eig.lam[..m].copy_from_slice(alpha);
    eig.e[..m - 1].copy_from_slice(beta);
    eig.e[m - 1] = 0.0;
    if !ql(&mut eig) {
        return false;
    }
    re.fill(0.0);
    im.fill(0.0);
    re[0] = 1.0;
    rotate_t(&eig, re, im);
    for k in 0..m {
        let (s, c) = (-h * eig.lam[k]).sin_cos();
        let z = re[k];
        re[k] = z * c;
        im[k] = z * s;
    }
    rotate_n(&eig, re, im);
    true
}

/// (re, im) = (e^{-i·c·(T - σ)})^q·e₁, each factor its Taylor polynomial to degree m + 20.
fn taylor(
    alpha: &[f64],
    beta: &[f64],
    sigma: f64,
    c: f64,
    q: usize,
    re: &mut [f64],
    im: &mut [f64],
) {
    let m = alpha.len();
    let mut a = [0.0f64; M_LIMIT];
    for (x, &y) in a.iter_mut().zip(alpha) {
        *x = y - sigma;
    }
    let (mut tr, mut ti) = ([0.0f64; M_LIMIT], [0.0f64; M_LIMIT]);
    let (mut sr, mut si) = ([0.0f64; M_LIMIT], [0.0f64; M_LIMIT]);
    re.fill(0.0);
    im.fill(0.0);
    re[0] = 1.0;
    for _ in 0..q {
        tr[..m].copy_from_slice(re);
        ti[..m].copy_from_slice(im);
        for k in 1..=m + 20 {
            // t <- -i·c·(T - σ)·t / k
            for i in 0..m {
                let (mut xr, mut xi) = (a[i] * tr[i], a[i] * ti[i]);
                if i > 0 {
                    xr += beta[i - 1] * tr[i - 1];
                    xi += beta[i - 1] * ti[i - 1];
                }
                if i + 1 < m {
                    xr += beta[i] * tr[i + 1];
                    xi += beta[i] * ti[i + 1];
                }
                sr[i] = xr;
                si[i] = xi;
            }
            let f = c / k as f64;
            for i in 0..m {
                tr[i] = f * si[i];
                ti[i] = -(f * sr[i]);
                re[i] += tr[i];
                im[i] += ti[i];
            }
        }
    }
}

/// A row's state and buffers for the whole run.
struct Row {
    /// the cell's start state, in the frame of `phi` (2D f64)
    psi: Vec<f64>,
    /// the pieces' state (2D)
    cur: Vec<f64>,
    /// the cell's diagonal, each value twice (2D)
    dg: Vec<f64>,
    /// `_hamiltonian.bit_sum`'s table (D)
    tmp: Vec<f64>,
    /// m_max + 1 vectors of 2D
    basis: Vec<f64>,
    alpha: Vec<f64>,
    beta: Vec<f64>,
    re: Vec<f64>,
    im: Vec<f64>,
    parts: Vec<f64>,
    phi: f64,
}

impl Row {
    fn new(x: &[C], m_max: usize) -> Self {
        let d = x.len();
        let mut psi = vec![0.0; 2 * d];
        for (p, z) in psi.chunks_exact_mut(2).zip(x) {
            p[0] = z.re;
            p[1] = z.im;
        }
        Row {
            psi,
            cur: vec![0.0; 2 * d],
            dg: vec![0.0; 2 * d],
            tmp: vec![0.0; d],
            basis: vec![0.0; (m_max + 1) * 2 * d],
            alpha: vec![0.0; m_max],
            beta: vec![0.0; m_max],
            re: vec![0.0; m_max],
            im: vec![0.0; m_max],
            parts: vec![0.0; d.div_ceil(CH)],
            phi: 0.0,
        }
    }

    /// The state times e^{iθ·|x|}.
    fn rotate(&mut self, kn: &Kern, theta: f64, n: usize) {
        let table: Vec<(f64, f64)> = (0..=n)
            .map(|k| {
                let (s, c) = (theta * k as f64).sin_cos();
                (c, s)
            })
            .collect();
        let par = self.psi.len() / 2 >= PAR;
        let t = &table[..];
        over(&mut self.psi, &mut self.parts, par, |x0, c| {
            unsafe { (kn.frame)(c, x0, t) };
            0.0
        });
    }

    /// exp(-i·h·H_r)·cur in place: Some((estimate, m)), None when m_max vectors don't meet
    /// `tol`, Err when the tridiagonal exponential failed (`tri_exp`).
    fn lanczos(
        &mut self,
        kn: &Kern,
        om: &[f64],
        h: f64,
        tol: f64,
        m_max: usize,
    ) -> Result<Option<(f64, usize)>, ()> {
        let d2 = self.cur.len();
        let d = d2 / 2;
        let par = d >= PAR;
        let beta0 = over(&mut self.cur, &mut self.parts, par, |_, c| unsafe {
            (kn.sq)(c)
        })
        .sqrt();
        let scale = if beta0 > 0.0 { beta0 } else { 1.0 };
        {
            let cur = &self.cur[..];
            over(&mut self.basis[..d2], &mut self.parts, par, |x0, o| {
                unsafe { (kn.start)(o, &cur[2 * x0..2 * x0 + o.len()], scale) };
                0.0
            });
        }
        let dg = &self.dg[..];
        for j in 0..m_max {
            let (done, rest) = self.basis.split_at_mut((j + 1) * d2);
            let o = &mut rest[..d2];
            let v = &done[j * d2..];
            let (prev, beta_prev) = if j > 0 {
                (Some(&done[(j - 1) * d2..j * d2]), self.beta[j - 1])
            } else {
                (None, 0.0)
            };
            let alpha = over(o, &mut self.parts, par, |x0, oc| unsafe {
                (kn.pass_a)(oc, x0, v, prev, beta_prev, dg, om)
            });
            let beta = over(o, &mut self.parts, par, |x0, oc| unsafe {
                (kn.pass_b)(oc, &v[2 * x0..2 * x0 + oc.len()], alpha)
            })
            .sqrt();
            self.alpha[j] = alpha;
            self.beta[j] = beta;
            let m = j + 1;
            let (re, im) = (&mut self.re[..m], &mut self.im[..m]);
            if !tri_exp(&self.alpha[..m], &self.beta[..j], h, re, im) {
                return Err(());
            }
            let estimate = beta0 * beta * re[j].hypot(im[j]);
            if estimate <= tol {
                for k in 0..m {
                    re[k] *= beta0;
                    im[k] *= beta0;
                }
                let (re, im, basis) = (&self.re[..m], &self.im[..m], &self.basis[..]);
                over(&mut self.cur, &mut self.parts, par, |x0, oc| {
                    unsafe { (kn.combine)(oc, x0, basis, d, re, im) };
                    0.0
                });
                return Ok(Some((estimate, m)));
            }
            if m == m_max {
                return Ok(None);
            }
            let s = 1.0 / beta;
            over(o, &mut self.parts, par, |_, oc| {
                unsafe { (kn.pass_c)(oc, s) };
                0.0
            });
        }
        Ok(None)
    }
}

// ------------------------------------------------------------------ the call

fn unconverged() -> PyErr {
    PyRuntimeError::new_err(
        "cosmiq._rs: krylov's tridiagonal exponential failed (T not finite, or QL did not converge)",
    )
}

/// Every cell of the run on x [B, D] in place: (the estimate summed over cells, the
/// exponentials, -1), each cell's pieces into `pieces` [T]; or, when a cell needs more than
/// `max_pieces` pieces, (the sums so far, the exponentials so far, that cell), x left as it was
/// after the cells before it. `tol` is each cell's share; Ω, Δ [B, T, N], φ [B, T], V [1 or
/// B, D], float64.
#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (omega, phase, detuning, v, b, t, n, dt, tol, m_max, max_pieces, x, pieces))]
pub(crate) fn kry_forward(
    py: Python<'_>,
    omega: PyReadonlyArrayDyn<'_, f64>,
    phase: PyReadonlyArrayDyn<'_, f64>,
    detuning: PyReadonlyArrayDyn<'_, f64>,
    v: PyReadonlyArrayDyn<'_, f64>,
    b: usize,
    t: usize,
    n: usize,
    dt: f64,
    tol: f64,
    m_max: usize,
    max_pieces: usize,
    mut x: PyReadwriteArrayDyn<'_, C>,
    mut pieces: PyReadwriteArrayDyn<'_, i64>,
) -> PyResult<(f64, i64, i64)> {
    check((1..=N_LIMIT).contains(&n), "krylov: 1 to 30 atoms")?;
    check(b >= 1, "krylov: at least one row")?;
    check((1..=M_LIMIT).contains(&m_max), "krylov: m_max from 1 to 64")?;
    check(max_pieces >= 1, "krylov: max_pieces at least 1")?;
    check(
        dt.is_finite() && tol.is_finite(),
        "krylov: dt and tol must be finite",
    )?;
    let d = 1usize << n;
    let om = ro(&omega, "omega", b * t * n)?;
    let ph = ro(&phase, "phase", b * t)?;
    let de = ro(&detuning, "detuning", b * t * n)?;
    let vs = ro_all(&v, "v")?;
    check(
        vs.len() == d || vs.len() == b * d,
        "v: [1 or b, 2^n] (one row, or one per row)",
    )?;
    let per_row_v = vs.len() != d;
    let xs = rw(&mut x, "x", b * d)?;
    let pc = rw(&mut pieces, "pieces", t)?;
    let out = py.allow_threads(|| {
        crate::pooled(|| {
            let kn = kern();
            let mut rows: Vec<Row> = xs.par_chunks_exact(d).map(|r| Row::new(r, m_max)).collect();
            let (mut total, mut exps, mut p) = (0.0f64, 0i64, 1usize);
            let mut failed = -1i64;
            'cells: for k in 0..t {
                rows.par_iter_mut().enumerate().for_each(|(r, row)| {
                    let base = (r * t + k) * n;
                    let vr = if per_row_v {
                        &vs[r * d..(r + 1) * d]
                    } else {
                        vs
                    };
                    unsafe { (kn.diag_row)(&mut row.dg, &de[base..base + n], vr, &mut row.tmp) };
                    let phi = ph[r * t + k];
                    if phi != row.phi {
                        row.rotate(kn, -(phi - row.phi), n);
                        row.phi = phi;
                    }
                });
                let (error, used) = loop {
                    let h = dt / p as f64;
                    let share = tol / p as f64;
                    rows.par_iter_mut()
                        .for_each(|row| row.cur.copy_from_slice(&row.psi));
                    let (mut error, mut used, mut ok) = (0.0f64, 0usize, true);
                    for _ in 0..p {
                        let res: Vec<Result<Option<(f64, usize)>, ()>> = rows
                            .par_iter_mut()
                            .enumerate()
                            .map(|(r, row)| {
                                let base = (r * t + k) * n;
                                let half: Vec<f64> =
                                    om[base..base + n].iter().map(|w| w / 2.0).collect();
                                row.lanczos(kn, &half, h, share, m_max)
                            })
                            .collect();
                        if res.iter().any(|r| r.is_err()) {
                            return Err(());
                        }
                        if res.iter().any(|r| matches!(r, Ok(None))) {
                            ok = false;
                            break;
                        }
                        let mut piece_error = f64::NEG_INFINITY;
                        let mut piece_used = 0;
                        for (e, m) in res.into_iter().flatten().flatten() {
                            piece_error = piece_error.max(e);
                            piece_used = piece_used.max(m);
                        }
                        error += piece_error;
                        used = used.max(piece_used);
                    }
                    if ok {
                        break (error, used);
                    }
                    if p >= max_pieces {
                        failed = k as i64;
                        break 'cells;
                    }
                    p *= 2;
                };
                rows.par_iter_mut()
                    .for_each(|row| std::mem::swap(&mut row.psi, &mut row.cur));
                total += error;
                exps += p as i64;
                pc[k] = p as i64;
                if p > 1 && 3 * used <= m_max {
                    p /= 2;
                }
            }
            rows.par_iter_mut()
                .zip(xs.par_chunks_exact_mut(d))
                .for_each(|(row, xr)| {
                    if row.phi != 0.0 {
                        row.rotate(kn, row.phi, n);
                    }
                    for (z, p) in xr.iter_mut().zip(row.psi.chunks_exact(2)) {
                        z.re = p[0];
                        z.im = p[1];
                    }
                });
            Ok((total, exps, failed))
        })
    });
    out.map_err(|_| unconverged())
}

/// e^{-i·h·T}·e₁ (re, im) for the tridiagonal T of diagonal `alpha` and off-diagonal `beta`
/// (one shorter), as `kry_forward` computes it (`tri_exp`): the tail of `_krylov`'s torch path
/// and of `space="tensor"`'s local Lanczos (`_tensor_tdvp._tail`), and the tests' references.
#[pyfunction]
pub(crate) fn kry_tri_exp(
    alpha: Vec<f64>,
    beta: Vec<f64>,
    h: f64,
) -> PyResult<(Vec<f64>, Vec<f64>)> {
    let m = alpha.len();
    check(
        (1..=M_LIMIT).contains(&m),
        "krylov: 1 to 64 values on T's diagonal",
    )?;
    check(
        beta.len() + 1 == m,
        "krylov: beta is one shorter than alpha",
    )?;
    let (mut re, mut im) = (vec![0.0; m], vec![0.0; m]);
    if !tri_exp(&alpha, &beta, h, &mut re, &mut im) {
        return Err(unconverged());
    }
    Ok((re, im))
}

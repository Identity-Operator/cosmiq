//! `dense` natively: ψ ← U_k ψ cell by cell, U_k = e^{-i dt H_k}, H_k = Σᵢ hᵢ + diag(V), every
//! cell's H built and decomposed here (`dense_eig`: H = P H_r P^H, H_r = R Λ R^T, P =
//! diag(e^{iφ|x|})), and the exact gradient by Daleckii-Krein.
//!
//! The work goes in chunks of `chunk` cells (the caller's choice, so memory stays bounded and
//! nothing depends on the thread count). Within a chunk, each row's runs of identical cells
//! (bitwise equal Ω, φ and Δ, one after another) are pieces, decomposed once: a piece of c
//! cells is e^{-i dt c Λ} forward.
//!
//! Forward: (1) every (row, piece) is decomposed, in parallel: the reflectors, Λ and QL's
//! rotations; (2) each row applies its pieces in order, rows in parallel: x ← P R
//! e^{-i dt c Λ} R^T P^H x in O(D²) a piece, from the reflectors and rotations (R is never
//! built). With `states`, each piece's input is kept (at its first cell).
//!
//! Backward, chunks in reverse. With x a cell's input and ȳ its output's cotangent, Ū = ȳ x^H
//! and, in the eigenbasis, a = Q^H ȳ, b = Q^H x: H̄ = Q (conj(Γ) ∘ a b^H) Q^H, Γ_jl =
//! (e_j - e_l)/(λ_j - λ_l), e = e^{-iλ dt} (the limit when they meet, `gamma_row`). The drive's
//! gradients are fixed linear forms of H̄'s partial traces (see `cell_forms`), so per cell
//! they are Σ_j a_j F_j with F independent of a: (A1) every (row, piece) builds R and b at
//! its first cell, in parallel; (A2) every (row, cell) builds its F, in parallel (within a
//! piece, b moves by e^{-iλ dt} a cell); (B) each row runs back through its pieces: a = R^T
//! P^H ȳ, then per cell the gradients Re(a·F) and a ← e^{iλ dt} a, then ȳ = P R a.
//!
//! Deterministic: each piece and each cell is one thread's work in a fixed order, each row's
//! product one thread's, and the chunks don't depend on the thread count; so the results are
//! the same bits at any thread count. The per-ISA leaves (`dense_kern!`) inline all of it,
//! with no FMA contraction, so the portable and the AVX2 builds agree to the bit too.

use super::arr::{check, ro, rw};
use super::dense_eig::{self as eig, Eig, axpy, dot};
use super::{C, cmul, conj};
use numpy::{PyReadonlyArrayDyn, PyReadwriteArrayDyn};
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use rayon::prelude::*;

/// The most atoms (a rotation's index is a byte).
const MAX_ATOMS: usize = 8;

#[inline(always)]
fn cis(a: f64) -> C {
    C {
        re: a.cos(),
        im: a.sin(),
    }
}

#[inline(always)]
fn pop(x: usize) -> usize {
    x.count_ones() as usize
}

/// One call's drive: Ω and Δ [B, T, N], φ [B, T], V [P, D] (P = 1 or B).
struct Cells<'a> {
    om: &'a [f64],
    ph: &'a [f64],
    de: &'a [f64],
    v: &'a [f64],
    per_row_v: bool,
    t: usize,
    n: usize,
    d: usize,
    dt: f64,
}

impl Cells<'_> {
    /// Whether row r's cell k has the same bits as cell k - 1.
    fn same(&self, r: usize, k: usize) -> bool {
        let (t, n) = (self.t, self.n);
        let (a, b) = ((r * t + k) * n, (r * t + k - 1) * n);
        self.ph[r * t + k].to_bits() == self.ph[r * t + k - 1].to_bits()
            && (0..n).all(|i| {
                self.om[a + i].to_bits() == self.om[b + i].to_bits()
                    && self.de[a + i].to_bits() == self.de[b + i].to_bits()
            })
    }

    /// H_r of row r's cell k into `a` (D x D): V(x) - Σᵢ Δᵢ xᵢ on the diagonal, Ωᵢ/2 between
    /// x and x ⊕ bitᵢ (atom i is bit N-1-i).
    #[inline(always)]
    fn build(&self, r: usize, k: usize, a: &mut [f64]) {
        let (n, d) = (self.n, self.d);
        let v = if self.per_row_v {
            &self.v[r * d..(r + 1) * d]
        } else {
            &self.v[..d]
        };
        let c = (r * self.t + k) * n;
        a.fill(0.0);
        for x in 0..d {
            let mut h = v[x];
            for i in 0..n {
                if x & (1 << (n - 1 - i)) != 0 {
                    h += -self.de[c + i];
                }
            }
            a[x * d + x] = h;
        }
        for i in 0..n {
            let bit = 1 << (n - 1 - i);
            let w = 0.5 * self.om[c + i];
            for x in 0..d {
                if x & bit == 0 {
                    a[x * d + (x | bit)] = w;
                    a[(x | bit) * d + x] = w;
                }
            }
        }
    }

    /// e^{iφ j} for j = 0..=N: P's entries by excitation count.
    #[inline(always)]
    fn phases(&self, r: usize, k: usize) -> [C; MAX_ATOMS + 1] {
        let phi = self.ph[r * self.t + k];
        let mut p = [C::default(); MAX_ATOMS + 1];
        for (j, z) in p.iter_mut().enumerate().take(self.n + 1) {
            *z = cis(phi * j as f64);
        }
        p
    }
}

/// Row r's cells [k0, k1): a run of identical cells within a chunk.
#[derive(Clone, Copy)]
struct Piece {
    r: usize,
    k0: usize,
    k1: usize,
}

/// The chunk's pieces, row by row, and where each row's start (b + 1 entries).
fn pieces(cells: &Cells, b: usize, c0: usize, c1: usize) -> (Vec<Piece>, Vec<usize>) {
    let mut out = Vec::new();
    let mut start = Vec::with_capacity(b + 1);
    for r in 0..b {
        start.push(out.len());
        let mut k0 = c0;
        for k in c0 + 1..c1 {
            if !cells.same(r, k) {
                out.push(Piece { r, k0, k1: k });
                k0 = k;
            }
        }
        out.push(Piece { r, k0, k1: c1 });
    }
    start.push(out.len());
    (out, start)
}

/// x <- P R e^{-i dt c Λ} R^T P^H x for one piece, through its reflectors and rotations.
#[inline(always)]
fn apply_piece(cells: &Cells, pc: Piece, e: &Eig, x: &mut [C], re: &mut [f64], im: &mut [f64]) {
    let d = cells.d;
    let pp = cells.phases(pc.r, pc.k0);
    for j in 0..d {
        let w = cmul(x[j], conj(pp[pop(j)]));
        re[j] = w.re;
        im[j] = w.im;
    }
    eig::reflect_t(e, re, im);
    eig::rotate_t(e, re, im);
    let tau = cells.dt * (pc.k1 - pc.k0) as f64;
    for j in 0..d {
        let z = cis(-e.lam[j] * tau);
        let (a, b) = (re[j], im[j]);
        re[j] = a * z.re - b * z.im;
        im[j] = a * z.im + b * z.re;
    }
    eig::rotate_n(e, re, im);
    eig::reflect_n(e, re, im);
    for j in 0..d {
        x[j] = cmul(
            C {
                re: re[j],
                im: im[j],
            },
            pp[pop(j)],
        );
    }
}

// ------------------------------------------------------------------ the work units

#[inline(always)]
fn fwd_piece(cells: &Cells, pc: Piece, e: &mut Eig) -> bool {
    cells.build(pc.r, pc.k0, &mut e.a);
    eig::tridiagonalize(e);
    eig::ql(e)
}

/// Row r's pieces in order (`states`: the row's [T, D], each piece's input kept).
#[inline(always)]
fn fwd_row(
    cells: &Cells,
    pcs: &[Piece],
    eigs: &[Eig],
    x: &mut [C],
    mut states: Option<&mut [C]>,
    re: &mut [f64],
    im: &mut [f64],
) {
    let d = cells.d;
    for (pc, e) in pcs.iter().zip(eigs) {
        if let Some(s) = states.as_deref_mut() {
            s[pc.k0 * d..(pc.k0 + 1) * d].copy_from_slice(x);
        }
        apply_piece(cells, *pc, e, x, re, im);
    }
}

/// A piece's decomposition with R, for the backward pass: R^T (row j = eigenvector j) and R,
/// e = e^{-iλ dt} and h = e^{-iλ dt/2} as (re, im), and b = R^T P^H x at its first cell.
struct Back {
    eig: Eig,
    rt: Vec<f64>,
    r: Vec<f64>,
    er: Vec<f64>,
    ei: Vec<f64>,
    hr: Vec<f64>,
    hi: Vec<f64>,
    b0: Vec<C>,
    re: Vec<f64>,
    im: Vec<f64>,
}

impl Back {
    fn new(d: usize) -> Self {
        Back {
            eig: Eig::new(d),
            rt: vec![0.0; d * d],
            r: vec![0.0; d * d],
            er: vec![0.0; d],
            ei: vec![0.0; d],
            hr: vec![0.0; d],
            hi: vec![0.0; d],
            b0: vec![C::default(); d],
            re: vec![0.0; d],
            im: vec![0.0; d],
        }
    }
}

#[inline(always)]
fn bwd_piece(cells: &Cells, pc: Piece, s: &mut Back, states: &[C]) -> bool {
    let (d, dt) = (cells.d, cells.dt);
    cells.build(pc.r, pc.k0, &mut s.eig.a);
    eig::tridiagonalize(&mut s.eig);
    if !eig::ql(&mut s.eig) {
        return false;
    }
    eig::vectors(&mut s.eig, &mut s.rt);
    for x in 0..d {
        for j in 0..d {
            s.r[x * d + j] = s.rt[j * d + x];
        }
    }
    for j in 0..d {
        let l = s.eig.lam[j];
        let (e, h) = (cis(-l * dt), cis(-0.5 * l * dt));
        (s.er[j], s.ei[j], s.hr[j], s.hi[j]) = (e.re, e.im, h.re, h.im);
    }
    let pp = cells.phases(pc.r, pc.k0);
    let x = &states[pc.k0 * d..(pc.k0 + 1) * d];
    for j in 0..d {
        let w = cmul(x[j], conj(pp[pop(j)]));
        s.re[j] = w.re;
        s.im[j] = w.im;
    }
    for j in 0..d {
        let row = &s.rt[j * d..(j + 1) * d];
        s.b0[j] = C {
            re: dot(row, &s.re),
            im: dot(row, &s.im),
        };
    }
    true
}

/// Row l of C^T, C_jl = conj(Γ_jl b_l), into (cr, ci). Γ_jl = (e_j - e_l)/(λ_j - λ_l), e =
/// e^{-iλ dt}, symmetric; near the diagonal (|u| < 0.05, u = (λ_l - λ_j) dt/2) the same number
/// as -i dt e^{-i(λ_j+λ_l)dt/2} sin(u)/u, whose series has no cancellation and is f'(λ) = -i
/// dt e^{-iλ dt} at u = 0: exactly degenerate cells included. Both are computed and one
/// selected, so the loop has no branch.
#[inline(always)]
fn gamma_row(bk: &Back, l: usize, b: C, dt: f64, cr: &mut [f64], ci: &mut [f64]) {
    let lam = &bk.eig.lam;
    let (ll, elr, eli, hlr, hli) = (lam[l], bk.er[l], bk.ei[l], bk.hr[l], bk.hi[l]);
    let n = cr.len();
    for j in 0..n {
        let dl = ll - lam[j];
        let u = 0.5 * dl * dt;
        let near = u.abs() < 0.05;
        let s = u * u;
        let sinc = 1.0 - s / 6.0 * (1.0 - s / 20.0 * (1.0 - s / 42.0 * (1.0 - s / 72.0)));
        let hhr = hlr * bk.hr[j] - hli * bk.hi[j];
        let hhi = hlr * bk.hi[j] + hli * bk.hr[j];
        let q = if near { 1.0 } else { dl };
        let (fr, fi) = ((elr - bk.er[j]) / q, (eli - bk.ei[j]) / q);
        let gr = if near { dt * sinc * hhi } else { fr };
        let gi = if near { -dt * sinc * hhr } else { fi };
        cr[j] = b.re * gr - b.im * gi;
        ci[j] = -(b.re * gi + b.im * gr);
    }
}

/// Per-thread buffers of `cell_forms` and `bwd_row`.
struct Scratch {
    ctr: Vec<f64>,
    cti: Vec<f64>,
    ktr: Vec<f64>,
    kti: Vec<f64>,
    acc: Vec<f64>,
    bk: Vec<C>,
    v: [Vec<f64>; 4],
}

impl Scratch {
    fn new(d: usize) -> Self {
        Scratch {
            ctr: vec![0.0; d * d],
            cti: vec![0.0; d * d],
            ktr: vec![0.0; d * d],
            kti: vec![0.0; d * d],
            acc: vec![0.0; 6 * d],
            bk: vec![C::default(); d],
            v: std::array::from_fn(|_| vec![0.0; d]),
        }
    }
}

/// Cell k's linear forms F [(2N + 1), D], so that with a = R^T P^H ȳ (ȳ the cell's output's
/// cotangent), ∂L/∂Ωᵢ = Re(a·F[i]), ∂L/∂Δᵢ = Re(a·F[N + i]), ∂L/∂φ = Re(a·F[2N]).
///
/// With b = R^T P^H x (x the cell's input), M = conj(Γ) ∘ a b^H and H̄ = P R M R^T P^H, the
/// torch-convention gradients (from hᵢ's 2 x 2 partial traces G of H̄, as `_rust_dense` had
/// them) are, writing s_αβ = G_αβ without P's phases (G_01 = e^{-iφ} s_01, G_10 = e^{iφ}
/// s_10, G_11 = s_11): ∂L/∂Ωᵢ = Re(s_01 + s_10)/2, ∂L/∂Δᵢ = -Re(s_11), ∂L/∂φ = Σᵢ (Ωᵢ/2)
/// Im(s_10 - s_01). Each s_αβ is Σ_j a_j Σ_x R[x][j] K^T[y(x)][j], with x's bit i = α and
/// y(x) = x with it set to β, and K^T = R C^T, C = conj(Γ) diag(conj b): none of it needs a.
/// Every loop runs along j, elementwise, in a fixed order.
#[inline(always)]
fn cell_forms(cells: &Cells, pc: Piece, bk: &Back, k: usize, f: &mut [C], s: &mut Scratch) {
    let (d, n, dt) = (cells.d, cells.n, cells.dt);
    let lam = &bk.eig.lam;
    if k == pc.k0 {
        s.bk.copy_from_slice(&bk.b0);
    } else {
        let tau = dt * (k - pc.k0) as f64;
        for l in 0..d {
            s.bk[l] = cmul(bk.b0[l], cis(-lam[l] * tau));
        }
    }
    for l in 0..d {
        let (cr, ci) = (
            &mut s.ctr[l * d..(l + 1) * d],
            &mut s.cti[l * d..(l + 1) * d],
        );
        gamma_row(bk, l, s.bk[l], dt, cr, ci);
    }
    // K^T[y] = Σ_l R[y][l] C^T[l]
    s.ktr.fill(0.0);
    s.kti.fill(0.0);
    for y in 0..d {
        let (kr, ki) = (
            &mut s.ktr[y * d..(y + 1) * d],
            &mut s.kti[y * d..(y + 1) * d],
        );
        for l in 0..d {
            let a = bk.r[y * d + l];
            let (cr, ci) = (&s.ctr[l * d..(l + 1) * d], &s.cti[l * d..(l + 1) * d]);
            for ((x, z), (p, q)) in kr.iter_mut().zip(ki.iter_mut()).zip(cr.iter().zip(ci)) {
                *x += a * p;
                *z += a * q;
            }
        }
    }
    f.fill(C::default());
    let c = (pc.r * cells.t + k) * n;
    for i in 0..n {
        let bit = 1usize << (n - 1 - i);
        let w = 0.5 * cells.om[c + i];
        s.acc.fill(0.0);
        let (a01r, rest) = s.acc.split_at_mut(d);
        let (a01i, rest) = rest.split_at_mut(d);
        let (a10r, rest) = rest.split_at_mut(d);
        let (a10i, rest) = rest.split_at_mut(d);
        let (a11r, a11i) = rest.split_at_mut(d);
        for x0 in 0..d {
            if x0 & bit != 0 {
                continue;
            }
            let x1 = x0 | bit;
            let (r0, r1) = (&bk.r[x0 * d..(x0 + 1) * d], &bk.r[x1 * d..(x1 + 1) * d]);
            let (k0r, k0i) = (&s.ktr[x0 * d..(x0 + 1) * d], &s.kti[x0 * d..(x0 + 1) * d]);
            let (k1r, k1i) = (&s.ktr[x1 * d..(x1 + 1) * d], &s.kti[x1 * d..(x1 + 1) * d]);
            for j in 0..d {
                a01r[j] += r0[j] * k1r[j];
                a01i[j] += r0[j] * k1i[j];
                a10r[j] += r1[j] * k0r[j];
                a10i[j] += r1[j] * k0i[j];
                a11r[j] += r1[j] * k1r[j];
                a11i[j] += r1[j] * k1i[j];
            }
        }
        for j in 0..d {
            f[i * d + j] = C {
                re: 0.5 * (a01r[j] + a10r[j]),
                im: 0.5 * (a01i[j] + a10i[j]),
            };
            f[(n + i) * d + j] = C {
                re: -a11r[j],
                im: -a11i[j],
            };
            // (Ωᵢ/2)·(-i)(s_10 - s_01)
            let (dr, di) = (a10r[j] - a01r[j], a10i[j] - a01i[j]);
            let z = &mut f[2 * n * d + j];
            z.re += w * di;
            z.im -= w * dr;
        }
    }
}

/// Re(a·F), a as (re, im)
#[inline(always)]
fn re_dot(ar: &[f64], ai: &[f64], f: &[C]) -> f64 {
    let mut s = 0.0;
    for ((x, y), z) in ar.iter().zip(ai).zip(f) {
        s += x * z.re - y * z.im;
    }
    s
}

/// Row r back through its pieces in the chunk: the gradients of cells [c0, c1) and ȳ.
#[inline(always)]
fn bwd_row(
    cells: &Cells,
    pcs: &[Piece],
    backs: &[Back],
    f: &[C],
    c0: usize,
    out: RowOut<'_>,
    s: &mut Scratch,
) {
    let (d, n) = (cells.d, cells.n);
    let fs = (2 * n + 1) * d;
    let [re, im, ar, ai] = &mut s.v;
    for (pc, bk) in pcs.iter().zip(backs).rev() {
        let pp = cells.phases(pc.r, pc.k0);
        for x in 0..d {
            let w = cmul(out.bar[x], conj(pp[pop(x)]));
            re[x] = w.re;
            im[x] = w.im;
        }
        for j in 0..d {
            let row = &bk.rt[j * d..(j + 1) * d];
            ar[j] = dot(row, re);
            ai[j] = dot(row, im);
        }
        for k in (pc.k0..pc.k1).rev() {
            let fk = &f[(k - c0) * fs..(k - c0 + 1) * fs];
            for i in 0..n {
                out.om[k * n + i] = re_dot(ar, ai, &fk[i * d..(i + 1) * d]);
                out.de[k * n + i] = re_dot(ar, ai, &fk[(n + i) * d..(n + i + 1) * d]);
            }
            out.ph[k] = re_dot(ar, ai, &fk[2 * n * d..]);
            // a <- e^{iλ dt} a: the previous cell's output's cotangent
            for j in 0..d {
                let (zr, zi) = (bk.er[j], -bk.ei[j]);
                let (x, y) = (ar[j], ai[j]);
                ar[j] = x * zr - y * zi;
                ai[j] = x * zi + y * zr;
            }
        }
        re.fill(0.0);
        im.fill(0.0);
        for j in 0..d {
            let row = &bk.rt[j * d..(j + 1) * d];
            axpy(ar[j], row, re);
            axpy(ai[j], row, im);
        }
        for x in 0..d {
            out.bar[x] = cmul(
                C {
                    re: re[x],
                    im: im[x],
                },
                pp[pop(x)],
            );
        }
    }
}

/// One row's outputs in the backward pass: ȳ [D], ∂L/∂Ω and ∂L/∂Δ [T, N], ∂L/∂φ [T].
struct RowOut<'a> {
    bar: &'a mut [C],
    om: &'a mut [f64],
    de: &'a mut [f64],
    ph: &'a mut [f64],
}

/// A real symmetric matrix's eigenvalues and R^T (the tests' entry).
#[inline(always)]
fn eigh_one(e: &mut Eig, a: &[f64], lam: &mut [f64], rt: &mut [f64]) -> bool {
    e.a.copy_from_slice(a);
    eig::tridiagonalize(e);
    if !eig::ql(e) {
        return false;
    }
    eig::vectors(e, rt);
    lam.copy_from_slice(&e.lam);
    true
}

/// Row r's cell k: H built, decomposed, and Q = P R into `q` (column j = eigenvector j).
#[inline(always)]
fn cell_eigh(
    cells: &Cells,
    i: usize,
    w: &mut (Eig, Vec<f64>, Vec<f64>),
    lam: &mut [f64],
    q: &mut [C],
) -> bool {
    let (d, t) = (cells.d, cells.t);
    let (r, k) = (i / t, i % t);
    let (e, a, rt) = (&mut w.0, &mut w.1, &mut w.2);
    cells.build(r, k, a);
    if !eigh_one(e, a, lam, rt) {
        return false;
    }
    let pp = cells.phases(r, k);
    for x in 0..d {
        let p = pp[pop(x)];
        for j in 0..d {
            q[x * d + j] = C {
                re: p.re * rt[j * d + x],
                im: p.im * rt[j * d + x],
            };
        }
    }
    true
}

// ------------------------------------------------------------------ per-ISA leaves

#[derive(Clone, Copy)]
struct Kern {
    fwd_piece: unsafe fn(&Cells, Piece, &mut Eig) -> bool,
    fwd_row:
        unsafe fn(&Cells, &[Piece], &[Eig], &mut [C], Option<&mut [C]>, &mut [f64], &mut [f64]),
    bwd_piece: unsafe fn(&Cells, Piece, &mut Back, &[C]) -> bool,
    cell_forms: unsafe fn(&Cells, Piece, &Back, usize, &mut [C], &mut Scratch),
    bwd_row: unsafe fn(&Cells, &[Piece], &[Back], &[C], usize, RowOut<'_>, &mut Scratch),
    eigh_one: unsafe fn(&mut Eig, &[f64], &mut [f64], &mut [f64]) -> bool,
    cell_eigh:
        unsafe fn(&Cells, usize, &mut (Eig, Vec<f64>, Vec<f64>), &mut [f64], &mut [C]) -> bool,
}

/// Each work unit compiled per ISA: the leaf inlines everything it does, so the AVX2 table's
/// code is AVX2 throughout (the crate is built for the baseline CPU).
macro_rules! dense_kern {
    ($modname:ident $(, $feat:literal)?) => {
        mod $modname {
            use super::*;
            $(#[target_feature(enable = $feat)])?
            unsafe fn fwd_piece(c: &Cells, p: Piece, e: &mut Eig) -> bool {
                super::fwd_piece(c, p, e)
            }
            $(#[target_feature(enable = $feat)])?
            unsafe fn fwd_row(c: &Cells, p: &[Piece], e: &[Eig], x: &mut [C], s: Option<&mut [C]>, re: &mut [f64], im: &mut [f64]) {
                super::fwd_row(c, p, e, x, s, re, im)
            }
            $(#[target_feature(enable = $feat)])?
            unsafe fn bwd_piece(c: &Cells, p: Piece, b: &mut Back, st: &[C]) -> bool {
                super::bwd_piece(c, p, b, st)
            }
            $(#[target_feature(enable = $feat)])?
            unsafe fn cell_forms(c: &Cells, p: Piece, b: &Back, k: usize, f: &mut [C], s: &mut Scratch) {
                super::cell_forms(c, p, b, k, f, s)
            }
            $(#[target_feature(enable = $feat)])?
            unsafe fn bwd_row(c: &Cells, p: &[Piece], b: &[Back], f: &[C], c0: usize, o: RowOut<'_>, s: &mut Scratch) {
                super::bwd_row(c, p, b, f, c0, o, s)
            }
            $(#[target_feature(enable = $feat)])?
            unsafe fn eigh_one(e: &mut Eig, a: &[f64], l: &mut [f64], r: &mut [f64]) -> bool {
                super::eigh_one(e, a, l, r)
            }
            $(#[target_feature(enable = $feat)])?
            unsafe fn cell_eigh(c: &Cells, i: usize, w: &mut (Eig, Vec<f64>, Vec<f64>), l: &mut [f64], q: &mut [C]) -> bool {
                super::cell_eigh(c, i, w, l, q)
            }
            pub(super) const KERN: Kern = Kern { fwd_piece, fwd_row, bwd_piece, cell_forms, bwd_row, eigh_one, cell_eigh };
        }
    };
}
dense_kern!(k_scalar);
#[cfg(target_arch = "x86_64")]
dense_kern!(k_avx2, "avx2,fma");

/// The leaf for the CPU. An AVX-512 build of these passes was slower than the AVX2 one on
/// Ice Lake (dense gradients at 6 atoms, notes/rust-step5), so AVX-512 CPUs run AVX2's.
fn kern() -> &'static Kern {
    match super::isa() {
        #[cfg(target_arch = "x86_64")]
        super::Isa::Avx2 | super::Isa::Avx512 => &k_avx2::KERN,
        super::Isa::Scalar => &k_scalar::KERN,
    }
}

fn unconverged() -> PyErr {
    PyRuntimeError::new_err("cosmiq._rs: dense's eigensolver did not converge")
}

// ------------------------------------------------------------------ the calls

/// The drive's arrays, checked against (b, t, n): Ω, Δ [B, T, N], φ [B, T], V [P, D].
#[allow(clippy::too_many_arguments)]
fn cells<'a>(
    om: &'a PyReadonlyArrayDyn<'_, f64>,
    ph: &'a PyReadonlyArrayDyn<'_, f64>,
    de: &'a PyReadonlyArrayDyn<'_, f64>,
    v: &'a PyReadonlyArrayDyn<'_, f64>,
    b: usize,
    t: usize,
    n: usize,
    dt: f64,
) -> PyResult<Cells<'a>> {
    check(n <= MAX_ATOMS, "dense: at most 8 atoms")?;
    let d = 1usize << n;
    let vs = super::arr::ro_all(v, "v")?;
    check(
        vs.len() == d || vs.len() == b * d,
        "v: [1 or b, 2^n] (one row, or one per row)",
    )?;
    check(dt.is_finite(), "dt must be finite")?;
    Ok(Cells {
        om: ro(om, "omega", b * t * n)?,
        ph: ro(ph, "phase", b * t)?,
        de: ro(de, "detuning", b * t * n)?,
        per_row_v: vs.len() != d,
        v: vs,
        t,
        n,
        d,
        dt,
    })
}

fn chunks(t: usize, chunk: usize) -> Vec<(usize, usize)> {
    (0..t)
        .step_by(chunk)
        .map(|c| (c, (c + chunk).min(t)))
        .collect()
}

/// Rows of cells through cells 0..T: x [B, D] in place; with `states` [B, T, D], each piece's
/// input is kept at its first cell (the backward pass reads those, with the same `chunk`).
#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (omega, phase, detuning, v, b, t, n, dt, chunk, x, states))]
pub(crate) fn dense_forward(
    py: Python<'_>,
    omega: PyReadonlyArrayDyn<'_, f64>,
    phase: PyReadonlyArrayDyn<'_, f64>,
    detuning: PyReadonlyArrayDyn<'_, f64>,
    v: PyReadonlyArrayDyn<'_, f64>,
    b: usize,
    t: usize,
    n: usize,
    dt: f64,
    chunk: usize,
    mut x: PyReadwriteArrayDyn<'_, C>,
    states: Option<PyReadwriteArrayDyn<'_, C>>,
) -> PyResult<()> {
    let cs = cells(&omega, &phase, &detuning, &v, b, t, n, dt)?;
    check(chunk >= 1, "chunk must be at least 1")?;
    let d = cs.d;
    let xs = rw(&mut x, "x", b * d)?;
    let mut states = states;
    let mut st = match states.as_mut() {
        Some(a) => Some(rw(a, "states", b * t * d)?),
        None => None,
    };
    let ok = py.allow_threads(|| {
        crate::pooled(|| {
            let kn = kern();
            let mut eigs: Vec<Eig> = Vec::new();
            for (c0, c1) in chunks(t, chunk) {
                let (pcs, start) = pieces(&cs, b, c0, c1);
                while eigs.len() < pcs.len() {
                    eigs.push(Eig::new(d));
                }
                let ok = eigs[..pcs.len()]
                    .par_iter_mut()
                    .zip(pcs.par_iter())
                    .map(|(e, pc)| unsafe { (kn.fwd_piece)(&cs, *pc, e) })
                    .collect::<Vec<bool>>();
                if !ok.iter().all(|&o| o) {
                    return false;
                }
                let mut parts: Vec<Option<&mut [C]>> = match st.as_deref_mut() {
                    Some(s) => s.chunks_exact_mut(t * d).map(Some).collect(),
                    None => (0..b).map(|_| None).collect(),
                };
                xs.par_chunks_exact_mut(d)
                    .zip(parts.par_iter_mut())
                    .enumerate()
                    .for_each_init(
                        || (vec![0.0; d], vec![0.0; d]),
                        |(re, im), (r, (xr, sr))| {
                            let (p0, p1) = (start[r], start[r + 1]);
                            unsafe {
                                (kn.fwd_row)(
                                    &cs,
                                    &pcs[p0..p1],
                                    &eigs[p0..p1],
                                    xr,
                                    sr.as_deref_mut(),
                                    re,
                                    im,
                                )
                            }
                        },
                    );
            }
            true
        })
    });
    if ok { Ok(()) } else { Err(unconverged()) }
}

/// The reverse sweep: bar [B, D] (ψ(T)'s cotangent, overwritten with ψ0's), states [B, T, D]
/// (`dense_forward`'s, same `chunk`), and the drive's gradients: g_omega, g_detuning [B, T, N],
/// g_phase [B, T].
#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (omega, phase, detuning, v, b, t, n, dt, chunk, states, bar, g_omega, g_phase, g_detuning))]
pub(crate) fn dense_backward(
    py: Python<'_>,
    omega: PyReadonlyArrayDyn<'_, f64>,
    phase: PyReadonlyArrayDyn<'_, f64>,
    detuning: PyReadonlyArrayDyn<'_, f64>,
    v: PyReadonlyArrayDyn<'_, f64>,
    b: usize,
    t: usize,
    n: usize,
    dt: f64,
    chunk: usize,
    states: PyReadonlyArrayDyn<'_, C>,
    mut bar: PyReadwriteArrayDyn<'_, C>,
    mut g_omega: PyReadwriteArrayDyn<'_, f64>,
    mut g_phase: PyReadwriteArrayDyn<'_, f64>,
    mut g_detuning: PyReadwriteArrayDyn<'_, f64>,
) -> PyResult<()> {
    let cs = cells(&omega, &phase, &detuning, &v, b, t, n, dt)?;
    check(chunk >= 1, "chunk must be at least 1")?;
    let d = cs.d;
    let ss = ro(&states, "states", b * t * d)?;
    let bs = rw(&mut bar, "bar", b * d)?;
    let go = rw(&mut g_omega, "g_omega", b * t * n)?;
    let gp = rw(&mut g_phase, "g_phase", b * t)?;
    let gd = rw(&mut g_detuning, "g_detuning", b * t * n)?;
    let fs = (2 * n + 1) * d;
    let ok = py.allow_threads(|| {
        crate::pooled(|| {
            let kn = kern();
            let mut backs: Vec<Back> = Vec::new();
            let mut f: Vec<C> = Vec::new();
            for (c0, c1) in chunks(t, chunk).into_iter().rev() {
                let cw = c1 - c0;
                let (pcs, start) = pieces(&cs, b, c0, c1);
                while backs.len() < pcs.len() {
                    backs.push(Back::new(d));
                }
                // (A1) each piece's R and b
                let ok = backs[..pcs.len()]
                    .par_iter_mut()
                    .zip(pcs.par_iter())
                    .map(|(bk, pc)| unsafe {
                        (kn.bwd_piece)(&cs, *pc, bk, &ss[pc.r * t * d..(pc.r + 1) * t * d])
                    })
                    .collect::<Vec<bool>>();
                if !ok.iter().all(|&o| o) {
                    return false;
                }
                // (A2) each cell's forms
                let mut of = vec![0usize; b * cw];
                for (i, pc) in pcs.iter().enumerate() {
                    for k in pc.k0..pc.k1 {
                        of[pc.r * cw + k - c0] = i;
                    }
                }
                f.resize(b * cw * fs, C::default());
                let backs = &backs;
                f[..b * cw * fs]
                    .par_chunks_exact_mut(fs)
                    .enumerate()
                    .for_each_init(
                        || Scratch::new(d),
                        |s, (idx, fk)| {
                            let i = of[idx];
                            unsafe { (kn.cell_forms)(&cs, pcs[i], &backs[i], c0 + idx % cw, fk, s) }
                        },
                    );
                // (B) each row back through its pieces
                let f = &f;
                bs.par_chunks_exact_mut(d)
                    .zip(go.par_chunks_exact_mut(t * n))
                    .zip(gd.par_chunks_exact_mut(t * n))
                    .zip(gp.par_chunks_exact_mut(t))
                    .enumerate()
                    .for_each_init(
                        || Scratch::new(d),
                        |s, (r, (((yb, om), de), ph))| {
                            let (p0, p1) = (start[r], start[r + 1]);
                            let out = RowOut {
                                bar: yb,
                                om,
                                de,
                                ph,
                            };
                            unsafe {
                                (kn.bwd_row)(
                                    &cs,
                                    &pcs[p0..p1],
                                    &backs[p0..p1],
                                    &f[r * cw * fs..(r + 1) * cw * fs],
                                    c0,
                                    out,
                                    s,
                                )
                            }
                        },
                    );
            }
            true
        })
    });
    if ok { Ok(()) } else { Err(unconverged()) }
}

/// Real symmetric a [M, D, D] (both triangles): eigenvalues lam [M, D] (unsorted) and R^T
/// [M, D, D] (row j = the eigenvector of lam[j]): the eigensolver alone, for the tests.
#[pyfunction]
pub(crate) fn dense_eigh(
    py: Python<'_>,
    a: PyReadonlyArrayDyn<'_, f64>,
    m: usize,
    d: usize,
    mut lam: PyReadwriteArrayDyn<'_, f64>,
    mut rt: PyReadwriteArrayDyn<'_, f64>,
) -> PyResult<()> {
    check((1..=256).contains(&d), "d: 1 to 256")?;
    let a = ro(&a, "a", m * d * d)?;
    let ls = rw(&mut lam, "lam", m * d)?;
    let rs = rw(&mut rt, "rt", m * d * d)?;
    let ok = py.allow_threads(|| {
        crate::pooled(|| {
            let kn = kern();
            ls.par_chunks_exact_mut(d)
                .zip(rs.par_chunks_exact_mut(d * d))
                .enumerate()
                .map_init(
                    || Eig::new(d),
                    |e, (i, (l, r))| unsafe {
                        (kn.eigh_one)(e, &a[i * d * d..(i + 1) * d * d], l, r)
                    },
                )
                .collect::<Vec<bool>>()
                .iter()
                .all(|&o| o)
        })
    });
    if ok { Ok(()) } else { Err(unconverged()) }
}

/// Every cell's H = Q diag(lam) Q^H as `dense_forward` builds and decomposes it: lam [B, T, D]
/// and Q [B, T, D, D] (column j = the eigenvector of lam[j], Q = P R), for the tests.
#[allow(clippy::too_many_arguments)]
#[pyfunction]
pub(crate) fn dense_cell_eigh(
    py: Python<'_>,
    omega: PyReadonlyArrayDyn<'_, f64>,
    phase: PyReadonlyArrayDyn<'_, f64>,
    detuning: PyReadonlyArrayDyn<'_, f64>,
    v: PyReadonlyArrayDyn<'_, f64>,
    b: usize,
    t: usize,
    n: usize,
    mut lam: PyReadwriteArrayDyn<'_, f64>,
    mut q: PyReadwriteArrayDyn<'_, C>,
) -> PyResult<()> {
    let cs = cells(&omega, &phase, &detuning, &v, b, t, n, 0.0)?;
    let d = cs.d;
    let ls = rw(&mut lam, "lam", b * t * d)?;
    let qs = rw(&mut q, "q", b * t * d * d)?;
    let ok = py.allow_threads(|| {
        crate::pooled(|| {
            let kn = kern();
            ls.par_chunks_exact_mut(d)
                .zip(qs.par_chunks_exact_mut(d * d))
                .enumerate()
                .map_init(
                    || (Eig::new(d), vec![0.0; d * d], vec![0.0; d * d]),
                    |w, (i, (l, qc))| unsafe { (kn.cell_eigh)(&cs, i, w, l, qc) },
                )
                .collect::<Vec<bool>>()
                .iter()
                .all(|&o| o)
        })
    });
    if ok { Ok(()) } else { Err(unconverged()) }
}

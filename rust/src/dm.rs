//! `method="density_matrix"` on the split engine's kernels (`_rust_density`): the forward run
//! and its adjoint, every cell in one call each.
//!
//! rho [R, D²] row-major is a state of 2N atoms, ket bits high and bra bits low. For the call
//! it is held with the bits interleaved (bit 2p+1 the ket bit and bit 2p the bra bit of atom
//! N-1-p, by in-place bit swaps), so that each atom's (ket, bra) pair is two neighbouring bits,
//! then in the split engine's AoSoA-4 form. On that state, per cell (u constant over it):
//!
//! * the rotation layer (⊗uᵢ) ⊗ (⊗ūᵢ) is a 2N-atom split layer, uᵢ = D_l·R(β)·D_r as split
//!   factors it: R(β) on the low bits in contiguous blocks, on the high bits in tiles;
//! * the half phase e^{-iτ/2·(V(a) - V(b))} is a quadratic form in the 2N bits, J₂ₙ =
//!   [[J, 0], [0, -J]], applied chunk by chunk as split's diagonal is (a 2^KQ table and a
//!   separable factor built per chunk), never as a D²-sized array;
//! * the channel D(t) = M(t)·T(t): the transfer T, gg += (1 - e^{-Γ₁t})·rr on each relaxing
//!   atom's pair, first, then the diagonal M, (1, c, c, e) on (gg, gr, rg, rr), a pair table per
//!   atom that merges with the phase (and D_r) into one diagonal before the rotation. The atoms'
//!   T and M commute with each other and with D_l, D_r; this order needs no rescaled transfer,
//!   so nothing underflows before it is read;
//! * the losses at a cell's end are pair passes, K₀ = |g⟩⟨g|, K₁ = |g⟩⟨r|.
//!
//! A cell is T_e, then per substep s: Y_s = M_s·P½·D_r, R(β), X = P½·D_l, then T_i (s < n_sub)
//! or T_e, M_e and the losses; e = τ/2, i = τ (`_density`'s D(τ/2) ∘ U_Strang ∘ D(τ) ... D(τ/2)).
//! Without relaxation there is no T, so each X merges with the next Y (Z = P·M(τ)·D_l·D_r), and
//! across a cell's end too unless a loss comes between: one diagonal and one rotation layer a
//! substep, split's own structure. Block steps are gathered into one pass over each contiguous
//! block (a transfer's tiled pairs go first, in tiles), so a substep is one pass up to N = 6 and
//! two (four with relaxation) above.
//!
//! The adjoint keeps rho at each cell's end, before the cell's losses (the caller's buffer, in
//! the call's layout), and runs each cell's steps back on the cotangent λ from there: the
//! losses' adjoint first, then each diagonal's and transfer's adjoint, and for each rotation
//! layer split's sweep on (conj(rho), λ) at its output, which undoes R(β) on both and reduces
//! each gate's cotangent. conj(rho) is run back beside λ, over one cell only (each cell's end is
//! kept): each diagonal and transfer undone on it in λ's pass, R(β) by the sweep. When a cell's
//! inverse channels could grow rounding by more than `GROWTH`, the forward keeps each cell's
//! input instead, and the adjoint recomputes the cell from it, keeping the state after each
//! rotation layer. The reductions are summed block by block in a fixed order, so the results
//! don't depend on the thread count.

use super::arr::{check, ro, rw};
use super::{
    Acc, C, CB, G, KQ, ONE, P, PAR_D, Pc, Red, St, V, cadd, cis_neg, cmul, conj, cscale, factor,
    fold_full, fold_lanes, from_aosoa, lanes2_back_g, pair_back_g, sum_into, tile_base, tile_rot_g,
    to_aosoa,
};
use numpy::{PyReadonlyArrayDyn, PyReadwriteArrayDyn};
use pyo3::prelude::*;
use rayon::prelude::*;
use std::cell::UnsafeCell;

/// Bits of a contiguous block (even, so a block holds whole pairs).
const DK: usize = 12;
/// Most bits of a tile group (even).
const DG: usize = 8;
/// The most a cell's inverse channels may scale a state's entries (`Chan::rev`): up to this, the
/// adjoint runs conj(rho) back from the cell's end (rounding grows by at most this factor, over
/// one cell); above it, the cell is recomputed from its start.
const GROWTH: f64 = 16.0;

// ------------------------------------------------------------------ layout

struct Shape {
    m: usize,
    k: usize,
    /// (g0, g1, cb), even g0 and g1: every pair lies in the block or in one group
    groups: Vec<(usize, usize, usize)>,
}

fn shape(m: usize) -> Shape {
    let k = m.min(DK);
    let mut groups = vec![];
    let mut g = k;
    while g < m {
        let left = m - g;
        let parts = left.div_ceil(DG);
        let e = g + 2 * (left / 2).div_ceil(parts);
        groups.push((g, e, CB.min(g)));
        g = e;
    }
    Shape { m, k, groups }
}

/// The bit swaps (a < b) that take rho's layout (ket bits high) to the interleaved one; the
/// reverse order takes it back.
fn swaps(n: usize) -> Vec<(usize, usize)> {
    let m = 2 * n;
    let mut at: Vec<usize> = (0..m).collect(); // at[position] = the original bit there
    let mut out = vec![];
    for t in 0..m {
        let want = if t % 2 == 0 { t / 2 } else { n + t / 2 };
        let cur = (t..m).find(|&p| at[p] == want).unwrap_or(t);
        if cur != t {
            out.push((t, cur));
            at.swap(t, cur);
        }
    }
    out
}

unsafe fn bitswap(x: *mut C, m: usize, a: usize, b: usize) {
    let (ma, mb) = (1usize << a, 1usize << b);
    for i in 0..1usize << m {
        if i & ma != 0 && i & mb == 0 {
            std::ptr::swap(x.add(i), x.add(i ^ ma ^ mb));
        }
    }
}

/// rho's row to the call's layout (`back`: from it), in place, over 2^m amplitudes.
unsafe fn relayout(x: *mut f64, m: usize, sw: &[(usize, usize)], back: bool) {
    let d = 1usize << m;
    if back {
        from_aosoa(x, d);
        for &(a, b) in sw.iter().rev() {
            bitswap(x as *mut C, m, a, b);
        }
    } else {
        for &(a, b) in sw {
            bitswap(x as *mut C, m, a, b);
        }
        to_aosoa(x, d);
    }
}

/// Amplitude a's (re, im) in AoSoA-4.
#[inline(always)]
unsafe fn amp(x: *mut f64, a: usize) -> (*mut f64, *mut f64) {
    let p = x.add(8 * (a / 4) + a % 4);
    (p, p.add(4))
}

// ------------------------------------------------------------------ the diagonals

/// One row's couplings by bit of the 2N-atom state (J₂ₙ in the call's layout) and V over the
/// low kq bits.
struct Quad {
    m: usize,
    kq: usize,
    jb: Vec<f64>,
    v: Vec<f64>,
}

impl Quad {
    fn new(n: usize, j: &[f64]) -> Quad {
        let m = 2 * n;
        let kq = m.min(KQ);
        let mut jb = vec![0.0; m * m];
        for q in 0..m {
            for q2 in 0..m {
                if q != q2 && q % 2 == q2 % 2 {
                    let (i, i2) = (n - 1 - q / 2, n - 1 - q2 / 2);
                    let sign = if q % 2 == 1 { 1.0 } else { -1.0 };
                    jb[q * m + q2] = sign * j[i * n + i2];
                }
            }
        }
        let mut v = vec![0.0; 1usize << kq];
        let mut len = 1;
        for q in 0..kq {
            for x in 0..len {
                let mut f = 0.0;
                for q2 in 0..q {
                    if (x >> q2) & 1 == 1 {
                        f += jb[q * m + q2];
                    }
                }
                v[x + len] = v[x] + f;
            }
            len *= 2;
        }
        Quad { m, kq, jb, v }
    }

    /// The table over the low kq bits: e^{-iθV} (with a phase) times the low pairs' channel.
    fn table(&self, theta: Option<f64>, pairs: Option<&[[f64; 4]]>) -> (Vec<f64>, Vec<f64>) {
        let size = 1usize << self.kq;
        let (mut r, mut i) = (vec![0.0; size.max(4)], vec![0.0; size.max(4)]);
        for x in 0..size {
            let mut e = theta.map_or(ONE, |th| cis_neg(th, self.v[x]));
            if let Some(pt) = pairs {
                let mut s = 1.0;
                for (p, t) in pt.iter().enumerate().take(self.kq / 2) {
                    s *= t[(x >> (2 * p)) & 3];
                }
                e = cscale(e, s);
            }
            r[x] = e.re;
            i[x] = e.im;
        }
        (r, i)
    }
}

/// One diagonal: per-bit unit factors, the phase e^{-iθV} or none, the pairs' channel tables
/// (gg, gr, rg, rr) or none, and its low table.
struct Dg<'a> {
    f: &'a [[C; 2]],
    theta: Option<f64>,
    pairs: Option<&'a [[f64; 4]]>,
    q: &'a (Vec<f64>, Vec<f64>),
    qd: &'a Quad,
}

thread_local! {
    /// `diag_chunk`'s per-chunk table, one per thread (only `diag_chunk` touches it).
    static SEP: UnsafeCell<(Vec<f64>, Vec<f64>)> = const { UnsafeCell::new((Vec::new(), Vec::new())) };
}

/// The chunk with high bits h: sep[x_lo] so that diag(x) = sep[x_lo] · Q[x_lo] (split's
/// `chunk_table`, with the high pairs' channel in the scalar, and the doubling on vectors).
#[inline(always)]
unsafe fn chunk_table<T: V>(dg: &Dg, h: usize, sep: &mut (Vec<f64>, Vec<f64>)) {
    let qd = dg.qd;
    let (m, kq) = (qd.m, qd.kq);
    let size = 1usize << kq;
    sep.0.resize(size.max(4), 0.0);
    sep.1.resize(size.max(4), 0.0);
    let mut scalar = ONE;
    let mut vhi = 0.0;
    for q in kq..m {
        let bit = (h >> (q - kq)) & 1;
        scalar = cmul(scalar, dg.f[q][bit]);
        if bit == 1 && dg.theta.is_some() {
            for q2 in kq..q {
                if (h >> (q2 - kq)) & 1 == 1 {
                    vhi += qd.jb[q * m + q2];
                }
            }
        }
    }
    if let Some(th) = dg.theta {
        scalar = cmul(scalar, cis_neg(th, vhi));
    }
    if let Some(pt) = dg.pairs {
        let mut s = 1.0;
        for p in kq / 2..m / 2 {
            s *= pt[p][(h >> (2 * p - kq)) & 3];
        }
        scalar = cscale(scalar, s);
    }
    let mut ratio = [ONE; KQ];
    for q in 0..kq {
        let mut f1 = dg.f[q][1];
        if let Some(th) = dg.theta {
            let mut w = 0.0;
            for q2 in kq..m {
                if (h >> (q2 - kq)) & 1 == 1 {
                    w += qd.jb[q * m + q2];
                }
            }
            f1 = cmul(f1, cis_neg(th, w));
        }
        let f0 = dg.f[q][0];
        scalar = cmul(scalar, f0);
        ratio[q] = cmul(f1, conj(f0));
    }
    let (sr, si) = (sep.0.as_mut_ptr(), sep.1.as_mut_ptr());
    *sr = scalar.re;
    *si = scalar.im;
    let mut len = 1;
    for r in ratio.iter().take(kq) {
        if len < 4 {
            for x in 0..len {
                let c = cmul(
                    C {
                        re: *sr.add(x),
                        im: *si.add(x),
                    },
                    *r,
                );
                *sr.add(x + len) = c.re;
                *si.add(x + len) = c.im;
            }
        } else {
            let (rr, ri) = (T::splat(r.re), T::splat(r.im));
            let mut x = 0;
            while x < len {
                let (ar, ai) = (T::ld(sr.add(x)), T::ld(si.add(x)));
                ri.fnma(ai, rr.mul(ar)).st(sr.add(x + len));
                ri.fma(ar, rr.mul(ai)).st(si.add(x + len));
                x += 4;
            }
        }
        len *= 2;
    }
}

/// Over the chunk [off, off + 2^kq): x *= diag (x *= conj(diag) with `cj`); with `pair` (and
/// not `cj`), x *= diag/|diag|² instead (x *= diag when the diagonal has no channel, which is
/// unitary) and l *= conj(diag): the diagonal undone on conj(rho) and its adjoint on λ.
#[inline(always)]
unsafe fn diag_chunk<T: V>(x: St, pair: Option<St>, cj: bool, dg: &Dg, off: usize) {
    let len = 1usize << dg.qd.kq;
    // By pointer, so the vector work stays in the leaf (not in a closure for `LocalKey::with`).
    let sep = &mut *SEP.with(|cell| cell.get());
    chunk_table::<T>(dg, off >> dg.qd.kq, sep);
    let (sr, si) = (sep.0.as_ptr(), sep.1.as_ptr());
    let (qr, qi) = (dg.q.0.as_ptr(), dg.q.1.as_ptr());
    let mut t = 0;
    while t < len {
        let (ar, ai) = (T::ld(sr.add(t)), T::ld(si.add(t)));
        let (pr, pi) = (T::ld(qr.add(t)), T::ld(qi.add(t)));
        let er = pi.fnma(ai, pr.mul(ar));
        let ei = pi.fma(ar, pr.mul(ai));
        let o = off + t;
        let (xr, xi) = x.ld::<T>(o);
        if let Some(l) = pair {
            let (yr, yi) = l.ld::<T>(o);
            l.st(o, (ei.fma(yi, er.mul(yr)), ei.fnma(yr, er.mul(yi))));
            let (gr, gi) = if dg.pairs.is_some() {
                let s = ei.fma(ei, er.mul(er));
                (er.div(s), ei.div(s))
            } else {
                (er, ei)
            };
            x.st(o, (gi.fnma(xi, gr.mul(xr)), gi.fma(xr, gr.mul(xi))));
        } else if cj {
            x.st(o, (ei.fma(xi, er.mul(xr)), ei.fnma(xr, er.mul(xi))));
        } else {
            x.st(o, (ei.fnma(xi, er.mul(xr)), ei.fma(xr, er.mul(xi))));
        }
        t += 4;
    }
}

#[inline(always)]
unsafe fn diag_run<T: V>(x: St, pair: Option<St>, cj: bool, dg: &Dg, off: usize, len: usize) {
    let c = 1usize << dg.qd.kq;
    let mut o = off;
    while o < off + len {
        diag_chunk::<T>(x, pair, cj, dg, o);
        o += c;
    }
}

// ------------------------------------------------------------------ the pair passes

/// dst += w·src on one vector pair, re and im.
#[inline(always)]
unsafe fn axpy<T: V>(x: St, dst: usize, src: usize, w: T) {
    let (dr, di) = x.ld::<T>(dst);
    let (sr, si) = x.ld::<T>(src);
    x.st(dst, (w.fma(sr, dr), w.fma(si, di)));
}

/// The transfers of the block's pairs (p < k/2): gg += w_p·rr, or the adjoint rr += w_p·gg.
#[inline(always)]
unsafe fn trans_block<T: V>(x: St, off: usize, k: usize, w: &[f64], adj: bool) {
    let len = 1usize << k;
    for p in 0..(k / 2).min(w.len()) {
        let wp = w[p];
        if wp == 0.0 {
            continue;
        }
        if p == 0 {
            // in-vector: lanes (gg, gr, rg, rr); sw2 then sw1 puts lane 3 on lane 0 and back
            let wv = if adj {
                T::arr([0.0, 0.0, 0.0, wp])
            } else {
                T::arr([wp, 0.0, 0.0, 0.0])
            };
            let mut t = 0;
            while t < len {
                let o = off + t;
                let (xr, xi) = x.ld::<T>(o);
                x.st(o, (wv.fma(xr.sw2().sw1(), xr), wv.fma(xi.sw2().sw1(), xi)));
                t += 4;
            }
            continue;
        }
        let s = 1usize << (2 * p);
        let wv = T::splat(wp);
        let mut base = off;
        while base < off + len {
            let mut t = 0;
            while t < s {
                let (g, r) = (base + t, base + t + 3 * s);
                if adj {
                    axpy(x, r, g, wv)
                } else {
                    axpy(x, g, r, wv)
                };
                t += 4;
            }
            base += 4 * s;
        }
    }
}

/// The transfers of a tile group's pairs, on its rows.
#[inline(always)]
unsafe fn trans_tile<T: V>(x: St, base: usize, g: (usize, usize, usize), w: &[f64], adj: bool) {
    let (g0, g1, cb) = g;
    let c = 1usize << cb;
    let rows = 1usize << (g1 - g0);
    for p in g0 / 2..g1 / 2 {
        let wp = w.get(p).copied().unwrap_or(0.0);
        if wp == 0.0 {
            continue;
        }
        let wv = T::splat(wp);
        let rs = 1usize << (2 * p - g0);
        let mut r = 0;
        while r < rows {
            for rr in r..r + rs {
                let (og, or) = (base + (rr << g0), base + ((rr + 3 * rs) << g0));
                let mut t = 0;
                while t < c {
                    if adj {
                        axpy(x, or + t, og + t, wv)
                    } else {
                        axpy(x, og + t, or + t, wv)
                    };
                    t += 4;
                }
            }
            r += 4 * rs;
        }
    }
}

/// The loss channel on pair p: gg += rr, the rest of the pair 0; the adjoint rr = gg, gr and
/// rg 0. Scalar (a loss is once per atom and row at most).
unsafe fn lose(x: *mut f64, m: usize, p: usize, adj: bool) {
    let (bb, bk) = (1usize << (2 * p), 1usize << (2 * p + 1));
    for e in 0..1usize << m {
        if e & (bb | bk) != 0 {
            continue;
        }
        let (gg, gr, rg, rr) = (
            amp(x, e),
            amp(x, e | bb),
            amp(x, e | bk),
            amp(x, e | bb | bk),
        );
        if adj {
            (*rr.0, *rr.1) = (*gg.0, *gg.1);
        } else {
            (*gg.0, *gg.1) = (*gg.0 + *rr.0, *gg.1 + *rr.1);
            (*rr.0, *rr.1) = (0.0, 0.0);
        }
        (*gr.0, *gr.1, *rg.0, *rg.1) = (0.0, 0.0, 0.0, 0.0);
    }
}

// ------------------------------------------------------------------ work units, per ISA

/// A block's steps, in order.
#[derive(Clone, Copy)]
enum Op<'a> {
    /// transfers (weights by pair), adjoint or not
    T(&'a [f64], bool),
    /// a diagonal, conjugated or not
    D(&'a Dg<'a>, bool),
    /// R(β) on the block's bits
    R(&'a [(f64, f64)]),
    /// a diagonal, conjugated or not, on the other state given
    DL(&'a Dg<'a>, bool, St),
    /// a diagonal undone on this state, conj(rho), and its adjoint on the other, λ
    /// (`diag_chunk`'s pair)
    DP(&'a Dg<'a>, St),
    /// transfers, adjoint or not, on the other state given
    TL(&'a [f64], bool, St),
}

/// A tile's steps.
#[derive(Clone, Copy)]
enum TOp<'a> {
    T(&'a [f64], bool),
    R(&'a [(f64, f64)]),
    TL(&'a [f64], bool, St),
}

/// A block's steps; `W` is the leaf's group (split's `G`): the rotations take it, the rest
/// its 4-lane half.
#[inline(always)]
unsafe fn blk_ops<W: G>(x: St, ops: &[Op], off: usize, k: usize) {
    for op in ops {
        match *op {
            Op::T(w, adj) => trans_block::<W::H>(x, off, k, w, adj),
            Op::D(dg, cj) => diag_run::<W::H>(x, None, cj, dg, off, 1 << k),
            Op::R(rot) => super::block_rot_g::<W>(x, off, k, rot),
            Op::DL(dg, cj, y) => diag_run::<W::H>(y, None, cj, dg, off, 1 << k),
            Op::DP(dg, y) => diag_run::<W::H>(x, Some(y), false, dg, off, 1 << k),
            Op::TL(w, adj, y) => trans_block::<W::H>(y, off, k, w, adj),
        }
    }
}

#[inline(always)]
unsafe fn tile_ops<W: G>(x: St, ops: &[TOp], base: usize, g: (usize, usize, usize)) {
    for op in ops {
        match *op {
            TOp::T(w, adj) => trans_tile::<W::H>(x, base, g, w, adj),
            TOp::R(rot) => tile_rot_g::<W>(x, base, g, rot),
            TOp::TL(w, adj, y) => trans_tile::<W::H>(y, base, g, w, adj),
        }
    }
}

/// One block backward: the block steps `pre` on (conj(rho), λ) (b's, and λ's through `Op::DL`
/// and `Op::TL`), then R(β) on the low bits with the reductions (split's `block_back`).
#[inline(always)]
unsafe fn blk_back<W: G>(
    b: St,
    l: St,
    off: usize,
    k: usize,
    m: usize,
    rot: &[(f64, f64)],
    pre: &[Op],
    acc: Option<&mut [Acc]>,
) {
    let len = 1usize << k;
    blk_ops::<W>(b, pre, off, k);
    let want = acc.is_some();
    let (s0, s1) = lanes2_back_g::<W>(b, l, off, len, rot[0], rot[1], want);
    let mut acc = acc;
    if let Some(a) = acc.as_deref_mut() {
        fold_lanes(&s0, 0, &mut a[m - 1]);
        fold_lanes(&s1, 1, &mut a[m - 2]);
    }
    for q in 2..k {
        let st = 1usize << q;
        let (c, s) = (W::splat(rot[q].0), W::splat(rot[q].1));
        let mut red = Red::<W::H>::zero();
        let mut base = off;
        while base < off + len {
            let mut t = 0;
            while t < st {
                let r = if want { Some(&mut red) } else { None };
                pair_back_g(b, l, base + t, base + t + st, c, s, r);
                t += 4;
            }
            base += 2 * st;
        }
        if let Some(a) = acc.as_deref_mut() {
            fold_full(&red, &mut a[m - 1 - q]);
        }
    }
}

#[derive(Clone, Copy)]
struct Kern {
    blk: unsafe fn(St, &[Op], usize, usize),
    tile: unsafe fn(St, &[TOp], usize, (usize, usize, usize)),
    back_blk: unsafe fn(St, St, usize, usize, usize, &[(f64, f64)], &[Op], Option<&mut [Acc]>),
    back_tile:
        unsafe fn(St, St, usize, (usize, usize, usize), usize, &[(f64, f64)], Option<&mut [Acc]>),
}

/// The leaves, compiled per instruction set as split's `kern_table!` (the generic kernels
/// above are `#[inline(always)]`, so they become the leaf's own code).
macro_rules! dm_table {
    ($modname:ident, $g:ty $(, $feat:literal)?) => {
        mod $modname {
            use super::{Acc, Kern, Op, St, TOp};
            $(#[target_feature(enable = $feat)])?
            unsafe fn blk(x: St, ops: &[Op], off: usize, k: usize) {
                super::blk_ops::<$g>(x, ops, off, k)
            }
            $(#[target_feature(enable = $feat)])?
            unsafe fn tile(x: St, ops: &[TOp], base: usize, g: (usize, usize, usize)) {
                super::tile_ops::<$g>(x, ops, base, g)
            }
            $(#[target_feature(enable = $feat)])?
            unsafe fn back_blk(b: St, l: St, off: usize, k: usize, m: usize, rot: &[(f64, f64)], pre: &[Op], acc: Option<&mut [Acc]>) {
                super::blk_back::<$g>(b, l, off, k, m, rot, pre, acc)
            }
            $(#[target_feature(enable = $feat)])?
            unsafe fn back_tile(b: St, l: St, base: usize, g: (usize, usize, usize), m: usize, rot: &[(f64, f64)], acc: Option<&mut [Acc]>) {
                crate::tile_back_g::<$g>(b, l, base, g, m, rot, acc)
            }
            pub(super) const KERN: Kern = Kern { blk, tile, back_blk, back_tile };
        }
    };
}
dm_table!(d_scalar, crate::Pair<crate::S4>);
#[cfg(target_arch = "x86_64")]
dm_table!(d_avx2, crate::Pair<crate::avx::A4>, "avx2,fma");
#[cfg(target_arch = "x86_64")]
dm_table!(d_avx512, crate::avx512::G8, "avx512f,avx2,fma");

/// The leaf for a call; `wide`: whether the AVX-512 table may run. Only a forward run that
/// keeps no checkpoints takes it: a gradient run's (its forward and `dm_backward`) was slower
/// on it at N = 4 (rust4-perf, Ice Lake), so it runs the AVX2 table, with the same bits.
/// Off x86_64 only the scalar table exists, so `wide` is unused there.
#[cfg_attr(not(target_arch = "x86_64"), allow(unused_variables))]
fn kern(wide: bool) -> &'static Kern {
    match crate::isa() {
        #[cfg(target_arch = "x86_64")]
        crate::Isa::Avx512 if wide => &d_avx512::KERN,
        #[cfg(target_arch = "x86_64")]
        crate::Isa::Avx512 => &d_avx2::KERN,
        #[cfg(target_arch = "x86_64")]
        crate::Isa::Avx2 => &d_avx2::KERN,
        crate::Isa::Scalar => &d_scalar::KERN,
    }
}

// ------------------------------------------------------------------ passes

unsafe fn blocks(kn: &Kern, x: St, sh: &Shape, ops: &[Op], par: bool) {
    let nb = (1usize << sh.m) >> sh.k;
    let f = |i: usize| unsafe { (kn.blk)(x, ops, i << sh.k, sh.k) };
    if par && nb > 1 {
        (0..nb).into_par_iter().for_each(f);
    } else {
        (0..nb).for_each(f);
    }
}

unsafe fn tiles(kn: &Kern, x: St, sh: &Shape, ops: &[TOp], par: bool) {
    for &g in &sh.groups {
        let (g0, g1, cb) = g;
        let count = (1usize << sh.m) >> (g1 - g0) >> cb;
        let f = |i: usize| unsafe { (kn.tile)(x, ops, tile_base(i, g0, g1, cb), g) };
        if par {
            (0..count).into_par_iter().for_each(f);
        } else {
            (0..count).for_each(f);
        }
    }
}

/// One rotation layer backward on (conj(rho), λ) at R(β)'s output, with the reductions, after
/// the block steps `pre` (`blk_back`): each block's and tile's sums are kept apart and added in
/// index order, so the result is the same whether the blocks run on threads or not.
#[allow(clippy::too_many_arguments)]
unsafe fn layer_back(
    kn: &Kern,
    b: St,
    l: St,
    sh: &Shape,
    rot: &[(f64, f64)],
    pre: &[Op],
    acc: Option<&mut [Acc]>,
    par: bool,
) {
    let (m, k) = (sh.m, sh.k);
    let d = 1usize << m;
    let want = acc.is_some();
    if d == 1 << k {
        // one block, no tiles: its sums straight into acc (the same with threads or without)
        (kn.back_blk)(b, l, 0, k, m, rot, pre, acc);
        return;
    }
    let fresh = || vec![[C::default(); 4]; if want { m } else { 0 }];
    let blk = |i: usize| {
        let mut a = fresh();
        let r = if want { Some(a.as_mut_slice()) } else { None };
        unsafe { (kn.back_blk)(b, l, i << k, k, m, rot, pre, r) };
        a
    };
    let nb = d >> k;
    let parts: Vec<Vec<Acc>> = if par && nb > 1 {
        (0..nb).into_par_iter().map(blk).collect()
    } else {
        (0..nb).map(blk).collect()
    };
    let mut sums = fresh();
    sum_into(&mut sums, &parts);
    for &g in &sh.groups {
        let tile = |i: usize| {
            let mut a = fresh();
            let r = if want { Some(a.as_mut_slice()) } else { None };
            unsafe { (kn.back_tile)(b, l, tile_base(i, g.0, g.1, g.2), g, m, rot, r) };
            a
        };
        let count = d >> (g.1 - g.0) >> g.2;
        let parts: Vec<Vec<Acc>> = if par {
            (0..count).into_par_iter().map(tile).collect()
        } else {
            (0..count).map(tile).collect()
        };
        sum_into(&mut sums, &parts);
    }
    if let Some(acc) = acc {
        sum_into(acc, &[sums]);
    }
}

// ------------------------------------------------------------------ cells

/// What doesn't depend on the row: the channels' pair tables and transfer weights at τ/2
/// (e: the cell's ends) and τ (i: between substeps), and θ = τ/2.
///
/// For running conj(rho) back (`rev`): the transfers' negated weights (T⁻¹: gg -= w·rr).
struct Chan {
    theta: f64,
    pe: Option<Vec<[f64; 4]>>,
    pi: Option<Vec<[f64; 4]>>,
    we: Option<Vec<f64>>,
    wi: Option<Vec<f64>>,
    we_neg: Option<Vec<f64>>,
    wi_neg: Option<Vec<f64>>,
    /// True when a cell's inverse channels scale no entry by more than `GROWTH`: over a cell
    /// (n_sub·τ of channel time), Π_i e^{(Γ₁ + max(Γ₁, Γ₁/2 + Γ_φ))·n_sub·τ} (the diagonals'
    /// 1/e and 1/c, and the transfers' 1 + w ≤ e^{Γ₁t})
    rev: bool,
}

fn chan(n: usize, n_sub: usize, tau: f64, relax: &[f64], dephase: &[f64]) -> Chan {
    let any = relax.iter().chain(dephase).any(|&r| r > 0.0);
    let relaxes = relax.iter().any(|&r| r > 0.0);
    let at = |t: f64| -> (Option<Vec<[f64; 4]>>, Option<Vec<f64>>) {
        let pairs = (0..n)
            .map(|p| {
                let i = n - 1 - p;
                let e = (-relax[i] * t).exp();
                let c = (-(relax[i] / 2.0 + dephase[i]) * t).exp();
                [1.0, c, c, e]
            })
            .collect();
        let w = (0..n).map(|p| -(-relax[n - 1 - p] * t).exp_m1()).collect();
        (any.then_some(pairs), if relaxes { Some(w) } else { None })
    };
    let (pe, we) = at(tau / 2.0);
    let (pi, wi) = at(tau);
    let neg = |w: &Option<Vec<f64>>| w.as_ref().map(|v| v.iter().map(|x| -x).collect());
    let rate: f64 = relax
        .iter()
        .zip(dephase)
        .map(|(&r, &f)| r + r.max(r / 2.0 + f))
        .sum();
    Chan {
        theta: 0.5 * tau,
        we_neg: neg(&we),
        wi_neg: neg(&wi),
        rev: (rate * n_sub as f64 * tau).exp() <= GROWTH,
        pe,
        pi,
        we,
        wi,
    }
}

/// The diagonals' kinds (`Ctx::q`'s index): Y at a cell's start (P½ M(τ/2)), Y between
/// substeps (P½ M(τ)), X (P½), M at a cell's end (M(τ/2)), and Z, an X and the next Y merged
/// when no transfer comes between them (P M(τ); across a cell's end, M(τ/2)² = M(τ)).
const YE: usize = 0;
const YI: usize = 1;
const XK: usize = 2;
const ME: usize = 3;
const ZK: usize = 4;

impl Chan {
    /// A kind's phase angle and pair tables.
    fn spec(&self, kind: usize) -> (Option<f64>, Option<&[[f64; 4]]>) {
        match kind {
            YE => (Some(self.theta), self.pe.as_deref()),
            YI => (Some(self.theta), self.pi.as_deref()),
            XK => (Some(self.theta), None),
            ME => (None, self.pe.as_deref()),
            _ => (Some(2.0 * self.theta), self.pi.as_deref()),
        }
    }

    /// The kinds a run uses: with transfers, every one but Z; without, Y_e and Z.
    fn kinds(&self) -> [bool; 5] {
        if self.we.is_some() {
            [true, true, true, self.pe.is_some(), false]
        } else {
            [true, false, false, false, true]
        }
    }
}

/// One positions row's tables: its couplings and the diagonals' low tables (empty when unused).
struct Ctx {
    qd: Quad,
    q: [(Vec<f64>, Vec<f64>); 5],
}

fn ctx(n: usize, j: &[f64], ch: &Chan) -> Ctx {
    let qd = Quad::new(n, j);
    let used = ch.kinds();
    let q = std::array::from_fn(|kind| {
        if used[kind] {
            let (th, pairs) = ch.spec(kind);
            qd.table(th, pairs)
        } else {
            (vec![], vec![])
        }
    });
    Ctx { qd, q }
}

/// u's index (in [2N]: uᵢ, then ūᵢ) of the gate on bit q.
fn gate_of(n: usize, q: usize) -> usize {
    let a = 2 * n - 1 - q;
    if a.is_multiple_of(2) {
        a / 2
    } else {
        n + a / 2
    }
}

/// A cell's gates by bit: R(β)'s (c, s); D_r's, D_l's and their products' factors (`carry`:
/// the previous cell's D_l times this one's D_r).
struct Cell {
    rot: Vec<(f64, f64)>,
    fr: Vec<[C; 2]>,
    fl: Vec<[C; 2]>,
    flfr: Vec<[C; 2]>,
    carry: Vec<[C; 2]>,
}

fn sides(n: usize, u: &[C]) -> (Vec<(f64, f64)>, Vec<[C; 2]>, Vec<[C; 2]>) {
    let (mut rot, mut fr, mut fl) = (vec![], vec![], vec![]);
    for q in 0..2 * n {
        let e = &u[4 * gate_of(n, q)..4 * gate_of(n, q) + 4];
        let f = factor([e[0], e[1], e[2], e[3]]);
        rot.push((f.c, f.s));
        fr.push([ONE, f.r1]);
        fl.push(f.l);
    }
    (rot, fr, fl)
}

fn times(a: &[[C; 2]], b: &[[C; 2]]) -> Vec<[C; 2]> {
    a.iter()
        .zip(b)
        .map(|(x, y)| [cmul(x[0], y[0]), cmul(x[1], y[1])])
        .collect()
}

/// Cell c of a row's u [cells, 2N, 2, 2].
fn cell(n: usize, u: &[C], c: usize) -> Cell {
    let w = 8 * n;
    let (rot, fr, fl) = sides(n, &u[c * w..(c + 1) * w]);
    let carry = if c > 0 {
        times(&sides(n, &u[(c - 1) * w..c * w]).2, &fr)
    } else {
        fr.clone()
    };
    Cell {
        flfr: times(&fl, &fr),
        rot,
        fr,
        fl,
        carry,
    }
}

/// A diagonal's per-bit factors.
#[derive(Clone, Copy)]
enum F {
    Ones,
    Fr,
    Fl,
    FlFr,
    Carry,
}

/// A cell's steps, in order.
#[derive(Clone, Copy)]
enum Ev {
    /// a diagonal: its kind and factors
    D(usize, F),
    /// the transfers, between substeps (τ) or not (τ/2)
    T(bool),
    /// the rotation layer R(β)
    R,
    /// the loss on a pair
    L(usize),
}

/// Everything a row's cells read.
struct Run<'a> {
    kn: &'a Kern,
    sh: Shape,
    n: usize,
    n_sub: usize,
    ch: &'a Chan,
    ones: Vec<[C; 2]>,
}

impl Run<'_> {
    /// Cell c's steps for a row with these losses (`_density.Density._cell`'s order, with D's
    /// transfer before its diagonal and adjacent diagonals merged).
    fn events(&self, c: usize, cells: usize, lost: Option<&[i64]>) -> Vec<Ev> {
        let gone = |cell: usize| lost.is_some_and(|l| l.contains(&(cell as i64)));
        let mut ev = vec![];
        if self.ch.we.is_some() {
            for s in 0..self.n_sub {
                ev.extend([Ev::T(s > 0), Ev::D(if s == 0 { YE } else { YI }, F::Fr)]);
                ev.extend([Ev::R, Ev::D(XK, F::Fl)]);
            }
            ev.push(Ev::T(false));
            if self.ch.pe.is_some() {
                ev.push(Ev::D(ME, F::Ones));
            }
        } else {
            // X·M(τ/2) at a cell's end waits for the next cell's Y, unless a loss comes first
            let carried = c > 0 && !gone(c - 1);
            ev.push(if carried {
                Ev::D(ZK, F::Carry)
            } else {
                Ev::D(YE, F::Fr)
            });
            ev.push(Ev::R);
            for _ in 1..self.n_sub {
                ev.extend([Ev::D(ZK, F::FlFr), Ev::R]);
            }
            if c + 1 == cells || gone(c) {
                ev.push(Ev::D(YE, F::Fl));
            }
        }
        if let Some(l) = lost {
            for i in 0..self.n {
                if l[i] == c as i64 {
                    ev.push(Ev::L(self.n - 1 - i));
                }
            }
        }
        ev
    }

    fn dg<'b>(&'b self, cx: &'b Ctx, cl: &'b Cell, kind: usize, f: F) -> Dg<'b> {
        let (theta, pairs) = self.ch.spec(kind);
        let f = match f {
            F::Ones => &self.ones,
            F::Fr => &cl.fr,
            F::Fl => &cl.fl,
            F::FlFr => &cl.flfr,
            F::Carry => &cl.carry,
        };
        Dg {
            f,
            theta,
            pairs,
            q: &cx.q[kind],
            qd: &cx.qd,
        }
    }

    fn weights(&self, inner: bool) -> &[f64] {
        let w = if inner { &self.ch.wi } else { &self.ch.we };
        w.as_deref().unwrap_or(&[])
    }

    fn weights_neg(&self, inner: bool) -> &[f64] {
        let w = if inner {
            &self.ch.wi_neg
        } else {
            &self.ch.we_neg
        };
        w.as_deref().unwrap_or(&[])
    }

    /// The steps forward on x, in place: block steps gathered into one pass until a rotation,
    /// a transfer (whose tiled pairs go first) or a loss; `on_r(k)` after the k-th rotation.
    unsafe fn exec(
        &self,
        cx: &Ctx,
        cl: &Cell,
        evs: &[Ev],
        x: *mut f64,
        par: bool,
        on_r: &mut dyn FnMut(usize),
    ) {
        let (kn, sh) = (self.kn, &self.sh);
        let (st, tiled) = (St(P(x)), !sh.groups.is_empty());
        let dgs: Vec<Option<Dg>> = evs
            .iter()
            .map(|e| match *e {
                Ev::D(kind, f) => Some(self.dg(cx, cl, kind, f)),
                _ => None,
            })
            .collect();
        let mut ops: Vec<Op> = Vec::with_capacity(8);
        let mut rots = 0;
        for (e, dg) in evs.iter().zip(&dgs) {
            match *e {
                Ev::D(..) => {
                    if let Some(dg) = dg {
                        ops.push(Op::D(dg, false));
                    }
                }
                Ev::T(inner) => {
                    let w = self.weights(inner);
                    if tiled {
                        flush_ops(kn, st, sh, &mut ops, par);
                        tiles(kn, st, sh, &[TOp::T(w, false)], par);
                    }
                    ops.push(Op::T(w, false));
                }
                Ev::R => {
                    ops.push(Op::R(&cl.rot));
                    flush_ops(kn, st, sh, &mut ops, par);
                    if tiled {
                        tiles(kn, st, sh, &[TOp::R(&cl.rot)], par);
                    }
                    on_r(rots);
                    rots += 1;
                }
                Ev::L(p) => {
                    flush_ops(kn, st, sh, &mut ops, par);
                    lose(x, sh.m, p, false);
                }
            }
        }
        flush_ops(kn, st, sh, &mut ops, par);
    }

    /// The steps' adjoint on λ, in reverse: each rotation's from `state(k)`, conj(rho) at the
    /// k-th rotation's output, with its reductions into `acc`.
    unsafe fn exec_back(
        &self,
        cx: &Ctx,
        cl: &Cell,
        evs: &[Ev],
        lam: *mut f64,
        state: &mut dyn FnMut(usize) -> *mut f64,
        mut acc: Option<&mut [Acc]>,
        par: bool,
    ) {
        let (kn, sh) = (self.kn, &self.sh);
        let (l, tiled) = (St(P(lam)), !sh.groups.is_empty());
        let dgs: Vec<Option<Dg>> = evs
            .iter()
            .map(|e| match *e {
                Ev::D(kind, f) => Some(self.dg(cx, cl, kind, f)),
                _ => None,
            })
            .collect();
        let mut ops: Vec<Op> = Vec::with_capacity(8);
        let mut rots = evs.iter().filter(|e| matches!(e, Ev::R)).count();
        for (e, dg) in evs.iter().zip(&dgs).rev() {
            match *e {
                Ev::D(..) => {
                    if let Some(dg) = dg {
                        ops.push(Op::D(dg, true));
                    }
                }
                Ev::T(inner) => {
                    let w = self.weights(inner);
                    flush_ops(kn, l, sh, &mut ops, par);
                    if tiled {
                        tiles(kn, l, sh, &[TOp::T(w, true)], par);
                    }
                    ops.push(Op::T(w, true));
                }
                Ev::R => {
                    flush_ops(kn, l, sh, &mut ops, par);
                    rots -= 1;
                    let b = St(P(state(rots)));
                    layer_back(kn, b, l, sh, &cl.rot, &[], acc.as_deref_mut(), par);
                }
                Ev::L(p) => {
                    flush_ops(kn, l, sh, &mut ops, par);
                    lose(lam, sh.m, p, true);
                }
            }
        }
        flush_ops(kn, l, sh, &mut ops, par);
    }

    /// The steps' adjoint on λ, in reverse, with conj(rho) (`b`, at the steps' end) run back
    /// with it: each diagonal and transfer undone on b in λ's pass, each rotation's sweep on
    /// (b, λ) with its reductions into `acc` (fused with the block steps before it). b's steps
    /// before the cell's first rotation are skipped (it isn't read again). No losses (the caller
    /// takes their adjoint first).
    #[allow(clippy::too_many_arguments)]
    unsafe fn exec_rev(
        &self,
        cx: &Ctx,
        cl: &Cell,
        evs: &[Ev],
        b: *mut f64,
        lam: *mut f64,
        mut acc: Option<&mut [Acc]>,
        par: bool,
    ) {
        let (kn, sh) = (self.kn, &self.sh);
        let (bs, l, tiled) = (St(P(b)), St(P(lam)), !sh.groups.is_empty());
        let dgs: Vec<Option<Dg>> = evs
            .iter()
            .map(|e| match *e {
                Ev::D(kind, f) => Some(self.dg(cx, cl, kind, f)),
                _ => None,
            })
            .collect();
        let mut ops: Vec<Op> = Vec::with_capacity(8);
        let mut rots = evs.iter().filter(|e| matches!(e, Ev::R)).count();
        for (e, dg) in evs.iter().zip(&dgs).rev() {
            match *e {
                Ev::D(..) => {
                    if let Some(dg) = dg {
                        ops.push(if rots > 0 {
                            Op::DP(dg, l)
                        } else {
                            Op::DL(dg, true, l)
                        });
                    }
                }
                Ev::T(inner) => {
                    let (w, wn) = (self.weights(inner), self.weights_neg(inner));
                    flush_ops(kn, bs, sh, &mut ops, par);
                    if tiled {
                        let both = [TOp::T(wn, false), TOp::TL(w, true, l)];
                        tiles(
                            kn,
                            bs,
                            sh,
                            if rots > 0 { &both[..] } else { &both[1..] },
                            par,
                        );
                    }
                    if rots > 0 {
                        ops.push(Op::T(wn, false));
                    }
                    ops.push(Op::TL(w, true, l));
                }
                Ev::R => {
                    rots -= 1;
                    layer_back(kn, bs, l, sh, &cl.rot, &ops, acc.as_deref_mut(), par);
                    ops.clear();
                }
                Ev::L(_) => unreachable!("a cell's losses are taken before it"),
            }
        }
        flush_ops(kn, bs, sh, &mut ops, par);
    }

    /// One row forward through every cell, in place; `keep` (pointer and stride, in the call's
    /// layout): with `Chan::rev`, slot c + 1 gets cell c's end before its losses (slot 0 isn't
    /// written), else slot c gets cell c's input.
    unsafe fn forward_row(
        &self,
        cx: &Ctx,
        x: *mut f64,
        u: &[C],
        cells: usize,
        lost: Option<&[i64]>,
        keep: Option<(*mut C, usize)>,
        par: bool,
    ) {
        let (m, d) = (self.sh.m, 1usize << self.sh.m);
        let sw = swaps(self.n);
        relayout(x, m, &sw, false);
        let rev = self.ch.rev;
        for c in 0..cells {
            let cl = cell(self.n, u, c);
            let evs = self.events(c, cells, lost);
            let Some((k, stride)) = keep else {
                self.exec(cx, &cl, &evs, x, par, &mut |_| {});
                continue;
            };
            if rev {
                // the cell's end before its losses, where its adjoint starts
                let at = losses_at(&evs);
                self.exec(cx, &cl, &evs[..at], x, par, &mut |_| {});
                std::ptr::copy_nonoverlapping(x as *const C, k.add((c + 1) * stride), d);
                self.exec(cx, &cl, &evs[at..], x, par, &mut |_| {});
            } else {
                std::ptr::copy_nonoverlapping(x as *const C, k.add(c * stride), d);
                self.exec(cx, &cl, &evs, x, par, &mut |_| {});
            }
        }
        relayout(x, m, &sw, true);
    }

    /// One row's adjoint: λ (the cotangent of rho(T)) becomes rho₀'s, in place; the row's
    /// grad_u ([cells, 2N, 2, 2], `gu`) is written. With `Chan::rev`, each cell's losses'
    /// adjoint, then the cell run back from its kept end with conj(rho) (`exec_rev`); else
    /// every cell recomputed from its kept input, keeping the state after each rotation (the
    /// last in the work buffer).
    unsafe fn backward_row(
        &self,
        cx: &Ctx,
        lam: *mut f64,
        u: &[C],
        cells: usize,
        lost: Option<&[i64]>,
        keep: (*const C, usize),
        gu: Option<*mut C>,
        par: bool,
    ) {
        let (n, n_sub, m) = (self.n, self.n_sub, self.sh.m);
        let d = 1usize << m;
        let sw = swaps(n);
        relayout(lam, m, &sw, false);
        let mut work = vec![0.0f64; 2 * d];
        let mut store: Vec<f64> = vec![];
        let x = work.as_mut_ptr();
        let mut acc = vec![[C::default(); 4]; m];
        for c in (0..cells).rev() {
            let cl = cell(n, u, c);
            let evs = self.events(c, cells, lost);
            let a = if gu.is_some() {
                Some(acc.as_mut_slice())
            } else {
                None
            };
            if self.ch.rev {
                let at = losses_at(&evs);
                for e in evs[at..].iter().rev() {
                    if let Ev::L(p) = *e {
                        lose(lam, m, p, true);
                    }
                }
                std::ptr::copy_nonoverlapping(keep.0.add((c + 1) * keep.1), x as *mut C, d);
                negate_im(x, d);
                self.exec_rev(cx, &cl, &evs[..at], x, lam, a, par);
            } else {
                store.resize(2 * d * (n_sub - 1), 0.0);
                self.recompute_back(cx, &cl, &evs, x, store.as_mut_ptr(), lam, keep, c, a, par);
            }
            if let Some(gu) = gu {
                flush(
                    &mut acc,
                    &u[c * 8 * n..(c + 1) * 8 * n],
                    gu.add(c * 8 * n),
                    n,
                );
            }
        }
        relayout(lam, m, &sw, true);
    }

    /// Cell c's adjoint on λ by recomputing it from its kept input into `x`, keeping the state
    /// after each rotation (in `sp`, the last in `x`).
    #[allow(clippy::too_many_arguments)]
    unsafe fn recompute_back(
        &self,
        cx: &Ctx,
        cl: &Cell,
        evs: &[Ev],
        x: *mut f64,
        sp: *mut f64,
        lam: *mut f64,
        keep: (*const C, usize),
        c: usize,
        a: Option<&mut [Acc]>,
        par: bool,
    ) {
        let (n_sub, d) = (self.n_sub, 1usize << self.sh.m);
        std::ptr::copy_nonoverlapping(keep.0.add(c * keep.1), x as *mut C, d);
        let last = evs.iter().rposition(|e| matches!(e, Ev::R)).unwrap_or(0);
        self.exec(cx, cl, &evs[..=last], x, par, &mut |k| {
            if k + 1 < n_sub {
                std::ptr::copy_nonoverlapping(x, sp.add(2 * d * k), 2 * d);
            }
        });
        let mut state = |k: usize| {
            if k + 1 < n_sub {
                std::ptr::copy_nonoverlapping(sp.add(2 * d * k), x, 2 * d);
            }
            negate_im(x, d);
            x
        };
        self.exec_back(cx, cl, evs, lam, &mut state, a, par);
    }
}

/// Where a cell's losses start (they end it), or its length.
fn losses_at(evs: &[Ev]) -> usize {
    evs.iter()
        .position(|e| matches!(e, Ev::L(_)))
        .unwrap_or(evs.len())
}

/// x = conj(x) over d amplitudes in AoSoA-4.
unsafe fn negate_im(x: *mut f64, d: usize) {
    for grp in 0..d / 4 {
        for e in 4..8 {
            *x.add(8 * grp + e) = -*x.add(8 * grp + e);
        }
    }
}

/// The gathered block steps as one pass, then none.
unsafe fn flush_ops(kn: &Kern, x: St, sh: &Shape, ops: &mut Vec<Op>, par: bool) {
    if !ops.is_empty() {
        blocks(kn, x, sh, ops, par);
        ops.clear();
    }
}

/// grad_u of one cell from its reductions (split's `flush`): G = D_l G' D_l^H, grad = G u.
unsafe fn flush(acc: &mut [Acc], u: &[C], out: *mut C, n: usize) {
    for gidx in 0..2 * n {
        let a = if gidx < n {
            2 * gidx
        } else {
            2 * (gidx - n) + 1
        };
        let gp = acc[a];
        let m = &u[4 * gidx..4 * gidx + 4];
        let l = factor([m[0], m[1], m[2], m[3]]).l;
        let g = [
            gp[0],
            cmul(cmul(l[0], conj(l[1])), gp[1]),
            cmul(cmul(l[1], conj(l[0])), gp[2]),
            gp[3],
        ];
        let o = out.add(4 * gidx);
        *o = cadd(cmul(g[0], m[0]), cmul(g[1], m[2]));
        *o.add(1) = cadd(cmul(g[0], m[1]), cmul(g[1], m[3]));
        *o.add(2) = cadd(cmul(g[2], m[0]), cmul(g[3], m[2]));
        *o.add(3) = cadd(cmul(g[2], m[1]), cmul(g[3], m[3]));
        acc[a] = [C::default(); 4];
    }
}

// ------------------------------------------------------------------ python

/// The checked inputs both calls share.
struct Inputs<'a> {
    cells: usize,
    u: &'a [C],
    j: &'a [f64],
    j_rows: usize,
    lost: Option<&'a [i64]>,
    ch: Chan,
}

#[allow(clippy::too_many_arguments)]
fn inputs<'a>(
    rows: usize,
    n: usize,
    u: &'a PyReadonlyArrayDyn<'_, C>,
    cells: usize,
    n_sub: usize,
    tau: f64,
    j: &'a PyReadonlyArrayDyn<'_, f64>,
    j_rows: usize,
    relax: &PyReadonlyArrayDyn<'_, f64>,
    dephase: &PyReadonlyArrayDyn<'_, f64>,
    loss: &'a Option<PyReadonlyArrayDyn<'_, i64>>,
) -> PyResult<Inputs<'a>> {
    check((1..=12).contains(&n), "n must be 1..=12")?;
    check(rows >= 1 && n_sub >= 1, "rows and n_sub must be at least 1")?;
    check(
        tau.is_finite() && tau > 0.0,
        "tau must be positive and finite",
    )?;
    check(
        j_rows == 1 || j_rows == rows,
        "couplings: one row, or one per row",
    )?;
    let us = ro(u, "u", rows * cells * 2 * n * 4)?;
    let js = ro(j, "j", j_rows * n * n)?;
    check(js.iter().all(|v| v.is_finite()), "couplings must be finite")?;
    let rs = ro(relax, "relax", n)?;
    let ds = ro(dephase, "dephase", n)?;
    check(
        rs.iter().chain(ds).all(|&r| r.is_finite() && r >= 0.0),
        "rates must be finite and >= 0",
    )?;
    let lost = match loss {
        Some(l) => Some(ro(l, "loss", rows * n)?),
        None => None,
    };
    Ok(Inputs {
        cells,
        u: us,
        j: js,
        j_rows,
        lost,
        ch: chan(n, n_sub, tau, rs, ds),
    })
}

/// p + offset (a function of the whole wrapper, so a closure captures the Send + Sync `Pc`,
/// not its pointer field).
#[inline(always)]
unsafe fn at(p: Pc, offset: usize) -> *mut C {
    p.0.add(offset)
}

/// Rows on threads at once up to 2^16 entries (N = 8), each row's passes on threads from PAR_D
/// entries when rows alone don't fill the pool. Results don't depend on either choice (the
/// forward has no sums; the adjoint's are taken block by block in a fixed order), only speed and
/// memory do: an adjoint row holds a work state (and its n_sub - 1 states when it recomputes a
/// cell), so only as many rows run at once as there are threads, or rows.
fn rows_of<F: Fn(usize, bool) + Sync>(b: usize, d: usize, row: F) {
    let by_rows = b > 1 && d <= 1 << 16;
    let inner = d >= PAR_D && (!by_rows || b < rayon::current_num_threads());
    if by_rows {
        (0..b).into_par_iter().for_each(|r| row(r, inner));
    } else {
        for r in 0..b {
            row(r, inner);
        }
    }
}

/// rho [R, D²] (complex128, ket bits high) in place through every cell. u: [R, cells, 2N, 2, 2]
/// (uᵢ, then ūᵢ); tau: a substep; j: couplings [J_rows, N, N] (atom order); relax, dephase: Γ₁
/// and Γ_φ [N]; loss: [R, N] int64 (the cell after which atom i is lost; any other value: not
/// lost), or None; keep: [cells + 1, R, D²], the adjoint's checkpoints (`Run::forward_row`), or
/// None.
#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (rho, rows, n, u, cells, n_sub, tau, j, j_rows, relax, dephase, loss, keep))]
pub(crate) fn dm_forward(
    py: Python<'_>,
    mut rho: PyReadwriteArrayDyn<'_, C>,
    rows: usize,
    n: usize,
    u: PyReadonlyArrayDyn<'_, C>,
    cells: usize,
    n_sub: usize,
    tau: f64,
    j: PyReadonlyArrayDyn<'_, f64>,
    j_rows: usize,
    relax: PyReadonlyArrayDyn<'_, f64>,
    dephase: PyReadonlyArrayDyn<'_, f64>,
    loss: Option<PyReadonlyArrayDyn<'_, i64>>,
    keep: Option<PyReadwriteArrayDyn<'_, C>>,
) -> PyResult<()> {
    let inp = inputs(
        rows, n, &u, cells, n_sub, tau, &j, j_rows, &relax, &dephase, &loss,
    )?;
    let d = 1usize << (2 * n);
    let xs = rw(&mut rho, "rho", rows * d)?;
    let mut keep = keep;
    let kp = match keep.as_mut() {
        Some(k) => Some(Pc(rw(k, "keep", (cells + 1) * rows * d)?.as_mut_ptr())),
        None => None,
    };
    let x0 = Pc(xs.as_mut_ptr());
    let kn = kern(kp.is_none());
    py.allow_threads(|| {
        crate::pooled(|| {
            let run = Run {
                kn,
                sh: shape(2 * n),
                n,
                n_sub,
                ch: &inp.ch,
                ones: vec![[ONE, ONE]; 2 * n],
            };
            let shared = (inp.j_rows == 1).then(|| ctx(n, inp.j, &inp.ch));
            rows_of(rows, d, |r, par| unsafe {
                let own;
                let cx = match &shared {
                    Some(c) => c,
                    None => {
                        own = ctx(n, &inp.j[r * n * n..(r + 1) * n * n], &inp.ch);
                        &own
                    }
                };
                let ur = &inp.u[r * cells * 8 * n..(r + 1) * cells * 8 * n];
                let lost = inp.lost.map(|l| &l[r * n..(r + 1) * n]);
                let k = kp.map(|k| (at(k, r * d), rows * d));
                let x = at(x0, r * d) as *mut f64;
                run.forward_row(cx, x, ur, inp.cells, lost, k, par);
            });
        })
    });
    Ok(())
}

/// The adjoint of `dm_forward` on lam [R, D²] in place: in, the cotangent of rho(T); out,
/// rho₀'s. keep: the forward's [cells + 1, R, D²]; grad_u: [R, cells, 2N, 2, 2] (u's cotangent,
/// written), or None. The other arguments are the forward's.
#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (lam, grad_u, rows, n, u, cells, n_sub, tau, j, j_rows, relax, dephase, loss, keep))]
pub(crate) fn dm_backward(
    py: Python<'_>,
    mut lam: PyReadwriteArrayDyn<'_, C>,
    grad_u: Option<PyReadwriteArrayDyn<'_, C>>,
    rows: usize,
    n: usize,
    u: PyReadonlyArrayDyn<'_, C>,
    cells: usize,
    n_sub: usize,
    tau: f64,
    j: PyReadonlyArrayDyn<'_, f64>,
    j_rows: usize,
    relax: PyReadonlyArrayDyn<'_, f64>,
    dephase: PyReadonlyArrayDyn<'_, f64>,
    loss: Option<PyReadonlyArrayDyn<'_, i64>>,
    keep: PyReadonlyArrayDyn<'_, C>,
) -> PyResult<()> {
    let inp = inputs(
        rows, n, &u, cells, n_sub, tau, &j, j_rows, &relax, &dephase, &loss,
    )?;
    let d = 1usize << (2 * n);
    let ls = rw(&mut lam, "lam", rows * d)?;
    let ks = ro(&keep, "keep", (cells + 1) * rows * d)?;
    let mut grad_u = grad_u;
    let gp = match grad_u.as_mut() {
        Some(g) => Some(Pc(rw(g, "grad_u", rows * cells * 8 * n)?.as_mut_ptr())),
        None => None,
    };
    let (l0, k0) = (Pc(ls.as_mut_ptr()), Pc(ks.as_ptr() as *mut C));
    let kn = kern(false);
    py.allow_threads(|| {
        crate::pooled(|| {
            let run = Run {
                kn,
                sh: shape(2 * n),
                n,
                n_sub,
                ch: &inp.ch,
                ones: vec![[ONE, ONE]; 2 * n],
            };
            let shared = (inp.j_rows == 1).then(|| ctx(n, inp.j, &inp.ch));
            rows_of(rows, d, |r, par| unsafe {
                let own;
                let cx = match &shared {
                    Some(c) => c,
                    None => {
                        own = ctx(n, &inp.j[r * n * n..(r + 1) * n * n], &inp.ch);
                        &own
                    }
                };
                let ur = &inp.u[r * cells * 8 * n..(r + 1) * cells * 8 * n];
                let lost = inp.lost.map(|l| &l[r * n..(r + 1) * n]);
                let k = (at(k0, r * d) as *const C, rows * d);
                let g = gp.map(|g| at(g, r * cells * 8 * n));
                let x = at(l0, r * d) as *mut f64;
                run.backward_row(cx, x, ur, inp.cells, lost, k, g, par);
            });
        })
    });
    Ok(())
}

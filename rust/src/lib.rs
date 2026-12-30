#![allow(
    unsafe_op_in_unsafe_fn,
    clippy::too_many_arguments,
    clippy::needless_range_loop
)]
#![allow(clippy::type_complexity, clippy::chunks_exact_to_as_chunks)]
//! cosmiq_rs: the split engine's forward run and reversible-adjoint sweep, fused and SIMD.
//!
//! First principles. A rotation layer is N single-atom 2x2 unitaries and one diagonal phase
//! e^{-i theta V} with V(x) = sum_{i<j} J_ij s_i s_j. The torch engine is bound by ~10 us of
//! dispatch per op, not by arithmetic or memory, so a whole step sequence (and the whole
//! reverse sweep) is one native call here. Beyond that:
//!
//! * Fewer flops. Each unitary is factored u = D_l . R(beta) . D_r (unit diagonals around a
//!   real rotation). The D_l of step j, the phase after it and the D_r of step j+1 are all
//!   diagonal and merge into one diagonal per step, so a gate is real x complex: 4 vector ops
//!   per 4 amplitudes, half a complex gate's. R^T serves psi_bar and lambda alike backward.
//! * No phase arrays. V is a quadratic form in the bits: with the bits above `KQ` fixed, it is a
//!   fixed quadratic table over the low bits (one per phase weight, 2^KQ entries) times a
//!   separable factor, which merges with the D_l, D_r factors into one table built per chunk by
//!   doubling. No D-sized array but the state itself is read or kept.
//! * No copies. The state is turned in place into AoSoA-4 (re0..re3, im0..im3 per group of
//!   four amplitudes) for the call and back after, so every gate is a pure FMA stream on full
//!   vectors; bits 0 and 1 use in-register lane swaps.
//! * Memory traffic: low bits run on contiguous cache-resident blocks with the diagonal fused
//!   in, high bits on L2-sized tiles: a layer is one sweep up to 13 atoms, two up to 22 and
//!   three up to 30. Backward, one pass undoes the diagonal, reduces G_i and applies R^T to
//!   (psi_bar, lambda).
//!
//! The reductions are taken after the step's D_l is undone (G' = D_l^-1 G D_l^-H), corrected
//! per atom when a cell's cotangent is written: G = D_l G' D_l^H, grad_u = G u.
//! Conventions are cosmiq's (`_split.Steps`, `_adjoint._Sweep`): atom i is bit N-1-i, u is
//! [W, B, n_t, N, 2, 2] complex128 and unitary, states [B, D] complex128.

use numpy::{PyReadonlyArrayDyn, PyReadwriteArrayDyn};
use pyo3::prelude::*;
use rayon::prelude::*;
use std::cell::UnsafeCell;

mod arr;
mod blk;
mod dense;
mod dense_eig;
mod dm;
mod dm_heap;
mod hw;
mod kry;
mod obs;
mod su;

use arr::{check, ro, rw};

// ------------------------------------------------------------------ 4-lane vectors

trait V: Copy + Send + Sync {
    unsafe fn ld(p: *const f64) -> Self;
    unsafe fn st(self, p: *mut f64);
    fn splat(x: f64) -> Self;
    fn arr(a: [f64; 4]) -> Self;
    fn to_arr(self) -> [f64; 4];
    fn mul(self, o: Self) -> Self;
    /// self*b + c
    fn fma(self, b: Self, c: Self) -> Self;
    /// c - self*b
    fn fnma(self, b: Self, c: Self) -> Self;
    /// self / o, lane by lane
    fn div(self, o: Self) -> Self;
    /// lanes [1,0,3,2]
    fn sw1(self) -> Self;
    /// lanes [2,3,0,1]
    fn sw2(self) -> Self;
    /// Whether a group of two of these (`Pair`) fuses three bits a sweep of a tile, a half at
    /// a time (`rot_halves`): eight halves and the six coefficients fit AVX2's sixteen
    /// registers.
    const FUSE3_HALVES: bool;
    fn zero() -> Self {
        Self::splat(0.0)
    }
}

#[derive(Clone, Copy)]
struct S4([f64; 4]);
impl V for S4 {
    const FUSE3_HALVES: bool = false;
    #[inline(always)]
    unsafe fn ld(p: *const f64) -> Self {
        S4([*p, *p.add(1), *p.add(2), *p.add(3)])
    }
    #[inline(always)]
    unsafe fn st(self, p: *mut f64) {
        for i in 0..4 {
            *p.add(i) = self.0[i];
        }
    }
    #[inline(always)]
    fn splat(x: f64) -> Self {
        S4([x; 4])
    }
    #[inline(always)]
    fn arr(a: [f64; 4]) -> Self {
        S4(a)
    }
    #[inline(always)]
    fn to_arr(self) -> [f64; 4] {
        self.0
    }
    #[inline(always)]
    fn mul(self, o: Self) -> Self {
        S4(std::array::from_fn(|i| self.0[i] * o.0[i]))
    }
    #[inline(always)]
    fn fma(self, b: Self, c: Self) -> Self {
        S4(std::array::from_fn(|i| self.0[i].mul_add(b.0[i], c.0[i])))
    }
    #[inline(always)]
    fn fnma(self, b: Self, c: Self) -> Self {
        S4(std::array::from_fn(|i| {
            (-self.0[i]).mul_add(b.0[i], c.0[i])
        }))
    }
    #[inline(always)]
    fn div(self, o: Self) -> Self {
        S4(std::array::from_fn(|i| self.0[i] / o.0[i]))
    }
    #[inline(always)]
    fn sw1(self) -> Self {
        let a = self.0;
        S4([a[1], a[0], a[3], a[2]])
    }
    #[inline(always)]
    fn sw2(self) -> Self {
        let a = self.0;
        S4([a[2], a[3], a[0], a[1]])
    }
}

#[cfg(target_arch = "x86_64")]
mod avx {
    use super::V;
    use std::arch::x86_64::*;
    #[derive(Clone, Copy)]
    pub struct A4(pub __m256d);
    unsafe impl Send for A4 {}
    unsafe impl Sync for A4 {}
    impl V for A4 {
        const FUSE3_HALVES: bool = true;
        #[inline(always)]
        unsafe fn ld(p: *const f64) -> Self {
            A4(_mm256_loadu_pd(p))
        }
        #[inline(always)]
        unsafe fn st(self, p: *mut f64) {
            _mm256_storeu_pd(p, self.0)
        }
        #[inline(always)]
        fn splat(x: f64) -> Self {
            unsafe { A4(_mm256_set1_pd(x)) }
        }
        #[inline(always)]
        fn arr(a: [f64; 4]) -> Self {
            unsafe { A4(_mm256_setr_pd(a[0], a[1], a[2], a[3])) }
        }
        #[inline(always)]
        fn to_arr(self) -> [f64; 4] {
            let mut o = [0.0; 4];
            unsafe { _mm256_storeu_pd(o.as_mut_ptr(), self.0) };
            o
        }
        #[inline(always)]
        fn mul(self, o: Self) -> Self {
            unsafe { A4(_mm256_mul_pd(self.0, o.0)) }
        }
        #[inline(always)]
        fn fma(self, b: Self, c: Self) -> Self {
            unsafe { A4(_mm256_fmadd_pd(self.0, b.0, c.0)) }
        }
        #[inline(always)]
        fn fnma(self, b: Self, c: Self) -> Self {
            unsafe { A4(_mm256_fnmadd_pd(self.0, b.0, c.0)) }
        }
        #[inline(always)]
        fn div(self, o: Self) -> Self {
            unsafe { A4(_mm256_div_pd(self.0, o.0)) }
        }
        #[inline(always)]
        fn sw1(self) -> Self {
            unsafe { A4(_mm256_permute_pd(self.0, 0b0101)) }
        }
        #[inline(always)]
        fn sw2(self) -> Self {
            unsafe { A4(_mm256_permute2f128_pd(self.0, self.0, 1)) }
        }
    }
}

// ------------------------------------------------------------------ whole AoSoA groups

/// One AoSoA-4 group, four amplitudes (re[4] then im[4], 8 doubles), as the rotations see it:
/// every operation is lane by lane over the 8 doubles, re and im under the same real
/// coefficients, so a group's results are its two halves' results under `V`, bit for bit.
/// `H` is the half (re or im) as a 4-lane vector, for the diagonal and the reductions.
trait G: Copy {
    type H: V;
    /// Whether the forward rotations take three bits a sweep in blocks rather than two: eight
    /// groups held in registers (AVX-512's 32). Each amplitude gets the same operations in the
    /// same order either way (`rot_groups`).
    const FUSE3: bool;
    /// Whether they take three bits a sweep of a tile (then two) rather than one: AVX-512's,
    /// and AVX2's eight halves at a time (`rot_halves`). On AMD (rust5-speed-amd, split
    /// forward at 20 atoms) three a sweep cut the tiles' time; in blocks it didn't help the
    /// blocks and slowed density_matrix's, so AVX2's blocks keep two (notes/rust-step5).
    const FUSE3_TILES: bool;
    unsafe fn ld(p: *const f64) -> Self;
    unsafe fn st(self, p: *mut f64);
    fn splat(x: f64) -> Self;
    /// a on the re half and on the im half
    fn arr(a: [f64; 4]) -> Self;
    fn mul(self, o: Self) -> Self;
    /// self*b + c
    fn fma(self, b: Self, c: Self) -> Self;
    /// c - self*b
    fn fnma(self, b: Self, c: Self) -> Self;
    /// lanes [1,0,3,2] in each half
    fn sw1(self) -> Self;
    /// lanes [2,3,0,1] in each half
    fn sw2(self) -> Self;
    /// (re, im)
    fn halves(self) -> (Self::H, Self::H);
    /// `rot_groups::<Self, M>`; a group type may run it another way that gives each amplitude
    /// the same operations in the same order (`Pair`: eight groups a half at a time).
    #[inline(always)]
    unsafe fn rot<const M: usize>(p: [*mut f64; M], c: &[Self; 3], s: &[Self; 3]) {
        rot_groups::<Self, M>(p, c, s)
    }
}

/// A group as two 4-lane vectors: the scalar and AVX2 leaves' groups, the same operations as
/// on (re, im) one after the other.
#[derive(Clone, Copy)]
struct Pair<T: V>(T, T);
impl<T: V> G for Pair<T> {
    type H = T;
    const FUSE3: bool = false;
    const FUSE3_TILES: bool = T::FUSE3_HALVES;
    #[inline(always)]
    unsafe fn ld(p: *const f64) -> Self {
        Pair(T::ld(p), T::ld(p.add(4)))
    }
    #[inline(always)]
    unsafe fn st(self, p: *mut f64) {
        self.0.st(p);
        self.1.st(p.add(4));
    }
    #[inline(always)]
    fn splat(x: f64) -> Self {
        Pair(T::splat(x), T::splat(x))
    }
    #[inline(always)]
    fn arr(a: [f64; 4]) -> Self {
        Pair(T::arr(a), T::arr(a))
    }
    #[inline(always)]
    fn mul(self, o: Self) -> Self {
        Pair(self.0.mul(o.0), self.1.mul(o.1))
    }
    #[inline(always)]
    fn fma(self, b: Self, c: Self) -> Self {
        Pair(self.0.fma(b.0, c.0), self.1.fma(b.1, c.1))
    }
    #[inline(always)]
    fn fnma(self, b: Self, c: Self) -> Self {
        Pair(self.0.fnma(b.0, c.0), self.1.fnma(b.1, c.1))
    }
    #[inline(always)]
    fn sw1(self) -> Self {
        Pair(self.0.sw1(), self.1.sw1())
    }
    #[inline(always)]
    fn sw2(self) -> Self {
        Pair(self.0.sw2(), self.1.sw2())
    }
    #[inline(always)]
    fn halves(self) -> (T, T) {
        (self.0, self.1)
    }
    /// Eight groups (three bits) on `FUSE3_HALVES`: the re halves, then the im halves, each
    /// under its own half of the coefficients, so every half gets `rot_groups`' operations.
    #[inline(always)]
    unsafe fn rot<const M: usize>(p: [*mut f64; M], c: &[Self; 3], s: &[Self; 3]) {
        if M == 8 && T::FUSE3_HALVES {
            rot_halves::<T, M>(p, 0, &[c[0].0, c[1].0, c[2].0], &[s[0].0, s[1].0, s[2].0]);
            rot_halves::<T, M>(p, 4, &[c[0].1, c[1].1, c[2].1], &[s[0].1, s[1].1, s[2].1]);
        } else {
            rot_groups::<Self, M>(p, c, s)
        }
    }
}

/// A group in one AVX-512 register (the AVX-512 leaf's).
#[cfg(target_arch = "x86_64")]
mod avx512 {
    use super::G;
    use super::avx::A4;
    use std::arch::x86_64::*;
    #[derive(Clone, Copy)]
    pub struct G8(__m512d);
    impl G for G8 {
        type H = A4;
        const FUSE3: bool = true;
        const FUSE3_TILES: bool = true;
        #[inline(always)]
        unsafe fn ld(p: *const f64) -> Self {
            G8(_mm512_loadu_pd(p))
        }
        #[inline(always)]
        unsafe fn st(self, p: *mut f64) {
            _mm512_storeu_pd(p, self.0)
        }
        #[inline(always)]
        fn splat(x: f64) -> Self {
            unsafe { G8(_mm512_set1_pd(x)) }
        }
        #[inline(always)]
        fn arr(a: [f64; 4]) -> Self {
            unsafe {
                G8(_mm512_setr_pd(
                    a[0], a[1], a[2], a[3], a[0], a[1], a[2], a[3],
                ))
            }
        }
        #[inline(always)]
        fn mul(self, o: Self) -> Self {
            unsafe { G8(_mm512_mul_pd(self.0, o.0)) }
        }
        #[inline(always)]
        fn fma(self, b: Self, c: Self) -> Self {
            unsafe { G8(_mm512_fmadd_pd(self.0, b.0, c.0)) }
        }
        #[inline(always)]
        fn fnma(self, b: Self, c: Self) -> Self {
            unsafe { G8(_mm512_fnmadd_pd(self.0, b.0, c.0)) }
        }
        #[inline(always)]
        fn sw1(self) -> Self {
            // within each 128-bit lane, the high element then the low one
            unsafe { G8(_mm512_permute_pd::<0b0101_0101>(self.0)) }
        }
        #[inline(always)]
        fn sw2(self) -> Self {
            // within each 256-bit half, elements [2, 3, 0, 1]
            unsafe { G8(_mm512_permutex_pd::<0b01_00_11_10>(self.0)) }
        }
        #[inline(always)]
        fn halves(self) -> (A4, A4) {
            unsafe {
                (
                    A4(_mm512_castpd512_pd256(self.0)),
                    A4(_mm512_extractf64x4_pd::<1>(self.0)),
                )
            }
        }
    }
}

// ------------------------------------------------------------------ complex scalars

/// complex128 as numpy and torch hold it: (re, im), `#[repr(C)]`.
pub(crate) type C = numpy::Complex64;
const ONE: C = C { re: 1.0, im: 0.0 };
#[inline(always)]
pub(crate) fn cmul(a: C, b: C) -> C {
    C {
        re: a.re * b.re - a.im * b.im,
        im: a.re * b.im + a.im * b.re,
    }
}
#[inline(always)]
pub(crate) fn cadd(a: C, b: C) -> C {
    C {
        re: a.re + b.re,
        im: a.im + b.im,
    }
}
#[inline(always)]
pub(crate) fn conj(a: C) -> C {
    C {
        re: a.re,
        im: -a.im,
    }
}
#[inline(always)]
fn cscale(a: C, r: f64) -> C {
    C {
        re: a.re * r,
        im: a.im * r,
    }
}
fn cabs(a: C) -> f64 {
    a.re.hypot(a.im)
}
/// e^{-i theta v} with the angle reduced mod 2 pi in f64 first, as cosmiq's `phase_factor`.
fn cis_neg(theta: f64, v: f64) -> C {
    let a = (v * theta).rem_euclid(std::f64::consts::TAU);
    C {
        re: a.cos(),
        im: -a.sin(),
    }
}

/// u = diag(l0, l1) . [[c, -s], [s, c]] . diag(1, r1), every phase of modulus 1.
#[derive(Clone, Copy, Default)]
struct Factor {
    c: f64,
    s: f64,
    l: [C; 2],
    r1: C,
}

fn factor(u: [C; 4]) -> Factor {
    let (a, b) = (cabs(u[0]), cabs(u[2]));
    let n = a.hypot(b);
    let (c, s) = (a / n, b / n);
    let tiny = 1e-300;
    let l0 = if a > tiny { cscale(u[0], 1.0 / a) } else { ONE };
    let l1 = if b > tiny { cscale(u[2], 1.0 / b) } else { ONE };
    let r1 = if c >= s {
        cmul(conj(l1), u[3])
    } else {
        cscale(cmul(conj(l0), u[1]), -1.0)
    };
    let r1 = cscale(r1, 1.0 / cabs(r1).max(tiny));
    Factor {
        c,
        s,
        l: [l0, l1],
        r1,
    }
}

// ------------------------------------------------------------------ layout

/// Bits inside a contiguous block: 2^13 amplitudes, 128 KiB, L2-resident.
const LOW: usize = 13;
/// Most high bits a tile spans: 2^HB rows of 2^CB contiguous amplitudes (512 KiB).
const HB: usize = 9;
/// A tile row's contiguous amplitudes: 64 (1 KiB, 16 cache lines), so a row costs one TLB
/// entry and streams whole lines.
const CB: usize = 6;
/// Bits of the diagonal's chunk: its quadratic table and the separable table built per chunk.
const KQ: usize = 10;
/// From this many amplitudes a row's layer is split across threads.
const PAR_D: usize = 1 << 14;
/// A layer split across threads has at least 2^PAR_BITS blocks (`shape`).
const PAR_BITS: usize = 3;

struct Shape {
    n: usize,
    k: usize,
    /// (g0, g1, cb): high-bit groups and their tile rows' contiguous bits
    groups: Vec<(usize, usize, usize)>,
}

fn shape(n: usize) -> Shape {
    // From PAR_D a row's layer splits across threads: at least 2^PAR_BITS blocks, so that
    // more than two threads have blocks to take (N = 14 had two, of 2^13 amplitudes).
    let k = if (1usize << n) >= PAR_D {
        LOW.min(n - PAR_BITS)
    } else {
        n.min(LOW)
    };
    let mut groups = vec![];
    let mut g = k;
    while g < n {
        // the high bits in near-equal groups of at most HB
        let left = n - g;
        let parts = left.div_ceil(HB);
        let e = g + left.div_ceil(parts);
        groups.push((g, e, CB.min(g)));
        g = e;
    }
    Shape { n, k, groups }
}

#[inline(always)]
fn tile_base(i: usize, g0: usize, g1: usize, cb: usize) -> usize {
    let mids = 1usize << (g0 - cb);
    ((i / mids) << g1) | ((i % mids) << cb)
}

#[derive(Clone, Copy)]
struct P(*mut f64);
unsafe impl Send for P {}
unsafe impl Sync for P {}
impl P {
    /// The pointer (a method, so a closure captures the Send + Sync wrapper, not the field).
    #[inline(always)]
    fn get(self) -> *mut f64 {
        self.0
    }
}

/// A state in AoSoA-4: amplitude a's re at 2a - (a mod 4) ... i.e. group g = a/4 holds
/// re[4] then im[4] at 8g. Offsets `o` are amplitude indices, multiples of 4.
#[derive(Clone, Copy)]
struct St(P);
impl St {
    #[inline(always)]
    unsafe fn re(&self, o: usize) -> *mut f64 {
        self.0.0.add(2 * o)
    }
    #[inline(always)]
    unsafe fn im(&self, o: usize) -> *mut f64 {
        self.0.0.add(2 * o + 4)
    }
    #[inline(always)]
    unsafe fn ld<T: V>(&self, o: usize) -> (T, T) {
        (T::ld(self.re(o)), T::ld(self.im(o)))
    }
    #[inline(always)]
    unsafe fn st<T: V>(&self, o: usize, v: (T, T)) {
        v.0.st(self.re(o));
        v.1.st(self.im(o));
    }
}

/// Interleaved [re, im] x 4 <-> AoSoA-4, in place, over d amplitudes (d a multiple of 4).
unsafe fn to_aosoa(p: *mut f64, d: usize) {
    for g in 0..d / 4 {
        let b = p.add(8 * g);
        let v: [f64; 8] = std::array::from_fn(|e| *b.add(e));
        for l in 0..4 {
            *b.add(l) = v[2 * l];
            *b.add(4 + l) = v[2 * l + 1];
        }
    }
}
unsafe fn from_aosoa(p: *mut f64, d: usize) {
    for g in 0..d / 4 {
        let b = p.add(8 * g);
        let v: [f64; 8] = std::array::from_fn(|e| *b.add(e));
        for l in 0..4 {
            *b.add(2 * l) = v[l];
            *b.add(2 * l + 1) = v[4 + l];
        }
    }
}

// ------------------------------------------------------------------ the interaction

/// What the diagonal needs, per row: couplings by bit, the damping by bit, and per phase
/// weight its quadratic table over the low KQ bits.
struct Inter {
    n: usize,
    kq: usize,
    /// jb[q][q2]: the coupling between bits q and q2
    jb: Vec<Vec<f64>>,
    /// damping rate by bit (0 without damping)
    gb: Vec<f64>,
    thetas: Vec<f64>,
    /// per phase index: Q[x_lo] = e^{-theta (i V_lo + d_lo / 2)}, SoA
    q: Vec<(Vec<f64>, Vec<f64>)>,
}

impl Inter {
    fn new(n: usize, j: &[f64], gamma: Option<&[f64]>, thetas: &[f64]) -> Inter {
        let kq = n.min(KQ);
        let jb: Vec<Vec<f64>> = (0..n)
            .map(|q| (0..n).map(|q2| j[(n - 1 - q) * n + (n - 1 - q2)]).collect())
            .collect();
        let gb: Vec<f64> = (0..n)
            .map(|q| gamma.map_or(0.0, |g| g[n - 1 - q]))
            .collect();
        // V and d over the low bits, by doubling
        let size = 1usize << kq;
        let (mut v, mut dd) = (vec![0.0; size], vec![0.0; size]);
        let mut len = 1;
        for q in 0..kq {
            for x in 0..len {
                let mut f = 0.0;
                for q2 in 0..q {
                    if (x >> q2) & 1 == 1 {
                        f += jb[q][q2];
                    }
                }
                v[x + len] = v[x] + f;
                dd[x + len] = dd[x] + gb[q];
            }
            len *= 2;
        }
        let q = thetas
            .iter()
            .map(|&th| {
                let (mut r, mut i) = (vec![0.0; size.max(4)], vec![0.0; size.max(4)]);
                for x in 0..size {
                    let e = cscale(cis_neg(th, v[x]), (-0.5 * th * dd[x]).exp());
                    r[x] = e.re;
                    i[x] = e.im;
                }
                (r, i)
            })
            .collect();
        Inter {
            n,
            kq,
            jb,
            gb,
            thetas: thetas.to_vec(),
            q,
        }
    }
}

/// One step's diagonal: per-bit unit factors f[q] (D_l of a step, D_r of the next) and the
/// phase index (None: no interaction phase).
struct Diag<'a> {
    f: &'a [[C; 2]],
    phase: Option<usize>,
    inter: &'a Inter,
}

thread_local! {
    /// `diag_chunk`'s per-chunk table, one per thread (only `diag_chunk` touches it).
    static SEP: UnsafeCell<(Vec<f64>, Vec<f64>)> = const { UnsafeCell::new((Vec::new(), Vec::new())) };
}

/// The diagonal's table for the chunk whose high bits are h: sep[x_lo] (unit-normalised per
/// bit) and its scalar, so diag(x) = scalar * sep[x_lo] * Q[x_lo].
#[inline(always)]
fn chunk_table(dg: &Diag, h: usize, sep: &mut (Vec<f64>, Vec<f64>)) {
    let it = dg.inter;
    let (n, kq) = (it.n, it.kq);
    let size = 1usize << kq;
    sep.0.resize(size.max(4), 0.0);
    sep.1.resize(size.max(4), 0.0);
    // the scalar: the high bits' factors, their V and damping
    let mut scalar = ONE;
    let mut vhi = 0.0;
    let mut dhi = 0.0;
    for q in kq..n {
        let bit = (h >> (q - kq)) & 1;
        scalar = cmul(scalar, dg.f[q][bit]);
        if bit == 1 {
            dhi += it.gb[q];
            for q2 in kq..q {
                if (h >> (q2 - kq)) & 1 == 1 {
                    vhi += it.jb[q][q2];
                }
            }
        }
    }
    // per low bit: (f0, f1 e^{-i theta w_q(h)}), normalised to (1, ratio) with f0 into the scalar
    let theta = dg.phase.map(|k| it.thetas[k]);
    if let Some(th) = theta {
        scalar = cmul(scalar, cscale(cis_neg(th, vhi), (-0.5 * th * dhi).exp()));
    }
    let mut ratio = [ONE; KQ];
    for q in 0..kq {
        let mut f1 = dg.f[q][1];
        if let Some(th) = theta {
            let mut w = 0.0;
            for q2 in kq..n {
                if (h >> (q2 - kq)) & 1 == 1 {
                    w += it.jb[q][q2];
                }
            }
            f1 = cmul(f1, cis_neg(th, w));
        }
        let f0 = dg.f[q][0];
        scalar = cmul(scalar, f0);
        ratio[q] = cmul(f1, conj(f0));
    }
    sep.0[0] = scalar.re;
    sep.1[0] = scalar.im;
    let mut len = 1;
    for q in 0..kq {
        let r = ratio[q];
        for x in 0..len {
            let v = C {
                re: sep.0[x],
                im: sep.1[x],
            };
            let c = cmul(v, r);
            sep.0[x + len] = c.re;
            sep.1[x + len] = c.im;
        }
        len *= 2;
    }
}

// ------------------------------------------------------------------ kernels

/// x *= diag over the chunk [off, off + 2^kq); with `pair`, also l *= conj(diag).
#[inline(always)]
unsafe fn diag_chunk<T: V>(x: St, pair: Option<St>, dg: &Diag, off: usize) {
    let kq = dg.inter.kq;
    let len = 1usize << kq;
    // The thread's table, by pointer: the vector work must stay in this function, not in a
    // closure handed to `LocalKey::with`, or it loses the leaf's target features (each
    // intrinsic becomes a call). Nothing else borrows SEP while this runs.
    let sep = &mut *SEP.with(|cell| cell.get());
    chunk_table(dg, off >> kq, sep);
    let (sr, si) = (sep.0.as_ptr(), sep.1.as_ptr());
    let q = dg
        .phase
        .map(|k| (dg.inter.q[k].0.as_ptr(), dg.inter.q[k].1.as_ptr()));
    let mut t = 0;
    while t < len {
        let (mut er, mut ei) = (T::ld(sr.add(t)), T::ld(si.add(t)));
        if let Some((qr, qi)) = q {
            let (pr, pi) = (T::ld(qr.add(t)), T::ld(qi.add(t)));
            let r = pi.fnma(ei, pr.mul(er));
            ei = pi.fma(er, pr.mul(ei));
            er = r;
        }
        let o = off + t;
        let (xr, xi) = x.ld::<T>(o);
        x.st(o, (ei.fnma(xi, er.mul(xr)), ei.fma(xr, er.mul(xi))));
        if let Some(l) = pair {
            let (yr, yi) = l.ld::<T>(o);
            l.st(o, (ei.fma(yi, er.mul(yr)), ei.fnma(yr, er.mul(yi))));
        }
        t += 4;
    }
}

/// The diagonal over a block [off, off + len), chunk by chunk.
#[inline(always)]
unsafe fn diag_run<T: V>(x: St, pair: Option<St>, dg: &Diag, off: usize, len: usize) {
    let c = 1usize << dg.inter.kq;
    let mut o = off;
    while o < off + len {
        diag_chunk::<T>(x, pair, dg, o);
        o += c;
    }
}

/// Rotations on bits 0 and 1 (in-vector), fused.
#[inline(always)]
unsafe fn lanes2<W: G>(x: St, off: usize, len: usize, r0: (f64, f64), r1: (f64, f64)) {
    // y_own = c x_own + p x_partner, p = -s on bit-clear lanes and +s on bit-set lanes
    let (c0, p0) = (W::splat(r0.0), W::arr([-r0.1, r0.1, -r0.1, r0.1]));
    let (c1, p1) = (W::splat(r1.0), W::arr([-r1.1, -r1.1, r1.1, r1.1]));
    let mut t = 0;
    while t < len {
        let p = x.re(off + t);
        let v = W::ld(p);
        let y = p0.fma(v.sw1(), c0.mul(v));
        p1.fma(y.sw2(), c1.mul(y)).st(p);
        t += 4;
    }
}

/// R(r[j]) on bit j of the index into `p` (j = 0, 1, then 2 for eight groups), bit by bit:
/// each group gets `rot_pair`'s operations in ascending bit order, so fusing changes no bit.
#[inline(always)]
unsafe fn rot_groups<W: G, const M: usize>(p: [*mut f64; M], c: &[W; 3], s: &[W; 3]) {
    // loads by loop, not `array::from_fn`: no vector work in a closure (it would leave the leaf)
    let mut v = [W::ld(p[0]); M];
    for e in 1..M {
        v[e] = W::ld(p[e]);
    }
    let mut h = 1;
    let mut j = 0;
    while h < M {
        for e in 0..M {
            if e & h == 0 {
                let (a, b) = (v[e], v[e + h]);
                v[e] = s[j].fnma(b, c[j].mul(a));
                v[e + h] = s[j].fma(a, c[j].mul(b));
            }
        }
        h *= 2;
        j += 1;
    }
    for e in 0..M {
        v[e].st(p[e]);
    }
}

/// `rot_groups` on one half of each group (`at`: 0 the re half, 4 the im half), as 4-lane
/// vectors: the same operations in the same order as `rot_groups` on `Pair`'s halves.
#[inline(always)]
unsafe fn rot_halves<T: V, const M: usize>(p: [*mut f64; M], at: usize, c: &[T; 3], s: &[T; 3]) {
    let mut v = [T::ld(p[0].add(at)); M];
    for e in 1..M {
        v[e] = T::ld(p[e].add(at));
    }
    let mut h = 1;
    let mut j = 0;
    while h < M {
        for e in 0..M {
            if e & h == 0 {
                let (a, b) = (v[e], v[e + h]);
                v[e] = s[j].fnma(b, c[j].mul(a));
                v[e + h] = s[j].fma(a, c[j].mul(b));
            }
        }
        h *= 2;
        j += 1;
    }
    for e in 0..M {
        v[e].st(p[e].add(at));
    }
}

/// The rotations of bits q, q+1, q+2 (the last of `bits` repeated past it) as splats.
#[inline(always)]
fn coefs<W: G>(rot: &[(f64, f64)], q: usize, bits: usize) -> ([W; 3], [W; 3]) {
    let r = [rot[q], rot[q + 1.min(bits - 1)], rot[q + 2.min(bits - 1)]];
    (
        [W::splat(r[0].0), W::splat(r[1].0), W::splat(r[2].0)],
        [W::splat(r[0].1), W::splat(r[1].1), W::splat(r[2].1)],
    )
}

/// Rotations on bits q .. q+F (>= 2; F = 2, or 3 with `G::FUSE3`) in one sweep of a block.
#[inline(always)]
unsafe fn hi_fused<W: G, const M: usize>(
    x: St,
    off: usize,
    len: usize,
    q: usize,
    rot: &[(f64, f64)],
) {
    let s = 1usize << q;
    let (c, sn) = coefs::<W>(rot, q, M.trailing_zeros() as usize);
    let mut base = off;
    while base < off + len {
        let mut t = 0;
        while t < s {
            let mut p = [x.re(base + t); M];
            for e in 1..M {
                p[e] = x.re(base + t + e * s);
            }
            W::rot::<M>(p, &c, &sn);
            t += 4;
        }
        base += M * s;
    }
}

/// y0 = c a - s b ; y1 = s a + c b on one group pair, re and im.
#[inline(always)]
unsafe fn rot_pair<W: G>(x: St, oa: usize, ob: usize, c: W, s: W) {
    let (pa, pb) = (x.re(oa), x.re(ob));
    let (a, b) = (W::ld(pa), W::ld(pb));
    s.fnma(b, c.mul(a)).st(pa);
    s.fma(a, c.mul(b)).st(pb);
}

#[inline(always)]
unsafe fn hi1<W: G>(x: St, off: usize, len: usize, q: usize, r: (f64, f64)) {
    let s = 1usize << q;
    let (c, sn) = (W::splat(r.0), W::splat(r.1));
    let mut base = off;
    while base < off + len {
        let mut t = 0;
        while t < s {
            rot_pair(x, base + t, base + t + s, c, sn);
            t += 4;
        }
        base += 2 * s;
    }
}

#[inline(always)]
unsafe fn block_rot_g<W: G>(x: St, off: usize, k: usize, rot: &[(f64, f64)]) {
    let len = 1usize << k;
    lanes2::<W>(x, off, len, rot[0], rot[1]);
    let mut q = 2;
    if W::FUSE3 {
        while q + 2 < k {
            hi_fused::<W, 8>(x, off, len, q, rot);
            q += 3;
        }
    }
    while q + 1 < k {
        hi_fused::<W, 4>(x, off, len, q, rot);
        q += 2;
    }
    if q < k {
        hi1::<W>(x, off, len, q, rot[q]);
    }
}

/// Bits q .. q + log2(M) of a tile in one sweep (M rows at a time).
#[inline(always)]
unsafe fn tile_fused<W: G, const M: usize>(
    x: St,
    base: usize,
    g: (usize, usize, usize),
    q: usize,
    rot: &[(f64, f64)],
) {
    let (g0, g1, cb) = g;
    let c = 1usize << cb;
    let rows = 1usize << (g1 - g0);
    let (cv, sv) = coefs::<W>(rot, q, M.trailing_zeros() as usize);
    let rs = 1usize << (q - g0);
    let mut r = 0;
    while r < rows {
        for rr in r..r + rs {
            let mut t = 0;
            while t < c {
                let mut p = [x.re(base + (rr << g0) + t); M];
                for e in 1..M {
                    p[e] = x.re(base + ((rr + e * rs) << g0) + t);
                }
                W::rot::<M>(p, &cv, &sv);
                t += 4;
            }
        }
        r += M * rs;
    }
}

#[inline(always)]
unsafe fn tile_rot_g<W: G>(x: St, base: usize, g: (usize, usize, usize), rot: &[(f64, f64)]) {
    let (g0, g1, _) = g;
    let mut q = g0;
    if W::FUSE3_TILES {
        while q + 3 <= g1 {
            tile_fused::<W, 8>(x, base, g, q, rot);
            q += 3;
        }
    }
    while W::FUSE3_TILES && q + 2 <= g1 {
        tile_fused::<W, 4>(x, base, g, q, rot);
        q += 2;
    }
    while q < g1 {
        tile_fused::<W, 2>(x, base, g, q, rot);
        q += 1;
    }
}

// ---- backward: reductions with the inverse rotation

#[derive(Clone, Copy)]
struct Red<T: V> {
    v: [T; 8],
}
impl<T: V> Red<T> {
    fn zero() -> Self {
        Red { v: [T::zero(); 8] }
    }
}
type Acc = [C; 4];

#[inline(always)]
fn acc_mul<T: V>(ar: &mut T, ai: &mut T, lr: T, li: T, pr: T, pi: T) {
    *ar = li.fnma(pi, lr.fma(pr, *ar));
    *ai = li.fma(pr, lr.fma(pi, *ai));
}

/// The reductions own (l * p) and cross (l * p swapped) of one group, into s.v[0..4].
#[inline(always)]
fn acc_lanes<W: G>(s: &mut Red<W::H>, l: W, p: W, ps: W) {
    let ((lr, li), (pr, pi), (prs, pis)) = (l.halves(), p.halves(), ps.halves());
    let [a, bb, c, d, ..] = &mut s.v;
    acc_mul(a, bb, lr, li, pr, pi);
    acc_mul(c, d, lr, li, prs, pis);
}

#[inline(always)]
unsafe fn lanes2_back_g<W: G>(
    b: St,
    l: St,
    off: usize,
    len: usize,
    r0: (f64, f64),
    r1: (f64, f64),
    want: bool,
) -> (Red<W::H>, Red<W::H>) {
    let (c0, p0) = (W::splat(r0.0), W::arr([r0.1, -r0.1, r0.1, -r0.1]));
    let (c1, p1) = (W::splat(r1.0), W::arr([r1.1, r1.1, -r1.1, -r1.1]));
    let (mut s0, mut s1) = (Red::<W::H>::zero(), Red::<W::H>::zero());
    let mut t = 0;
    while t < len {
        let (bp, lp) = (b.re(off + t), l.re(off + t));
        let (p, lv) = (W::ld(bp), W::ld(lp));
        let (ps, ls) = (p.sw1(), lv.sw1());
        if want {
            acc_lanes(&mut s0, lv, p, ps);
        }
        let (p, lv) = (p0.fma(ps, c0.mul(p)), p0.fma(ls, c0.mul(lv)));
        let (ps, ls) = (p.sw2(), lv.sw2());
        if want {
            acc_lanes(&mut s1, lv, p, ps);
        }
        p1.fma(ps, c1.mul(p)).st(bp);
        p1.fma(ls, c1.mul(lv)).st(lp);
        t += 4;
    }
    (s0, s1)
}

#[inline(always)]
fn fold_lanes<T: V>(s: &Red<T>, q: usize, acc: &mut Acc) {
    let (or, oi, xr, xi) = (
        s.v[0].to_arr(),
        s.v[1].to_arr(),
        s.v[2].to_arr(),
        s.v[3].to_arr(),
    );
    for lane in 0..4 {
        let own = C {
            re: or[lane],
            im: oi[lane],
        };
        let cross = C {
            re: xr[lane],
            im: xi[lane],
        };
        if (lane >> q) & 1 == 0 {
            acc[0] = cadd(acc[0], own);
            acc[1] = cadd(acc[1], cross);
        } else {
            acc[3] = cadd(acc[3], own);
            acc[2] = cadd(acc[2], cross);
        }
    }
}
#[inline(always)]
fn fold_full<T: V>(s: &Red<T>, acc: &mut Acc) {
    for e in 0..4 {
        let (r, i) = (s.v[2 * e].to_arr(), s.v[2 * e + 1].to_arr());
        acc[e] = cadd(
            acc[e],
            C {
                re: (r[0] + r[1]) + (r[2] + r[3]),
                im: (i[0] + i[1]) + (i[2] + i[3]),
            },
        );
    }
}

#[inline(always)]
unsafe fn pair_back_g<W: G>(
    b: St,
    l: St,
    oa: usize,
    ob: usize,
    c: W,
    s: W,
    red: Option<&mut Red<W::H>>,
) {
    let (qa, qb, ra, rb) = (b.re(oa), b.re(ob), l.re(oa), l.re(ob));
    let (p0, p1, l0, l1) = (W::ld(qa), W::ld(qb), W::ld(ra), W::ld(rb));
    if let Some(red) = red {
        let ((p0r, p0i), (p1r, p1i)) = (p0.halves(), p1.halves());
        let ((l0r, l0i), (l1r, l1i)) = (l0.halves(), l1.halves());
        let [a, bb, cc, d, e, f, g, h] = &mut red.v;
        acc_mul(a, bb, l0r, l0i, p0r, p0i);
        acc_mul(cc, d, l0r, l0i, p1r, p1i);
        acc_mul(e, f, l1r, l1i, p0r, p0i);
        acc_mul(g, h, l1r, l1i, p1r, p1i);
    }
    s.fma(p1, c.mul(p0)).st(qa);
    s.fnma(p0, c.mul(p1)).st(qb);
    s.fma(l1, c.mul(l0)).st(ra);
    s.fnma(l0, c.mul(l1)).st(rb);
}

#[inline(always)]
unsafe fn block_back<W: G>(
    b: St,
    l: St,
    off: usize,
    k: usize,
    n: usize,
    rot: &[(f64, f64)],
    dg: &Diag,
    acc: Option<&mut [Acc]>,
) {
    let len = 1usize << k;
    diag_run::<W::H>(b, Some(l), dg, off, len);
    let want = acc.is_some();
    let (s0, s1) = lanes2_back_g::<W>(b, l, off, len, rot[0], rot[1], want);
    let mut acc = acc;
    if let Some(a) = acc.as_deref_mut() {
        fold_lanes(&s0, 0, &mut a[n - 1]);
        fold_lanes(&s1, 1, &mut a[n - 2]);
    }
    for q in 2..k {
        let st = 1usize << q;
        let (c, s) = (W::splat(rot[q].0), W::splat(rot[q].1));
        let mut red = Red::<W::H>::zero();
        let mut base = off;
        while base < off + len {
            let mut t = 0;
            while t < st {
                pair_back_g(
                    b,
                    l,
                    base + t,
                    base + t + st,
                    c,
                    s,
                    if want { Some(&mut red) } else { None },
                );
                t += 4;
            }
            base += 2 * st;
        }
        if let Some(a) = acc.as_deref_mut() {
            fold_full(&red, &mut a[n - 1 - q]);
        }
    }
}

#[inline(always)]
unsafe fn tile_back_g<W: G>(
    b: St,
    l: St,
    base: usize,
    g: (usize, usize, usize),
    n: usize,
    rot: &[(f64, f64)],
    mut acc: Option<&mut [Acc]>,
) {
    let (g0, g1, cb) = g;
    let c = 1usize << cb;
    let rows = 1usize << (g1 - g0);
    let want = acc.is_some();
    for q in g0..g1 {
        let (cv, sv) = (W::splat(rot[q].0), W::splat(rot[q].1));
        let rs = 1usize << (q - g0);
        let mut red = Red::<W::H>::zero();
        let mut r = 0;
        while r < rows {
            for rr in r..r + rs {
                let (o0, o1) = (base + (rr << g0), base + ((rr + rs) << g0));
                let mut t = 0;
                while t < c {
                    pair_back_g(
                        b,
                        l,
                        o0 + t,
                        o1 + t,
                        cv,
                        sv,
                        if want { Some(&mut red) } else { None },
                    );
                    t += 4;
                }
            }
            r += 2 * rs;
        }
        if let Some(a) = acc.as_deref_mut() {
            fold_full(&red, &mut a[n - 1 - q]);
        }
    }
}

// ------------------------------------------------------------------ work units, per ISA

/// One forward block: the diagonal before the step over [off, off + 2^k), then its rotations
/// on the block's low bits.
#[inline(always)]
unsafe fn fwd_block<W: G>(x: St, before: &Diag, rot: &[(f64, f64)], off: usize, k: usize) {
    diag_run::<W::H>(x, None, before, off, 1 << k);
    block_rot_g::<W>(x, off, k, rot);
}

/// The units the layers hand to threads, compiled once per instruction set. Each entry is a
/// leaf that inlines the generic kernels above, so the AVX2 table's code is AVX2 and FMA
/// throughout and the AVX-512 table's rotations are 8 doubles wide, chosen at run time
/// (`isa`): the crate itself is built for the baseline CPU. `$g` is the leaf's group (`G`),
/// its half the 4-lane vector of the diagonal and the reductions.
#[derive(Clone, Copy)]
struct Kern {
    fwd_block: unsafe fn(St, &Diag, &[(f64, f64)], usize, usize),
    fwd_tile: unsafe fn(St, usize, (usize, usize, usize), &[(f64, f64)]),
    back_block: unsafe fn(St, St, usize, usize, usize, &[(f64, f64)], &Diag, Option<&mut [Acc]>),
    back_tile:
        unsafe fn(St, St, usize, (usize, usize, usize), usize, &[(f64, f64)], Option<&mut [Acc]>),
    diag_chunk: unsafe fn(St, Option<St>, &Diag, usize),
}

macro_rules! kern_table {
    ($modname:ident, $g:ty $(, $feat:literal)?) => {
        mod $modname {
            use super::*;
            $(#[target_feature(enable = $feat)])?
            unsafe fn fwd_block(x: St, before: &Diag, rot: &[(f64, f64)], off: usize, k: usize) {
                super::fwd_block::<$g>(x, before, rot, off, k)
            }
            $(#[target_feature(enable = $feat)])?
            unsafe fn fwd_tile(x: St, base: usize, g: (usize, usize, usize), rot: &[(f64, f64)]) {
                super::tile_rot_g::<$g>(x, base, g, rot)
            }
            $(#[target_feature(enable = $feat)])?
            unsafe fn back_block(b: St, l: St, off: usize, k: usize, n: usize, rot: &[(f64, f64)], dg: &Diag, acc: Option<&mut [Acc]>) {
                super::block_back::<$g>(b, l, off, k, n, rot, dg, acc)
            }
            $(#[target_feature(enable = $feat)])?
            unsafe fn back_tile(b: St, l: St, base: usize, g: (usize, usize, usize), n: usize, rot: &[(f64, f64)], acc: Option<&mut [Acc]>) {
                super::tile_back_g::<$g>(b, l, base, g, n, rot, acc)
            }
            $(#[target_feature(enable = $feat)])?
            unsafe fn diag_chunk(x: St, pair: Option<St>, dg: &Diag, off: usize) {
                super::diag_chunk::<<$g as G>::H>(x, pair, dg, off)
            }
            pub(super) const KERN: Kern = Kern { fwd_block, fwd_tile, back_block, back_tile, diag_chunk };
        }
    };
}
kern_table!(k_scalar, Pair<S4>);
#[cfg(target_arch = "x86_64")]
kern_table!(k_avx2, Pair<avx::A4>, "avx2,fma");
#[cfg(target_arch = "x86_64")]
kern_table!(k_avx512, avx512::G8, "avx512f,avx2,fma");

// ------------------------------------------------------------------ layers

/// One forward step: the diagonal before it (`before`), then its rotations.
unsafe fn layer_fwd(kn: &Kern, x: St, sh: &Shape, rot: &[(f64, f64)], before: &Diag, par: bool) {
    let (n, k) = (sh.n, sh.k);
    let d = 1usize << n;
    let nb = d >> k;
    let blk = |i: usize| unsafe { (kn.fwd_block)(x, before, rot, i << k, k) };
    if par && nb > 1 {
        (0..nb).into_par_iter().for_each(blk);
    } else {
        (0..nb).for_each(blk);
    }
    for &g in &sh.groups {
        let (g0, g1, cb) = g;
        let tiles = d >> (g1 - g0) >> cb;
        let tile = |i: usize| unsafe { (kn.fwd_tile)(x, tile_base(i, g0, g1, cb), g, rot) };
        if par {
            (0..tiles).into_par_iter().for_each(tile);
        } else {
            (0..tiles).for_each(tile);
        }
    }
}

fn sum_into(dst: &mut [Acc], parts: &[Vec<Acc>]) {
    for p in parts {
        for (d, s) in dst.iter_mut().zip(p) {
            for e in 0..4 {
                d[e] = cadd(d[e], s[e]);
            }
        }
    }
}

/// One backward step. With `par`, every block's and tile's sums are kept apart and added in
/// index order, so the result doesn't depend on the thread count.
unsafe fn layer_back(
    kn: &Kern,
    b: St,
    l: St,
    sh: &Shape,
    rot: &[(f64, f64)],
    dg: &Diag,
    acc: Option<&mut [Acc]>,
    par: bool,
) {
    let (n, k) = (sh.n, sh.k);
    let d = 1usize << n;
    let nb = d >> k;
    let want = acc.is_some();
    if !par {
        let mut acc = acc;
        for i in 0..nb {
            (kn.back_block)(b, l, i << k, k, n, rot, dg, acc.as_deref_mut());
        }
        for &g in &sh.groups {
            let tiles = d >> (g.1 - g.0) >> g.2;
            for i in 0..tiles {
                (kn.back_tile)(
                    b,
                    l,
                    tile_base(i, g.0, g.1, g.2),
                    g,
                    n,
                    rot,
                    acc.as_deref_mut(),
                );
            }
        }
        return;
    }
    let fresh = || vec![[C::default(); 4]; n];
    let parts: Vec<Vec<Acc>> = (0..nb)
        .into_par_iter()
        .map(|i| {
            let mut a = fresh();
            unsafe {
                (kn.back_block)(
                    b,
                    l,
                    i << k,
                    k,
                    n,
                    rot,
                    dg,
                    if want { Some(&mut a) } else { None },
                )
            };
            a
        })
        .collect();
    let mut sums = fresh();
    sum_into(&mut sums, &parts);
    for &g in &sh.groups {
        let tiles = d >> (g.1 - g.0) >> g.2;
        let parts: Vec<Vec<Acc>> = (0..tiles)
            .into_par_iter()
            .map(|i| {
                let mut a = fresh();
                unsafe {
                    (kn.back_tile)(
                        b,
                        l,
                        tile_base(i, g.0, g.1, g.2),
                        g,
                        n,
                        rot,
                        if want { Some(&mut a) } else { None },
                    )
                };
                a
            })
            .collect();
        sum_into(&mut sums, &parts);
    }
    if let Some(acc) = acc {
        sum_into(acc, &[sums]);
    }
}

unsafe fn diag_all(kn: &Kern, x: St, pair: Option<St>, dg: &Diag, d: usize, par: bool) {
    let c = 1usize << dg.inter.kq;
    if par && d > c {
        (0..d / c)
            .into_par_iter()
            .for_each(|i| unsafe { (kn.diag_chunk)(x, pair, dg, i * c) });
    } else {
        let mut o = 0;
        while o < d {
            (kn.diag_chunk)(x, pair, dg, o);
            o += c;
        }
    }
}

// ------------------------------------------------------------------ the step sequence

struct Plan<'a> {
    n: usize,
    w: usize,
    b: usize,
    t: usize,
    weight: Vec<usize>,
    post: Vec<usize>,
    start: usize,
    end: usize,
    n_sub: usize,
    /// u [W, B, n_t, N, 2, 2]
    u: &'a [C],
    /// u's factors, [W, B, n_t, N] (atom order)
    f: Vec<Factor>,
    /// per row (or one shared)
    inter: Vec<Inter>,
}

impl Plan<'_> {
    fn stages(&self) -> usize {
        self.weight.len()
    }
    fn per_cell(&self) -> usize {
        self.n_sub * self.stages()
    }
    fn count(&self) -> usize {
        self.t * self.per_cell()
    }
    #[inline(always)]
    fn fac(&self, w: usize, b: usize, cell: usize, atom: usize) -> &Factor {
        &self.f[((w * self.b + b) * self.t + cell) * self.n + atom]
    }
    #[inline(always)]
    fn at(&self, j: usize) -> (usize, usize) {
        (self.weight[j % self.stages()], j / self.per_cell())
    }
    fn inter(&self, b: usize) -> &Inter {
        &self.inter[if self.inter.len() == 1 { 0 } else { b }]
    }
    /// The phase index after step j.
    fn after(&self, j: usize) -> usize {
        if j == self.count() - 1 {
            self.end
        } else {
            self.post[j % self.stages()]
        }
    }
    fn rot(&self, j: usize, b: usize, out: &mut Vec<(f64, f64)>) {
        let (w, cell) = self.at(j);
        out.clear();
        for q in 0..self.n {
            let f = self.fac(w, b, cell, self.n - 1 - q);
            out.push((f.c, f.s));
        }
    }
    /// Per-bit factors: D_l of step `j` (if any) times D_r of step `next` (if any).
    fn bits(&self, j: Option<usize>, next: Option<usize>, b: usize, out: &mut Vec<[C; 2]>) {
        out.clear();
        for q in 0..self.n {
            let atom = self.n - 1 - q;
            let mut f = [ONE, ONE];
            if let Some(j) = j {
                let (w, cell) = self.at(j);
                f = self.fac(w, b, cell, atom).l;
            }
            if let Some(m) = next {
                let (w, cell) = self.at(m);
                f[1] = cmul(f[1], self.fac(w, b, cell, atom).r1);
            }
            out.push(f);
        }
    }
}

unsafe fn forward_row(
    kn: &Kern,
    plan: &Plan,
    x: St,
    b: usize,
    start: usize,
    stop: usize,
    par: bool,
) {
    let sh = shape(plan.n);
    let d = 1usize << plan.n;
    let inter = plan.inter(b);
    let mut rot = Vec::with_capacity(plan.n);
    let mut bits = Vec::with_capacity(plan.n);
    if start == stop {
        if start == 0 {
            plan.bits(None, None, b, &mut bits);
            let dg = Diag {
                f: &bits,
                phase: Some(plan.start),
                inter,
            };
            diag_all(kn, x, None, &dg, d, par);
        }
        return;
    }
    for j in start..stop {
        // the diagonal before step j: [start phase and] D_r(j), or D_r(j) . phase(j-1) . D_l(j-1)
        let (prev, phase) = if j == start {
            (None, if j == 0 { Some(plan.start) } else { None })
        } else {
            (Some(j - 1), Some(plan.after(j - 1)))
        };
        plan.bits(prev, Some(j), b, &mut bits);
        let dg = Diag {
            f: &bits,
            phase,
            inter,
        };
        plan.rot(j, b, &mut rot);
        layer_fwd(kn, x, &sh, &rot, &dg, par);
    }
    plan.bits(Some(stop - 1), None, b, &mut bits);
    let dg = Diag {
        f: &bits,
        phase: Some(plan.after(stop - 1)),
        inter,
    };
    diag_all(kn, x, None, &dg, d, par);
}

/// grad_u[w, b, cell, i] = (D_l G' D_l^H) @ u[w, b, cell, i]. `gu` is grad_u's start: rows
/// write disjoint entries (row b's), so rows may run on threads at once.
unsafe fn flush(plan: &Plan, acc: &mut [Vec<Acc>], gu: Pc, b: usize, cell: usize) {
    let n = plan.n;
    for w in 0..plan.w {
        let base = (((w * plan.b + b) * plan.t + cell) * n) * 4;
        for i in 0..n {
            let gp = acc[w][i];
            let l = plan.fac(w, b, cell, i).l;
            let g = [
                gp[0],
                cmul(cmul(l[0], conj(l[1])), gp[1]),
                cmul(cmul(l[1], conj(l[0])), gp[2]),
                gp[3],
            ];
            let m = &plan.u[base + i * 4..base + i * 4 + 4];
            let o = gu.0.add(base + i * 4);
            *o = cadd(cmul(g[0], m[0]), cmul(g[1], m[2]));
            *o.add(1) = cadd(cmul(g[0], m[1]), cmul(g[1], m[3]));
            *o.add(2) = cadd(cmul(g[2], m[0]), cmul(g[3], m[2]));
            *o.add(3) = cadd(cmul(g[2], m[1]), cmul(g[3], m[3]));
            acc[w][i] = [C::default(); 4];
        }
    }
}

unsafe fn backward_row(
    kn: &Kern,
    plan: &Plan,
    bs: St,
    ls: St,
    gu: Option<Pc>,
    b: usize,
    par: bool,
) {
    let sh = shape(plan.n);
    let (n, count, d) = (plan.n, plan.count(), 1usize << plan.n);
    let inter = plan.inter(b);
    let mut rot = Vec::with_capacity(n);
    let mut bits = Vec::with_capacity(n);
    let mut acc: Vec<Vec<Acc>> = vec![vec![[C::default(); 4]; n]; plan.w];
    for j in (0..count).rev() {
        plan.rot(j, b, &mut rot);
        let next = if j + 1 < count { Some(j + 1) } else { None };
        plan.bits(Some(j), next, b, &mut bits);
        let dg = Diag {
            f: &bits,
            phase: Some(plan.after(j)),
            inter,
        };
        let (w, cell) = plan.at(j);
        let a = if gu.is_some() {
            Some(acc[w].as_mut_slice())
        } else {
            None
        };
        layer_back(kn, bs, ls, &sh, &rot, &dg, a, par);
        if j % plan.per_cell() == 0
            && let Some(g) = gu
        {
            flush(plan, &mut acc, g, b, cell);
        }
    }
    plan.bits(None, if count > 0 { Some(0) } else { None }, b, &mut bits);
    let dg = Diag {
        f: &bits,
        phase: Some(plan.start),
        inter,
    };
    diag_all(kn, bs, Some(ls), &dg, d, par);
}

/// A complex pointer that rows on several threads share, each writing its own entries.
#[derive(Clone, Copy)]
struct Pc(*mut C);
unsafe impl Send for Pc {}
unsafe impl Sync for Pc {}

// ------------------------------------------------------------------ dispatch

#[derive(Clone, Copy, PartialEq)]
enum Isa {
    Scalar,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    #[cfg(target_arch = "x86_64")]
    Avx512,
}

/// The best leaf the CPU has: AVX-512 (avx512f, with AVX2 and FMA), else AVX2 and FMA, else the
/// portable path. COSMIQ_RUST_ISA caps it at a leaf by `isa_name`'s name ("scalar" or
/// "avx2+fma"; another value caps nothing), and COSMIQ_RUST_SCALAR=1 is "scalar": the tests
/// and benchmarks run every leaf the CPU has this way. Leaves without an AVX-512 table of their
/// own (dense, blockade, density_matrix's gradients) run their AVX2 one under `Avx512`.
fn isa() -> Isa {
    let cap = std::env::var("COSMIQ_RUST_ISA").unwrap_or_default();
    if cap == "scalar" || std::env::var_os("COSMIQ_RUST_SCALAR").is_some_and(|v| v == "1") {
        return Isa::Scalar;
    }
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        if cap != "avx2+fma" && is_x86_feature_detected!("avx512f") {
            return Isa::Avx512;
        }
        return Isa::Avx2;
    }
    Isa::Scalar
}

fn kern() -> &'static Kern {
    match isa() {
        #[cfg(target_arch = "x86_64")]
        Isa::Avx512 => &k_avx512::KERN,
        #[cfg(target_arch = "x86_64")]
        Isa::Avx2 => &k_avx2::KERN,
        Isa::Scalar => &k_scalar::KERN,
    }
}

// ------------------------------------------------------------------ threads

thread_local! {
    /// The count the calling thread's next calls run at (`set_threads`); 0: rayon's own pool.
    static WANT: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}
static POOLS: std::sync::Mutex<Vec<(usize, std::sync::Arc<rayon::ThreadPool>)>> =
    std::sync::Mutex::new(Vec::new());

/// `f` on a pool of the calling thread's count: one pool per count, kept for the process.
pub(crate) fn pooled<R: Send>(f: impl FnOnce() -> R + Send) -> R {
    let k = WANT.with(|w| w.get());
    if k == 0 {
        return f();
    }
    let pool = {
        let mut pools = POOLS.lock().unwrap_or_else(|e| e.into_inner());
        match pools.iter().find(|(c, _)| *c == k) {
            Some((_, p)) => p.clone(),
            None => {
                let p = std::sync::Arc::new(
                    rayon::ThreadPoolBuilder::new()
                        .num_threads(k)
                        .build()
                        .expect("a rayon pool"),
                );
                pools.push((k, p.clone()));
                p
            }
        }
    };
    pool.install(f)
}

/// The thread count this Python thread's next calls run at (cosmiq passes torch's intra-op
/// count, so `threads=` and OMP_NUM_THREADS apply to the engine as to torch). 0: rayon's pool.
#[pyfunction]
fn set_threads(k: usize) {
    WANT.with(|w| w.set(k.min(1024)));
}

// ------------------------------------------------------------------ python

/// The split call's sizes and tables, checked against each other and the arrays.
struct Sizes {
    n: usize,
    w: usize,
    b: usize,
    t: usize,
}

#[allow(clippy::too_many_arguments)]
fn make_plan<'a>(
    sz: &Sizes,
    weight: Vec<usize>,
    post: Vec<usize>,
    start: usize,
    end: usize,
    n_sub: usize,
    u: &'a [C],
    thetas: Vec<f64>,
    j: &[f64],
    j_rows: usize,
    gamma: Option<&[f64]>,
) -> PyResult<Plan<'a>> {
    let (n, w, b, t) = (sz.n, sz.w, sz.b, sz.t);
    check((2..=30).contains(&n), "n must be 2..=30")?;
    check(
        n_sub >= 1 && !weight.is_empty() && post.len() == weight.len(),
        "bad step plan",
    )?;
    check(
        weight.iter().all(|&x| x < w),
        "a step's rotation weight is out of range",
    )?;
    check(
        post.iter().chain([&start, &end]).all(|&x| x < thetas.len()),
        "a step's phase weight is out of range",
    )?;
    check(
        j_rows == 1 || j_rows == b,
        "couplings: one row, or one per state row",
    )?;
    check(
        j.len() == j_rows * n * n,
        "couplings must be [J_rows, N, N]",
    )?;
    check(
        gamma.is_none_or(|g| g.len() == n),
        "damping rates must be [N]",
    )?;
    check(
        u.len() == w * b * t * n * 4,
        "u must be [W, B, n_t, N, 2, 2]",
    )?;
    let f = u
        .chunks_exact(4)
        .map(|e| factor([e[0], e[1], e[2], e[3]]))
        .collect();
    let inter = (0..j_rows)
        .map(|r| Inter::new(n, &j[r * n * n..(r + 1) * n * n], gamma, &thetas))
        .collect();
    Ok(Plan {
        n,
        w,
        b,
        t,
        weight,
        post,
        start,
        end,
        n_sub,
        u,
        f,
        inter,
    })
}

/// Rows on threads at once below PAR_D amplitudes; from it, one row at a time with each
/// layer split across threads. Neither choice depends on the thread count.
fn rows<F: Fn(usize, bool) + Sync>(b: usize, d: usize, row: F) {
    if d >= PAR_D || b == 1 {
        for r in 0..b {
            row(r, d >= PAR_D);
        }
    } else {
        (0..b).into_par_iter().for_each(|r| row(r, false));
    }
}

/// Steps [start, stop) on x [B, D] (complex128) in place. u [W, B, n_t, N, 2, 2] complex128;
/// thetas: c * tau per phase index; j: couplings [J_rows, N, N] float64 (atom order); gamma:
/// damping rates [N] float64 or None.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (x, n, w, b, t, weight, post, start_phase, end_phase, n_sub, u, thetas, j, j_rows, gamma, start, stop))]
fn forward(
    py: Python<'_>,
    mut x: PyReadwriteArrayDyn<'_, C>,
    n: usize,
    w: usize,
    b: usize,
    t: usize,
    weight: Vec<usize>,
    post: Vec<usize>,
    start_phase: usize,
    end_phase: usize,
    n_sub: usize,
    u: PyReadonlyArrayDyn<'_, C>,
    thetas: Vec<f64>,
    j: PyReadonlyArrayDyn<'_, f64>,
    j_rows: usize,
    gamma: Option<PyReadonlyArrayDyn<'_, f64>>,
    start: usize,
    stop: usize,
) -> PyResult<()> {
    let d = 1usize << n.min(30);
    let sz = Sizes { n, w, b, t };
    let us = ro(&u, "u", w * b * t * n * 4)?;
    let js = ro(&j, "j", j_rows * n * n)?;
    let gs = match &gamma {
        Some(g) => Some(ro(g, "gamma", n)?),
        None => None,
    };
    let plan = make_plan(
        &sz,
        weight,
        post,
        start_phase,
        end_phase,
        n_sub,
        us,
        thetas,
        js,
        j_rows,
        gs,
    )?;
    check(
        start <= stop && stop <= plan.count(),
        "steps [start, stop) out of range",
    )?;
    let xs = rw(&mut x, "x", b * d)?;
    let kn = kern();
    py.allow_threads(|| {
        crate::pooled(|| {
            let rows_of: Vec<&mut [C]> = xs.chunks_exact_mut(d).collect();
            let ptrs: Vec<P> = rows_of
                .into_iter()
                .map(|r| P(r.as_mut_ptr() as *mut f64))
                .collect();
            rows(b, d, |r, par| unsafe {
                let ptr = ptrs[r].get();
                to_aosoa(ptr, d);
                forward_row(kn, &plan, St(P(ptr)), r, start, stop, par);
                from_aosoa(ptr, d);
            });
        })
    });
    Ok(())
}

/// The whole reverse sweep on pair [2, B, D] in place; grad_u None or [W, B, n_t, N, 2, 2],
/// written.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (pair, grad_u, n, w, b, t, weight, post, start_phase, end_phase, n_sub, u, thetas, j, j_rows, gamma))]
fn backward(
    py: Python<'_>,
    mut pair: PyReadwriteArrayDyn<'_, C>,
    grad_u: Option<PyReadwriteArrayDyn<'_, C>>,
    n: usize,
    w: usize,
    b: usize,
    t: usize,
    weight: Vec<usize>,
    post: Vec<usize>,
    start_phase: usize,
    end_phase: usize,
    n_sub: usize,
    u: PyReadonlyArrayDyn<'_, C>,
    thetas: Vec<f64>,
    j: PyReadonlyArrayDyn<'_, f64>,
    j_rows: usize,
    gamma: Option<PyReadonlyArrayDyn<'_, f64>>,
) -> PyResult<()> {
    let d = 1usize << n.min(30);
    let sz = Sizes { n, w, b, t };
    let us = ro(&u, "u", w * b * t * n * 4)?;
    let js = ro(&j, "j", j_rows * n * n)?;
    let gs = match &gamma {
        Some(g) => Some(ro(g, "gamma", n)?),
        None => None,
    };
    let plan = make_plan(
        &sz,
        weight,
        post,
        start_phase,
        end_phase,
        n_sub,
        us,
        thetas,
        js,
        j_rows,
        gs,
    )?;
    let ps = rw(&mut pair, "pair", 2 * b * d)?;
    let mut grad_u = grad_u;
    let gu = match grad_u.as_mut() {
        Some(g) => Some(Pc(rw(g, "grad_u", w * b * t * n * 4)?.as_mut_ptr())),
        None => None,
    };
    let kn = kern();
    py.allow_threads(|| {
        crate::pooled(|| {
            let base = P(ps.as_mut_ptr() as *mut f64);
            rows(b, d, |r, par| unsafe {
                let (pb, pl) = (base.get().add(2 * r * d), base.get().add(2 * (b + r) * d));
                to_aosoa(pb, d);
                to_aosoa(pl, d);
                backward_row(kn, &plan, St(P(pb)), St(P(pl)), gu, r, par);
                from_aosoa(pb, d);
                from_aosoa(pl, d);
            });
        })
    });
    Ok(())
}

/// The instruction set the split kernels run with: "avx512", "avx2+fma" or "scalar".
#[pyfunction]
fn isa_name() -> &'static str {
    match isa() {
        #[cfg(target_arch = "x86_64")]
        Isa::Avx512 => "avx512",
        #[cfg(target_arch = "x86_64")]
        Isa::Avx2 => "avx2+fma",
        Isa::Scalar => "scalar",
    }
}

#[pymodule]
fn _rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(forward, m)?)?;
    m.add_function(wrap_pyfunction!(backward, m)?)?;
    m.add_function(wrap_pyfunction!(isa_name, m)?)?;
    m.add_function(wrap_pyfunction!(set_threads, m)?)?;
    m.add_function(wrap_pyfunction!(blk::blk_forward, m)?)?;
    m.add_function(wrap_pyfunction!(blk::blk_backward, m)?)?;
    m.add_function(wrap_pyfunction!(su::scheme_u, m)?)?;
    m.add_function(wrap_pyfunction!(su::scheme_u_vjp, m)?)?;
    m.add_function(wrap_pyfunction!(dense::dense_forward, m)?)?;
    m.add_function(wrap_pyfunction!(dense::dense_backward, m)?)?;
    m.add_function(wrap_pyfunction!(dense::dense_eigh, m)?)?;
    m.add_function(wrap_pyfunction!(dense::dense_cell_eigh, m)?)?;
    m.add_function(wrap_pyfunction!(dm::dm_forward, m)?)?;
    m.add_function(wrap_pyfunction!(dm::dm_backward, m)?)?;
    m.add_function(wrap_pyfunction!(hw::hw_forward, m)?)?;
    m.add_function(wrap_pyfunction!(kry::kry_forward, m)?)?;
    m.add_function(wrap_pyfunction!(kry::kry_tri_exp, m)?)?;
    m.add_function(wrap_pyfunction!(obs::obs_sums, m)?)?;
    m.add_function(wrap_pyfunction!(obs::obs_spread, m)?)?;
    m.add_function(wrap_pyfunction!(obs::obs_dot, m)?)?;
    m.add_function(wrap_pyfunction!(dm_heap::heap, m)?)?;
    m.add_function(wrap_pyfunction!(dm_heap::heap_reset, m)?)?;
    Ok(())
}

//! The readouts' sums over the basis, for runs on the engine: `density()`'s Σ_s p_s·b_i(s),
//! `correlation()`'s Σ_s p_s·b_i(s)·b_j(s), a diagonal's Σ_s p_s·w_s, and the transposes the
//! gradients need, over a dense distribution (index s, atom 0 the most significant bit) or a
//! sparse one (keys, bit q = atom q).
//!
//! torch hands these products to BLAS, whose split of a long sum can follow the thread count
//! (MKL's AVX-512 code on Intel does), so the same run read different bits at 1 and 4 threads.
//! Here every sum runs in an order fixed by the sizes alone: a row's basis is cut into chunks
//! whose bounds depend only on (rows, length), each chunk is summed in index order, and the
//! chunks' partial sums are added in chunk order. Threads take whole chunks, so the result is
//! the same at every thread count. The transposes have no long sums: each output element adds
//! its few terms in atom order.

use super::arr::{check, ro, rw};
use numpy::{PyReadonlyArrayDyn, PyReadwriteArrayDyn};
use pyo3::prelude::*;
use rayon::prelude::*;

/// The fewest basis elements a chunk holds (unless the row is shorter).
const CHUNK_MIN: usize = 1 << 12;
/// The most chunks over all rows of one call, which bounds the partial sums held at once.
const CHUNKS_MAX: usize = 1024;

/// How each basis element names its atoms: bit i of `word(s)` is atom i.
#[derive(Clone, Copy)]
enum Basis<'a> {
    /// s itself, atom 0 the most significant of n bits.
    Dense(u32),
    /// keys[s], bit q = atom q.
    Sparse(&'a [i64]),
}

impl Basis<'_> {
    #[inline(always)]
    fn word(self, s: usize) -> u64 {
        match self {
            Basis::Dense(n) => (s as u64).reverse_bits() >> (64 - n),
            Basis::Sparse(keys) => keys[s] as u64,
        }
    }
}

/// The chunk length for `rows` rows of `len` elements: fixed by the sizes, never by threads.
fn chunk_len(rows: usize, len: usize) -> usize {
    let per_row = (CHUNKS_MAX / rows.max(1)).max(1);
    len.div_ceil(per_row).max(CHUNK_MIN).min(len.max(1))
}

/// Atom indices set in `w`, ascending, into `at`; how many.
#[inline(always)]
fn atoms_of(mut w: u64, at: &mut [usize; 64]) -> usize {
    let mut k = 0;
    while w != 0 {
        at[k] = w.trailing_zeros() as usize;
        k += 1;
        w &= w - 1;
    }
    k
}

/// One chunk's sums into `acc` (m = n, or n·n with only i <= j filled).
fn chunk_sums(
    p: &[f64],
    w: Option<&[f64]>,
    basis: Basis<'_>,
    lo: usize,
    n: usize,
    pairs: bool,
    acc: &mut [f64],
) {
    let mut at = [0usize; 64];
    for (k, &v) in p.iter().enumerate() {
        let s = lo + k;
        if let Some(w) = w {
            acc[0] += v * w[s];
            continue;
        }
        let c = atoms_of(basis.word(s), &mut at);
        if pairs {
            for a in 0..c {
                let row = at[a] * n;
                for &j in &at[a..c] {
                    acc[row + j] += v;
                }
            }
        } else {
            for &i in &at[..c] {
                acc[i] += v;
            }
        }
    }
}

/// out [rows, m] = the sums of p [rows, len] (m = 1 with `w`, n, or n·n).
fn sums(
    p: &[f64],
    w: Option<&[f64]>,
    basis: Basis<'_>,
    rows: usize,
    len: usize,
    n: usize,
    pairs: bool,
    out: &mut [f64],
) {
    let m = if w.is_some() {
        1
    } else if pairs {
        n * n
    } else {
        n
    };
    let chunk = chunk_len(rows, len);
    let per_row = len.div_ceil(chunk);
    let mut parts = vec![0.0f64; rows * per_row * m];
    parts.par_chunks_mut(m).enumerate().for_each(|(idx, acc)| {
        let (r, c) = (idx / per_row, idx % per_row);
        let lo = c * chunk;
        let hi = (lo + chunk).min(len);
        chunk_sums(&p[r * len + lo..r * len + hi], w, basis, lo, n, pairs, acc);
    });
    for r in 0..rows {
        let o = &mut out[r * m..(r + 1) * m];
        o.fill(0.0);
        for c in 0..per_row {
            let part = &parts[(r * per_row + c) * m..(r * per_row + c + 1) * m];
            for (x, y) in o.iter_mut().zip(part) {
                *x += y;
            }
        }
        if pairs && w.is_none() {
            for i in 0..n {
                for j in 0..i {
                    o[i * n + j] = o[j * n + i];
                }
            }
        }
    }
}

/// out [rows, len] = the transpose of `sums` applied to g [rows, m]: out[r, s] = Σ_i g[r, i]·b_i(s),
/// or Σ_{i,j} g[r, i, j]·b_i(s)·b_j(s), each in atom order.
fn spread(
    g: &[f64],
    basis: Basis<'_>,
    rows: usize,
    len: usize,
    n: usize,
    pairs: bool,
    out: &mut [f64],
) {
    let m = if pairs { n * n } else { n };
    let chunk = chunk_len(rows, len);
    out.par_chunks_mut(len.max(1))
        .enumerate()
        .for_each(|(r, row)| {
            let gr = &g[r * m..(r + 1) * m];
            row.par_chunks_mut(chunk.max(1))
                .enumerate()
                .for_each(|(c, o)| {
                    let mut at = [0usize; 64];
                    let lo = c * chunk;
                    for (k, x) in o.iter_mut().enumerate() {
                        let cnt = atoms_of(basis.word(lo + k), &mut at);
                        let mut t = 0.0;
                        if pairs {
                            for &i in &at[..cnt] {
                                for &j in &at[..cnt] {
                                    t += gr[i * n + j];
                                }
                            }
                        } else {
                            for &i in &at[..cnt] {
                                t += gr[i];
                            }
                        }
                        *x = t;
                    }
                });
        });
}

/// The basis of a call: dense (keys None, len = 2^n, 1 <= n <= 30) or sparse (every key in
/// [0, 2^n), 1 <= n <= 63); n <= 64 atoms index `atoms_of`'s table either way.
fn basis_of<'a>(keys: Option<&'a [i64]>, n: usize, len: usize) -> PyResult<Basis<'a>> {
    match keys {
        None => {
            check((1..=30).contains(&n), "a dense readout needs 1 <= n <= 30")?;
            check(len == 1 << n, "a dense readout's length must be 2^n")?;
            Ok(Basis::Dense(n as u32))
        }
        Some(k) => {
            check((1..=63).contains(&n), "a sparse readout needs 1 <= n <= 63")?;
            check(k.len() == len, "a sparse readout needs one key per element")?;
            check(
                k.iter().all(|&x| x >= 0 && (x as u64) >> n == 0),
                "every key must be in [0, 2^n)",
            )?;
            Ok(Basis::Sparse(k))
        }
    }
}

/// out [rows, n] (pairs False) or [rows, n, n] (pairs True) = the bit sums of p [rows, len]:
/// `density()`'s and `correlation()`'s readouts, the same at every thread count.
#[pyfunction]
#[pyo3(signature = (p, rows, len, n, pairs, keys, out))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn obs_sums(
    py: Python<'_>,
    p: PyReadonlyArrayDyn<'_, f64>,
    rows: usize,
    len: usize,
    n: usize,
    pairs: bool,
    keys: Option<PyReadonlyArrayDyn<'_, i64>>,
    mut out: PyReadwriteArrayDyn<'_, f64>,
) -> PyResult<()> {
    let ks = match &keys {
        Some(k) => Some(ro(k, "keys", len)?),
        None => None,
    };
    let basis = basis_of(ks, n, len)?;
    check((1..=1 << 24).contains(&rows), "rows must be in [1, 2^24]")?;
    let ps = ro(&p, "p", rows * len)?;
    let m = if pairs { n * n } else { n };
    let os = rw(&mut out, "out", rows * m)?;
    py.allow_threads(|| crate::pooled(|| sums(ps, None, basis, rows, len, n, pairs, os)));
    Ok(())
}

/// out [rows, len] = the transpose of `obs_sums` on g [rows, n] or [rows, n, n]: the cotangent of
/// p, each element's terms added in atom order.
#[pyfunction]
#[pyo3(signature = (g, rows, len, n, pairs, keys, out))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn obs_spread(
    py: Python<'_>,
    g: PyReadonlyArrayDyn<'_, f64>,
    rows: usize,
    len: usize,
    n: usize,
    pairs: bool,
    keys: Option<PyReadonlyArrayDyn<'_, i64>>,
    mut out: PyReadwriteArrayDyn<'_, f64>,
) -> PyResult<()> {
    let ks = match &keys {
        Some(k) => Some(ro(k, "keys", len)?),
        None => None,
    };
    let basis = basis_of(ks, n, len)?;
    check((1..=1 << 24).contains(&rows), "rows must be in [1, 2^24]")?;
    let m = if pairs { n * n } else { n };
    let gs = ro(&g, "g", rows * m)?;
    let os = rw(&mut out, "out", rows * len)?;
    py.allow_threads(|| crate::pooled(|| spread(gs, basis, rows, len, n, pairs, os)));
    Ok(())
}

/// out [rows] = p [rows, len] · w [len]: a diagonal's readout, the same at every thread count.
#[pyfunction]
pub(crate) fn obs_dot(
    py: Python<'_>,
    p: PyReadonlyArrayDyn<'_, f64>,
    rows: usize,
    len: usize,
    w: PyReadonlyArrayDyn<'_, f64>,
    mut out: PyReadwriteArrayDyn<'_, f64>,
) -> PyResult<()> {
    check((1..=1 << 24).contains(&rows), "rows must be in [1, 2^24]")?;
    check((1..=1 << 30).contains(&len), "len must be in [1, 2^30]")?;
    let ps = ro(&p, "p", rows * len)?;
    let ws = ro(&w, "w", len)?;
    let os = rw(&mut out, "out", rows)?;
    // With weights the basis isn't read (no bits): any basis will do.
    py.allow_threads(|| {
        crate::pooled(|| sums(ps, Some(ws), Basis::Dense(1), rows, len, 1, false, os))
    });
    Ok(())
}

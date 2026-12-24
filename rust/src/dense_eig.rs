//! `dense`'s eigensolver: real symmetric A = R diag(λ) R^T, deterministic.
//!
//! Why real and of size D. A cell's H = Σᵢ hᵢ + diag(V), hᵢ = [[0, Ωᵢe^{-iφ}/2],
//! [Ωᵢe^{iφ}/2, -Δᵢ]], couples x to x ⊕ bitᵢ only, with the phase e^{∓iφ} set by whether the
//! flip adds or removes an excitation. So H = P H_r P^H exactly, with P = diag(e^{iφ·|x|})
//! (|x| the excitation count) and H_r real symmetric: diag(V(x) - Σᵢ Δᵢ xᵢ) and Ωᵢ/2 on every
//! single flip (the same holds for one phase per atom, P = diag(e^{iΣᵢφᵢxᵢ})). H's
//! eigenvectors are P's columns times H_r's, its eigenvalues H_r's: a real problem of the same
//! size, a quarter of a complex one's arithmetic, with no gauge freedom left to fix.
//!
//! The method (EISPACK's tred2 and tql2, Numerical Recipes' tqli): Householder reflections
//! reduce A to a tridiagonal T = Qh^T A Qh, then implicit QL with the shift from T's leading
//! 2 x 2 (Wilkinson's choice: its eigenvalue nearer d_l) takes T = Z Λ Z^T by plane
//! rotations; R = Qh Z. The rotations are kept as a list, so a caller can apply R and R^T to
//! a vector in O(D²) (the forward run) or build R itself (the gradient).
//!
//! Deterministic: one matrix is one thread's work, in a fixed order of operations; the only
//! reductions are `dot`'s four fixed partial sums. No fused multiply-add is used (Rust never
//! contracts a*b+c), so the portable and the AVX2 builds of the callers (`dense`'s per-ISA
//! leaves, which inline these) give the same bits. Everything here is `#[inline(always)]`,
//! so it is compiled inside those leaves.

/// One decomposition's buffers, for matrices of size `d`.
pub(crate) struct Eig {
    pub(crate) d: usize,
    /// D x D, row-major: the matrix, then the reflectors (row k holds v_k on k+1..D, v_k[k+1]
    /// = 1)
    pub(crate) a: Vec<f64>,
    /// the reflectors' τ_k (H_k = I - τ_k v_k v_k^T); 0: no reflection
    pub(crate) tau: Vec<f64>,
    /// T's diagonal, then the eigenvalues (in QL's order, not sorted)
    pub(crate) lam: Vec<f64>,
    /// T's off-diagonal: e[k] = T[k+1][k]
    pub(crate) e: Vec<f64>,
    work: Vec<f64>,
    /// the rotations in the order QL made them: G acts on (i, i+1) as [[c, s], [-s, c]],
    /// Z = G_1 G_2 ... G_M
    pub(crate) rot_i: Vec<u8>,
    pub(crate) rot_cs: Vec<f64>,
}

impl Eig {
    pub(crate) fn new(d: usize) -> Self {
        Eig {
            d,
            a: vec![0.0; d * d],
            tau: vec![0.0; d],
            lam: vec![0.0; d],
            e: vec![0.0; d],
            work: vec![0.0; d],
            rot_i: Vec::with_capacity(d * d),
            rot_cs: Vec::with_capacity(2 * d * d),
        }
    }
}

/// Σ x_i y_i in four fixed partial sums, (s0 + s1) + (s2 + s3), then the tail in order.
#[inline(always)]
pub(crate) fn dot(x: &[f64], y: &[f64]) -> f64 {
    let n = x.len().min(y.len());
    let (x, y) = (&x[..n], &y[..n]);
    let mut acc = [0.0f64; 4];
    let (xc, yc) = (x.chunks_exact(4), y.chunks_exact(4));
    let (xr, yr) = (xc.remainder(), yc.remainder());
    for (a, b) in xc.zip(yc) {
        acc[0] += a[0] * b[0];
        acc[1] += a[1] * b[1];
        acc[2] += a[2] * b[2];
        acc[3] += a[3] * b[3];
    }
    let mut s = (acc[0] + acc[1]) + (acc[2] + acc[3]);
    for (a, b) in xr.iter().zip(yr) {
        s += a * b;
    }
    s
}

/// y += a x
#[inline(always)]
pub(crate) fn axpy(a: f64, x: &[f64], y: &mut [f64]) {
    for (yi, xi) in y.iter_mut().zip(x) {
        *yi += a * xi;
    }
}

/// √(a² + b²), by `hypot` only where the squares could leave f64's range.
#[inline(always)]
fn pythag(a: f64, b: f64) -> f64 {
    let big = a.abs().max(b.abs());
    if big > 1e150 || (big < 1e-150 && big > 0.0) {
        a.hypot(b)
    } else {
        (a * a + b * b).sqrt()
    }
}

/// A (in `eig.a`, symmetric, both triangles) to tridiagonal T = Qh^T A Qh: `lam` and `e`
/// hold T, `a`'s rows and `tau` the reflectors. The trailing block is updated whole (both
/// triangles, in the same order, so it stays exactly symmetric), row by row.
#[inline(always)]
pub(crate) fn tridiagonalize(eig: &mut Eig) {
    let d = eig.d;
    let (a, tau, lam, e, p) = (
        &mut eig.a[..],
        &mut eig.tau[..],
        &mut eig.lam[..],
        &mut eig.e[..],
        &mut eig.work[..],
    );
    tau.fill(0.0);
    e.fill(0.0);
    for k in 0..d.saturating_sub(2) {
        let m = k + 1;
        lam[k] = a[k * d + k];
        let x0 = a[k * d + m];
        let rest = &a[k * d + m + 1..k * d + d];
        let sigma = dot(rest, rest);
        if sigma == 0.0 {
            // already tridiagonal in this column: H_k = I
            e[k] = x0;
            continue;
        }
        let norm = (x0 * x0 + sigma).sqrt();
        let alpha = if x0 >= 0.0 { -norm } else { norm };
        // LAPACK's dlarfg: H x = alpha e_1, v = x / (x0 - alpha), v_0 = 1, τ = (alpha - x0)/alpha
        let t = (alpha - x0) / alpha;
        let scale = 1.0 / (x0 - alpha);
        e[k] = alpha;
        tau[k] = t;
        a[k * d + m] = 1.0;
        for j in m + 1..d {
            a[k * d + j] *= scale;
        }
        // p = τ B v (B = A[m.., m..], symmetric: Bv = Σ_i v_i B[i][..])
        let s = d - m;
        let pv = &mut p[..s];
        pv.fill(0.0);
        for i in 0..s {
            let vi = a[k * d + m + i];
            axpy(vi, &a[(m + i) * d + m..(m + i) * d + d], pv);
        }
        for x in pv.iter_mut() {
            *x *= t;
        }
        // w = p - (τ/2)(p·v) v
        let v = &a[k * d + m..k * d + d];
        let c = 0.5 * t * dot(pv, v);
        for (x, vi) in pv.iter_mut().zip(v) {
            *x -= c * vi;
        }
        // B -= v w^T + w v^T, row by row
        let (head, tail) = a.split_at_mut(m * d);
        let v = &head[k * d + m..k * d + d];
        for i in 0..s {
            let (vi, wi) = (v[i], pv[i]);
            let row = &mut tail[i * d + m..i * d + d];
            for ((x, vj), wj) in row.iter_mut().zip(v).zip(pv.iter()) {
                *x -= vi * wj + wi * vj;
            }
        }
    }
    if d >= 2 {
        lam[d - 2] = a[(d - 2) * d + d - 2];
        e[d - 2] = a[(d - 2) * d + d - 1];
    }
    if d >= 1 {
        lam[d - 1] = a[d * d - 1];
        e[d - 1] = 0.0;
    }
}

/// T's eigenvalues by implicit QL (in `lam`), the rotations kept in `rot_i`, `rot_cs`.
/// False if an eigenvalue takes more than 60 iterations.
#[inline(always)]
pub(crate) fn ql(eig: &mut Eig) -> bool {
    let n = eig.d;
    let (dg, e) = (&mut eig.lam[..], &mut eig.e[..]);
    let (ri, rcs) = (&mut eig.rot_i, &mut eig.rot_cs);
    ri.clear();
    rcs.clear();
    for l in 0..n {
        let mut iter = 0;
        loop {
            let mut m = l;
            while m + 1 < n {
                let dd = dg[m].abs() + dg[m + 1].abs();
                if e[m].abs() <= f64::EPSILON * dd {
                    break;
                }
                m += 1;
            }
            if m == l {
                break;
            }
            iter += 1;
            if iter > 60 {
                return false;
            }
            let mut g = (dg[l + 1] - dg[l]) / (2.0 * e[l]);
            let mut r = pythag(g, 1.0);
            g = dg[m] - dg[l] + e[l] / (g + if g >= 0.0 { r } else { -r });
            let (mut s, mut c, mut p) = (1.0f64, 1.0f64, 0.0f64);
            let mut i = m;
            let mut deflated = false;
            while i > l {
                i -= 1;
                let f = s * e[i];
                let b = c * e[i];
                r = pythag(f, g);
                e[i + 1] = r;
                if r == 0.0 {
                    // underflow: T splits here; the sweep stops, the next pass resumes it
                    dg[i + 1] -= p;
                    e[m] = 0.0;
                    deflated = true;
                    break;
                }
                s = f / r;
                c = g / r;
                g = dg[i + 1] - p;
                r = (dg[i] - g) * s + 2.0 * c * b;
                p = s * r;
                dg[i + 1] = g + p;
                g = c * r - b;
                ri.push(i as u8);
                rcs.push(c);
                rcs.push(s);
            }
            if deflated {
                continue;
            }
            dg[l] -= p;
            e[l] = g;
            e[m] = 0.0;
        }
    }
    true
}

/// x <- H_k x for k = 0, 1, ... (x <- Qh^T x), on (re, im) apart.
#[inline(always)]
pub(crate) fn reflect_t(eig: &Eig, re: &mut [f64], im: &mut [f64]) {
    let d = eig.d;
    for k in 0..d.saturating_sub(2) {
        reflect(eig, k, re, im);
    }
}

/// x <- H_k x for k = D-3, ..., 0 (x <- Qh x).
#[inline(always)]
pub(crate) fn reflect_n(eig: &Eig, re: &mut [f64], im: &mut [f64]) {
    let d = eig.d;
    for k in (0..d.saturating_sub(2)).rev() {
        reflect(eig, k, re, im);
    }
}

#[inline(always)]
fn reflect(eig: &Eig, k: usize, re: &mut [f64], im: &mut [f64]) {
    let t = eig.tau[k];
    if t == 0.0 {
        return;
    }
    let (d, m) = (eig.d, k + 1);
    let v = &eig.a[k * d + m..k * d + d];
    let (sr, si) = (t * dot(v, &re[m..d]), t * dot(v, &im[m..d]));
    axpy(-sr, v, &mut re[m..d]);
    axpy(-si, v, &mut im[m..d]);
}

/// x <- Z^T x (G_1^T first), on (re, im).
#[inline(always)]
pub(crate) fn rotate_t(eig: &Eig, re: &mut [f64], im: &mut [f64]) {
    for (q, &i) in eig.rot_i.iter().enumerate() {
        let (c, s, i) = (eig.rot_cs[2 * q], eig.rot_cs[2 * q + 1], i as usize);
        let (a, b) = (re[i], re[i + 1]);
        re[i] = c * a - s * b;
        re[i + 1] = s * a + c * b;
        let (a, b) = (im[i], im[i + 1]);
        im[i] = c * a - s * b;
        im[i + 1] = s * a + c * b;
    }
}

/// x <- Z x (G_M first), on (re, im).
#[inline(always)]
pub(crate) fn rotate_n(eig: &Eig, re: &mut [f64], im: &mut [f64]) {
    for (q, &i) in eig.rot_i.iter().enumerate().rev() {
        let (c, s, i) = (eig.rot_cs[2 * q], eig.rot_cs[2 * q + 1], i as usize);
        let (a, b) = (re[i], re[i + 1]);
        re[i] = c * a + s * b;
        re[i + 1] = c * b - s * a;
        let (a, b) = (im[i], im[i + 1]);
        im[i] = c * a + s * b;
        im[i + 1] = c * b - s * a;
    }
}

/// R^T into `rt` (D x D, row j = eigenvector j, for `lam[j]`), after `tridiagonalize` and
/// `ql`: Qh by backward accumulation (rows), transposed, then QL's rotations on its rows.
#[inline(always)]
pub(crate) fn vectors(eig: &mut Eig, rt: &mut [f64]) {
    let d = eig.d;
    // Qh = H_0 H_1 ... H_{D-3}: Q = I, then Q <- H_k Q for k = D-3, ..., 0; H_k Q only
    // changes the block [k+1.., k+1..] (Q is the identity outside it so far).
    let q = rt;
    q.fill(0.0);
    for i in 0..d {
        q[i * d + i] = 1.0;
    }
    for k in (0..d.saturating_sub(2)).rev() {
        let t = eig.tau[k];
        if t == 0.0 {
            continue;
        }
        let m = k + 1;
        let v = &eig.a[k * d + m..k * d + d];
        let w = &mut eig.work[..d - m];
        w.fill(0.0);
        for (i, &vi) in v.iter().enumerate() {
            axpy(vi, &q[(m + i) * d + m..(m + i) * d + d], w);
        }
        for (i, &vi) in v.iter().enumerate() {
            axpy(-t * vi, w, &mut q[(m + i) * d + m..(m + i) * d + d]);
        }
    }
    // Qh^T, in place
    for i in 0..d {
        for j in i + 1..d {
            q.swap(i * d + j, j * d + i);
        }
    }
    // rows i, i+1 <- (c r_i - s r_{i+1}, s r_i + c r_{i+1}): R^T = Z^T Qh^T
    for (n, &i) in eig.rot_i.iter().enumerate() {
        let (c, s, i) = (eig.rot_cs[2 * n], eig.rot_cs[2 * n + 1], i as usize);
        let (top, bottom) = q.split_at_mut((i + 1) * d);
        let (ri, rj) = (&mut top[i * d..], &mut bottom[..d]);
        for (a, b) in ri.iter_mut().zip(rj.iter_mut()) {
            let (x, y) = (*a, *b);
            *a = c * x - s * y;
            *b = s * x + c * y;
        }
    }
}

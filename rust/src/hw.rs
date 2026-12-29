//! noise="hardware"'s forward (record) pass: split's cells, the per-cell renormalisation, the
//! jump clock, the quantum jumps and the loss measurements, a row at a time in one call.
//!
//! The model is `_hardware.Trajectories` with `_split.integrate_cells` and `_split._rescale`
//! (their docstrings), in the same order per row and boundary:
//!
//! * a cell: split's steps as a run of one cell (its first phase before them and its last
//!   after), the same kernels and the same diagonals as `_rs.forward` on that cell alone, so a
//!   cell's bits are those of the per-cell path. With `rates`, a row whose clock c0 at the
//!   cell's start is within `reach` of its threshold keeps the state it starts from (standard
//!   layout) and that state's cumulative rates;
//! * with `norms`, the row rescaled to its norm (rows of norm 0 left alone) and its decay
//!   max(2 ln(norm / now), 0), all in float64. With `rates`, a kept row whose start has
//!   something in r and whose threshold - c0 < decay / 2 jumps at the cell's start: the kept
//!   state back, the jump on it (kinds EARLY_*, recorded at the cell's own boundary), the clock
//!   to 0 and the next threshold, and the cell again from there (kept again, by the same rule).
//!   Then the clock is c0 + decay;
//! * at boundary k > 0, with `rates`, a jump when clock >= threshold: the marginals (float64),
//!   the cumulative (Gamma_1 n, 2 Gamma_2 n), the choice as torch's searchsorted(right=True)
//!   clamped to 2N - 1, the jump and the renormalisation to 1, the clock to 0 and the drawn
//!   next threshold. With nothing in r (total not > 0) the jump is deferred: no draw, the
//!   clock kept, `deferred` set;
//! * then each atom whose loss cell is k - 1, in increasing order: read r when its uniform is
//!   below the marginal, put in g, renormalised to 1.
//!
//! The draws stay in Python: each row brings `kp` (channel uniform, next threshold) pairs, the
//! next ones of its own stream, in order. A row that is due a jump with none left stops: at a
//! boundary, `at` = k with nothing of the boundary's events applied; at a cell's start, `at` =
//! the cell with its start state back and `begun` = 1 (the boundary's events done). The caller
//! draws more and calls again, and the row resumes there. Rows are independent, so each runs to
//! its end or to its stop on its own. Every number a row gets depends only on that row's
//! inputs, so results don't depend on the thread count.

use super::arr::{check, ro, rw};
use super::{C, Diag, Kern, P, PAR_D, Plan, Sizes, St, diag_all, from_aosoa, kern, layer_fwd};
use super::{make_plan, shape, to_aosoa};
use numpy::{PyReadonlyArrayDyn, PyReadwriteArrayDyn};
use pyo3::prelude::*;
use rayon::prelude::*;

const RELAXATION: i64 = 0;
const DEPHASING: i64 = 1;
const MEASURED_R: i64 = 2;
const MEASURED_G: i64 = 3;
const EARLY_RELAXATION: i64 = 4;
const EARLY_DEPHASING: i64 = 5;

/// What every row shares.
struct Ctx<'a> {
    kn: &'static Kern,
    plan: &'a Plan<'a>,
    n: usize,
    d: usize,
    norms: Option<&'a [f64]>,
    pairs: &'a [f64],
    kp: usize,
    loss: &'a [i64],
    measure: &'a [f64],
    rates: Option<(f64, f64)>,
    reach: f64,
}

/// One row's state and outputs.
struct Row<'a> {
    r: usize,
    x: &'a mut [C],
    clock: &'a mut f64,
    threshold: &'a mut f64,
    used: &'a mut i64,
    at: &'a mut i64,
    events: &'a mut [i64],
    count: &'a mut i64,
    deferred: &'a mut i64,
    begun: &'a mut i64,
}

/// Cell `cell` of row b on x (AoSoA) in place: `forward_row` on a plan of that cell alone.
unsafe fn cell_row(
    ctx: &Ctx,
    x: St,
    b: usize,
    cell: usize,
    par: bool,
    rot: &mut Vec<(f64, f64)>,
    bits: &mut Vec<[C; 2]>,
) {
    let plan = ctx.plan;
    let sh = shape(plan.n);
    let inter = plan.inter(b);
    let pc = plan.per_cell();
    let first = cell * pc;
    for j in first..first + pc {
        let (prev, phase) = if j == first {
            (None, plan.start)
        } else {
            (Some(j - 1), plan.post[(j - 1) % plan.stages()])
        };
        plan.bits(prev, Some(j), b, bits);
        plan.rot(j, b, rot);
        let dg = Diag {
            f: &bits[..],
            phase: Some(phase),
            inter,
        };
        layer_fwd(ctx.kn, x, &sh, &rot[..], &dg, par);
    }
    plan.bits(Some(first + pc - 1), None, b, bits);
    let dg = Diag {
        f: &bits[..],
        phase: Some(plan.end),
        inter,
    };
    diag_all(ctx.kn, x, None, &dg, ctx.d, par);
}

/// Σ re² + im² over a row (either layout: a sum over all its numbers' squares, in order).
fn squares(x: &[C]) -> f64 {
    let mut s = 0.0;
    for a in x {
        s += a.re * a.re + a.im * a.im;
    }
    s
}

/// `_split._rescale` on one row: scaled to `norm` (left alone at norm 0), returning the decay.
fn rescale(x: &mut [C], norm: f64) -> f64 {
    let now = squares(x).sqrt();
    let scale = if now > 0.0 { norm / now } else { 1.0 };
    for a in x.iter_mut() {
        a.re *= scale;
        a.im *= scale;
    }
    (2.0 * scale.ln()).max(0.0)
}

/// `_normalise` on one row: divided by its norm.
fn normalise(x: &mut [C]) {
    let norm = squares(x).sqrt();
    for a in x.iter_mut() {
        a.re /= norm;
        a.im /= norm;
    }
}

/// ⟨nᵢ⟩ of a row (standard layout) into `out` [N], over its own squared norm (atom i is bit
/// N - 1 - i). A row of norm 0 gives NaN, as torch's 0/0.
fn marginals(x: &[C], n: usize, out: &mut [f64]) {
    out.iter_mut().for_each(|v| *v = 0.0);
    let mut total = 0.0;
    for (a, z) in x.iter().enumerate() {
        let p = z.re * z.re + z.im * z.im;
        total += p;
        for (i, v) in out.iter_mut().enumerate() {
            if (a >> (n - 1 - i)) & 1 == 1 {
                *v += p;
            }
        }
    }
    out.iter_mut().for_each(|v| *v /= total);
}

/// An event on atom i of a row (standard layout), then the row to norm 1: relaxation and a
/// measured r move the r half to g, dephasing keeps the r half, a measured g the g half.
fn apply(x: &mut [C], n: usize, i: usize, kind: i64) {
    let stride = 1usize << (n - 1 - i);
    let zero = C { re: 0.0, im: 0.0 };
    for a in 0..x.len() {
        if a & stride != 0 {
            continue;
        }
        let r = a | stride;
        match kind {
            RELAXATION | MEASURED_R => {
                x[a] = x[r];
                x[r] = zero;
            }
            DEPHASING => x[a] = zero,
            _ => x[r] = zero,
        }
    }
    normalise(x);
}

fn push(row: &mut Row, k: usize, atom: usize, kind: i64) {
    let e = 3 * *row.count as usize;
    row.events[e] = k as i64;
    row.events[e + 1] = atom as i64;
    row.events[e + 2] = kind;
    *row.count += 1;
}

/// The cumulative rates (Gamma_1 n, 2 Gamma_2 n) of a row (standard layout) into `cum` [2N],
/// atom by atom; returns their total.
fn cumulative(
    ctx: &Ctx,
    x: &[C],
    (relax, dephase): (f64, f64),
    marg: &mut [f64],
    cum: &mut [f64],
) -> f64 {
    let n = ctx.n;
    marginals(x, n, marg);
    let mut acc = 0.0;
    for c in 0..2 * n {
        acc += if c < n { relax } else { dephase } * marg[c % n];
        cum[c] = acc;
    }
    cum[2 * n - 1]
}

/// A jump on a row (standard layout) from its next pair, with `cum` its cumulative rates:
/// the choice, the jump and the renormalisation, the event (recorded at boundary k as
/// `kinds`' relaxation or dephasing), the clock to 0 and the next threshold.
fn take(ctx: &Ctx, row: &mut Row, k: usize, cum: &[f64], kinds: (i64, i64)) {
    let n = ctx.n;
    let total = cum[2 * n - 1];
    let used = *row.used as usize;
    let pair = &ctx.pairs[2 * (row.r * ctx.kp + used)..];
    *row.used += 1;
    let target = pair[0] * total;
    let choice = cum.iter().filter(|&&c| c <= target).count().min(2 * n - 1);
    let relax = choice < n;
    apply(
        row.x,
        n,
        choice % n,
        if relax { RELAXATION } else { DEPHASING },
    );
    push(row, k, choice % n, if relax { kinds.0 } else { kinds.1 });
    *row.clock = 0.0;
    *row.threshold = pair[1];
}

/// Boundary k's events on a row (standard layout); false when a jump is due with no pair left
/// (nothing applied).
fn events(ctx: &Ctx, row: &mut Row, k: usize, marg: &mut [f64], cum: &mut [f64]) -> bool {
    let (n, r) = (ctx.n, row.r);
    if let (Some(rates), Some(_)) = (ctx.rates, ctx.norms)
        && *row.clock >= *row.threshold
    {
        if cumulative(ctx, row.x, rates, marg, cum) > 0.0 {
            if *row.used as usize == ctx.kp {
                return false;
            }
            take(ctx, row, k, cum, (RELAXATION, DEPHASING));
        } else {
            *row.deferred = 1;
        }
    }
    for i in 0..n {
        if ctx.loss[r * n + i] == k as i64 - 1 {
            marginals(row.x, n, marg);
            let kind = if ctx.measure[r * n + i] < marg[i] {
                MEASURED_R
            } else {
                MEASURED_G
            };
            apply(row.x, n, i, kind);
            push(row, k, i, kind);
        }
    }
    true
}

/// Whether boundary k has events to look at on this row (a jump due, or a loss cell k - 1).
fn eventful(ctx: &Ctx, row: &Row, k: usize) -> bool {
    let due = ctx.rates.is_some() && ctx.norms.is_some() && *row.clock >= *row.threshold;
    due || (0..ctx.n).any(|i| ctx.loss[row.r * ctx.n + i] == k as i64 - 1)
}

/// A row from boundary `at` (with `begun`, from cell `at`) to its end (`at` = t + 1) or to a
/// stop (the module docstring).
unsafe fn run_row(ctx: &Ctx, row: &mut Row, par: bool) {
    let t = ctx.plan.t;
    let mut k = *row.at as usize;
    let mut begun = *row.begun != 0;
    *row.begun = 0;
    let (mut rot, mut bits) = (Vec::with_capacity(ctx.n), Vec::with_capacity(ctx.n));
    let (mut marg, mut cum) = (vec![0.0; ctx.n], vec![0.0; 2 * ctx.n]);
    let rates = match (ctx.rates, ctx.norms) {
        (Some(rates), Some(_)) => Some(rates),
        _ => None,
    };
    let mut saved: Vec<C> = Vec::new();
    let mut aos = false;
    'cells: while k <= t {
        if k > 0 && !begun && eventful(ctx, row, k) {
            if aos {
                from_aosoa(row.x.as_mut_ptr() as *mut f64, ctx.d);
                aos = false;
            }
            if !events(ctx, row, k, &mut marg, &mut cum) {
                break;
            }
        }
        begun = false;
        if k == t {
            k += 1;
            break;
        }
        let mut start = *row.clock;
        let mut decay = 0.0;
        loop {
            let mut able = false;
            let kept = rates.is_some() && *row.threshold - start < ctx.reach;
            if let (true, Some(rates)) = (kept, rates) {
                if aos {
                    from_aosoa(row.x.as_mut_ptr() as *mut f64, ctx.d);
                    aos = false;
                }
                saved.clear();
                saved.extend_from_slice(row.x);
                able = cumulative(ctx, row.x, rates, &mut marg, &mut cum) > 0.0;
            }
            if !aos {
                to_aosoa(row.x.as_mut_ptr() as *mut f64, ctx.d);
                aos = true;
            }
            let x = St(P(row.x.as_mut_ptr() as *mut f64));
            cell_row(ctx, x, row.r, k, par, &mut rot, &mut bits);
            if let Some(norms) = ctx.norms {
                decay = rescale(row.x, norms[row.r]);
            }
            if !(able && *row.threshold - start < 0.5 * decay) {
                break;
            }
            // the jump at the cell's start, on the state it started from
            row.x.copy_from_slice(&saved);
            aos = false;
            if *row.used as usize == ctx.kp {
                *row.begun = 1;
                break 'cells;
            }
            take(ctx, row, k, &cum, (EARLY_RELAXATION, EARLY_DEPHASING));
            start = 0.0;
        }
        if rates.is_some() {
            *row.clock = start + decay;
        }
        k += 1;
    }
    if aos {
        from_aosoa(row.x.as_mut_ptr() as *mut f64, ctx.d);
    }
    *row.at = k as i64;
}

/// noise="hardware"'s cells on x [B, D] (complex128) in place, from each row's boundary `at`
/// (0 at the start) to its end (t + 1) or to a stop for more pairs (the module docstring).
/// The plan's arguments are `forward`'s. norms [B] float64 or None (no damping: no
/// renormalisation and no clock); clock, threshold [B] float64; pairs [B, kp, 2] float64 (the
/// channel uniform, the next threshold); loss [B, N] int64 (the cell at whose end the atom is
/// lost, or -1); measure [B, N] float64 (the loss measurements' uniforms); rates (Gamma_1, the
/// L2'L2 rate) or None (no jumps); reach, the most threshold - clock at a cell's start for
/// which the row keeps its start state. In and out: at [B], begun [B] (the resume point).
/// Out: used [B] (pairs taken), events [B, kp + N, 3] int64 (boundary, atom, kind) and counts
/// [B], deferred [B] (1: a due jump waited).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (x, n, w, b, t, weight, post, start_phase, end_phase, n_sub, u, thetas, j, j_rows, gamma, norms, clock, threshold, pairs, kp, loss, measure, rates, reach, used, at, begun, events, counts, deferred))]
pub(crate) fn hw_forward(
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
    norms: Option<PyReadonlyArrayDyn<'_, f64>>,
    mut clock: PyReadwriteArrayDyn<'_, f64>,
    mut threshold: PyReadwriteArrayDyn<'_, f64>,
    pairs: PyReadonlyArrayDyn<'_, f64>,
    kp: usize,
    loss: PyReadonlyArrayDyn<'_, i64>,
    measure: PyReadonlyArrayDyn<'_, f64>,
    rates: Option<(f64, f64)>,
    reach: f64,
    mut used: PyReadwriteArrayDyn<'_, i64>,
    mut at: PyReadwriteArrayDyn<'_, i64>,
    mut begun: PyReadwriteArrayDyn<'_, i64>,
    mut events: PyReadwriteArrayDyn<'_, i64>,
    mut counts: PyReadwriteArrayDyn<'_, i64>,
    mut deferred: PyReadwriteArrayDyn<'_, i64>,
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
    let ns = match &norms {
        Some(v) => Some(ro(v, "norms", b)?),
        None => None,
    };
    check(kp <= 1 << 20, "kp must be at most 2^20")?;
    let ps = ro(&pairs, "pairs", b * kp * 2)?;
    let ls = ro(&loss, "loss", b * n)?;
    let ms = ro(&measure, "measure", b * n)?;
    check(
        ls.iter().all(|c| (-1..t as i64).contains(c)),
        "a loss cell must be -1 or in [0, t)",
    )?;
    check(
        rates.is_none_or(|(a, c)| a.is_finite() && c.is_finite() && a >= 0.0 && c >= 0.0),
        "rates must be finite and >= 0",
    )?;
    let cs = rw(&mut clock, "clock", b)?;
    let ts = rw(&mut threshold, "threshold", b)?;
    let uss = rw(&mut used, "used", b)?;
    let ats = rw(&mut at, "at", b)?;
    check(
        ats.iter().all(|k| (0..=t as i64 + 1).contains(k)),
        "at must be in [0, t + 1]",
    )?;
    check(!reach.is_nan(), "reach must be a number")?;
    let bgs = rw(&mut begun, "begun", b)?;
    check(
        bgs.iter()
            .zip(ats.iter())
            .all(|(g, k)| *g == 0 || (*g == 1 && *k < t as i64)),
        "begun must be 0, or 1 at a cell",
    )?;
    let es = rw(&mut events, "events", b * (kp + n) * 3)?;
    let cns = rw(&mut counts, "counts", b)?;
    let dfs = rw(&mut deferred, "deferred", b)?;
    let xs = rw(&mut x, "x", b * d)?;
    uss.fill(0);
    cns.fill(0);
    dfs.fill(0);
    let ctx = Ctx {
        kn: kern(),
        plan: &plan,
        n,
        d,
        norms: ns,
        pairs: ps,
        kp,
        loss: ls,
        measure: ms,
        rates,
        reach,
    };
    let mut jobs: Vec<Row> = xs
        .chunks_exact_mut(d)
        .zip(cs.iter_mut())
        .zip(ts.iter_mut())
        .zip(uss.iter_mut())
        .zip(ats.iter_mut())
        .zip(es.chunks_exact_mut((kp + n) * 3))
        .zip(cns.iter_mut())
        .zip(dfs.iter_mut())
        .zip(bgs.iter_mut())
        .enumerate()
        .map(
            |(r, ((((((((x, clock), threshold), used), at), events), count), deferred), begun))| {
                Row {
                    r,
                    x,
                    clock,
                    threshold,
                    used,
                    at,
                    events,
                    count,
                    deferred,
                    begun,
                }
            },
        )
        .collect();
    py.allow_threads(|| {
        crate::pooled(|| {
            if d >= PAR_D || b == 1 {
                for row in jobs.iter_mut() {
                    unsafe { run_row(&ctx, row, d >= PAR_D) };
                }
            } else {
                jobs.par_iter_mut()
                    .for_each(|row| unsafe { run_row(&ctx, row, false) });
            }
        })
    });
    Ok(())
}

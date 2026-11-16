# Conventions

Every cosmiq object means the same physics, written once on this page. The machine-readable
form is `cosmiq.conventions.CONVENTIONS`, and documents and results record its `version`, so a
reader always knows what the signs and bits mean. Changing any meaning below bumps that
version, and is a breaking change. A new field that adds a meaning and changes none, such as
the state order, keeps it.

This is conventions version **1**.

## The Hamiltonian

A program describes this Hamiltonian, written as **$H/\hbar$ in rad/µs**:

$$
\begin{aligned}
\frac{H(t)}{\hbar} ={}& \sum_i \frac{\Omega(t)}{2}\left(e^{i\varphi(t)}|r_i\rangle\langle g_i| + e^{-i\varphi(t)}|g_i\rangle\langle r_i|\right) \\
&- \sum_i \big(\Delta(t) + c_i\,\delta(t)\big)\,n_i \\
&+ \sum_{i<j} \frac{C_6}{|\mathbf r_i - \mathbf r_j|^6}\,n_i n_j
\end{aligned}
$$

Here $n_i = |r_i\rangle\langle r_i|$ counts a Rydberg excitation on atom $i$.

| Symbol     | Meaning                              | cosmiq channel            | Waveform class (R16) | Sign               |
| ---------- | ------------------------------------ | ------------------------- | -------------------- | ------------------ |
| $\Omega$   | Rabi frequency                       | `amplitude`               | piecewise-linear     | $\Omega \ge 0$     |
| $\Delta$   | global detuning                      | `detuning`                | piecewise-linear     | either             |
| $\varphi$  | laser phase                          | `phase`                   | piecewise-constant   | either             |
| $\delta$   | local detuning                       | `local_detuning`          | piecewise-linear     | $\delta \le 0$     |
| $c_i$      | weight of atom $i$ in the $\delta$ term | `LocalDetuning.weights`   | fixed numbers        | $c_i \in [0, 1]$   |
| $C_6$      | van der Waals coefficient            | the device's `species.c6` | a constant           | $C_6 > 0$          |

- `cq.constant` and `cq.sampled` are piecewise-linear, so they count as PWL for $\Omega$, $\Delta$ and $\delta$. A
  phase may be one value (`phase=0.5`), a `cq.pwc`, or a `cq.constant`, which is constant
  and so is stored as one PWC segment.
- **$C_6$ lives in the device spec,** never in a global constant. `cosmiq-ref-1` uses $^{87}\mathrm{Rb}$ in
  70S, with $C_6 = 5420158.53\,\mathrm{rad \cdot \mu m^6/\mu s}$. Its recorded source is "Pulser's table, n = 70,
  computed with ARC"; Pulser's Rydberg level 70 has exactly this value, so `to_pulser` gives
  Pulser a device at that level, and refuses a device with any other $C_6$ (Pulser takes $C_6$ only
  from its level).
- The signs ($\Omega \ge 0$, $\delta \le 0$) and the range of $c_i$ are device rules (R7, R18). They're checked
  when a program is targeted at a device, not when it's built.

## The phase sign

**$+\varphi$ sits on $|r\rangle\langle g|$** (decision D9): the drive term is $(\Omega/2)\left(e^{i\varphi}|r\rangle\langle g| + \mathrm{h.c.}\right)$.

## The local-detuning sign

The local term enters as **$-(\Delta + c_i \delta)\, n_i$, with $\delta \le 0$**. A site with $c_i = 1$ is shifted by the
full $\delta$; a site with $c_i = 0$ isn't shifted.

- **Pulser** uses exactly this term: its per-qubit detuning is the global one plus $w_i \delta_\mathrm{DMM}$,
  entering as $-\delta n$, with $\delta_\mathrm{DMM} \le 0$. It maps directly.
- **Braket** writes $H_\mathrm{shift} = -\Delta_\mathrm{local}(t) \sum_k h_k n_k$ with $\Delta_\mathrm{local} \ge 0$: the same operator with the
  opposite allowed sign. So the Braket export rewrites it exactly:
  - $\Delta' = \Delta + \delta$ (the global detuning);
  - $h' = 1 - c$ (the pattern);
  - $\Delta_\mathrm{local}' = -\delta \ge 0$.

  The check:

  $$
  -(\Delta + \delta)\, n - (1 - c)(-\delta)\, n = -(\Delta + c\,\delta)\, n.
  $$

  The exporter re-checks $\Delta'$ against the
  global range and slew rate. `local_detuning="direct"` keeps the sign as is, for simulators
  that accept either.

**How the signs are tested.** Two tests, since neither is enough alone:

- **The pair resonance** pins the signs of $\Delta$ and $\delta$. Two atoms 8 µm apart interact with
  $V = C_6/r^6 \approx 20.7\,\mathrm{rad/\mu s}$. Under $-(\Delta + c_i \delta)\, n_i$, with $c = 1$ on both, $|rr\rangle$ has the energy
  $V - 2(\Delta + \delta)$, so it's resonant with $|gg\rangle$ at $\Delta + \delta = +V/2$. A weak drive ($\Omega = 4\,\mathrm{rad/\mu s}$) takes
  the pair to $|rr\rangle$ there ($P_{rr} \approx 0.995$), and not at $-V/2$ ($P_{rr} < 0.001$). $C_6 > 0$ is physics,
  not a convention, so a flipped $\Delta$ or $\delta$ shows up.
- **A Ramsey sequence** checks $\varphi$'s sign against $\delta$'s: one atom with $c = 1$ and one with $c = 0$,
  far apart; a global $\pi/2$ pulse at $\varphi = 0$, free evolution under $\delta$ for a time $T$, then a $\pi/2$
  pulse at phase $\varphi$. The Rydberg probability depends on $\cos(c\,\delta T - \varphi)$. A flipped $\varphi$ or a
  flipped $\delta$ shows up, but $\cos$ is even, so the test can't tell which one it was. Flipping $\varphi$, $\Delta$
  and $\delta$ together changes no population when $V \approx 0$, so on its own this test can't catch that.
  With $\delta$'s sign fixed by the pair resonance, it fixes $\varphi$'s.

Both run through a numpy reference and through the Braket export, evaluated under Braket's
convention, in both local-detuning modes. CI's upstream job also runs them on Braket's local
simulator. The Pulser export is checked against Pulser's definition of the local term.

## Units

cosmiq computes in one system. Plain numbers always mean these units:

| Quantity          | Unit       | Multipliers in `cosmiq.units` |
| ----------------- | ---------- | ----------------------------- |
| time              | µs         | `us`, `ns`, `ms`, `s`         |
| distance          | µm         | `um`, `nm`, `m`               |
| angular frequency | rad/µs     | `rad_per_us`, `MHz`, `kHz`    |
| phase             | rad        |                               |
| slew rate         | $\mathrm{rad/\mu s^2}$ |                               |
| $C_6$             | $\mathrm{rad \cdot \mu m^6/\mu s}$ |                               |

**MHz is an input and display unit only.** `1 * MHz` is $2\pi\,\mathrm{rad/\mu s}$, so `2.4 * MHz` is
$15.079644\ldots\,\mathrm{rad/\mu s}$. Nothing is stored in MHz. Messages show both, with
`cosmiq.units.format_frequency`: `"15.080 rad/µs (2π·2.400 MHz)"`.

**A limit isn't always a playable value.** On `cosmiq-ref-1` the $\Omega$ maximum is exactly
$2\pi \cdot 2.4\,\mathrm{MHz} = 15.079644\ldots\,\mathrm{rad/\mu s}$, which isn't on the device's 0.001 rad/µs grid. So `2.4 * MHz`
rounds up to 15.080, above the limit, and always fails R6, marked "caused by discretisation".
The largest $\Omega$ you can play there is 15.079, which R6's fix names exactly. `cq.bounded(...,
high="device")` moves the limit onto the grid for you (its `high` becomes 15.079), so a
bounded value never rounds past it.

Schedule values are float64 tensors, shaped [B, K] per channel, with a batch axis $B \ge 1$
always present.

## Positions

- **Positions are absolute,** in µm, measured from the beam axis at (0, 0). The field of view
  is the window $|x| \le$ `half_width`, $|y| \le$ `half_height` of the device's geometry.
- The `Register` constructors (`chain`, `square`, `rectangular`, `triangular`) centre the array
  on the origin by default: the middle of its bounding box sits on the beam axis, exactly.
  Pass `center=False` to put atom 0 at the origin instead. `Register(...)` and
  `Register.from_coordinates(...)` keep the positions you give.
- Positions are 2D (rule RD). Exporters translate positions when an upstream format needs it.
- Targeting rounds the positions onto the device's position grid, and the register rules
  (atom count, field of view, spacing) are checked on the rounded positions.

## Atom order and bits

- **Atom order** is the register's order, atom 0 first, in every array and result.
- **Measured labels** are uint8 (decisions D10, D11):

  | Label | Meaning                     |
  | ----- | --------------------------- |
  | 0     | ground                      |
  | 1     | Rydberg                     |
  | 2     | lost (the atom wasn't seen) |

- **State order** (`CONVENTIONS.state_order`, decision D32): a state vector or a probability
  vector over $N$ atoms has $2^N$ entries, and entry $b$ is the basis state with
  $b = \sum_i s_i \cdot 2^{N-1-i}$, where $s_i = 0$ for $g$ and $1$ for $r$. Atom 0 is the most significant bit,
  so the entries read like their bitstrings, atom 0 first: for two atoms the order is gg,
  gr, rg, rr. Pulser's state vectors use the basis order [r, g], so its index for the same
  state is $2^N - 1 - b$.
- **The emulator uses this order** for its states (`EmulationResult.state`), its
  `probabilities()`, the bits a `diagonal(fn)` weight function gets, and its bitstrings
  (`projector("0110")`, atom 0 first). [The emulator](emulator.md) has the details.

## Time

- Breakpoint times are fixed Python floats, in µs. They start at 0 and increase strictly
  (rule RT). PWL waveforms have a value at each breakpoint and are linear in between; PWC
  waveforms have $K + 1$ segment edges and a value on each $[t_k, t_{k+1})$.
- **All channels end together** (R15). `cq.pad_to(waveform, t)` is the explicit way to make a
  shorter channel reach $t$. Ends that differ only by float noise (at most 1e-9 µs, as in
  $39 \times 0.1 = 3.9000000000000004$) are treated as equal and stored as one value.
- **Sampling** (`Schedule.sample(dt)`) uses the midpoint rule: cell $j$ covers $[j \cdot dt, (j+1) \cdot dt)$
  and is represented by its midpoint. PWL channels are interpolated there, which is their
  exact average over the cell, since every breakpoint lies on the grid: the duration and
  every breakpoint must be whole numbers of dt, and `sample` names a breakpoint that isn't.
  PWC channels take the value of the segment that holds the midpoint. Without a dt, a
  targeted schedule is sampled on its device's clock period (4 ns on `cosmiq-ref-1`).
- **The cell staircase is part of the model.** The emulator holds every channel at its cell's
  midpoint value for the whole cell, as the device plays it in our model: on `cosmiq-ref-1`, a
  4 ns staircase. Its substeps control only the integration error inside a cell, so they don't
  make a ramp continuous again. Against a continuous ramp the staircase is a second-order
  difference, about 1e-5 in densities on a typical 4 ns sweep. An untargeted schedule can use
  finer cells (`dt=`), down to whatever divides its breakpoints.

r"""`cosmiq.library.reservoir` (Stage 8.3, docs/library.md): a windowed reservoir with a ridge
readout, after Fujii & Nakajima 2017 and Bravo et al. 2022, and the NARMA2 task (Atiya & Parlos
2000).

A sample is a window of the last `window` inputs. Each input sets the global detuning for one
segment of `segment` µs, under a constant :math:`\Omega`, so a window is one program of window
:math:`\times` segment µs (the device's 5 µs at most). Its features are the exact
:math:`\langle n_i \rangle` and :math:`\langle n_i n_j \rangle` (:math:`i < j`) at the end, or
their estimates from shots. A ridge regression reads them out. No quantum benefit is claimed:
exit L6 reports polynomial baselines beside it."""

import itertools
import math
from typing import Any, cast

import numpy as np
import torch

from cosmiq._drives import GlobalDrive
from cosmiq._program import AnalogProgram, program
from cosmiq._register import Register
from cosmiq._waveforms import pwl
from cosmiq.devices import DeviceSpec
from cosmiq.emulator import Emulator, correlation, density
from cosmiq.library._graphs import _spec
from cosmiq.results import Shots

__all__ = ["Reservoir", "Ridge", "narma2", "nmse", "poly_features", "windows"]

F64 = torch.float64


class Reservoir:
    r"""The reservoir on `register`, targeted at `device`.

    - `window`: inputs per sample; `segment`: µs per input, on the device's clock.
    - `omega`: the constant :math:`\Omega`, rad/µs (:math:`2\pi \cdot 1.5\,\mathrm{MHz}` by
      default), ramped up and down over `ramp` µs at the window's ends. It's the program's one
      parameter ("params.omega").
    - `detuning`: the (low, high) :math:`\Delta`, rad/µs, that the ends of `input_range` map
      onto, linearly (:math:`\pm 2\pi \cdot 0.5\,\mathrm{MHz}` by default: a wider range wraps
      the phase, exit L6's first draw). Between segments :math:`\Delta` moves linearly over
      `ramp` µs.

    Noise off, on the full-space emulator."""

    def __init__(
        self,
        register: Register,
        device: str | DeviceSpec = "cosmiq-ref-1",
        *,
        window: int,
        segment: float,
        omega: float = 2 * math.pi * 1.5,
        detuning: tuple[float, float] = (-2 * math.pi * 0.5, 2 * math.pi * 0.5),
        input_range: tuple[float, float] = (0.0, 1.0),
        ramp: float = 0.1,
    ) -> None:
        if isinstance(window, bool) or not isinstance(window, int) or window < 1:
            raise ValueError(f"window must be an int >= 1, got {window!r}")
        for name, value in (("segment", segment), ("ramp", ramp)):
            if isinstance(value, bool) or not isinstance(value, int | float) or not value > 0:
                raise ValueError(f"{name} must be a positive number of µs, got {value!r}")
        if not segment > 2 * ramp:
            raise ValueError(f"segment ({segment} µs) must be longer than two ramps ({ramp} µs)")
        low, high = (float(v) for v in input_range)
        if not high > low:
            raise ValueError(f"input_range must be (low, high) with high > low, got {input_range}")
        self.window = window
        self.segment = float(segment)
        self.ramp = float(ramp)
        self.detuning = (float(detuning[0]), float(detuning[1]))
        self.input_range = (low, high)
        self.emulator = Emulator(gradient="none")  # the CPU, noise off, no gradients
        self.program: AnalogProgram = program(register, self._drive, {"omega": float(omega)})
        self.program.to_target(_spec(device))  # program(x) for x of shape [B, window]

    @property
    def duration(self) -> float:
        """A window's length, µs."""
        return self.window * self.segment

    def windows(self, inputs: object) -> torch.Tensor:
        """`inputs` as [B, window] float64: a [T] series gives its T - window + 1 sliding
        windows (row t ends at input t + window - 1); a [B, window] array is taken as is."""
        x = torch.as_tensor(np.asarray(inputs, dtype=np.float64))
        if x.ndim == 1:
            return windows(x, self.window)
        if x.ndim != 2 or x.shape[1] != self.window:
            raise ValueError(f"inputs must be a series or [B, {self.window}], got {tuple(x.shape)}")
        return x

    def features(
        self, inputs: object, *, shots: int | None = None, seed: int | None = None
    ) -> torch.Tensor:
        r""":math:`[B, N + N(N-1)/2]` float64: :math:`\langle n_i \rangle` for each atom, then
        :math:`\langle n_i n_j \rangle` for :math:`i < j` (row by row), at the end of each window.
        Exact, or with `shots=` the means over that many shots per window (seeded by `seed`)."""
        schedule = self.program(self.windows(inputs))
        n = len(self.program.register)
        upper = torch.triu_indices(n, n, 1)
        if shots is None:
            result = self.emulator.run(schedule, observables=[density(), correlation()])
            rho = result.expectations["density"]
            pairs = result.expectations["correlation"][:, upper[0], upper[1]]
            return torch.cat([rho, pairs], dim=1).detach()
        result = self.emulator.run(schedule, shots=shots, seed=seed)
        rows = []
        for row in cast("tuple[Shots, ...]", result.shots):
            x = torch.as_tensor(row.labels == 1, dtype=F64)  # [S, N]
            pair = (x[:, upper[0]] * x[:, upper[1]]).mean(dim=0)
            rows.append(torch.cat([x.mean(dim=0), pair]))
        return torch.stack(rows)

    def _drive(self, p: Any, x: torch.Tensor) -> GlobalDrive:
        low, high = self.input_range
        d0, d1 = self.detuning
        delta = d0 + (d1 - d0) * (x - low) / (high - low)  # [B, window]
        s, ramp, total = self.segment, self.ramp, self.duration
        times, values = [0.0], [delta[:, 0]]
        for k in range(1, self.window):
            times += [k * s - ramp, k * s]
            values += [delta[:, k - 1], delta[:, k]]
        times.append(total)
        values.append(delta[:, -1])
        omega = p["omega"]
        return GlobalDrive(
            amplitude=pwl([0.0, ramp, total - ramp, total], [0.0, omega, omega, 0.0]),
            detuning=pwl(times, values),
        )


def windows(series: object, window: int) -> torch.Tensor:
    """The sliding windows of a [T] series, [T - window + 1, window] float64; row t is
    series[t : t + window]."""
    x = torch.as_tensor(np.asarray(series, dtype=np.float64))
    if x.ndim != 1 or x.shape[0] < window:
        raise ValueError(f"series must be 1-D with at least {window} values, got {tuple(x.shape)}")
    return x.unfold(0, window, 1).clone()


def poly_features(window: object, degree: int) -> torch.Tensor:
    """Every monomial of each window's values of total degree 1 to `degree`, [B, C] float64 (no
    constant: `Ridge` fits its own intercept), for `window` of shape [B, window]. The baselines
    of exit L6."""
    x = torch.as_tensor(np.asarray(window, dtype=np.float64))
    if x.ndim != 2:
        raise ValueError(f"windows must be [B, window], got {tuple(x.shape)}")
    if isinstance(degree, bool) or not isinstance(degree, int) or degree < 1:
        raise ValueError(f"degree must be an int >= 1, got {degree!r}")
    columns = [
        torch.prod(x[:, list(combo)], dim=1)
        for d in range(1, degree + 1)
        for combo in itertools.combinations_with_replacement(range(x.shape[1]), d)
    ]
    return torch.stack(columns, dim=1)


class Ridge:
    r"""Ridge regression in closed form, float64:
    :math:`\min \lVert Xw + b - y \rVert^2 + \alpha \lVert w \rVert^2`, the intercept :math:`b`
    unpenalised (fitted on centred data)."""

    def __init__(self, alpha: float = 1e-6) -> None:
        if isinstance(alpha, bool) or not isinstance(alpha, int | float) or alpha < 0:
            raise ValueError(f"alpha must be a number >= 0, got {alpha!r}")
        self.alpha = float(alpha)
        self.coef: torch.Tensor | None = None  # [F] or [F, T] after fit
        self.intercept: torch.Tensor | None = None

    def fit(self, features: object, targets: object) -> "Ridge":
        """Fits on [M, F] features and [M] or [M, T] targets; returns self."""
        x, y = _matrix(features), torch.as_tensor(np.asarray(targets, dtype=np.float64))
        if y.shape[0] != x.shape[0]:
            raise ValueError(f"{x.shape[0]} feature rows but {y.shape[0]} targets")
        x_mean, y_mean = x.mean(dim=0), y.mean(dim=0)
        xc, yc = x - x_mean, y - y_mean
        gram = xc.T @ xc + self.alpha * torch.eye(x.shape[1], dtype=F64)
        self.coef = torch.linalg.solve(gram, xc.T @ yc)
        self.intercept = y_mean - x_mean @ self.coef
        return self

    def predict(self, features: object) -> torch.Tensor:
        if self.coef is None or self.intercept is None:
            raise RuntimeError("this Ridge isn't fitted yet: call fit first")
        return _matrix(features) @ self.coef + self.intercept


def nmse(prediction: object, target: object) -> float:
    r"""The normalised mean squared error:
    :math:`\mathrm{mean}((\mathrm{prediction}-\mathrm{target})^2)/\mathrm{var}(\mathrm{target})`."""
    p = torch.as_tensor(np.asarray(prediction, dtype=np.float64))
    t = torch.as_tensor(np.asarray(target, dtype=np.float64))
    return float(((p - t) ** 2).mean() / t.var(correction=0))


def narma2(length: int, *, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    r"""NARMA2: inputs :math:`u(t)` uniform in :math:`[0, 0.5)` (numpy's default_rng(seed)), and
    :math:`y(t+1) = 0.4\, y(t) + 0.4\, y(t)\, y(t-1) + 0.6\, u(t)^3 + 0.1` from
    :math:`y(0) = y(1) = 0`. Both [length] float64."""
    if isinstance(length, bool) or not isinstance(length, int) or length < 2:
        raise ValueError(f"length must be an int >= 2, got {length!r}")
    u = np.random.default_rng(seed).uniform(0.0, 0.5, length)
    y = np.zeros(length)
    for t in range(1, length - 1):
        y[t + 1] = 0.4 * y[t] + 0.4 * y[t] * y[t - 1] + 0.6 * u[t] ** 3 + 0.1
    return torch.from_numpy(u), torch.from_numpy(y)


def _matrix(values: object) -> torch.Tensor:
    x = torch.as_tensor(np.asarray(values, dtype=np.float64))
    if x.ndim != 2:
        raise ValueError(f"features must be [M, F], got {tuple(x.shape)}")
    return x

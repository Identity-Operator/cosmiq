"""Shot sampling (WP8; plan §3, §4.10): a float64 cumulative sum and searchsorted, any N, and
the readout of each shot: empty sites, loss, the readout flips, and samples-only reading."""

import math

import numpy as np
import pytest
import torch

from cosmiq.emulator._sampling import Readout, sample
from cosmiq.results import GROUND, LOST, RYDBERG, Shots

F64 = torch.float64


def test_outcomes_follow_the_distribution() -> None:
    p = torch.tensor([0.5, 0.0, 0.2, 0.3], dtype=F64)  # gg, gr, rg, rr
    labels, pre, post = sample(p, 20_000, seed=1, present=None, readout=Readout())
    index = labels[:, 0].astype(int) * 2 + labels[:, 1]
    frequencies = np.bincount(index, minlength=4) / len(index)
    bound = 4 * np.sqrt(p.numpy() * (1 - p.numpy()) / len(index))
    assert np.all(np.abs(frequencies - p.numpy()) <= bound)
    assert frequencies[1] == 0.0  # a zero-probability state is never drawn
    assert np.min(pre) == 1
    assert np.array_equal(post, (labels == GROUND).astype(np.uint8))
    assert labels.dtype == pre.dtype == post.dtype == np.uint8
    again = sample(p, 20_000, seed=1, present=None, readout=Readout())
    assert np.array_equal(again[0], labels)
    other = sample(p, 20_000, seed=2, present=None, readout=Readout())
    assert not np.array_equal(other[0], labels)
    Shots(labels, pre=pre, post=post)  # a valid Shots


def test_an_unnormalised_vector_is_sampled_by_its_own_total() -> None:
    p = torch.tensor([0.0, 0.0, 0.0, 1.0 - 1e-12], dtype=F64)
    labels, _, _ = sample(p, 100, seed=3, present=None, readout=Readout())
    assert labels.tolist() == [[RYDBERG, RYDBERG]] * 100


def test_any_number_of_atoms() -> None:
    # 2^20 states, the mass on two of them: a float64 sum keeps both exactly.
    atoms = 20
    p = torch.zeros(2**atoms, dtype=F64)
    first, last = 0b1010_0000_0000_0000_0001, 2**atoms - 1
    p[first], p[last] = 0.25, 0.75
    labels, _, _ = sample(p, 4000, seed=4, present=None, readout=Readout())
    as_int = (labels.astype(np.int64) << np.arange(atoms - 1, -1, -1)).sum(1)
    assert set(as_int.tolist()) == {first, last}
    share = float(np.mean(as_int == first))
    assert share == pytest.approx(0.25, abs=4 * math.sqrt(0.25 * 0.75 / 4000))


def test_empty_sites_read_zero_with_empty_images() -> None:
    p = torch.tensor([0.0, 1.0], dtype=F64)  # the state says r, but there's no atom
    labels, pre, post = sample(p, 5, 1, torch.tensor([0.0], dtype=F64), Readout())
    assert labels.tolist() == pre.tolist() == post.tolist() == [[0]] * 5
    Shots(labels, pre=pre, post=post)


def test_lost_atoms_read_two_or_one_in_samples_only_mode() -> None:
    p = torch.tensor([1.0, 0.0], dtype=F64)
    labels, pre, post = sample(p, 5, 1, None, Readout(loss=1.0))
    assert labels.tolist() == [[LOST]] * 5
    assert pre.tolist() == [[1]] * 5
    assert post.tolist() == [[0]] * 5
    Shots(labels, pre=pre, post=post)
    hardware, pre, post = sample(p, 5, 1, None, Readout(loss=1.0, samples_only=True))
    assert hardware.tolist() == [[RYDBERG]] * 5  # dark in post, as a Rydberg atom (D35)
    assert post.tolist() == [[0]] * 5
    empty, pre, post = sample(p, 5, 1, torch.tensor([0.0], dtype=F64), Readout(samples_only=True))
    assert empty.tolist() == pre.tolist() == post.tolist() == [[0]] * 5


def test_the_readout_flips_each_way() -> None:
    ground, rydberg = torch.tensor([1.0, 0.0], dtype=F64), torch.tensor([0.0, 1.0], dtype=F64)
    labels, _, post = sample(ground, 4, 1, None, Readout(false_positive=1.0))
    assert labels.tolist() == [[RYDBERG]] * 4
    assert post.tolist() == [[0]] * 4
    labels, _, post = sample(rydberg, 4, 1, None, Readout(false_negative=1.0))
    assert labels.tolist() == [[GROUND]] * 4
    assert post.tolist() == [[1]] * 4
    eps = 0.2
    labels, _, _ = sample(ground, 10_000, 2, None, Readout(false_positive=eps))
    assert labels.mean() == pytest.approx(eps, abs=4 * math.sqrt(eps * (1 - eps) / 10_000))


def test_a_float32_vector_is_summed_in_float64() -> None:
    p = torch.tensor([0.1, 0.2, 0.3, 0.4], dtype=torch.float32)  # float32 in, float64 sums
    a, _, _ = sample(p, 50, 7, None, Readout())
    b, _, _ = sample(p.double(), 50, 7, None, Readout())
    assert np.array_equal(a, b)

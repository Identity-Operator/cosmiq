"""RemoteDevice, "cosmiq.remote" (Stage 4b, plan exit 9): the local device's circuits through a
session, analytic mode.

- **The same numbers:** values and gradients equal the local `EmulatorDevice`'s to 1e-10
  (double), through `local()` and through the fake `/v1` site, on gates alone, blocks alone,
  mixed tapes, several measurements, affine and non-affine drives, torch and autograd.
- **One request per step:** a training loop sends exactly one `POST /v1/jobs` per step, and
  nothing else (the site's log and the client's).
- **The cache:** the Jacobian comes with the forward pass and serves the backward pass; a
  forward pass that takes no gradient asks for none; a miss costs one job, and is logged.
- **Refusals:** shots, what the local device refuses, and what a job can't carry.
"""

import dataclasses
import json
import logging
from collections.abc import Callable, Iterator, Sequence
from typing import Any

import pytest

qml = pytest.importorskip("pennylane")
pytestmark = [
    pytest.mark.pennylane,
    pytest.mark.enable_socket,
    pytest.mark.allow_hosts(["127.0.0.1"]),
]

import numpy as np  # noqa: E402
import numpy.typing as npt  # noqa: E402
import torch  # noqa: E402
from pennylane import numpy as pnp  # noqa: E402
from pennylane.exceptions import DeviceError  # noqa: E402

import cosmiq as cq  # noqa: E402
from cosmiq import ConstraintError, FormatError  # noqa: E402
from cosmiq.devices import get  # noqa: E402
from cosmiq.formats import _canonical, _jobs  # noqa: E402
from cosmiq.pennylane import (  # noqa: E402
    EmulatorDevice,
    RemoteDevice,
    RydbergEvolution,
    _remote,
)
from cosmiq.remote import RemoteError, _http, local, session  # noqa: E402
from plugin.shared import NAMES, THETA, T, drive, phased, qnode  # noqa: E402
from remote._fake import KEY, FakeSite  # noqa: E402

F64 = torch.float64
TOL = 1e-10
PHASED = (*NAMES, "phi")
R2 = cq.Register.chain(2, 7.0)
R3 = cq.Register.chain(3, 6.5)


def nonaffine(p: Any) -> cq.GlobalDrive:
    """A sigmoid, a tanh and a product of parameters: no matrix maps them to the slots."""
    omega = 9.0 * torch.sigmoid(p["omega"])
    middle = omega * torch.tanh(p["d0"] / 5.0) ** 2
    return cq.GlobalDrive(
        cq.pwl(T, [0.0, omega, middle, 0.0]),
        cq.pwl([0.0, T[-1]], [p["d0"] * p["d1"] / 4.0, p["d1"]]),
    )


def n(wire: int) -> Any:
    return qml.Projector([1], wires=wire)


def block(theta: Any, register: cq.Register, fn: Any = drive, names: Any = NAMES) -> Any:
    wires = list(range(len(register)))
    return RydbergEvolution(theta, register=register, drive_fn=fn, names=names, wires=wires)


# --- the circuits -----------------------------------------------------------------------------


def gates(a: Any) -> list[Any]:
    return [
        qml.RX(a[0], 0),
        qml.RY(a[1], 1),
        qml.RZ(a[2], 0),
        qml.Hadamard(1),
        qml.PhaseShift(a[3], 1),
        qml.Rot(a[4], a[5], a[6], 0),
        qml.Identity(1),
        qml.GlobalPhase(a[7]),
    ]


def gates_measured() -> list[Any]:
    return [
        qml.expval(qml.PauliZ(0)),
        qml.var(qml.PauliX(1)),
        qml.probs(wires=[1, 0]),
        qml.expval(qml.PauliY(0) @ qml.PauliZ(1) + 0.3 * qml.PauliX(1)),
        qml.probs(op=qml.PauliX(0)),
    ]


def blocks(first: Any, second: Any) -> list[Any]:
    return [block(first, R2), block(second, R2, nonaffine)]


def blocks_measured() -> list[Any]:
    return [qml.expval(n(0)), qml.expval(n(0) @ n(1)), qml.probs(wires=[1])]


def mixed(a: Any, first: Any, second: Any) -> list[Any]:
    """Gates on every wire, a phased block, more gates, a second block, more gates."""
    return [
        qml.RX(a[0], 0),
        qml.Hadamard(1),
        qml.RY(a[1], 2),
        block(first, R3, phased, PHASED),
        qml.Rot(a[2], a[3], a[4], 1),
        qml.PhaseShift(a[5], 0),
        block(second, R3),
        qml.RZ(a[6], 2),
        qml.RX(a[7], 0),
    ]


def mixed_measured() -> list[Any]:
    return [
        qml.expval(n(0)),
        qml.expval(n(0) @ n(2)),
        qml.var(qml.PauliX(1)),
        qml.probs(wires=[1, 2]),
        qml.expval(qml.PauliY(0) @ qml.PauliZ(1) + 0.5 * qml.PauliX(2)),
    ]


def leaves_(theta: Any, a: Any) -> list[Any]:
    return [qml.Hadamard(0), block(theta, R2, nonaffine), qml.RX(a[0], 1)]


def leaves_measured() -> list[Any]:
    return [
        qml.expval(qml.Projector([1, 0], wires=[0, 1])),
        qml.expval(2.0 * qml.Identity(0)),
        qml.var(n(1)),
        qml.expval(qml.Identity([0, 1])),
    ]


Case = tuple[int, Callable[..., list[Any]], Callable[[], list[Any]], tuple[Sequence[float], ...]]
CASES: dict[str, Case] = {
    "gates only": (2, gates, gates_measured, ((0.4, -0.7, 1.1, 0.3, -0.2, 0.8, 0.5, -1.3),)),
    "blocks only": (2, blocks, blocks_measured, (THETA, (0.5, -3.0, 4.0))),
    "mixed": (
        3,
        mixed,
        mixed_measured,
        ((0.4, -0.7, 1.1, 0.3, -0.2, 0.8, 0.5, -1.3), (8.0, -3.0, 5.0, 0.5), (6.0, 2.0, -6.0)),
    ),
    "leaves": (2, leaves_, leaves_measured, ((0.3, -2.0, 3.0), (0.9,))),
}


# --- sessions ---------------------------------------------------------------------------------


@pytest.fixture
def site(monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeSite]:
    monkeypatch.setattr(_http, "_sleep", lambda seconds: None)
    monkeypatch.setenv("COSMIQ_INSECURE_HTTP_FOR_TESTS", "1")
    monkeypatch.delenv("COSMIQ_API_KEY", raising=False)
    monkeypatch.delenv("COSMIQ_URL", raising=False)
    with FakeSite() as fake:
        yield fake


def box(site: FakeSite) -> Any:
    return session("emu:cpu", max_minutes=5, api_key=KEY, url=site.url)


@pytest.fixture(params=["local", "site"])
def where(request: pytest.FixtureRequest) -> Iterator[Any]:
    """A session of each kind: local(), and one on the fake site."""
    if request.param == "local":
        yield local()
        return
    fake = request.getfixturevalue("site")
    with box(fake) as opened:
        yield opened


Run = tuple[npt.NDArray[np.float64], list[npt.NDArray[np.float64]]]


def weights_for(size: int) -> npt.NDArray[np.float64]:
    return np.random.default_rng(7).normal(size=size)


def torch_run(dev: Any, case: Case) -> Run:
    """The outputs, and ∂(w·outputs)/∂ each input, through torch."""
    _, ops, measured, inputs = case

    @qnode(dev, interface="torch", diff_method="device", device_vjp=True)
    def circuit(*xs: Any) -> Any:
        ops(*xs)  # made here, so queued
        return tuple(measured())

    leaves = [torch.tensor(x, dtype=F64, requires_grad=True) for x in inputs]
    flat = torch.cat([torch.as_tensor(o).reshape(-1) for o in circuit(*leaves)])
    weights = torch.tensor(weights_for(len(flat)), dtype=F64)
    (flat * weights).sum().backward()  # type: ignore[no-untyped-call,unused-ignore]
    return flat.detach().numpy(), [x.grad.numpy() for x in leaves]  # type: ignore[union-attr]


def autograd_run(dev: Any, case: Case) -> Run:
    """The outputs (a plain call), and ∂(w·outputs)/∂ each input, through autograd."""
    _, ops, measured, inputs = case

    @qnode(dev, interface="autograd", diff_method="device", device_vjp=True)
    def circuit(*xs: Any) -> Any:
        ops(*xs)  # made here, so queued
        return tuple(measured())

    leaves = [pnp.array(x, requires_grad=True) for x in inputs]
    values = np.concatenate([np.ravel(o) for o in circuit(*leaves)])
    weights = weights_for(len(values))

    def cost(*xs: Any) -> Any:
        out = circuit(*xs)
        return pnp.sum(pnp.concatenate([pnp.ravel(o) for o in out]) * weights)

    grads = qml.grad(cost, argnums=list(range(len(leaves))))(*leaves)
    return values, [np.asarray(g) for g in grads]


def same(a: Run, b: Run) -> None:
    np.testing.assert_allclose(a[0], b[0], rtol=0, atol=TOL)
    for x, y in zip(a[1], b[1], strict=True):
        np.testing.assert_allclose(x, y, rtol=0, atol=TOL)


# --- construction -----------------------------------------------------------------------------


def test_pennylane_finds_the_device_by_name() -> None:
    mine = local(emulator=cq.Emulator(precision="double"))
    dev = qml.device("cosmiq.remote", wires=2, session=mine)
    assert isinstance(dev, RemoteDevice)
    assert isinstance(dev, EmulatorDevice)
    assert dev.name == "cosmiq.remote"
    assert dev.session is mine
    assert dev.emulator is mine.emulator  # the session's, by default
    assert dev.target.device.id == "cosmiq-ref-1"
    assert "<cosmiq.remote device (wires=2)" in repr(dev)
    other = cq.Emulator(method="dense")
    assert RemoteDevice(2, session=mine, emulator=other).emulator is other


def test_construction_refusals() -> None:
    with pytest.raises(DeviceError, match=r"shots are not supported on cosmiq.remote yet"):
        RemoteDevice(2, shots=100, session=local())
    with pytest.raises(TypeError, match=r"session must be a cq.remote session"):
        RemoteDevice(2, session=cq.Emulator())
    with pytest.raises(RemoteError, match=r"^space='blockade' runs only in this process") as info:
        RemoteDevice(2, session=local(), emulator=cq.Emulator(space="blockade"))
    assert info.value.code == "blockade_local_only"
    with pytest.raises(RemoteError, match=r"^cells='cf4' runs only in this process") as info:
        RemoteDevice(2, session=local(), emulator=cq.Emulator(cells="cf4"))
    assert info.value.code == "cells_local_only"
    with pytest.raises(TypeError, match="missing 1 required keyword-only argument: 'session'"):
        qml.device("cosmiq.remote", wires=2)


def test_the_configuration_refuses_what_it_cant_use() -> None:
    dev = RemoteDevice(2, session=local())
    config = qml.devices.ExecutionConfig(gradient_method="best")
    assert dev.setup_execution_config(config).gradient_method == "device"
    with_kwargs = qml.devices.ExecutionConfig(
        gradient_method="device", gradient_keyword_arguments={"samples": 3}
    )
    with pytest.raises(DeviceError, match=r"gradient_kwargs \['samples'\].*analytic mode"):
        dev.setup_execution_config(with_kwargs)
    options = qml.devices.ExecutionConfig(device_options={"rng": 1})
    with pytest.raises(DeviceError, match="it takes wires, session, target and emulator"):
        dev.setup_execution_config(options)


# --- the same numbers as the local device -----------------------------------------------------


@pytest.mark.parametrize("case", list(CASES))
def test_torch_matches_the_local_device(case: str, where: Any) -> None:
    atoms = CASES[case][0]
    same(
        torch_run(EmulatorDevice(atoms), CASES[case]),
        torch_run(RemoteDevice(atoms, session=where), CASES[case]),
    )


@pytest.mark.parametrize("case", ["gates only", "mixed"])
def test_autograd_matches_the_local_device(case: str) -> None:
    atoms = CASES[case][0]
    same(
        autograd_run(EmulatorDevice(atoms), CASES[case]),
        autograd_run(RemoteDevice(atoms, session=local()), CASES[case]),
    )


def test_values_are_the_local_devices_bitwise() -> None:
    atoms, ops, measured, inputs = CASES["mixed"]
    tape = qml.tape.QuantumScript(ops(*inputs), measured())
    mine = qml.execute([tape], EmulatorDevice(atoms), diff_method=None)[0]
    theirs = qml.execute([tape], RemoteDevice(atoms, session=local()), diff_method=None)[0]
    for x, y in zip(mine, theirs, strict=True):
        assert np.array_equal(x, y)  # a sum too: both devices measure it whole


def hamiltonian_qnode(dev: Any) -> Any:
    @qnode(dev, interface="torch", diff_method="device", device_vjp=True)
    def circuit(a: Any, theta: Any) -> Any:
        qml.RX(a, 0)
        qml.Hadamard(1)
        block(theta, R2)
        z0, x1 = qml.PauliZ(0), qml.PauliX(1)
        return qml.expval(qml.Hamiltonian([0.3, -0.5, 0.2], [z0, x1 @ z0, n(1)]))

    return circuit


def test_an_expval_of_a_hamiltonian_alone_is_exact_in_double() -> None:
    """The audit's M2: the local device recombined a sum's terms with float32 coefficients
    under torch (6.8e-9 off). Both devices now measure it whole, in float64."""
    out = []
    for dev in (EmulatorDevice(2), RemoteDevice(2, session=local())):
        a = torch.tensor(0.3, dtype=F64, requires_grad=True)
        theta = torch.tensor(THETA, dtype=F64, requires_grad=True)
        value = hamiltonian_qnode(dev)(a, theta)
        value.backward()  # type: ignore[no-untyped-call,unused-ignore]
        out.append((float(value.detach()), a.grad, theta.grad))
    terms = qml.tape.QuantumScript(
        [qml.RX(0.3, 0), qml.Hadamard(1), block(torch.tensor(THETA, dtype=F64), R2)],
        [
            qml.expval(qml.PauliZ(0)),
            qml.expval(qml.PauliX(1) @ qml.PauliZ(0)),
            qml.expval(n(1)),
        ],
    )
    each = qml.execute([terms], EmulatorDevice(2), diff_method=None)[0]
    exact = 0.3 * float(each[0]) - 0.5 * float(each[1]) + 0.2 * float(each[2])
    assert abs(out[0][0] - exact) < TOL
    assert abs(out[1][0] - exact) < TOL
    assert abs(out[0][0] - out[1][0]) < TOL
    torch.testing.assert_close(out[0][1], out[1][1], rtol=0, atol=TOL)
    torch.testing.assert_close(out[0][2], out[1][2], rtol=0, atol=TOL)


def test_the_jacobian_path_without_device_vjp_matches() -> None:
    """Gate angles alone may take PennyLane's Jacobian path (compute_derivatives)."""
    case = CASES["gates only"]
    out = []
    for dev in (EmulatorDevice(2), RemoteDevice(2, session=local())):

        @qnode(dev, interface="torch", diff_method="device")
        def circuit(a: Any) -> Any:
            gates(a)
            return tuple(gates_measured())

        a = torch.tensor(case[3][0], dtype=F64, requires_grad=True)
        flat = torch.cat([o.reshape(-1) for o in circuit(a)])
        flat.sum().backward()  # type: ignore[no-untyped-call,unused-ignore]
        out.append(a.grad)
    torch.testing.assert_close(out[0], out[1], rtol=0, atol=TOL)


def test_compute_derivatives_matches_with_blocks() -> None:
    atoms, ops, measured, inputs = CASES["mixed"]
    tape = qml.tape.QuantumScript(ops(*inputs), measured())
    tape.trainable_params = [0, 2, 3, 7]  # an angle, the first block, a Rot angle, the second
    local_dev, remote_dev = EmulatorDevice(atoms), RemoteDevice(atoms, session=local())
    mine = local_dev.compute_derivatives(tape)
    theirs = remote_dev.compute_derivatives(tape)
    for x, y in zip(mine, theirs, strict=True):
        for p, q in zip(x, y, strict=True):
            np.testing.assert_allclose(p, q, rtol=0, atol=TOL)


def test_broadcast_tapes_go_in_one_job() -> None:
    sent = []
    mine = local()
    send = mine._send

    def spy(job: dict[str, Any]) -> dict[str, Any]:
        sent.append(job)
        return send(job)

    mine._send = spy  # type: ignore[method-assign]
    out = []
    for dev in (EmulatorDevice(2), RemoteDevice(2, session=mine)):

        @qnode(dev, interface="torch", diff_method="device", device_vjp=True)
        def circuit(a: Any, theta: Any) -> Any:
            qml.RX(a, 0)
            block(theta, R2)
            return qml.expval(n(0))

        a = torch.tensor([0.1, 0.5, 0.9], dtype=F64, requires_grad=True)
        theta = torch.tensor(THETA, dtype=F64, requires_grad=True)
        circuit(a, theta).sum().backward()  # type: ignore[no-untyped-call,unused-ignore]
        out.append((a.grad, theta.grad))
    assert len(sent) == 1
    assert len(sent[0]["payload"]["circuits"]) == 3
    for x, y in zip(*out, strict=True):
        torch.testing.assert_close(x, y, rtol=0, atol=TOL)


# --- one request per training step (exit 9) ---------------------------------------------------


def test_training_sends_one_job_per_step(site: FakeSite, caplog: pytest.LogCaptureFixture) -> None:
    atoms, ops, _, inputs = CASES["mixed"]
    trained = []
    with box(site) as opened:
        for dev in (EmulatorDevice(atoms), RemoteDevice(atoms, session=opened)):

            @qnode(dev, interface="torch", diff_method="device", device_vjp=True)
            def circuit(*xs: Any) -> Any:
                ops(*xs)
                return qml.expval(n(0) @ n(2) - 0.5 * n(1)), qml.probs(wires=[0])

            leaves = [torch.tensor(x, dtype=F64, requires_grad=True) for x in inputs]
            optimizer = torch.optim.SGD(leaves, lr=0.05)
            caplog.set_level(logging.DEBUG, logger="cosmiq.remote.http")
            caplog.clear()
            before = len(site.requests)
            for step in range(4):
                optimizer.zero_grad()
                energy, probs = circuit(*leaves)
                (energy + probs[1]).backward()  # type: ignore[no-untyped-call,unused-ignore]
                optimizer.step()
                if isinstance(dev, RemoteDevice):
                    assert site.requests[before + step :] == [("POST", "/v1/jobs?wait=25")]
            trained.append([x.detach().clone() for x in leaves])
        client = [r.getMessage() for r in caplog.records if r.name == "cosmiq.remote.http"]
    assert len(client) == 4
    assert all(line.startswith("POST /v1/jobs?wait=25 -> 201") for line in client)
    jobs = list(site.jobs.values())
    assert len(jobs) == 4
    assert all(job["_body"]["gradient"] == {"kind": "jacobian"} for job in jobs)
    assert jobs[0]["_body"]["client"]["frontend"] == f"pennylane/{qml.__version__}"
    for x, y in zip(*trained, strict=True):
        torch.testing.assert_close(x, y, rtol=0, atol=TOL)


def test_autograd_training_sends_one_job_per_step() -> None:
    sent: list[dict[str, Any]] = []
    mine = local()
    send = mine._send
    mine._send = lambda job: sent.append(job) or send(job)  # type: ignore[method-assign,func-returns-value]
    trained = []
    for dev in (EmulatorDevice(2), RemoteDevice(2, session=mine)):

        @qnode(dev, interface="autograd", diff_method="device", device_vjp=True)
        def circuit(theta: Any, a: Any) -> Any:
            qml.Hadamard(0)
            block(theta, R2, nonaffine)
            qml.RY(a, 1)
            return qml.expval(n(0) + n(1))

        theta = pnp.array([0.3, -2.0, 3.0], requires_grad=True)
        a = pnp.array(0.4, requires_grad=True)
        optimizer = qml.GradientDescentOptimizer(0.1)
        for _ in range(3):
            theta, a = optimizer.step(circuit, theta, a)
        trained.append((theta, a))
    assert len(sent) == 3
    for x, y in zip(*trained, strict=True):
        np.testing.assert_allclose(x, y, rtol=0, atol=TOL)


# --- the cache --------------------------------------------------------------------------------


def spied(dev_session: Any) -> list[dict[str, Any]]:
    sent: list[dict[str, Any]] = []
    send = dev_session._send

    def spy(job: dict[str, Any]) -> dict[str, Any]:
        sent.append(job)
        answer: dict[str, Any] = send(job)
        return answer

    dev_session._send = spy
    return sent


def mixed_qnode(dev: Any, interface: str = "torch") -> Any:
    ops = CASES["mixed"][1]

    @qnode(dev, interface=interface, diff_method="device", device_vjp=True)
    def circuit(*xs: Any) -> Any:
        ops(*xs)  # made here, so queued
        return qml.expval(n(0)), qml.probs(wires=[2])

    return circuit


def test_the_jacobian_comes_with_the_forward_and_is_freed_after_use() -> None:
    mine = local()
    sent = spied(mine)
    dev = RemoteDevice(3, session=mine)
    circuit = mixed_qnode(dev)
    leaves = [torch.tensor(x, dtype=F64, requires_grad=True) for x in CASES["mixed"][3]]
    value, _ = circuit(*leaves)
    assert len(sent) == 1
    assert sent[0]["gradient"] == {"kind": "jacobian"}
    assert sent[0]["payload"]["circuits"][0]["trainable"] == list(range(10))
    assert len(dev._cache) == 1
    value.backward()  # type: ignore[no-untyped-call,unused-ignore]
    assert len(sent) == 1  # served from the cache
    assert [entry.consumed for entry in dev._cache.values()] == [True]
    with torch.no_grad():  # a forward pass that takes no gradient asks for none
        circuit(*leaves)
    assert sent[1]["gradient"] is None
    assert "trainable" not in sent[1]["payload"]["circuits"][0]
    assert len(dev._cache) == 0  # the used one went at this forward pass


def test_constant_parameters_are_not_differentiated() -> None:
    mine = local()
    sent = spied(mine)
    dev = RemoteDevice(3, session=mine)
    circuit = mixed_qnode(dev)
    a, first, second = CASES["mixed"][3]
    leaves = [
        torch.tensor(a, dtype=F64),
        torch.tensor(first, dtype=F64, requires_grad=True),
        torch.tensor(second, dtype=F64),
    ]
    circuit(*leaves)[0].backward()  # type: ignore[no-untyped-call,unused-ignore]
    circuit_job = sent[0]["payload"]["circuits"][0]
    assert circuit_job["trainable"] == [2]  # the first block only
    reference = mixed_qnode(EmulatorDevice(3))
    again = [x.detach().clone().requires_grad_(x.requires_grad) for x in leaves]
    reference(*again)[0].backward()  # type: ignore[no-untyped-call,unused-ignore]
    torch.testing.assert_close(leaves[1].grad, again[1].grad, rtol=0, atol=TOL)


def test_autograd_and_numpy_calls_without_a_gradient_ask_for_none() -> None:
    mine = local()
    sent = spied(mine)
    dev = RemoteDevice(3, session=mine)
    leaves = [pnp.array(x, requires_grad=True) for x in CASES["mixed"][3]]
    mixed_qnode(dev, "autograd")(*leaves)
    mixed_qnode(dev, "numpy")(*[np.asarray(x) for x in CASES["mixed"][3]])
    assert [job["gradient"] for job in sent] == [None, None]


def test_qml_jacobian_asks_for_one_job() -> None:
    """autograd's jacobian asks for one vjp per output, of the same tapes: one job serves all."""
    mine = local()
    sent = spied(mine)
    out = []
    for dev in (EmulatorDevice(3), RemoteDevice(3, session=mine)):
        circuit = mixed_qnode(dev, "autograd")

        def probs(first: Any, circuit: Any = circuit) -> Any:
            a, _, second = CASES["mixed"][3]
            return circuit(pnp.array(a, requires_grad=False), first, second)[1]

        out.append(qml.jacobian(probs)(pnp.array(CASES["mixed"][3][1], requires_grad=True)))
    assert len(sent) == 1
    np.testing.assert_allclose(out[0], out[1], rtol=0, atol=TOL)


def test_two_qnodes_on_one_device_in_one_loss() -> None:
    mine = local()
    sent = spied(mine)
    grads = []
    for dev in (EmulatorDevice(3), RemoteDevice(3, session=mine)):
        circuit = mixed_qnode(dev)
        leaves = [torch.tensor(x, dtype=F64, requires_grad=True) for x in CASES["mixed"][3]]
        shifted = [leaves[0] * 0.5, leaves[1], leaves[2]]
        loss = circuit(*leaves)[0] + circuit(*shifted)[1].sum()
        loss.backward()  # type: ignore[no-untyped-call,unused-ignore]
        grads.append([x.grad for x in leaves])
    assert len(sent) == 2  # one forward each, no backward job
    for x, y in zip(*grads, strict=True):
        torch.testing.assert_close(x, y, rtol=0, atol=TOL)


def test_a_miss_costs_one_job_and_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    atoms, ops, measured, inputs = CASES["mixed"]
    tape = qml.tape.QuantumScript(ops(*inputs), measured())
    tape.trainable_params = [1, 2, 7]
    other = qml.tape.QuantumScript(ops(*inputs), [qml.expval(n(1))])
    other.trainable_params = []
    mine = local()
    sent = spied(mine)
    dev = RemoteDevice(atoms, session=mine)
    sizes = [1, 1, 1, 4, 1]
    dy = tuple(
        np.linspace(0.1, 1.0, s) if s > 1 else np.float64(0.3 * k) for k, s in enumerate(sizes)
    )
    caplog.set_level(logging.INFO, logger="cosmiq.remote")
    theirs = dev.compute_vjp([tape, other], [dy, np.float64(1.0)])
    assert len(sent) == 1
    assert sent[0]["gradient"] == {"kind": "jacobian"}
    assert len(sent[0]["payload"]["circuits"]) == 1  # the miss only
    assert "no cached Jacobian for 1 of 2 tape(s)" in caplog.text
    mine_ = EmulatorDevice(atoms).compute_vjp([tape, other], [dy, np.float64(1.0)])
    for x, y in zip(mine_[0], theirs[0], strict=True):
        np.testing.assert_allclose(x, y, rtol=0, atol=TOL)
    assert len(theirs[1]) == 0
    assert [entry.consumed for entry in dev._cache.values()] == [True]  # kept, as used
    again = dev.compute_vjp([tape], [dy])  # a jacobian's next vjp: from the cache
    assert len(sent) == 1
    for x, y in zip(again[0], theirs[0], strict=True):
        np.testing.assert_array_equal(x, y)


def test_the_cache_key_holds_the_emulators_options(caplog: pytest.LogCaptureFixture) -> None:
    """Options changed between a forward pass and its backward pass: the Jacobian taken under
    the old ones isn't used."""
    mine = local()
    sent = spied(mine)
    dev = RemoteDevice(2, session=mine, emulator=cq.Emulator())
    a = torch.tensor(0.3, dtype=F64, requires_grad=True)
    theta = torch.tensor(THETA, dtype=F64, requires_grad=True)
    value = hamiltonian_qnode(dev)(a, theta)
    dev.emulator.options = dataclasses.replace(dev.emulator.options, tol=1e-8)
    caplog.set_level(logging.INFO, logger="cosmiq.remote")
    value.backward()  # type: ignore[no-untyped-call,unused-ignore]
    assert len(sent) == 2
    assert sent[1]["emulator"]["tol"] == 1e-8
    assert "no cached Jacobian for 1 of 1 tape(s)" in caplog.text


def test_the_cache_drops_the_oldest(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(_remote, "CACHED_TAPES", 2)
    dev = RemoteDevice(2, session=local())
    caplog.set_level(logging.DEBUG, logger="cosmiq.remote")
    tapes = []
    for k in range(3):
        tape = qml.tape.QuantumScript([qml.RX(0.1 * k, 0)], [qml.expval(qml.PauliZ(0))])
        tape.trainable_params = [0]
        tapes.append(tape)
    config = dev.setup_execution_config(qml.devices.ExecutionConfig(gradient_method="device"))
    dev.execute(tapes, config)
    assert len(dev._cache) == 2
    assert "cache full: dropped the Jacobian of tape" in caplog.text
    dev.execute(tapes[2:], config)  # the same tape again: stored once
    assert len(dev._cache) == 2


def test_an_execution_of_no_tapes_sends_nothing() -> None:
    mine = local()
    sent = spied(mine)
    assert RemoteDevice(2, session=mine).execute([]) == ()
    assert sent == []


def fixed(p: Any) -> cq.GlobalDrive:
    """A drive that ignores its values, in tensors: slots that depend on nothing."""
    return drive({k: torch.tensor(v, dtype=F64) for k, v in zip(NAMES, THETA, strict=True)})


def floats(p: Any) -> cq.GlobalDrive:
    """A drive of plain numbers: no slots at all."""
    return cq.GlobalDrive(cq.pwl(T, [0.0, 9.0, 9.0, 0.0]), cq.constant(T[-1], 0.0))


@pytest.mark.parametrize("fn", [fixed, floats])
def test_a_block_whose_drive_ignores_its_values(fn: Any) -> None:
    """Its gradient is zero, as locally: through the chain rule here (slots that depend on
    nothing), or on the box (no slots: nothing reaches the outputs)."""
    tape = qml.tape.QuantumScript(
        [qml.Hadamard(0), block(torch.tensor(THETA, dtype=F64), R2, fn)],
        [qml.expval(n(0)), qml.probs(wires=[1])],
    )
    tape.trainable_params = [0]
    dy = (np.float64(1.0), np.array([0.5, -0.5]))
    theirs = RemoteDevice(2, session=local()).compute_vjp([tape], [dy])
    mine = EmulatorDevice(2).compute_vjp([tape], [dy])
    np.testing.assert_array_equal(theirs[0][0], np.zeros(3))
    np.testing.assert_array_equal(mine[0][0], np.zeros(3))


# --- refusals ---------------------------------------------------------------------------------


def run(dev: Any, ops: list[Any], measurements: list[Any], shots: Any = None) -> Any:
    tape = qml.tape.QuantumScript(ops, measurements, shots=shots)
    return qml.execute([tape], dev, diff_method=None)[0]


def test_shots_are_refused_naming_the_follow_up() -> None:
    dev = RemoteDevice(2, session=local())
    with pytest.raises(DeviceError, match="its shot mode is a planned follow-up"):
        run(dev, [qml.RX(0.3, 0)], [qml.expval(qml.PauliZ(0))], shots=100)

    def sample() -> Any:
        return qml.sample(wires=0)

    sampled = qml.set_shots(qml.QNode(sample, dev), shots=10)
    with pytest.raises(DeviceError, match=r"shots are not supported on cosmiq.remote yet"):
        sampled()


def test_what_the_local_device_refuses_is_refused_by_name() -> None:
    dev = RemoteDevice(2, session=local())
    with pytest.raises(DeviceError, match=r"CNOT on wires .* is not supported on cosmiq.remote"):
        run(dev, [qml.CNOT([0, 1])], [qml.expval(qml.PauliZ(0))])
    with pytest.raises(DeviceError, match=r"(?s)observable .* is not supported on cosmiq.remote"):
        run(dev, [], [qml.expval(qml.Hermitian(np.eye(2), 0))])
    with pytest.raises(DeviceError, match="var of a sum of observables is not supported on"):
        run(dev, [], [qml.var(qml.PauliZ(0) + qml.PauliX(1))])
    with pytest.raises(
        DeviceError, match=r"mid-circuit measurements are not supported on cosmiq.r"
    ):
        run(dev, [qml.ops.MidMeasure(0)], [qml.expval(qml.PauliZ(1))])
    tape = qml.tape.QuantumScript(
        [qml.RX(0.1, 0)],
        [qml.expval(qml.s_prod(torch.tensor(2.0, requires_grad=True), qml.PauliZ(0)))],
    )
    tape.trainable_params = [1]
    config = dev.setup_execution_config(qml.devices.ExecutionConfig(gradient_method="device"))
    with pytest.raises(
        DeviceError, match=r"trainable observable parameters are not supported on cosmiq.remote"
    ):
        dev.execute([tape], config)


def test_what_a_job_cant_carry_is_refused() -> None:
    dev = RemoteDevice(2, session=local())
    with pytest.raises(DeviceError, match="a Projector onto a state vector isn't carried"):
        run(dev, [], [qml.expval(qml.Projector(np.array([1.0, 0, 0, 0]), wires=[0, 1]))])
    with pytest.raises(DeviceError, match="a job's scalar factors are real and finite"):
        run(dev, [], [qml.expval(qml.s_prod(1j, qml.PauliZ(0)))])
    with pytest.raises(DeviceError, match="RX with the angle nan is not supported"):
        run(dev, [qml.RX(np.nan, 0)], [qml.expval(qml.PauliZ(0))])
    big = qml.sum(*(qml.s_prod(0.1, qml.PauliZ(0) @ qml.PauliZ(1)) for _ in range(300)))
    with pytest.raises(DeviceError, match="an observable of 1201 terms and factors"):
        run(dev, [], [qml.expval(big)])


def test_size_limits_are_refused_before_anything_is_sent(monkeypatch: pytest.MonkeyPatch) -> None:
    mine = local()
    sent = spied(mine)
    dev = RemoteDevice(2, session=mine)
    monkeypatch.setattr(_jobs, "MAX_OPS", 1)
    with pytest.raises(DeviceError, match="a circuit of 2 operations and 1 measurements"):
        run(dev, [qml.RX(0.1, 0), qml.RX(0.2, 0)], [qml.expval(qml.PauliZ(0))])
    monkeypatch.setattr(_jobs, "MAX_WIRES", 1)
    with pytest.raises(DeviceError, match="a circuit of 2 wires is not supported"):
        run(dev, [qml.RX(0.1, 0)], [qml.expval(qml.PauliZ(0))])
    monkeypatch.undo()
    monkeypatch.setattr(_jobs, "MAX_JOB_BYTES", 100)
    with pytest.raises(DeviceError, match=r"a circuit of \d+ bytes is not supported"):
        run(dev, [qml.RX(0.1, 0)], [qml.expval(qml.PauliZ(0))])
    assert sent == []


def started(where: Any) -> list[dict[str, Any]]:
    jobs: list[dict[str, Any]] = []
    start = where._start

    def spy(job: dict[str, Any], *, wait: bool) -> Any:
        jobs.append(job)
        return start(job, wait=wait)

    where._start = spy
    return jobs


def test_more_tapes_than_a_job_holds_go_in_several_jobs(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, where: Any
) -> None:
    """Past 64 circuits (or 1 MiB) a call's tapes go in as few jobs as hold them, sent
    together, with the same numbers."""
    jobs = started(where)
    out = []
    caplog.set_level(logging.INFO, logger="cosmiq.remote")
    for dev in (EmulatorDevice(2), RemoteDevice(2, session=where)):

        @qnode(dev, interface="torch", diff_method="device", device_vjp=True)
        def circuit(a: Any, theta: Any) -> Any:
            qml.RX(a, 0)
            block(theta, R2)
            return qml.expval(n(0))

        a = torch.linspace(0.1, 1.0, 5, dtype=F64, requires_grad=True)
        theta = torch.tensor(THETA, dtype=F64, requires_grad=True)
        with monkeypatch.context() as patched:
            patched.setattr(_jobs, "MAX_CIRCUITS", 2)
            value = circuit(a, theta)
            value.sum().backward()  # type: ignore[no-untyped-call,unused-ignore]
        out.append((value.detach(), a.grad, theta.grad))
    assert [len(job["payload"]["circuits"]) for job in jobs] == [2, 2, 1]
    assert "5 tapes in one execution: 3 jobs" in caplog.text
    for x, y in zip(*out, strict=True):
        torch.testing.assert_close(x, y, rtol=0, atol=TOL)
    jobs.clear()
    tapes = [
        qml.tape.QuantumScript([qml.RX(0.1 * k, 0)], [qml.expval(qml.PauliZ(0))]) for k in range(3)
    ]
    dev = RemoteDevice(2, session=where)
    one = len(_canonical.encode(dev._job([dev._built(tapes[0], None)], False)).encode())
    monkeypatch.setattr(_jobs, "MAX_JOB_BYTES", one + 10)  # room for one circuit a job
    mine = qml.execute(tapes, EmulatorDevice(2), diff_method=None)
    theirs = qml.execute(tapes, dev, diff_method=None)
    assert [len(job["payload"]["circuits"]) for job in jobs] == [1, 1, 1]
    assert [float(x) for x in mine] == [float(y) for y in theirs]


def test_blocks_are_targeted_and_checked_here() -> None:
    dev = RemoteDevice(2, session=local())
    loud = (14.0, -4.0, 4.0)  # a slew of 14 / 0.052 µs: above cosmiq-ref-1's
    with pytest.raises(ConstraintError):
        run(dev, [block(torch.tensor(loud, dtype=F64), R2)], [qml.expval(n(0))])

    def batched(p: Any) -> cq.GlobalDrive:
        return drive({**p, "d0": p["d0"] * torch.ones(2, dtype=F64)})

    with pytest.raises(FormatError, match="drive_fn returned a schedule of 2 batch rows"):
        run(dev, [block(torch.tensor(THETA, dtype=F64), R2, batched)], [qml.expval(n(0))])


def test_a_spec_travels_with_the_job() -> None:
    mine = local()
    sent = spied(mine)
    spec = get("cosmiq-ref-1-ideal")
    out = []
    for dev in (EmulatorDevice(2, target=spec), RemoteDevice(2, session=mine, target=spec)):
        out.append(
            run(
                dev,
                [qml.Hadamard(0), block(torch.tensor(THETA, dtype=F64), R2)],
                [qml.expval(n(0))],
            )
        )
    assert sent[0]["spec"]["device"]["id"] == "cosmiq-ref-1-ideal"
    assert float(out[0]) == float(out[1])
    run(RemoteDevice(2, session=mine), [qml.RX(0.1, 0)], [qml.expval(qml.PauliZ(0))])
    assert sent[1]["spec"] is None


def test_errors_from_the_box_come_back(site: FakeSite) -> None:
    with box(site) as opened:
        dev = RemoteDevice(2, session=opened, emulator=cq.Emulator(max_memory=1))
        with pytest.raises(RemoteError, match=r"\[ENG_MEMORY\]") as caught:
            run(dev, [block(torch.tensor(THETA, dtype=F64), R2)], [qml.expval(n(0))])
        assert caught.value.code == "run_error"


# --- reading the answer -----------------------------------------------------------------------


def tampered(change: Callable[[dict[str, Any]], None]) -> Any:
    mine = local()
    send = mine._send

    def spy(job: dict[str, Any]) -> dict[str, Any]:
        answer: dict[str, Any] = json.loads(json.dumps(send(job)))
        change(answer)
        return answer

    mine._send = spy  # type: ignore[method-assign]
    return mine


def test_a_result_that_doesnt_fit_the_job_is_refused() -> None:
    tape = qml.tape.QuantumScript(
        [qml.RX(0.3, 0)], [qml.expval(qml.PauliZ(0)), qml.probs(wires=[0])]
    )
    tape.trainable_params = [0]
    config = qml.devices.ExecutionConfig(gradient_method="device")
    cases: list[tuple[Callable[[dict[str, Any]], None], str]] = [
        (lambda a: a["outputs"].update(circuits=[]), "0 circuits came back for 1"),
        (
            lambda a: a["outputs"]["circuits"][0]["measurements"].pop(),
            "circuit 0 has 1 measurements, not 2",
        ),
        (
            lambda a: a["outputs"]["circuits"][0]["measurements"].reverse(),
            "circuit 0's measurement 0 is f8 \\[2\\], not f8 \\[\\]",
        ),
        (lambda a: a.update(derivatives=None), "no Jacobian came back"),
        (
            lambda a: a["derivatives"]["circuits"].append(a["derivatives"]["circuits"][0]),
            "2 Jacobians came back for 1 circuits",
        ),
        (
            lambda a: a["derivatives"]["circuits"][0].update(parameters=2),
            "has 2 columns and 2 measurements, not 1 and 2",
        ),
        (
            lambda a: a["derivatives"]["circuits"][0]["measurements"].reverse(),
            "circuit 0's Jacobian 0 is f8 \\[2, 1\\], not f8 \\[1\\]",
        ),
    ]
    for change, text in cases:
        dev = RemoteDevice(1, session=tampered(change))
        with pytest.raises(RemoteError, match=text) as caught:
            dev.execute([tape], config)
        assert caught.value.code == "bad_response"


def test_a_result_without_circuits_or_reports_is_refused() -> None:
    dev = RemoteDevice(1, session=tampered(lambda a: a["outputs"].update(circuits=None)))
    with pytest.raises(FormatError, match="a schedule's result has a report per row group"):
        run(dev, [qml.RX(0.3, 0)], [qml.expval(qml.PauliZ(0))])


def test_the_boxs_warnings_are_given() -> None:
    dev = RemoteDevice(1, session=tampered(lambda a: a.update(warnings=["careful"])))
    with pytest.warns(UserWarning, match="the box warned: careful"):
        run(dev, [qml.RX(0.3, 0)], [qml.expval(qml.PauliZ(0))])


def test_tapes_with_and_without_trainable_parameters_in_one_call() -> None:
    """One job: the trainable tape's Jacobian is kept, the other's isn't; compute_derivatives
    gives the other an empty layout, as locally."""
    trained = qml.tape.QuantumScript([qml.RX(0.3, 0)], [qml.expval(qml.PauliZ(0))])
    trained.trainable_params = [0]
    fixed_tape = qml.tape.QuantumScript([qml.RY(0.2, 0)], [qml.expval(qml.PauliZ(0))])
    fixed_tape.trainable_params = []
    mine = local()
    sent = spied(mine)
    dev = RemoteDevice(1, session=mine)
    config = dev.setup_execution_config(qml.devices.ExecutionConfig(gradient_method="device"))
    dev.execute([trained, fixed_tape], config)
    assert len(sent) == 1
    assert [c["trainable"] for c in sent[0]["payload"]["circuits"]] == [[0], []]
    assert len(dev._cache) == 1
    theirs = dev.compute_derivatives([trained, fixed_tape], config)
    assert len(sent) == 1
    local_ = EmulatorDevice(1).compute_derivatives([trained, fixed_tape], config)
    np.testing.assert_allclose(theirs[0], local_[0], rtol=0, atol=TOL)
    assert theirs[1] == local_[1] == ()


def test_a_tape_whose_parameters_are_all_trained_is_sent_as_it_is() -> None:
    mine = local()
    sent = spied(mine)
    dev = RemoteDevice(1, session=mine)

    @qnode(dev, interface="torch", diff_method="device", device_vjp=True)
    def circuit(a: Any) -> Any:
        qml.RX(a, 0)
        return qml.expval(qml.PauliZ(0))

    a = torch.tensor(0.3, dtype=F64, requires_grad=True)
    circuit(a).backward()  # type: ignore[no-untyped-call,unused-ignore]
    assert sent[0]["payload"]["circuits"][0]["trainable"] == [0]
    assert float(a.grad) == pytest.approx(-np.sin(0.3), abs=1e-14)  # type: ignore[arg-type]

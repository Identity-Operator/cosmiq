"""A repetition code built by hand, instruction by instruction (exit Q7): registered as a code, it
must run through `memory_experiment` exactly as when called directly."""

import stim

from cosmiq import qec


class HandRepetition:
    """A distance-d repetition-code memory: data qubits 0, 2, ..., ancillas 1, 3, ...; each round
    a heralded erasure on the data, CXs, a heralded erasure on the ancillas and their `MR`."""

    def __init__(self, d: int) -> None:
        self._d = d

    @property
    def distance(self) -> int:
        return self._d

    def circuit(self, noise: qec.Noise, rounds: int) -> stim.Circuit:
        return self._build(noise, rounds)[0]

    def erasure_locations(self) -> tuple[qec.Erasure, ...]:
        return self._build(qec.Noise(0.0), self._d)[1]

    def _build(
        self, noise: qec.Noise, rounds: int
    ) -> tuple[stim.Circuit, tuple[qec.Erasure, ...]]:
        d = self._d
        data = [2 * i for i in range(d)]
        ancillas = [2 * i + 1 for i in range(d - 1)]
        c = stim.Circuit()
        c.append("R", data + ancillas)
        count = 0
        erasures: list[qec.Erasure] = []
        last: dict[int, int] = {}
        for r in range(rounds):
            c.append("HERALDED_ERASE", data, noise.p_loss)
            erasures += [qec.Erasure(q, r, count + i) for i, q in enumerate(data)]
            count += len(data)
            c.append("DEPOLARIZE1", data, noise.p_idle or 0.0)
            for offset in (0, 1):
                pairs = [q for a in ancillas for q in (a - 1 + 2 * offset, a)]
                c.append("CX", pairs)
                c.append("DEPOLARIZE2", pairs, noise.p)
            c.append("X_ERROR", ancillas, noise.p_measure or 0.0)
            c.append("HERALDED_ERASE", ancillas, noise.p_loss)
            erasures += [qec.Erasure(q, r, count + i) for i, q in enumerate(ancillas)]
            count += len(ancillas)
            c.append("MR", ancillas)
            now = {a: count + i for i, a in enumerate(ancillas)}
            count += len(ancillas)
            for a in ancillas:
                targets = [stim.target_rec(now[a] - count)]
                if a in last:
                    targets.append(stim.target_rec(last[a] - count))
                c.append("DETECTOR", targets)
            last = now
            c.append("TICK")
        c.append("X_ERROR", data, noise.p_measure or 0.0)
        c.append("M", data)
        final = {q: count + i for i, q in enumerate(data)}
        count += len(data)
        for a in ancillas:
            idx = [final[a - 1], final[a + 1], last[a]]
            c.append("DETECTOR", [stim.target_rec(i - count) for i in idx])
        c.append("OBSERVABLE_INCLUDE", [stim.target_rec(final[data[-1]] - count)], 0)
        return c, tuple(erasures)

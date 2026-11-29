# Quantum_Inverse_Ising



from pathlib import Path
from itertools import combinations
import math
import random
import sys
import time

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from scipy.signal import lfilter
from numba import njit

from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector


random.seed(39)
np.random.seed(39)

FILES = (
    Path("/Users/4c/Desktop/GHQ/data/loto7_4728_k95.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4728_k95_loto_2986.csv"),
    Path("/Users/4c/Desktop/GHQ/data/loto7_4728_k95_loto_plus_1742.csv"),
)

N = 39
K = 7
REGULARIZATIONS = (0.1, 0.01, 0.001)
GRAD_TOL = 2e-5
PROGRESS_SECONDS = 30.0
DETAILS = False


"""
Quantum Inverse Ising V1

Nauceni skor kombinacije:
    score_t(S) = sum_i h_i(t) x_i
                 + sum_(i<j) J_ij x_i x_j

Energija:
    E_t(S) = -score_t(S)

Lokalna polja h_i(t) zavise od poznate istorije.
J sadrzi sve parne veze; parovi nisu unapred zabranjeni.

Ucenje koristi zbir sedam tacno normalizovanih uslovnih NLL:
za svaku poziciju zadrzava se sest poznatih brojeva ciljnog kola,
a sedmi se razmatra medju preostala 33 broja.

To je pseudoverodostojnost zajednicke Ising raspodele.
Nije puni NLL cele sedmorke.

Podaci ciljnog kola koriste se samo u funkciji gubitka.
NEXT koristi iskljucivo istoriju i naucene parametre.

Ucenje energije je klasicno, konveksno za zadatu regularizaciju.
Koristi analiticki gradijent i proizvod Hesijana i vektora.
Nema L-BFGS-B, Ridge readout-a ni Statevector -> 7x39 projekcije.

VQE:
- lokalna simulacija amplituda najvise sest qubita;
- redukovani Hamiltonijan na najvise 64 razlicite sedmorke;
- RY/CZ kolo, bez slucajnog uzorkovanja;
- analiticki adjoint gradijent;
- provera lokalnog simulatora prema Qiskitu.

Kandidati predstavljaju potprostor sedam registara po sest qubita.
Puni statevector od 42 qubita se ne alocira.

VQE ne garantuje globalni optimum punog problema.
Zato se konacni NEXT proverava iscrpnom pretragom svih sedmorki.
U istoj pretrazi racuna se tacan normalizator NEXT raspodele.

Z obuhvata sve sedmorke.
Ogranicenje najvise cetiri uzastopna broja vazi za NEXT izbor.
"""


def finite(name, values):
    if not np.all(np.isfinite(values)):
        raise FloatingPointError(f"{name}: neispravna numericka vrednost.")


def read_csv(path):
    data = np.loadtxt(path, delimiter=",", ndmin=2)
    finite("CSV", data)

    if data.ndim != 2 or data.shape[1] != K:
        raise ValueError("CSV mora imati sedam kolona bez hedera.")
    if len(data) < 100:
        raise ValueError("Premalo redova za hronolosku podelu.")
    if not np.all(data == np.rint(data)):
        raise ValueError("CSV mora sadrzati cele brojeve.")

    draws = np.sort(data.astype(np.int64), axis=1)

    if draws.min() < 1 or draws.max() > N:
        raise ValueError("Dozvoljeni brojevi su 1..39.")
    if np.any(np.diff(draws, axis=1) == 0):
        raise ValueError("Ponovljen broj unutar jednog kola.")

    return draws


def indicators(draws, n=N):
    result = np.zeros((len(draws), n))
    result[np.arange(len(draws))[:, None], draws - 1] = 1.0
    return result


def history_features(draws, n=N):
    x = indicators(draws, n)
    older = np.vstack((x[:1], x[:-1]))

    slow, _ = lfilter(
        [0.1],
        [1.0, -0.9],
        x,
        axis=0,
        zi=(0.9 * x[0])[None, :],
    )

    return np.stack(
        (
            np.ones_like(x),
            2.0 * x - 1.0,
            x - older,
            x - slow,
        ),
        axis=2,
    )


class ConditionalIsing:
    def __init__(self, features, targets, regularization):
        self.features = np.asarray(features, dtype=np.float64)
        self.targets = np.asarray(targets, dtype=np.int64)

        self.rows, self.n, self.channels = self.features.shape
        self.k = self.targets.shape[1]
        self.regularization = float(regularization)

        self.upper = np.triu_indices(self.n, 1)
        self.field_size = self.n * self.channels
        self.size = self.field_size + len(self.upper[0])

        self.y = np.zeros((self.rows, self.n))
        self.row_index = np.arange(self.rows)

        self.y[self.row_index[:, None], self.targets] = 1.0

        self.cached_theta = None
        self.cached_result = None
        self.cached_probabilities = None

    def unpack(self, theta):
        local = theta[:self.field_size].reshape(self.n, self.channels)

        coupling = np.zeros((self.n, self.n))
        coupling[self.upper] = theta[self.field_size:]
        coupling[(self.upper[1], self.upper[0])] = theta[self.field_size:]

        return local, coupling

    def fields(self, local):
        return np.einsum(
            "tnc,nc->tn", self.features, local, optimize=True
        )

    def pack_gradient(self, total_delta, correction):
        local_gradient = np.einsum(
            "tn,tnc->nc", total_delta, self.features, optimize=True
        )

        directed = total_delta.T @ self.y - correction
        pair_gradient = (
            directed[self.upper]
            + directed[(self.upper[1], self.upper[0])]
        )

        return np.concatenate(
            (local_gradient.ravel(), pair_gradient)
        ) / self.rows

    def value_gradient(self, theta):
        if (
            self.cached_theta is not None
            and np.array_equal(theta, self.cached_theta)
        ):
            return self.cached_result

        local, coupling = self.unpack(theta)
        base = self.fields(local) + self.y @ coupling

        total_delta = np.zeros_like(self.y)
        correction = np.zeros((self.n, self.n))
        probabilities = []
        total_loss = 0.0

        for position in range(self.k):
            removed = self.targets[:, position]

            # Od zajednickog skora uklanja se veza sa brojem
            # koji se trenutno ponovo bira.
            logits = base - coupling[:, removed].T

            allowed = self.y == 0.0
            allowed[self.row_index, removed] = True

            masked = np.where(allowed, logits, -np.inf)
            normalizer = logsumexp(masked, axis=1)
            probability = np.exp(masked - normalizer[:, None])

            total_loss += np.sum(
                normalizer - logits[self.row_index, removed]
            )

            delta = probability.copy()
            delta[self.row_index, removed] -= 1.0
            total_delta += delta

            # directed[i,j] = sum delta_i * base_occupation_j
            np.add.at(correction.T, removed, delta)
            probabilities.append(probability)

        gradient = self.pack_gradient(total_delta, correction)
        gradient += self.regularization * theta

        value = float(
            total_loss / self.rows
            + 0.5 * self.regularization * np.dot(theta, theta)
        )

        finite("Uslovni NLL", value)
        finite("Gradijent", gradient)

        self.cached_theta = np.array(theta, copy=True)
        self.cached_probabilities = probabilities
        self.cached_result = (value, gradient)
        return self.cached_result

    def hessian_product(self, theta, direction):
        self.value_gradient(theta)

        local, coupling = self.unpack(direction)
        base = self.fields(local) + self.y @ coupling

        total_delta = np.zeros_like(self.y)
        correction = np.zeros((self.n, self.n))

        for position, probability in enumerate(self.cached_probabilities):
            removed = self.targets[:, position]
            change = base - coupling[:, removed].T

            average = np.sum(probability * change, axis=1)
            delta = probability * (change - average[:, None])

            total_delta += delta
            np.add.at(correction.T, removed, delta)

        result = self.pack_gradient(total_delta, correction)
        result += self.regularization * direction
        finite("Proizvod Hesijana i vektora", result)
        return result


def fit(features, targets, regularization, start=None):
    model = ConditionalIsing(features, targets, regularization)

    theta = (
        np.zeros(model.size)
        if start is None
        else np.array(start, copy=True)
    )

    last_time = time.monotonic()
    iteration = 0

    def callback(current):
        nonlocal last_time, iteration
        iteration += 1

        if time.monotonic() - last_time >= PROGRESS_SECONDS:
            _, gradient = model.value_gradient(current)
            print(
                f"Ucenje: iteracija {iteration} | "
                f"gradijent: {np.max(np.abs(gradient)):.6g}",
                flush=True,
            )
            last_time = time.monotonic()

    for _ in range(2):
        result = minimize(
            model.value_gradient,
            theta,
            method="trust-ncg",
            jac=True,
            hessp=model.hessian_product,
            callback=callback,
            options={
                "gtol": GRAD_TOL / 4.0,
                "maxiter": 200,
            },
        )

        _, gradient = model.value_gradient(result.x)

        if np.max(np.abs(gradient)) <= GRAD_TOL:
            return result.x.copy()

        theta = result.x.copy()

    raise RuntimeError(
        "Optimizacija nije konvergirala; "
        f"gradijent={np.max(np.abs(gradient)):.6g}."
    )


def evaluate(theta, features, targets):
    model = ConditionalIsing(features, targets, 0.0)
    value, _ = model.value_gradient(theta)
    return float(value)


def next_energy(theta, features):
    n, channels = features.shape
    field_size = n * channels

    local = theta[:field_size].reshape(n, channels)
    fields = np.sum(local * features, axis=1)

    upper = np.triu_indices(n, 1)
    coupling = np.zeros((n, n))
    coupling[upper] = theta[field_size:]
    coupling[(upper[1], upper[0])] = theta[field_size:]

    finite("Zavrsna lokalni polja", fields)
    finite("Zavrsne parne veze", coupling)
    return fields, coupling


def score(combo, fields, coupling):
    indices = np.asarray(combo, dtype=np.int64)
    value = float(fields[indices].sum())

    for i in range(len(indices)):
        for j in range(i + 1, len(indices)):
            value += coupling[indices[i], indices[j]]

    return value


def legal_zero_based(combo):
    values = sorted(int(value) for value in combo)

    if len(set(values)) != len(values):
        return False

    run = 1
    for i in range(1, len(values)):
        run = run + 1 if values[i] == values[i - 1] + 1 else 1
        if run >= 5:
            return False

    return True


def candidate_pool(fields, coupling, count=K):
    n = len(fields)
    selected = []

    for _ in range(count):
        options = [
            i for i in range(n)
            if i not in selected
            and legal_zero_based(selected + [i])
        ]

        if not options:
            raise RuntimeError("Nije moguce formirati VQE pocetni kandidat.")

        best = max(
            options,
            key=lambda i: (
                fields[i] + sum(coupling[i, j] for j in selected),
                -i,
            ),
        )
        selected.append(best)

    seed = tuple(sorted(selected))
    candidates = {seed}

    for removed in seed:
        remainder = set(seed)
        remainder.remove(removed)

        for added in range(n):
            if added in remainder:
                continue

            candidate = tuple(sorted(remainder | {added}))
            if legal_zero_based(candidate):
                candidates.add(candidate)

    ordered = sorted(
        candidates,
        key=lambda combo: (-score(combo, fields, coupling), combo),
    )

    available = min(64, len(ordered))
    size = 1 << (available.bit_length() - 1)

    return np.asarray(ordered[:size], dtype=np.int64)


def rotate_y(state, qubit, angle):
    indices = np.arange(len(state))
    zero = indices[(indices & (1 << qubit)) == 0]
    one = zero | (1 << qubit)

    cosine = math.cos(angle / 2.0)
    sine = math.sin(angle / 2.0)

    result = state.copy()
    result[zero] = cosine * state[zero] - sine * state[one]
    result[one] = sine * state[zero] + cosine * state[one]
    return result


def rotate_y_derivative(state, qubit, angle):
    indices = np.arange(len(state))
    zero = indices[(indices & (1 << qubit)) == 0]
    one = zero | (1 << qubit)

    cosine = math.cos(angle / 2.0)
    sine = math.sin(angle / 2.0)

    result = np.zeros_like(state)
    result[zero] = 0.5 * (
        -sine * state[zero] - cosine * state[one]
    )
    result[one] = 0.5 * (
        cosine * state[zero] - sine * state[one]
    )
    return result


def controlled_z(state, first, second):
    result = state.copy()
    indices = np.arange(len(state))

    mask = (
        ((indices & (1 << first)) != 0)
        & ((indices & (1 << second)) != 0)
    )
    result[mask] *= -1.0
    return result


def vqe_state(theta, qubits):
    state = np.zeros(1 << qubits)
    state[0] = 1.0
    tape = []
    parameter = 0

    for _ in range(2):
        for qubit in range(qubits):
            tape.append(("ry", qubit, parameter, state))
            state = rotate_y(state, qubit, theta[parameter])
            parameter += 1

        for qubit in range(qubits - 1):
            tape.append(("cz", qubit, qubit + 1, None))
            state = controlled_z(state, qubit, qubit + 1)

    return state, tape


def vqe_objective(theta, energies, qubits):
    state, tape = vqe_state(theta, qubits)
    value = float(np.dot(energies, state * state))
    adjoint = energies * state
    gradient = np.zeros_like(theta)

    for gate, first, second, before in reversed(tape):
        if gate == "cz":
            adjoint = controlled_z(adjoint, first, second)
        else:
            derivative = rotate_y_derivative(
                before, first, theta[second]
            )
            gradient[second] = 2.0 * np.dot(adjoint, derivative)
            adjoint = rotate_y(adjoint, first, -theta[second])

    return value, gradient


def vqe_candidate(pool, fields, coupling):
    if len(pool) == 1:
        return pool[0].copy(), True

    energies = -np.array(
        [score(combo, fields, coupling) for combo in pool]
    )
    width = float(np.ptp(energies))

    if width < 1e-12:
        return pool[0].copy(), False

    # Pomak i skala ne menjaju minimum energije.
    scaled = (energies - energies.min()) / width
    qubits = int(math.log2(len(pool)))
    initial = 0.3 + 0.15 * np.cos(np.arange(2 * qubits))

    result = minimize(
        vqe_objective,
        initial,
        args=(scaled, qubits),
        method="BFGS",
        jac=True,
        options={"gtol": 1e-7, "maxiter": 250},
    )

    state, _ = vqe_state(result.x, qubits)
    _, gradient = vqe_objective(result.x, scaled, qubits)

    if not np.isclose(np.dot(state, state), 1.0, atol=1e-10):
        raise RuntimeError("VQE stanje nije normalizovano.")

    selected = int(np.argmax(state * state))
    converged = bool(np.max(np.abs(gradient)) <= 1e-6)

    return pool[selected].copy(), converged


@njit
def exhaustive_next(fields, coupling, seed):
    n = len(fields)

    best_combo = seed.copy()
    best_score = 0.0

    for i in range(7):
        best_score += fields[seed[i]]
        for j in range(i):
            best_score += coupling[seed[j], seed[i]]

    maximum = -np.inf
    minimum = np.inf
    scaled_sum = 0.0
    visited = 0

    for a in range(n - 6):
        sa = fields[a]

        for b in range(a + 1, n - 5):
            sb = sa + fields[b] + coupling[a, b]

            for c in range(b + 1, n - 4):
                sc = sb + fields[c] + coupling[a, c] + coupling[b, c]

                for d in range(c + 1, n - 3):
                    sd = (
                        sc + fields[d] + coupling[a, d]
                        + coupling[b, d] + coupling[c, d]
                    )

                    for e in range(d + 1, n - 2):
                        se = (
                            sd + fields[e] + coupling[a, e]
                            + coupling[b, e] + coupling[c, e]
                            + coupling[d, e]
                        )

                        for f in range(e + 1, n - 1):
                            sf = (
                                se + fields[f] + coupling[a, f]
                                + coupling[b, f] + coupling[c, f]
                                + coupling[d, f] + coupling[e, f]
                            )

                            for g in range(f + 1, n):
                                value = (
                                    sf + fields[g] + coupling[a, g]
                                    + coupling[b, g] + coupling[c, g]
                                    + coupling[d, g] + coupling[e, g]
                                    + coupling[f, g]
                                )

                                visited += 1

                                if value > maximum:
                                    scaled_sum = (
                                        scaled_sum * math.exp(maximum - value)
                                        + 1.0
                                    )
                                    maximum = value
                                else:
                                    scaled_sum += math.exp(value - maximum)

                                if value < minimum:
                                    minimum = value

                                forbidden = (
                                    e - a == 4
                                    or f - b == 4
                                    or g - c == 4
                                )

                                if not forbidden and value > best_score:
                                    best_score = value
                                    best_combo[0] = a
                                    best_combo[1] = b
                                    best_combo[2] = c
                                    best_combo[3] = d
                                    best_combo[4] = e
                                    best_combo[5] = f
                                    best_combo[6] = g

    log_z = maximum + math.log(scaled_sum)
    return best_combo, best_score, log_z, maximum - minimum, visited


def internal_checks():
    toy = np.array(
        [
            [1, 4, 8], [2, 5, 9], [1, 6, 7], [3, 4, 9],
            [2, 6, 8], [1, 5, 7], [3, 6, 9], [2, 4, 7],
        ],
        dtype=np.int64,
    )

    features = history_features(toy, 9)
    prefix = history_features(toy[:5], 9)

    if not np.allclose(features[:5], prefix, atol=1e-12):
        raise AssertionError("Provera hronologije nije prosla.")

    model = ConditionalIsing(features[:-1], toy[1:] - 1, 0.01)
    theta = 0.05 * np.sin(np.arange(model.size) + 0.3)

    _, analytic = model.value_gradient(theta)
    numerical = np.empty_like(theta)
    step = 1e-5

    for p in range(model.size):
        plus = theta.copy()
        minus = theta.copy()
        plus[p] += step
        minus[p] -= step

        numerical[p] = (
            model.value_gradient(plus)[0]
            - model.value_gradient(minus)[0]
        ) / (2.0 * step)

    if not np.allclose(analytic, numerical, rtol=2e-4, atol=2e-7):
        raise AssertionError(
            "Gradijent nije prosao; razlika="
            f"{np.max(np.abs(analytic - numerical)):.6g}."
        )

    direction = np.cos(np.arange(model.size) + 0.2)
    direction /= np.linalg.norm(direction)

    exact_hvp = model.hessian_product(theta, direction)
    numeric_hvp = (
        model.value_gradient(theta + step * direction)[1]
        - model.value_gradient(theta - step * direction)[1]
    ) / (2.0 * step)

    if not np.allclose(exact_hvp, numeric_hvp, rtol=2e-4, atol=2e-7):
        raise AssertionError("Provera Hesijana nije prosla.")

    # Direktna provera uslovnog gubitka preko skorova kombinacija.
    direct = 0.0

    for t in range(len(toy) - 1):
        fields, coupling = next_energy(theta, features[t])
        target = toy[t + 1] - 1
        observed_score = score(target, fields, coupling)

        for position in range(3):
            remainder = np.delete(target, position)
            candidates = [
                score(np.append(remainder, i), fields, coupling)
                for i in range(9)
                if i not in remainder
            ]
            direct += logsumexp(candidates) - observed_score

    direct /= len(toy) - 1
    unregularized = ConditionalIsing(features[:-1], toy[1:] - 1, 0.0)

    if not np.isclose(
        direct, unregularized.value_gradient(theta)[0], atol=1e-11
    ):
        raise AssertionError("Uslovna normalizacija nije prosla.")

    # Iscrpna pretraga na malom problemu sa sedam izabranih brojeva.
    n = 10
    fields = 0.2 * np.sin(np.arange(n) + 0.4)
    coupling = np.zeros((n, n))

    for i in range(n):
        for j in range(i + 1, n):
            coupling[i, j] = 0.1 * math.cos(i + 2 * j)
            coupling[j, i] = coupling[i, j]

    seed = np.array([0, 1, 2, 3, 5, 6, 7], dtype=np.int64)
    combo, maximum, log_z, _, visited = exhaustive_next(
        fields, coupling, seed
    )

    all_combos = list(combinations(range(n), 7))
    all_scores = np.array(
        [score(row, fields, coupling) for row in all_combos]
    )
    valid_scores = [
        value for row, value in zip(all_combos, all_scores)
        if legal_zero_based(row)
    ]

    if (
        visited != math.comb(n, 7)
        or not legal_zero_based(combo)
        or not np.isclose(maximum, max(valid_scores), atol=1e-11)
        or not np.isclose(log_z, logsumexp(all_scores), atol=1e-11)
    ):
        raise AssertionError("Iscrpna NEXT provera nije prosla.")

    if not np.isclose(np.exp(all_scores - log_z).sum(), 1.0, atol=1e-12):
        raise AssertionError("Normalizacija zajednicke raspodele nije prosla.")

    # Provera RY/CZ simulatora i njegovog gradijenta.
    qubits = 3
    angles = np.linspace(0.2, 0.7, 2 * qubits)
    state, _ = vqe_state(angles, qubits)

    circuit = QuantumCircuit(qubits)
    parameter = 0

    for _ in range(2):
        for qubit in range(qubits):
            circuit.ry(float(angles[parameter]), qubit)
            parameter += 1
        for qubit in range(qubits - 1):
            circuit.cz(qubit, qubit + 1)

    qiskit_state = np.asarray(
        Statevector.from_instruction(circuit).data
    )

    if not np.allclose(state, qiskit_state, atol=1e-12):
        raise AssertionError("Lokalni simulator i Qiskit se razlikuju.")

    energies = np.cos(np.arange(1 << qubits))
    _, analytic_vqe = vqe_objective(angles, energies, qubits)
    numeric_vqe = np.empty_like(angles)

    for p in range(len(angles)):
        plus = angles.copy()
        minus = angles.copy()
        plus[p] += step
        minus[p] -= step
        numeric_vqe[p] = (
            vqe_objective(plus, energies, qubits)[0]
            - vqe_objective(minus, energies, qubits)[0]
        ) / (2.0 * step)

    if not np.allclose(analytic_vqe, numeric_vqe, atol=2e-8, rtol=2e-5):
        raise AssertionError("VQE gradijent nije prosao.")


def run_csv(path):
    draws = read_csv(path)
    features = history_features(draws)
    targets = draws[1:] - 1

    transitions = len(targets)
    train_stop = int(0.70 * transitions)
    valid_stop = int(0.85 * transitions)

    candidates = []

    for regularization in REGULARIZATIONS:
        print(
            f"Ucenje Ising energije: reg={regularization:g}.",
            flush=True,
        )

        try:
            theta = fit(
                features[:train_stop],
                targets[:train_stop],
                regularization,
            )
            validation = evaluate(
                theta,
                features[train_stop:valid_stop],
                targets[train_stop:valid_stop],
            )
            candidates.append((validation, regularization, theta))

        except (RuntimeError, ArithmeticError) as error:
            print(
                f"PROVERA: reg={regularization:g} odbacen: {error}",
                flush=True,
            )

    if not candidates:
        raise RuntimeError("Nijedan kandidat nije prosao provere.")

    validation, regularization, theta = min(
        candidates, key=lambda item: item[0]
    )

    print(
        f"Validacija uslovni NLL: {validation:.6f} | "
        f"reg: {regularization:g}",
        flush=True,
    )

    print("Ucenje modela za test.", flush=True)
    test_theta = fit(
        features[:valid_stop],
        targets[:valid_stop],
        regularization,
        start=theta,
    )

    test_nll = evaluate(
        test_theta,
        features[valid_stop:transitions],
        targets[valid_stop:],
    )
    print(f"Test uslovni NLL: {test_nll:.6f}", flush=True)

    neutral = K * math.log(N - K + 1)
    print(
        f"Test dobitak prema neutralnim uslovima: "
        f"{neutral - test_nll:+.6f}.",
        flush=True,
    )

    if test_nll >= neutral:
        print(
            "PROVERA: model na testu nije nadmasio neutralne uslove.",
            flush=True,
        )

    print("Zavrsno ucenje: svi istorijski prelazi.", flush=True)
    final_theta = fit(
        features[:transitions],
        targets,
        regularization,
        start=test_theta,
    )

    fields, coupling = next_energy(final_theta, features[-1])

    pool = candidate_pool(fields, coupling)
    print(f"Lokalni VQE: {len(pool)} kandidata.", flush=True)

    seed, converged = vqe_candidate(pool, fields, coupling)

    if not converged:
        print(
            "PROVERA: VQE nije konvergirao; "
            "globalni maksimum proverava iscrpna pretraga.",
            flush=True,
        )

    print(
        f"Pretraga NEXT: svih {math.comb(N, K)} kombinacija.",
        flush=True,
    )

    combo, maximum, log_z, spread, visited = exhaustive_next(
        fields, coupling, seed
    )

    if visited != math.comb(N, K):
        raise RuntimeError("Pretraga nije obuhvatila sve kombinacije.")

    if spread < 1e-10:
        raise RuntimeError("Degenerisana raspodela: nema informativnog maksimuma.")

    if not legal_zero_based(combo) or len(set(combo.tolist())) != K:
        raise RuntimeError("Neispravna NEXT kombinacija.")

    checked_score = score(combo, fields, coupling)

    if not np.isclose(checked_score, maximum, rtol=1e-10, atol=1e-9):
        raise RuntimeError("NEXT skor se ne poklapa sa naucenom energijom.")

    if maximum > log_z + 1e-9:
        raise RuntimeError("Neispravan normalizator NEXT raspodele.")

    next_combo = (combo + 1).tolist()
    print(f"NEXT: {next_combo}", flush=True)

    if np.array_equal(np.asarray(next_combo), draws[-1]):
        print(
            "PROVERA: NEXT se poklapa sa poslednjim kolom.",
            flush=True,
        )

    lower = sum(number <= 19 for number in next_combo)
    if lower >= 6 or K - lower >= 6:
        print(
            "PROVERA: najmanje sest brojeva je u istoj polovini opsega.",
            flush=True,
        )

    if DETAILS:
        print(f"NEXT log-verovatnoca: {maximum - log_z:.9f}")
        print(f"Raspon skorova: {spread:.9f}")

    return {
        "path": path,
        "draws": draws,
        "combo": tuple(next_combo),
        "fields": fields,
        "coupling": coupling,
    }


def compare_results(results):
    for i in range(len(results)):
        for j in range(i + 1, len(results)):
            first, second = results[i], results[j]

            if first["combo"] != second["combo"]:
                continue

            print(
                f"PROVERA: isti NEXT za {first['path'].name} "
                f"i {second['path'].name}.",
                flush=True,
            )
            print(
                f"Isti CSV sadrzaj: "
                f"{np.array_equal(first['draws'], second['draws'])}; "
                f"razlika polja: "
                f"{np.linalg.norm(first['fields'] - second['fields']):.6g}; "
                f"razlika veza: "
                f"{np.linalg.norm(first['coupling'] - second['coupling']):.6g}.",
                flush=True,
            )


def main():
    print(
        "Quantum Inverse Ising V1: naucena polja i svih 741 parnih veza.",
        flush=True,
    )
    print(
        "Ucenje energije: klasicno. VQE: lokalna simulacija amplituda.",
        flush=True,
    )
    print(
        "Uslovni NLL je zbir sedam uslova; nije puni NLL sedmorke.",
        flush=True,
    )
    print(
        "NEXT: iscrpno proveren maksimum; najvise cetiri uzastopna broja.",
        flush=True,
    )
    print("Pokretanje internih provera.", flush=True)

    internal_checks()
    print("Interne provere: prosle.", flush=True)

    results = []
    failed = False

    for path in FILES:
        print()
        print(f"CSV: {path.name}", flush=True)

        try:
            results.append(run_csv(path))
        except Exception as error:
            failed = True
            print(f"STOP za ovaj CSV: {error}", flush=True)

    compare_results(results)

    if failed:
        print()
        print(
            "Obrada nije kompletna: neki CSV-ovi nisu prosli provere.",
            flush=True,
        )
        return 1

    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print()
        print("Obrada prekinuta korisnickim zahtevom.", flush=True)
        sys.exit(130)
    except Exception as error:
        print(f"STOP: {error}", flush=True)
        sys.exit(1)



"""
Quantum Inverse Ising V1: naucena polja i svih 741 parnih veza.
Ucenje energije: klasicno. VQE: lokalna simulacija amplituda.
Uslovni NLL je zbir sedam uslova; nije puni NLL sedmorke.
NEXT: iscrpno proveren maksimum; najvise cetiri uzastopna broja.
Pokretanje internih provera.
Interne provere: prosle.

CSV: loto7_4728_k95.csv
Ucenje Ising energije: reg=0.1.
Ucenje Ising energije: reg=0.01.
Ucenje Ising energije: reg=0.001.
Validacija uslovni NLL: 24.500179 | reg: 0.1
Ucenje modela za test.
Test uslovni NLL: 24.507424
Test dobitak prema neutralnim uslovima: -0.031872.
PROVERA: model na testu nije nadmasio neutralne uslove.
Zavrsno ucenje: svi istorijski prelazi.
Lokalni VQE: 64 kandidata.
Pretraga NEXT: svih 15380937 kombinacija.
NEXT: [8, 11, 22, 26, 28, 33, 34]

CSV: loto7_4728_k95_loto_2986.csv
Ucenje Ising energije: reg=0.1.
Ucenje Ising energije: reg=0.01.
Ucenje Ising energije: reg=0.001.
Validacija uslovni NLL: 24.539023 | reg: 0.1
Ucenje modela za test.
Test uslovni NLL: 24.511139
Test dobitak prema neutralnim uslovima: -0.035586.
PROVERA: model na testu nije nadmasio neutralne uslove.
Zavrsno ucenje: svi istorijski prelazi.
Lokalni VQE: 64 kandidata.
Pretraga NEXT: svih 15380937 kombinacija.
NEXT: [8, 11, 15, 16, 22, 28, 33]

CSV: loto7_4728_k95_loto_plus_1742.csv
Ucenje Ising energije: reg=0.1.
Ucenje Ising energije: reg=0.01.
Ucenje Ising energije: reg=0.001.
Validacija uslovni NLL: 24.579423 | reg: 0.1
Ucenje modela za test.
Test uslovni NLL: 24.487504
Test dobitak prema neutralnim uslovima: -0.011951.
PROVERA: model na testu nije nadmasio neutralne uslove.
Zavrsno ucenje: svi istorijski prelazi.
Lokalni VQE: 64 kandidata.
Pretraga NEXT: svih 15380937 kombinacija.
NEXT: [2, 8, 10, 14, 24, 33, 34]
"""



"""
Naučeni QUBO/Ising model cele sedmorke. 

- MIS i knapsack: sadrže pretvaranje problema u Ising Hamiltonijan i VQE optimizaciju. Zajedničko ocenjivanje kombinacije kroz međusobne veze brojeva.
- NEXT: te veze učiti iz istorijskih prelaza. Negativne veze smanjuju skor pojedinih spojeva, bez proizvoljnih zabrana parova. Sam VQE optimizuje zadatu energiju; prediktivni doprinos mora doći iz naučene energije. 

Učenje Ising energije za NEXT. Sam prelazak na VQE, bez novog mehanizma učenja te energije, ne bi bio dovoljan.

V1: Ising energija uči odnose među brojevima iz istorijskih prelaza. 

Uči Ising energiju iz istorijskih prelaza. Lokalni VQE radi nad kandidatima, a završna pretraga proverava globalni NEXT maksimum. 
"""

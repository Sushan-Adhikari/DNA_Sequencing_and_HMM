"""python -m unittest"""
import itertools
import math
import random
import tempfile
import unittest

from gc_regions import Model, compare_with_shuffled, emission, fit, forward, gain, improve, read_fasta, regions, to_bits, viterbi

MODEL = Model((0.3, 0.7), (0.1, 0.2), (0.6, 0.4))


def chance(model, bits, states):
    """The definition: multiply everything along one row of states."""
    p = model.start[states[0]]
    for i, state in enumerate(states):
        if i:
            p *= model.step(states[i - 1], state)
        p *= emission(model, bits[i])[state]
    return p


def make(model, n, seed):
    """Random DNA whose regions are known."""
    rng, state, bits, states = random.Random(seed), 0, [], []
    for _ in range(n):
        states.append(state)
        bits.append(int(rng.random() < model.gc[state]))
        if rng.random() < model.leave[state]:
            state = 1 - state
    return bits, states


class AgainstEveryPossibleRow(unittest.TestCase):
    """For ten bases there are only 1,024 rows of states, so the fast methods can be checked by trying them all."""
    bits = [1, 0, 0, None, 1, 1, 1, 0, 1, 0]
    rows = list(itertools.product((0, 1), repeat=10))

    def test_forward(self):
        self.assertAlmostEqual(forward(MODEL, self.bits)[2], math.log(sum(chance(MODEL, self.bits, r) for r in self.rows)), 10)

    def test_viterbi(self):
        best = max(self.rows, key=lambda r: chance(MODEL, self.bits, r))
        self.assertEqual(viterbi(MODEL, self.bits), list(best))

    def test_baum_welch(self):
        weights = [chance(MODEL, self.bits, r) for r in self.rows]
        in_state = lambda s, keep: sum(w * sum(1 for i, x in enumerate(r) if x == s and keep(i)) for w, r in zip(weights, self.rows))
        better, _ = improve(MODEL, self.bits)
        for s in (0, 1):
            self.assertAlmostEqual(better.gc[s], in_state(s, lambda i: self.bits[i] == 1) / in_state(s, lambda i: self.bits[i] is not None), 10)
            left = sum(w * sum(1 for a, b in zip(r, r[1:]) if a == s and b != s) for w, r in zip(weights, self.rows))
            self.assertAlmostEqual(better.leave[s], left / in_state(s, lambda i: i < 9), 10)


class Learning(unittest.TestCase):
    def test_every_round_is_at_least_as_good(self):
        bits, _ = make(Model((0.35, 0.65), (0.01, 0.01)), 2000, 1)
        model, logs = Model((0.4, 0.6), (0.05, 0.05)), []
        for _ in range(25):
            model, log = improve(model, bits)
            logs.append(log)
        self.assertTrue(all(b >= a - 1e-8 for a, b in zip(logs, logs[1:])))

    def test_finds_known_regions(self):
        truth = Model((0.35, 0.65), (0.003, 0.003))
        bits, states = make(truth, 20000, 7)
        model, _ = fit(bits)
        for s in (0, 1):
            self.assertAlmostEqual(model.gc[s], truth.gc[s], delta=0.03)
        right = sum(a == b for a, b in zip(viterbi(model, bits), states)) / len(states)
        self.assertGreater(right, 0.9)

    def test_does_not_claim_regions_in_random_dna(self):
        rng = random.Random(3)
        noise = [int(rng.random() < 0.45) for _ in range(1500)]
        self.assertGreater(compare_with_shuffled(noise, gain(noise)[0], 19)[1], 0.05)
        real, _ = make(Model((0.3, 0.7), (0.004, 0.004)), 1500, 5)
        self.assertEqual(compare_with_shuffled(real, gain(real)[0], 19)[1], 0.05)

    def test_equal_states_never_learn(self):
        """This was the mistake in the 2024 version."""
        bits, _ = make(Model((0.3, 0.7), (0.01, 0.01)), 2000, 2)
        model = Model((0.5, 0.5), (0.5, 0.5))
        for _ in range(20):
            model, _ = improve(model, bits)
        self.assertAlmostEqual(model.gc[0], model.gc[1], 12)


class Reading(unittest.TestCase):
    def test_small_things(self):
        self.assertEqual(to_bits('ACGTUN'), [0, 1, 1, 0, 0, None])
        self.assertEqual(regions([0, 0, 1, 1, 1, 0]), [(1, 2, 0), (3, 5, 1), (6, 6, 0)])
        with self.assertRaises(ValueError):
            fit([1, 0] * 10)

    def test_fasta(self):
        with tempfile.NamedTemporaryFile('w', suffix='.fasta') as file:
            file.write('>one first gene\nacgt\nAC\n\n>two\nGG\n')
            file.flush()
            self.assertEqual(read_fasta(file.name), {'one': 'ACGTAC', 'two': 'GG'})
        self.assertEqual({n: len(s) > 2000 for n, s in read_fasta('dna_sequences.fasta').items()},
                         {'NM_007294': True, 'NM_000059': True, 'NM_000546': True})


if __name__ == '__main__':
    unittest.main()

"""Finds stretches of DNA with more or less G and C, with a hidden Markov model written from scratch.

    python gc_regions.py                 # the three genes in dna_sequences.fasta
    python gc_regions.py my.fasta --plot regions.png

The model walks along the DNA and is always in one of two hidden states, "GC-poor" or "GC-rich".
In each state a base is G or C with a fixed probability, and at every step the state changes with a small probability.
Nobody tells the model where the regions are or how rich they are: it learns all of it from the sequence.
"""
import argparse
import math
import random
from dataclasses import dataclass


@dataclass
class Model:
    gc: tuple      # chance of G or C in state 0 (poor) and state 1 (rich)
    leave: tuple   # chance to leave state 0 and state 1 at every base
    start: tuple = (0.5, 0.5)

    def step(self, a, b):
        return 1 - self.leave[a] if a == b else self.leave[a]


def read_fasta(path):
    """Returns {name: sequence}."""
    records, name = {}, None
    with open(path) as file:
        for line in map(str.strip, file):
            if line.startswith('>'):
                name = line[1:].split()[0]
                if name in records:
                    raise ValueError(f'{path} contains {name} twice')
                records[name] = []
            elif line:
                if name is None:
                    raise ValueError(f'{path} is not a FASTA file: the first line must start with ">"')
                records[name].append(line.upper())
    return {name: ''.join(parts) for name, parts in records.items()}


def to_bits(sequence):
    """1 for G and C, 0 for A, T and U, None for everything else, for example N (unknown)."""
    return [1 if base in 'GC' else 0 if base in 'ATU' else None for base in sequence]


def emission(model, bit):
    """Chance of a base in both states. An unknown base says nothing, so it is 1 in both."""
    if bit is None:
        return 1.0, 1.0
    return (model.gc[0], model.gc[1]) if bit else (1 - model.gc[0], 1 - model.gc[1])


def forward(model, bits):
    """Chance of being in each state given the bases so far, and the logarithm of the chance of the whole sequence."""
    a00, a01, a10, a11 = model.step(0, 0), model.step(0, 1), model.step(1, 0), model.step(1, 1)
    p, q = model.start
    table, scales, log = [], [], 0.0
    for i, bit in enumerate(bits):
        if i:
            p, q = p * a00 + q * a10, p * a01 + q * a11
        e0, e1 = emission(model, bit)
        p, q = p * e0, q * e1
        total = p + q  # dividing by it at every step keeps the numbers from getting too small for a computer
        p, q = p / total, q / total
        table.append((p, q))
        scales.append(total)
        log += math.log(total)
    return table, scales, log


def improve(model, bits):
    """One round of Baum-Welch: returns a better model and the logarithm of the likelihood of the old one."""
    table, scales, log = forward(model, bits)
    a00, a01, a10, a11 = model.step(0, 0), model.step(0, 1), model.step(1, 0), model.step(1, 1)
    b0 = b1 = 1.0
    known, gc, time, left = [0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]
    for i in range(len(bits) - 1, -1, -1):
        f0, f1 = table[i]
        g0, g1 = f0 * b0, f1 * b1
        total = g0 + g1
        g0, g1 = g0 / total, g1 / total
        if bits[i] is not None:
            known[0] += g0
            known[1] += g1
            if bits[i]:
                gc[0] += g0
                gc[1] += g1
        if i:
            e0, e1 = emission(model, bits[i])
            p0, p1 = table[i - 1]
            x0, x1 = e0 * b0 / scales[i], e1 * b1 / scales[i]
            n0, n1 = a00 * x0 + a01 * x1, a10 * x0 + a11 * x1
            time[0] += p0 * n0
            time[1] += p1 * n1
            left[0] += p0 * a01 * x1
            left[1] += p1 * a10 * x0
            b0, b1 = n0, n1

    def ratio(a, b, old):
        return min(max(a / b, 1e-6), 1 - 1e-6) if b > 1e-9 else old
    return Model(tuple(ratio(gc[s], known[s], model.gc[s]) for s in (0, 1)),
                 tuple(ratio(left[s], time[s], model.leave[s]) for s in (0, 1)), (g0, g1)), log


def fit(bits, rounds=200, tolerance=1e-3):
    """Learns the model. The two states must start different, otherwise they stay the same for ever."""
    known = [b for b in bits if b is not None]
    if len(known) < 100:
        raise ValueError('At least 100 known bases are needed')
    mean = sum(known) / len(known)
    model, before = Model((max(mean - 0.1, 0.02), min(mean + 0.1, 0.98)), (0.01, 0.01)), -math.inf
    for _ in range(rounds):
        better, log = improve(model, bits)
        if log - before < tolerance:
            break
        model, before = better, log
    if model.gc[0] > model.gc[1]:
        model = Model(model.gc[::-1], model.leave[::-1], model.start[::-1])
    return model, forward(model, bits)[2]


def viterbi(model, bits):
    """The most likely row of states."""
    log = [[math.log(model.step(a, b)) for b in (0, 1)] for a in (0, 1)]
    score = [math.log(max(model.start[s], 1e-300)) + math.log(emission(model, bits[0])[s]) for s in (0, 1)]
    back = []
    for bit in bits[1:]:
        e = emission(model, bit)
        origin = [0 if score[0] + log[0][s] >= score[1] + log[1][s] else 1 for s in (0, 1)]
        score = [score[origin[s]] + log[origin[s]][s] + math.log(e[s]) for s in (0, 1)]
        back.append(origin)
    states = [0 if score[0] >= score[1] else 1]
    for origin in reversed(back):
        states.append(origin[states[-1]])
    return states[::-1]


def regions(states):
    """[(first base, last base, state)], counted from 1."""
    found, first = [], 0
    for i in range(1, len(states) + 1):
        if i == len(states) or states[i] != states[first]:
            found.append((first + 1, i, states[first]))
            first = i
    return found


def gain(bits):
    """How much better two states explain the sequence than one, as a difference of log-likelihoods."""
    known = [b for b in bits if b is not None]
    n, k = len(known), sum(known)
    one = sum(x * math.log(x / n) for x in (k, n - k) if x)
    model, two = fit(bits)
    return two - one, model


def compare_with_shuffled(bits, observed, shuffles, seed=1):
    """Two states always fit a little better. So the same is done with the bases in random order,
    where there are no real regions. Returns the best gain by chance and the p-value."""
    rng = random.Random(seed)
    chance = []
    for _ in range(shuffles):
        mixed = bits[:]
        rng.shuffle(mixed)
        chance.append(gain(mixed)[0])
    return max(chance), (1 + sum(c >= observed for c in chance)) / (1 + shuffles)


def plot(results, path, window=200):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    longest = max(len(bits) for _, bits, _, _ in results)
    fig, axes = plt.subplots(len(results), 1, figsize=(10, 2.3 * len(results)), sharex=True, sharey=True, squeeze=False)
    for ax, (name, bits, model, states) in zip(axes[:, 0], results):
        for first, last, state in regions(states):
            if state:
                ax.axvspan(first, last, color='#ffd98a', linewidth=0)
        x = range(window // 2, len(bits) - window // 2, 10)
        y = []
        for i in x:
            part = [b for b in bits[i - window // 2:i + window // 2] if b is not None]
            y.append(100 * sum(part) / len(part) if part else math.nan)
        ax.plot(x, y, color='#1d4e6b', linewidth=1.5)
        ax.set_title(name, loc='left', fontsize=11)
        ax.set_ylabel('G and C, %')
        ax.set_xlim(0, longest)
        ax.spines[['top', 'right']].set_visible(False)
    axes[-1, 0].set_xlabel(f'Position in the transcript (line: mean of {window} bases, yellow: GC-rich region found by the model)')
    fig.tight_layout()
    fig.savefig(path, dpi=130)


NAMES = {'NM_007294': 'BRCA1', 'NM_000059': 'BRCA2', 'NM_000546': 'TP53'}


def main():
    parser = argparse.ArgumentParser(description='Finds GC-rich and GC-poor regions in DNA')
    parser.add_argument('fasta', nargs='?', default='dna_sequences.fasta')
    parser.add_argument('--shuffles', type=int, default=99, help='random comparisons for each sequence (0: none)')
    parser.add_argument('--plot', metavar='PNG', help='save a picture (needs matplotlib)')
    args = parser.parse_args()
    results = []
    for name, sequence in read_fasta(args.fasta).items():
        bits = to_bits(sequence)
        difference, model = gain(bits)
        states = viterbi(model, bits)
        label = f'{NAMES[name]} ({name})' if name in NAMES else name
        results.append((label, bits, model, states))
        known = [b for b in bits if b is not None]
        print(f'\n{label}: {len(bits)} bases, {100 * sum(known) / len(known):.1f}% G and C')
        print(f'  poor state {100 * model.gc[0]:.1f}%, rich state {100 * model.gc[1]:.1f}%, gain {difference:.1f}')
        if args.shuffles:
            best, p = compare_with_shuffled(bits, difference, args.shuffles)
            print(f'  best gain in {args.shuffles} shuffled copies {best:.1f}, p = {p:.2f}')
        for first, last, state in regions(states):
            part = [b for b in bits[first - 1:last] if b is not None]
            if part:
                print(f'  {first:>6} to {last:>6}  {"rich" if state else "poor"}  {100 * sum(part) / len(part):.1f}%')
    if args.plot:
        plot(results, args.plot)


if __name__ == '__main__':
    main()

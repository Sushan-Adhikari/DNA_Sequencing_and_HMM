# Regions in DNA with a hidden Markov model

This program reads the DNA of a gene and finds the stretches that have more or less G and C than the rest. The hidden Markov model is written from scratch in plain Python, in one file.

![Share of G and C along BRCA1, BRCA2 and TP53, with the regions the model found](results/regions.png)

> It says nothing about disease. The first version of this project claimed to, and [that was wrong](#what-was-wrong-in-2024).

## Run it

You need Python 3.9 or newer. There is nothing to install, only the picture needs matplotlib.

```sh
git clone https://github.com/Sushan-Adhikari/DNA_Sequencing_and_HMM
cd DNA_Sequencing_and_HMM
python3 gc_regions.py                          # BRCA1, BRCA2 and TP53, about 3 minutes
python3 gc_regions.py --shuffles 0             # the same without the check, a few seconds
python3 gc_regions.py my.fasta --plot my.png   # your own file
```

## What it finds

| Gene | Bases | G and C | GC-poor state | GC-rich state | p |
|---|---:|---:|---:|---:|---:|
| BRCA1 | 7,088 | 41.8% | 39.8% | 54.2% | 0.01 |
| BRCA2 | 11,954 | 36.2% | 35.1% | 56.6% | 0.01 |
| TP53 | 2,512 | 53.4% | 36.8% | 57.2% | 0.01 |

BRCA1 and BRCA2 start with a short GC-rich part (64%), then comes a long poor part with one or two rich islands. TP53 is mostly rich. All regions are in [`results/regions.txt`](results/regions.txt). The tests on GitHub run the program again and compare every number with this file.

**What p means.** A model with two states always fits a little better than one with a single state, even if there are no regions. So the program puts the bases in random order 99 times and does everything again. In all three genes the real order gave a clearer result than all 99 random ones, which makes p = 1/100.

## How it works

```mermaid
flowchart LR
  subgraph hidden["Hidden: which region are we in?"]
    P(("GC-poor")) -- "small chance" --> R(("GC-rich"))
    R -- "small chance" --> P
    P --> P
    R --> R
  end
  P -. "G or C less often" .-> D["What we see: A C G T ..."]
  R -. "G or C more often" .-> D
```

1. **Baum-Welch** learns the four chances in the picture from the sequence alone. It goes through the DNA forwards and backwards and improves the numbers until they stay the same.
2. **Viterbi** finds the most likely row of states, and with it the regions.
3. **Shuffling** checks that the regions are not only chance.

The [tests](test_gc_regions.py) compare both methods with the plain definition, by trying all 1,024 rows of states for ten bases. They also make random DNA with known regions and check that the model finds them again, and that it does not report regions where there are none.

```sh
python3 -m unittest
```

## What was wrong in 2024

The first version from August 2024 is in [`legacy/`](legacy) and under the tag `original-2024`. It used the same idea, but called the three states “Healthy”, “At Risk” and “Diseased”. It had two mistakes that are worth knowing:

- **It tested itself against its own answers.** There were no real labels, so the predictions were used as the truth. The result was always 100%.
- **It could not learn.** All states started with the same numbers. Then every round treats them the same, and they stay equal for ever. One of the tests now shows this.

Also, the G and C content of one reference gene is the same for everybody, so it cannot tell who is at risk.

## Limits

- The files are transcripts (mRNA) and not whole genes, so there are no introns.
- Two states are a simplification. Real DNA has more than two levels.
- Shuffling single bases also destroys short patterns such as repeats. A small p says that the bases are not in random order. It does not say why.

The sequences are from [NCBI RefSeq](https://www.ncbi.nlm.nih.gov/refseq/): NM_007294, NM_000059 and NM_000546. Code: [MIT](LICENSE).

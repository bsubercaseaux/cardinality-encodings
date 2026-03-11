# Cardinality Encodings

Code associated with the submission "Near-Optimal Encodings of Cardinality Constraints" 
by Andrew Krapivin, Benjamin Przybocki, and Bernardo Subercaseaux.


This repository requires the PySAT (https://pysathq.github.io/) library installed.

## Counts

For `k=2`

```bash
python3 experiments.py -k 2 --counts --dgc-k2-family sperner
python3 experiments.py -k 2 --counts --dgc-k2-family pair
python3 experiments.py -k 2 --counts --dgc-k2-family both
```

## Single AMk

```bash
python3 experiments.py -k 2 --single-amk
```

# Tests

Run the test suite from this directory:

```bash
python3 tests.py -v
```

This runs the fast default contract suite for AMk encoders.

To run the deeper/exhaustive suite (includes heavier encoders and larger bounds):

```bash
python3 tests.py --full -v
```

During execution, tests print partial progress by encoder and phase.
To silence these intermediate logs:

```bash
python3 tests.py --no-progress -v
```

Each SAT query also writes the exact formula being checked to:

`last_test.cnf`

The dumped file includes the current assumptions as unit clauses and a comment line
with context (encoder/phase/indices), so it can be replayed with external tools.

What the tests check:

1. Exhaustive small-case correctness:
Every assignment to input literals is checked against the expected `AtMostK` semantics.
2. Partial-assignment behavior:
Random partial assignments are checked to ensure `> k` forced-true literals are UNSAT.
3. Composability with shared `IDPool`:
Two independent AMk constraints encoded with the same pool must not interfere.

One can also validate a single abstract encoder programmatically:

```python
from tests import check_encoder_contract
check_encoder_contract(my_encoder, "my_encoder")
```

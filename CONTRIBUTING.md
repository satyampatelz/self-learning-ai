# Contributing

## Run the tests

```bash
python3 -m unittest discover -s tests -v
```

The full suite takes several minutes: it trains real policies and
runs held-out benchmarks, it does not mock them.

## Benchmarks

```bash
python3 -m selflearn.cli test        # fresh vs trained, held-out
python3 -m selflearn.cli robustness  # 5-seed cross-check
python3 -m selflearn.cli status      # generation + every held-out set
```

## Rules this project keeps

1. **Honest numbers.** Every score in the README comes from a run of
   the commands above. If a change makes a number worse, the worse
   number goes in the README too.
2. **Held-out means held-out.** Training, validation and held-out
   splits use different seeds and disjoint parameter ranges. Never
   tune on held-out tasks.
3. **The gate decides.** A new policy generation is kept only if
   validation improves with no per-set regression; otherwise it is
   rolled back. Do not bypass the gate to ship a generation.
4. **No filler.** Every commit changes behaviour, tests, docs or
   results in a way a reader can verify.

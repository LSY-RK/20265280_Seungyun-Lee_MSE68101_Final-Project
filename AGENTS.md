# OER benchmark

- Run `python reproduce.py` for the full benchmark and `python -m unittest test_no_peeking` for the leakage regression test.
- Keep seeds 0–19 and use the same initial 10 measurements for each policy within a seed. Both the 50-query checkpoint and the 100-query budget count these initial observations.
- Keep random selection without replacement as the baseline for the sequential benchmark. Keep fixed κ = 2 as the main baseline for the batch benchmark.
- Use observed labels only in the acquisition loop. For a batch, select all 10 candidates before revealing their labels.
- Keep input and output paths relative to the repository. Document parameter changes and preserve the original published CSV.

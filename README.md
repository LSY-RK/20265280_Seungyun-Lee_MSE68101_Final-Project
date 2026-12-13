# GP-UCB for OER catalyst screening

I used 4,030 published Ni–Pd–Pt–Ru OER measurements to test whether GP-UCB can find active catalysts sooner than random search. For each of the 20 seeds, both methods started with the same 10 compositions. I also compared fixed and mixed exploration weights in a separate benchmark that selected 10 candidates at a time.

## Run

Open PowerShell in the project folder and run:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest test_no_peeking
.\.venv\Scripts\python.exe reproduce.py
```

The benchmark uses seeds 0–19 from `config.py` and writes its outputs to `results/`.

## Expected results

After 50 queries, the best current density found by GP-UCB averaged 6.68 ± 0.95 mA cm⁻² across the 20 seeds, compared with 5.03 ± 1.70 mA cm⁻² for random search. By 100 queries, GP-UCB had found the highest measured current density in all 20 runs, while random search found it in one run. The reported spread is the sample standard deviation.

## Data and AI assistance

The source and license for the OER measurements are listed in [data/README.md](data/README.md).

I used ChatGPT to help write the benchmark scripts and a test that checks whether hidden measurements affect the first recommendations. I also used it to generate plots. I ran the benchmark in VS Code and replotted the results in Origin for the presentation.
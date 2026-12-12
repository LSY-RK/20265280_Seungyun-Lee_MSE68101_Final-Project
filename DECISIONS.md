# Benchmark decisions
**Why I used published OER data**
The OER dataset gives me 4,030 measured Ni–Pd–Pt–Ru candidates to run the search against. The model sees each candidate’s composition, and the benchmark returns its measured current density only after that candidate is selected. This lets me compare search strategies at the same measurement budget. The comparison applies to this measured OER pool.

**Why I paired the sequential runs**
Each of the 20 seeds gives GP-UCB and random search the same 10 starting rows. I used the same start so a lucky initial sample would benefit both methods equally. After that, GP-UCB selects one row at a time with κ = 2 and refits after each observation. Random search continues through the seeded order without replacement. I recorded results at 50 and 100 queries within the same run, counting the initial 10 in both totals.

**What the batch comparison tests**
In a batch of 10, the model picks all 10 candidates before it sees any of their measurements. I wanted to see whether giving some picks more weight on uncertainty would help the batch find good candidates earlier. The mixed policy takes seven picks at κ = 5 and three at κ = 0.1. The main baseline uses κ = 2 for all ten, and I also included fixed κ = 5 and κ = 0.1 for comparison. I ran the policies both without a spacing rule and with the same Euclidean distance cutoff of 0.05 between candidates in a batch, using composition fractions.

**How I read the results**
I tracked the best current density found so far and its sample standard deviation across seeds. The pool’s 95th percentile shows how soon each method finds a strong candidate. The exact pool maximum is a separate, stricter endpoint. If a run had yet to reach the top 5% by query 50, I counted it as unreached at that checkpoint and treated its first-hit time as right-censored.
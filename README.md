# LP vs IP proximity

AM 205 final project, Ved Pant and Brandon Mendoza.

We draw random linear programs, solve each one as an LP and as an IP, and
measure how far the LP optimum is from the nearest optimal integer point. We
also record how often each outcome happens (infeasible, unbounded, multiple
optima), since that is a result in itself.

## The problem

    LP:  maximize c^T x  subject to  A x <= b,  x real (free)
    IP:  the same problem with x integer

A is m by n. Entries of A, b and c are drawn independently and uniformly from
[-k_A, k_A], [-k_b, k_b] and [-k_c, k_c], either from the interval (floats) or
from the integers in it. Nothing is conditioned or constructed to make a draw
behave well.

## What happens to each draw

1. Check LP feasibility, then solve the LP (dual simplex, so x* is a vertex).
   Outcomes: `lp_infeasible`, `lp_unbounded`, or an optimum.
2. Check whether the LP optimum is unique by maximizing and minimizing each
   coordinate over the optimal set (2n LPs). Not unique: `lp_multiple`, and the
   IP is not attempted.
3. Record vertex properties: tight constraints, degeneracy, cond(B), whether x*
   is already integral.
4. Check IP feasibility, then solve the IP. Outcome `ip_infeasible`, or an
   optimum, which is `ip_unique` or `ip_multiple` (checked with 2n IPs).
5. Find the optimal integer point z* nearest to x* in the infinity norm (one
   more IP) and record the distances, rounding results and integrality gap.
6. Recheck every integer point returned by the solver in exact rational
   arithmetic.

The run stops once `TARGET_BOTH_OPTIMAL` draws reach step 5, or after
`MAX_DRAWS` draws. Every draw is written to the CSV whatever its outcome.

## Files

- `simulate.py`: settings at the top, then the whole pipeline. Run it to create
  `results/run_<date>_<time>/` with `output.csv` and `settings.json`.
- `visualize.py`: turns a run folder into `report.html`, with a section per
  column explaining what it measures and showing its results.
- `columns.py`: the description of every CSV column, used by the report.
- `validate.py`: checks to run before trusting any output (hand examples, brute
  force at n = 2 and 3, and the m = n bounded rate of 2^(-n)).
- `results/`: one folder per run.

## Running

    pip install -r requirements.txt
    python validate.py
    python simulate.py
    python visualize.py              # report for the most recent run

Any draw can be regenerated exactly: draw i uses `numpy.random.default_rng([SEED, i])`,
and A, b, c are drawn in that order.

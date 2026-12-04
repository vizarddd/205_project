"""
Checks to run before trusting any simulation output.

1. Hand-built examples with known answers (the three worked examples, plus one
   case for each LP and IP outcome).
2. Brute force: for n = 2 and 3, random instances with a box added so the
   region is bounded. Every integer point in the box is enumerated and checked
   in exact arithmetic, giving the IP status, optimal value, uniqueness and the
   nearest-optimum distance independently of the solver.
3. The m = n bounded rate. With m = n, symmetric entries and c independent of A,
   the LP is always feasible and is bounded with probability exactly 2^(-n).
5. Delta(A): exact subdeterminant routine against hand values, a totally
   unimodular matrix (Delta = 1) and floating-point determinants on random
   small integer matrices. The brute-force instances with integer A also
   check the n * Delta bound against the enumerated nearest distance.
4. The two LP uniqueness tests (duals at a nondegenerate vertex, coordinate
   ranges otherwise) agree wherever both can be applied. The range test works
   with a small tolerance on the objective, so it cannot separate a true tie
   from a near-tie (smallest relative dual below about 10^(-3)); those near-ties
   are counted and reported but not compared.

Usage: python validate.py      (exits with status 1 if any check fails)
"""

import itertools
import sys
from fractions import Fraction

import numpy as np
from scipy.optimize import linprog

import simulate as S

failures = []


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
    if not ok:
        failures.append(name)


def arr(x):
    return np.array(x, dtype=float)


# ---------------------------------------------------------------------------
# 1. Hand-built examples
# ---------------------------------------------------------------------------

def hand_examples():
    print("1. Hand-built examples")
    cases = [
        # name, A, b, c, expected outcome, expected x*, expected dist_inf
        ("worked example 1 (integral vertex)",
         [[1, 0], [0, 1], [-1, 0], [0, -1]], [3, 2, 0, 0], [1, 1], "ip_unique", [3, 2], 0.0),
        ("worked example 2 (IP ties, nearest is (2,2))",
         [[2, 1], [1, 2], [-1, 0], [0, -1]], [7, 7, 0, 0], [1, 1], "ip_multiple", [7 / 3, 7 / 3], 1 / 3),
        ("worked example 3 (rounding fails, distance 3)",
         [[0, 4], [1, -4]], [3, 9], [1, -2], "ip_unique", [12, 0.75], 3.0),
        ("LP infeasible", [[1, 0], [-1, 0], [0, 1], [0, -1]], [0, -1, 1, 1], [1, 1], "lp_infeasible", None, None),
        ("LP unbounded", [[-1, 0], [0, 1], [0, -1]], [0, 1, 1], [1, 0], "lp_unbounded", None, None),
        ("LP multiple optima (c parallel to a facet)",
         [[1, 1], [-1, 0], [0, -1]], [4, 0, 0], [1, 1], "lp_multiple", None, None),
        ("LP multiple optima (rank-deficient strip)", [[1, 1], [-1, -1]], [4, 0], [1, 1], "lp_multiple", None, None),
        ("LP multiple optima (c = 0)", [[1, 0], [0, 1], [-1, 0], [0, -1]], [1, 1, 1, 1], [0, 0],
         "lp_multiple", None, None),
        ("IP infeasible (0.2 <= x1 <= 0.8)", [[1, 0], [-1, 0], [0, 1], [0, -1]], [0.8, -0.2, 1, 0], [1, 1],
         "ip_infeasible", [0.8, 1], None),
    ]
    for name, A, b, c, outcome, xs, d in cases:
        r = S.safe_run_draw(arr(A), arr(b), arr(c))
        ok = r["outcome"] == outcome
        detail = f"got {r['outcome']}"
        if ok and xs is not None:
            x = arr(r["x_star"].split())
            ok = np.allclose(x, xs, atol=1e-9)
            detail += f", x* = {np.round(x, 6).tolist()}"
        if ok and d is not None:
            ok = abs(r["dist_inf"] - d) < 1e-9
            detail += f", dist = {r['dist_inf']:.6f}"
        check(name, ok, detail)


# ---------------------------------------------------------------------------
# 2. Brute force
# ---------------------------------------------------------------------------

def brute_force(n_values=(2, 3), per_setting=300, U=6):
    print(f"2. Brute force against full enumeration of the box [-{U}, {U}]^n")
    seen = {}
    for n in n_values:
        for integer in (True, False):
            mode = "integer" if integer else "float"
            bad = []
            for i in range(per_setting):
                rng = np.random.default_rng([999, n, int(integer), i])
                A, b, c = S.generate(rng, n, 2 * n, 3, 8, 3, integer, integer, integer)
                # add the box -U <= x_j <= U so every integer point can be enumerated
                A = np.vstack([A, np.eye(n), -np.eye(n)])
                b = np.concatenate([b, np.full(2 * n, float(U))])
                r = S.safe_run_draw(A, b, c)
                out = r["outcome"]
                seen[out] = seen.get(out, 0) + 1

                # LP: compare against scipy's LP status and value
                ref = linprog(-c, A_ub=A, b_ub=b, bounds=[(None, None)] * n, method="highs")
                if ref.status == 2 and out != "lp_infeasible":
                    bad.append((i, "LP should be infeasible", out))
                    continue
                if ref.status == 0 and out == "lp_infeasible":
                    bad.append((i, "LP should be feasible", out))
                    continue
                if out in ("lp_infeasible", "lp_multiple", "solver_error"):
                    if out == "solver_error":
                        bad.append((i, "solver error", r.get("error")))
                    continue
                if abs(r["lp_value"] - (-ref.fun)) > 1e-7 * (1 + abs(ref.fun)):
                    bad.append((i, "LP value", r["lp_value"], -ref.fun))
                    continue

                # IP by enumeration, exact feasibility
                Af = [[Fraction(float(v)) for v in row] for row in A]
                bf = [Fraction(float(v)) for v in b]
                feas = [z for z in itertools.product(range(-U, U + 1), repeat=n)
                        if all(sum(a * zj for a, zj in zip(row, z)) <= bi for row, bi in zip(Af, bf))]
                if not feas:
                    if out != "ip_infeasible":
                        bad.append((i, "IP should be infeasible", out))
                    continue
                vals = np.array([c @ np.array(z) for z in feas])
                w = vals.max()
                opt = [np.array(z) for z, v in zip(feas, vals) if v >= w - S.opt_slack(w)]
                x = arr(r["x_star"].split())
                d = min(np.max(np.abs(z - x)) for z in opt)
                want = "ip_unique" if len(opt) == 1 else "ip_multiple"
                if out != want:
                    bad.append((i, "IP outcome", out, want))
                elif abs(r["ip_value"] - w) > 1e-7 * (1 + abs(w)):
                    bad.append((i, "IP value", r["ip_value"], w))
                elif abs(r["dist_inf"] - d) > 1e-7:
                    bad.append((i, "nearest distance", r["dist_inf"], d))
                elif r["exact_check_failed"]:
                    bad.append((i, "exact check failed"))
                elif integer and not (d <= n * S.max_subdeterminant(A) + 1e-9):
                    bad.append((i, "n * Delta bound violated by enumerated distance", d))
                elif integer and r["bound_holds"] is not True:
                    bad.append((i, "bound_holds column wrong", r["bound_holds"]))
            check(f"n = {n}, {mode} data, {per_setting} instances", not bad,
                  f"{len(bad)} mismatches" + (f", first: {bad[0]}" if bad else ""))
    print("  outcomes exercised:", dict(sorted(seen.items())))
    for o in ("lp_infeasible", "lp_multiple", "ip_infeasible", "ip_unique", "ip_multiple"):
        check(f"brute force exercised outcome {o}", seen.get(o, 0) > 0, f"{seen.get(o, 0)} instances")


# ---------------------------------------------------------------------------
# 3. The m = n bounded rate
# ---------------------------------------------------------------------------

def square_rate(n_values=(3, 4, 5), draws=4000):
    print(f"3. m = n: the LP should always be feasible and bounded with probability 2^(-n) ({draws} draws each)")
    for n in n_values:
        outs = []
        for i in range(draws):
            rng = np.random.default_rng([777, n, i])
            A, b, c = S.generate(rng, n, n, 100, 1000, 100, False, False, False)
            outs.append(S.safe_run_draw(A, b, c, lp_only=True)["outcome"])
        outs = np.array(outs)
        p = 2.0 ** (-n)
        bounded = np.mean(outs != "lp_unbounded")
        se = np.sqrt(p * (1 - p) / draws)
        check(f"n = {n}: never infeasible", not np.any(outs == "lp_infeasible"))
        check(f"n = {n}: bounded rate {bounded:.4f} vs 2^(-{n}) = {p:.4f}", abs(bounded - p) < 3 * se,
              f"difference {abs(bounded - p) / se:.1f} standard errors")


# ---------------------------------------------------------------------------
# 4. The two uniqueness tests agree
# ---------------------------------------------------------------------------

def uniqueness_agree(per_setting=500):
    print("4. LP uniqueness: dual test vs coordinate-range test on nondegenerate vertices")
    for integer, k in ((True, 3), (False, 100)):
        both, disagree, multiple, near = 0, [], 0, 0
        for i in range(per_setting):
            rng = np.random.default_rng([555, int(integer), i])
            n = 2 + i % 3
            A, b, c = S.generate(rng, n, 2 * n, k, 10 * k, k, integer, integer, integer)
            r = S.safe_run_draw(A, b, c, lp_only=True)
            if r.get("uniqueness_method") != "duals":
                continue
            if 0 < r["lp_min_dual_rel"] < 1e-3:
                near += 1
                continue
            v = r["lp_value"]
            x = arr(r["x_star"].split())
            A_opt, b_opt = S.with_objective_row(A, b, c, v)
            ranges = S.coordinate_ranges(A_opt, b_opt, np.zeros(n, dtype=bool))
            by_ranges = bool(np.all(ranges < S.UNIQUE_TOL * (1 + np.max(np.abs(x)))))
            by_duals = r["outcome"] != "lp_multiple"
            both += 1
            multiple += not by_duals
            if by_ranges != by_duals:
                disagree.append((i, by_duals, by_ranges, r["lp_min_dual_rel"]))
        mode = "integer" if integer else "float"
        check(f"{mode} data: {both} nondegenerate vertices ({multiple} with multiple optima)", not disagree,
              f"{len(disagree)} disagreements, {near} near-ties not compared"
              + (f", first: {disagree[0]}" if disagree else ""))


# ---------------------------------------------------------------------------
# 5. Delta(A)
# ---------------------------------------------------------------------------

def delta_checks(trials=300):
    print("5. Delta(A), the largest absolute subdeterminant")
    check("worked example 3: Delta = 4", S.max_subdeterminant([[0, 4], [1, -4]]) == 4)
    check("worked example 2: Delta = 3", S.max_subdeterminant([[2, 1], [1, 2], [-1, 0], [0, -1]]) == 3)
    # interval matrix (consecutive ones in each row) is totally unimodular
    tu = [[1, 1, 0, 0], [0, 1, 1, 1], [1, 1, 1, 0], [0, 0, 1, 1], [1, 1, 1, 1], [0, 1, 0, 0]]
    check("interval matrix (totally unimodular): Delta = 1", S.max_subdeterminant(tu) == 1)
    check("diagonal diag(2, 3, 5): Delta = 30", S.max_subdeterminant(np.diag([2, 3, 5])) == 30)
    rng = np.random.default_rng(42)
    bad = 0
    for _ in range(trials):
        m, n = rng.integers(2, 7), rng.integers(2, 5)
        A = rng.integers(-3, 4, (m, n))
        ref = max(abs(round(np.linalg.det(A[np.ix_(r, c)])))
                  for k in range(1, min(m, n) + 1)
                  for r in itertools.combinations(range(m), k)
                  for c in itertools.combinations(range(n), k))
        bad += S.max_subdeterminant(A) != ref
    check(f"{trials} random small integer matrices match floating-point determinants", bad == 0, f"{bad} mismatches")


if __name__ == "__main__":
    delta_checks()
    hand_examples()
    brute_force()
    square_rate()
    uniqueness_agree()
    print()
    if failures:
        print(f"{len(failures)} check(s) FAILED:")
        for f in failures:
            print("  -", f)
        sys.exit(1)
    print("All checks passed.")

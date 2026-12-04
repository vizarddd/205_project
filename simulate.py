"""
LP vs IP proximity simulation (AM 205 final project, Ved Pant and Brandon Mendoza).

For each random draw of (A, b, c) we look at

    LP:  maximize c^T x  subject to  A x <= b,  x real (free)
    IP:  the same problem with x integer

classify what happened (infeasible, unbounded, unique or multiple optima), and,
when both problems have an optimum, measure how far the LP optimum x* is from
the nearest optimal integer point z*.

Every draw is written to the CSV, whatever its outcome. The run stops once
TARGET_BOTH_OPTIMAL draws have both a unique LP optimum and an IP optimum, or
after MAX_DRAWS draws, whichever comes first.

Usage:  python simulate.py
Output: results/run_<date>_<time>/output.csv and settings.json
"""

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

N = 4                      # number of variables


def m_of_n(n):
    """Number of constraints as a function of n."""
    return 2 * n


K_A = 2                    # A entries drawn from [-K_A, K_A]
K_B = 20                   # b entries drawn from [-K_B, K_B]
K_C = 10                   # c entries drawn from [-K_C, K_C]

A_INTEGER = True           # True: uniform on the integers {-k, ..., k}
B_INTEGER = False          # False: uniform on the interval [-k, k]
C_INTEGER = False

TARGET_BOTH_OPTIMAL = 1000 # stop after this many draws with LP unique + IP optimal
MAX_DRAWS = 200_000        # hard cap on total draws
SEED = 205                 # draw i uses the random generator seeded with (SEED, i)

# Numerical tolerances
SOLVER_TOL = 1e-9          # HiGHS primal, dual and MIP feasibility tolerances
OPT_TOL = 1e-9             # a point counts as optimal if its objective is within
                           #   OPT_TOL * max(1, |optimal value|) of the optimum
DUAL_TOL = 1e-9            # nondegenerate vertex: LP optimum is unique if every dual
                           #   y_i = (B^(-T) c)_i exceeds DUAL_TOL * max_i |y_i|
UNIQUE_TOL = 1e-6          # degenerate vertex (or no vertex): LP optimum is unique if
                           #   every coordinate's range over the optimal set is below
                           #   UNIQUE_TOL * (1 + ||x*||_inf)
TIGHT_TOL = 1e-9           # constraint i is tight if |b_i - a_i x*| is below
                           #   TIGHT_TOL * (1 + |b_i| + ||a_i||_1 * ||x*||_inf)
INT_TOL = 1e-9             # x*_j counts as an integer if within INT_TOL * (1 + |x*_j|)

PROGRESS_EVERY = 1000      # print a progress line every this many draws

# ---------------------------------------------------------------------------

import csv
import itertools
import json
import os
import time
from datetime import datetime
from fractions import Fraction

import highspy
import numpy as np

INF = highspy.kHighsInf

# Outcome labels, in pipeline order
OUTCOMES = [
    "lp_infeasible",   # no real x satisfies A x <= b
    "lp_unbounded",    # LP objective can be made arbitrarily large
    "lp_multiple",     # LP has an optimum but it is not unique (IP not attempted)
    "ip_infeasible",   # LP optimum unique, but no integer point satisfies A x <= b
    "ip_unique",       # LP optimum unique, IP has exactly one optimal point
    "ip_multiple",     # LP optimum unique, IP has more than one optimal point
    "solver_error",    # a solver returned an unexpected status
]
BOTH_OPTIMAL = ("ip_unique", "ip_multiple")


# ---------------------------------------------------------------------------
# Random generation
# ---------------------------------------------------------------------------

def _draw(rng, k, size, integer):
    if integer:
        return rng.integers(-int(k), int(k), size=size, endpoint=True).astype(float)
    return rng.uniform(-k, k, size=size)


def generate(rng, n, m, k_A, k_b, k_c, A_int, b_int, c_int):
    """Draw A (m by n), b (m), c (n) independently, in that order."""
    A = _draw(rng, k_A, (m, n), A_int)
    b = _draw(rng, k_b, m, b_int)
    c = _draw(rng, k_c, n, c_int)
    return A, b, c


# ---------------------------------------------------------------------------
# Solver wrapper
# ---------------------------------------------------------------------------

class SolverError(Exception):
    pass


# If HiGHS returns an unexpected status (it occasionally reports "Unknown" on a
# well-posed problem), the solve is retried with the next strategy in the list.
# Retries are counted per draw in the solver_retries column.
LP_STRATEGIES = [
    {"solver": "simplex"},                              # dual simplex (default)
    {"solver": "simplex", "simplex_strategy": 4},       # primal simplex
    {"solver": "ipm", "run_crossover": "on"},           # interior point, crossed over to a vertex
]
MIP_STRATEGIES = [{}, {"presolve": "off"}]
_retries = [0]


def solve(cost, A, b, integer, maximize, col_lower=None, col_upper=None):
    """
    Solve  max/min cost^T x  subject to  A x <= b,  col_lower <= x <= col_upper.
    integer: boolean array, which columns must be integer.
    Returns (status, x, objective) with status in {"optimal", "infeasible", "unbounded"}.
    """
    A = np.asarray(A, dtype=float)
    m, n = A.shape
    integer = np.asarray(integer, dtype=bool)
    lp = highspy.HighsLp()
    lp.num_col_ = n
    lp.num_row_ = m
    lp.col_cost_ = np.asarray(cost, dtype=float)
    lp.col_lower_ = np.full(n, -INF) if col_lower is None else np.asarray(col_lower, dtype=float)
    lp.col_upper_ = np.full(n, INF) if col_upper is None else np.asarray(col_upper, dtype=float)
    lp.row_lower_ = np.full(m, -INF)
    lp.row_upper_ = np.asarray(b, dtype=float)
    lp.sense_ = highspy.ObjSense.kMaximize if maximize else highspy.ObjSense.kMinimize
    lp.a_matrix_.format_ = highspy.MatrixFormat.kRowwise
    lp.a_matrix_.start_ = np.arange(0, m * n + 1, n)
    lp.a_matrix_.index_ = np.tile(np.arange(n), m)
    lp.a_matrix_.value_ = A.ravel()
    if integer.any():
        lp.integrality_ = [highspy.HighsVarType.kInteger if f else highspy.HighsVarType.kContinuous
                           for f in integer]

    S = highspy.HighsModelStatus
    statuses = []
    for i, opts in enumerate(MIP_STRATEGIES if integer.any() else LP_STRATEGIES):
        if i > 0:
            _retries[0] += 1
        h = highspy.Highs()
        h.setOptionValue("output_flag", False)
        h.setOptionValue("primal_feasibility_tolerance", SOLVER_TOL)
        h.setOptionValue("dual_feasibility_tolerance", SOLVER_TOL)
        if integer.any():
            h.setOptionValue("mip_feasibility_tolerance", SOLVER_TOL)
            h.setOptionValue("mip_rel_gap", 0.0)
            h.setOptionValue("mip_abs_gap", 0.0)
        for k, v in opts.items():
            h.setOptionValue(k, v)
        h.passModel(lp)
        h.run()
        st = h.getModelStatus()
        if st == S.kOptimal:
            x = np.array(h.getSolution().col_value)
            return "optimal", x, h.getInfo().objective_function_value
        if st == S.kInfeasible:
            return "infeasible", None, None
        if st in (S.kUnbounded, S.kUnboundedOrInfeasible):
            return "unbounded", None, None
        statuses.append(h.modelStatusToString(st))
    raise SolverError("HiGHS status " + ", then ".join(statuses))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def opt_slack(value):
    """How far below the optimum a point can be and still count as optimal."""
    return OPT_TOL * max(1.0, abs(value))


def exact_feasible(A, b, z):
    """Check A z <= b exactly. Floats are exact rationals, z is integer."""
    zi = [int(round(v)) for v in z]
    for i in range(A.shape[0]):
        lhs = sum(Fraction(float(A[i, j])) * zi[j] for j in range(A.shape[1]))
        if lhs > Fraction(float(b[i])):
            return False
    return True


def with_objective_row(A, b, c, value):
    """Add the row  c^T x >= value - slack  (written as -c^T x <= -(value - slack))."""
    A2 = np.vstack([A, -c])
    b2 = np.append(b, -(value - opt_slack(value)))
    return A2, b2


def coordinate_ranges(A, b, integer):
    """Max minus min of each coordinate over {A x <= b}. Returns inf if unbounded."""
    n = A.shape[1]
    ranges = np.empty(n)
    for j in range(n):
        e = np.zeros(n)
        e[j] = 1.0
        s_max, _, hi = solve(e, A, b, integer, maximize=True)
        s_min, _, lo = solve(e, A, b, integer, maximize=False)
        if "infeasible" in (s_max, s_min):
            raise SolverError("optimal set reported infeasible in uniqueness check")
        if "unbounded" in (s_max, s_min):
            ranges[j] = np.inf
        else:
            ranges[j] = hi - lo
    return ranges


def int_det(M):
    """Exact determinant of a square integer matrix (Bareiss fraction-free elimination)."""
    M = [list(r) for r in M]
    k = len(M)
    sign, prev = 1, 1
    for i in range(k - 1):
        if M[i][i] == 0:
            swap = next((r for r in range(i + 1, k) if M[r][i] != 0), None)
            if swap is None:
                return 0
            M[i], M[swap] = M[swap], M[i]
            sign = -sign
        for r in range(i + 1, k):
            for c in range(i + 1, k):
                M[r][c] = (M[r][c] * M[i][i] - M[r][i] * M[i][c]) // prev
        prev = M[i][i]
    return sign * M[k - 1][k - 1]


def max_subdeterminant(A):
    """
    Delta(A): the largest absolute value of the determinant of any square submatrix
    of A, over all sizes 1 to min(m, n). A must be integer. Computed exactly.
    """
    Ai = [[int(round(v)) for v in row] for row in np.asarray(A)]
    m, n = len(Ai), len(Ai[0])
    best = 0
    for k in range(1, min(m, n) + 1):
        for rows in itertools.combinations(range(m), k):
            sub_rows = [Ai[r] for r in rows]
            for cols in itertools.combinations(range(n), k):
                d = abs(int_det([[row[c] for c in cols] for row in sub_rows]))
                if d > best:
                    best = d
    return best


def vec_str(x):
    return "" if x is None else " ".join(repr(float(v)) for v in x)


# ---------------------------------------------------------------------------
# One draw
# ---------------------------------------------------------------------------

def run_draw(A, b, c, lp_only=False):
    """
    Classify one instance and take measurements. Returns a dict of columns.
    lp_only=True stops after the LP classification (used in validation).
    """
    m, n = A.shape
    cont = np.zeros(n, dtype=bool)
    ints = np.ones(n, dtype=bool)
    row = {
        "rank_A": int(np.linalg.matrix_rank(A)),
        "c_is_zero": bool(not np.any(c)),
        "outcome": None,
        "lp_value": np.nan, "x_star": "",
        "n_tight": np.nan, "degenerate": np.nan, "cond_B": np.nan, "x_star_integral": np.nan,
        "ip_value": np.nan, "z_star": "",
        "dist_inf": np.nan, "dist_l1": np.nan, "dist_l2": np.nan,
        "round_dist_inf": np.nan, "round_feasible": np.nan, "round_optimal": np.nan,
        "gap": np.nan, "exact_check_failed": np.nan,
        "lp_min_dual_rel": np.nan, "uniqueness_method": "",
        "delta": np.nan, "bound_n_delta": np.nan, "dist_over_n_delta": np.nan, "bound_holds": np.nan,
        "t_lp": np.nan, "t_ip": np.nan, "solver_retries": 0, "error": "",
    }
    _retries[0] = 0
    t0 = time.perf_counter()
    try:
        # LP feasibility (objective 0), then the LP itself
        status, _, _ = solve(np.zeros(n), A, b, cont, maximize=True)
        if status == "infeasible":
            row["outcome"] = "lp_infeasible"
            return row
        status, x, v = solve(c, A, b, cont, maximize=True)
        if status == "unbounded":
            row["outcome"] = "lp_unbounded"
            return row
        if status == "infeasible":
            raise SolverError("LP infeasible after feasibility check passed")

        row["lp_value"] = v
        row["x_star"] = vec_str(x)

        # Vertex properties
        slack = b - A @ x
        scale = 1 + np.abs(b) + np.abs(A).sum(axis=1) * np.max(np.abs(x))
        tight = np.abs(slack) <= TIGHT_TOL * scale
        row["n_tight"] = int(tight.sum())
        row["degenerate"] = bool(tight.sum() > n)
        row["x_star_integral"] = bool(np.all(np.abs(x - np.round(x)) <= INT_TOL * (1 + np.abs(x))))

        # LP uniqueness.
        # Nondegenerate vertex (exactly n tight rows, B invertible): the optimum is unique
        # exactly when every dual y = B^(-T) c is strictly positive. A zero dual means an
        # edge of optimal points leaves the vertex.
        # Otherwise: maximize and minimize each coordinate over the optimal set (2n LPs).
        B = A[tight]
        if tight.sum() == n and np.linalg.matrix_rank(B) == n:
            row["cond_B"] = float(np.linalg.cond(B))
            y = np.linalg.solve(B.T, c)
            scale_y = np.max(np.abs(y))
            row["lp_min_dual_rel"] = float(np.min(y) / scale_y) if scale_y > 0 else 0.0
            unique = bool(scale_y > 0 and np.min(y) > DUAL_TOL * scale_y)
            row["uniqueness_method"] = "duals"
        else:
            A_opt, b_opt = with_objective_row(A, b, c, v)
            ranges = coordinate_ranges(A_opt, b_opt, cont)
            unique = bool(np.all(ranges < UNIQUE_TOL * (1 + np.max(np.abs(x)))))
            row["uniqueness_method"] = "ranges"
        if not unique:
            row["outcome"] = "lp_multiple"
            return row

        row["outcome"] = "lp_unique"   # provisional; replaced below unless lp_only
        if lp_only:
            return row
    finally:
        row["t_lp"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    try:
        # IP feasibility, then the IP itself
        status, _, _ = solve(np.zeros(n), A, b, ints, maximize=True)
        if status == "infeasible":
            row["outcome"] = "ip_infeasible"
            return row
        status, z_solver, w = solve(c, A, b, ints, maximize=True)
        if status != "optimal":
            raise SolverError(f"IP {status} although LP optimum is unique and IP is feasible")
        z_solver = np.round(z_solver)

        # IP uniqueness: ranges over the integer optimal set
        A_opt, b_opt = with_objective_row(A, b, c, w)
        ranges = coordinate_ranges(A_opt, b_opt, ints)
        ip_unique = bool(np.all(ranges < 0.5))

        # Nearest optimal integer point: minimize t with |z_j - x*_j| <= t
        #   variables (z_1..z_n, t); rows: A z <= b, objective row, z - t <= x*, -z - t <= -x*
        I = np.eye(n)
        ones = np.ones((n, 1))
        A_near = np.block([
            [A_opt, np.zeros((A_opt.shape[0], 1))],
            [I, -ones],
            [-I, -ones],
        ])
        b_near = np.concatenate([b_opt, x, -x])
        cost = np.zeros(n + 1)
        cost[-1] = 1.0
        status, sol, _ = solve(cost, A_near, b_near, np.append(ints, False), maximize=False,
                               col_lower=np.append(np.full(n, -INF), 0.0))
        if status != "optimal":
            raise SolverError(f"nearest-optimum IP returned {status}")
        z = np.round(sol[:n])

        d = z - x
        row.update({
            "ip_value": w,
            "z_star": vec_str(z),
            "dist_inf": float(np.max(np.abs(d))),
            "dist_l1": float(np.sum(np.abs(d))),
            "dist_l2": float(np.linalg.norm(d)),
            "gap": v - w,
            "outcome": "ip_unique" if ip_unique else "ip_multiple",
        })

        # Rounding x* to the nearest integer point
        r = np.round(x)
        r_feas = exact_feasible(A, b, r)
        row["round_dist_inf"] = float(np.max(np.abs(r - x)))
        row["round_feasible"] = r_feas
        row["round_optimal"] = bool(r_feas and c @ r >= w - opt_slack(w))

        # Exact recheck of the solver's integer points
        row["exact_check_failed"] = not (exact_feasible(A, b, z_solver) and exact_feasible(A, b, z))

        # Cook-Gerards-Schrijver-Tardos bound: some optimal integer point lies within
        # n * Delta(A) of x* in the infinity norm. Only stated for integer A.
        if np.all(A == np.round(A)):
            delta = max_subdeterminant(A)
            row["delta"] = delta
            row["bound_n_delta"] = n * delta
            row["dist_over_n_delta"] = row["dist_inf"] / (n * delta)
            row["bound_holds"] = bool(row["dist_inf"] <= n * delta * (1 + 1e-12))
        return row
    finally:
        row["t_ip"] = time.perf_counter() - t0


def safe_run_draw(A, b, c, lp_only=False):
    try:
        row = run_draw(A, b, c, lp_only=lp_only)
    except SolverError as e:
        row = {"rank_A": int(np.linalg.matrix_rank(A)), "c_is_zero": bool(not np.any(c)),
               "outcome": "solver_error", "error": str(e)}
    row["solver_retries"] = _retries[0]
    return row


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

SETTING_COLUMNS = ["draw", "seed", "n", "m", "k_A", "k_b", "k_c", "A_integer", "b_integer", "c_integer"]
RESULT_COLUMNS = [
    "rank_A", "c_is_zero", "outcome",
    "lp_value", "x_star", "n_tight", "degenerate", "cond_B", "x_star_integral",
    "uniqueness_method", "lp_min_dual_rel",
    "ip_value", "z_star", "dist_inf", "dist_l1", "dist_l2",
    "round_dist_inf", "round_feasible", "round_optimal",
    "gap", "exact_check_failed",
    "delta", "bound_n_delta", "dist_over_n_delta", "bound_holds",
    "t_lp", "t_ip", "solver_retries", "error",
]
COLUMNS = SETTING_COLUMNS + RESULT_COLUMNS


def _cell(v):
    """CSV cell: blank for missing values."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return ""
    return v


def settings_dict():
    n = N
    return {
        "n": n, "m": m_of_n(n),
        "k_A": K_A, "k_b": K_B, "k_c": K_C,
        "A_integer": A_INTEGER, "b_integer": B_INTEGER, "c_integer": C_INTEGER,
        "target_both_optimal": TARGET_BOTH_OPTIMAL, "max_draws": MAX_DRAWS, "seed": SEED,
        "solver_tol": SOLVER_TOL, "opt_tol": OPT_TOL, "unique_tol": UNIQUE_TOL,
        "tight_tol": TIGHT_TOL, "int_tol": INT_TOL, "dual_tol": DUAL_TOL,
        "highs_version": highspy.Highs().version(),
    }


def main(out_root="results"):
    s = settings_dict()
    n, m = s["n"], s["m"]
    run_dir = os.path.join(out_root, "run_" + datetime.now().strftime("%Y-%m-%d_%H%M%S"))
    os.makedirs(run_dir, exist_ok=True)
    csv_path = os.path.join(run_dir, "output.csv")

    counts = {o: 0 for o in OUTCOMES}
    both = 0
    draw = 0
    start = time.perf_counter()
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        while both < TARGET_BOTH_OPTIMAL and draw < MAX_DRAWS:
            rng = np.random.default_rng([SEED, draw])
            A, b, c = generate(rng, n, m, K_A, K_B, K_C, A_INTEGER, B_INTEGER, C_INTEGER)
            res = safe_run_draw(A, b, c)
            row = {"draw": draw, "seed": SEED, "n": n, "m": m, "k_A": K_A, "k_b": K_B, "k_c": K_C,
                   "A_integer": A_INTEGER, "b_integer": B_INTEGER, "c_integer": C_INTEGER}
            row.update(res)
            writer.writerow({k: _cell(row.get(k, "")) for k in COLUMNS})
            counts[row["outcome"]] += 1
            both += row["outcome"] in BOTH_OPTIMAL
            draw += 1
            if draw % PROGRESS_EVERY == 0:
                f.flush()
                print(f"{draw} draws, {both} both optimal, {time.perf_counter() - start:.0f}s")

    s.update({
        "total_draws": draw,
        "both_optimal": both,
        "hit_cap": both < TARGET_BOTH_OPTIMAL,
        "outcome_counts": counts,
        "run_seconds": round(time.perf_counter() - start, 1),
        "run_dir": run_dir,
    })
    with open(os.path.join(run_dir, "settings.json"), "w") as f:
        json.dump(s, f, indent=2)
    print(f"done: {draw} draws, {both} both optimal -> {csv_path}")
    print(json.dumps(counts, indent=2))
    return run_dir


if __name__ == "__main__":
    main()

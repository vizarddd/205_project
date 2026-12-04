"""
Plain descriptions of every column in output.csv. visualize.py reads this to
explain each column in the report, so a new column only needs describing here.

kind:
  setting  - fixed for the whole run, shown in the report header
  id       - identifies the draw, not plotted
  category - one label per draw, shown as a bar chart of counts
  bool     - yes/no per draw, shown as a bar chart of counts
  numeric  - a number per draw, shown as a histogram with summary statistics
  vector   - a stored vector, not plotted
  text     - free text, listed if present
applies: which draws the column is filled in for
"""

ALL = "all draws"
LP_OPT = "draws where the LP has an optimum (lp_multiple, ip_*)"
LP_UNIQUE = "draws where the LP optimum is unique (ip_infeasible, ip_unique, ip_multiple)"
BOTH = "draws where the LP optimum is unique and the IP has an optimum (ip_unique, ip_multiple)"

COLUMNS = {
    "draw": dict(kind="id", applies=ALL,
                 text="Index of the draw. Together with the seed it reproduces A, b and c exactly."),
    "seed": dict(kind="setting", applies=ALL, text="Base random seed for the run."),
    "n": dict(kind="setting", applies=ALL, text="Number of variables."),
    "m": dict(kind="setting", applies=ALL, text="Number of constraints (rows of A)."),
    "k_A": dict(kind="setting", applies=ALL, text="Entries of A are drawn from [-k_A, k_A]."),
    "k_b": dict(kind="setting", applies=ALL, text="Entries of b are drawn from [-k_b, k_b]."),
    "k_c": dict(kind="setting", applies=ALL, text="Entries of c are drawn from [-k_c, k_c]."),
    "A_integer": dict(kind="setting", applies=ALL,
                      text="True: A is uniform on the integers in its range. False: uniform on the interval."),
    "b_integer": dict(kind="setting", applies=ALL, text="Same, for b."),
    "c_integer": dict(kind="setting", applies=ALL, text="Same, for c."),

    "rank_A": dict(kind="category", applies=ALL,
                   text="Numerical rank of A. Below n, the feasible region contains whole lines and has no vertices."),
    "c_is_zero": dict(kind="bool", applies=ALL,
                      text="Whether every entry of c is zero, in which case every feasible point is optimal."),
    "outcome": dict(kind="category", applies=ALL, text=(
        "What happened to the draw. lp_infeasible: no real point satisfies Ax <= b. "
        "lp_unbounded: the LP objective has no maximum. "
        "lp_multiple: the LP has an optimum but more than one optimal point, so the IP is not attempted. "
        "ip_infeasible: the LP optimum is unique but no integer point satisfies Ax <= b. "
        "ip_unique / ip_multiple: both have an optimum, and the IP has one / more than one optimal point. "
        "solver_error: a solver returned an unexpected status (see the error column).")),

    "lp_value": dict(kind="numeric", applies=LP_OPT, text="Optimal LP objective value c^T x*."),
    "x_star": dict(kind="vector", applies=LP_OPT, text="The LP optimal vertex x* returned by dual simplex."),
    "uniqueness_method": dict(kind="category", applies=LP_OPT, text=(
        "How LP uniqueness was decided. duals: x* is a nondegenerate vertex, and the optimum is unique exactly when "
        "every dual y = B^(-T) c is strictly positive. ranges: degenerate or no vertex, so each coordinate was "
        "maximized and minimized over the optimal set (2n LPs).")),
    "lp_min_dual_rel": dict(kind="numeric", applies=LP_OPT + ", nondegenerate only", text=(
        "Smallest dual divided by the largest, at a nondegenerate vertex. Near 0 means c is close to producing "
        "multiple LP optima (an almost-tie between x* and a neighbouring vertex).")),
    "n_tight": dict(kind="category", applies=LP_OPT,
                    text="Number of constraints that hold with equality at x*. A vertex needs at least n."),
    "degenerate": dict(kind="bool", applies=LP_OPT,
                       text="True if more than n constraints are tight at x*, so the optimal basis is not unique."),
    "cond_B": dict(kind="numeric", applies=LP_OPT + ", nondegenerate only", log=True,
                   text="Condition number of the n by n matrix B of tight rows at x* (2-norm). Empty when degenerate."),
    "x_star_integral": dict(kind="bool", applies=LP_OPT,
                            text="True if x* is already an integer point, in which case the distance is 0."),

    "ip_value": dict(kind="numeric", applies=BOTH, text="Optimal IP objective value c^T z*."),
    "z_star": dict(kind="vector", applies=BOTH,
                   text="The optimal integer point closest to x* in the infinity norm."),
    "dist_inf": dict(kind="numeric", applies=BOTH, headline=True,
                     text="Main measurement: ||x* - z*||_inf, the largest coordinate difference between the LP "
                          "optimum and the nearest optimal integer point."),
    "dist_l1": dict(kind="numeric", applies=BOTH,
                    text="||x* - z*||_1, sum of absolute coordinate differences, for the same z*."),
    "dist_l2": dict(kind="numeric", applies=BOTH,
                    text="||x* - z*||_2, Euclidean distance, for the same z*."),
    "round_dist_inf": dict(kind="numeric", applies=BOTH,
                           text="||x* - round(x*)||_inf, distance to the nearest integer point of any kind. "
                                "Always at most 0.5."),
    "round_feasible": dict(kind="bool", applies=BOTH,
                           text="Whether rounding x* coordinate by coordinate gives a feasible integer point."),
    "round_optimal": dict(kind="bool", applies=BOTH,
                          text="Whether the rounded point is feasible and optimal for the IP."),
    "gap": dict(kind="numeric", applies=BOTH,
                text="Integrality gap: LP optimal value minus IP optimal value. Always >= 0."),
    "exact_check_failed": dict(kind="bool", applies=BOTH,
                               text="True if an integer point returned by the solver violates Az <= b when checked "
                                    "in exact rational arithmetic. Should always be False."),
    "delta": dict(kind="numeric", applies=BOTH + ", integer A only", text=(
        "Delta(A): the largest absolute determinant of any square submatrix of A, over all sizes from 1 by 1 "
        "up to n by n. Computed exactly in integer arithmetic.")),
    "bound_n_delta": dict(kind="numeric", applies=BOTH + ", integer A only", text=(
        "n * Delta(A), the Cook-Gerards-Schrijver-Tardos (1986) bound: for integer A, if the LP has an optimum and "
        "the IP is feasible, some optimal integer point lies within n * Delta(A) of x* in the infinity norm.")),
    "dist_over_n_delta": dict(kind="numeric", applies=BOTH + ", integer A only", text=(
        "dist_inf divided by n * Delta(A). The bound says this is at most 1. Values near 1 mean the bound is "
        "close to tight on that draw; values near 0 mean it is loose.")),
    "bound_holds": dict(kind="bool", applies=BOTH + ", integer A only", headline=True, text=(
        "Whether dist_inf <= n * Delta(A) on this draw. A single False would contradict the theorem (or reveal a "
        "bug), so every False should be inspected.")),
    "t_lp": dict(kind="numeric", applies=ALL, text="Seconds spent on LP solves for the draw."),
    "t_ip": dict(kind="numeric", applies=LP_UNIQUE, text="Seconds spent on IP solves for the draw."),
    "solver_retries": dict(kind="category", applies=ALL, text=(
        "Number of times a solve returned an unexpected status and was retried with another strategy "
        "(dual simplex, then primal simplex, then interior point with crossover; for IPs, presolve off).")),
    "error": dict(kind="text", applies="solver_error draws", text="Message from a failed solve."),
}

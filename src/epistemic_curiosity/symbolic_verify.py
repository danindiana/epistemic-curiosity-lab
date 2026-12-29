"""Executable SymPy verification of PGIS artificial curiosity invariants and counterexamples.

Reproduces and checks the symbolically verified mathematical properties and failure
boundaries retrieved from PaperGraph Intelligence Service (PGIS v0.3.0):
  1. White-noise fixation witness (srel_7b79a84091cd750e):
     Raw L2 prediction error retains E[MSE] = sigma_a^2 > 0 forever on stationary white noise,
     while gamma-Progress learning progress and zero-epistemic Bayesian IG vanish identically.
  2. Exchangeable order-swap counterexample & strict 1-step DPI gap (srel_a5c4e8b6ed406039):
     Proves gamma-Progress is path/order-dependent on exchangeable observations D_A=(y_1, y_2)
     vs D_B=(y_2, y_1), whereas exact Bayesian posterior and C_IG are invariant; proves strict
     1-step data-processing gap I(theta; y) - I(y'; y) > 0.
  3. Fisher-Rao Riemannian geodesic belief surprise (srel_a49964b56181e1b1,
     mech_geodesic_belief_surprise):
     Proves local quadratic equivalence lim_{eps->0} d_FR(p, p+eps)^2 / (2 * D_KL(p+eps || p)) = 1
     and constructs an explicit simplex counterexample where KL violates triangle inequality
     while d_FR remains a bounded metric in [0, pi].
  4. Information-geometric alpha-divergence curiosity (mech_info_geom_alpha_curiosity):
     Verifies f_alpha(x) = (x^(alpha+1) - 1) / (1 - alpha^2) recovers Shannon surprisal as
     alpha -> -1, count-based 1/sqrt(N) at alpha = -1/2, and is strictly concave for alpha in (-1, 0).
  5. Variational Empowerment Barber-Agakov bound (mech_variational_empowerment):
     Verifies nonnegativity of the variational tightness gap E_{s'}[D_KL(p(a|s',s) || q(a|s',s))] >= 0.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import sympy as sp


@dataclass(frozen=True)
class SymbolicCheckResult:
    name: str
    pgis_ref: str
    passed: bool
    summary: str
    details: dict[str, Any]


def verify_white_noise_fixation_witness() -> SymbolicCheckResult:
    """Verify PGIS srel_7b79a84091cd750e: white-noise L2 fixation vs LP & IG vanishing."""
    sigma_a_pos = sp.Symbol("sigma_a", positive=True)
    sigma_e_nn = sp.Symbol("sigma_e", nonnegative=True)

    # For Y ~ N(mu, sigma_a^2) and Bayes-optimal mean predictor y_hat = mu:
    # E[(Y - mu)^2] = Var(Y) = sigma_a^2 > 0
    expected_raw_l2 = sigma_a_pos**2
    # Stationary gamma-Progress: theta_old = theta_new = mu => L_old = L_new = sigma_a^2
    expected_gamma_lp = sp.simplify(expected_raw_l2 - expected_raw_l2)
    # Conjugate Gaussian Bayesian IG: I(Y; theta) = 1/2 * log(1 + sigma_e^2 / sigma_a^2)
    bayesian_ig = sp.Rational(1, 2) * sp.log(1 + sigma_e_nn**2 / sigma_a_pos**2)
    ig_as_epistemic_vanishes = sp.limit(bayesian_ig, sigma_e_nn, 0)

    # Concrete witness sigma_a = 2 (matching PGIS witness)
    witness_l2 = int(expected_raw_l2.subs(sigma_a_pos, 2))
    witness_lp = int(expected_gamma_lp)
    witness_ig = float(ig_as_epistemic_vanishes.evalf())

    passed = (
        witness_l2 == 4
        and witness_lp == 0
        and ig_as_epistemic_vanishes == 0
        and bool(sp.ask(sp.Q.positive(expected_raw_l2)))
    )
    return SymbolicCheckResult(
        name="white_noise_fixation_witness",
        pgis_ref="srel_7b79a84091cd750e",
        passed=passed,
        summary="Raw L2 error remains sigma_a^2 > 0 (4 at sigma_a=2) while LP=0 and IG->0.",
        details={
            "expected_raw_l2": str(expected_raw_l2),
            "expected_gamma_lp": str(expected_gamma_lp),
            "bayesian_ig_expr": str(bayesian_ig),
            "ig_limit_sigma_e_0": str(ig_as_epistemic_vanishes),
            "witness_sigma_a_2": {"raw_l2": witness_l2, "gamma_lp": witness_lp, "bayesian_ig": witness_ig},
        },
    )


def verify_exchangeable_ema_counterexample_and_dpi() -> SymbolicCheckResult:
    """Verify PGIS srel_a5c4e8b6ed406039: EMA path-dependence & strict 1-step DPI gap."""
    gamma = sp.Symbol("gamma", positive=True)
    sigma_0, sigma_a = sp.symbols("sigma_0 sigma_a", positive=True)
    y1, y2, mu_0 = sp.symbols("y1 y2 mu_0", real=True)

    # Conjugate Gaussian model: theta ~ N(mu_0, sigma_0^2), y_t | theta ~ N(theta, sigma_a^2)
    # Posterior precision after t observations: tau_t = 1/sigma_0^2 + t/sigma_a^2
    # Posterior mean after 1 observation y:
    def post_mean_1(y: sp.Expr) -> sp.Expr:
        return (mu_0 / sigma_0**2 + y / sigma_a**2) / (1 / sigma_0**2 + 1 / sigma_a**2)

    # Posterior mean after 2 observations (y_a, y_b):
    def post_mean_2(ya: sp.Expr, yb: sp.Expr) -> sp.Expr:
        return (mu_0 / sigma_0**2 + (ya + yb) / sigma_a**2) / (1 / sigma_0**2 + 2 / sigma_a**2)

    mu1_A = post_mean_1(y1)
    mu2_A = post_mean_2(y1, y2)

    mu1_B = post_mean_1(y2)
    mu2_B = post_mean_2(y2, y1)

    # Posterior invariance under exchangeable swap
    posterior_diff = sp.simplify(mu2_A - mu2_B)

    # EMA shadow starting at bar_theta_0 = mu_0:
    # bar_theta_1 = gamma * mu_0 + (1 - gamma) * mu_1
    # bar_theta_2 = gamma * bar_theta_1 + (1 - gamma) * mu_2
    bar1_A = gamma * mu_0 + (1 - gamma) * mu1_A
    bar2_A = gamma * bar1_A + (1 - gamma) * mu2_A

    bar1_B = gamma * mu_0 + (1 - gamma) * mu1_B
    bar2_B = gamma * bar1_B + (1 - gamma) * mu2_B

    ema_diff = sp.factor(sp.simplify(bar2_A - bar2_B))
    expected_ema_diff = sp.factor(
        gamma * (1 - gamma) * (sigma_0**2 / (sigma_0**2 + sigma_a**2)) * (y1 - y2)
    )
    ema_formula_matches = sp.simplify(ema_diff - expected_ema_diff) == 0

    # Strict 1-step DPI gap: I(theta; y) - I(y'; y) where y, y' | theta ~ iid N(theta, sigma_a^2)
    # and prior variance of theta is sigma_t^2:
    # I(theta; y) = 1/2 * log(1 + sigma_t^2 / sigma_a^2)
    # Posterior variance after observing y: sigma_post^2 = (sigma_t^2 * sigma_a^2) / (sigma_t^2 + sigma_a^2)
    # Predictive variance of y': Var(y') = sigma_t^2 + sigma_a^2
    # Conditional predictive variance of y' | y: Var(y' | y) = sigma_post^2 + sigma_a^2
    # I(y'; y) = 1/2 * log(Var(y') / Var(y' | y))
    sigma_t = sp.Symbol("sigma_t", positive=True)
    sigma_post_sq = (sigma_t**2 * sigma_a**2) / (sigma_t**2 + sigma_a**2)
    I_theta_y = sp.Rational(1, 2) * sp.log((sigma_t**2 + sigma_a**2) / sigma_a**2)
    I_yprime_y = sp.Rational(1, 2) * sp.log((sigma_t**2 + sigma_a**2) / (sigma_post_sq + sigma_a**2))
    dpi_gap = sp.simplify(I_theta_y - I_yprime_y)
    # Simplify inside log: (sigma_post_sq + sigma_a^2) / sigma_a^2 = 1 + sigma_post_sq / sigma_a^2
    dpi_gap_expected = sp.Rational(1, 2) * sp.log(1 + sigma_post_sq / sigma_a**2)
    dpi_matches = sp.simplify(dpi_gap - dpi_gap_expected) == 0

    # Numerical witness: gamma=0.9, sigma_0=1, sigma_a=1, y1=2, y2=-2
    num_ema_diff = float(
        ema_diff.subs({gamma: sp.Rational(9, 10), sigma_0: 1, sigma_a: 1, y1: 2, y2: -2}).evalf()
    )
    num_dpi_gap = float(dpi_gap.subs({sigma_t: 1, sigma_a: 1}).evalf())

    passed = (
        posterior_diff == 0
        and ema_formula_matches
        and dpi_matches
        and abs(num_ema_diff) > 0.1
        and num_dpi_gap > 0.0
    )
    return SymbolicCheckResult(
        name="exchangeable_ema_counterexample_and_dpi",
        pgis_ref="srel_a5c4e8b6ed406039",
        passed=passed,
        summary=(
            "Posterior is order-invariant (diff=0), while EMA shadow differs by "
            f"gamma*(1-gamma)*(sigma_0^2/(sigma_0^2+sigma_a^2))*(y1-y2) (witness={num_ema_diff:.4f}); "
            f"strict 1-step DPI gap = {num_dpi_gap:.4f} > 0."
        ),
        details={
            "posterior_diff": str(posterior_diff),
            "ema_diff": str(ema_diff),
            "dpi_gap": str(dpi_gap_expected),
            "witness_ema_diff": num_ema_diff,
            "witness_dpi_gap": num_dpi_gap,
        },
    )


def verify_fisher_rao_geodesic_surprise() -> SymbolicCheckResult:
    """Verify PGIS srel_a49964b56181e1b1: Fisher-Rao local KL equivalence & metric bounds."""
    a, b, eps = sp.symbols("a b eps", positive=True)
    p = a / (a + b)
    q = p + eps
    # Binary simplex: (p, 1-p) and (q, 1-q)
    bc = sp.sqrt(p * q) + sp.sqrt((1 - p) * (1 - q))
    d_fr = 2 * sp.acos(bc)
    d_kl = q * sp.log(q / p) + (1 - q) * sp.log((1 - q) / (1 - p))

    # Exact two-step symbolic proof of lim_{eps->0+} d_FR^2 / (2*D_KL) = 1:
    # Step A: Let u = 1 - BC -> 0+. Prove lim_{u->0+} (2*acos(1-u))^2 / (8*u) = 1.
    u = sp.Symbol("u", positive=True)
    acos_ratio = sp.limit((2 * sp.acos(1 - u)) ** 2 / (8 * u), u, 0, "+")
    # Step B: Expand 8*(1 - BC) and 2*D_KL in eps around 0 to O(eps^2) and take their ratio.
    h2_series = sp.series(8 * (1 - bc), eps, 0, 3).removeO()
    kl_series = sp.series(2 * d_kl, eps, 0, 3).removeO()
    local_ratio = sp.simplify(acos_ratio * (h2_series / kl_series))

    # Exact Hellinger identity H^2(p, q) = 1 - cos(d_FR / 2) = 1 - BC
    hellinger_identity = sp.simplify((1 - sp.cos(d_fr / 2)) - (1 - bc))

    # Explicit triangle-inequality counterexample for KL on Delta^1:
    # p = (0.1, 0.9), r = (0.5, 0.5), q = (0.9, 0.1)
    def kl_bin(u: float, v: float) -> float:
        return u * math.log(u / v) + (1 - u) * math.log((1 - u) / (1 - v))

    def fr_bin(u: float, v: float) -> float:
        bc_val = math.sqrt(u * v) + math.sqrt((1 - u) * (1 - v))
        return 2.0 * math.acos(min(1.0, max(-1.0, bc_val)))

    kl_pr = kl_bin(0.1, 0.5)
    kl_rq = kl_bin(0.5, 0.9)
    kl_pq = kl_bin(0.1, 0.9)
    kl_violates_triangle = kl_pq > (kl_pr + kl_rq)

    fr_pr = fr_bin(0.1, 0.5)
    fr_rq = fr_bin(0.5, 0.9)
    fr_pq = fr_bin(0.1, 0.9)
    fr_obeys_triangle = fr_pq <= (fr_pr + fr_rq + 1e-12) and (0.0 <= fr_pq <= math.pi)

    # Boundary finiteness: p = (1.0, 0.0), q = (0.0, 1.0) -> d_FR = pi, KL = +inf
    fr_boundary = fr_bin(1.0, 0.0)

    passed = (
        local_ratio == 1
        and hellinger_identity == 0
        and kl_violates_triangle
        and fr_obeys_triangle
        and math.isclose(fr_boundary, math.pi, rel_tol=1e-9)
    )
    return SymbolicCheckResult(
        name="fisher_rao_geodesic_surprise",
        pgis_ref="srel_a49964b56181e1b1",
        passed=passed,
        summary=(
            f"Local ratio d_FR^2/(2*D_KL) = {local_ratio}; KL violates triangle inequality "
            f"({kl_pq:.4f} > {kl_pr + kl_rq:.4f}) while d_FR obeys it ({fr_pq:.4f} <= {fr_pr + fr_rq:.4f}) "
            f"and stays bounded by pi={fr_boundary:.4f}."
        ),
        details={
            "local_ratio": str(local_ratio),
            "kl_pq": kl_pq,
            "kl_pr_plus_rq": kl_pr + kl_rq,
            "fr_pq": fr_pq,
            "fr_pr_plus_rq": fr_pr + fr_rq,
            "fr_boundary_max": fr_boundary,
        },
    )


def verify_alpha_divergence_curiosity() -> SymbolicCheckResult:
    """Verify PGIS mech_info_geom_alpha_curiosity: f_alpha limits and concavity."""
    alpha = sp.Symbol("alpha", real=True)
    x = sp.Symbol("x", positive=True)
    p_s = sp.Symbol("p_s", positive=True)

    f_alpha = (x ** (alpha + 1) - 1) / (1 - alpha**2)
    # Limit as alpha -> -1 on x = 1/p_s should yield -(1/2) * log(p_s) = (1/2) * log(x)
    lim_shannon = sp.simplify(sp.limit(f_alpha.subs(x, 1 / p_s), alpha, -1))
    expected_shannon = -sp.Rational(1, 2) * sp.log(p_s)
    shannon_ok = sp.simplify(lim_shannon - expected_shannon) == 0

    # Special case alpha = -1/2 on x = 1/p_s -> (4/3) * (p_s^(-1/2) - 1)
    at_minus_half = sp.simplify(f_alpha.subs({alpha: -sp.Rational(1, 2), x: 1 / p_s}))
    expected_count = sp.Rational(4, 3) * (p_s ** (-sp.Rational(1, 2)) - 1)
    count_ok = sp.simplify(at_minus_half - expected_count) == 0

    # Second derivative for alpha in (-1, 0): f''(x) = -alpha * x^(alpha-1) / (alpha - 1)
    # Write alpha = -u/(u + v) with u, v > 0 so alpha in (-1, 0) symbolically for ALL x > 0!
    f_second = sp.simplify(sp.diff(f_alpha, x, 2))
    u_pos, v_pos = sp.symbols("u_pos v_pos", positive=True)
    f_second_param = sp.simplify(f_second.subs(alpha, -u_pos / (u_pos + v_pos)))
    symbolic_concave_ok = bool(sp.ask(sp.Q.negative(f_second_param)))
    f_second_val = float(f_second.subs({alpha: -sp.Rational(1, 2), x: 2}).evalf())
    concave_ok = symbolic_concave_ok and (f_second_val < 0.0)

    passed = shannon_ok and count_ok and concave_ok
    return SymbolicCheckResult(
        name="alpha_divergence_curiosity",
        pgis_ref="mech_info_geom_alpha_curiosity",
        passed=passed,
        summary=(
            f"alpha->-1 recovers {lim_shannon}, alpha=-1/2 recovers {at_minus_half}, "
            f"f''(x) = {f_second} < 0 on (-1, 0)."
        ),
        details={
            "limit_alpha_minus_1": str(lim_shannon),
            "at_alpha_minus_half": str(at_minus_half),
            "second_derivative": str(f_second),
            "second_derivative_witness": f_second_val,
        },
    )


def verify_variational_empowerment_bound() -> SymbolicCheckResult:
    """Verify PGIS mech_variational_empowerment: Barber-Agakov lower bound tightness gap."""
    # Discrete 2-action channel: p(a) = (0.5, 0.5), noisy binary symmetric channel with flip prob e
    # Exact I(A; S') = log(2) - H_b(e)
    # Variational inverse q(a|s') with mismatched flip prob q_e in (0, 1):
    # E_phi = log(2) + (1-e)*log(1-q_e) + e*log(q_e)
    # Gap I(A; S') - E_phi = (1-e)*log((1-e)/(1-q_e)) + e*log(e/q_e) = D_KL(Bern(e) || Bern(q_e)) >= 0
    e, q_e = sp.symbols("e q_e", positive=True)
    exact_mi = sp.log(2) + (1 - e) * sp.log(1 - e) + e * sp.log(e)
    var_bound = sp.log(2) + (1 - e) * sp.log(1 - q_e) + e * sp.log(q_e)
    gap = sp.simplify(exact_mi - var_bound)
    expected_kl_gap = (1 - e) * sp.log((1 - e) / (1 - q_e)) + e * sp.log(e / q_e)
    gap_is_kl = sp.simplify(sp.expand_log(gap - expected_kl_gap, force=True)) == 0

    tight_at_match = sp.simplify(gap.subs(q_e, e)) == 0
    mismatched_gap = float(gap.subs({e: sp.Rational(1, 10), q_e: sp.Rational(3, 10)}).evalf())
    # Passive uncontrollable noise channel (e = 0.5): I(A; S') = 0
    passive_noise_mi = float(exact_mi.subs(e, sp.Rational(1, 2)).evalf())

    passed = gap_is_kl and tight_at_match and mismatched_gap > 0.0 and abs(passive_noise_mi) < 1e-12
    return SymbolicCheckResult(
        name="variational_empowerment_bound",
        pgis_ref="mech_variational_empowerment",
        passed=passed,
        summary=(
            f"Barber-Agakov gap equals D_KL >= 0 (0 at exact inverse, {mismatched_gap:.4f} under mismatch); "
            f"passive uncontrollable channel yields I(A; S') = {passive_noise_mi:.1e}."
        ),
        details={
            "gap_expr": str(expected_kl_gap),
            "tight_at_match": tight_at_match,
            "mismatched_gap_witness": mismatched_gap,
            "passive_noise_mi": passive_noise_mi,
        },
    )


def run_all_symbolic_checks() -> list[SymbolicCheckResult]:
    """Execute all PGIS symbolic invariant and counterexample verifications."""
    return [
        verify_white_noise_fixation_witness(),
        verify_exchangeable_ema_counterexample_and_dpi(),
        verify_fisher_rao_geodesic_surprise(),
        verify_alpha_divergence_curiosity(),
        verify_variational_empowerment_bound(),
    ]


if __name__ == "__main__":
    results = run_all_symbolic_checks()
    all_ok = True
    for r in results:
        status = "PASS" if r.passed else "FAIL"
        print(f"[{status}] {r.name} ({r.pgis_ref}): {r.summary}")
        all_ok = all_ok and r.passed
    raise SystemExit(0 if all_ok else 1)

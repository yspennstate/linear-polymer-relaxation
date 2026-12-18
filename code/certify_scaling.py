"""Enclose the lowest eigenvalues used in the polymer scaling figure.

Read only the public JSON numbers, as exact decimal fractions. No NumPy or
LAPACK is needed. All matrix and pivot bounds use integer arithmetic.
The count calculation uses exactly beta = 1/n. Critical parameters b
are the displayed decimals in the input file. For each stored finite
lowest eigenvalue the absolute error bound is 1e-11. After scaling the
count values by sqrt(n), the displayed number is within 2e-9. These
checks do not bound the error from truncating an infinite operator.
"""

from fractions import Fraction
import json
from pathlib import Path


def coefficients(model, size, b=None):
    """Yield each diagonal and the square of the *previous* off-diagonal.

    The matrix is multiplied by the integer scale returned by matrix_scale.
    In the count problem k = 1,...,n-1 and beta = 1/n. For the two limiting
    Jacobi matrices the last birth is suppressed, keeping the killing term.
    """
    if model == "count":
        n = size
        for k in range(1, n):
            yield n - k + k * (k + 1), (n - k) * (k - 1) * k
    elif model in ("rho", "sigma"):
        u, v = b.numerator, b.denominator
        start = 1 if model == "rho" else 0
        for k in range(start, size + 1):
            a = v * k * (k + 1) + (u if k < size else 0)
            c = (k - 1) * k if model == "rho" else k * k
            yield a, u * v * c
    else:
        raise ValueError(model)


def matrix_scale(model, size, b):
    return size if model == "count" else b.denominator


def encloses(entries, scale, lo, hi, grid=10**40):
    """Prove lo < lambda_min <= hi by two one-sided LDL^T tests.

    Before the first nonpositive pivot, the next pivot a-x-c/p is
    increasing in the preceding pivot p. A rounded-down positive chain
    at lo proves positive definiteness. At hi a rounded-up nonpositive
    pivot precludes positive definiteness, even if an exact pivot would
    have become nonpositive earlier. Every quantity is in grid units.
    """
    if not (0 < lo < hi and scale > 0 and grid > 0):
        raise ValueError("Invalid interval or scale")
    lower_shift = -((-lo.numerator * scale * grid) // lo.denominator)
    upper_shift = (hi.numerator * scale * grid) // hi.denominator
    lower = upper = grid
    seen = False
    for a, c in entries:
        if c < 0 or (not seen and c):
            raise ValueError("Invalid off-diagonal square")
        seen = True
        w = c * grid * grid
        lower = a * grid - lower_shift + (-w // lower)
        if lower <= 0:
            return False
        if upper > 0:
            upper = a * grid - upper_shift - (w // upper)
    return seen and upper <= 0


def certify(data, radius=Fraction(1, 10**11)):
    totals = {"count": 0, "rho": 0, "sigma": 0}
    failures = []

    def verify(model, m, b, estimate):
        scale = matrix_scale(model, m, b)
        if encloses(coefficients(model, m, b), scale, estimate - radius,
                    estimate + radius):
            totals[model] += 1
        else:
            failures.append((model, m, str(b), str(estimate)))

    for row in data["finite_count"]:
        n = row["n"]
        if not isinstance(n, int) or n < 2:
            raise ValueError("Invalid mass")
        gap, plotted = row["gamma_Q_numerical"], row["sqrt_n_times_gap"]
        verify("count", n, None, gap)
        tol = Fraction(2, 10**9)
        if not (plotted > tol and (plotted - tol)**2 <= n * (gap - radius)**2
                and n * (gap + radius)**2 <= (plotted + tol)**2):
            raise ArithmeticError(f"Scaled point inconclusive at n={n}")
    for row in data["critical_limits"]:
        b, r = row["b"], row["R"]
        if not (b > 0 and isinstance(r, int) and r > 600 and
                (r - 601)**2 < 360000 * b <= (r - 600)**2):
            raise ValueError("Incorrect truncation index")
        for model in ("rho", "sigma"):
            verify(model, r, b, row[model + "_R_numerical"])
    if failures:
        raise ArithmeticError(f"{len(failures)} inconclusive rows {failures[:4]}")
    if not all(totals.values()):
        raise ValueError("Missing data")
    return totals


if __name__ == "__main__":
    f = Path(__file__).resolve().parents[1] / "results" / "scaling_data.json"
    with f.open(encoding="utf-8") as stream:
        table = json.load(stream, parse_float=Fraction)
    print(certify(table))

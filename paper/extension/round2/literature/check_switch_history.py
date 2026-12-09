"""Compare shared-history and per-impulse supports at horizon four, exactly."""

import json
from fractions import Fraction
from itertools import product
from math import factorial


A = Fraction(9, 10)
B = Fraction(1, 10)
SIGMA = Fraction(1, 100)
HORIZON = 4


def impulse_supports(delta, normal, modes):
    # Walk backwards from the terminal normal. The order is newest mode first.
    x, y = normal
    parts = [SIGMA * abs(y)]
    for mode in modes:
        x, y = A*x - mode*delta*y, B*x
        parts.append(SIGMA * abs(y))
    return parts


def primal_support(delta, normal):
    support = Fraction(0)
    for modes in product((0, 1), repeat=HORIZON-1):
        for signs in product((-1, 1), repeat=HORIZON):
            p, q = 0, SIGMA*signs[0]
            for mode, sign in zip(modes, signs[1:]):
                p, q = A*p + B*q, -mode*delta*p + SIGMA*sign
            support = max(support, normal[0]*p + normal[1]*q)
    return support


def check(delta, normal_x):
    normal = normal_x, Fraction(1)
    modes = list(product((0, 1), repeat=HORIZON-1))
    contributions = [impulse_supports(delta, normal, history) for history in modes]
    shared = max(map(sum, contributions))
    independent = sum(max(values) for values in zip(*contributions))
    direct = primal_support(delta, normal)
    assert shared == direct and independent > shared
    return dict(
        delta=str(delta),
        normal_pq=[str(x) for x in normal],
        shared_history=str(shared),
        enumerated_primal_support=str(direct),
        independent_impulse_histories=str(independent),
        gap=str(independent - shared),
        gap_decimal=float(independent - shared),
        mode_histories=len(modes),
        disturbances_per_history=2**HORIZON,
    )


if __name__ == "__main__":
    cosine_lower = sum(Fraction((-1)**j, 2**(2*j)*factorial(2*j)) for j in range(8))
    print(json.dumps({
        "horizon": HORIZON,
        "a": str(A),
        "b": str(B),
        "sigma": str(SIGMA),
        "taylor_slope_window": check((1-cosine_lower)/2, Fraction(3, 88)),
        "wider_r1_window": check(Fraction(1, 16), Fraction(4, 115)),
    }, indent=2))

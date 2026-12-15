"""Find Exeter image pairs and fixed-point candidates in the supplied ETC data."""

import argparse
import csv
from bisect import bisect_left, bisect_right
from decimal import Decimal, localcontext
from math import hypot
from pathlib import Path

from mpmath import acos, conj, cos, cot, j, mp, sin, sqrt

ROOT = Path(__file__).resolve().parent
SIDES = (6, 9, 13)
LAST_INDEX = 73048


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tol", type=float, default=1e-9)
    tolerance = parser.parse_args().tol
    if not 0 < tolerance < 1:
        parser.error("--tol must be between 0 and 1")

    points = read_points()
    pairs = find_pairs(points, tolerance)
    distinct = [(n, m) for n, m in pairs if n != m]
    fixed = [(n,) for n, m in pairs if n == m]
    write_csv("candidates.csv", ("n", "m"), distinct)
    write_csv("fixed_points.csv", ("n",), fixed)
    print(f"{len(distinct)} distinct-index pairs and {len(fixed)} fixed-point candidates.")


def read_column(a, b, c):
    """Read the index and first trilinear coordinate from one ETC table."""
    path = ROOT / "data" / f"search_{a}_{b}_{c}.csv"
    column = {}
    with path.open(encoding="utf-8-sig") as file:
        next(file)  # Skip the header.
        for line in file:
            fields = line.split()
            n = int(fields[0])
            if n in column:
                raise ValueError(f"Duplicate X({n}) in {path.name}")
            column[n] = Decimal(fields[1])
    if column.keys() != set(range(1, LAST_INDEX + 1)):
        raise ValueError(f"Incomplete ETC table: {path.name}")
    return column


def read_points():
    """Return one barycentric triple for each ETC index."""
    a, b, c = SIDES
    x = read_column(a, b, c)
    y = read_column(b, c, a)
    z = read_column(c, a, b)
    points = {}
    exceptions = set()

    with localcontext() as context:
        context.prec = 40
        twice_area = 8 * Decimal(35).sqrt()
        key_tolerance = Decimal("1e-9")
        for n in range(1, LAST_INDEX + 1):
            u, v, w = a * x[n], b * y[n], c * z[n]
            total = u + v + w
            scale = max(abs(u), abs(v), abs(w))

            # Real table entries have sum 0 at infinity and twice the area otherwise.
            if scale and min(abs(total), abs(total - twice_area)) <= key_tolerance:
                points[n] = (float(u / scale), float(v / scale), float(w / scale))
            else:
                exceptions.add(n)

    complex_points = evaluate_complex()
    if exceptions != complex_points.keys():
        raise ValueError("Formula-based triples must cover the normalisation exceptions")
    points.update(complex_points)
    return points


def evaluate_complex():
    """Evaluate the published formulas in each of the three cyclic orders."""
    points = {}
    with mp.workdps(50):
        a, b, c = map(mp.mpf, SIDES)
        first = first_coordinates(a, b, c)
        second = first_coordinates(b, c, a)
        third = first_coordinates(c, a, b)
        for n in first:
            u, v, w = first[n], second[n], third[n]
            scale = max((u, v, w), key=abs)
            points[n] = (complex(u / scale), complex(v / scale), complex(w / scale))
    return points


def exeter(point):
    """Apply the homogeneous Exeter formula to one barycentric triple."""
    a, b, c = SIDES
    u, v, w = point
    p = a**4 * v**2 * w**2
    q = b**4 * w**2 * u**2
    r = c**4 * u**2 * v**2
    return (a**2 * (-p + q + r), b**2 * (p - q + r), c**2 * (p + q - r))


def unit_triple(point):
    u, v, w = point
    length = hypot(abs(u), abs(v), abs(w))
    return (u / length, v / length, w / length)


def residual(image, target):
    """Return the norm of the three minors of two unit triples."""
    x, y, z = image
    u, v, w = target
    return hypot(abs(x * v - y * u), abs(x * w - z * u), abs(y * w - z * v))


def find_pairs(points, tolerance):
    targets = {n: unit_triple(point) for n, point in points.items()}
    # Sort targets by the modulus of their first coordinate.
    order = sorted(targets, key=lambda n: abs(targets[n][0]))
    keys = [abs(targets[n][0]) for n in order]

    pairs = []
    for n, point in targets.items():
        image = exeter(point)
        if image == (0, 0, 0):
            continue
        image = unit_triple(image)

        # A match has first-coordinate moduli within sqrt(2) times the
        # tolerance. Search a slightly wider interval and check its minors.
        key = abs(image[0])
        left = bisect_left(keys, key - 2 * tolerance)
        right = bisect_right(keys, key + 2 * tolerance)
        for m in order[left:right]:
            if residual(image, targets[m]) <= tolerance:
                pairs.append((n, m))
    return sorted(pairs)


def write_csv(name, header, rows):
    with (ROOT / name).open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


# Published barycentric formulas for the complex entries.
def first_coordinates(a, b, c):
    """First barycentric coordinate for each of the 88 ETC exceptions.

    Cycle the sides to obtain the other coordinates of each triple.
    """
    # Semiperimeter, twice the area, and the ETC abbreviations for side terms.
    s = (a + b + c) / 2
    S = 2 * sqrt(s * (s - a) * (s - b) * (s - c))
    SA = (b**2 + c**2 - a**2) / 2
    SB = (c**2 + a**2 - b**2) / 2
    SC = (a**2 + b**2 - c**2) / 2
    SW = (a**2 + b**2 + c**2) / 2
    A = acos(SA / (b * c))
    # Inradius, circumradius, and distance from circumcentre to orthocentre.
    r = S / (2 * s)
    R = a * b * c / (2 * S)
    OH = sqrt(9 * R**2 - a**2 - b**2 - c**2)
    J = OH / R

    root_product = sqrt(SA * SB * SC * SW)
    T11065 = r * (r - 4 * R)**2 * (r + 4 * R) - 4 * R**2 * s**2
    T72934 = sqrt(8 * SA * SB * SC)

    # X(5001) is the conjugate of X(5000).
    # X(5002) and X(5003) are their respective inverse complements.
    def x5000(x, y, z):
        return (y + z) * (S * y * z + x * root_product)

    u5000 = x5000(SA, SB, SC)
    u5002 = x5000(SB, SC, SA) + x5000(SC, SA, SB) - u5000

    # The formulas for X(72698) through X(72701) share these factors.
    P72698 = SA * SB * SC
    Q72698 = a**2 * b**2 * c**2
    T72698 = sqrt(P72698 * (Q72698 + P72698))
    U72698 = sqrt(Q72698 + 4 * P72698 - 4 * T72698)
    V72698 = sqrt(Q72698 + 4 * P72698 + 4 * T72698)
    D72698 = SA * SB + SA * SC - 2 * SB * SC
    L72698 = a * b * c * S**2

    root_discriminant = sqrt(SW**2 - 3 * S**2)
    root_product_sides = 4 * root_product
    root_eighth_degree = sqrt(
        -a**8 + 2 * a**4 * b**4 - b**8 + 2 * a**4 * c**4 + 2 * b**4 * c**4 - c**8
    )
    root39160 = sqrt(a**4 - a**2 * b**2 + b**4 - a**2 * c**2 - b**2 * c**2 + c**4)

    # The long formulas share polynomials named by ETC index.
    P8072 = (
        2 * a**4 - a**3 * b + a**2 * b**2 - 3 * a * b**3 + b**4 - a**3 * c - 2 * a**2 * b * c
        + 3 * a * b**2 * c + a**2 * c**2 + 3 * a * b * c**2 - 2 * b**2 * c**2 - 3 * a * c**3
        + c**4
    )
    Q8072 = (
        2 * (2 * a**3 - a**2 * b - b**3 - a**2 * c + b**2 * c + b * c**2 - c**3)
        * sqrt(s**2 - 4 * r * R - 4 * R**2)
    )

    P11065 = (
        a**5 - a**4 * b - 2 * a**3 * b**2 + 2 * a**2 * b**3 + a * b**4 - b**5 - a**4 * c
        + 4 * a**3 * b * c + 6 * a**2 * b**2 * c - 12 * a * b**3 * c + 3 * b**4 * c
        - 2 * a**3 * c**2 + 6 * a**2 * b * c**2 + 6 * a * b**2 * c**2 - 2 * b**3 * c**2
        + 2 * a**2 * c**3 - 12 * a * b * c**3 - 2 * b**2 * c**3 + a * c**4 + 3 * b * c**4
        - c**5
    )
    Q11065 = (
        4 * (
            a**3 + a**2 * b - a * b**2 - b**3 + a**2 * c - 2 * a * b * c + b**2 * c
            - a * c**2 + b * c**2 - c**3
        ) * sqrt(T11065)
    )

    P31664 = S * (30 * R**2 * S**2 - 18 * R**2 * SB * SC - 7 * S**2 * SW + 5 * SB * SC * SW)

    P32763 = (
        (a**2 - b**2 - c**2)
        * sqrt(-a**6 + 2 * a**3 * b**3 - b**6 + 2 * a**3 * c**3 + 2 * b**3 * c**3 - c**6)
    )
    Q32763 = a**2 * (
        a**6 - 2 * a**3 * b**3 + b**6 - 2 * a**3 * c**3 - 2 * b**3 * c**3 + c**6
    )

    P32765 = (
        (a**2 - b**2 - c**2)
        * sqrt(
            -a**8 + 2 * a**4 * b**4 - b**8 - 2 * a**6 * b * c
            + 2 * a**5 * b**2 * c + 2 * a**2 * b**5 * c - 2 * a * b**6 * c
            + 2 * a**5 * b * c**2 - a**4 * b**2 * c**2 + 2 * a**3 * b**3 * c**2
            - a**2 * b**4 * c**2 + 2 * a * b**5 * c**2 + 2 * a**3 * b**2 * c**3
            + 2 * a**2 * b**3 * c**3 + 2 * a**4 * c**4 - a**2 * b**2 * c**4
            + 2 * b**4 * c**4 + 2 * a**2 * b * c**5 + 2 * a * b**2 * c**5
            - 2 * a * b * c**6 - c**8
        )
    )
    Q32765 = (
        (2 * a**4 - 2 * b**4 + 2 * a**2 * b * c - 2 * a * b**2 * c - 2 * a * b * c**2
        - 2 * c**4) * S
    )

    P34239 = (
        root_eighth_degree * (a**8 - 2 * a**4 * b**4 + b**8 - 2 * a**4 * b**2 * c**2
        + 4 * a**2 * b**4 * c**2 - 2 * b**6 * c**2 - 2 * a**4 * c**4 + 4 * a**2 * b**2 * c**4
        + 2 * b**4 * c**4 - 2 * b**2 * c**6 + c**8)
    )
    Q34239 = (
        2 * (a**2 + b**2 - c**2) * (a**2 - b**2 + c**2) * (a**2 + b**2 + c**2)
        * (a**4 - b**4 - c**4) * S
    )
    R34239 = (
        (a**4 + b**4 - a**2 * c**2 - b**2 * c**2) * (a**4 - a**2 * b**2 - b**2 * c**2 + c**4)
    )

    P39146 = (
        2 * (2 * a**3 - a**2 * b - b**3 - a**2 * c + b**2 * c + b * c**2 - c**3)
        * sqrt(s**2 - 4 * R * (r + R))
    )

    P39160 = sqrt(
        -2 * a**8 + 3 * a**6 * b**2 - 2 * a**4 * b**4 + 3 * a**2 * b**6 - 2 * b**8
        + 3 * a**6 * c**2 - 2 * a**4 * b**2 * c**2 - 2 * a**2 * b**4 * c**2 + 3 * b**6 * c**2
        - 2 * a**4 * c**4 - 2 * a**2 * b**2 * c**4 - 2 * b**4 * c**4 + 3 * a**2 * c**6
        + 3 * b**2 * c**6 - 2 * c**8 - 2 * a**2 * b**2 * c**2 * root39160 * J**2
    ) * S
    Q39160 = (
        2 * a**6 - 2 * a**4 * b**2 + a**2 * b**4 - b**6 - 2 * a**4 * c**2 + b**4 * c**2
        + a**2 * c**4 + b**2 * c**4 - c**6 + (2 * a**4 - a**2 * b**2 - b**4 - a**2 * c**2
        + 2 * b**2 * c**2 - c**4) * root39160
    )

    P39164 = 2 * P39160

    P40894 = (
        (a**2 - b**2 - c**2) * (5 * a**4 - 4 * a**2 * b**2 - b**4 - 4 * a**2 * c**2
        + 2 * b**2 * c**2 - c**4)
    )

    P42809 = S * SB * SC * (2 * SA**2 + SB**2 + SC**2 - 2 * SB * SC - SC * SA - SA * SB)

    P44758 = (-a**2 + b**2 + c**2) * root_product_sides + 2 * (-a**4 + b**4 + c**4) * S

    P57027 = (
        a**2 * (a**2 - b**2) * (a**2 - c**2) * (a**4 + b**4 - a**2 * c**2 - b**2 * c**2)
        * (a**4 - a**2 * b**2 - b**2 * c**2 + c**4)
    )
    Q57027 = 2 * (a**2 + b**2 - c**2) * (a**2 - b**2 + c**2) * S

    P44778 = (-a**2 + b**2 + c**2) * root_product_sides + Q57027

    P44779 = (-a**2 + b**2 + c**2) * root_product_sides - Q57027

    P60067 = (
        2 * sqrt(-(
            (a**2 - b**2 - c**2) * (a**2 + b**2 - c**2)
            * (a**2 - b**2 + c**2) * (a**2 + b**2 + c**2)
        )) * S
    )
    Q60067 = (
        a**2 * (11 * b**2 * c**2 + 8 * a**2 * (a**2 - b**2 - c**2) - 3 * b**2 * c**2 * J**2)
    )

    P60612 = (
        3 * (3 * a**4 - (b**2 - c**2)**2 - 2 * a**2 * (b**2 + c**2))
        * (
            2 * a**12 - 3 * a**10 * (b**2 + c**2)
            + a**4 * (b**2 - c**2)**2 * (2 * b**2 + c**2) * (b**2 + 2 * c**2)
            + 2 * a**8 * (b**4 + b**2 * c**2 + c**4)
            - a**6 * (b**2 + c**2) * (2 * b**4 - 3 * b**2 * c**2 + 2 * c**4)
            - a**2 * (b**2 - c**2)**2 * (b**2 + c**2) * (3 * b**4 + b**2 * c**2 + 3 * c**4)
            + (b**2 - c**2)**2 * (2 * b**8 + 2 * c**8 + b**2 * c**2 * (b**2 + c**2)**2)
            + 2 * (
                a**10 + a**6 * b**2 * c**2 - a**8 * (b**2 + c**2)
                - a**2 * (b**2 - c**2) * (b**6 - c**6) + (b**2 - c**2) * (b**8 - c**8)
            ) * root_discriminant
        )
    )
    Q60612 = (
        4 * S * (
            6 * a**10 - 6 * a**8 * (b**2 + c**2)
            - 3 * a**4 * (b**2 - c**2)**2 * (b**2 + c**2)
            + a**2 * (b**2 - c**2)**2 * (b**4 + 4 * b**2 * c**2 + c**4)
            - (b**2 - c**2)**2 * (b**2 + c**2) * (3 * b**4 - 2 * b**2 * c**2 + 3 * c**4)
            + a**6 * (5 * b**4 - 4 * b**2 * c**2 + 5 * c**4)
            + (
                6 * a**8 + a**4 * (b**2 - c**2)**2 - 3 * a**6 * (b**2 + c**2)
                - a**2 * (b**2 - c**2)**2 * (b**2 + c**2)
                - (b**2 - c**2)**2 * (3 * b**4 + 2 * b**2 * c**2 + 3 * c**4)
            ) * root_discriminant
        ) * sqrt(-(S**2 * (
            3 * S**2 + 18 * R**2 * SW - 5 * SW**2 + 2 * (9 * R**2 - 2 * SW) * root_discriminant
        )))
    )

    P65627 = sqrt(-2 * OH**2 * root_discriminant - 3 * S**2 - 18 * SW * R**2 + 5 * SW**2)
    Q65627 = root_discriminant * a**2 - 2 * S**2 - SA**2 + SB * SC + SW**2

    P70005 = (
        (a**2 - b**2 - c**2) * (a**2 + b**2 + c**2) * (a**8 - 2 * a**6 * b**2
        + 2 * a**4 * b**4 - 2 * a**2 * b**6 + b**8 - 2 * a**6 * c**2 - a**4 * b**2 * c**2
        + 2 * a**2 * b**4 * c**2 - 3 * b**6 * c**2 + 2 * a**4 * c**4 + 2 * a**2 * b**2 * c**4
        + 4 * b**4 * c**4 - 2 * a**2 * c**6 - 3 * b**2 * c**6 + c**8)
    )
    Q70005 = (
        2 * (a**6 - a**4 * b**2 + a**2 * b**4 - b**6 - a**4 * c**2 + a**2 * b**2 * c**2
        + a**2 * c**4 - c**6) * root_eighth_degree * S
    )

    P71360 = (
        a**2 * (a**2 + b**2 - c**2) * (a**2 - b**2 + c**2) * (a**2 * b**2 - b**4 + a**2 * c**2
        - c**4)
    )

    P72934 = (
        (a**2 + b**2 - c**2) * (a**2 - b**2 + c**2) * (a**9 * b**3 - a**8 * b**4
        - 3 * a**7 * b**5 + 3 * a**6 * b**6 + 3 * a**5 * b**7 - 3 * a**4 * b**8 - a**3 * b**9
        + a**2 * b**10 + a**9 * b**2 * c - 3 * a**7 * b**4 * c + 5 * a**5 * b**6 * c
        - 5 * a**3 * b**8 * c + 2 * a * b**10 * c + a**9 * b * c**2 - 2 * a**8 * b**2 * c**2
        - 2 * a**7 * b**3 * c**2 + a**6 * b**4 * c**2 + 2 * a**5 * b**5 * c**2
        + 3 * a**4 * b**6 * c**2 - 3 * a**2 * b**8 * c**2 - a * b**9 * c**2 + b**10 * c**2
        + a**9 * c**3 - 2 * a**7 * b**2 * c**3 + 2 * a**3 * b**6 * c**3 - a * b**8 * c**3
        - a**8 * c**4 - 3 * a**7 * b * c**4 + a**6 * b**2 * c**4 - 4 * a**4 * b**4 * c**4
        + 2 * a**2 * b**6 * c**4 + a * b**7 * c**4 - 3 * a**7 * c**5 + 2 * a**5 * b**2 * c**5
        - a * b**6 * c**5 + 3 * a**6 * c**6 + 5 * a**5 * b * c**6 + 3 * a**4 * b**2 * c**6
        + 2 * a**3 * b**3 * c**6 + 2 * a**2 * b**4 * c**6 - a * b**5 * c**6 - 2 * b**6 * c**6
        + 3 * a**5 * c**7 + a * b**4 * c**7 - 3 * a**4 * c**8 - 5 * a**3 * b * c**8
        - 3 * a**2 * b**2 * c**8 - a * b**3 * c**8 - a**3 * c**9 - a * b**2 * c**9
        + a**2 * c**10 + 2 * a * b * c**10 + b**2 * c**10)
    )
    Q72934 = (
        (b + c) * (a**10 * b**2 - 2 * a**8 * b**4 + 2 * a**4 * b**8 - a**2 * b**10
        + a**10 * c**2 - a**6 * b**4 * c**2 - a**4 * b**6 * c**2 + b**10 * c**2
        + 4 * a**6 * b**3 * c**3 - 2 * a**4 * b**5 * c**3 - 2 * b**9 * c**3 - 2 * a**8 * c**4
        - a**6 * b**2 * c**4 + 2 * a**4 * b**4 * c**4 + a**2 * b**6 * c**4
        - 2 * a**4 * b**3 * c**5 + 2 * b**7 * c**5 - a**4 * b**2 * c**6 + a**2 * b**4 * c**6
        - 2 * b**6 * c**6 + 2 * b**5 * c**7 + 2 * a**4 * c**8 - 2 * b**3 * c**9 - a**2 * c**10
        + b**2 * c**10) * T72934
    )

    # First barycentric coordinate, indexed by ETC number.
    return {
        5000: u5000,
        5001: conj(u5000),
        5002: u5002,
        5003: conj(u5002),
        5374: a * sqrt(cot(A)),
        8072: P8072 + Q8072,
        8073: P8072 - Q8072,
        11065: a * (P11065 + Q11065),
        11066: a * (P11065 - Q11065),
        20032: (
            a**2 * (2 * b * c - sqrt((a**2 + b**2 - c**2) * (a**2 - b**2 + c**2)))
            / sqrt(-a**2 + b**2 + c**2)
        ),
        20033: (
            SB * SC * (
                SA * (SB - SC) * (b * sqrt(SB) - c * sqrt(SC))
                - a * sqrt(SA) * (S**2 + SB * SC - 2 * b * c * sqrt(SB * SC))
            )
        ),
        20034: a / sqrt(-a**2 + b**2 + c**2),
        31386: (
            a * SB * SC * (4 * a * (b**2 - c**2) * S**2 * SA + b * (a**6 - 2 * a**4 * b**2
            + a**2 * b**4 - 5 * a**4 * c**2 + b**4 * c**2 + 5 * a**2 * c**4 - c**6)
            * sqrt(SA * SB) - c * (a**6 - 5 * a**4 * b**2 + 5 * a**2 * b**4 - b**6
            - 2 * a**4 * c**2 + a**2 * c**4 + b**2 * c**4) * sqrt(SA * SC) - 4 * a * b * c
            * (b**2 - c**2) * SA * sqrt(SB * SC))
        ),
        31664: P31664 + (3 * SB * SC - S**2) * root_product,
        31665: P31664 - (3 * SB * SC - S**2) * root_product,
        32618: 1 / (S * SB * SC + SA * root_product),
        32619: 1 / (S * SB * SC - SA * root_product),
        32763: Q32763 * (P32763 + 2 * (a**3 - b**3 - c**3) * S),
        32764: Q32763 * (P32763 - 2 * (a**3 - b**3 - c**3) * S),
        32765: a**2 * (P32765 + Q32765),
        32766: a**2 * (P32765 - Q32765),
        34135: 1 / ((-a**4 + b**4 + c**4) * S - 4 * SA * root_product),
        34136: 1 / ((-a**4 + b**4 + c**4) * S + 4 * SA * root_product),
        34239: R34239 * (P34239 + Q34239),
        34240: R34239 * (P34239 - Q34239),
        39146: a**2 / (P8072 + P39146),
        39147: a**2 / (P8072 - P39146),
        39160: Q39160 + P39160,
        39161: Q39160 - P39160,
        39164: Q39160 + P39164,
        39165: Q39160 - P39164,
        39641: sin(A) * (sin(A) + j * cos(A)),
        39642: sin(A) * (sin(A) - j * cos(A)),
        40894: (
            (a**2 + b**2 - c**2) * (a**2 - b**2 + c**2) * (P40894
            + 2 * root_product_sides * S)
        ),
        40895: (
            (a**2 + b**2 - c**2) * (a**2 - b**2 + c**2) * (P40894
            - 2 * root_product_sides * S)
        ),
        41194: 1 / (a**2 * SA * (S * SB * SC + SA * root_product)),
        41195: 1 / (a**2 * SA * (S * SB * SC - SA * root_product)),
        41196: a**2 * (root_product_sides + 2 * (-a**2 + b**2 + c**2) * S),
        41197: a**2 * (root_product_sides - 2 * (-a**2 + b**2 + c**2) * S),
        41198: root_product_sides + 2 * (-a**2 + b**2 + c**2) * S,
        41199: root_product_sides - 2 * (-a**2 + b**2 + c**2) * S,
        41200: a**2 / (root_product_sides + 2 * (-a**2 + b**2 + c**2) * S),
        41201: a**2 / (root_product_sides - 2 * (-a**2 + b**2 + c**2) * S),
        42789: a * (b * c * SB * SC + sqrt(2) * a * SA * sqrt(SA * SB * SC)),
        42790: a * (b * c * SB * SC - sqrt(2) * a * SA * sqrt(SA * SB * SC)),
        42809: P42809 - SA * (SA * SB + SC * SA - SB**2 - SC**2) * root_product,
        42810: P42809 + SA * (SA * SB + SC * SA - SB**2 - SC**2) * root_product,
        42811: 1 / (a**2 * (S * SB * SC + SA * root_product)),
        42812: 1 / (a**2 * (S * SB * SC - SA * root_product)),
        44757: (
            a**4 * ((-a**2 + b**2 + c**2) * root_product_sides - 2 * (-a**4 + b**4
            + c**4) * S)
        ),
        44758: a**4 * P44758,
        44778: a**4 * P44778,
        44779: a**4 * P44779,
        44780: P44778,
        44781: P44779,
        47612: S * SA * (b**2 * SC + c**2 * SB) + root_product * (b**2 * SB + c**2 * SC),
        47613: -S * SA * (b**2 * SC + c**2 * SB) + root_product * (b**2 * SB + c**2 * SC),
        51539: a**4 * (b**2 * c**2 + j * (-a**2 + b**2 + c**2) * S - 2 * S**2),
        51540: a**4 * (b**2 * c**2 - j * (-a**2 + b**2 + c**2) * S - 2 * S**2),
        57027: P57027 * ((a**2 - b**2 - c**2) * root_eighth_degree + Q57027),
        57028: P57027 * ((a**2 - b**2 - c**2) * root_eighth_degree - Q57027),
        59447: (sqrt(SA) * a - sqrt(SC) * c)**2 * (sqrt(SA) * a - sqrt(SB) * b)**2,
        59448: (sqrt(SA) * a - sqrt(SB) * b)**2 + (sqrt(SA) * a - sqrt(SC) * c)**2,
        60067: Q60067 + P60067,
        60068: Q60067 - P60067,
        60612: P60612 - Q60612,
        60613: P60612 + Q60612,
        61081: (S**2 - 4 * SB * SC) * SW + S * root_product,
        61082: (S**2 - 4 * SB * SC) * SW - S * root_product,
        61083: (SB + SC) * (SA * SB - S * sqrt(SA * SB)) * (SA * SC - S * sqrt(SA * SC)),
        61084: (SB + SC) * (SA * SB + S * sqrt(SA * SB)) * (SA * SC + S * sqrt(SA * SC)),
        61085: sqrt(SB) + sqrt(SC),
        62254: sqrt(SA),
        62255: sqrt(SB * SC) / a,
        65627: (
            2 * Q65627 * P65627 - (6 * SA + SW) * S**2 - 3 * (SA**2 - SB * SC - SW**2) * SA
            + (S**2 - 3 * SB * SC) * root_discriminant
        ),
        65628: (
            -2 * Q65627 * P65627 - (6 * SA + SW) * S**2 - 3 * (SA**2 - SB * SC - SW**2) * SA
            + (S**2 - 3 * SB * SC) * root_discriminant
        ),
        70005: a**2 * (P70005 + Q70005),
        70006: a**2 * (P70005 - Q70005),
        70130: (
            (root_product_sides + 2 * (-a**2 + b**2 + c**2) * S)
            / (-((-a**2 + b**2 + c**2) * root_product_sides)
               + 2 * (-a**4 + b**4 + c**4) * S)
        ),
        70131: (root_product_sides - 2 * (-a**2 + b**2 + c**2) * S) / P44758,
        71360: P71360 * P44778,
        71361: P71360 * P44779,
        72698: 2 * D72698 * (S**2 * SW - T72698) + L72698 * U72698,
        72699: 2 * D72698 * (S**2 * SW - T72698) - L72698 * U72698,
        72700: -2 * D72698 * (S**2 * SW + T72698) - L72698 * V72698,
        72701: -2 * D72698 * (S**2 * SW + T72698) + L72698 * V72698,
        72934: a * (P72934 + Q72934),
        72935: a * (P72934 - Q72934),
    }


if __name__ == "__main__":
    main()

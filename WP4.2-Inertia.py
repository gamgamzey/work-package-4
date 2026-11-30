import math

# Labels / Variables:
# t       : wall thickness
# L_B     : base/bay length parameter in the section geometry
# L_RS    : length of the rear spar
# L_FS    : length of the front spar
# delta   : difference between front and rear spar lengths (L_FS - L_RS)
# z_tilde : centroid coordinate z_tilde
# n_t     : number of stringers at top
# n_b     : number of stringers at bottom (n_b >= 2)
# A_s     : area of stringers


# Compute sqrt(L_B**2 + delta**2).
def _hypotenuse(L_B: float, delta: float) -> float:
    return math.sqrt(L_B**2 + delta**2)


# Compute the shared length term L_B + L_RS + L_FS + sqrt(L_B**2 + delta**2).
def _base_length(L_B: float, L_RS: float, L_FS: float, delta: float) -> float:
    return L_B + L_RS + L_FS + _hypotenuse(L_B, delta)


# Compute the centroid coordinate z_tilde for the spar cross-section.
def compute_z_tilde(t: float, L_B: float, L_RS: float, L_FS: float) -> float:
    delta = L_FS - L_RS
    hyp = _hypotenuse(L_B, delta)
    denom_base = _base_length(L_B, L_RS, L_FS, delta)

    numerator = t * (
        L_RS * L_B
        + (L_RS**2) / 2.0
        + L_RS * L_FS
        - (L_FS**2) / 2.0
        - (delta * hyp) / 2.0
    )
    denominator = t * denom_base
    return numerator / denominator


# Compute the area moment of inertia I_xx including top and bottom stringer terms.
def compute_i_xx(
    t: float,
    L_B: float,
    L_RS: float,
    L_FS: float,
    z_tilde: float,
    n_t: int,
    n_b: int,
    A_s: float,
) -> float:
    if n_b < 2:
        raise ValueError("n_b must be at least 2 to avoid division by zero.")

    delta = L_FS - L_RS
    hyp = _hypotenuse(L_B, delta)
    denom_base = _base_length(L_B, L_RS, L_FS, delta)

    term1 = (2.0 * (L_RS**3) + delta**3) / 3.0
    term2 = L_B * (L_RS**2)
    term3 = ((delta**2) / 3.0) * hyp
    sub_num = (
        L_RS * L_B
        + L_RS**2
        - (delta**2) / 2.0
        - (delta * hyp) / 2.0
    ) ** 2
    term4 = sub_num / denom_base

    base_i_xx = t * (term1 + term2 + term3 - term4)
    top_stringers = n_t * A_s * ((L_RS - z_tilde) ** 2)
    bottom_stringers_sum = sum(
        ((delta * (i - 1) / (n_b - 1)) + z_tilde) ** 2
        for i in range(1, n_b + 1)
    )
    bottom_stringers = A_s * bottom_stringers_sum

    return base_i_xx + top_stringers + bottom_stringers


# Compute the torsional constant J for the spar cross-section.
def compute_torsional_constant_j(L_B: float, L_RS: float, L_FS: float) -> float:
    delta = L_FS - L_RS
    denom_base = _base_length(L_B, L_RS, L_FS, delta)

    numerator = 4.0 * (L_B**2) * ((L_RS + delta / 2.0) ** 2)
    return numerator / denom_base


if __name__ == "__main__":
    t = 2.0
    L_B = 50.0
    L_RS = 30.0
    L_FS = 40.0
    n_t = 4
    n_b = 4
    A_s = 15.0

    z_val = compute_z_tilde(t, L_B, L_RS, L_FS)
    print(f"z_tilde = {z_val}")
    print(f"I_xx    = {compute_i_xx(t, L_B, L_RS, L_FS, z_val, n_t, n_b, A_s)}")
    print(f"J       = {compute_torsional_constant_j(L_B, L_RS, L_FS)}")

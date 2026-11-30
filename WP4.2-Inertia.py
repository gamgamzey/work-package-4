import math

# Labels / Variables:
# t     : wall thickness
# L_B   : base/bay length parameter in the section geometry
# L_RS  : length of the rear spar
# L_FS  : length of the front spar
# delta : difference between front and rear spar lengths (L_FS - L_RS)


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


# Compute the area moment of inertia I_xx for the spar cross-section.
def compute_i_xx(t: float, L_B: float, L_RS: float, L_FS: float) -> float:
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

    return t * (term1 + term2 + term3 - term4)


# Compute the torsional constant J for the spar cross-section.
def compute_torsional_constant_j(L_B: float, L_RS: float, L_FS: float) -> float:
    delta = L_FS - L_RS
    denom_base = _base_length(L_B, L_RS, L_FS, delta)

    numerator = 4.0 * (L_B**2) * ((L_RS + delta / 2.0) ** 2)
    return numerator / denom_base


import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from scipy.integrate import quad

# ==========================================
# PART 1: AERODYNAMIC DATA IMPORT & INTERPOLATION
# ==========================================
def load_xflr5_spanwise(filename):
    # Skip the 20 metadata/header lines and read the 38 spanwise rows
    data = np.genfromtxt(filename, skip_header=20, max_rows=38)

    # Keep only the right half-wing (y >= 0) for root-to-tip integration
    right_wing = data[data[:, 0] >= 0]

    y = right_wing[:, 0]
    chord = right_wing[:, 1]
    cl = right_wing[:, 3]
    cd = right_wing[:, 4] + right_wing[:, 5]  # Total Cd = profile drag + induced drag
    cm = right_wing[:, 7]  # CmAirf@chord/4
    return y, chord, cl, cd, cm


y0, c0, cl0, cd0, cm0 = load_xflr5_spanwise("MainWing_a=0.00_v=10.00ms.txt")
y10, c10, cl10, cd10, cm10 = load_xflr5_spanwise("MainWing_a=10.00_v=10.00ms.txt")

c_func = interp1d(y10, c10, kind="cubic", fill_value="extrapolate")
CL0_func = interp1d(y0, cl0, kind="cubic", fill_value="extrapolate")
CL10_func = interp1d(y10, cl10, kind="cubic", fill_value="extrapolate")
CD0_func = interp1d(y0, cd0, kind="cubic", fill_value="extrapolate")
CD10_func = interp1d(y10, cd10, kind="cubic", fill_value="extrapolate")
Cm0_func = interp1d(y0, cm0, kind="cubic", fill_value="extrapolate")
Cm10_func = interp1d(y10, cm10, kind="cubic", fill_value="extrapolate")

# Shared geometry & structural/inertial parameters
b_half = 9.10
b = 2 * b_half
S_ref = 2 * quad(c_func, 0, b_half)[0]

W = 85064.472
g = 9.81
W_wing = 0.06954 * W
m_mlg = 193.0
y_mlg = 2.30
x_ac_frac = 0.25
x_ea_frac = 0.425
x_cg_frac = 0.40


def w_inertial(y):
    return (W_wing / S_ref) * c_func(y)


def x_ac(y):
    return x_ac_frac * c_func(y)


def x_ea(y):
    return x_ea_frac * c_func(y)


def x_cg(y):
    return x_cg_frac * c_func(y)


def x_mlg(y):
    return 0.70 * c_func(y)


def compute_load_case(n, V_e):
    q = 0.5 * 1.225 * V_e**2
    CL_des = n * W / (q * S_ref)

    def cl0_weight(y):
        return CL0_func(y) * c_func(y)

    def cl10_weight(y):
        return CL10_func(y) * c_func(y)

    CL0_wing = (2 / S_ref) * quad(cl0_weight, 0, b_half)[0]
    CL10_wing = (2 / S_ref) * quad(cl10_weight, 0, b_half)[0]

    alpha_deg = 0.0 + (10.0 - 0.0) * (CL_des - CL0_wing) / (CL10_wing - CL0_wing)
    alpha_rad = np.radians(alpha_deg)

    def make_coef_at_flight(c0_func, c10_func):
        def coef_func(y):
            return c0_func(y) + (alpha_deg / 10.0) * (c10_func(y) - c0_func(y))
        return coef_func

    Cl_des = make_coef_at_flight(CL0_func, CL10_func)
    Cd_des = make_coef_at_flight(CD0_func, CD10_func)
    Cm_des = make_coef_at_flight(Cm0_func, Cm10_func)

    def L_prime(y):
        return q * c_func(y) * Cl_des(y)

    def D_prime(y):
        return q * c_func(y) * Cd_des(y)

    def M_prime(y):
        return q * (c_func(y)**2) * Cm_des(y)

    def N_prime(y):
        return L_prime(y) * np.cos(alpha_rad) + D_prime(y) * np.sin(alpha_rad)

    def qz(y):
        return N_prime(y) - n * w_inertial(y)

    def t_dist(y):
        return (
            M_prime(y)
            + N_prime(y) * (x_ea(y) - x_ac(y))
            - n * w_inertial(y) * (x_ea(y) - x_cg(y))
        )

    p_mlg = n * m_mlg * g
    t_mlg = n * m_mlg * g * (x_ea(y_mlg) - x_mlg(y_mlg))

    def S(y):
        s_val = quad(qz, y, b_half)[0]
        if y <= y_mlg:
            s_val -= p_mlg
        return s_val

    def M(y):
        def moment_integrand(theta):
            return (theta - y) * qz(theta)
        m_val = quad(moment_integrand, y, b_half)[0]
        if y <= y_mlg:
            m_val -= p_mlg * (y_mlg - y)
        return m_val

    def T(y):
        t_val = quad(t_dist, y, b_half)[0]
        if y <= y_mlg:
            t_val -= t_mlg
        return t_val

    y_vals = np.linspace(0, b_half, 200)
    S_vals = np.array([S(y) for y in y_vals])
    M_vals = np.array([M(y) for y in y_vals])
    T_vals = np.array([T(y) for y in y_vals])

    df = pd.DataFrame({
        "y": y_vals,
        "S": S_vals,
        "M": M_vals,
        "T": T_vals,
    })
    return df


# ==========================================
# RUN POSITIVE & NEGATIVE LOAD CASES + EXPORT
# ==========================================
df_pos = compute_load_case(n=2.924, V_e=78.20)
df_pos.to_csv("internal_loads_positive.csv", index=False)

df_neg = compute_load_case(n=-1.0, V_e=97.2)
df_neg.to_csv("internal_loads_negative.csv", index=False)
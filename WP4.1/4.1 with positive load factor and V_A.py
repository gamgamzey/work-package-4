import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from scipy.integrate import quad

#part 1: Aerodynamic Data Import & Interpolation

def load_xflr5_spanwise(filename):
    #skip the 20 metadata/header lines and read the 38 spanwise rows
    data = np.genfromtxt(filename, skip_header=20, max_rows=38)

    #keep only the right half-wing (y >= 0) for root-to-tip integration
    right_wing = data[data[:, 0] >= 0]  #NOTE TO SELF: this is a mask over the original data

    y = right_wing[:, 0]
    chord = right_wing[:, 1]
    cl = right_wing[:, 3]
    cd = right_wing[:, 4] + right_wing[:, 5] #Overleaf!
    #total Cd = profile drag Cd + induced drag Cd
    cm = right_wing[:, 7]  # CmAirf@chord/4
    return y, chord, cl, cd, cm


#load both alpha = 0 deg and alpha = 10 deg exports using the def. function
y0, c0, cl0, cd0, cm0 = load_xflr5_spanwise("MainWing_a=0.00_v=10.00ms.txt")
y10, c10, cl10, cd10, cm10 = load_xflr5_spanwise("MainWing_a=10.00_v=10.00ms.txt")

#create callable functions along the wingspan
c_func = interp1d(y10, c10, kind="cubic", fill_value="extrapolate")
CL0_func = interp1d(y0, cl0, kind="cubic", fill_value="extrapolate")
CL10_func = interp1d(y10, cl10, kind="cubic", fill_value="extrapolate")
CD0_func = interp1d(y0, cd0, kind="cubic", fill_value="extrapolate")
CD10_func = interp1d(y10, cd10, kind="cubic", fill_value="extrapolate")
Cm0_func = interp1d(y0, cm0, kind="cubic", fill_value="extrapolate")
Cm10_func = interp1d(y10, cm10, kind="cubic", fill_value="extrapolate")

#part 2: Load Scaling

#dummy values (where do i get the rest of these from?)
b_half = 9.10
b = 2 * b_half
S_ref = 2 * quad(c_func, 0, b_half)[0] #Overleaf!
#for S_ref: computes definite integral using quad function, y-coord. values from c_func
#NOTE TO SELF: the quad function returns a tuple, gotta take the first item

#TODO: how do i get these dummy values? Anna said they'll come later
n = 2.924 #load factor
W = 85064.472 #aircraft weight
V_e = 78.20 #equivalent speed, might change
q = 1/2 * 1.225 * V_e**2 #dynamic pressure

#1. wing design load coefficient
CL_des = n * W /(q * S_ref) #Overleaf!

#inside of the integral for the global wing CL
def cl0_weight(y):
    return CL0_func(y) * c_func(y)

def cl10_weight(y):
    return CL10_func(y) * c_func(y)

#global wing CL at alpha = 0 and alpha = 10 deg
CL0_wing = (2 / S_ref) * quad(cl0_weight, 0, b_half)[0] #Overleaf! (make sure that cl0_weight is inside an integral!)
CL10_wing = (2 / S_ref) * quad(cl10_weight, 0, b_half)[0] #Overleaf!

#req. a.o.a. from lift-curve slope
alpha_deg = 0.0 + (10.0 - 0.0) * (CL_des - CL0_wing) / (CL10_wing - CL0_wing) #Overleaf!
alpha_rad = np.radians(alpha_deg) #Overleaf?

#2. interpolate distributions at alpha_deg using interp1d (did not want to lambda function it)
def make_coef_at_flight(c0_func, c10_func):
    def coef_func(y):
        return c0_func(y) + (alpha_deg / 10.0) * (c10_func(y) - c0_func(y))
    return coef_func

#NOTE TO SELF: coefficients for the airfoil, not the entire wing!!!
Cl_des = make_coef_at_flight(CL0_func, CL10_func) #Overleaf! (make sure to use the func. above for the eq.)
Cd_des = make_coef_at_flight(CD0_func, CD10_func) #Overleaf!
Cm_des = make_coef_at_flight(Cm0_func, Cm10_func) #Overleaf!

#3. dimensional loads and pitching moment per unit span (formula to put on Overleaf!!)
def L_prime(y):
    l_prime = q * c_func(y) * Cl_des(y) #Overleaf!
    return l_prime

def D_prime(y):
    d_prime = q * c_func(y) * Cd_des(y) #Overleaf!
    return d_prime

def M_prime(y): #at quarter-chord
    m_prime = q * (c_func(y)**2) * Cm_des(y) #Overleaf!
    return m_prime

#4. normal force perp. to chord line
def N_prime(y):
    n_prime = L_prime(y) * np.cos(alpha_rad) + D_prime(y) * np.sin(alpha_rad) #Overleaf!
    return n_prime

#part 3: Internal Loads Integration (proper 4.1)

#inputs: dummy inertial load distribution and chordwise positions
#TODO: change these dummy values later!
g = 9.81
W_wing = 0.06954 * W #wing weight
m_mlg = 193.0 #main landing gear mass from WP3 (single leg mass!)
y_mlg = 2.30 #spanwise location of mlg
x_ac_frac = 0.25 #aerodynamic center frac.
x_ea_frac = 0.4457 #value as taken from the centroid function of WP4.2
#elastic (so shear) center frac. (subject to change later)
x_cg_frac = 0.4 #center of gravity frac.

#added fuel mass
W_fuel = 2584.0 * g             # fuel, both wings, MTOM
W_mass = W_wing + W_fuel

#Overleaf for all functions below!

#distributing weight of wing along chord
def w_inertial(y):
    return (W_mass / S_ref) * c_func(y)

#pos. of values along chord
def x_ac(y):
    return x_ac_frac * c_func(y)

def x_ea(y):
    return x_ea_frac * c_func(y)

def x_cg(y):
    return x_cg_frac * c_func(y)

def x_mlg(y):
    return 0.70 * c_func(y) #mounted to rear spar at 0.70c

#net distributed vertical load
def qz(y):
    return N_prime(y) - n * w_inertial(y)

#net distributed torque
def t_dist(y):
    return M_prime(y) + N_prime(y) * (x_ea(y) - x_ac(y)) - n * w_inertial(y) * (x_ea(y) - x_cg(y))

#point load and torque for mlg at y = 2.30m
p_mlg = n * m_mlg * g
t_mlg = n * m_mlg * g * (x_ea(y_mlg) - x_mlg(y_mlg))

#integrating distributed loads to get shear, bending moment and torsion
def S(y): #shear
    s_val = quad(qz, y, b_half)[0]
    if y <= y_mlg:
        s_val -= p_mlg
    return s_val

def M(y):  #moment
    def moment_integrand(theta):
        return (theta - y) * qz(theta)
    m_val = quad(moment_integrand, y, b_half)[0]
    if y <= y_mlg:
        m_val -= p_mlg * (y_mlg - y)
    return m_val

def T(y):  #torque
    t_val = quad(t_dist, y, b_half)[0]
    if y <= y_mlg:
        t_val -= t_mlg
    return t_val

y_plot = np.linspace(0, b_half, 200)
S_plot = np.array([S(y) for y in y_plot])
M_plot = np.array([M(y) for y in y_plot])
T_plot = np.array([T(y) for y in y_plot])

fig, ax = plt.subplots(3, 1, sharex=True)
ax[0].plot(y_plot, S_plot); ax[0].set_ylabel("Shear [N]")
ax[0].set_xlabel("y [m]")
ax[1].plot(y_plot, M_plot); ax[1].set_ylabel("Moment [Nm]")
ax[1].set_xlabel("y [m]")
ax[2].plot(y_plot, T_plot); ax[2].set_ylabel("Torque [Nm]")
ax[2].set_xlabel("y [m]")
plt.tight_layout()
plt.show()

results = pd.DataFrame({
    "y [m]": y_plot,
    "Shear [N]": S_plot,
    "Bending Moment [Nm]": M_plot,
    "Torque [Nm]": T_plot,
    "Lift per unit span [N/m]": [L_prime(y) for y in y_plot],
    "Drag per unit span [N/m]": [D_prime(y) for y in y_plot],
    "Normal Force per unit span [N/m]": [N_prime(y) for y in y_plot]
})

results.to_csv("loads_positive.csv", index=False)

print("hey")
#print(q)

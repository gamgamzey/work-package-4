import numpy as np, pandas as pd
from scipy.interpolate import interp1d
from scipy.integrate import quad

F0  = "MainWing_a=0.00_v=10.00ms.txt"
F10 = "MainWing_a=10.00_v=10.00ms.txt"

#constants
b_half = 9.115; g = 9.80665; rho0 = 1.225
m_wing_half = 301.5; m_fuel_half_mtom = 1292.0; m_mlg = 193.0; y_mlg = 2.30
x_ac_f, x_ea_f, x_cg_f, x_mlg_f = 0.25, 0.4457, 0.40, 0.70

def load(fn):
    d = np.genfromtxt(fn, skip_header=21, max_rows=38)  
    r = d[d[:, 0] >= 0]
    return r[:,0], r[:,1], r[:,3], r[:,4]+r[:,5], r[:,7]

y0, c0, cl0, cd0, cm0 = load(F0)
y1, c1, cl1, cd1, cm1 = load(F10)
mk = lambda y, v: interp1d(y, v, kind="cubic", fill_value="extrapolate")
c_f = mk(y1, c1)
CL0f, CL1f, CD0f, CD1f, CM0f, CM1f = (mk(y0,cl0), mk(y1,cl1), mk(y0,cd0), mk(y1,cd1), mk(y0,cm0), mk(y1,cm1))

S_ref = 2*quad(c_f, 0, b_half)[0]
CL0w  = 2/S_ref*quad(lambda y: CL0f(y)*c_f(y), 0, b_half)[0]
CL1w  = 2/S_ref*quad(lambda y: CL1f(y)*c_f(y), 0, b_half)[0]
shape = lambda y: c_f(y)          # mass per unit span ∝ c(y)
I_shape = quad(shape, 0, b_half)[0]

def root_loads(name, m, m_fuel_h, Ve, n):
    W = m*g; q = 0.5*rho0*Ve**2
    a = 10*(n*W/(q*S_ref) - CL0w)/(CL1w - CL0w); ar = np.radians(a)
    I = lambda f0, f1: (lambda y: f0(y) + a/10*(f1(y)-f0(y)))
    Cl, Cd, Cm = I(CL0f,CL1f), I(CD0f,CD1f), I(CM0f,CM1f)
    Np = lambda y: q*c_f(y)*(Cl(y)*np.cos(ar) + Cd(y)*np.sin(ar))
    Mp = lambda y: q*c_f(y)**2*Cm(y)
    wi = lambda y: n*g*(m_wing_half+m_fuel_h)*shape(y)/I_shape
    qz = lambda y: Np(y) - wi(y)
    td = lambda y: (Mp(y) + Np(y)*(x_ea_f-x_ac_f)*c_f(y) - wi(y)*(x_ea_f-x_cg_f)*c_f(y))
    P  = n*m_mlg*g
    T_mlg = P*(x_ea_f - x_mlg_f)*c_f(y_mlg)           # subtracted, same as your code
    S0 = quad(qz, 0, b_half)[0] - P
    M0 = quad(lambda y: y*qz(y), 0, b_half)[0] - P*y_mlg
    T0 = quad(td, 0, b_half)[0] - T_mlg
    return dict(LC=name, Ve=Ve, n=n, alpha=round(a,2), S0=round(S0), M0=round(M0), T0=round(T0))

fh = m_fuel_half_mtom
N = 2.924
# (name, mass [kg], fuel per half-wing [kg], V_E [m/s], n) -- all 18 non-flap cases of Table 4.3
cases = [
 ("LC-01 A OEW",  5083, 0,  59.9,  N), ("LC-02 C OEW",  5083, 0,  97.2,  N), ("LC-03 D OEW",  5083, 0, 121.5, N),
 ("LC-04 E OEW",  5083, 0, 121.5,  0), ("LC-05 F OEW",  5083, 0,  97.2, -1), ("LC-06 H OEW",  5083, 0,  35.0, -1),
 ("LC-09 A ZFW",  6093, 0,  65.5,  N), ("LC-10 C ZFW",  6093, 0,  97.2,  N), ("LC-11 D ZFW",  6093, 0, 121.5, N),
 ("LC-12 E ZFW",  6093, 0, 121.5,  0), ("LC-13 F ZFW",  6093, 0,  97.2, -1), ("LC-14 H ZFW",  6093, 0,  38.3, -1),
 ("LC-17 A MTOM", 8677, fh, 78.2,  N), ("LC-18 C MTOM", 8677, fh, 97.2,  N), ("LC-19 D MTOM", 8677, fh, 121.5, N),
 ("LC-20 E MTOM", 8677, fh, 121.5, 0), ("LC-21 F MTOM", 8677, fh, 97.2, -1), ("LC-22 H MTOM", 8677, fh, 45.7, -1),
]
# flap cases LC-07, 08, 15, 16, 23, 24 are excluded (Assumption 3)

if __name__ == "__main__":
    print(f"S_ref={S_ref:.3f} m2  CL0={CL0w:.4f}  CL10={CL1w:.4f}")
    df = pd.DataFrame([root_loads(*c) for c in cases]); print(df.to_string(index=False))
    print("\nmax S0:", df.loc[df.S0.idxmax(),"LC"], "| max M0:", df.loc[df.M0.idxmax(),"LC"],
          "| max +T0:", df.loc[df.T0.idxmax(),"LC"], "| min S0:", df.loc[df.S0.idxmin(),"LC"],
          "| min M0:", df.loc[df.M0.idxmin(),"LC"], "| min T0:", df.loc[df.T0.idxmin(),"LC"])
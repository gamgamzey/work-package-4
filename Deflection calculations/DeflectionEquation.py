import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy as sp
import scipy.interpolate as spi

# 1. Load wingbox cross-sectional geometry data
geom_data = pd.read_csv("wingbox_y_Ixx_J-v2.csv")
y_geom = np.array(geom_data["y"])
Ixx_data = np.array(geom_data["I_xx"])
J_data = np.array(geom_data["J"])

E = 73.1e9  # Young's modulus [Pa] (bending)
G = 28.0e9  # Shear modulus [Pa] (torsion)

Ixx_function = spi.interp1d(
    y_geom, Ixx_data, kind="previous", fill_value="extrapolate"
)
J_function = spi.interp1d(
    y_geom, J_data, kind="previous", fill_value="extrapolate"
)

load_files = {
    "positive": "internal_loads_positive.csv",
    "negative": "internal_loads_negative.csv",
}

moment_data_by_case = {}
theta_results = {}
results_by_case = {}

for case_name, filename in load_files.items():
  loads_df = pd.read_csv(filename)
  y_loads = np.array(loads_df["y"])
  moment_data = np.array(loads_df["M"])
  torque_data = np.array(loads_df["T"])

  moment_data_by_case[case_name] = moment_data

  torque_function = spi.interp1d(
      y_loads, torque_data, kind="cubic", fill_value="extrapolate"
  )
  moment_function = spi.interp1d(
      y_loads, moment_data, kind="cubic", fill_value="extrapolate"
  )

  # Fine spanwise evaluation grid
  y_grid = np.linspace(y_loads[0], y_loads[-1], 500)

  # Bending: v''(y) = -M(y) / (E * Ixx(y)), with v(0) = 0 and dv/dy(0) = 0
  m_vals = moment_function(y_grid)
  d2v_dy2_vals = -m_vals / (E * Ixx_function(y_grid))
  dv_dy_vals = sp.integrate.cumulative_trapezoid(
      d2v_dy2_vals, y_grid, initial=0.0
  )
  v_vals = sp.integrate.cumulative_trapezoid(dv_dy_vals, y_grid, initial=0.0)

  # Torsion / Twist: d(theta)/dy = T(y) / (G * J(y)), with theta(0) = 0
  dtheta_dy_vals = torque_function(y_grid) / (G * J_function(y_grid))
  theta_vals = sp.integrate.cumulative_trapezoid(
      dtheta_dy_vals, y_grid, initial=0.0
  )

  theta_results[case_name] = theta_vals[-1]
  results_by_case[case_name] = {
      "y": y_grid,
      "v": v_vals,
      "theta": theta_vals,
  }

  print(f"[{case_name.upper()}] Tip twist: {theta_vals[-1]:.6f} rad")
  print(f"[{case_name.upper()}] Tip deflection: {v_vals[-1]:.6f} m")

# 2. Explicit 2x2 grid:
#    Top row    -> Deflection v(y)  [Left: Positive, Right: Negative]
#    Bottom row -> Twist theta(y)   [Left: Positive, Right: Negative]
fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharex=True)
fig.suptitle(
    "Wingbox Bending Deflection and Twist by Load Case", fontsize=14
)

pos = results_by_case["positive"]
neg = results_by_case["negative"]

# [0, 0] Top-Left: Positive Deflection
axes[0, 0].plot(pos["y"], pos["v"], color="tab:blue", linewidth=2)
axes[0, 0].set_title("Positive — Bending Deflection")
axes[0, 0].set_ylabel("Deflection v(y) [m]")
axes[0, 0].grid(True, linestyle="--", alpha=0.5)

# [0, 1] Top-Right: Negative Deflection
axes[0, 1].plot(neg["y"], neg["v"], color="tab:red", linewidth=2)
axes[0, 1].set_title("Negative — Bending Deflection")
axes[0, 1].grid(True, linestyle="--", alpha=0.5)

# [1, 0] Bottom-Left: Positive Twist
axes[1, 0].plot(pos["y"], pos["theta"], color="tab:blue", linewidth=2)
axes[1, 0].set_title("Positive — Twist")
axes[1, 0].set_xlabel("Spanwise Coordinate y [m]")
axes[1, 0].set_ylabel("Twist θ(y) [rad]")
axes[1, 0].grid(True, linestyle="--", alpha=0.5)

# [1, 1] Bottom-Right: Negative Twist
axes[1, 1].plot(neg["y"], neg["theta"], color="tab:red", linewidth=2)
axes[1, 1].set_title("Negative — Twist")
axes[1, 1].set_xlabel("Spanwise Coordinate y [m]")
axes[1, 1].grid(True, linestyle="--", alpha=0.5)

plt.tight_layout()
plt.show()
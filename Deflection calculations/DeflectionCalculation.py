import numpy as np
import pandas as pd
import scipy.interpolate as spi
from scipy.integrate import quad

E = 73.1e9  # Young's modulus [Pa]
G = 28.0e9  # Shear modulus [Pa]

# ============================================================
# SECTION 1: SPANWISE INERTIA FUNCTIONS FOR THE THREE OPTIONS
# ============================================================

# OPTION 1: Zero Stringers (Unstiffened Skin)
def Ixx_option1_function(y):
    return 6.435945e-05 - 1.349324e-05*y + 9.429726e-07*y**2 - 2.196649e-08*y**3

def J_option1_function(y):
    return 2.004028e-04 - 4.201533e-05*y + 2.936233e-06*y**2 - 6.839936e-08*y**3


# OPTION 2: Bottom Stringers Only (n_t = 0, n_b > 0)
def Ixx_option2_function(y):
    return 5.971365e-05 - 1.222557e-05*y + 8.323139e-07*y**2 - 1.883181e-08*y**3

def J_option2_function(y):
    return 1.717738e-04 - 3.601314e-05*y + 2.516771e-06*y**2 - 5.862803e-08*y**3


# OPTION 3: Symmetric Stringers (n_t = n_b > 0)
def Ixx_option3_function(y):
    return 6.084430e-05 - 1.171686e-05*y + 7.461914e-07*y**2 - 1.569035e-08*y**3

def J_option3_function(y):
    return 1.431449e-04 - 3.001095e-05*y + 2.097309e-06*y**2 - 4.885669e-08*y**3


design_options = {
    "Option 1: Zero Stringers": {
        "Ixx": Ixx_option1_function,
        "J": J_option1_function
    },
    "Option 2: Bottom Stringers Only": {
        "Ixx": Ixx_option2_function,
        "J": J_option2_function
    },
    "Option 3: Symmetric Stringers": {
        "Ixx": Ixx_option3_function,
        "J": J_option3_function
    }
}

# Input files must be in the same folder as this script.
load_files = {
    "positive": "loads_positive_new.csv",
    "negative": "loads_negative_new.csv"
}

# Number of spanwise points exported for each response curve.
N_POINTS = 500

# ============================================================
# SECTION 2: EXPORT SPANWISE INERTIA / RIGIDITY DATA
# ============================================================

y_geom = np.linspace(0.0, 9.10, 200)
inertia_rows = []

for option_name, properties in design_options.items():
    Ixx_values = properties["Ixx"](y_geom)
    J_values = properties["J"](y_geom)

    for y, Ixx, J in zip(y_geom, Ixx_values, J_values):
        inertia_rows.append({
            "design_option": option_name,
            "y [m]": y,
            "Ixx [m^4]": Ixx,
            "J [m^4]": J,
            "GJ [N m^2]": G * J
        })

pd.DataFrame(inertia_rows).to_csv(
    "inertial_properties_all_options.csv", index=False
)

# ============================================================
# SECTION 3: CALCULATE AND EXPORT DEFLECTION / TWIST DATA
# ============================================================

all_response_rows = []

for option_name, properties in design_options.items():
    Ixx_function = properties["Ixx"]
    J_function = properties["J"]

    print("\n" + "=" * 65)
    print(option_name)
    print("=" * 65)

    for case_name, filename in load_files.items():

        # Read the new CSV format.
        loads_df = pd.read_csv(filename)
        loads_df.columns = loads_df.columns.str.strip()

        required_columns = [
            "y [m]",
            "Bending Moment [Nm]",
            "Torque [Nm]"
        ]
        missing = [col for col in required_columns if col not in loads_df.columns]
        if missing:
            raise ValueError(
                f"{filename} is missing required column(s): {missing}. "
                f"Found columns: {list(loads_df.columns)}"
            )

        y_loads = loads_df["y [m]"].to_numpy(dtype=float)
        moment_data = loads_df["Bending Moment [Nm]"].to_numpy(dtype=float)
        torque_data = loads_df["Torque [Nm]"].to_numpy(dtype=float)

        # Ensure the interpolation coordinates are increasing.
        sort_indices = np.argsort(y_loads)
        y_loads = y_loads[sort_indices]
        moment_data = moment_data[sort_indices]
        torque_data = torque_data[sort_indices]

        if len(y_loads) < 4:
            raise ValueError(
                f"{filename} needs at least four data points for cubic interpolation."
            )
        if np.any(np.diff(y_loads) <= 0):
            raise ValueError(f"{filename} contains duplicate spanwise coordinates.")

        moment_function = spi.interp1d(
            y_loads, moment_data, kind="cubic", bounds_error=True
        )
        torque_function = spi.interp1d(
            y_loads, torque_data, kind="cubic", bounds_error=True
        )

        y_grid = np.linspace(y_loads[0], y_loads[-1], N_POINTS)
        y_start = y_loads[0]

        # Bending curvature.
        def curvature(s):
            return -float(moment_function(s)) / (E * float(Ixx_function(s)))

        # Integrate curvature once to obtain slope.
        def slope_at(y):
            return quad(curvature, y_start, y)[0]

        slope_vals = np.array([slope_at(y) for y in y_grid])

        # Integrate slope to obtain deflection.
        def deflection_at(y):
            return quad(slope_at, y_start, y)[0]

        v_vals = np.array([deflection_at(y) for y in y_grid])

        # Integrate twist rate to obtain angle of twist.
        def twist_rate(s):
            return float(torque_function(s)) / (G * float(J_function(s)))

        theta_vals = np.array([
            quad(twist_rate, y_start, y)[0]
            for y in y_grid
        ])

        for y, slope, deflection, twist in zip(
            y_grid, slope_vals, v_vals, theta_vals
        ):
            all_response_rows.append({
                "design_option": option_name,
                "load_case": case_name,
                "y [m]": y,
                "slope [rad]": slope,
                "deflection [m]": deflection,
                "twist [rad]": twist
            })

        print(f"\n[{case_name.upper()} LOAD CASE]")
        print(f"Tip deflection: {v_vals[-1]:.6f} m")
        print(f"Tip twist: {theta_vals[-1]:.6f} rad")

# One combined response file contains all 3 options and both load cases.
response_df = pd.DataFrame(all_response_rows)
response_df.to_csv("wingbox_response_all_options.csv", index=False)

print("\nExport complete.")
print("Created:")
print("  1. inertial_properties_all_options.csv")
print("  2. wingbox_response_all_options.csv")

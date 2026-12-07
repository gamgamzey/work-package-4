import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.interpolate as spi
from scipy.integrate import cumulative_simpson



E = 73.1e9  # Young's modulus [Pa]
G = 28.0e9  # Shear modulus [Pa]


# ============================================================
# OPTION 1: Zero Stringers (Unstiffened Skin)
# ============================================================

def Ixx_option1_function(y):
    return 6.435945e-05 - 1.349324e-05*y + 9.429726e-07*y**2 - 2.196649e-08*y**3

def J_option1_function(y):
    return 2.004028e-04 - 4.201533e-05*y + 2.936233e-06*y**2 - 6.839936e-08*y**3


# ============================================================
# OPTION 2: Bottom Stringers Only (n_t = 0, n_b > 0)
# ============================================================

def Ixx_option2_function(y):
    return 5.971365e-05 - 1.222557e-05*y + 8.323139e-07*y**2 - 1.883181e-08*y**3

def J_option2_function(y):
    return 1.717738e-04 - 3.601314e-05*y + 2.516771e-06*y**2 - 5.862803e-08*y**3


# ============================================================
# OPTION 3: Symmetric Stringers (n_t = n_b > 0)
# ============================================================

def Ixx_option3_function(y):
    return 6.084430e-05 - 1.171686e-05*y + 7.461914e-07*y**2 - 1.569035e-08*y**3

def J_option3_function(y):
    return 1.431449e-04 - 3.001095e-05*y + 2.097309e-06*y**2 - 4.885669e-08*y**3


# ============================================================
# DEFINE THE THREE DESIGN OPTIONS
# ============================================================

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


# ============================================================
# INPUT LOAD FILES
# ============================================================

load_files = {
    "positive": "loads_positive_new.csv",
    "negative": "loads_negative_new.csv"
}

N_POINTS = 500


# ============================================================
# SECTION 1: SPANWISE INERTIAL PROPERTIES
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

inertia_df = pd.DataFrame(inertia_rows)

inertia_df.to_csv("inertial_properties_all_options.csv", index=False)


# ============================================================
# SECTION 2: CALCULATE DEFLECTION AND TWIST
#
# FASTER NUMERICAL INTEGRATION:
# cumulative_simpson replaces repeated nested quad calls.
#
# Curvature -> slope -> deflection
# Twist rate -> angle of twist
# ============================================================

all_response_rows = []
results_by_option = {}

for option_name, properties in design_options.items():

    Ixx_function = properties["Ixx"]
    J_function = properties["J"]

    results_by_option[option_name] = {}

    print("\n" + "=" * 65)
    print(option_name)
    print("=" * 65)

    for case_name, filename in load_files.items():

        # ----------------------------------------------------
        # READ NEW CSV FILE FORMAT
        # ----------------------------------------------------

        loads_df = pd.read_csv(filename)
        loads_df.columns = loads_df.columns.str.strip()

        required_columns = [
            "y [m]",
            "Bending Moment [Nm]",
            "Torque [Nm]"
        ]

        missing = [
            col for col in required_columns
            if col not in loads_df.columns
        ]

        if missing:
            raise ValueError(
                f"{filename} is missing columns: {missing}. "
                f"Available columns: {list(loads_df.columns)}"
            )

        y_loads = loads_df["y [m]"].to_numpy(dtype=float)
        moment_data = loads_df["Bending Moment [Nm]"].to_numpy(dtype=float)
        torque_data = loads_df["Torque [Nm]"].to_numpy(dtype=float)

        # Ensure spanwise coordinates are increasing.
        sort_indices = np.argsort(y_loads)

        y_loads = y_loads[sort_indices]
        moment_data = moment_data[sort_indices]
        torque_data = torque_data[sort_indices]

        if len(y_loads) < 4:
            raise ValueError(
                f"{filename} needs at least four points for cubic interpolation."
            )

        if np.any(np.diff(y_loads) <= 0):
            raise ValueError(
                f"{filename} contains duplicate spanwise coordinates."
            )

        # ----------------------------------------------------
        # CUBIC INTERPOLATION OF INTERNAL LOADS
        # ----------------------------------------------------

        moment_function = spi.interp1d(
            y_loads,
            moment_data,
            kind="cubic",
            bounds_error=True
        )

        torque_function = spi.interp1d(
            y_loads,
            torque_data,
            kind="cubic",
            bounds_error=True
        )

        y_grid = np.linspace(
            y_loads[0],
            y_loads[-1],
            N_POINTS
        )

        # ----------------------------------------------------
        # BENDING CURVATURE
        # ----------------------------------------------------

        moment_grid = moment_function(y_grid)
        Ixx_grid = Ixx_function(y_grid)

        curvature_grid = -moment_grid / (E * Ixx_grid)

        # ----------------------------------------------------
        # FIRST INTEGRATION: BENDING SLOPE
        #
        # Root slope = 0
        # ----------------------------------------------------

        slope_vals = cumulative_simpson(curvature_grid, x=y_grid, initial=0.0)

        # ----------------------------------------------------
        # SECOND INTEGRATION: BENDING DEFLECTION
        #
        # Root deflection = 0
        # ----------------------------------------------------

        v_vals = cumulative_simpson(slope_vals, x=y_grid, initial=0.0)

        # ----------------------------------------------------
        # TORSIONAL TWIST RATE
        # ----------------------------------------------------

        torque_grid = torque_function(y_grid)
        J_grid = J_function(y_grid)

        twist_rate_grid = torque_grid / (G * J_grid)

        # ----------------------------------------------------
        # INTEGRATION: ANGLE OF TWIST
        #
        # Root twist = 0
        # ----------------------------------------------------

        theta_vals = cumulative_simpson(twist_rate_grid, x=y_grid, initial=0.0)

        # ----------------------------------------------------
        # STORE RESULTS FOR PLOTTING
        # ----------------------------------------------------

        results_by_option[option_name][case_name] = {
            "y": y_grid,
            "slope": slope_vals,
            "v": v_vals,
            "theta": theta_vals
        }

        # ----------------------------------------------------
        # STORE RESULTS FOR CSV EXPORT
        # ----------------------------------------------------

        for y, slope, deflection, twist in zip(
            y_grid,
            slope_vals,
            v_vals,
            theta_vals
        ):
            all_response_rows.append({
                "design_option": option_name,
                "load_case": case_name,
                "y [m]": y,
                "slope [rad]": slope,
                "deflection [m]": deflection,
                "twist [rad]": twist
            })

        # ----------------------------------------------------
        # PRINT TIP DEFLECTION AND TIP TWIST
        # ----------------------------------------------------

        print(f"\n[{case_name.upper()} LOAD CASE]")
        print(f"Tip deflection: {v_vals[-1]:.6f} m")
        print(f"Tip twist: {theta_vals[-1]:.6f} rad")


# ============================================================
# EXPORT ALL RESPONSE DATA TO CSV
# ============================================================

response_df = pd.DataFrame(all_response_rows)

response_df.to_csv("wingbox_response_all_options.csv", index=False)

print("\nCSV EXPORT COMPLETE:")
print("  inertial_properties_all_options.csv")
print("  wingbox_response_all_options.csv")


# ============================================================
# SECTION 3: PLOT SECOND MOMENT OF AREA AND TORSIONAL CONSTANT
# ============================================================

fig1, axes1 = plt.subplots(1, 2, figsize=(14, 5))

for option_name in design_options:
    option_data = inertia_df[inertia_df["design_option"] == option_name].sort_values("y [m]")
    axes1[0].plot(option_data["y [m]"], option_data["Ixx [m^4]"], linewidth=2.5, label=option_name)
    axes1[1].plot(option_data["y [m]"], option_data["J [m^4]"], linewidth=2.5, label=option_name)

axes1[0].set_xlabel("Spanwise Coordinate y [m]")
axes1[0].set_ylabel(r"Second Moment of Area $I_{xx}$ [m$^4$]")
axes1[0].set_title("Second Moment of Area along the Wing Span")
axes1[0].set_xlim(0.0, 9.10)
axes1[0].ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
axes1[0].grid(True, linestyle="--", alpha=0.5)
axes1[0].legend()

axes1[1].set_xlabel("Spanwise Coordinate y [m]")
axes1[1].set_ylabel(r"Torsional Constant $J$ [m$^4$]")
axes1[1].set_title("Torsional Constant along the Wing Span")
axes1[1].set_xlim(0.0, 9.10)
axes1[1].ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
axes1[1].grid(True, linestyle="--", alpha=0.5)
axes1[1].legend()

fig1.tight_layout()
fig1.savefig("wingbox_inertial_properties_all_options.png", dpi=300, bbox_inches="tight")


# ============================================================
# SECTION 4: PLOT BENDING DEFLECTION AND TORSIONAL TWIST
# 3 ROWS x 2 COLUMNS
#
# ROW 1: OPTION 1 - ZERO STRINGERS
# ROW 2: OPTION 2 - BOTTOM STRINGERS ONLY
# ROW 3: OPTION 3 - SYMMETRIC STRINGERS
#
# LEFT COLUMN: BENDING DEFLECTION
# RIGHT COLUMN: TORSIONAL TWIST
#
# All three deflection plots share identical symmetric
# y-axis limits and ticks. The same applies to all twist plots.
# ============================================================

fig2, axes2 = plt.subplots(
    3, 2,
    figsize=(14, 13),
    sharex=True
)

fig2.suptitle(
    "Wingbox Bending Deflection and Torsional Twist "
    "for Three Structural Design Options",
    fontsize=15,
    y=0.995
)

pad = 1.1

case_colours = {
    "positive": "tab:blue",
    "negative": "tab:red"
}

case_labels = {
    "positive": "Positive Load",
    "negative": "Negative Load"
}

option_order = list(design_options.keys())

# Find the maximum absolute deflection and twist across all
# design options and both load cases. Each quantity gets its
# own symmetric limits, shared by its three subplot rows.
global_deflection_max = max(np.max(np.abs(results_by_option[name][case]["v"])) for name in option_order for case in ["positive", "negative"])
global_twist_max = max(np.max(np.abs(results_by_option[name][case]["theta"])) for name in option_order for case in ["positive", "negative"])

deflection_limit = 1.1 * global_deflection_max
twist_limit = 1.1 * global_twist_max

response_span_end = max(results_by_option[name][case]["y"][-1] for name in option_order for case in ["positive", "negative"])

for i, option_name in enumerate(option_order):

    option_results = results_by_option[option_name]

    pos = option_results["positive"]
    neg = option_results["negative"]

    # --------------------------------------------------------
    # LEFT COLUMN: BENDING DEFLECTION
    # --------------------------------------------------------

    ax_def = axes2[i, 0]

    ax_def.plot(
        pos["y"],
        pos["v"],
        color=case_colours["positive"],
        linewidth=2,
        label=case_labels["positive"]
    )

    ax_def.plot(
        neg["y"],
        neg["v"],
        color=case_colours["negative"],
        linewidth=2,
        label=case_labels["negative"]
    )

    # Identical symmetric y-axis limits and ticks for all rows.
    ax_def.set_xlim(0.0, response_span_end)
    ax_def.set_ylim(-deflection_limit, deflection_limit)

    ax_def.axhline(
        0,
        color="black",
        linewidth=0.8,
        alpha=0.6
    )

    ax_def.set_title(
        f"{option_name} - Bending Deflection"
    )

    ax_def.set_ylabel("Deflection v(y) [m]")
    ax_def.legend()
    ax_def.grid(True, linestyle="--", alpha=0.5)

    # --------------------------------------------------------
    # RIGHT COLUMN: TORSIONAL TWIST
    # --------------------------------------------------------

    ax_twist = axes2[i, 1]

    ax_twist.plot(
        pos["y"],
        pos["theta"],
        color=case_colours["positive"],
        linewidth=2,
        label=case_labels["positive"]
    )

    ax_twist.plot(
        neg["y"],
        neg["theta"],
        color=case_colours["negative"],
        linewidth=2,
        label=case_labels["negative"]
    )

    # Identical symmetric y-axis limits and ticks for all rows.
    ax_twist.set_xlim(0.0, response_span_end)
    ax_twist.set_ylim(-twist_limit, twist_limit)

    ax_twist.axhline(
        0,
        color="black",
        linewidth=0.8,
        alpha=0.6
    )

    ax_twist.set_title(
        f"{option_name} - Torsional Twist"
    )

    ax_twist.set_ylabel("Twist θ(y) [rad]")
    ax_twist.legend()
    ax_twist.grid(True, linestyle="--", alpha=0.5)


# ============================================================
# COMMON X-AXIS LABELS AND SAVE FIGURES
# ============================================================

for ax in axes2[-1, :]:
    ax.set_xlabel("Spanwise Coordinate y [m]")

fig2.tight_layout(rect=[0, 0, 1, 0.975])

fig2.savefig(
    "deflection_and_twist_all_three_options.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nANALYSIS COMPLETE.")

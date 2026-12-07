import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ============================================================
# READ THE CSV FILES EXPORTED BY calculate_wingbox_response.py
# Keep these CSV files in the same folder as this script.
# ============================================================

inertia_df = pd.read_csv("inertial_properties_all_options.csv")
response_df = pd.read_csv("wingbox_response_all_options.csv")

design_option_order = [
    "Option 1: Zero Stringers",
    "Option 2: Bottom Stringers Only",
    "Option 3: Symmetric Stringers"
]

case_colours = {
    "positive": "tab:blue",
    "negative": "tab:red"
}

case_labels = {
    "positive": "Positive Load",
    "negative": "Negative Load"
}

# ============================================================
# FIGURE 1: SECOND MOMENT OF AREA AND TORSIONAL RIGIDITY
# ============================================================

fig1, axes1 = plt.subplots(1, 2, figsize=(14, 5))

for option_name in design_option_order:
    option_data = inertia_df[
        inertia_df["design_option"] == option_name
    ].sort_values("y [m]")

    axes1[0].plot(
        option_data["y [m]"],
        option_data["Ixx [m^4]"],
        linewidth=2.5,
        label=option_name
    )

    axes1[1].plot(
        option_data["y [m]"],
        option_data["GJ [N m^2]"],
        linewidth=2.5,
        label=option_name
    )

axes1[0].set_xlabel("Spanwise Coordinate y [m]")
axes1[0].set_ylabel(r"Second Moment of Area $I_{xx}$ [m$^4$]")
axes1[0].set_title("Second Moment of Area along the Wing Span")
axes1[0].ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
axes1[0].set_xlim(0, 9.10)
axes1[0].grid(True, linestyle="--", alpha=0.5)
axes1[0].legend()

axes1[1].set_xlabel("Spanwise Coordinate y [m]")
axes1[1].set_ylabel(r"Torsional Rigidity $GJ$ [N m$^2$]")
axes1[1].set_title("Torsional Rigidity along the Wing Span")
axes1[1].ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
axes1[1].set_xlim(0, 9.10)
axes1[1].grid(True, linestyle="--", alpha=0.5)
axes1[1].legend()

fig1.tight_layout()
fig1.savefig(
    "wingbox_inertial_properties_all_options.png",
    dpi=300,
    bbox_inches="tight"
)

# ============================================================
# FIGURE 2: DEFLECTION AND TWIST
# 3 ROWS x 2 COLUMNS
#
# ROW 1: OPTION 1 - ZERO STRINGERS
# ROW 2: OPTION 2 - BOTTOM STRINGERS ONLY
# ROW 3: OPTION 3 - SYMMETRIC STRINGERS
#
# LEFT COLUMN: BENDING DEFLECTION
# RIGHT COLUMN: TORSIONAL TWIST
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

for i, option_name in enumerate(design_option_order):

    ax_def = axes2[i, 0]
    ax_twist = axes2[i, 1]

    option_results = response_df[
        response_df["design_option"] == option_name
    ]

    # Store limits for symmetric vertical axes in each row.
    deflection_max = 0.0
    twist_max = 0.0

    for case_name in ["positive", "negative"]:

        case_data = option_results[
            option_results["load_case"] == case_name
        ].sort_values("y [m]")

        if case_data.empty:
            raise ValueError(
                f"No data found for {option_name}, load case {case_name}."
            )

        y = case_data["y [m]"].to_numpy()
        v = case_data["deflection [m]"].to_numpy()
        theta = case_data["twist [rad]"].to_numpy()

        ax_def.plot(
            y, v,
            color=case_colours[case_name],
            linewidth=2,
            label=case_labels[case_name]
        )

        ax_twist.plot(
            y, theta,
            color=case_colours[case_name],
            linewidth=2,
            label=case_labels[case_name]
        )

        deflection_max = max(deflection_max, np.max(np.abs(v)))
        twist_max = max(twist_max, np.max(np.abs(theta)))

    # Bending deflection formatting.
    ax_def.set_xlim(0.0, 9.10)
    ax_def.set_ylim(-pad * deflection_max, pad * deflection_max)
    ax_def.axhline(0, color="black", linewidth=0.8, alpha=0.6)
    ax_def.set_title(f"{option_name} - Bending Deflection")
    ax_def.set_ylabel("Deflection v(y) [m]")
    ax_def.legend()
    ax_def.grid(True, linestyle="--", alpha=0.5)

    # Torsional twist formatting.
    ax_twist.set_xlim(0.0, 9.10)
    ax_twist.set_ylim(-pad * twist_max, pad * twist_max)
    ax_twist.axhline(0, color="black", linewidth=0.8, alpha=0.6)
    ax_twist.set_title(f"{option_name} - Torsional Twist")
    ax_twist.set_ylabel("Twist θ(y) [rad]")
    ax_twist.legend()
    ax_twist.grid(True, linestyle="--", alpha=0.5)

# Common x-axis labels on the bottom row.
for ax in axes2[-1, :]:
    ax.set_xlabel("Spanwise Coordinate y [m]")

fig2.tight_layout(rect=[0, 0, 1, 0.975])
fig2.savefig(
    "deflection_and_twist_all_three_options.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

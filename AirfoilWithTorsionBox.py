import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import numpy as np

# ==========================================
# 1. Spar Location Inputs (decimal chord)
# ==========================================
front_spar_xc = 0.15  # Allowed range: 0.15 to 0.20 (15% - 20% chord)
rear_spar_xc = 0.70  # Allowed range: 0.55 to 0.70 (55% - 70% chord)

if not (0.15 <= front_spar_xc <= 0.20):
    raise ValueError("Front spar location must be between 0.15 and 0.20 of chord.")
if not (0.55 <= rear_spar_xc <= 0.70):
    raise ValueError("Rear spar location must be between 0.55 and 0.70 of chord.")

# ==========================================
# 2. Import Airfoil Coordinates from CSV
# ==========================================
csv_filename = "nasa_sc2_0414.csv"
title = "NASA SC(2)-0414 AIRFOIL"

coords = np.loadtxt(csv_filename, delimiter=",", skiprows=1)
x, y = coords[:, 0], coords[:, 1]

le_idx = int(np.argmin(x))
x_upper, y_upper = x[: le_idx + 1], y[: le_idx + 1]
x_lower, y_lower = x[le_idx:], y[le_idx:]

# ==========================================
# 3. Find Spar Coordinates & Build Verticals
# ==========================================
yf_top = float(np.interp(front_spar_xc, x_upper[::-1], y_upper[::-1]))
yf_bot = float(np.interp(front_spar_xc, x_lower, y_lower))

yr_top = float(np.interp(rear_spar_xc, x_upper[::-1], y_upper[::-1]))
yr_bot = float(np.interp(rear_spar_xc, x_lower, y_lower))

# ==========================================
# 4. Trapezoid Dimensions & Neutral Axis
# ==========================================
b = yf_top - yf_bot  # Front spar height (c)
a = yr_top - yr_bot  # Rear spar height (c)
w = rear_spar_xc - front_spar_xc  # Horizontal width (c)

len_top = float(np.hypot(w, yr_top - yf_top))
len_bot = float(np.hypot(w, yr_bot - yf_bot))
perimeter = b + a + len_top + len_bot
area = 0.5 * (b + a) * w


def calc_y_bar(L_FS, L_RS, yr_bot):
    formula_val = (3.0 * (L_RS**2) - (L_FS - L_RS) ** 2) / (3.0 * (L_FS + L_RS))  #[cite: 4]
    below_zero = -yr_bot  # positive distance below y = 0 when yr_bot < 0
    return formula_val - below_zero


y_bar = calc_y_bar(L_FS=b, L_RS=a, yr_bot=yr_bot)

print("\n=== Trapezoid Dimensions (in chord units, c) ===")
print(
    f"Front spar (x = {front_spar_xc:.4f} c): Top y = {yf_top:.6f} c, Bottom y = {yf_bot:.6f} c, Height b = {b:.6f} c"
)
print(
    f"Rear spar  (x = {rear_spar_xc:.4f} c): Top y = {yr_top:.6f} c, Bottom y = {yr_bot:.6f} c, Height a = {a:.6f} c"
)
print(f"Horizontal width (w):    {w:.6f} c")
print(f"Top connector length:    {len_top:.6f} c")
print(f"Bottom connector length: {len_bot:.6f} c")
print(f"Perimeter:               {perimeter:.6f} c")
print(f"Area:                    {area:.6f} c^2")

print("\n=== Horizontal Neutral Axis ===")
if y_bar is not None:
    print(f"Horizontal NA (y_bar):   {y_bar:.6f} c")
else:
    print("Horizontal NA (y_bar):   [Not calculated yet]")

# ==========================================
# 5. Plot Airfoil, Vertical Spars, Connectors & Horizontal NA
# ==========================================
fig, ax = plt.subplots(figsize=(13, 6))

ax.fill(x, y, color="#90caf9", alpha=0.25, label="Airfoil section")
ax.plot(x_upper, y_upper, color="#1565c0", linewidth=2, label="Upper surface")
ax.plot(x_lower, y_lower, color="#d84315", linewidth=2, label="Lower surface")
ax.plot([0, 1], [0, 0], linestyle="--", color="gray", linewidth=1, label="Chord line")

trap_x = [front_spar_xc, rear_spar_xc, rear_spar_xc, front_spar_xc]
trap_y = [yf_top, yr_top, yr_bot, yf_bot]
ax.fill(trap_x, trap_y, color="#ffb74d", alpha=0.45, label="Spar trapezoid")

ax.plot(
    [front_spar_xc, front_spar_xc],
    [yf_bot, yf_top],
    color="#2e7d32",
    linewidth=2.2,
    label="Vertical spars",
)
ax.plot(
    [rear_spar_xc, rear_spar_xc],
    [yr_bot, yr_top],
    color="#2e7d32",
    linewidth=2.2,
)

ax.plot(
    [front_spar_xc, rear_spar_xc],
    [yf_top, yr_top],
    color="#e65100",
    linewidth=2.2,
    label="Top / bottom connectors",
)
ax.plot(
    [front_spar_xc, rear_spar_xc],
    [yf_bot, yr_bot],
    color="#e65100",
    linewidth=2.2,
)

# Plot horizontal neutral axis using your calculated variable `y_bar`
if y_bar is not None:
    ax.plot(
        [front_spar_xc, rear_spar_xc],
        [y_bar, y_bar],
        linestyle="-.",
        color="#6a1b9a",
        linewidth=2.4,
        zorder=6,
        label=f"Horizontal neutral axis (y/c = {y_bar:.6f})",
    )

ax.scatter(
    [front_spar_xc, rear_spar_xc],
    [yf_bot, yr_bot],
    color="#b71c1c",
    zorder=6,
    s=42,
    label="Bottom spar coordinates",
)
ax.scatter(
    [front_spar_xc, rear_spar_xc],
    [yf_top, yr_top],
    color="#1b5e20",
    zorder=5,
    s=30,
)

ax.set_xlim(-0.08, 1.08)
ax.set_ylim(-0.14, 0.14)
ax.set_aspect("equal")

ax.yaxis.set_major_locator(MultipleLocator(0.02))
ax.yaxis.set_minor_locator(MultipleLocator(0.005))
ax.xaxis.set_major_locator(MultipleLocator(0.1))
ax.xaxis.set_minor_locator(MultipleLocator(0.05))

ax.grid(True, which="major", linestyle="-", linewidth=0.6, alpha=0.55)
ax.grid(True, which="minor", linestyle=":", linewidth=0.5, alpha=0.45)

ax.set_title(
    f"{title} — Spars at x/c = {front_spar_xc:.3f} & {rear_spar_xc:.3f}",
    fontsize=13,
    pad=12,
)
ax.set_xlabel("x / c")
ax.set_ylabel("y / c")

ax.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, -0.14),
    ncol=3,
    frameon=True,
)

plt.tight_layout()
plt.show()
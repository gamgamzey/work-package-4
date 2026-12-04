import csv
import numpy as np
from scipy.interpolate import interp1d

# ==========================================
# 1. AIRFOIL DATA & WING GEOMETRY
# ==========================================
airfoil_coords = np.array([
    [1.000000,  0.001130], [0.996966,  0.001610], [0.987918,  0.003037], [0.972969,  0.005375],
    [0.952296,  0.008568], [0.926142,  0.012537], [0.894809,  0.017185], [0.858654,  0.022397],
    [0.818082,  0.028044], [0.773545,  0.033986], [0.725533,  0.040075], [0.674566,  0.046158],
    [0.621192,  0.052081], [0.565976,  0.057690], [0.509493,  0.062835], [0.452326,  0.067375],
    [0.395055,  0.071183], [0.338252,  0.074147], [0.282475,  0.076177], [0.228264,  0.077203],
    [0.176135,  0.077183], [0.126576,  0.076098], [0.080054,  0.073944], [0.037067,  0.070671],
    [0.017420,  0.068089], [0.004416,  0.063067], [0.000000,  0.000000], [0.004416, -0.063067],
    [0.017420, -0.068089], [0.037067, -0.070671], [0.080054, -0.073944], [0.126576, -0.076098],
    [0.176135, -0.077183], [0.228264, -0.077203], [0.282475, -0.076177], [0.338252, -0.074147],
    [0.395055, -0.071183], [0.452326, -0.067375], [0.509493, -0.062835], [0.565976, -0.057690],
    [0.621192, -0.052081], [0.674566, -0.046158], [0.725533, -0.040075], [0.773545, -0.033986],
    [0.818082, -0.028044], [0.858654, -0.022397], [0.894809, -0.017185], [0.926142, -0.012537],
    [0.952296, -0.008568], [0.972969, -0.005375], [0.987918, -0.003037], [0.996966, -0.001610],
    [1.000000, -0.001130]
])

c_root = 2.83
c_tip = 1.41
semi_span = 9.10

le_idx = np.argmin(airfoil_coords[:, 0])
upper_surf = airfoil_coords[:le_idx+1][::-1]
lower_surf = airfoil_coords[le_idx:]

f_upper = interp1d(upper_surf[:, 0], upper_surf[:, 1], kind='cubic')
f_lower = interp1d(lower_surf[:, 0], lower_surf[:, 1], kind='cubic')

# ==========================================
# 2. REQUIRED STIFFNESS CONSTRAINTS AT ROOT
# ==========================================
Ixx_req = 4.125268e-05
Jxx_req = 2.839133e-05

# ==========================================
# 3. SPANWISE CHORD & SECTION PROPERTIES
# ==========================================
def chord_at_y(y):
    return c_root - (c_root - c_tip) * (y / semi_span)


def compute_section_properties(c, x_fs, x_rs, t, n_t, n_b, A_s, h_fs_norm=None, h_rs_norm=None):
    if h_fs_norm is None:
        h_fs_norm = float(f_upper(x_fs) - f_lower(x_fs))
    if h_rs_norm is None:
        h_rs_norm = float(f_upper(x_rs) - f_lower(x_rs))

    L_B = (x_rs - x_fs) * c
    L_FS = h_fs_norm * c
    L_RS = h_rs_norm * c

    z_bot_fs = 0.0
    z_top_fs = L_FS
    z_bot_rs = (L_FS - L_RS) / 2.0
    z_top_rs = (L_FS + L_RS) / 2.0
    z_mid = L_FS / 2.0

    z_bar_top = (z_top_fs + z_top_rs) / 2.0
    z_bar_bot = (z_bot_fs + z_bot_rs) / 2.0

    A_skin = L_B * t
    A_fs = L_FS * t
    A_rs = L_RS * t
    A_st_t = n_t * A_s
    A_st_b = n_b * A_s
    A_total = 2.0 * A_skin + A_fs + A_rs + A_st_t + A_st_b

    z_tilde = (
        A_skin * z_bar_top +
        A_skin * z_bar_bot +
        A_fs * z_mid +
        A_rs * z_mid +
        A_st_t * z_bar_top +
        A_st_b * z_bar_bot
    ) / A_total

    dz_top = z_bar_top - z_tilde
    dz_bot = z_bar_bot - z_tilde
    dz_mid = z_mid - z_tilde

    theta = np.arctan((z_top_rs - z_top_fs) / L_B)
    I_skin_local = (L_B**3 * t * np.sin(theta)**2) / 12.0

    I_xx = (
        (I_skin_local + A_skin * dz_top**2) +
        (I_skin_local + A_skin * dz_bot**2) +
        (t * L_FS**3 / 12.0 + A_fs * dz_mid**2) +
        (t * L_RS**3 / 12.0 + A_rs * dz_mid**2) +
        A_st_t * dz_top**2 +
        A_st_b * dz_bot**2
    )

    L_skin = np.hypot(L_B, (L_FS - L_RS) / 2.0)
    A_enclosed = 0.5 * (L_FS + L_RS) * L_B
    perimeter_over_t = (2.0 * L_skin + L_FS + L_RS) / t
    J = (4.0 * A_enclosed**2) / perimeter_over_t

    return {
        'A_total': A_total,
        'I_xx': I_xx,
        'J': J
    }


# ==========================================
# 4. DESIGN SPACE & VECTORIZED OPTIMIZATION
# ==========================================
x_fs_vals = np.round(np.arange(0.15, 0.351, 0.05), 3)
x_rs_vals = np.round(np.arange(0.55, 0.751, 0.05), 3)
t_vals = np.arange(0.001, 0.0051, 0.0005)
n_t_vals = np.arange(0, 11, 1)
n_b_vals = np.arange(0, 11, 1)
A_s_vals = np.arange(50e-6, 301e-6, 25e-6)

T_g, NT_g, NB_g, AS_g = np.meshgrid(t_vals, n_t_vals, n_b_vals, A_s_vals, indexing='ij')

best_config = None
min_area = np.inf

for x_fs in x_fs_vals:
    h_fs_norm = float(f_upper(x_fs) - f_lower(x_fs))
    for x_rs in x_rs_vals:
        if x_rs <= x_fs + 0.15:
            continue
        h_rs_norm = float(f_upper(x_rs) - f_lower(x_rs))

        props = compute_section_properties(
            c_root, x_fs, x_rs, T_g, NT_g, NB_g, AS_g,
            h_fs_norm=h_fs_norm, h_rs_norm=h_rs_norm
        )

        valid = (props['I_xx'] >= Ixx_req) & (props['J'] >= Jxx_req)
        if np.any(valid):
            idx_min = int(np.argmin(np.where(valid, props['A_total'], np.inf)))
            cand_area = float(props['A_total'].ravel()[idx_min])
            if cand_area < min_area:
                min_area = cand_area
                best_config = {
                    'x_fs': float(x_fs),
                    'x_rs': float(x_rs),
                    't': float(T_g.ravel()[idx_min]),
                    'n_t': int(NT_g.ravel()[idx_min]),
                    'n_b': int(NB_g.ravel()[idx_min]),
                    'A_s': float(AS_g.ravel()[idx_min]),
                }

# ==========================================
# 5. EXPORT y, I_xx, AND J TO CSV
# ==========================================
if best_config is not None:
    y_span = np.linspace(0.0, semi_span, 200)
    c_arr = chord_at_y(y_span)
    sec = compute_section_properties(
        c_arr, best_config['x_fs'], best_config['x_rs'],
        best_config['t'], best_config['n_t'], best_config['n_b'], best_config['A_s']
    )

    csv_path = "wingbox_y_Ixx_J-v2.csv"
    with open(csv_path, mode="w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["y", "I_xx", "J"])
        for i in range(len(y_span)):
            writer.writerow([f"{y_span[i]:.8f}", f"{sec['I_xx'][i]:.8e}", f"{sec['J'][i]:.8e}"])

    print(f"Exported y, I_xx, and J ({len(y_span)} rows) to '{csv_path}'")
else:
    print("No valid configuration satisfied both I_xx and J requirements.")
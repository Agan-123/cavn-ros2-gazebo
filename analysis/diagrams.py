import sys; sys.path.insert(0, '/home/claude/cavn_ws/scripts')
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import cavn_core as C
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'savefig.dpi': 300})
OUT = '/home/claude/paper/figs/'

# ---------- Fig: architecture ----------
fig, ax = plt.subplots(figsize=(7.1, 3.3)); ax.set_xlim(0, 120); ax.set_ylim(-1, 46); ax.axis('off')
def box(x, y, w, h, title, body, fc, ec='#333'):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.25,rounding_size=1.0', fc=fc, ec=ec, lw=0.8))
    ax.text(x + w / 2, y + h - 1.2, title, ha='center', va='top', fontsize=6.5, fontweight='bold')
    ax.text(x + w / 2, y + h - 4.6, body, ha='center', va='top', fontsize=5.2, linespacing=1.3)
def arr(pts, txt='', c='#333', at=None, ha='center'):
    for (x1, y1), (x2, y2) in zip(pts[:-2], pts[1:-1]):
        ax.plot([x1, x2], [y1, y2], color=c, lw=0.8)
    ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle='-|>', mutation_scale=8, lw=0.8, color=c, shrinkA=0, shrinkB=0))
    if txt: ax.text(*at, txt, fontsize=5.6, ha=ha, color=c, style='italic')
box(1, 27, 20, 16, 'Simulated robot', 'TurtleBot3 Waffle\nin Gazebo Harmonic\n\nRGB camera 640×360\n360° 2-D lidar\nwheel odometry', '#eef3f8')
box(27, 33, 22, 11, 'A. Image quality', 'exposure q_e\nsharpness q_s\ntexture q_n (ORB count)', '#fdf3d7')
box(27, 20, 22, 11, 'B. Tracking health', 'ORB matching + RANSAC\nfundamental matrix\n→ inlier ratio ρ', '#fdf3d7')
box(54, 25, 22, 15, 'C. Confidence', 'c_p from q_e, q_s, q_d, q_n\nc = min(c_p, ρ)\nasymmetric filter → c̄\n(B2: replaced by c_ML)', '#dff1f3')
box(81, 28, 21, 13, 'D. Speed governor', 'confidence gain g(c̄)\nstopping-distance cap\nwith latency and margin\nnominal / degraded / stop', '#dff1f3')
box(27, 2, 22, 15, 'Learned hazard model', 'inputs: camera statistics,\nORB counts, lidar,\nodometry\nMLP (16-16) → p̂ =\nP(hazard within 2 s)\nc_ML = 1 − p̂', '#f3e6f5')
box(54, 4, 22, 13, 'Global path', 'A* on the prior static map\nwith soft clearance cost;\n0.8 m look-ahead point', '#e8f4e3')
box(81, 4, 21, 15, 'E. Local planner', 'DWA: 7 × 15 (v, ω) arcs\n1.5 s horizon; footprint\nchecked against lidar', '#e8f4e3')
box(106, 7, 13, 10, 'Base', '/cmd_vel\n→ diff-drive', '#eef3f8')
arr([(21, 39), (27, 39)], 'image', at=(24, 39.8))
arr([(21, 30), (24, 30), (24, 26), (27, 26)])
arr([(49, 39), (51.5, 39), (51.5, 35), (54, 35)])
arr([(49, 26), (51.5, 26), (51.5, 30), (54, 30)])
arr([(49, 4.5), (51, 4.5), (51, 21), (60, 21), (60, 25)], 'c_ML (B2)', c='#7b3294', at=(56.5, 21.8))
arr([(76, 34.5), (81, 34.5)], 'c̄', at=(78.5, 35.3))
arr([(91.5, 28), (91.5, 19)], 'v_cap', at=(94.5, 23), ha='center')
arr([(76, 10.5), (81, 10.5)])
arr([(102, 12), (106, 12)])
arr([(11, 27), (11, -0.3), (91.5, -0.3), (91.5, 4)], 'lidar scan → points and free distance d (to D and E)', c='#555', at=(40, 0.3))
arr([(17, 27), (17, 9.5), (27, 9.5)], 'features', c='#7b3294', at=(22, 10.3))
fig.savefig(OUT + 'fig_architecture.png', bbox_inches='tight', pad_inches=0.02); plt.close(fig)

# ---------- Fig: speed governor ----------
P = C.P
d = np.linspace(0, 1.6, 300)
fig, ax = plt.subplots(figsize=(3.45, 2.15))
for cb, col in [(1.0, '#00798c'), (0.6, '#30638e'), (0.45, '#edae49'), (0.3, '#d1495b')]:
    g = C.conf_gain(cb, P['c_min'], P['c_nom']); vconf = max(P['v_creep'], P['v_max'] * g)
    v = [min(vconf, C.v_stop(x, P['a_b'], P['t_l'], P['d_s'], P['k_m'] * (1 - cb))) for x in d]
    ax.plot(d, v, color=col, lw=1.2, label=f'CAVN, c̄ = {cb:.2f}')
vb = [min(P['v_max'], np.sqrt(2 * P['a_b'] * max(x - 0.05, 0))) for x in d]
ax.plot(d, vb, 'k--', lw=1.0, label='B0 fixed (kinematic limit only)')
ax.set_xlabel('free distance ahead d [m]'); ax.set_ylabel('allowed speed [m/s]'); ax.set_ylim(0, 0.29); ax.grid(alpha=0.25)
ax.spines[['top', 'right']].set_visible(False); ax.legend(fontsize=5.8, frameon=False, loc='lower right')
fig.savefig(OUT + 'fig_governor.png', bbox_inches='tight', pad_inches=0.02); plt.close(fig)
print('ok')

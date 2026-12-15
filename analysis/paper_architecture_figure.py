import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams.update({'font.family': 'DejaVu Sans', 'savefig.dpi': 300, 'mathtext.fontset': 'dejavusans'})
W, H = 160, 66
fig, ax = plt.subplots(figsize=(7.4, 7.4 * H / W)); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis('off')
ax.set_position([0, 0, 1, 1])
boxes, texts, labels = [], [], []
TF, BF = 7.0, 6.0
def box(x, y, w, h, title, lines, fc):
    p = FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=1.2', fc=fc, ec='#333', lw=0.9); ax.add_patch(p)
    t = ax.text(x + w / 2, y + h - 2.0, title, ha='center', va='top', fontsize=TF, fontweight='bold')
    b = ax.text(x + w / 2, y + h - 6.6, '\n'.join(lines), ha='center', va='top', fontsize=BF, linespacing=1.45)
    boxes.append((p, (x, y, w, h), title)); texts.append((t, (x, y, w, h), title)); texts.append((b, (x, y, w, h), title))
    return (x, y, w, h)
def line(pts, c='#333', arrow=True):
    for (x1, y1), (x2, y2) in zip(pts[:-2 if arrow else -1], pts[1:-1 if arrow else None]):
        ax.plot([x1, x2], [y1, y2], color=c, lw=0.9, solid_capstyle='round')
    if arrow:
        ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle='-|>', mutation_scale=9, lw=0.9, color=c, shrinkA=0, shrinkB=0))
def label(x, y, s, c='#333', ha='center'):
    t = ax.text(x, y, s, fontsize=6.0, color=c, ha=ha, va='center', style='italic',
                bbox=dict(fc='white', ec='none', pad=0.6)); labels.append(t)

R = box(2, 34, 30, 26, 'Simulated robot', ['TurtleBot3 Waffle', 'in Gazebo Harmonic', '', 'RGB camera 640 × 360', '360° 2-D lidar', 'wheel odometry'], '#eef3f8')
A = box(42, 49, 30, 14, 'A. Image quality', ['exposure $q_e$, sharpness $q_s$', 'texture $q_n$ (ORB keypoints)'], '#fdf3d7')
Bx = box(42, 31, 30, 14, 'B. Tracking health', ['ORB matching + RANSAC', 'inlier ratio $\\rho$'], '#fdf3d7')
C = box(82, 33, 32, 24, 'C. Confidence', ['$c_p$ from $q_e, q_s, q_d, q_n$', '$c = \\min(c_p, \\rho)$', 'asymmetric filter → $\\bar{c}$', '(B2: replaced by $c_{ML}$)'], '#dff1f3')
D = box(124, 33, 34, 24, 'D. Speed governor', ['confidence gain $g(\\bar{c})$', 'stopping-distance cap', 'with latency and margin', 'nominal / degraded / stop'], '#dff1f3')
M = box(42, 5, 30, 21, 'Learned hazard model', ['inputs: camera, ORB,', 'lidar, odometry', 'MLP (16–16) → $\\hat{p}$', '$c_{ML} = 1 - \\hat{p}$'], '#f3e6f5')
G = box(82, 6, 32, 17, 'Global path', ['A* on the prior static map', 'soft clearance cost', '0.8 m look-ahead point'], '#e8f4e3')
E = box(124, 4, 34, 21, 'E. Local planner', ['DWA: 7 × 15 $(v, \\omega)$ arcs', '1.5 s horizon', 'footprint checked on lidar', '→ /cmd_vel to the base'], '#e8f4e3')

# arrows
line([(32, 56), (42, 56)]); label(37, 58.8, 'image')
line([(32, 47), (37, 47), (37, 38), (42, 38)])
line([(72, 56), (77, 56), (77, 50), (82, 50)])
line([(72, 38), (77, 38), (77, 40), (82, 40)])
line([(114, 45), (124, 45)]); label(119, 47.8, '$\\bar{c}$')
line([(141, 33), (141, 25)]); label(148.5, 29, '$v_{cap}$')
line([(114, 14.5), (124, 14.5)]); label(119, 17.3, 'path')
# ML: features in, c_ML out (purple)
P = '#7b3294'
line([(26, 34), (26, 15), (42, 15)], c=P); label(34, 17.6, 'features', c=P)
line([(72, 15), (78, 15), (78, 30), (98, 30), (98, 33)], c=P); label(88, 27.4, '$c_{ML}$ (B2 only)', c=P)
# lidar to governor and planner (grey, along the bottom)
Gr = '#555'
line([(9, 34), (9, 1.2), (153, 1.2), (153, 4)], c=Gr); label(60, 1.2, 'lidar scan → points and free distance $d$ (to D and E)', c=Gr)
line([(153, 1.2), (159, 1.2), (159, 40), (158, 40)], c=Gr)
fig.canvas.draw(); r = fig.canvas.get_renderer()
inv = ax.transData.inverted(); bad = []
def bb(t):
    e = t.get_window_extent(r); (x0, y0), (x1, y1) = inv.transform([(e.x0, e.y0), (e.x1, e.y1)]); return x0, y0, x1, y1
for t, (x, y, w, h), name in texts:
    x0, y0, x1, y1 = bb(t)
    if x0 < x + 0.8 or x1 > x + w - 0.8 or y0 < y + 0.6 or y1 > y + h - 0.6: bad.append(('text outside box', name, round(x0,1), round(x1,1), round(y0,1), round(y1,1), (x, x + w, y, y + h)))
for t in labels:
    x0, y0, x1, y1 = bb(t)
    for p, (x, y, w, h), name in boxes:
        if x0 < x + w and x1 > x and y0 < y + h and y1 > y: bad.append(('label overlaps box', t.get_text(), name))
print('PROBLEMS:', bad if bad else 'none')
fig.savefig('figs/fig_architecture.png', pad_inches=0.02, bbox_inches='tight')

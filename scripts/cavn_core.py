"""Pure-python core of CAVN (no ROS): image quality, confidence, speed caps, DWA,
ground-truth clearance. Shared by the ROS node and offline analysis."""
import math
import numpy as np
import cv2

# ---------------- parameters (TurtleBot3 Waffle scale) ----------------
P = dict(v_max=0.26, w_max=1.5, a_b=0.5, t_l=0.30, d_s=0.12, k_m=0.30,
         c_min=0.25, c_nom=0.60, lam=0.8, v_creep=0.08, t_hold=1.5,
         r_c=0.22, lidar_x=-0.064, fp_cx=-0.064,
         w_head=1.0, w_clear=0.4, w_vel=0.5, horizon=1.5, dt=0.1)
FOOTPRINT = np.array([[-0.205, -0.155], [-0.205, 0.155], [0.077, 0.155], [0.077, -0.155]])

_orb = cv2.ORB_create(nfeatures=500, fastThreshold=12)
_bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)


def smooth(x, lo, hi):
    return float(np.clip((x - lo) / (hi - lo), 0.0, 1.0))


class VisionQuality:
    """Per-frame indicators: exposure q_e, sharpness q_s, texture q_n and ORB
    frame-to-frame tracking ratio rho (visual-localisation health)."""
    def __init__(self):
        self.prev = None

    def __call__(self, bgr):
        g = cv2.cvtColor(cv2.resize(bgr, (320, 240), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        mu = float(g.mean()); sd = float(g.std())
        lap = float(cv2.Laplacian(g, cv2.CV_64F).var())
        kp, des = _orb.detectAndCompute(g, None)
        n_kp = len(kp)
        n_in = 0
        if self.prev is not None and des is not None and self.prev[1] is not None and n_kp >= 8 and len(self.prev[0]) >= 8:
            m = [x for x in _bf.match(self.prev[1], des) if x.distance < 45]
            if len(m) >= 8:
                p1 = np.float32([self.prev[0][x.queryIdx].pt for x in m])
                p2 = np.float32([kp[x.trainIdx].pt for x in m])
                flow = float(np.median(np.hypot(*(p2 - p1).T)))
                if flow < 1.5:          # (near-)static view: F is degenerate, matches are the evidence
                    n_in = len(m)
                else:
                    F, mask = cv2.findFundamentalMat(p1, p2, cv2.FM_RANSAC, 2.0, 0.99)
                    n_in = int(mask.sum()) if mask is not None else 0
        self.prev = (kp, des)
        q = dict(mu=mu, sd=sd, lap=lap, n_kp=n_kp, n_in=n_in,
                 q_e=smooth(mu, 25, 80), q_s=smooth(math.log10(lap + 1), 1.0, 2.6),
                 q_n=smooth(n_kp, 20, 150), rho=smooth(n_in, 10, 60))
        return q


def scan_points(scan_ranges, a0, da, rmin, rmax):
    r = np.asarray(scan_ranges, dtype=np.float64)
    ang = a0 + da * np.arange(len(r))
    ok = np.isfinite(r) & (r > rmin) & (r < rmax)
    pts = np.stack([r[ok] * np.cos(ang[ok]) + P['lidar_x'], r[ok] * np.sin(ang[ok])], 1)
    front = np.abs(np.arctan2(np.sin(ang), np.cos(ang))) < math.radians(60)
    valid_front = float(ok[front].mean()) if front.any() else 1.0
    return pts, valid_front


def front_distance(pts):
    """Free distance ahead of the robot's front edge inside its swept width."""
    if len(pts) == 0:
        return 3.5
    m = (pts[:, 0] > 0.077) & (np.abs(pts[:, 1]) < 0.19)
    return float(pts[m, 0].min() - 0.077) if m.any() else 3.5


def v_stop(d, a_b, t_l, d_s, margin):
    """C4/C5: largest speed that can still stop before d after latency t_l."""
    e = max(d - d_s - margin, 0.0)
    return a_b * (-t_l + math.sqrt(t_l * t_l + 2.0 * e / a_b))


def conf_gain(cbar, c_min, c_nom):
    return float(np.clip((cbar - c_min) / (c_nom - c_min), 0.0, 1.0))


HX = (FOOTPRINT[2, 0] - FOOTPRINT[0, 0]) / 2   # footprint half-length
HY = FOOTPRINT[2, 1]                          # footprint half-width
FCX = (FOOTPRINT[2, 0] + FOOTPRINT[0, 0]) / 2  # footprint centre (x, robot frame)


def rect_dist(px, py):
    """Distance from points (robot frame) to the footprint rectangle."""
    dx = np.maximum(np.abs(px - FCX) - HX, 0.0); dy = np.maximum(np.abs(py) - HY, 0.0)
    return np.sqrt(dx * dx + dy * dy)


def dwa(pts, v_cap, goal_rel, v_now, w_now, safety=0.04):
    """Sample (v,w), roll out unicycle arcs, check the rectangular footprint
    against lidar points at every step, score heading/clearance/speed."""
    vs = np.linspace(0.0, max(v_cap, 0.0), 7)
    ws = np.linspace(-P['w_max'], P['w_max'], 15)
    n = int(P['horizon'] / P['dt'])
    sub = pts[np.hypot(pts[:, 0], pts[:, 1]) < 2.0] if len(pts) else pts
    clear0 = float(rect_dist(sub[:, 0], sub[:, 1]).min()) if len(sub) else 2.0
    best, best_s, best_clear = (0.0, 0.0), -1e9, clear0
    for v in vs:
        for w in ws:
            th = w * P['dt'] * np.arange(1, n + 1)
            if abs(w) < 1e-6:
                x = v * P['dt'] * np.arange(1, n + 1); y = np.zeros(n)
            else:
                x = v / w * np.sin(th); y = v / w * (1 - np.cos(th))
            if len(sub):
                c, s_ = np.cos(th)[:, None], np.sin(th)[:, None]
                dx = sub[None, :, 0] - x[:, None]; dy = sub[None, :, 1] - y[:, None]
                lx = c * dx + s_ * dy; ly = -s_ * dx + c * dy
                clear = float(rect_dist(lx, ly).min())
            else:
                clear = 2.0
            # reject motions that hit; if already inside the margin, only allow motions that do not get closer
            if v > 0.0 and (clear < 0.0 or (clear < safety and clear < clear0 - 1e-3)):
                continue
            ang = math.atan2(goal_rel[1] - y[-1], goal_rel[0] - x[-1]) - th[-1]
            ang = math.atan2(math.sin(ang), math.cos(ang))
            sc = (P['w_head'] * (1 - abs(ang) / math.pi) + P['w_clear'] * min(max(clear, 0), 0.5) / 0.5
                  + P['w_vel'] * v / P['v_max'] - 0.05 * abs(w))
            if sc > best_s:
                best_s, best, best_clear = sc, (float(v), float(w)), clear
    return best, best_clear


def plan_path(obstacles, start, goal, half_width, res=0.05, infl=0.26, pref=0.55):
    """A* over the prior static map (walls, crate, posts) with a soft
    distance-to-obstacle cost; returns an (N,2) array of waypoints."""
    import heapq
    from scipy.ndimage import distance_transform_edt
    xs = np.arange(-1.0, 13.0 + 1e-9, res); ys = np.arange(-half_width, half_width + 1e-9, res)
    X, Y = np.meshgrid(xs, ys, indexing='ij')
    occ = np.zeros(X.shape, bool)
    for o in obstacles:
        if o['type'] == 'box':
            occ |= (np.abs(X - o['cx']) <= o['sx'] / 2) & (np.abs(Y - o['cy']) <= o['sy'] / 2)
        else:
            occ |= np.hypot(X - o['cx'], Y - o['cy']) <= o['r']
    occ[:, 0] = occ[:, -1] = True; occ[0, :] = occ[-1, :] = True
    d = distance_transform_edt(~occ) * res
    cost = 1.0 + 6.0 * np.clip((pref - d) / pref, 0, 1) ** 2
    cost[d < infl] = np.inf
    def idx(p):
        return (int(round((p[0] - xs[0]) / res)), int(round((p[1] - ys[0]) / res)))
    s, g = idx(start), idx(goal)
    nb = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]
    gs = {s: 0.0}; came = {}; pq = [(0.0, s)]
    while pq:
        f, u = heapq.heappop(pq)
        if u == g:
            break
        for di, dj in nb:
            v = (u[0] + di, u[1] + dj)
            if not (0 <= v[0] < X.shape[0] and 0 <= v[1] < X.shape[1]) or not np.isfinite(cost[v]):
                continue
            ng = gs[u] + math.hypot(di, dj) * res * cost[v]
            if ng < gs.get(v, 1e18):
                gs[v] = ng; came[v] = u
                heapq.heappush(pq, (ng + math.hypot(v[0] - g[0], v[1] - g[1]) * res, v))
    path = [g]
    while path[-1] in came:
        path.append(came[path[-1]])
    path = np.array([[xs[i], ys[j]] for i, j in path[::-1]])
    # light smoothing
    if len(path) > 9:
        k = np.ones(9) / 9
        sm = np.stack([np.convolve(np.pad(path[:, i], 4, mode='edge'), k, 'valid') for i in range(2)], 1)
        path = sm
    return path


def lookahead(path, x, y, L=0.8):
    i = int(np.argmin(np.hypot(path[:, 0] - x, path[:, 1] - y)))
    seg = np.hypot(np.diff(path[i:, 0]), np.diff(path[i:, 1]))
    cs = np.concatenate([[0], np.cumsum(seg)])
    j = i + int(np.searchsorted(cs, L))
    return path[min(j, len(path) - 1)], i


# ---------------- ground-truth clearance ----------------
def _fp_world(x, y, yaw, n_per_edge=8):
    pts = []
    for i in range(4):
        p, q = FOOTPRINT[i], FOOTPRINT[(i + 1) % 4]
        for t in np.linspace(0, 1, n_per_edge, endpoint=False):
            pts.append(p + t * (q - p))
    pts = np.array(pts)
    c, s = math.cos(yaw), math.sin(yaw)
    return np.stack([x + c * pts[:, 0] - s * pts[:, 1], y + s * pts[:, 0] + c * pts[:, 1]], 1)


def clearance(x, y, yaw, obstacles, mover_xy=None, mover_size=0.4):
    """Minimum gap (m) between robot footprint and every obstacle; <=0 means contact."""
    P_ = _fp_world(x, y, yaw)
    gaps = {}
    def box_gap(cx, cy, sx, sy):
        dx = np.maximum(np.abs(P_[:, 0] - cx) - sx / 2, 0); dy = np.maximum(np.abs(P_[:, 1] - cy) - sy / 2, 0)
        return float(np.sqrt(dx * dx + dy * dy).min())
    stat = 9.9
    for o in obstacles:
        g = box_gap(o['cx'], o['cy'], o['sx'], o['sy']) if o['type'] == 'box' else \
            float((np.hypot(P_[:, 0] - o['cx'], P_[:, 1] - o['cy']) - o['r']).min())
        stat = min(stat, g)
    gaps['static'] = stat
    gaps['mover'] = box_gap(mover_xy[0], mover_xy[1], mover_size, mover_size) if mover_xy is not None else 9.9
    return gaps

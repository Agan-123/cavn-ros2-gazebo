#!/usr/bin/env python3
"""CAVN trial runner node (ROS 2 Jazzy).
Modes: fixed (B0), stopcap (A1), cavn (B1), explore (data collection), cavn_ml (B2)."""
import argparse, csv, json, math, os, random, sys, time
import numpy as np, cv2
import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.clock import Clock, ClockType
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan, Image
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist, TwistStamped
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cavn_core as C
from cavn_core import P

FEATS = ['mu', 'sd', 'lap_log', 'n_kp', 'n_in', 'front_d', 'scan_min', 'valid_front', 'v_odom', 'w_odom', 'dscan']


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


class Runner(Node):
    def __init__(self, a):
        super().__init__('cavn_runner', parameter_overrides=[Parameter('use_sim_time', Parameter.Type.BOOL, True)])
        self.a = a; self.rng = random.Random(a.seed)
        os.makedirs(a.out, exist_ok=True)
        W = json.load(open(a.obstacles)); self.W = W
        self.obs = W['obstacles']; self.goal = W['goal']
        self.path = C.plan_path(self.obs, (0.0, 0.0), self.goal, W['half_width'])
        np.savetxt(os.path.join(a.out, 'global_path.csv'), self.path, delimiter=',', fmt='%.3f')
        self.scan = self.odom = self.gt = self.img = self.mov = None
        self.img_stamp = None; self.n_scan = self.n_img = 0
        self.vq = C.VisionQuality(); self.q = None
        self.cbar = 1.0; self.mode_state = 'nominal'; self.stop_since = None
        self.t0 = None; self.rows = []; self.saved_zone = set(); self.last_obs_save = -99
        self.prog_ref = (0.0, None); self.recover_until = -1; self.recover_kind = None; self.n_recover = 0
        self.scan_hist = []
        self.explore_cap, self.explore_next = P['v_max'], 0.0
        self.mover_delay = self.rng.uniform(0.0, 8.0); self.mover_speed = self.rng.uniform(0.25, 0.40)
        self.mover_dir = self.rng.choice((-1, 1))
        self.ml = None
        if a.mode == 'cavn_ml':
            self.ml = json.load(open(a.model))
        self.create_subscription(LaserScan, '/scan', self.on_scan, qos_profile_sensor_data)
        self.create_subscription(Odometry, '/odom', self.on_odom, 10)
        self.create_subscription(Odometry, '/tb3/ground_truth', self.on_gt, 10)
        self.create_subscription(JointState, '/mover/joint_state', self.on_mov, 10)
        self.cam_topic = None
        self.obs_imgs = {}
        if a.showcase:
            for t in ('/observer/overview', '/observer/top', '/observer/side'):
                self.create_subscription(Image, t, lambda m, t=t: self.obs_imgs.__setitem__(t, m), 1)
        self.pub_mover = self.create_publisher(Float64, '/mover/vel', 10)
        self.pub_cmd = None
        self.wall0 = time.time()
        self.create_timer(0.1, self.step)
        self.create_timer(1.0, self.watchdog, clock=Clock(clock_type=ClockType.SYSTEM_TIME))
        self.done = False; self.status = 'running'

    # ---------- callbacks ----------
    def on_scan(self, m): self.scan = m; self.n_scan += 1
    def on_odom(self, m): self.odom = m
    def on_gt(self, m): self.gt = m
    def on_mov(self, m):
        if len(m.position):
            self.mov = (self.W['mover_x'], float(m.position[0]))
    def on_img(self, m): self.img = m; self.n_img += 1

    def setup_io(self):
        names = dict(self.get_topic_names_and_types())
        if self.cam_topic is None:
            cands = [t for t, ty in names.items() if 'sensor_msgs/msg/Image' in ty and not t.startswith('/observer')]
            if cands:
                self.cam_topic = '/cavn/camera' if '/cavn/camera' in cands else sorted(cands)[0]
                self.create_subscription(Image, self.cam_topic, self.on_img, qos_profile_sensor_data)
                self.get_logger().info(f'camera topic {self.cam_topic}')
        if self.pub_cmd is None and '/cmd_vel' in names:
            ty = names['/cmd_vel']
            self.stamped = any('TwistStamped' in t for t in ty)
            self.pub_cmd = self.create_publisher(TwistStamped if self.stamped else Twist, '/cmd_vel', 10)
            self.get_logger().info(f'/cmd_vel type {ty}')

    def watchdog(self):
        if self.done:
            return
        self.setup_io()
        el = time.time() - self.wall0
        if self.t0 is None and el > 90:
            self.finish('no_sim_data')
        if el > self.a.wall_timeout:
            self.finish('wall_timeout')

    def send(self, v, w):
        if self.pub_cmd is None:
            return
        if self.stamped:
            m = TwistStamped(); m.header.stamp = self.get_clock().now().to_msg(); m.header.frame_id = 'base_link'
            m.twist.linear.x = float(v); m.twist.angular.z = float(w)
        else:
            m = Twist(); m.linear.x = float(v); m.angular.z = float(w)
        self.pub_cmd.publish(m)

    def drive_mover(self, t):
        m = Float64(); m.data = 0.0
        if t > self.mover_delay and self.mov is not None:
            y = self.mov[1]
            self.mov_hist = [h for h in getattr(self, 'mov_hist', []) if t - h[0] <= 0.8] + [(t, y)]
            if y > 0.82 and self.mover_dir > 0: self.mover_dir = -1; self.mov_cool = t + 1.0
            elif y < -0.82 and self.mover_dir < 0: self.mover_dir = 1; self.mov_cool = t + 1.0
            elif (t - self.mover_delay > 1.0 and t > getattr(self, 'mov_cool', -1) and len(self.mov_hist) > 5
                  and abs(self.mov_hist[-1][1] - self.mov_hist[0][1]) < 0.04):
                # blocked (e.g. by the robot): step back like a pedestrian would
                self.mover_dir *= -1; self.mov_cool = t + 1.5; self.n_mover_block = getattr(self, 'n_mover_block', 0) + 1
            m.data = float(self.mover_dir * self.mover_speed)
        self.pub_mover.publish(m)

    def ml_conf(self, f):
        M = self.ml
        x = (np.array([f[k] for k in M['feats']]) - np.array(M['mean'])) / np.array(M['std'])
        h = x
        for Wt, b in zip(M['W'][:-1], M['b'][:-1]):
            h = np.maximum(np.array(Wt) @ h + np.array(b), 0)
        z = float(np.array(M['W'][-1]) @ h + np.array(M['b'][-1]))
        p = 1 / (1 + math.exp(-z))
        return 1.0 - p, p

    # ---------- main loop ----------
    def step(self):
        if self.done:
            return
        self.setup_io()
        if self.scan is None or self.odom is None or self.pub_cmd is None:
            return
        t = self.get_clock().now().nanoseconds * 1e-9
        if self.t0 is None:
            if self.img is None and time.time() - self.wall0 < 45:
                return
            self.t0 = t; self.prog_ref = (0, t); self.path_i = 0
            self.get_logger().info('trial start')
        tr = t - self.t0
        self.drive_mover(tr)
        po = self.odom.pose.pose; x, y, yaw = po.position.x, po.position.y, yaw_of(po.orientation)
        v_od = self.odom.twist.twist.linear.x; w_od = self.odom.twist.twist.angular.z
        if self.gt is not None:
            pg = self.gt.pose.pose; gx, gy, gyaw = pg.position.x, pg.position.y, yaw_of(pg.orientation)
        else:
            gx, gy, gyaw = x, y, yaw
        mxy = self.mov
        gaps = C.clearance(gx, gy, gyaw, self.obs, mxy, self.W['mover_size'])

        s = self.scan
        pts, valid_front = C.scan_points(s.ranges, s.angle_min, s.angle_increment, max(s.range_min, 0.1), s.range_max)
        front_d = C.front_distance(pts)
        scan_min = float(np.hypot(pts[:, 0], pts[:, 1]).min()) if len(pts) else s.range_max
        self.scan_hist.append((tr, scan_min)); self.scan_hist = [h for h in self.scan_hist if tr - h[0] <= 0.5]
        dscan = (scan_min - self.scan_hist[0][1]) / max(tr - self.scan_hist[0][0], 0.1)

        if self.img is not None and self.img_stamp != self.img.header.stamp:
            self.img_stamp = self.img.header.stamp
            m = self.img; h, w = m.height, m.width
            arr = np.frombuffer(bytes(m.data), np.uint8).reshape(h, m.step)[:, :w * 3].reshape(h, w, 3)
            bgr = arr[:, :, ::-1].copy() if m.encoding.lower().startswith('rgb') or m.encoding.startswith('R8G8B8') else arr.copy()
            self.q = self.vq(bgr); self.bgr = bgr
        q = self.q or dict(mu=0, sd=0, lap=0, n_kp=0, n_in=0, q_e=0, q_s=0, q_n=0, rho=0)
        q_d = valid_front
        c_p = (max(q['q_e'], 1e-3) ** 0.3) * (max(q['q_s'], 1e-3) ** 0.2) * (max(q_d, 1e-3) ** 0.2) * (max(q['q_n'], 1e-3) ** 0.3)
        c_l = q['rho']
        c_raw = min(c_p, c_l)
        f = dict(mu=q['mu'], sd=q['sd'], lap_log=math.log10(q['lap'] + 1), n_kp=q['n_kp'], n_in=q['n_in'],
                 front_d=front_d, scan_min=scan_min, valid_front=valid_front, v_odom=v_od, w_odom=w_od, dscan=dscan)
        p_haz = float('nan')
        if self.a.mode == 'cavn_ml':
            c_raw, p_haz = self.ml_conf(f)
        lam = P['lam']
        self.cbar = c_raw if c_raw < self.cbar else lam * self.cbar + (1 - lam) * c_raw

        # ---- speed cap by mode ----
        mode = self.a.mode
        v_cap = P['v_max']; state = 'nominal'
        if mode == 'fixed':
            v_cap = min(P['v_max'], math.sqrt(2 * P['a_b'] * max(front_d - 0.05, 0)))
        elif mode == 'explore':
            if tr >= self.explore_next:
                self.explore_cap = self.rng.uniform(0.08, P['v_max']); self.explore_next = tr + self.rng.uniform(2.0, 5.0)
            v_cap = min(self.explore_cap, math.sqrt(2 * P['a_b'] * max(front_d - 0.05, 0)))
        elif mode == 'stopcap':
            v_cap = min(P['v_max'], C.v_stop(front_d, P['a_b'], P['t_l'], P['d_s'], 0.0))
        else:  # cavn / cavn_ml
            g = C.conf_gain(self.cbar, P['c_min'], P['c_nom'])
            margin = P['k_m'] * (1 - self.cbar)
            v_conf = max(P['v_creep'], P['v_max'] * g)
            if self.cbar < P['c_min']:
                state = 'stop'
                if self.stop_since is None: self.stop_since = tr
                v_conf = 0.0 if tr - self.stop_since < P['t_hold'] else P['v_creep']
            else:
                if self.cbar > P['c_min'] + 0.05: self.stop_since = None
                state = 'degraded' if self.cbar < P['c_nom'] else 'nominal'
            v_cap = min(v_conf, C.v_stop(front_d, P['a_b'], P['t_l'], P['d_s'], margin))

        # ---- goal / recovery / DWA ----
        (gxr, gyr), self.path_i = C.lookahead(self.path, x, y, 0.8)
        dxg, dyg = gxr - x, gyr - y
        goal_rel = (math.cos(-yaw) * dxg - math.sin(-yaw) * dyg, math.sin(-yaw) * dxg + math.cos(-yaw) * dyg)
        if self.path_i > self.prog_ref[0] + 2:
            self.prog_ref = (self.path_i, tr)
        clear = 0.0
        if tr < self.recover_until:
            if self.recover_kind == 'back':
                v, w = -0.06, 0.0
            else:  # rotate toward the side with more free space
                left = pts[(pts[:, 1] > 0) & (np.hypot(pts[:, 0], pts[:, 1]) < 1.0)] if len(pts) else pts
                right = pts[(pts[:, 1] < 0) & (np.hypot(pts[:, 0], pts[:, 1]) < 1.0)] if len(pts) else pts
                v, w = 0.0, (0.8 if len(left) < len(right) else -0.8)
        elif tr - self.prog_ref[1] > 8.0:
            self.n_recover += 1; self.recover_kind = 'back' if self.n_recover % 2 else 'rot'
            self.recover_until = tr + (1.5 if self.recover_kind == 'back' else 2.0); self.prog_ref = (self.path_i, tr)
            v, w = 0.0, 0.0
        else:
            (v, w), clear = C.dwa(pts, v_cap, goal_rel, v_od, w_od)
        self.send(v, w)

        zone = next((z for z, (xa, xb) in self.W['zones'].items() if xa <= gx < xb), 'out')
        row = dict(t=round(tr, 3), wall=round(time.time() - self.wall0, 2), x=x, y=y, yaw=yaw, gx=gx, gy=gy, gyaw=gyaw,
                   v_cmd=v, w_cmd=w, v_odom=v_od, w_odom=w_od, v_cap=v_cap, c_p=c_p, c_l=c_l, c_raw=c_raw, cbar=self.cbar,
                   q_e=q['q_e'], q_s=q['q_s'], q_n=q['q_n'], q_d=q_d, rho=q['rho'], state=state, zone=zone,
                   gap_static=gaps['static'], gap_mover=gaps['mover'], mover_x=mxy[0] if mxy else float('nan'),
                   mover_y=mxy[1] if mxy else float('nan'), dwa_clear=clear, p_haz=p_haz, recovering=int(tr < self.recover_until))
        row.update(f); self.rows.append(row)
        self.save_frames(tr, gx, zone)

        if gx > self.goal[0] - 0.25:   # finish line x = 11.75 m
            self.finish('goal')
        elif tr > self.a.timeout:
            self.finish('timeout')

    def save_frames(self, tr, gx, zone):
        if not self.a.save_frames:
            return
        for name, xs in (('A', 1.6), ('B', 4.0), ('C', 7.2), ('D', 9.6)):
            if name not in self.saved_zone and gx >= xs and getattr(self, 'bgr', None) is not None:
                cv2.imwrite(os.path.join(self.a.out, f'cam_{name}.png'), self.bgr); self.saved_zone.add(name)
                json.dump(self.q, open(os.path.join(self.a.out, f'cam_{name}.json'), 'w'))
        if self.a.showcase and tr - self.last_obs_save >= 2.0:
            self.last_obs_save = tr
            for t_, m in list(self.obs_imgs.items()):
                arr = np.frombuffer(bytes(m.data), np.uint8).reshape(m.height, m.step)[:, :m.width * 3].reshape(m.height, m.width, 3)
                cv2.imwrite(os.path.join(self.a.out, f'obs_{t_.split("/")[-1]}_{int(tr):03d}.jpg'), arr[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])

    def finish(self, status):
        if self.done:
            return
        self.done = True; self.status = status
        try:
            self.send(0.0, 0.0); self.pub_mover.publish(Float64())
        except Exception:
            pass
        R = self.rows
        summ = dict(mode=self.a.mode, seed=self.a.seed, status=status, n_rows=len(R), n_scan=self.n_scan, n_img=self.n_img,
                    cam_topic=self.cam_topic, gt=self.gt is not None, mover_delay=self.mover_delay, mover_speed=self.mover_speed,
                    wall_s=time.time() - self.wall0, mover_blocked=getattr(self, 'n_mover_block', 0))
        if R:
            t = np.array([r['t'] for r in R]); gx = np.array([r['gx'] for r in R]); gy = np.array([r['gy'] for r in R])
            gs = np.array([r['gap_static'] for r in R]); gm = np.array([r['gap_mover'] for r in R])
            gap = np.minimum(gs, gm)
            def episodes(mask):
                return int(np.sum(np.diff(np.concatenate([[0], mask.astype(int)])) == 1))
            summ.update(t_end=float(t[-1]), path_len=float(np.sum(np.hypot(np.diff(gx), np.diff(gy)))),
                        min_gap=float(gap.min()), min_gap_static=float(gs.min()), min_gap_mover=float(gm.min()),
                        contacts=episodes(gap <= 0.005), contacts_mover=episodes(gm <= 0.005), contacts_static=episodes(gs <= 0.005),
                        near_miss=episodes(gap < 0.10), contact_time=float(np.sum(gap <= 0.005) * 0.1),
                        n_recover=self.n_recover, mean_v=float(np.mean([r['v_odom'] for r in R])),
                        time_stop=float(sum(r['state'] == 'stop' for r in R) * 0.1),
                        time_degraded=float(sum(r['state'] == 'degraded' for r in R) * 0.1))
            with open(os.path.join(self.a.out, 'log.csv'), 'w', newline='') as fh:
                wr = csv.DictWriter(fh, fieldnames=list(R[0].keys())); wr.writeheader(); wr.writerows(R)
        json.dump(summ, open(os.path.join(self.a.out, 'summary.json'), 'w'), indent=1)
        self.get_logger().info(f'FINISHED {json.dumps(summ)}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', default='cavn', choices=['fixed', 'stopcap', 'cavn', 'explore', 'cavn_ml'])
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', required=True)
    ap.add_argument('--obstacles', required=True)
    ap.add_argument('--model', default='')
    ap.add_argument('--timeout', type=float, default=240.0)
    ap.add_argument('--wall_timeout', type=float, default=600.0)
    ap.add_argument('--save_frames', type=int, default=0)
    ap.add_argument('--showcase', type=int, default=0)
    a = ap.parse_args()
    rclpy.init()
    n = Runner(a)
    try:
        while rclpy.ok() and not n.done:
            rclpy.spin_once(n, timeout_sec=0.05)
        t_end = time.time() + 0.5
        while time.time() < t_end:
            rclpy.spin_once(n, timeout_sec=0.05)
    except KeyboardInterrupt:
        n.finish('interrupted')
    finally:
        n.destroy_node(); rclpy.try_shutdown()


if __name__ == '__main__':
    main()

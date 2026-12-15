#!/usr/bin/env python3
"""Generate the CAVN test corridor (Gazebo Harmonic SDF), a TurtleBot3-Waffle copy
with a ground-truth odometry plugin, and an obstacle list used for clearance metrics.
Usage: python3 gen_world.py --out DIR [--observer 1]"""
import argparse, json, math, os, random, re

ap = argparse.ArgumentParser()
ap.add_argument('--out', required=True)
ap.add_argument('--observer', type=int, default=1)
ap.add_argument('--cam_rate', type=float, default=15.0)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
rng = random.Random(7)          # decor is identical for every trial

X0, X1, HW, WALL_H, WT = -1.0, 13.0, 1.25, 0.8, 0.1
ZONES = {'A_lit_textured': (-1.0, 3.0), 'B_dark_textured': (3.0, 6.0),
         'C_dark_featureless': (6.0, 9.0), 'D_lit_dynamic': (9.0, 13.0)}
obstacles = []   # {"type":"box","cx","cy","sx","sy"} or {"type":"cyl","cx","cy","r"}

def mat(r, g, b):
    return (f'<material><ambient>{r} {g} {b} 1</ambient><diffuse>{r} {g} {b} 1</diffuse>'
            f'<specular>0.05 0.05 0.05 1</specular></material>')

def box_visual(name, x, y, z, sx, sy, sz, rgb, coll=True):
    s = f'<visual name="{name}_v"><pose>{x:.3f} {y:.3f} {z:.3f} 0 0 0</pose><geometry><box><size>{sx:.3f} {sy:.3f} {sz:.3f}</size></box></geometry>{mat(*rgb)}</visual>'
    if coll:
        s += f'<collision name="{name}_c"><pose>{x:.3f} {y:.3f} {z:.3f} 0 0 0</pose><geometry><box><size>{sx:.3f} {sy:.3f} {sz:.3f}</size></box></geometry></collision>'
    return s

walls, decor = [], []
zone_wall_rgb = {'A_lit_textured': (0.85, 0.80, 0.70), 'B_dark_textured': (0.30, 0.30, 0.32),
                 'C_dark_featureless': (0.75, 0.75, 0.75), 'D_lit_dynamic': (0.85, 0.80, 0.70)}
for zn, (xa, xb) in ZONES.items():
    for side in (-1, 1):
        cy = side * (HW + WT / 2)
        walls.append(box_visual(f'wall_{zn}_{side}', (xa + xb) / 2, cy, WALL_H / 2, xb - xa, WT, WALL_H, zone_wall_rgb[zn]))
        obstacles.append({'type': 'box', 'name': f'wall_{zn}_{side}', 'cx': (xa + xb) / 2, 'cy': cy, 'sx': xb - xa, 'sy': WT})
for xe in (X0 - WT / 2, X1 + WT / 2):
    walls.append(box_visual(f'end_{xe:.0f}', xe, 0, WALL_H / 2, WT, 2 * HW + 2 * WT, WALL_H, (0.6, 0.6, 0.6)))
    obstacles.append({'type': 'box', 'name': 'end', 'cx': xe, 'cy': 0, 'sx': WT, 'sy': 2 * HW + 2 * WT})
# tunnel roof (casts shadow -> dark zone)
walls.append(box_visual('roof', 6.0, 0, WALL_H + 0.03, 6.0, 2 * HW + 2 * WT + 0.1, 0.06, (0.3, 0.3, 0.3), coll=False))
# static obstacles
obs_rgb = (0.15, 0.35, 0.75)
walls.append(box_visual('crate', 4.5, -0.40, 0.25, 0.4, 0.4, 0.5, obs_rgb))
obstacles.append({'type': 'box', 'name': 'crate', 'cx': 4.5, 'cy': -0.40, 'sx': 0.4, 'sy': 0.4})
cyl_xml = ''
for i, (cx, cy) in enumerate([(7.0, 0.40), (8.2, -0.40)]):
    cyl_xml += (f'<visual name="post{i}_v"><pose>{cx} {cy} 0.25 0 0 0</pose><geometry><cylinder><radius>0.15</radius><length>0.5</length></cylinder></geometry>{mat(0.92,0.92,0.92)}</visual>'
                f'<collision name="post{i}_c"><pose>{cx} {cy} 0.25 0 0 0</pose><geometry><cylinder><radius>0.15</radius><length>0.5</length></cylinder></geometry></collision>')
    obstacles.append({'type': 'cyl', 'name': f'post{i}', 'cx': cx, 'cy': cy, 'r': 0.15})

palette = [(0.8, 0.1, 0.1), (0.1, 0.6, 0.2), (0.1, 0.2, 0.8), (0.9, 0.7, 0.1), (0.1, 0.1, 0.1),
           (0.6, 0.1, 0.6), (0.0, 0.6, 0.7), (0.9, 0.4, 0.0), (1, 1, 1)]
k = 0
for zn, n_wall, n_floor in (('A_lit_textured', 45, 40), ('B_dark_textured', 30, 20), ('D_lit_dynamic', 45, 40)):
    xa, xb = ZONES[zn]
    for _ in range(n_wall):
        side = rng.choice((-1, 1)); w = rng.uniform(0.06, 0.30); h = rng.uniform(0.06, 0.30)
        x = rng.uniform(xa + 0.2, xb - 0.2); z = rng.uniform(0.08, WALL_H - 0.1)
        decor.append(box_visual(f'tile{k}', x, side * (HW - 0.006), z, w, 0.01, h, rng.choice(palette), coll=False)); k += 1
    for _ in range(n_floor):
        w = rng.uniform(0.05, 0.25); h = rng.uniform(0.05, 0.25)
        x = rng.uniform(xa + 0.2, xb - 0.2); y = rng.uniform(-HW + 0.1, HW - 0.1)
        decor.append(box_visual(f'ftile{k}', x, y, 0.001, w, h, 0.002, rng.choice(palette), coll=False)); k += 1
# featureless floor in zone C
decor.append(box_visual('c_floor', 7.5, 0, 0.0015, 3.0, 2 * HW, 0.003, (0.75, 0.75, 0.75), coll=False))

def cam_sensor(name, pose, w, h, hfov, rate, topic):
    return (f'<sensor name="{name}" type="camera"><pose>{pose}</pose><always_on>1</always_on><update_rate>{rate}</update_rate>'
            f'<topic>{topic}</topic><camera><horizontal_fov>{hfov}</horizontal_fov><image><width>{w}</width><height>{h}</height>'
            f'<format>R8G8B8</format></image><clip><near>0.1</near><far>60</far></clip></camera></sensor>')

observer = ''
if a.observer:
    # overview: from behind-left, high, looking down the corridor
    ox, oy, oz, tx, ty, tz = -2.6, -3.4, 3.4, 5.5, 0.0, 0.0
    yaw = math.atan2(ty - oy, tx - ox); pitch = math.atan2(oz - tz, math.hypot(tx - ox, ty - oy))
    observer = ('<model name="observer"><static>true</static><link name="obs_link">'
                + cam_sensor('overview', f'{ox} {oy} {oz} 0 {pitch:.4f} {yaw:.4f}', 1280, 720, 1.25, 0.5, '/observer/overview')
                + cam_sensor('top', '6 0 15 0 1.5708 1.5708', 1600, 400, 1.0, 0.5, '/observer/top')
                + cam_sensor('side', '10.3 -4.6 2.2 0 0.42 1.5708', 960, 540, 1.3, 0.5, '/observer/side')
                + '</link></model>')

mover = ('<model name="mover"><pose>10.3 0 0 0 0 0</pose>'
         '<link name="rail"><pose>0 0 0.02 0 0 0</pose><inertial><mass>1</mass><inertia><ixx>0.01</ixx><iyy>0.01</iyy><izz>0.01</izz>'
         '<ixy>0</ixy><ixz>0</ixz><iyz>0</iyz></inertia></inertial></link>'
         '<joint name="fix" type="fixed"><parent>world</parent><child>rail</child></joint>'
         '<link name="body"><pose>0 0 0.27 0 0 0</pose>'
         '<inertial><mass>20</mass><inertia><ixx>0.68</ixx><iyy>0.68</iyy><izz>0.53</izz><ixy>0</ixy><ixz>0</ixz><iyz>0</iyz></inertia></inertial>'
         '<collision name="c"><geometry><box><size>0.4 0.4 0.5</size></box></geometry></collision>'
         f'<visual name="v"><geometry><box><size>0.4 0.4 0.5</size></box></geometry>{mat(0.95,0.45,0.05)}</visual></link>'
         '<joint name="slider" type="prismatic"><parent>rail</parent><child>body</child><axis><xyz>0 1 0</xyz>'
         '<limit><lower>-0.9</lower><upper>0.9</upper><effort>2000</effort><velocity>1.0</velocity></limit></axis></joint>'
         '<plugin filename="gz-sim-joint-controller-system" name="gz::sim::systems::JointController">'
         '<joint_name>slider</joint_name><topic>/mover/vel</topic><initial_velocity>0</initial_velocity></plugin>'
         '<plugin filename="gz-sim-joint-state-publisher-system" name="gz::sim::systems::JointStatePublisher">'
         '<topic>/mover/joint_state</topic><joint_name>slider</joint_name></plugin>'
         '</model>')

world = f'''<?xml version="1.0"?>
<sdf version="1.8"><world name="default">
<physics name="1ms" type="ignored"><max_step_size>0.001</max_step_size><real_time_factor>1.0</real_time_factor></physics>
<plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
<plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
<plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
<plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors"><render_engine>ogre2</render_engine></plugin>
<plugin filename="gz-sim-imu-system" name="gz::sim::systems::Imu"/>
<scene><ambient>0.07 0.07 0.07 1</ambient><background>0.75 0.82 0.9 1</background><shadows>true</shadows><grid>false</grid></scene>
<light type="directional" name="sun"><cast_shadows>true</cast_shadows><pose>0 0 10 0 0 0</pose>
<diffuse>0.95 0.93 0.88 1</diffuse><specular>0.2 0.2 0.2 1</specular><direction>-0.25 0.15 -0.95</direction></light>
<model name="ground_plane"><static>true</static><link name="link">
<collision name="c"><geometry><plane><normal>0 0 1</normal><size>60 60</size></plane></geometry></collision>
<visual name="v"><geometry><plane><normal>0 0 1</normal><size>60 60</size></plane></geometry>{mat(0.62,0.62,0.6)}</visual></link></model>
<model name="corridor"><static>true</static><link name="link">{''.join(walls)}{cyl_xml}</link></model>
<model name="decor"><static>true</static><link name="link">{''.join(decor)}</link></model>
{mover}
{observer}
</world></sdf>'''
open(os.path.join(a.out, 'world.sdf'), 'w').write(world)

# ---- robot copy with ground-truth odometry + reduced camera rate ----
meta = {'robot_sdf': None, 'cam_gz_topic': '/camera/image_raw', 'gt': False}
try:
    from ament_index_python.packages import get_package_share_directory
    tb3 = get_package_share_directory('turtlebot3_gazebo')
    mdir = os.path.join(tb3, 'models', 'turtlebot3_waffle')
    src = open(os.path.join(mdir, 'model.sdf')).read()
    meta['orig_sdf'] = os.path.join(mdir, 'model.sdf')
    def fix_uri(m):
        u = m.group(1).strip()
        if u.startswith(('model://', 'file://', 'http', '/', 'package://')):
            return m.group(0)
        return f'<uri>{os.path.join(mdir, u)}</uri>'
    s = re.sub(r'<uri>([^<]*)</uri>', fix_uri, src)
    cam = re.search(r'<sensor[^>]*type=["\']camera["\'][^>]*>.*?</sensor>', s, re.S)
    if cam:
        blk = cam.group(0)
        t = re.search(r'<topic>([^<]*)</topic>', blk)
        if t:
            meta['cam_gz_topic'] = '/' + t.group(1).strip().lstrip('/')
        nb = re.sub(r'<update_rate>[^<]*</update_rate>', f'<update_rate>{a.cam_rate}</update_rate>', blk)
        nb = re.sub(r'<width>[^<]*</width>', '<width>640</width>', nb)
        nb = re.sub(r'<height>[^<]*</height>', '<height>360</height>', nb)
        s = s.replace(blk, nb)
    plug = ('<plugin filename="gz-sim-odometry-publisher-system" name="gz::sim::systems::OdometryPublisher">'
            '<odom_topic>/tb3/ground_truth</odom_topic><odom_frame>world</odom_frame><robot_base_frame>gt_base</robot_base_frame>'
            '<odom_publish_frequency>30</odom_publish_frequency><dimensions>2</dimensions></plugin>')
    i = s.rfind('</model>')
    s = s[:i] + plug + s[i:]
    out = os.path.join(a.out, 'robot.sdf'); open(out, 'w').write(s)
    meta.update(robot_sdf=out, gt=True)
except Exception as e:
    meta['error'] = repr(e)
json.dump({'zones': ZONES, 'obstacles': obstacles, 'goal': [12.0, 0.0], 'mover_x': 10.3,
           'mover_size': 0.4, 'half_width': HW}, open(os.path.join(a.out, 'obstacles.json'), 'w'), indent=1)
json.dump(meta, open(os.path.join(a.out, 'meta.json'), 'w'), indent=1)
print(json.dumps(meta))

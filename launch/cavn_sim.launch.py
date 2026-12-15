"""Gazebo Harmonic + TurtleBot3 Waffle in the CAVN corridor (ROS 2 Jazzy)."""
import json, os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (AppendEnvironmentVariable, DeclareLaunchArgument,
                            IncludeLaunchDescription, OpaqueFunction)
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _robot(context):
    wdir = LaunchConfiguration('wdir').perform(context)
    meta = json.load(open(os.path.join(wdir, 'meta.json')))
    tb3 = get_package_share_directory('turtlebot3_gazebo')
    sdf = meta.get('robot_sdf') or os.path.join(tb3, 'models', 'turtlebot3_waffle', 'model.sdf')
    acts = [Node(package='ros_gz_sim', executable='create', output='screen',
                 arguments=['-name', 'turtlebot3_waffle', '-file', sdf,
                            '-x', '0.0', '-y', '0.0', '-z', '0.01'])]
    yaml = os.path.join(tb3, 'params', 'turtlebot3_waffle_bridge.yaml')
    if os.path.exists(yaml):
        acts.append(Node(package='ros_gz_bridge', executable='parameter_bridge', output='screen',
                         parameters=[{'config_file': yaml}]))
    else:
        acts.append(Node(package='ros_gz_bridge', executable='parameter_bridge', output='screen',
                         arguments=['/scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan',
                                    '/odom@nav_msgs/msg/Odometry[gz.msgs.Odometry',
                                    '/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist']))
    acts.append(Node(package='ros_gz_image', executable='image_bridge', output='screen',
                     arguments=[meta.get('cam_gz_topic', '/camera/image_raw')],
                     remappings=[(meta.get('cam_gz_topic', '/camera/image_raw'), '/cavn/camera')]))
    extra = ['/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock',
             '/tb3/ground_truth@nav_msgs/msg/Odometry[gz.msgs.Odometry',
             '/mover/joint_state@sensor_msgs/msg/JointState[gz.msgs.Model',
             '/mover/vel@std_msgs/msg/Float64]gz.msgs.Double']
    acts.append(Node(package='ros_gz_bridge', executable='parameter_bridge', name='cavn_bridge',
                     output='screen', arguments=extra))
    acts.append(Node(package='ros_gz_image', executable='image_bridge', name='observer_bridge', output='screen',
                     arguments=['/observer/overview', '/observer/top', '/observer/side']))
    return acts


def generate_launch_description():
    tb3 = get_package_share_directory('turtlebot3_gazebo')
    rgs = get_package_share_directory('ros_gz_sim')
    wdir = LaunchConfiguration('wdir')
    gui = LaunchConfiguration('gui')
    world = [wdir, '/world.sdf']
    return LaunchDescription([
        DeclareLaunchArgument('wdir'),
        DeclareLaunchArgument('gui', default_value='false'),
        AppendEnvironmentVariable('GZ_SIM_RESOURCE_PATH', os.path.join(tb3, 'models')),
        IncludeLaunchDescription(PythonLaunchDescriptionSource(os.path.join(rgs, 'launch', 'gz_sim.launch.py')),
                                 launch_arguments={'gz_args': ['-r -s -v2 ', wdir, '/world.sdf'],
                                                   'on_exit_shutdown': 'true'}.items()),
        IncludeLaunchDescription(PythonLaunchDescriptionSource(os.path.join(rgs, 'launch', 'gz_sim.launch.py')),
                                 launch_arguments={'gz_args': '-g -v2 ', 'on_exit_shutdown': 'false'}.items(),
                                 condition=IfCondition(gui)),
        OpaqueFunction(function=_robot),
    ])

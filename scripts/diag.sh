#!/bin/bash
# Dumps the parts of the TurtleBot3/Gazebo install that the experiment depends on.
TB3=$(ros2 pkg prefix turtlebot3_gazebo)/share/turtlebot3_gazebo
echo "== tb3 share: $TB3"; ls $TB3 $TB3/launch $TB3/params $TB3/models 2>&1
echo "== waffle bridge yaml"; cat $TB3/params/turtlebot3_waffle_bridge.yaml 2>&1
echo "== waffle sdf (sensors/plugins/topics/uris)"; grep -nE "<sensor|<plugin|<topic|<uri|update_rate|<model |frame_name|odom|cmd_vel" $TB3/models/turtlebot3_waffle/model.sdf 2>&1 | head -80
echo "== spawn launch"; sed -n '1,200p' $TB3/launch/spawn_turtlebot3.launch.py 2>&1 | grep -nE "bridge|image|arguments|x_pose|create" 
echo "== gz"; gz sim --versions 2>&1; echo "== glx"; (glxinfo -B 2>/dev/null || echo "no glxinfo") | head -12

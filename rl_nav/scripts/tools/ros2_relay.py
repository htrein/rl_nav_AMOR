#!/usr/bin/env python3
"""ROS 2 Relay Node para Isaac Lab.

Executado sob Python 3.10 do sistema (/usr/bin/python3) para garantir compatibilidade
100% nativa com o ROS 2 Humble e suas bibliotecas C/C++.
Recebe telemetria e comandos do Isaac Lab via UDP localhost e publica nos tópicos
padrão do ROS 2 com timestamps sincronizados com o relógio ROS.
"""

import json
import math
import os
import signal
import socket
import sys

# Garante acesso aos pacotes nativos do ROS 2 Humble
for p in ["/opt/ros/humble/local/lib/python3.10/dist-packages", "/opt/ros/humble/lib/python3.10/site-packages"]:
    if os.path.exists(p) and p not in sys.path:
        sys.path.append(p)

import rclpy
from geometry_msgs.msg import TransformStamped, Twist, Point, Vector3
from nav_msgs.msg import Odometry, Path
from geometry_msgs.msg import PoseStamped
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import LaserScan
from visualization_msgs.msg import Marker
import tf2_ros


def main():
    rclpy.init()
    node = rclpy.create_node("husky_isaaclab_relay")

    pub_clock = node.create_publisher(Clock, "/clock", 10)
    pub_cmd_vel = node.create_publisher(Twist, "/husky/cmd_vel", 10)
    pub_odom = node.create_publisher(Odometry, "/husky/odom", 10)
    pub_scan = node.create_publisher(LaserScan, "/husky/scan", 10)
    pub_path = node.create_publisher(Path, "/husky/path", 10)
    pub_marker = node.create_publisher(Marker, "/husky/marker", 10)
    pub_preference = node.create_publisher(Vector3, "/husky/preference", 10)
    tf_broadcaster = tf2_ros.TransformBroadcaster(node)

    path_msg = Path()
    path_msg.header.frame_id = "odom"
    last_path_time = -1.0

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("127.0.0.1", 9876))
    sock.settimeout(0.1)

    print("[ROS 2 Relay] Ativo em 127.0.0.1:9876.")
    print("    - /husky/cmd_vel  (geometry_msgs/msg/Twist)")
    print("    - /husky/odom     (nav_msgs/msg/Odometry)")
    print("    - /husky/scan     (sensor_msgs/msg/LaserScan)")
    print("    - /husky/path     (nav_msgs/msg/Path)")
    print("    - /husky/marker   (visualization_msgs/msg/Marker)")
    print("    - /clock          (rosgraph_msgs/msg/Clock)")
    print("    - /tf             (tf2_msgs/msg/TFMessage)")
    sys.stdout.flush()

    running = True

    def sig_handler(sig, frame):
        nonlocal running
        running = False

    signal.signal(signal.SIGINT, sig_handler)
    signal.signal(signal.SIGTERM, sig_handler)

    try:
        while running and rclpy.ok():
            try:
                data, _ = sock.recvfrom(65535)
            except socket.timeout:
                rclpy.spin_once(node, timeout_sec=0.01)
                continue

            msg_dict = json.loads(data.decode("utf-8"))

            sim_time = msg_dict.get("time", 0.0)
            sec = int(sim_time)
            nanosec = int((sim_time - sec) * 1e9)

            # Usamos o relógio do nó para compatibilidade direta com RViz (wall-time ou sim-time)
            stamp = node.get_clock().now().to_msg()

            # 1. Clock da simulação
            clock_msg = Clock()
            clock_msg.clock.sec = sec
            clock_msg.clock.nanosec = nanosec
            pub_clock.publish(clock_msg)

            # 2. cmd_vel
            if "cmd_vel" in msg_dict:
                v, w = msg_dict["cmd_vel"]
                twist = Twist()
                twist.linear.x = float(v)
                twist.angular.z = float(w)
                pub_cmd_vel.publish(twist)

            if "preference" in msg_dict:
                pw = msg_dict["preference"]
                pref_msg = Vector3()
                pref_msg.x = float(pw[0])
                pref_msg.y = float(pw[1])
                pref_msg.z = float(pw[2])
                pub_preference.publish(pref_msg)

            # 3. Odometry & TF
            if "odom" in msg_dict:
                odom_info = msg_dict["odom"]
                pos = odom_info["pos"]
                quat = odom_info["quat"]  # [w, x, y, z]
                lin_vel = odom_info["lin_vel"]
                ang_vel = odom_info["ang_vel"]

                odom = Odometry()
                odom.header.stamp = stamp
                odom.header.frame_id = "odom"
                odom.child_frame_id = "base_link"

                odom.pose.pose.position.x = float(pos[0])
                odom.pose.pose.position.y = float(pos[1])
                odom.pose.pose.position.z = float(pos[2])

                odom.pose.pose.orientation.w = float(quat[0])
                odom.pose.pose.orientation.x = float(quat[1])
                odom.pose.pose.orientation.y = float(quat[2])
                odom.pose.pose.orientation.z = float(quat[3])

                odom.twist.twist.linear.x = float(lin_vel[0])
                odom.twist.twist.linear.y = float(lin_vel[1])
                odom.twist.twist.angular.z = float(ang_vel[2])
                pub_odom.publish(odom)

                # TF broadcast: odom -> base_link
                t = TransformStamped()
                t.header.stamp = stamp
                t.header.frame_id = "odom"
                t.child_frame_id = "base_link"
                t.transform.translation.x = float(pos[0])
                t.transform.translation.y = float(pos[1])
                t.transform.translation.z = float(pos[2])
                t.transform.rotation.w = float(quat[0])
                t.transform.rotation.x = float(quat[1])
                t.transform.rotation.y = float(quat[2])
                t.transform.rotation.z = float(quat[3])
                tf_broadcaster.sendTransform(t)

                # Trajetória / Path (amostrada a 2 Hz para evitar inchar o arquivo rosbag)
                if sim_time < last_path_time:
                    path_msg.poses.clear()
                    last_path_time = -1.0

                if (sim_time - last_path_time) >= 0.5:
                    last_path_time = sim_time
                    pose_stamped = PoseStamped()
                    pose_stamped.header.stamp = stamp
                    pose_stamped.header.frame_id = "odom"
                    pose_stamped.pose = odom.pose.pose
                    path_msg.header.stamp = stamp
                    path_msg.poses.append(pose_stamped)
                    if len(path_msg.poses) > 500:
                        path_msg.poses.pop(0)
                    pub_path.publish(path_msg)

                # Marcador Visual 3D do Robô Husky no RViz (Chassi com indicador de frente)
                marker = Marker()
                marker.header.stamp = stamp
                marker.header.frame_id = "base_link"
                marker.ns = "husky"
                marker.id = 0
                marker.type = Marker.CUBE
                marker.action = Marker.ADD
                marker.pose.position.x = 0.0
                marker.pose.position.y = 0.0
                marker.pose.position.z = 0.12
                marker.pose.orientation.w = 1.0
                marker.scale.x = 0.98   # comprimento
                marker.scale.y = 0.67   # largura
                marker.scale.z = 0.25   # altura
                marker.color.r = 0.2
                marker.color.g = 0.2
                marker.color.b = 0.2
                marker.color.a = 0.9
                pub_marker.publish(marker)

                # Marcador do indicador amarelo frontal
                front_marker = Marker()
                front_marker.header.stamp = stamp
                front_marker.header.frame_id = "base_link"
                front_marker.ns = "husky_front"
                front_marker.id = 1
                front_marker.type = Marker.SPHERE
                front_marker.action = Marker.ADD
                front_marker.pose.position.x = 0.35
                front_marker.pose.position.y = 0.0
                front_marker.pose.position.z = 0.25
                front_marker.pose.orientation.w = 1.0
                front_marker.scale.x = 0.15
                front_marker.scale.y = 0.15
                front_marker.scale.z = 0.15
                front_marker.color.r = 1.0
                front_marker.color.g = 0.85
                front_marker.color.b = 0.0
                front_marker.color.a = 1.0
                pub_marker.publish(front_marker)

            # 4. LaserScan
            if "scan" in msg_dict:
                ranges = msg_dict["scan"]
                num_rays = len(ranges)
                if num_rays > 0:
                    scan = LaserScan()
                    scan.header.stamp = stamp
                    scan.header.frame_id = "base_link"
                    scan.angle_min = -math.pi
                    scan.angle_max = math.pi
                    scan.angle_increment = (2.0 * math.pi) / num_rays
                    scan.time_increment = 0.0
                    scan.scan_time = 0.1
                    scan.range_min = 0.05
                    scan.range_max = 4.0
                    scan.ranges = [float(r) for r in ranges]
                    pub_scan.publish(scan)

            rclpy.spin_once(node, timeout_sec=0.0)

    finally:
        sock.close()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()

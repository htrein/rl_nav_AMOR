#!/usr/bin/env python3
# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import json
import math
import os
import signal
import socket
import sys

for p in [
    "/opt/ros/humble/local/lib/python3.10/dist-packages",
    "/opt/ros/humble/lib/python3.10/site-packages",
]:
    if os.path.exists(p) and p not in sys.path:
        sys.path.append(p)

import rclpy
from geometry_msgs.msg import PointStamped, PoseStamped, TransformStamped, Twist, Vector3
from nav_msgs.msg import MapMetaData, OccupancyGrid, Odometry, Path
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Float32, String
import tf2_ros
from visualization_msgs.msg import Marker


def build_costmap_msg(cylinders_xy, stamp):
    """Constroi OccupancyGrid 2D do mundo BARN com raio de cilindro (0.075m) e inflacao de seguranca."""
    origin_x, origin_y = -2.50, -5.00
    res = 0.05
    width = 100   # 5.0 m (-2.5 a +2.5)
    height = 240  # 12.0 m (-5.0 a +7.0)

    grid = [0] * (width * height)
    r_obs_sq = (0.075 + 0.025) ** 2
    r_inf_sq = (0.075 + 0.25) ** 2

    for iy in range(height):
        cy = origin_y + (iy + 0.5) * res
        for ix in range(width):
            cx = origin_x + (ix + 0.5) * res
            val = 0
            if abs(cx) >= 2.10:
                val = 100
            elif abs(cx) >= 1.85:
                val = 50
            if val < 100:
                for ox, oy in cylinders_xy:
                    dsq = (cx - ox) ** 2 + (cy - oy) ** 2
                    if dsq <= r_obs_sq:
                        val = 100
                        break
                    elif dsq <= r_inf_sq and val < 65:
                        val = 65
            grid[iy * width + ix] = val

    msg = OccupancyGrid()
    msg.header.stamp = stamp
    msg.header.frame_id = "odom"
    msg.info = MapMetaData()
    msg.info.resolution = res
    msg.info.width = width
    msg.info.height = height
    msg.info.origin.position.x = origin_x
    msg.info.origin.position.y = origin_y
    msg.info.origin.orientation.w = 1.0
    msg.data = grid
    return msg


def build_online_costmap_msg(costmap, stamp):
    msg = OccupancyGrid()
    msg.header.stamp = stamp
    msg.header.frame_id = "odom"
    msg.info.resolution = costmap["resolution"]
    msg.info.width = costmap["width"]
    msg.info.height = costmap["height"]
    msg.info.origin.position.x, msg.info.origin.position.y = map(float, costmap["origin"])
    msg.info.origin.orientation.w = 1.0
    msg.data = costmap["data"]
    return msg


def main():
    rclpy.init()
    node = rclpy.create_node("jackal_barn_relay")

    pub_clock = node.create_publisher(Clock, "/clock", 10)
    pub_cmd_vel = node.create_publisher(Twist, "/jackal/cmd_vel", 10)
    pub_raw_cmd_vel = node.create_publisher(Twist, "/jackal/raw_cmd_vel", 10)
    pub_odom = node.create_publisher(Odometry, "/jackal/odom", 10)
    pub_scan = node.create_publisher(LaserScan, "/jackal/scan", 10)
    pub_hlp_pref = node.create_publisher(Vector3, "/jackal/hlp_preference", 10)
    pub_ref_path = node.create_publisher(Path, "/jackal/reference_path", 10)
    pub_path = node.create_publisher(Path, "/jackal/path", 10)
    pub_target = node.create_publisher(PoseStamped, "/jackal/target", 10)
    pub_local_goal = node.create_publisher(PointStamped, "/jackal/local_goal", 10)
    pub_clearance = node.create_publisher(Float32, "/jackal/clearance", 10)
    pub_clearance_dir = node.create_publisher(Vector3, "/jackal/clearance_dir", 10)
    pub_costmap = node.create_publisher(OccupancyGrid, "/jackal/costmap", 10)
    pub_online_costmap = node.create_publisher(OccupancyGrid, "/jackal/online_costmap", 10)
    pub_status = node.create_publisher(String, "/jackal/status", 10)
    pub_marker = node.create_publisher(Marker, "/jackal/marker", 10)

    tf_broadcaster = tf2_ros.TransformBroadcaster(node)
    tf_static_broadcaster = tf2_ros.StaticTransformBroadcaster(node)

    # Transform estatico base_link -> laser_frame
    static_t = TransformStamped()
    static_t.header.stamp = node.get_clock().now().to_msg()
    static_t.header.frame_id = "base_link"
    static_t.child_frame_id = "laser_frame"
    static_t.transform.translation.x = 0.12
    static_t.transform.translation.y = 0.0
    static_t.transform.translation.z = 0.15
    static_t.transform.rotation.w = 1.0
    tf_static_broadcaster.sendTransform(static_t)

    path_msg = Path()
    path_msg.header.frame_id = "odom"
    ref_path_msg = Path()
    ref_path_msg.header.frame_id = "odom"

    last_path_time = -1.0
    last_ref_pub_time = -1.0

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("127.0.0.1", 9877))
    sock.settimeout(0.1)

    print("[ROS 2 Relay Jackal] Ativo em 127.0.0.1:9877.")
    sys.stdout.flush()

    running = True
    last_hlp_pref = [0.333, 0.333, 0.333]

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

            stamp = node.get_clock().now().to_msg()

            # 1. Clock
            clock_msg = Clock()
            clock_msg.clock.sec = sec
            clock_msg.clock.nanosec = nanosec
            pub_clock.publish(clock_msg)

            # 2. Cmd Vel & Raw Cmd Vel
            if "cmd_vel" in msg_dict:
                v, w = msg_dict["cmd_vel"]
                twist = Twist()
                twist.linear.x = float(v)
                twist.angular.z = float(w)
                pub_cmd_vel.publish(twist)

            if "raw_cmd_vel" in msg_dict:
                rv, rw = msg_dict["raw_cmd_vel"]
                rtwist = Twist()
                rtwist.linear.x = float(rv)
                rtwist.angular.z = float(rw)
                pub_raw_cmd_vel.publish(rtwist)

            # 3. Preferencia de Pareto HLP [w_vel, w_seg, w_suav]
            if "hlp_preference" in msg_dict:
                pw = msg_dict["hlp_preference"]
                last_hlp_pref[0] = float(pw[0])
                last_hlp_pref[1] = float(pw[1])
                last_hlp_pref[2] = float(pw[2])
                pref_msg = Vector3()
                pref_msg.x = last_hlp_pref[0]
                pref_msg.y = last_hlp_pref[1]
                pref_msg.z = last_hlp_pref[2]
                pub_hlp_pref.publish(pref_msg)

            # 4. Odometry & TF
            if "odom" in msg_dict:
                odom_info = msg_dict["odom"]
                pos = odom_info["pos"]
                quat = odom_info["quat"]
                lin_vel = odom_info["lin_vel"]
                ang_vel = odom_info["ang_vel"]

                odom = Odometry()
                odom.header.stamp = stamp
                odom.header.frame_id = "odom"
                odom.child_frame_id = "base_link"

                odom.pose.pose.position.x = float(pos[0])
                odom.pose.pose.position.y = float(pos[1])
                odom.pose.pose.position.z = float(pos[2])

                odom.pose.pose.orientation.x = float(quat[0])
                odom.pose.pose.orientation.y = float(quat[1])
                odom.pose.pose.orientation.z = float(quat[2])
                odom.pose.pose.orientation.w = float(quat[3])

                odom.twist.twist.linear.x = float(lin_vel[0])
                odom.twist.twist.linear.y = float(lin_vel[1])
                odom.twist.twist.angular.z = float(ang_vel[2])
                pub_odom.publish(odom)

                # TF dynamic odom -> base_link
                t = TransformStamped()
                t.header.stamp = stamp
                t.header.frame_id = "odom"
                t.child_frame_id = "base_link"
                t.transform.translation.x = float(pos[0])
                t.transform.translation.y = float(pos[1])
                t.transform.translation.z = float(pos[2])
                t.transform.rotation.x = float(quat[0])
                t.transform.rotation.y = float(quat[1])
                t.transform.rotation.z = float(quat[2])
                t.transform.rotation.w = float(quat[3])
                tf_broadcaster.sendTransform(t)

                # Historico de trajetoria (amostragem a 4 Hz)
                if sim_time < last_path_time:
                    path_msg.poses.clear()
                    last_path_time = -1.0

                if (sim_time - last_path_time) >= 0.25:
                    last_path_time = sim_time
                    pose_stamped = PoseStamped()
                    pose_stamped.header.stamp = stamp
                    pose_stamped.header.frame_id = "odom"
                    pose_stamped.pose = odom.pose.pose
                    path_msg.header.stamp = stamp
                    path_msg.poses.append(pose_stamped)
                    if len(path_msg.poses) > 1000:
                        path_msg.poses.pop(0)
                    pub_path.publish(path_msg)

                # Marcador 3D do Clearpath Jackal com coloracao dinamica por peso dominante da HLP
                marker = Marker()
                marker.header.stamp = stamp
                marker.header.frame_id = "base_link"
                marker.ns = "jackal_chassis"
                marker.id = 0
                marker.type = Marker.CUBE
                marker.action = Marker.ADD
                marker.pose.position.x = 0.0
                marker.pose.position.y = 0.0
                marker.pose.position.z = 0.12
                marker.pose.orientation.w = 1.0
                marker.scale.x = 0.508
                marker.scale.y = 0.430
                marker.scale.z = 0.250
                # Vermelho = Seguro, Azul = Progresso, Verde = Suavidade
                marker.color.r = float(0.15 + 0.85 * last_hlp_pref[1])
                marker.color.g = float(0.15 + 0.85 * last_hlp_pref[2])
                marker.color.b = float(0.15 + 0.85 * last_hlp_pref[0])
                marker.color.a = 0.95
                pub_marker.publish(marker)

                # Marcador de Texto 3D com a telemetria da HLP flutuando sobre o chassi
                text_marker = Marker()
                text_marker.header.stamp = stamp
                text_marker.header.frame_id = "base_link"
                text_marker.ns = "jackal_hlp_text"
                text_marker.id = 1
                text_marker.type = Marker.TEXT_VIEW_FACING
                text_marker.action = Marker.ADD
                text_marker.pose.position.x = 0.0
                text_marker.pose.position.y = 0.0
                text_marker.pose.position.z = 0.48
                text_marker.scale.z = 0.16
                text_marker.color.r = 1.0
                text_marker.color.g = 1.0
                text_marker.color.b = 1.0
                text_marker.color.a = 1.0
                text_marker.text = f"HLP: Prog:{last_hlp_pref[0]*100:.0f}%  Safe:{last_hlp_pref[1]*100:.0f}%  Smooth:{last_hlp_pref[2]*100:.0f}%"
                pub_marker.publish(text_marker)

            # 5. LaserScan (720 feixes, 4.0m max_range)
            if "scan" in msg_dict:
                ranges = msg_dict["scan"]
                num_rays = len(ranges)
                if num_rays > 0:
                    scan = LaserScan()
                    scan.header.stamp = stamp
                    scan.header.frame_id = "laser_frame"
                    scan.angle_min = -math.pi
                    scan.angle_max = math.pi
                    scan.angle_increment = (2.0 * math.pi) / num_rays
                    scan.time_increment = 0.0
                    scan.scan_time = 0.04
                    scan.range_min = 0.05
                    scan.range_max = float(msg_dict.get("scan_max_range", 4.0))
                    scan.ranges = [float(r) for r in ranges]
                    pub_scan.publish(scan)

            # 6. Alvo global & Objetivo Local (Carrot Point)
            if "target" in msg_dict:
                t_pos = msg_dict["target"]
                target_msg = PoseStamped()
                target_msg.header.stamp = stamp
                target_msg.header.frame_id = "odom"
                target_msg.pose.position.x = float(t_pos[0])
                target_msg.pose.position.y = float(t_pos[1])
                target_msg.pose.position.z = float(t_pos[2])
                target_msg.pose.orientation.w = 1.0
                pub_target.publish(target_msg)

            if "local_goal" in msg_dict:
                lg = msg_dict["local_goal"]
                lg_msg = PointStamped()
                lg_msg.header.stamp = stamp
                lg_msg.header.frame_id = "odom"
                lg_msg.point.x = float(lg[0])
                lg_msg.point.y = float(lg[1])
                lg_msg.point.z = 0.10
                pub_local_goal.publish(lg_msg)

            # 7. Caminho de Referencia Otimo A*
            if "reference_path" in msg_dict:
                pts = msg_dict["reference_path"]
                if len(pts) > 0 and ((sim_time - last_ref_pub_time) >= 1.0 or last_ref_pub_time < 0 or sim_time < last_ref_pub_time):
                    last_ref_pub_time = sim_time
                    ref_path_msg.poses.clear()
                    ref_path_msg.header.stamp = stamp
                    for pt in pts:
                        p = PoseStamped()
                        p.header.stamp = stamp
                        p.header.frame_id = "odom"
                        p.pose.position.x = float(pt[0])
                        p.pose.position.y = float(pt[1])
                        p.pose.position.z = 0.05
                        p.pose.orientation.w = 1.0
                        ref_path_msg.poses.append(p)
                    pub_ref_path.publish(ref_path_msg)

            # 8. Clearance & Clearance Direcional
            if "clearance" in msg_dict:
                c_msg = Float32()
                c_msg.data = float(msg_dict["clearance"])
                pub_clearance.publish(c_msg)

            if "clearance_dir" in msg_dict:
                cd = msg_dict["clearance_dir"]
                cd_msg = Vector3()
                cd_msg.x = float(cd[0])
                cd_msg.y = float(cd[1])
                cd_msg.z = float(cd[2])
                pub_clearance_dir.publish(cd_msg)

            # 9. Costmap 2D (OccupancyGrid)
            if "cylinders" in msg_dict:
                cmap_msg = build_costmap_msg(msg_dict["cylinders"], stamp)
                pub_costmap.publish(cmap_msg)

            if "online_costmap" in msg_dict:
                pub_online_costmap.publish(build_online_costmap_msg(msg_dict["online_costmap"], stamp))

            # 10. Status
            if "status" in msg_dict:
                s_msg = String()
                s_msg.data = str(msg_dict["status"])
                pub_status.publish(s_msg)

            rclpy.spin_once(node, timeout_sec=0.0)

    finally:
        sock.close()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()

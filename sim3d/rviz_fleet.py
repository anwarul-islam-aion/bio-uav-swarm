"""RViz view of a Gazebo fleet run (WSL, ROS 2 Humble). Display only: listens to the drones' odometry and
publishes markers; it sends nothing to the drones and the controllers never see it.

Markers on /confly/markers (frame "world" = Gazebo world = odometry frame, see gen_world.py):
trees (cylinders from forest.json), forest band outline, goal line, drones (body + heading arrow, leader
in orange), flown trails, and the arrow-formation links (d0-d1, d0-d2, d1-d3, d2-d4).

  python3 sim3d/rviz_fleet.py --world_dir sim3d/worlds/forest_s0_kin
  rviz2 -d sim3d/confly_fleet.rviz
"""
import argparse
import json
import math
from pathlib import Path

import rclpy
from geometry_msgs.msg import Point, TransformStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from tf2_ros.static_transform_broadcaster import StaticTransformBroadcaster
from tf2_ros.transform_broadcaster import TransformBroadcaster
from visualization_msgs.msg import Marker, MarkerArray

FRAME = "world"
TREE_H = 6.0                      # gen_world.py: trees are 6 m tall
LINKS = [(0, 1), (0, 2), (1, 3), (2, 4)]


def col(m, r, g, b, a=1.0):
    m.color.r, m.color.g, m.color.b, m.color.a = float(r), float(g), float(b), float(a)


def pt(x, y, z=0.0):
    p = Point()
    p.x, p.y, p.z = float(x), float(y), float(z)
    return p


class FleetViz(Node):
    def __init__(self, meta, trail_step):
        super().__init__("confly_fleet_viz")
        self.meta = meta
        self.names = [d["name"] for d in meta["drones"]]
        self.odom = {n: None for n in self.names}
        self.trail = {n: [] for n in self.names}
        self.trail_step = trail_step
        for n in self.names:
            self.create_subscription(Odometry, f"/{n}/odometry", lambda m, n=n: self.on_odom(n, m),
                                     qos_profile_sensor_data)
        self.pub = self.create_publisher(MarkerArray, "/confly/markers", 10)
        self.tf = StaticTransformBroadcaster(self)      # gives RViz a "world" frame to fix on
        t = TransformStamped()
        t.header.frame_id, t.child_frame_id = FRAME, "confly"
        t.transform.rotation.w = 1.0
        self.tf.sendTransform(t)
        self.follow = TransformBroadcaster(self)        # frame "fleet" at the leader: the RViz camera follows it
        self.static = self.static_markers()
        self.create_timer(0.1, self.tick)

    def on_odom(self, n, m):
        self.odom[n] = m
        p = m.pose.pose.position
        tr = self.trail[n]
        if not tr or math.hypot(p.x - tr[-1][0], p.y - tr[-1][1]) >= self.trail_step:
            tr.append((p.x, p.y, p.z))

    def marker(self, ns, mid, typ):
        m = Marker()
        m.header.frame_id = FRAME
        m.ns, m.id, m.type, m.action = ns, mid, typ, Marker.ADD
        m.pose.orientation.w = 1.0
        return m

    def static_markers(self):
        out = []
        for i, (x, y, r) in enumerate(self.meta["trees"]):
            m = self.marker("trees", i, Marker.CYLINDER)
            m.pose.position = pt(x, y, TREE_H / 2)
            m.scale.x = m.scale.y = 2 * r
            m.scale.z = TREE_H
            col(m, 0.33, 0.55, 0.25, 0.9)
            out.append(m)
        x0, x1, yb = self.meta["band"]                     # band x0..x1, |y| <= yb
        m = self.marker("band", 0, Marker.LINE_STRIP)
        m.points = [pt(x0, -yb), pt(x1, -yb), pt(x1, yb), pt(x0, yb), pt(x0, -yb)]
        m.scale.x = 0.08
        col(m, 0.4, 0.4, 0.4)
        out.append(m)
        m = self.marker("goal", 0, Marker.LINE_STRIP)
        gx = self.meta["goal_x"]
        m.points = [pt(gx, -yb, 0.02), pt(gx, yb, 0.02)]
        m.scale.x = 0.2
        col(m, 0.85, 0.1, 0.1)
        out.append(m)
        m = self.marker("labels", 0, Marker.TEXT_VIEW_FACING)
        m.pose.position = pt(gx, 0, 2.5)
        m.scale.z = 1.0
        m.text = "GOAL"
        col(m, 0.85, 0.1, 0.1)
        out.append(m)
        return out

    def tick(self):
        arr = MarkerArray()
        arr.markers.extend(self.static)
        pos = {}
        r_vis = 0.6                                        # drawn much larger than the 0.1 m body so it is visible
        for i, n in enumerate(self.names):
            od = self.odom[n]
            if od is None:
                continue
            p, q = od.pose.pose.position, od.pose.pose.orientation
            pos[i] = (p.x, p.y, p.z)
            lead = i == 0
            rgb = (1.0, 0.55, 0.0) if lead else (0.15, 0.45, 0.95)
            m = self.marker("drones", i, Marker.SPHERE)
            m.pose.position = pt(p.x, p.y, p.z)
            m.scale.x = m.scale.y = m.scale.z = r_vis
            col(m, *rgb)
            arr.markers.append(m)
            m = self.marker("heading", i, Marker.ARROW)
            m.pose.position = pt(p.x, p.y, p.z)
            m.pose.orientation = q
            m.scale.x, m.scale.y, m.scale.z = 1.2, 0.15, 0.15
            col(m, *rgb)
            arr.markers.append(m)
            m = self.marker("names", i, Marker.TEXT_VIEW_FACING)
            m.pose.position = pt(p.x, p.y, p.z + 0.8)
            m.scale.z = 0.5
            m.text = n
            col(m, 1, 1, 1)
            arr.markers.append(m)
            if len(self.trail[n]) > 1:
                m = self.marker("trails", i, Marker.LINE_STRIP)
                m.points = [pt(*t) for t in self.trail[n]]
                m.scale.x = 0.1
                col(m, *rgb, 0.8)
                arr.markers.append(m)
        if 0 in pos:
            t = TransformStamped()
            t.header.stamp = self.get_clock().now().to_msg()
            t.header.frame_id, t.child_frame_id = FRAME, "fleet"
            t.transform.translation.x, t.transform.translation.y = pos[0][0] - 1.5, pos[0][1]
            t.transform.rotation.w = 1.0
            self.follow.sendTransform(t)
        m = self.marker("formation", 0, Marker.LINE_LIST)
        for a, b in LINKS:
            if a in pos and b in pos:
                m.points += [pt(*pos[a]), pt(*pos[b])]
        m.scale.x = 0.08
        col(m, 1, 1, 0.2, 0.9)
        if m.points:
            arr.markers.append(m)
        t = [od.header.stamp.sec + 1e-9 * od.header.stamp.nanosec for od in self.odom.values() if od is not None]
        if t:
            m = self.marker("labels", 1, Marker.TEXT_VIEW_FACING)
            m.pose.position = pt(0, 0, 4.0)
            m.scale.z = 0.8
            m.text = f"t = {min(t):5.1f} s"
            col(m, 1, 1, 1)
            arr.markers.append(m)
        self.pub.publish(arr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world_dir", required=True)
    ap.add_argument("--trail_step", type=float, default=0.1, help="metres between trail points")
    a, ros_args = ap.parse_known_args()
    meta = json.loads((Path(a.world_dir) / "forest.json").read_text())
    rclpy.init(args=ros_args)
    node = FleetViz(meta, a.trail_step)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()

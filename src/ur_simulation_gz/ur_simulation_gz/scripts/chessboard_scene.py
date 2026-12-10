#!/usr/bin/env python3
"""Mirror the Gazebo chessboard into RViz and MoveIt.

- static TF  world -> chessboard  (board center, on the floor)
- mesh Marker on /chessboard_marker (textured GLB, same offset as model.sdf)
- collision box in the MoveIt planning scene so plans avoid the board

Pose comes from the x / y / z / yaw parameters, which kite_sim.launch.py
sets from the same launch args it uses for the Gazebo spawn.
"""
import math

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from geometry_msgs.msg import Pose, TransformStamped
from moveit_msgs.msg import CollisionObject, PlanningScene
from moveit_msgs.srv import ApplyPlanningScene
from shape_msgs.msg import SolidPrimitive
from tf2_ros import StaticTransformBroadcaster
from visualization_msgs.msg import Marker

BOARD_SIZE = 0.38    # m, outer frame (from the GLB bounds)
BOARD_HEIGHT = 0.025  # m, top surface height (measured board)
MESH_HEIGHT = 0.04    # m, thickness of chessboard.glb (scaled down to BOARD_HEIGHT)


class ChessboardScene(Node):
    def __init__(self):
        super().__init__('chessboard_scene')
        # defaults = the measured real board (kite_sim.launch.py BOARD_POSE)
        x = self.declare_parameter('x', -0.838).value
        y = self.declare_parameter('y', 0.021).value
        z = self.declare_parameter('z', 0.013).value
        yaw = self.declare_parameter('yaw', -3.1205).value
        self.world = self.declare_parameter('world_frame', 'world').value

        self._publish_tf(x, y, z, yaw)
        self._publish_marker()
        self._add_collision_box()

    def _publish_tf(self, x, y, z, yaw):
        self.tf_pub = StaticTransformBroadcaster(self)
        t = TransformStamped()
        t.header.stamp = self.get_clock().now().to_msg()
        t.header.frame_id = self.world
        t.child_frame_id = 'chessboard'
        t.transform.translation.x = float(x)
        t.transform.translation.y = float(y)
        t.transform.translation.z = float(z)
        t.transform.rotation.z = math.sin(yaw / 2.0)
        t.transform.rotation.w = math.cos(yaw / 2.0)
        self.tf_pub.sendTransform(t)
        self.get_logger().info(
            f'chessboard at x={x:.3f} y={y:.3f} z={z:.3f} yaw={yaw:.3f} '
            f'({math.hypot(x, y):.3f} m from robot base)')

    def _publish_marker(self):
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.marker_pub = self.create_publisher(Marker, 'chessboard_marker', latched)
        m = Marker()
        m.header.frame_id = 'chessboard'
        m.ns, m.id = 'chessboard', 0
        m.type, m.action = Marker.MESH_RESOURCE, Marker.ADD
        m.mesh_resource = 'package://ur_simulation_gz/models/chessboard/chessboard.glb'
        m.mesh_use_embedded_materials = True
        # same as the <visual><pose> in model.sdf: GLB is Y-up, re-center on origin
        m.pose.position.x, m.pose.position.y = 0.09364, 0.14619
        m.pose.orientation.x = m.pose.orientation.w = math.sqrt(0.5)
        m.scale.x = m.scale.z = 1.0
        m.scale.y = BOARD_HEIGHT / MESH_HEIGHT  # mesh Y is the height (same scale as model.sdf)
        m.color.a = 0.0  # 0 alpha + embedded materials -> use the GLB textures
        self.marker_pub.publish(m)

    def _add_collision_box(self):
        # poll from a timer instead of blocking, so spin() runs and Ctrl-C is clean
        self.scene_cli = self.create_client(ApplyPlanningScene, 'apply_planning_scene')
        self.get_logger().info('waiting for MoveIt (apply_planning_scene)...')
        self.scene_timer = self.create_timer(1.0, self._try_add_collision_box)

    def _try_add_collision_box(self):
        if not self.scene_cli.service_is_ready():
            return
        self.scene_timer.cancel()

        box = SolidPrimitive(type=SolidPrimitive.BOX,
                             dimensions=[BOARD_SIZE, BOARD_SIZE, BOARD_HEIGHT])
        pose = Pose()
        pose.position.z = BOARD_HEIGHT / 2.0
        pose.orientation.w = 1.0

        obj = CollisionObject(id='chessboard', operation=CollisionObject.ADD)
        obj.header.frame_id = 'chessboard'
        obj.pose.orientation.w = 1.0
        obj.primitives.append(box)
        obj.primitive_poses.append(pose)

        scene = PlanningScene(is_diff=True)
        scene.world.collision_objects.append(obj)
        future = self.scene_cli.call_async(ApplyPlanningScene.Request(scene=scene))
        future.add_done_callback(lambda f: self.get_logger().info(
            'chessboard added to MoveIt planning scene' if f.result() and f.result().success
            else 'failed to add chessboard to planning scene'))


def main():
    rclpy.init()
    node = ChessboardScene()
    try:
        rclpy.spin(node)  # keep the latched marker + static TF alive
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()

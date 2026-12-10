#!/usr/bin/env python3
"""Move the Hand-E above a chessboard square:  type `e4`, the arm goes there.

    ros2 run ur_simulation_gz move_to_square.py          # interactive prompt
    ros2 run ur_simulation_gz move_to_square.py e4 a1    # visit squares, then exit

Square layout (from the GLB: 0.32 m playing area, 8 x 0.04 m squares, dark a1),
in the `chessboard` TF frame published by chessboard_scene.py:
    files a..h run along +x, ranks 1..8 along +y, a1 is the (-x, -y) corner,
    so white sits on the board's -y edge. With the default (measured) pose,
    board_x:=-0.838 board_yaw:=-3.1205, the board is in front of the home pose
    (-x of base_link), the a-file is nearest the robot and rank 1 is on the
    robot's +y side.

The goal is a pose for robotiq_hande_end (fingertip centre) pointing straight
down, `hover_height` above the board surface, sent to MoveIt's move_group
action (Pilz PTP, falling back to OMPL if PTP can't plan it).
"""
import re
import sys
import threading

import rclpy
from rclpy.action import ActionClient
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.time import Time
from geometry_msgs.msg import Point, PoseStamped, Quaternion
from moveit_msgs.action import MoveGroup
from moveit_msgs.msg import (BoundingVolume, Constraints, MotionPlanRequest,
                             MoveItErrorCodes, OrientationConstraint,
                             PositionConstraint)
from shape_msgs.msg import SolidPrimitive
from tf2_ros import Buffer, TransformListener

SQUARE = 0.04         # m, square edge
BOARD_TOP = 0.025     # m, playing surface above the chessboard frame origin (board is 2.5 cm thick)
SQUARE_RE = re.compile(r'^([a-h])([1-8])$')

ERROR_NAMES = {v: k for k, v in vars(MoveItErrorCodes).items()
               if k.isupper() and isinstance(v, int)}


def square_to_board_xy(square):
    """'e4' -> (x, y) of the square centre in the chessboard frame."""
    m = SQUARE_RE.match(square)
    if not m:
        raise ValueError(f'"{square}" is not a square (a1..h8)')
    file_idx = ord(m.group(1)) - ord('a')
    rank_idx = int(m.group(2)) - 1
    return (file_idx - 3.5) * SQUARE, (rank_idx - 3.5) * SQUARE


def quat_mul(a, b):
    return Quaternion(
        w=a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
        x=a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
        y=a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
        z=a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w)


def rotate(q, x, y, z):
    """Rotate vector (x, y, z) by quaternion q."""
    v = quat_mul(quat_mul(q, Quaternion(x=x, y=y, z=z, w=0.0)),
                 Quaternion(x=-q.x, y=-q.y, z=-q.z, w=q.w))
    return v.x, v.y, v.z


class MoveToSquare(Node):
    def __init__(self):
        super().__init__('move_to_square')
        p = self.declare_parameter
        self.hover = p('hover_height', 0.10).value          # m above the board surface
        self.group = p('group', 'ur_manipulator').value
        self.ee_link = p('ee_link', 'robotiq_hande_end').value
        self.frame = p('planning_frame', 'world').value
        self.board_frame = p('board_frame', 'chessboard').value
        self.vel = p('velocity_scaling', 0.3).value
        self.acc = p('acceleration_scaling', 0.3).value

        self.tf = Buffer()
        self.tf_listener = TransformListener(self.tf, self)
        self.move = ActionClient(self, MoveGroup, 'move_action')

    # -- goal construction ------------------------------------------------
    def target_pose(self, square):
        bx, by = square_to_board_xy(square)
        t = self.tf.lookup_transform(self.frame, self.board_frame, Time(),
                                     timeout=rclpy.duration.Duration(seconds=5.0))
        q_board = t.transform.rotation
        dx, dy, dz = rotate(q_board, bx, by, BOARD_TOP + self.hover)

        pose = PoseStamped()
        pose.header.frame_id = self.frame
        pose.pose.position = Point(x=t.transform.translation.x + dx,
                                   y=t.transform.translation.y + dy,
                                   z=t.transform.translation.z + dz)
        # tool z pointing down (180 deg about x), fingers aligned with the board files
        pose.pose.orientation = quat_mul(q_board, Quaternion(x=1.0, y=0.0, z=0.0, w=0.0))
        return pose

    def goal(self, pose, pipeline, planner):
        pc = PositionConstraint(link_name=self.ee_link, weight=1.0)
        pc.header = pose.header
        pc.constraint_region = BoundingVolume(
            primitives=[SolidPrimitive(type=SolidPrimitive.SPHERE, dimensions=[0.001])],
            primitive_poses=[pose.pose])

        oc = OrientationConstraint(link_name=self.ee_link, weight=1.0,
                                   orientation=pose.pose.orientation,
                                   absolute_x_axis_tolerance=0.01,
                                   absolute_y_axis_tolerance=0.01,
                                   absolute_z_axis_tolerance=0.01)
        oc.header = pose.header

        req = MotionPlanRequest(group_name=self.group,
                                pipeline_id=pipeline, planner_id=planner,
                                num_planning_attempts=5, allowed_planning_time=5.0,
                                max_velocity_scaling_factor=self.vel,
                                max_acceleration_scaling_factor=self.acc,
                                goal_constraints=[Constraints(position_constraints=[pc],
                                                              orientation_constraints=[oc])])
        req.start_state.is_diff = True
        goal = MoveGroup.Goal(request=req)
        goal.planning_options.plan_only = False
        goal.planning_options.planning_scene_diff.is_diff = True
        goal.planning_options.planning_scene_diff.robot_state.is_diff = True
        return goal

    # -- execution (called from the input thread; executor spins elsewhere) --
    def _send(self, goal):
        done = threading.Event()
        result = {}

        def on_result(fut):
            result['code'] = fut.result().result.error_code.val
            done.set()

        def on_goal(fut):
            handle = fut.result()
            if not handle.accepted:
                result['code'] = None
                done.set()
                return
            handle.get_result_async().add_done_callback(on_result)

        self.move.send_goal_async(goal).add_done_callback(on_goal)
        done.wait()
        return result['code']

    def go(self, square):
        square = square.strip().lower()
        try:
            pose = self.target_pose(square)
        except Exception as e:  # bad square or no TF
            self.get_logger().error(str(e))
            return False
        p = pose.pose.position
        self.get_logger().info(f'{square}: moving to x={p.x:.3f} y={p.y:.3f} z={p.z:.3f}')

        for pipeline, planner in (('pilz_industrial_motion_planner', 'PTP'), ('ompl', '')):
            code = self._send(self.goal(pose, pipeline, planner))
            if code == MoveItErrorCodes.SUCCESS:
                self.get_logger().info(f'{square}: reached')
                return True
            self.get_logger().warn(f'{square}: {pipeline} failed '
                                   f'({ERROR_NAMES.get(code, "goal rejected")})')
        return False


def main():
    rclpy.init(args=sys.argv)
    node = MoveToSquare()
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    threading.Thread(target=executor.spin, daemon=True).start()

    try:
        node.get_logger().info('wait for move groupppppp :)')
        node.move.wait_for_server()
        squares = rclpy.utilities.remove_ros_args(sys.argv)[1:]
        if squares:
            ok = all([node.go(s) for s in squares])
            sys.exit(0 if ok else 1)
        while True:
            line = input('square (a1..h8, q to quit)> ').strip()
            if line.lower() in ('q', 'quit', 'exit'):
                break
            if line:
                node.go(line)
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        executor.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()

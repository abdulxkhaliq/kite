#!/usr/bin/env python3
"""Robotiq Hand-E on the real UR, through the Robotiq URCap's socket (robot port 63352).

Gives the real gripper the same ROS interface as the Gazebo sim, so chess_player.py and
MoveIt work unchanged:
  - action  /gripper_controller/gripper_cmd  (control_msgs/GripperCommand)
        command.position   per-finger opening in m, 0 = closed .. 0.025 = fully open
        command.max_effort N, 20..130 (Hand-E force range), 0 = keep the current force
  - topic   /joint_states  robotiq_hande_left/right_finger_joint (the same per-finger opening)
  - service ~/activate     (std_srvs/Trigger) activate the gripper

Activation makes the Hand-E close and open fully once to calibrate, so it is NOT done
automatically unless auto_activate:=true. Activate it here, or from the pendant's Robotiq
toolbar, before the first goal; goals are rejected while it is not active.

Requires: Robotiq Grippers URCap installed on the robot (it serves port 63352) and the
Hand-E on the wrist connector. Nothing in the URCap program has to be running.

    ros2 run ur_simulation_gz hande_urcap_bridge.py --ros-args -p robot_ip:=10.18.1.106
    ros2 service call /hande_urcap_bridge/activate std_srvs/srv/Trigger
"""
import socket
import threading
import time

import rclpy
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from control_msgs.action import GripperCommand
from sensor_msgs.msg import JointState
from std_srvs.srv import Trigger

STROKE = 0.025          # m per finger (50 mm total), same as urdf/kite_hande.xacro
MIN_FORCE, MAX_FORCE = 20.0, 130.0   # N, Hand-E grip force range (FOR 0..255)
# gOBJ: 0 moving, 1 stopped by object while opening, 2 stopped by object while closing,
#       3 arrived at the requested position
OBJ_MOVING, OBJ_AT_POSITION = 0, 3


class URCapGripper:
    """Minimal client for the Robotiq URCap ASCII protocol (GET <VAR> / SET <VAR> <val> ...)."""

    def __init__(self, host, port, timeout=2.0):
        self.host, self.port, self.timeout = host, port, timeout
        self.lock = threading.Lock()
        self.sock = None

    def _connect(self):
        self.sock = socket.create_connection((self.host, self.port), timeout=self.timeout)

    def _txrx(self, line):
        with self.lock:
            for attempt in (0, 1):            # reconnect once if the URCap dropped us
                try:
                    if self.sock is None:
                        self._connect()
                    self.sock.sendall((line + '\n').encode())
                    reply = self.sock.recv(1024).decode().strip()
                    if not reply:
                        raise ConnectionError('empty reply')
                    return reply
                except OSError:
                    if self.sock is not None:
                        self.sock.close()
                    self.sock = None
                    if attempt:
                        raise

    def get(self, var):
        reply = self._txrx(f'GET {var}')     # e.g. 'POS 128'
        name, _, value = reply.partition(' ')
        if name != var:
            raise RuntimeError(f'unexpected reply to GET {var}: {reply!r}')
        return int(value)

    def set(self, **values):
        # order matters: GTO last so position/speed/force are latched before the move starts
        reply = self._txrx('SET ' + ' '.join(f'{k} {v}' for k, v in values.items()))
        if reply != 'ack':
            raise RuntimeError(f'URCap refused SET {values}: {reply!r}')

    def close(self):
        with self.lock:
            if self.sock is not None:
                self.sock.close()
                self.sock = None


class HandeBridge(Node):
    def __init__(self):
        super().__init__('hande_urcap_bridge')
        p = lambda name, default: self.declare_parameter(name, default).value
        self.robot_ip = p('robot_ip', '10.18.1.106')
        port = p('port', 63352)
        self.prefix = p('tf_prefix', '')
        self.speed = int(p('speed', 128))                 # 0..255
        self.default_force = float(p('default_effort', 50.0))
        # POS counts at fully open / fully closed. 0..255 nominal; adjust after measuring
        # (GET POS with the fingers fully open and closed on nothing).
        self.pos_open = int(p('pos_open', 0))
        self.pos_closed = int(p('pos_closed', 255))
        self.goal_timeout = float(p('goal_timeout', 5.0))
        auto_activate = p('auto_activate', False)
        rate = float(p('publish_rate', 20.0))

        self.grip = URCapGripper(self.robot_ip, port)
        self.joints = [f'{self.prefix}robotiq_hande_left_finger_joint',
                       f'{self.prefix}robotiq_hande_right_finger_joint']
        self.js_pub = self.create_publisher(JointState, 'joint_states', 10)
        cb = ReentrantCallbackGroup()
        self.create_timer(1.0 / rate, self._publish_state, callback_group=cb)
        self.create_service(Trigger, '~/activate', self._on_activate, callback_group=cb)
        self.action = ActionServer(self, GripperCommand, '/gripper_controller/gripper_cmd',
                                   execute_callback=self._execute,
                                   goal_callback=self._on_goal,
                                   cancel_callback=lambda _: CancelResponse.ACCEPT,
                                   callback_group=cb)
        self._last_error = 0.0

        try:
            active = self._is_active()
        except OSError as e:
            raise SystemExit(f'cannot reach the Robotiq URCap at {self.robot_ip}:{port} ({e}). '
                             'Is the Robotiq Grippers URCap installed and the robot on?')
        if active:
            self.get_logger().info('Hand-E is active')
        elif auto_activate:
            ok, msg = self.activate()
            (self.get_logger().info if ok else self.get_logger().error)(msg)
        else:
            self.get_logger().warn(
                'Hand-E is NOT active: goals will be rejected. Activate it (fingers close and '
                'open once) with\n  ros2 service call /hande_urcap_bridge/activate '
                'std_srvs/srv/Trigger\nor from the Robotiq toolbar on the pendant.')

    # -- conversions ----------------------------------------------------------------
    def _to_opening(self, counts):
        span = self.pos_closed - self.pos_open
        frac = (counts - self.pos_open) / span if span else 0.0
        return min(max(STROKE * (1.0 - frac), 0.0), STROKE)

    def _to_counts(self, opening):
        frac = 1.0 - min(max(opening, 0.0), STROKE) / STROKE
        return int(round(self.pos_open + frac * (self.pos_closed - self.pos_open)))

    @staticmethod
    def _to_force_counts(newtons):
        frac = (min(max(newtons, MIN_FORCE), MAX_FORCE) - MIN_FORCE) / (MAX_FORCE - MIN_FORCE)
        return int(round(255 * frac))

    # -- state ----------------------------------------------------------------------
    def _is_active(self):
        return self.grip.get('ACT') == 1 and self.grip.get('STA') == 3

    def activate(self):
        try:
            if self._is_active():
                return True, 'Hand-E already active'
            self.grip.set(ACT=1, GTO=1)
            deadline = time.monotonic() + 15.0
            while time.monotonic() < deadline:
                if self.grip.get('STA') == 3:
                    return True, 'Hand-E activated'
                time.sleep(0.1)
            return False, f'activation timed out (STA {self.grip.get("STA")}, FLT {self.grip.get("FLT")})'
        except (OSError, RuntimeError) as e:
            return False, f'activation failed: {e}'

    def _on_activate(self, _req, res):
        res.success, res.message = self.activate()
        return res

    def _publish_state(self):
        try:
            opening = self._to_opening(self.grip.get('POS'))
        except (OSError, RuntimeError) as e:
            now = time.monotonic()
            if now - self._last_error > 5.0:        # don't flood the log
                self.get_logger().error(f'cannot read the gripper: {e}')
                self._last_error = now
            return
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = self.joints
        msg.position = [opening, opening]
        self.js_pub.publish(msg)

    # -- action ---------------------------------------------------------------------
    def _on_goal(self, goal):
        try:
            if not self._is_active():
                self.get_logger().error('goal rejected: Hand-E not active (call ~/activate)')
                return GoalResponse.REJECT
            if self.grip.get('FLT') not in (0,):
                self.get_logger().error(f'goal rejected: gripper fault FLT {self.grip.get("FLT")}')
                return GoalResponse.REJECT
        except (OSError, RuntimeError) as e:
            self.get_logger().error(f'goal rejected: {e}')
            return GoalResponse.REJECT
        return GoalResponse.ACCEPT

    def _execute(self, handle):
        cmd = handle.request.command
        force = cmd.max_effort if cmd.max_effort > 0 else self.default_force
        target = self._to_counts(cmd.position)
        result = GripperCommand.Result()
        try:
            self.grip.set(POS=target, SPE=self.speed, FOR=self._to_force_counts(force), GTO=1)
            time.sleep(0.05)                     # let gOBJ leave the previous 'arrived' state
            deadline = time.monotonic() + self.goal_timeout
            obj = OBJ_MOVING
            while time.monotonic() < deadline:
                if handle.is_cancel_requested:
                    self.grip.set(POS=self.grip.get('POS'), GTO=1)   # stop where it is
                    handle.canceled()
                    return result
                obj = self.grip.get('OBJ')
                if obj != OBJ_MOVING and self.grip.get('PRE') == target:
                    break
                time.sleep(0.02)
            result.position = self._to_opening(self.grip.get('POS'))
        except (OSError, RuntimeError) as e:
            self.get_logger().error(f'gripper command failed: {e}')
            handle.abort()
            return result
        result.effort = force
        result.stalled = obj in (1, 2)           # stopped on an object (a grasped piece)
        result.reached_goal = obj == OBJ_AT_POSITION
        if obj == OBJ_MOVING:
            self.get_logger().error(f'gripper did not finish within {self.goal_timeout:.1f} s')
            handle.abort()
        else:
            handle.succeed()
        return result


def main():
    rclpy.init()
    node = HandeBridge()
    ex = MultiThreadedExecutor()
    ex.add_node(node)
    try:
        ex.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.grip.close()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()

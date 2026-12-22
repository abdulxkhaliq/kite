"""KITE on the REAL UR12e: UR driver (with the Hand-E in the robot model) + Hand-E bridge +
MoveIt + RViz + the measured chessboard. The real-robot counterpart of kite_sim.launch.py;
chess_player.py / move_to_square.py run against either one unchanged (minus use_sim_time).

    ros2 launch ur_simulation_gz kite_real.launch.py board_x:=-0.838 board_y:=0.021 board_z:=0.013 board_yaw:=-3.1205

Before launching:
  - stop any other UR driver (ur_control.launch.py) and any sim on this ROS domain:
    this launch starts the driver itself and refuses to start next to either
  - pendant: robot on, brakes released, External Control program ready to play
  - the board pose (board_x/y/z/yaw, robot base frame) must be MEASURED on the real setup.
    Without it no board is added: MoveIt won't avoid it and the chess scripts can't run.
"""
import math
import os
import sys

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, IncludeLaunchDescription, LogInfo,
                            OpaqueFunction, RegisterEventHandler)
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from moveit_configs_utils import MoveItConfigsBuilder

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kite_launch_common import running_conflicts, sim_channel  # noqa: E402

UR_TYPE = 'ur12e'
ROBOT_IP = '10.18.1.106'
CALIBRATION = '/opt/ur12e/ur12e_calibration.yaml'   # this robot's factory kinematics
BOARD_ARGS = ('board_x', 'board_y', 'board_z', 'board_yaw')
UR12E_REACH = 1.33        # m
BOARD_MIN_DIST = 0.3      # m, board centre from the base axis


def _refuse_if_conflicting():
    """Two drivers fight over the robot; a sim on the same domain would receive (and send)
    this robot's controller / trajectory traffic."""
    sims, drivers = running_conflicts(match_partition=False)
    domain = sim_channel(os.environ)[0]
    if drivers:
        raise RuntimeError(
            f'a UR driver is already running on ROS domain {domain}:\n  ' + '\n  '.join(drivers) +
            '\nkite_real.launch.py starts its own driver (with the Hand-E in the robot model). '
            'Stop the other one (Ctrl-C in its terminal), then launch again.')
    if sims:
        raise RuntimeError(
            f'a Gazebo / MoveIt sim is running on the same ROS domain ({domain}):\n  '
            + '\n  '.join(sims) +
            '\nStop it, or keep it on its own domain:\n'
            '  ROS_DOMAIN_ID=57 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST '
            'ros2 launch ur_simulation_gz kite_sim.launch.py')


def _board(context):
    """Chessboard TF + marker + collision box, only from an explicitly given (measured) pose."""
    vals = {k: LaunchConfiguration(k).perform(context).strip() for k in BOARD_ARGS}
    if not vals['board_x'] or not vals['board_y']:
        return [LogInfo(msg='WARNING: no board_x/board_y given -> no chessboard in the planning '
                            'scene. MoveIt will NOT avoid the board, and chess_player / '
                            'move_to_square need the chessboard frame. Measure the board centre '
                            'in the robot base frame and pass board_x:=... board_y:=... '
                            '(board_z, board_yaw optional).')]
    try:
        pose = {k[6:]: float(v or 0.0) for k, v in vals.items()}
    except ValueError as e:
        raise RuntimeError(f'bad board pose {vals}: {e}') from None
    # the whole board (0.32 m playing area -> corners ~0.23 m from its centre) must be in
    # reach, and not on top of the robot base
    dist = math.hypot(pose['x'], pose['y'])
    if not (BOARD_MIN_DIST <= dist <= UR12E_REACH - 0.25) or abs(pose['z']) > 0.5:
        raise RuntimeError(
            f'board pose x={pose["x"]} y={pose["y"]} z={pose["z"]} is {dist:.2f} m from the robot '
            f'base; it must be {BOARD_MIN_DIST}..{UR12E_REACH - 0.25:.2f} m away (UR12e reach '
            f'{UR12E_REACH} m, minus the board) with |z| <= 0.5. board_x/y/z are METRES in the '
            'robot base frame (x/y as on the pendant\'s Base feature, mm / 1000).')
    return [Node(package='ur_simulation_gz', executable='chessboard_scene.py', output='screen',
                 parameters=[pose])]


def generate_launch_description():
    _refuse_if_conflicting()
    share = get_package_share_directory('ur_simulation_gz')
    moveit_share = get_package_share_directory('ur_moveit_config')
    driver_launch = os.path.join(get_package_share_directory('ur_robot_driver'),
                                 'launch', 'ur_control.launch.py')
    robot_ip = LaunchConfiguration('robot_ip')

    # Same MoveIt setup as the sim (kite.srdf.xacro: arm + Hand-E gripper group, KITE home),
    # except the arm executes on the driver's scaled_joint_trajectory_controller.
    moveit_config = (
        MoveItConfigsBuilder(robot_name='ur', package_name='ur_moveit_config')
        .robot_description_semantic(os.path.join(share, 'srdf', 'kite.srdf.xacro'),
                                    # = URDF robot name: the driver's ur_rsp.launch.py
                                    # passes name:=<ur_type> to the xacro
                                    {'name': UR_TYPE})
        .joint_limits(file_path=os.path.join(share, 'config', 'kite_joint_limits.yaml'))
        .trajectory_execution(file_path=os.path.join(share, 'config',
                                                     'kite_real_moveit_controllers.yaml'))
        .to_moveit_configs()
    )
    warehouse = {'warehouse_plugin': 'warehouse_ros_sqlite::DatabaseConnection',
                 'warehouse_host': os.path.expanduser('~/.ros/warehouse_ros.sqlite')}
    move_group = Node(package='moveit_ros_move_group', executable='move_group',
                      output='screen',
                      parameters=[moveit_config.to_dict(), warehouse,
                                  {'publish_robot_description_semantic': True}])
    rviz = Node(package='rviz2', executable='rviz2', name='rviz2_moveit', output='log',
                condition=IfCondition(LaunchConfiguration('launch_rviz')),
                arguments=['-d', os.path.join(moveit_share, 'config', 'moveit.rviz')],
                parameters=[moveit_config.robot_description_semantic,
                            moveit_config.robot_description_kinematics,
                            moveit_config.planning_pipelines,
                            moveit_config.joint_limits, warehouse])
    # move_group reads the URDF from /robot_description (published by the driver's
    # robot_state_publisher), so start it once that's up
    wait_description = Node(package='ur_robot_driver',
                            executable='wait_for_robot_description', output='screen')

    return LaunchDescription([
        DeclareLaunchArgument('robot_ip', default_value=ROBOT_IP),
        DeclareLaunchArgument('kinematics_params_file', default_value=CALIBRATION,
                              description="the robot's calibration (ur_calibration output)"),
        DeclareLaunchArgument('gripper', default_value='true',
                              description='start the Hand-E bridge (Robotiq URCap, port 63352)'),
        DeclareLaunchArgument('gripper_auto_activate', default_value='false',
                              description='activate the Hand-E at start (it closes and opens once)'),
        DeclareLaunchArgument('use_mock_hardware', default_value='false',
                              description='fake arm (ur_robot_driver mock hardware), for testing'),
        DeclareLaunchArgument('launch_rviz', default_value='true'),
        *[DeclareLaunchArgument(k, default_value='',
                                description=f'MEASURED chessboard {k[6:]} in the robot base '
                                            'frame (m / rad); no board_x/board_y = no board')
          for k in BOARD_ARGS],
        # first, before any process starts: a bad board pose aborts the launch here instead of
        # after the driver is up (which left its dashboard_client etc. running as orphans)
        OpaqueFunction(function=_board),

        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(driver_launch),
            launch_arguments={
                'ur_type': UR_TYPE,
                'robot_ip': robot_ip,
                'kinematics_params_file': LaunchConfiguration('kinematics_params_file'),
                # driver's ur.urdf.xacro + the Hand-E, so TF / MoveIt know the gripper
                'description_file': os.path.join(share, 'urdf', 'kite_real.urdf.xacro'),
                'initial_joint_controller': 'scaled_joint_trajectory_controller',
                'use_mock_hardware': LaunchConfiguration('use_mock_hardware'),
                'launch_rviz': 'false',          # the MoveIt RViz below replaces it
            }.items()),
        Node(package='hande_urcap_bridge', executable='hande_urcap_bridge.py', output='screen',
             condition=IfCondition(LaunchConfiguration('gripper')),
             parameters=[{'robot_ip': robot_ip,
                          'auto_activate': ParameterValue(LaunchConfiguration('gripper_auto_activate'),
                                                          value_type=bool)}]),
        wait_description,
        RegisterEventHandler(OnProcessExit(target_action=wait_description,
                                           on_exit=[move_group, rviz])),
        LogInfo(msg='REAL ROBOT: turn the pendant speed slider down and keep the e-stop in '
                    'reach. Press play on the External Control program before executing.'),
    ])

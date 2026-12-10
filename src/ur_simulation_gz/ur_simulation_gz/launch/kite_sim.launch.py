import os
import sys
from ament_index_python.packages import PackageNotFoundError, get_package_share_directory
from launch import LaunchDescription
from launch.conditions import IfCondition, UnlessCondition
from launch.actions import (AppendEnvironmentVariable, DeclareLaunchArgument,
                            IncludeLaunchDescription, LogInfo, RegisterEventHandler)
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from moveit_configs_utils import MoveItConfigsBuilder

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kite_launch_common import running_conflicts, sim_channel  # noqa: E402

UR_TYPE = 'ur12e'

# Board center relative to the robot base (base_link sits at the world origin).
# Defaults = the board MEASURED on the real UR12e (same values as for kite_real.launch.py), so
# the sim board sits where the real one does: in front of the home pose, along -x of base_link.
# Override at launch, e.g. board_x:=-0.80 board_yaw:=3.1416
BOARD_POSE = {'board_x': '-0.838', 'board_y': '0.021', 'board_z': '0.013', 'board_yaw': '-3.1205'}

# NOTE: lab-mode shells (turtlebot4_discovery) route DDS discovery through the lab server
# and the sim's nodes then never find each other. Run `ros-home` before launching.


def _refuse_if_conflicting():
    """Fail early instead of starting a sim that would talk to something else's robot.
    - a second sim shares gz-transport and /controller_manager with the first one: the
      robot gets spawned into the old world and the spawners fight.
    - a real UR driver on the same ROS domain is worse: the sim's spawners load/activate
      controllers on the REAL robot, MoveIt picks up the real /robot_description (no
      gripper) and sends trajectories to the real controller manager."""
    sims, drivers = running_conflicts()
    domain = sim_channel(os.environ)[0]
    if drivers:
        raise RuntimeError(
            f'a REAL robot driver is running on the same ROS domain ({domain}) as this sim:\n  '
            + '\n  '.join(drivers) +
            '\nThe sim would send controller/trajectory commands to the real robot. Either stop '
            'the driver, or run the sim on its own domain, e.g.\n'
            '  ROS_DOMAIN_ID=57 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST '
            'ros2 launch ur_simulation_gz kite_sim.launch.py\n'
            '(use the same ROS_DOMAIN_ID in every shell that talks to the sim: chess_player, '
            'move_to_square, ros2 topic ...)')
    if sims:
        raise RuntimeError(
            'another Gazebo / MoveIt sim is already running (maybe a gui:=false one with '
            'no windows, or a gz server left over after Ctrl-C):\n  ' + '\n  '.join(sims) +
            '\nStop it with Ctrl-C in its terminal (or kill those PIDs), then launch again.'
            '\n(To run two sims side by side, give this one its own channel, e.g.\n'
            '  ROS_DOMAIN_ID=57 GZ_PARTITION=sim2 ros2 launch ur_simulation_gz kite_sim.launch.py)')


def _require_gz_ros2_control():
    """Without the gz_ros2_control plugin Gazebo has no /controller_manager: the arm never
    moves and the spawners hang (or, worse, find some other controller manager on the
    network). Gazebo only logs this as one easy-to-miss line, so check up front."""
    try:
        get_package_share_directory('gz_ros2_control')
    except PackageNotFoundError:
        raise RuntimeError(
            'gz_ros2_control is not installed, so Gazebo cannot run the robot controllers.\n'
            'Install it:  sudo apt install ros-jazzy-gz-ros2-control') from None


def generate_launch_description():
    _require_gz_ros2_control()
    _refuse_if_conflicting()
    # models/ is installed into this package's share dir (see CMakeLists.txt)
    sim_share = get_package_share_directory('ur_simulation_gz')
    moveit_share = get_package_share_directory('ur_moveit_config')
    models_dir = os.path.join(sim_share, 'models')
    ur_launch = os.path.join(sim_share, 'launch', 'ur_sim_control.launch.py')
    bx, by, bz, byaw = (LaunchConfiguration(k) for k in BOARD_POSE)
    gui = LaunchConfiguration('gui')

    # Same MoveIt config as ur_moveit_config/launch/ur_moveit.launch.py, except:
    #  - SRDF adds the Robotiq Hand-E (gripper group, collision exceptions)
    #  - joint limits add the finger joints
    #  - controllers: the sim has joint_trajectory_controller (not the real robot's
    #    scaled_joint_trajectory_controller) plus gripper_controller
    sim_cfg = os.path.join(sim_share, 'config')
    moveit_config = (
        MoveItConfigsBuilder(robot_name='ur', package_name='ur_moveit_config')
        .robot_description_semantic(os.path.join(sim_share, 'srdf', 'kite.srdf.xacro'),
                                    {'name': 'ur'})  # must match the URDF robot name (ur_sim_control.launch.py)
        .joint_limits(file_path=os.path.join(sim_cfg, 'kite_joint_limits.yaml'))
        .trajectory_execution(file_path=os.path.join(sim_cfg, 'kite_moveit_controllers.yaml'))
        .to_moveit_configs()
    )
    sim_time = {'use_sim_time': True}
    warehouse = {'warehouse_plugin': 'warehouse_ros_sqlite::DatabaseConnection',
                 'warehouse_host': os.path.expanduser('~/.ros/warehouse_ros.sqlite')}

    move_group = Node(package='moveit_ros_move_group', executable='move_group',
                      output='screen',
                      parameters=[moveit_config.to_dict(), warehouse, sim_time,
                                  {'publish_robot_description_semantic': True}])
    rviz = Node(package='rviz2', executable='rviz2', name='rviz2_moveit', output='log',
                condition=IfCondition(gui),
                arguments=['-d', os.path.join(moveit_share, 'config', 'moveit.rviz')],
                parameters=[moveit_config.robot_description,
                            moveit_config.robot_description_semantic,
                            moveit_config.robot_description_kinematics,
                            moveit_config.planning_pipelines,
                            moveit_config.joint_limits,
                            warehouse, sim_time])
    # move_group reads the URDF from /robot_description, so start it once that's up
    wait_description = Node(package='ur_robot_driver',
                            executable='wait_for_robot_description', output='screen')

    return LaunchDescription([
        DeclareLaunchArgument('gui', default_value='true',
                              description='Start Gazebo GUI and RViz (false = headless)'),
        DeclareLaunchArgument('physics_engine',
                              default_value='gz-physics-bullet-featherstone-plugin',
                              description='gz physics plugin (needs mimic-joint support for the Hand-E)'),
        *[DeclareLaunchArgument(k, default_value=v,
                                description=f'chessboard {k[6:]} in world frame (m / rad)')
          for k, v in BOARD_POSE.items()],
        *([LogInfo(msg='WARNING: ROS_DISCOVERY_SERVER is set (lab mode) - the sim nodes will '
                       'not find each other. Ctrl-C, run `ros-home`, launch again.')]
          if os.environ.get('ROS_DISCOVERY_SERVER') else []),
        *([LogInfo(msg='WARNING: sim is on ROS domain 0 with subnet-wide discovery - any other '
                       'lab machine on domain 0 (e.g. a real robot driver) will see and talk to these '
                       'nodes. Safer: ROS_DOMAIN_ID=<unique> ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST')]
          if sim_channel(os.environ)[0] == '0'
          and os.environ.get('ROS_AUTOMATIC_DISCOVERY_RANGE', 'SUBNET') != 'LOCALHOST' else []),
        LogInfo(condition=UnlessCondition(gui),
                msg='gui:=false -> headless: no Gazebo or RViz windows will open'),
        # lets Gazebo resolve model://chessboard
        AppendEnvironmentVariable('GZ_SIM_RESOURCE_PATH', models_dir),
        # sim RViz off: the MoveIt RViz below has the motion planning panel
        IncludeLaunchDescription(PythonLaunchDescriptionSource(ur_launch),
                                 launch_arguments={'ur_type': UR_TYPE,
                                                   'launch_rviz': 'false',
                                                   'gazebo_gui': gui,
                                                   # DART (gz default) can't do mimic joints, so the
                                                   # Hand-E right finger would never move
                                                   'world_file': ['empty.sdf --physics-engine ',
                                                                  LaunchConfiguration('physics_engine')],
                                                   }.items()),
        wait_description,
        # Hand-E controller (ur_sim_control only spawns the arm controllers)
        Node(package='controller_manager', executable='spawner', output='screen',
             arguments=['gripper_controller', '-c', '/controller_manager']),
        RegisterEventHandler(OnProcessExit(target_action=wait_description,
                                           on_exit=[move_group, rviz])),
        # Gazebo board
        Node(package='ros_gz_sim', executable='create', output='screen',
             arguments=['-name', 'chessboard',
                        '-file', os.path.join(models_dir, 'chessboard', 'model.sdf'),
                        '-x', bx, '-y', by, '-z', bz, '-Y', byaw]),
        # same board in RViz (marker + TF frame) and MoveIt (collision box)
        Node(package='ur_simulation_gz', executable='chessboard_scene.py', output='screen',
             parameters=[{'x': ParameterValue(bx, value_type=float),
                          'y': ParameterValue(by, value_type=float),
                          'z': ParameterValue(bz, value_type=float),
                          'yaw': ParameterValue(byaw, value_type=float),
                          **sim_time}]),
    ])

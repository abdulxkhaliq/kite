import os
from ament_index_python.packages import get_package_share_directory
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

UR_TYPE = 'ur12e'

# Board center relative to the robot base (base_link sits at the world origin).
# Change these defaults, or override at launch: board_x:=0.5 board_y:=0.1
BOARD_POSE = {'board_x': '0.6', 'board_y': '0.0', 'board_z': '0.0', 'board_yaw': '0.0'}

# NOTE: lab-mode shells (turtlebot4_discovery) route DDS discovery through the lab server
# and the sim's nodes then never find each other. Run `ros-home` before launching.


def _sim_channel(environ):
    """(ROS domain, gz partition): sims only interfere when both match."""
    return environ.get('ROS_DOMAIN_ID', '0') or '0', environ.get('GZ_PARTITION', '')


def _running_sim_processes():
    """PIDs + command lines of running Gazebo servers/GUIs and move_group nodes on the same
    ROS domain + gz partition as this launch. Looks at the actual program (argv), not the
    whole command line, so shells or editors that merely mention 'gz sim' don't count."""
    mine = _sim_channel(os.environ)
    found = []
    for pid in filter(str.isdigit, os.listdir('/proc')):
        try:
            with open(f'/proc/{pid}/cmdline', 'rb') as f:
                argv = [a.decode(errors='replace') for a in f.read().split(b'\0') if a]
        except OSError:
            continue
        if not argv:
            continue
        prog = [os.path.basename(a) for a in argv[:3]]
        is_gz_sim = (('gz' in prog[:2] and 'sim' in argv[1:3])   # gz sim ... / ruby .../gz sim ...
                     or argv[0].startswith('gz sim'))           # server renames itself 'gz sim -s ...'
        is_move_group = prog[0] == 'move_group'
        if not (is_gz_sim or is_move_group):
            continue
        try:
            with open(f'/proc/{pid}/environ', 'rb') as f:
                env = dict(kv.decode(errors='replace').split('=', 1)
                           for kv in f.read().split(b'\0') if b'=' in kv)
        except OSError:
            env = {}                       # can't tell -> assume it collides
        if not env or _sim_channel(env) == mine:
            found.append(f'{pid}  {" ".join(argv)[:120]}')
    return found


def _refuse_if_sim_running():
    """A second sim shares gz-transport and /controller_manager with the first one:
    the robot gets spawned into the old world and the spawners fight. Fail early instead."""
    running = _running_sim_processes()
    if running:
        raise RuntimeError(
            'another Gazebo / MoveIt sim is already running (maybe a gui:=false one with '
            'no windows, or a gz server left over after Ctrl-C):\n  ' + '\n  '.join(running) +
            '\nStop it with Ctrl-C in its terminal (or kill those PIDs), then launch again.'
            '\n(To run two sims side by side, give this one its own channel, e.g.\n'
            '  ROS_DOMAIN_ID=57 GZ_PARTITION=sim2 ros2 launch ur_simulation_gz kite_sim.launch.py)')


def generate_launch_description():
    _refuse_if_sim_running()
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

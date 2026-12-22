# KITE

A UR12e with a Robotiq Hand-E that plays chess against Stockfish: you make a move, the
robot plays it on the board, then plays Stockfish's reply. It runs in Gazebo or on the
real robot, and you can enter moves in the terminal, in a web GUI, or by voice.

Built with ROS 2 Jazzy, MoveIt 2 (Pilz + OMPL), Gazebo, python-chess and Whisper.

## What's in here

Everything lives in `src/ur_simulation_gz/ur_simulation_gz`, which is a fork of Universal
Robots' [ur_simulation_gz](https://github.com/UniversalRobots/Universal_Robots_ROS2_GZ_Simulation)
package. The KITE parts are:

| Path | What it does |
|---|---|
| `scripts/chess_player.py` | Game loop: Stockfish, plus the pick and place for every move (captures, castling, en passant, promotion) |
| `scripts/chess_gui.py` | Web GUI at http://localhost:8080 |
| `scripts/chess_voice.py` | Spoken moves through Whisper ("knight to f3", "e2 e4", "castle kingside") |
| `scripts/move_to_square.py` | Moves the gripper above a square, for testing |
| `scripts/chessboard_scene.py` | Adds the board to TF, RViz and the MoveIt planning scene |
| [hande_urcap_bridge](https://github.com/abdulxkhaliq/hande_urcap_bridge) (separate repo, pulled in by `kite.repos`) | Real Hand-E through the Robotiq URCap, with the same ROS interface as the sim |
| `launch/kite_sim.launch.py`, `launch/kite_real.launch.py` | Sim and real-robot launch files |
| `urdf/kite_*`, `srdf/`, `config/kite_*`, `models/chessboard` | Arm + Hand-E description, MoveIt config, board model |

## Setup

```bash
mkdir -p ~/kite_ws/src && cd ~/kite_ws
git clone https://github.com/abdulxkhaliq/kite src/kite
vcs import src < src/kite/kite.repos        # Hand-E description, gz_ros2_control
rosdep install --from-paths src -iy
pip install --user --break-system-packages chess openai-whisper   # whisper: voice only
sudo apt install stockfish
colcon build --symlink-install && source install/setup.bash
```

## Run

```bash
# simulation
ros2 launch ur_simulation_gz kite_sim.launch.py

# real robot: measured board pose in the robot base frame (m / rad)
ros2 launch ur_simulation_gz kite_real.launch.py board_x:=-0.838 board_y:=0.021 board_z:=0.013 board_yaw:=-3.1205

# play in the terminal (sim: add -p use_sim_time:=true; real: start slow)
ros2 run ur_simulation_gz chess_player.py --ros-args -p velocity_scaling:=0.1 -p acceleration_scaling:=0.1

# or play from the GUI and/or by voice
ros2 run ur_simulation_gz chess_player.py --ros-args -p input:=gui
ros2 run ur_simulation_gz chess_gui.py
ros2 run ur_simulation_gz chess_voice.py --ros-args -p listen:=auto
```

On the real robot, turn the pendant speed slider down and keep the e-stop in reach. Each
script's docstring lists all of its parameters.


ros2 launch ur_simulation_gz kite_real.launch.py board_x:=-0.838 board_y:=0.021 board_z:=0.013 board_yaw:=-3.1205
#real launch parameters for now fixed board

ros2 run ur_simulation_gz chess_player.py --ros-args -p use_sim_time:=true -p input:=gui -p engine_path:=$HOME/.local/bin/stockfish
#gui mode with sim on

ros2 run ur_simulation_gz chess_gui.py









ros2 run ur_simulation_gz chess_player.py --ros-args -p input:=gui


ros2 run ur_simulation_gz chess_gui.py


ros2 run ur_simulation_gz chess_voice.py --ros-args -p listen:=auto

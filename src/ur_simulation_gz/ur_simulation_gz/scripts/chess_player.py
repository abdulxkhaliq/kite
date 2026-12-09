#!/usr/bin/env python3
"""Play chess against Stockfish with the UR12e + Hand-E moving every piece.

    ros2 run ur_simulation_gz chess_player.py --ros-args -p use_sim_time:=true
    ros2 run ur_simulation_gz chess_player.py --ros-args -p use_sim_time:=true -p human_color:=black
    # real robot (kite_real.launch.py): no sim time, start slow
    ros2 run ur_simulation_gz chess_player.py --ros-args -p velocity_scaling:=0.1 -p acceleration_scaling:=0.1

Loop: home pose -> wait for your move (UCI, e.g. e2e4, e7e8q) -> the robot plays it ->
home -> Stockfish's reply, played by the robot -> home -> wait for your next move ...
If you play black, Stockfish (white) moves first.

Every piece move is one pick and place, using the heights in config/piece_heights.csv:
    open -> above source (carry height) -> down to hover (piece top + hover_clearance)
    -> down to grasp (piece height + grasp_offset) -> close -> up to carry height
    -> across -> down to the same grasp height on the target -> open -> up
There are no pieces in the sim, so the gripper just opens and closes on air.

grasp_offset is the same for every piece (the "x height"). It is measured from the top of
the piece to the fingertip centre (robotiq_hande_end), so it is negative: -0.020 grips
20 mm below the top. It is checked at start-up so every piece in the CSV can be grabbed,
and the open gripper is checked against the widest piece base.

Special moves (python-chess tells us which kind a move is):
    capture     captured piece -> graveyard, then the move
    en passant  the passed pawn (beside the target square) -> graveyard, then the move
    castling    king, then rook
    promotion   (captured piece -> graveyard), pawn -> graveyard, then the new piece is
                taken from the reserve spot beside the board (you put it there when asked)

Commands at the prompt: a UCI move, `board`, `fen`, `q`.

GUI mode (-p input:=gui): no prompt; moves come from chess_gui.py over ROS 2 topics:
    /kite_chess/request  std_msgs/String, JSON  {"type": "new", "color": "white"},
                         {"type": "move", "uci": "e2e4"}, {"type": "continue"}, {"type": "retry"}
    /kite_chess/state    std_msgs/String, JSON  board FEN, whose turn, status, robot step, moves
                         (transient local, re-sent every second)
"""
import csv
import json
import math
import os
import queue
import sys
import threading
import time
from dataclasses import dataclass

import chess
import chess.engine
import rclpy
import yaml
from ament_index_python.packages import get_package_share_directory
from control_msgs.action import GripperCommand
from geometry_msgs.msg import Point, PoseStamped, Quaternion
from moveit_msgs.action import MoveGroup
from moveit_msgs.msg import (BoundingVolume, Constraints, JointConstraint,
                             MotionPlanRequest, MoveItErrorCodes,
                             OrientationConstraint, PositionConstraint)
from rclpy.action import ActionClient
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.time import Time
from shape_msgs.msg import SolidPrimitive
from std_msgs.msg import String
from tf2_ros import Buffer, TransformListener

# same square layout as move_to_square.py (files along +x, ranks along +y, a1 at -x/-y)
from move_to_square import BOARD_TOP, SQUARE, quat_mul, rotate, square_to_board_xy

ARM_JOINTS = ['shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
              'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint']

# Off-board spots, in the chessboard frame (board centre = origin, outer edge at +-0.19 m).
# Pieces there stand on the table, OFFBOARD_SURFACE below the playing surface.
OFFBOARD_SURFACE = 0.0                 # m, table height in the chessboard frame
GRAVEYARD_X0 = 0.23                    # first graveyard column, beyond the h-file edge
GRAVEYARD_COLS = 4                     # 4 columns x 8 rows = 32 slots
RESERVE_XY = (0.0, -0.23)              # promotion pieces, beyond the rank-1 edge

# Hand-E geometry (urdf/kite_hande.xacro), measured from the fingertip centre upwards
PAD_LENGTH = 0.0405                    # gripping length of the finger pads
BODY_ABOVE_TCP = 0.0465                # gripper body bottom above the fingertip centre
MIN_PAD_OVERLAP = 0.008                # at least this much of the piece between the pads
BODY_MARGIN = 0.005                    # body must stay this far above the piece top
TIP_MARGIN = 0.003                     # fingertips must stay this far above the surface
OPEN_MARGIN = 0.002                    # open fingers clear the widest base by this, each side

ACTION_TIMEOUT = 60.0                  # s, longest a single motion / gripper goal may take

ERROR_NAMES = {v: k for k, v in vars(MoveItErrorCodes).items()
               if k.isupper() and isinstance(v, int)}
PIECE_NAMES = {chess.PAWN: 'pawn', chess.KNIGHT: 'knight', chess.BISHOP: 'bishop',
               chess.ROOK: 'rook', chess.QUEEN: 'queen', chess.KING: 'king'}


# ---------------------------------------------------------------- pure chess logic --
@dataclass
class Step:
    """One pick and place: spots are square names, 'graveyard' or 'reserve'."""
    src: str
    dst: str
    piece: int          # chess.PAWN ... chess.KING (sets the heights)


def physical_steps(board, move):
    """Robot pick-and-places for `move`. Call BEFORE board.push(move)."""
    name = chess.square_name
    piece = board.piece_at(move.from_square).piece_type

    if board.is_castling(move):
        rank = chess.square_rank(move.from_square)
        kingside = chess.square_file(move.to_square) > chess.square_file(move.from_square)
        rook_from = chess.square(7 if kingside else 0, rank)
        rook_to = chess.square(5 if kingside else 3, rank)
        return [Step(name(move.from_square), name(move.to_square), chess.KING),
                Step(name(rook_from), name(rook_to), chess.ROOK)]

    steps = []
    if board.is_en_passant(move):
        passed = chess.square(chess.square_file(move.to_square),
                              chess.square_rank(move.from_square))
        steps.append(Step(name(passed), 'graveyard', chess.PAWN))
    elif board.is_capture(move):
        steps.append(Step(name(move.to_square), 'graveyard',
                          board.piece_at(move.to_square).piece_type))

    if move.promotion:
        steps.append(Step(name(move.from_square), 'graveyard', chess.PAWN))
        steps.append(Step('reserve', name(move.to_square), move.promotion))
    else:
        steps.append(Step(name(move.from_square), name(move.to_square), piece))
    return steps


def load_pieces(path):
    """piece_heights.csv -> ({chess.PAWN: height, ...}, {chess.PAWN: base diameter, ...})"""
    heights, diameters = {}, {}
    with open(path, newline='') as f:
        for r in csv.DictReader(line for line in f if line.strip() and not line.startswith('#')):
            piece = chess.Piece.from_symbol(r['symbol'].strip()).piece_type
            heights[piece] = float(r['height_m'])
            if r.get('base_diameter_m'):
                diameters[piece] = float(r['base_diameter_m'])
    missing = [PIECE_NAMES[p] for p in PIECE_NAMES if p not in heights]
    if missing:
        raise ValueError(f'{path}: no height for {", ".join(missing)}')
    return heights, diameters


def check_grabbable(heights, offset):
    """Raise if the same grasp_offset can't grab every piece in the CSV."""
    lo = max(BODY_MARGIN - BODY_ABOVE_TCP,               # body clears the piece top
             TIP_MARGIN - min(heights.values()))         # fingertips clear the surface
    hi = -MIN_PAD_OVERLAP                                # enough piece between the pads
    if not lo <= offset <= hi:
        raise ValueError(
            f'grasp_offset {offset:+.3f} m cannot grab every piece: it must be between '
            f'{lo:+.3f} and {hi:+.3f} m (top of piece to fingertip centre; negative = below '
            f'the top). Shortest piece {min(heights.values()):.3f} m.')
    return lo, hi


def check_opening(diameters, open_pos):
    """Raise if the open fingers aren't wider than every piece base (plus a margin)."""
    if not diameters:
        return
    gap, widest = 2 * open_pos, max(diameters.values())
    if gap < widest + 2 * OPEN_MARGIN:
        raise ValueError(
            f'gripper_open {open_pos:.4f} gives a {gap * 1000:.0f} mm gap, but the widest base is '
            f'{widest * 1000:.0f} mm: use at least {widest / 2 + OPEN_MARGIN:.4f} per finger '
            f'(max 0.025).')


# ---------------------------------------------------------------------- ROS node --
class ChessPlayer(Node):
    def __init__(self):
        super().__init__('chess_player')
        p = lambda name, default: self.declare_parameter(name, default).value
        share = get_package_share_directory('ur_simulation_gz')
        self.input_mode = p('input', 'terminal')                 # terminal | gui (ROS topics)
        self.human_color = p('human_color', '')                  # white / black / '' = ask
        self.engine_path = p('engine_path', '/usr/games/stockfish')
        self.engine_time = p('engine_time', 0.5)                 # s per Stockfish move
        self.engine_skill = p('engine_skill', 20)                # Stockfish Skill Level 0..20
        self.start_fen = p('start_fen', '')                      # '' = normal start position
        self.heights, self.diameters = load_pieces(
            p('piece_heights_csv', os.path.join(share, 'config', 'piece_heights.csv')))
        self.grasp_offset = p('grasp_offset', -0.020)            # the "x height", same for all
        self.hover_clearance = p('hover_clearance', 0.02)        # hover: fingertips above piece top
        self.carry_clearance = p('carry_clearance', 0.02)        # carried piece above the tallest
        self.open_pos = p('gripper_open', 0.018)                 # per finger (36 mm gap), 0.025 = fully open
        self.close_pos = p('gripper_close', 0.0)
        self.effort = p('gripper_effort', 50.0)
        self.yaw = math.radians(p('gripper_yaw_deg', 45.0))      # fingers along the diagonal
        # default: config/kite_home.yaml, the same pose the sim spawns in and MoveIt calls "home"
        with open(os.path.join(share, 'config', 'kite_home.yaml')) as f:
            home_yaml = yaml.safe_load(f)
        self.home = list(p('home_joints', [float(home_yaml[j]) for j in ARM_JOINTS]))
        self.group = p('group', 'ur_manipulator')
        self.ee_link = p('ee_link', 'robotiq_hande_end')
        self.frame = p('planning_frame', 'world')
        self.board_frame = p('board_frame', 'chessboard')
        self.vel = p('velocity_scaling', 0.3)
        self.acc = p('acceleration_scaling', 0.3)

        lo, hi = check_grabbable(self.heights, self.grasp_offset)
        check_opening(self.diameters, self.open_pos)
        self.get_logger().info(
            f'grasp_offset {self.grasp_offset:+.3f} m (allowed {lo:+.3f} .. {hi:+.3f}); '
            + ', '.join(f'{PIECE_NAMES[k]} {v * 100:.1f} cm' for k, v in self.heights.items()))
        self.max_height = max(self.heights.values())
        self.graves_used = 0

        self.tf = Buffer()
        self.tf_listener = TransformListener(self.tf, self)
        self.move = ActionClient(self, MoveGroup, 'move_action')
        self.grip = ActionClient(self, GripperCommand, '/gripper_controller/gripper_cmd')

        self.history = []                      # [{'uci', 'san', 'by'}] of the current game
        if self.input_mode == 'gui':
            self._setup_topics()

    # -- GUI mode: state out, requests in (see chess_gui.py) ---------------------------
    def _setup_topics(self):
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.state_pub = self.create_publisher(String, '/kite_chess/state', latched)
        self.create_subscription(String, '/kite_chess/request', self._on_request, 10)
        self.requests = queue.Queue()
        self.accepting = set()                 # request types the game loop is waiting for
        self.state_lock = threading.Lock()
        self.state = {'status': 'starting', 'message': '', 'notice': '', 'robot_step': '',
                      'fen': None, 'human_color': None, 'moves': [], 'result': None}
        self.create_timer(1.0, self.publish_state)   # heartbeat, so the GUI sees we're alive

    def publish_state(self, **changes):
        if self.input_mode != 'gui':
            return
        with self.state_lock:
            self.state.update(changes, stamp=time.time())
            msg = String(data=json.dumps(self.state))
        self.state_pub.publish(msg)

    def _on_request(self, msg):
        try:
            req = json.loads(msg.data)
        except ValueError:
            return
        if req.get('type') in self.accepting:
            self.requests.put(req)
        else:
            self.publish_state(notice=f'ignored "{req.get("type")}" while '
                                      f'{self.state["status"].replace("_", " ")}')

    def next_request(self, accepting):
        """Block until the GUI sends one of `accepting`; anything else is ignored."""
        while not self.requests.empty():         # drop requests sent while we were busy
            self.requests.get_nowait()
        self.accepting = set(accepting)
        try:
            while rclpy.ok():
                try:
                    return self.requests.get(timeout=0.5)
                except queue.Empty:
                    pass
            raise KeyboardInterrupt
        finally:
            self.accepting = set()

    def progress(self, text):
        self.publish_state(robot_step=text)

    # -- geometry ------------------------------------------------------------------
    def spot_xy_surface(self, spot):
        """Spot -> (x, y, surface z) in the chessboard frame."""
        if spot == 'reserve':
            return (*RESERVE_XY, OFFBOARD_SURFACE)
        if spot.startswith('grave'):
            i = int(spot[5:])
            col, row = divmod(i % (8 * GRAVEYARD_COLS), 8)
            return GRAVEYARD_X0 + col * SQUARE, (row - 3.5) * SQUARE, OFFBOARD_SURFACE
        return (*square_to_board_xy(spot), BOARD_TOP)

    def heights_for(self, piece, surface):
        """(hover, grasp, carry) fingertip z in the chessboard frame for this piece."""
        h = self.heights[piece]
        grasp = surface + h + self.grasp_offset
        hover = surface + h + self.hover_clearance
        # bottom of the carried piece clears the tallest piece on the board
        carry = BOARD_TOP + self.max_height + self.carry_clearance + (h + self.grasp_offset)
        return hover, grasp, max(carry, hover)

    def pose(self, x, y, z):
        """Fingertip pose (board-frame x, y, z), pointing down, in the planning frame."""
        t = self.tf.lookup_transform(self.frame, self.board_frame, Time(),
                                     timeout=rclpy.duration.Duration(seconds=5.0))
        q_board = t.transform.rotation
        dx, dy, dz = rotate(q_board, x, y, z)
        ps = PoseStamped()
        ps.header.frame_id = self.frame
        ps.pose.position = Point(x=t.transform.translation.x + dx,
                                 y=t.transform.translation.y + dy,
                                 z=t.transform.translation.z + dz)
        q_yaw = Quaternion(z=math.sin(self.yaw / 2), w=math.cos(self.yaw / 2))
        down = Quaternion(x=1.0, y=0.0, z=0.0, w=0.0)            # 180 deg about x
        ps.pose.orientation = quat_mul(quat_mul(q_board, q_yaw), down)
        return ps

    # -- MoveIt / gripper calls (blocking; the executor spins in another thread) ---------
    def _wait(self, client, goal):
        done, out = threading.Event(), {}

        def on_result(fut):
            out['result'] = fut.result().result
            done.set()

        def on_goal(fut):
            handle = fut.result()
            if not handle.accepted:
                done.set()
                return
            handle.get_result_async().add_done_callback(on_result)

        client.send_goal_async(goal).add_done_callback(on_goal)
        if not done.wait(timeout=ACTION_TIMEOUT):     # e.g. move_group crashed mid-move
            self.get_logger().error(f'no answer from {client._action_name} '
                                    f'after {ACTION_TIMEOUT:.0f} s')
        return out.get('result')

    def _request(self, constraints, pipeline, planner):
        req = MotionPlanRequest(group_name=self.group, pipeline_id=pipeline,
                                planner_id=planner, num_planning_attempts=5,
                                allowed_planning_time=5.0,
                                max_velocity_scaling_factor=self.vel,
                                max_acceleration_scaling_factor=self.acc,
                                goal_constraints=[constraints])
        req.start_state.is_diff = True
        goal = MoveGroup.Goal(request=req)
        goal.planning_options.planning_scene_diff.is_diff = True
        goal.planning_options.planning_scene_diff.robot_state.is_diff = True
        return goal

    def _plan_and_go(self, constraints, label, attempts):
        for pipeline, planner in attempts:
            res = self._wait(self.move, self._request(constraints, pipeline, planner))
            code = res.error_code.val if res else None
            if code == MoveItErrorCodes.SUCCESS:
                return
            self.get_logger().warn(f'{label}: {planner or pipeline} failed '
                                   f'({ERROR_NAMES.get(code, "goal rejected")})')
        raise RuntimeError(f'could not move: {label}')

    def move_to(self, x, y, z, label, straight=False):
        """Fingertip to board-frame (x, y, z). straight=True: Cartesian line (Pilz LIN)."""
        self.progress(label)
        ps = self.pose(x, y, z)
        pc = PositionConstraint(link_name=self.ee_link, weight=1.0, header=ps.header)
        pc.constraint_region = BoundingVolume(
            primitives=[SolidPrimitive(type=SolidPrimitive.SPHERE, dimensions=[0.001])],
            primitive_poses=[ps.pose])
        oc = OrientationConstraint(link_name=self.ee_link, weight=1.0, header=ps.header,
                                   orientation=ps.pose.orientation,
                                   absolute_x_axis_tolerance=0.01,
                                   absolute_y_axis_tolerance=0.01,
                                   absolute_z_axis_tolerance=0.01)
        c = Constraints(position_constraints=[pc], orientation_constraints=[oc])
        pilz = 'pilz_industrial_motion_planner'
        attempts = ([(pilz, 'LIN'), (pilz, 'PTP')] if straight
                    else [(pilz, 'PTP'), ('ompl', '')])
        self._plan_and_go(c, label, attempts)

    def go_home(self):
        self.progress('home')
        c = Constraints(joint_constraints=[
            JointConstraint(joint_name=j, position=float(v), tolerance_above=0.001,
                            tolerance_below=0.001, weight=1.0)
            for j, v in zip(ARM_JOINTS, self.home)])
        self._plan_and_go(c, 'home', [('pilz_industrial_motion_planner', 'PTP'), ('ompl', '')])

    def gripper(self, position, label):
        goal = GripperCommand.Goal()
        goal.command.position = float(position)
        goal.command.max_effort = float(self.effort)
        self.get_logger().info(f'  gripper {label} ({position * 2000:.0f} mm gap)')
        self.progress(f'gripper {label}')
        if self._wait(self.grip, goal) is None:
            raise RuntimeError(f'gripper {label} goal rejected')

    # -- one pick and place ----------------------------------------------------------
    def resolve(self, spot):
        if spot == 'graveyard':
            spot = f'grave{self.graves_used}'
            self.graves_used += 1
        return spot

    def pick_and_place(self, step):
        src, dst = self.resolve(step.src), self.resolve(step.dst)
        sx, sy, s_surf = self.spot_xy_surface(src)
        dx, dy, d_surf = self.spot_xy_surface(dst)
        hover, grasp, carry = self.heights_for(step.piece, s_surf)
        _, place, carry_d = self.heights_for(step.piece, d_surf)
        carry = max(carry, carry_d)
        log = self.get_logger().info
        log(f'{PIECE_NAMES[step.piece]} {src} -> {dst}: hover {hover * 100:.1f}, '
            f'grasp {grasp * 100:.1f}, carry {carry * 100:.1f} cm (board frame)')

        self.gripper(self.open_pos, 'open')
        self.move_to(sx, sy, carry, f'above {src}')
        self.move_to(sx, sy, hover, f'hover {src}', straight=True)
        self.move_to(sx, sy, grasp, f'grasp {src}', straight=True)
        self.gripper(self.close_pos, 'close (grab)')
        self.move_to(sx, sy, carry, f'lift {src}', straight=True)
        self.move_to(dx, dy, carry, f'carry to {dst}', straight=True)
        self.move_to(dx, dy, place, f'place {dst}', straight=True)
        self.gripper(self.open_pos, 'open (release)')
        self.move_to(dx, dy, carry, f'retreat {dst}', straight=True)

    def wait_reserve(self, piece):
        text = f'promotion: put a {PIECE_NAMES[piece]} on the reserve spot'
        if self.input_mode == 'gui':
            self.publish_state(status='waiting_reserve', message=text + ', then press Continue')
            self.next_request({'continue'})
            self.publish_state(status='robot_moving', message='')
        else:
            input(f'  {text}, then press Enter ')

    def play(self, board, move, who):
        steps = physical_steps(board, move)
        san = board.san(move)
        self.get_logger().info(f'{who} plays {move.uci()} ({san}): '
                               + ', '.join(f'{s.src}->{s.dst}' for s in steps))
        self.publish_state(status='robot_moving', message=f'{who} played {san}', notice='',
                           pending=move.uci())
        for step in steps:
            if step.src == 'reserve':
                self.wait_reserve(step.piece)
            self.pick_and_place(step)
        board.push(move)                       # only after the robot has done it
        self.history.append({'uci': move.uci(), 'san': san, 'by': who})
        self.publish_state(fen=board.fen(), moves=self.history, pending=None)
        self.go_home()
        save_fen(board)


def save_fen(board):
    path = os.path.expanduser('~/.ros/kite_chess_last.fen')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        f.write(board.fen() + '\n')


def ask_color(param):
    color = param.strip().lower()
    while color not in ('white', 'black', 'w', 'b'):
        color = input('play as white or black? [w/b] ').strip().lower()
    return chess.WHITE if color.startswith('w') else chess.BLACK


def read_move(board):
    while True:
        text = input(f'your move ({"white" if board.turn else "black"}, UCI e.g. e2e4)> ').strip()
        if text.lower() in ('q', 'quit', 'exit'):
            return None
        if text.lower() == 'board':
            print(board.unicode(borders=True, empty_square='.'))
            continue
        if text.lower() == 'fen':
            print(board.fen())
            continue
        try:
            move = chess.Move.from_uci(text.lower())
        except ValueError:
            print(f'"{text}" is not UCI (from square + to square, e.g. e2e4, e7e8q)')
            continue
        if move in board.legal_moves:
            return move
        if move.promotion is None and chess.Move(move.from_square, move.to_square,
                                                 chess.QUEEN) in board.legal_moves:
            print('that pawn promotes: add the piece letter, e.g. e7e8q')
        else:
            print(f'{text} is not legal here. Legal: '
                  + ' '.join(m.uci() for m in board.legal_moves))


def run_terminal_game(node, engine):
    board = chess.Board(node.start_fen) if node.start_fen else chess.Board()
    human = ask_color(node.human_color)
    node.get_logger().info('waiting for move_group and the gripper controller...')
    node.move.wait_for_server()
    node.grip.wait_for_server()
    node.gripper(node.open_pos, 'open')
    node.go_home()
    print(board.unicode(borders=True, empty_square='.'))

    while not board.is_game_over():
        if board.turn == human:
            move = read_move(board)
            if move is None:
                break
            node.play(board, move, 'you')
        else:
            move = engine.play(board, chess.engine.Limit(time=node.engine_time)).move
            node.play(board, move, 'stockfish')
        print(board.unicode(borders=True, empty_square='.'))
    if board.is_game_over():
        print(f'game over: {board.result()} ({board.outcome().termination.name.lower()})')


def run_gui_game(node, engine):
    """Same game as the terminal, driven by /kite_chess/request (chess_gui.py)."""
    node.publish_state(status='starting', message='waiting for MoveIt and the gripper')
    node.move.wait_for_server()
    node.grip.wait_for_server()
    node.publish_state(message='moving to the home pose')
    node.gripper(node.open_pos, 'open')
    node.go_home()
    node.get_logger().info('GUI mode: waiting for requests on /kite_chess/request')

    def new_game(color):
        board = chess.Board(node.start_fen) if node.start_fen else chess.Board()
        node.history, node.graves_used = [], 0
        human = chess.WHITE if str(color).lower().startswith('w') else chess.BLACK
        node.publish_state(fen=board.fen(), human_color='white' if human else 'black',
                           moves=[], result=None, notice='', robot_step='')
        return board, human

    board = human = None
    if node.human_color:
        board, human = new_game(node.human_color)
    while rclpy.ok():
        try:
            if board is None:
                node.publish_state(status='choose_color', message='pick a colour to start')
                board, human = new_game(node.next_request({'new'}).get('color', 'white'))
                continue
            if board.is_game_over():
                outcome = board.outcome()
                node.publish_state(status='game_over', result=board.result(),
                                   message=f'game over: {board.result()} '
                                           f'({outcome.termination.name.lower()})')
                board, human = new_game(node.next_request({'new'}).get('color', 'white'))
                continue
            if board.turn == human:
                node.publish_state(status='your_turn', message='your move', robot_step='')
                req = node.next_request({'move', 'new'})
                if req['type'] == 'new':
                    board, human = new_game(req.get('color', 'white'))
                    continue
                try:
                    move = chess.Move.from_uci(str(req.get('uci', '')).lower())
                except ValueError:
                    move = None
                if move not in board.legal_moves:
                    node.publish_state(notice=f'{req.get("uci")} is not legal here')
                    continue
                node.play(board, move, 'you')
            else:
                node.publish_state(status='engine_thinking', message='Stockfish is thinking')
                move = engine.play(board, chess.engine.Limit(time=node.engine_time)).move
                node.play(board, move, 'stockfish')
        except RuntimeError as e:
            node.get_logger().error(str(e))
            node.publish_state(status='error', message=f'{e}. Board not changed.', pending=None)
            req = node.next_request({'retry', 'new'})
            if req['type'] == 'new':
                board, human = new_game(req.get('color', 'white'))
            try:
                node.go_home()
            except RuntimeError as e2:
                node.get_logger().error(f'home failed too: {e2}')


def main():
    rclpy.init(args=sys.argv)
    node = ChessPlayer()
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    spin = threading.Thread(target=executor.spin, daemon=True)
    spin.start()
    engine = None
    try:
        # two players would both command the arm (and fight over /kite_chess/state)
        time.sleep(2.0)                       # let ROS discovery see the other nodes
        if node.get_node_names().count('chess_player') > 1:
            node.get_logger().error('another chess_player is already running on this ROS '
                                    'domain: stop it first (Ctrl-C in its terminal)')
            return
        engine = chess.engine.SimpleEngine.popen_uci(node.engine_path)
        engine.configure({'Skill Level': int(node.engine_skill)})
        if node.input_mode == 'gui':
            run_gui_game(node, engine)
        else:
            run_terminal_game(node, engine)
    except (KeyboardInterrupt, EOFError):
        pass
    except RuntimeError as e:
        node.get_logger().error(f'{e}. Board saved in ~/.ros/kite_chess_last.fen; '
                                'restart with -p start_fen:="..." to continue.')
    finally:
        if engine:
            engine.quit()
        executor.shutdown()
        spin.join(timeout=2.0)
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Say your chess move; Whisper hears it and chess_player plays it with the robot.

    ros2 run ur_simulation_gz chess_player.py --ros-args -p use_sim_time:=true -p input:=gui
    ros2 run ur_simulation_gz chess_voice.py                      # push-to-talk (Enter)
    ros2 run ur_simulation_gz chess_voice.py --ros-args -p listen:=auto   # hands-free
    ros2 run ur_simulation_gz chess_gui.py                        # optional, works alongside

Talks to chess_player over the same topics as chess_gui.py (chess_player must run with
-p input:=gui): reads the board from /kite_chess/state, sends {"type": "move", "uci": ...}
on /kite_chess/request. Only legal moves for the current position are sent.

What you can say (Whisper's spelling variations are handled, e.g. "night", "E2-E4", "e two e four"):
    e2e4 / e2 to e4 / e two e four          from and to square
    knight to f3 / knight takes e5 / Nf3    piece + target (the one piece that can go there)
    e4 / pawn to e4 / e takes d5            pawn moves
    knight g1 f3 / rook a1 to d1            from square when two pieces could go there
    castle kingside / short castle / O-O    castle queenside / long castle / O-O-O
    e8 queen / e7e8 queen / promote to knight   promotion (no piece said -> queen)
    new game white / new game black, continue (after placing a promotion piece), retry

Parameters:
    listen       push (default: Enter to start, Enter to stop) or auto (voice activity)
    model        Whisper model: tiny.en, base.en, small.en (default), medium.en, ...
    device       cuda / cpu (default: cuda if available)
    audio_device arecord -D device (default: system default microphone)
    max_seconds  longest recording (8 s)
    auto_threshold  auto mode: speech level, x noise floor measured at start-up (3.0)
"""
import json
import queue
import re
import subprocess
import sys
import threading
import time

import chess
import numpy as np
import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import String

RATE = 16000                      # Hz, what Whisper expects
FRAME = 480                       # samples, 30 ms
LISTEN_STATES = ('your_turn', 'waiting_reserve', 'choose_color', 'game_over', 'error')
# Biases Whisper towards chess words ("knight", not "night"; "e4", not "before")
PROMPT = ('Chess moves: e2e4, e7e5, knight to f3, Nf3, bishop takes c4, queen to h5, '
          'pawn to d4, rook to e1, king to g1, castle kingside, castle queenside, '
          'e8 queen, new game white, continue.')

# -- speech text -> move (pure functions, no ROS / audio) --------------------------------
PIECE_WORDS = {
    chess.KNIGHT: {'knight', 'knights', 'night', 'nights', 'nite', 'knite', 'horse'},
    chess.BISHOP: {'bishop', 'bishops', 'bishup'},
    chess.ROOK: {'rook', 'rooks', 'rock', 'rocks', 'ruk', 'roock', 'brook'},
    chess.QUEEN: {'queen', 'queens', 'quinn'},
    chess.KING: {'king', 'kings'},
    chess.PAWN: {'pawn', 'pawns', 'paun', 'pond', 'porn', 'prawn', 'pon', 'pawned'},
}
WORD_PIECE = {w: p for p, ws in PIECE_WORDS.items() for w in ws}
FILE_WORDS = {
    'a': 'a', 'ay': 'a', 'alpha': 'a',
    'b': 'b', 'be': 'b', 'bee': 'b', 'bravo': 'b',
    'c': 'c', 'see': 'c', 'sea': 'c', 'si': 'c', 'charlie': 'c',
    'd': 'd', 'dee': 'd', 'delta': 'd',
    'e': 'e', 'ee': 'e', 'echo': 'e',
    'f': 'f', 'ef': 'f', 'eff': 'f', 'foxtrot': 'f',
    'g': 'g', 'gee': 'g', 'ji': 'g', 'jee': 'g', 'golf': 'g',
    'h': 'h', 'aitch': 'h', 'hotel': 'h',
}
RANK_WORDS = {
    '1': '1', 'one': '1', 'won': '1',
    '2': '2', 'two': '2', 'to': '2', 'too': '2',
    '3': '3', 'three': '3', 'tree': '3',
    '4': '4', 'four': '4', 'for': '4', 'fore': '4',
    '5': '5', 'five': '5',
    '6': '6', 'six': '6',
    '7': '7', 'seven': '7',
    '8': '8', 'eight': '8', 'ate': '8',
}
SQUARE_RE = re.compile(r'^([a-h])([1-8])$')
TWO_SQUARES_RE = re.compile(r'^([a-h][1-8])([a-h][1-8])([qrbn])?$')
SAN_RE = re.compile(r'^([nbrqk]?[a-h]?[1-8]?x?[a-h][1-8](=?[qrbn])?)[+#]?$')
PROMOTE_WORDS = {'promote', 'promotes', 'promoting', 'promotion', 'promoted', 'equals', 'becomes'}
LONG_WORDS = {'queenside', 'long'}
SHORT_WORDS = {'kingside', 'short'}


def tokens(text):
    """Lower-case words; castling notation turned into words; 'king side' -> 'kingside'."""
    t = text.lower()
    t = re.sub(r'\b[o0]\s*-\s*[o0]\s*-\s*[o0]\b', ' castle queenside ', t)
    t = re.sub(r'\b[o0]\s*-\s*[o0]\b', ' castle kingside ', t)
    t = re.sub(r'\b(king|queen)\s*-?\s*side\b', r'\1side', t)
    t = re.sub(r'([a-h][1-8])\s*-\s*([a-h][1-8])', r'\1\2', t)      # e2-e4 -> e2e4
    t = re.sub(r'[^a-z0-9=]+', ' ', t)
    return t.split()


def squares_in(words):
    """[(index of first word, 'e4'), ...] for squares written 'e4', 'e 4', 'e four', 'be four'."""
    out, i = [], 0
    while i < len(words):
        w = words[i]
        m = TWO_SQUARES_RE.match(w)
        if m:
            out += [(i, m.group(1)), (i, m.group(2))]
        elif SQUARE_RE.match(w):
            out.append((i, w))
        elif w in FILE_WORDS and i + 1 < len(words) and words[i + 1] in RANK_WORDS:
            out.append((i, FILE_WORDS[w] + RANK_WORDS[words[i + 1]]))
            i += 1
        elif len(w) == 2 and w[0] in 'abcdefgh' and w[1:] in RANK_WORDS:
            out.append((i, w))
        i += 1
    return out


def promotion_piece(words, after):
    """Piece named after the last square or after 'promote'/'='; None if none."""
    for w in words[after:]:
        if w in WORD_PIECE and WORD_PIECE[w] not in (chess.PAWN, chess.KING):
            return WORD_PIECE[w]
        if len(w) == 2 and w[0] == '=' and w[1] in 'qrbn':
            return chess.Piece.from_symbol(w[1]).piece_type
    return None


def parse_move(text, board):
    """Spoken text -> (chess.Move or None, explanation). Only legal moves are returned."""
    words = tokens(text)
    if not words:
        return None, 'heard nothing'
    legal = list(board.legal_moves)
    san = lambda m: board.san(m)                       # noqa: E731

    def pick(cands, what):
        cands = list(dict.fromkeys(cands))
        if len(cands) == 1:
            return cands[0], f'{what} -> {san(cands[0])}'
        if not cands:
            return None, f'{what}: not legal here'
        return None, f'{what}: which one? ' + ', '.join(san(m) for m in cands)

    # castling
    if any(w in ('castle', 'castles', 'castling', 'castled') for w in words):
        side = ('long' if any(w in LONG_WORDS for w in words) else
                'short' if any(w in SHORT_WORDS for w in words) else None)
        cands = [m for m in legal if board.is_castling(m) and
                 (side is None or board.is_kingside_castling(m) == (side == 'short'))]
        return pick(cands, f'castle {side or ""}'.strip())

    sqs = squares_in(words)
    named = [WORD_PIECE[w] for w in words[:sqs[0][0]] if w in WORD_PIECE] if sqs else []
    piece = named[0] if named else None
    last = sqs[-1][0] + 1 if sqs else 0
    promo = promotion_piece(words, last)
    for w in words:                                    # "e7e8q"
        m = TWO_SQUARES_RE.match(w)
        if m and m.group(3) and promo is None:
            promo = chess.Piece.from_symbol(m.group(3)).piece_type
    if promo is None and any(w in PROMOTE_WORDS for w in words):
        promo = chess.QUEEN

    def with_promo(cands):
        """Promotions: keep the named piece, or the queen if none was said."""
        if any(m.promotion for m in cands):
            cands = [m for m in cands if m.promotion == (promo or chess.QUEEN)]
        return cands

    if len(sqs) >= 2:
        src, dst = chess.parse_square(sqs[-2][1]), chess.parse_square(sqs[-1][1])
        cands = with_promo([m for m in legal if m.from_square == src and m.to_square == dst])
        return pick(cands, f'{sqs[-2][1]} to {sqs[-1][1]}')

    if len(sqs) == 1:
        dst = chess.parse_square(sqs[0][1])
        to_dst = [m for m in legal if m.to_square == dst]
        if piece is not None:
            cands = [m for m in to_dst if board.piece_type_at(m.from_square) == piece]
            # "e takes d5": a file letter before the square says which pawn
            what = f'{chess.piece_name(piece)} to {sqs[0][1]}'
        else:
            pawn_file = next((FILE_WORDS[w] for w in words[:sqs[0][0]]
                              if w in FILE_WORDS and len(w) <= 2), None)
            pawns = [m for m in to_dst if board.piece_type_at(m.from_square) == chess.PAWN
                     and (pawn_file is None or chess.square_file(m.from_square)
                          == 'abcdefgh'.index(pawn_file))]
            # no piece said: a pawn move (like SAN "e4"), else the only piece that can go there
            cands = pawns or to_dst
            what = sqs[0][1]
        return pick(with_promo(cands), what)

    # SAN as Whisper may write it: "Nf3", "exd5", "Bxc4+"
    for w in words:
        if SAN_RE.match(w) and any(c in w for c in 'nbrqkx'):
            text_san = w[0].upper() + w[1:] if w[0] in 'nbrqk' else w
            try:
                return pick([board.parse_san(text_san)], w)
            except ValueError:
                pass
    return None, 'no move heard'


def parse_command(text):
    """Non-move requests: new game, continue (promotion piece placed), retry."""
    words = tokens(text)
    if 'new' in words and 'game' in words:
        color = 'black' if 'black' in words else 'white'
        return {'type': 'new', 'color': color}
    if words and words[0] in ('continue', 'done', 'ready', 'placed', 'next'):
        return {'type': 'continue'}
    if 'retry' in words or ('try' in words and 'again' in words):
        return {'type': 'retry'}
    return None


# -- ROS node: state in, requests out ---------------------------------------------------
class ChessVoice(Node):
    def __init__(self):
        super().__init__('chess_voice')
        p = lambda n, d: self.declare_parameter(n, d).value   # noqa: E731
        self.listen = p('listen', 'push')
        self.model_name = p('model', 'small.en')
        self.device = p('device', '')
        self.audio_device = p('audio_device', '')
        self.max_seconds = float(p('max_seconds', 8.0))
        self.auto_threshold = float(p('auto_threshold', 3.0))
        self.state = {}
        self.state_time = 0.0
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(String, '/kite_chess/state', self._on_state, latched)
        self.req_pub = self.create_publisher(String, '/kite_chess/request', 10)

    def _on_state(self, msg):
        try:
            self.state = json.loads(msg.data)
            self.state_time = time.time()
        except ValueError:
            pass

    def status(self):
        if time.time() - self.state_time > 3.0:
            return 'offline'
        return self.state.get('status', 'offline')

    def send(self, req):
        self.req_pub.publish(String(data=json.dumps(req)))

    def on_transcript(self, text):
        """Act on one transcript. Returns a line for the terminal."""
        status = self.status()
        if status == 'offline':
            return 'chess_player is not running (start it with -p input:=gui)'
        cmd = parse_command(text)
        if cmd is not None:
            wanted = {'new': ('choose_color', 'your_turn', 'game_over', 'error'),
                      'continue': ('waiting_reserve',), 'retry': ('error',)}[cmd['type']]
            if status not in wanted:
                return f'"{cmd["type"]}" does nothing while {status.replace("_", " ")}'
            self.send(cmd)
            return f'sent {cmd}'
        if status != 'your_turn':
            return f'not your turn ({status.replace("_", " ")})'
        board = chess.Board(self.state['fen'])
        move, why = parse_move(text, board)
        if move is None:
            return why
        self.send({'type': 'move', 'uci': move.uci()})
        return f'{why}  (sent {move.uci()})'


# -- audio + Whisper --------------------------------------------------------------------
class Mic:
    """16 kHz mono int16 from arecord (alsa-utils), no extra Python packages."""

    def __init__(self, device):
        cmd = ['arecord', '-q', '-f', 'S16_LE', '-r', str(RATE), '-c', '1', '-t', 'raw']
        if device:
            cmd += ['-D', device]
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.frames = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        while True:
            data = self.proc.stdout.read(FRAME * 2)
            if len(data) < FRAME * 2:
                self.frames.put(None)
                return
            self.frames.put(np.frombuffer(data, np.int16))

    def frame(self, timeout=1.0):
        f = self.frames.get(timeout=timeout)
        if f is None:
            err = self.proc.stderr.read().decode(errors='replace').strip()
            raise RuntimeError(f'microphone stopped: {err or "arecord exited"}')
        return f

    def drain(self):
        while not self.frames.empty():
            if self.frames.get_nowait() is None:
                self.frames.put(None)
                return

    def close(self):
        self.proc.terminate()


def rms(f):
    return float(np.sqrt(np.mean(f.astype(np.float32) ** 2)))


def record_push(mic, max_seconds):
    """Enter already pressed: record until Enter again (or max_seconds)."""
    stop = threading.Event()
    threading.Thread(target=lambda: (sys.stdin.readline(), stop.set()), daemon=True).start()
    mic.drain()
    out = []
    while not stop.is_set() and len(out) * FRAME < max_seconds * RATE:
        out.append(mic.frame())
    return np.concatenate(out) if out else np.zeros(0, np.int16)


def record_auto(mic, node, floor, threshold, max_seconds):
    """Wait for speech (level > threshold x noise floor), stop after 0.8 s of quiet."""
    level = max(floor * threshold, 300.0)
    pre, speech, quiet, loud = [], [], 0, 0
    shown = None
    while rclpy.ok():
        f = mic.frame()
        status = node.status()
        if status != shown:                         # tell the user when we (stop) listen(ing)
            shown = status
            print('chess_player is not running (start it with -p input:=gui)' if status == 'offline'
                  else f'[{status.replace("_", " ")}] ' + ('listening' if status in LISTEN_STATES
                                                           else 'not listening'), flush=True)
        if status not in LISTEN_STATES:
            pre, speech, loud = [], [], 0           # robot moving / no game: don't listen
            continue
        if not speech:
            pre = (pre + [f])[-10:]                 # 0.3 s before the speech starts
            loud = loud + 1 if rms(f) > level else 0
            if loud >= 3:
                speech = pre[:]
            continue
        speech.append(f)
        quiet = quiet + 1 if rms(f) < level else 0
        if quiet * FRAME > 0.8 * RATE or len(speech) * FRAME > max_seconds * RATE:
            return np.concatenate(speech)
    return np.zeros(0, np.int16)


def load_whisper(name, device):
    # numba (used by whisper) crashes on import next to Ubuntu's python3-coverage 7.4
    # ("coverage.types has no attribute Tracer"); hide coverage while whisper loads
    hide_cov = 'coverage' not in sys.modules
    if hide_cov:
        sys.modules['coverage'] = None
    try:
        import torch
        import whisper
    except ImportError as e:
        sys.exit(f'{e}. Install Whisper:  pip install --user --break-system-packages openai-whisper')
    finally:
        if hide_cov:
            del sys.modules['coverage']
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'loading Whisper "{name}" on {device} (first run downloads it)...', flush=True)
    return whisper.load_model(name, device=device), device


def transcribe(model, device, audio):
    result = model.transcribe(audio.astype(np.float32) / 32768.0, language='en',
                              initial_prompt=PROMPT, temperature=0.0, fp16=(device == 'cuda'),
                              condition_on_previous_text=False, without_timestamps=True)
    return result['text'].strip()


def main():
    rclpy.init(args=sys.argv)
    node = ChessVoice()
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    threading.Thread(target=executor.spin, daemon=True).start()
    mic = None
    try:
        model, device = load_whisper(node.model_name, node.device)
        mic = Mic(node.audio_device)
        floor = 0.0
        if node.listen == 'auto':
            print('measuring background noise, stay quiet for 1 s...', flush=True)
            mic.drain()
            floor = float(np.median([rms(mic.frame()) for _ in range(RATE // FRAME)]))
            print(f'noise floor {floor:.0f}; speak your move when it is your turn', flush=True)
        while rclpy.ok():
            if node.listen == 'auto':
                audio = record_auto(mic, node, floor, node.auto_threshold, node.max_seconds)
            else:
                input(f'[{node.status().replace("_", " ")}] Enter to talk > ')
                print('listening... Enter to stop', flush=True)
                audio = record_push(mic, node.max_seconds)
            if len(audio) < 0.3 * RATE:
                continue
            text = transcribe(model, device, audio)
            print(f'heard: "{text}"  ->  {node.on_transcript(text)}', flush=True)
    except (KeyboardInterrupt, EOFError):
        pass
    except RuntimeError as e:
        print(e, file=sys.stderr)
    finally:
        if mic:
            mic.close()
        executor.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()

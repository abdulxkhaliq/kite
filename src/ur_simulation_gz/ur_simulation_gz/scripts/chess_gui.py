#!/usr/bin/env python3
"""Web GUI for chess_player.py: click your moves in a browser, the robot plays them.

    ros2 run ur_simulation_gz chess_player.py --ros-args -p use_sim_time:=true -p input:=gui
    ros2 run ur_simulation_gz chess_gui.py                # prints the link, e.g. http://localhost:8080

The two talk only over ROS 2 pub-sub (std_msgs/String carrying JSON):
    chess_gui  --/kite_chess/request-->  chess_player     your clicks: new game, move, continue, retry
    chess_gui  <--/kite_chess/state---   chess_player     board, turn, status, robot step, moves

chess_player owns the game (python-chess board, Stockfish, robot); this node only shows its
state and forwards requests, so the terminal and the GUI always show the same game.
Parameters: port (8080), host (127.0.0.1; 0.0.0.0 lets other machines on the network control
the robot, so only do that on a network you trust).
"""
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import chess
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import String

STALE_AFTER = 3.0    # s without a state message -> chess_player is not running


class ChessGui(Node):
    def __init__(self):
        super().__init__('chess_gui')
        self.port = self.declare_parameter('port', 8080).value
        self.host = self.declare_parameter('host', '127.0.0.1').value
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.req_pub = self.create_publisher(String, '/kite_chess/request', 10)
        self.create_subscription(String, '/kite_chess/state', self._on_state, latched)
        self.lock = threading.Lock()
        self.state, self.received = None, 0.0

    def _on_state(self, msg):
        try:
            state = json.loads(msg.data)
        except ValueError:
            return
        with self.lock:
            self.state, self.received = state, time.monotonic()

    def send(self, request):
        self.req_pub.publish(String(data=json.dumps(request)))

    def view(self):
        """State for the browser: chess_player's state + squares and legal moves."""
        with self.lock:
            state, age = self.state, time.monotonic() - self.received
        if state is None or age > STALE_AFTER:
            return {'connected': False}
        out = dict(state, connected=True, squares={}, legal={}, check=None, last=None)
        if state.get('fen'):
            board = chess.Board(state['fen'])
            out['squares'] = {chess.square_name(sq): p.symbol() for sq, p in board.piece_map().items()}
            out['turn'] = 'white' if board.turn else 'black'
            if board.is_check():
                out['check'] = chess.square_name(board.king(board.turn))
            if state.get('moves'):
                out['last'] = state['moves'][-1]['uci'][:4]
            if state.get('status') == 'your_turn':
                for m in board.legal_moves:
                    out['legal'].setdefault(chess.square_name(m.from_square), []).append(m.uci())
        return out


def make_handler(gui):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):     # keep the terminal quiet
            pass

        def _reply(self, code, body, ctype='application/json'):
            data = body.encode() if isinstance(body, str) else body
            self.send_response(code)
            self.send_header('Content-Type', ctype)
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path in ('/', '/index.html'):
                self._reply(200, PAGE, 'text/html; charset=utf-8')
            elif self.path == '/api/state':
                self._reply(200, json.dumps(gui.view()))
            else:
                self._reply(404, '{"error": "not found"}')

        def do_POST(self):
            if self.path != '/api/request':
                return self._reply(404, '{"error": "not found"}')
            try:
                req = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0))))
            except ValueError:
                return self._reply(400, '{"error": "bad json"}')
            if req.get('type') not in ('new', 'move', 'continue', 'retry'):
                return self._reply(400, '{"error": "unknown request"}')
            gui.send(req)
            gui.get_logger().info(f'request: {req}')
            self._reply(200, '{"ok": true}')
    return Handler


def serve(gui):
    for port in range(gui.port, gui.port + 10):
        try:
            return ThreadingHTTPServer((gui.host, port), make_handler(gui)), port
        except OSError:
            continue
    raise RuntimeError(f'ports {gui.port}..{gui.port + 9} are all in use')


def main():
    rclpy.init(args=sys.argv)
    gui = ChessGui()
    spin = threading.Thread(target=rclpy.spin, args=(gui,), daemon=True)
    spin.start()
    server = None
    try:
        server, port = serve(gui)
        host = 'localhost' if gui.host in ('127.0.0.1', '0.0.0.0') else gui.host
        print(f'\n  KITE chess GUI:  http://{host}:{port}\n'
              f'  (needs chess_player.py running with -p input:=gui)\n', flush=True)
        web = threading.Thread(target=server.serve_forever, daemon=True)
        web.start()
        while rclpy.ok():                 # Ctrl-C is caught by rclpy, which makes ok() False
            time.sleep(0.2)
    except KeyboardInterrupt:
        pass
    finally:
        if server:
            server.shutdown()
            server.server_close()
        gui.destroy_node()
        rclpy.try_shutdown()
        spin.join(timeout=2.0)


PAGE = r'''<!doctype html>
<html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>KITE chess</title>
<style>
:root { --bg:#f4f1ec; --panel:#ffffff; --ink:#1f1d1a; --muted:#6d675e; --line:#e2ddd4;
        --light:#ecd9b6; --dark:#b0825a; --sel:#f2c94c; --last:rgba(255,214,90,.45);
        --check:#e5533d; --accent:#2f6f4e; --warn:#b5462f; }
@media (prefers-color-scheme: dark) {
  :root { --bg:#1b1a18; --panel:#262420; --ink:#f0ece4; --muted:#a59e92; --line:#3a3731; } }
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--ink);
       font:15px/1.45 system-ui, -apple-system, "Segoe UI", Ubuntu, sans-serif; }
.wrap { max-width:1060px; margin:0 auto; padding:24px 16px; display:flex; gap:24px;
        flex-wrap:wrap; align-items:flex-start; }
h1 { font-size:20px; margin:0 0 2px; letter-spacing:.2px; }
.sub { color:var(--muted); font-size:13px; margin-bottom:14px; }
.boardbox { flex:0 1 560px; min-width:280px; }
.board { display:grid; grid-template-columns:repeat(8,1fr); grid-template-rows:repeat(8,1fr);
         aspect-ratio:1; width:100%;
         border:10px solid #6b4a2e; border-radius:6px; box-shadow:0 6px 24px rgba(0,0,0,.18);
         user-select:none; }
.sq { position:relative; display:flex; align-items:center; justify-content:center;
      min-width:0; min-height:0; overflow:hidden;
      font-size:clamp(26px,6.4vw,52px); cursor:default; }
.sq.l { background:var(--light); } .sq.d { background:var(--dark); }
.sq.last::before { content:""; position:absolute; inset:0; background:var(--last); }
.sq.sel::before { content:""; position:absolute; inset:0; background:rgba(242,201,76,.75); }
.sq.check::before { content:""; position:absolute; inset:0;
                    background:radial-gradient(circle, var(--check) 0%, transparent 72%); }
.sq.can { cursor:pointer; }
.sq.tgt { cursor:pointer; }
.sq.tgt::after { content:""; position:absolute; width:28%; height:28%; border-radius:50%;
                 background:rgba(30,30,30,.28); }
.sq.tgt.cap::after { width:86%; height:86%; background:transparent;
                     border:5px solid rgba(30,30,30,.28); }
.pc { position:relative; z-index:1; line-height:1; }
.pc.w { color:#fbf8f2; text-shadow:0 0 1px #222, 0 0 2px #222, 0 1px 2px rgba(0,0,0,.6); }
.pc.b { color:#1d1b19; text-shadow:0 0 1px #fff8, 0 1px 1px rgba(255,255,255,.25); }
.coord { position:absolute; font-size:11px; font-weight:600; opacity:.75; z-index:1; }
.coord.f { right:4px; bottom:2px; } .coord.r { left:4px; top:2px; }
.sq.l .coord { color:var(--dark); } .sq.d .coord { color:var(--light); }
.side { flex:1 1 300px; min-width:280px; display:flex; flex-direction:column; gap:14px; }
.card { background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:14px 16px; }
.row { display:flex; align-items:center; gap:8px; flex-wrap:wrap; }
.dot { width:9px; height:9px; border-radius:50%; background:#aaa; }
.dot.on { background:#3aa76d; } .dot.off { background:var(--warn); }
.pill { display:inline-block; padding:2px 10px; border-radius:99px; font-size:12px; font-weight:600;
        background:var(--line); color:var(--ink); text-transform:uppercase; letter-spacing:.4px; }
.pill.your_turn { background:#d8efe1; color:#1d5e3b; }
.pill.robot_moving, .pill.engine_thinking, .pill.starting { background:#fdf0cf; color:#7a5a06; }
.pill.waiting_reserve, .pill.error { background:#f8dcd5; color:#8a2b17; }
.msg { margin-top:8px; font-size:15px; }
.step { margin-top:4px; color:var(--muted); font-size:13px; font-family:ui-monospace, monospace; min-height:1.2em; }
.notice { margin-top:6px; color:var(--warn); font-size:13px; min-height:1.2em; }
button { font:inherit; font-size:14px; padding:8px 14px; border-radius:8px; cursor:pointer;
         border:1px solid var(--line); background:var(--panel); color:var(--ink); }
button.primary { background:var(--accent); border-color:var(--accent); color:#fff; }
button:disabled { opacity:.45; cursor:not-allowed; }
.moves { max-height:300px; overflow:auto; font-family:ui-monospace, monospace; font-size:14px; }
.moves table { border-collapse:collapse; width:100%; }
.moves td { padding:3px 6px; } .moves td.n { color:var(--muted); width:2.5em; }
.moves tr:nth-child(odd) { background:rgba(127,127,127,.07); }
.promo { display:none; gap:6px; margin-top:10px; }
.promo button { font-size:28px; padding:2px 10px; }
.overlay { display:none; margin-bottom:12px; padding:12px 14px; border-radius:10px;
           background:#f8dcd5; color:#8a2b17; font-size:14px; }
.overlay code { background:rgba(0,0,0,.07); padding:1px 4px; border-radius:4px; }
.hint { color:var(--muted); font-size:12px; }
</style></head><body>
<div class="wrap">
  <div class="boardbox">
    <h1>KITE chess</h1>
    <div class="sub">You vs Stockfish &middot; the UR12e moves every piece</div>
    <div class="overlay" id="overlay">Not connected to the robot. Start it with<br>
      <code>ros2 run ur_simulation_gz chess_player.py --ros-args -p use_sim_time:=true -p input:=gui</code></div>
    <div class="board" id="board"></div>
    <div class="promo" id="promo"></div>
  </div>
  <div class="side">
    <div class="card">
      <div class="row"><span class="dot" id="dot"></span><span class="pill" id="status">&hellip;</span>
        <span class="hint" id="you"></span></div>
      <div class="msg" id="message"></div>
      <div class="step" id="step"></div>
      <div class="notice" id="notice"></div>
      <div class="row" style="margin-top:10px">
        <button id="cont" class="primary" style="display:none">Continue</button>
        <button id="retry" class="primary" style="display:none">Retry</button>
      </div>
    </div>
    <div class="card">
      <div class="row">
        <button id="neww">New game as White</button>
        <button id="newb">New game as Black</button>
      </div>
      <div class="hint" style="margin-top:8px">A new game resets the board; put the real pieces back first.</div>
    </div>
    <div class="card"><div style="font-weight:600;margin-bottom:6px">Moves</div>
      <div class="moves" id="moves"><span class="hint">no moves yet</span></div></div>
  </div>
</div>
<script>
const GLYPH = {k:'♚', q:'♛', r:'♜', b:'♝', n:'♞', p:'♟'};
const FILES = 'abcdefgh';
let S = {connected:false}, sel = null, sentMove = null, sentLen = 0;   // sentMove: clicked, robot not done yet

function post(req) {
  return fetch('/api/request', {method:'POST', headers:{'Content-Type':'application/json'},
                                body:JSON.stringify(req)});
}
function orient() { return S.human_color === 'black' ? 'black' : 'white'; }

function drawBoard() {
  const el = document.getElementById('board'); el.innerHTML = '';
  const flip = orient() === 'black';
  const mine = S.human_color === 'white' ? c => c === c.toUpperCase() : c => c === c.toLowerCase();
  const targets = sel ? (S.legal[sel] || []).map(u => u.slice(2, 4)) : [];
  for (let row = 0; row < 8; row++) for (let col = 0; col < 8; col++) {
    const f = flip ? 7 - col : col, r = flip ? row : 7 - row;
    const name = FILES[f] + (r + 1), sym = (S.squares || {})[name];
    const d = document.createElement('div');
    d.className = 'sq ' + ((f + r) % 2 ? 'l' : 'd');
    if (S.last && (S.last.slice(0,2) === name || S.last.slice(2,4) === name)) d.classList.add('last');
    const moving = S.pending || sentMove;      // move the robot is doing now (not on the board yet)
    if (moving && (moving.slice(0,2) === name || moving.slice(2,4) === name)) d.classList.add('sel');
    if (S.check === name) d.classList.add('check');
    if (sel === name) d.classList.add('sel');
    if (sym && S.legal && S.legal[name] && mine(sym)) d.classList.add('can');
    if (targets.includes(name)) { d.classList.add('tgt'); if (sym) d.classList.add('cap'); }
    if (sym) {
      const p = document.createElement('span');
      p.className = 'pc ' + (sym === sym.toUpperCase() ? 'w' : 'b');
      p.textContent = GLYPH[sym.toLowerCase()]; d.appendChild(p);
    }
    if (row === 7) { const c = document.createElement('span'); c.className = 'coord f'; c.textContent = FILES[f]; d.appendChild(c); }
    if (col === 0) { const c = document.createElement('span'); c.className = 'coord r'; c.textContent = r + 1; d.appendChild(c); }
    d.onclick = () => clickSquare(name);
    el.appendChild(d);
  }
}

function clickSquare(name) {
  if (S.status !== 'your_turn') return;
  if (sel && (S.legal[sel] || []).some(u => u.slice(2, 4) === name)) {
    const opts = S.legal[sel].filter(u => u.slice(2, 4) === name);
    if (opts.length > 1) return showPromo(opts);
    return sendMove(opts[0]);
  }
  sel = (S.legal && S.legal[name]) ? name : null;
  hidePromo(); drawBoard();
}
function showPromo(opts) {
  const el = document.getElementById('promo'); el.innerHTML = ''; el.style.display = 'flex';
  const white = S.human_color === 'white';
  for (const u of opts.sort((a, b) => 'qrbn'.indexOf(a[4]) - 'qrbn'.indexOf(b[4]))) {
    const b = document.createElement('button');
    b.innerHTML = '<span class="pc ' + (white ? 'w' : 'b') + '">' + GLYPH[u[4]] + '</span>';
    b.title = {q:'queen', r:'rook', b:'bishop', n:'knight'}[u[4]];
    b.onclick = () => sendMove(u); el.appendChild(b);
  }
}
function hidePromo() { const el = document.getElementById('promo'); el.style.display = 'none'; el.innerHTML = ''; }
function sendMove(uci) {
  sel = null; hidePromo(); sentMove = uci; sentLen = (S.moves || []).length;
  post({type:'move', uci}); drawBoard();
}

function drawPanel() {
  document.getElementById('overlay').style.display = S.connected ? 'none' : 'block';
  document.getElementById('dot').className = 'dot ' + (S.connected ? 'on' : 'off');
  const st = S.connected ? S.status : 'offline';
  const pill = document.getElementById('status');
  pill.className = 'pill ' + st; pill.textContent = (st || '').replace(/_/g, ' ');
  document.getElementById('you').textContent = S.human_color ? 'you play ' + S.human_color : '';
  document.getElementById('message').textContent = S.connected ? (S.message || '') : '';
  document.getElementById('step').textContent = S.status === 'robot_moving' && S.robot_step ? 'robot: ' + S.robot_step : '';
  document.getElementById('notice').textContent = S.notice || '';
  document.getElementById('cont').style.display = S.status === 'waiting_reserve' ? '' : 'none';
  document.getElementById('retry').style.display = S.status === 'error' ? '' : 'none';
  const busy = !S.connected || ['robot_moving', 'engine_thinking', 'starting', 'waiting_reserve'].includes(S.status);
  document.getElementById('neww').disabled = busy;
  document.getElementById('newb').disabled = busy;
  const mv = S.moves || [], box = document.getElementById('moves');
  if (!mv.length) { box.innerHTML = '<span class="hint">no moves yet</span>'; return; }
  let html = '<table>';
  for (let i = 0; i < mv.length; i += 2) {
    html += '<tr><td class="n">' + (i / 2 + 1) + '.</td><td>' + mv[i].san + '</td><td>' +
            (mv[i + 1] ? mv[i + 1].san : '') + '</td></tr>';
  }
  box.innerHTML = html + '</table>'; box.scrollTop = box.scrollHeight;
}

async function poll() {
  try {
    const r = await fetch('/api/state', {cache:'no-store'});
    S = await r.json();
    if (S.status !== 'your_turn') sel = null;
    // the move is done once it shows up in the move list (or was refused)
    if (sentMove && ((S.moves || []).length > sentLen || S.status === 'error' ||
                     (S.status === 'your_turn' && S.notice))) sentMove = null;
  } catch (e) { S = {connected:false}; }
  drawBoard(); drawPanel();
}
document.getElementById('neww').onclick = () => { sentMove = null; post({type:'new', color:'white'}); };
document.getElementById('newb').onclick = () => { sentMove = null; post({type:'new', color:'black'}); };
document.getElementById('cont').onclick = () => post({type:'continue'});
document.getElementById('retry').onclick = () => post({type:'retry'});
poll(); setInterval(poll, 500);
</script>
</body></html>
'''


if __name__ == '__main__':
    main()

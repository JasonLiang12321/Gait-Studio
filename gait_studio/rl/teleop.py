"""Keyboard teleop for the browser viewer, and `gait-teleop`.

    uv run gait-teleop --reference exports/my_walk.npz [--checkpoint PATH] [--port 8080]

Opens the trained policy (default: the newest checkpoint for that export) with one robot in
mjlab's browser viewer, driven from the keyboard:

    ↑ / W     speed + 0.05 m/s (per press; the speed is kept, like cruise control)
    ↓ / S     speed - 0.05 m/s (through 0, standing still, into walking backwards)
    ← / A     turn left while held       → / D   turn right while held
    Space     stop (speed 0, no turn)

The robot eases into a new speed (the reference follows at 0.5 m/s², see gait_command).
Keys work while the page has focus and no text box is being typed in. Backwards walking
(step 19) needs a policy trained with it; --forward-only drives an older one.

The page sends key presses to the server through a hidden text box, batched every 50 ms
("gs-key <n> <key>:<down|up> ..."); `KeyboardDriver` turns them into the Twist panel's
speed / turn sliders.
"""

from __future__ import annotations

import base64
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import viser

SPEED_STEP = 0.05  # m/s per ↑ / ↓ press
KEYS = "↑/W faster · ↓/S slower (below 0: backwards) · ←/A, →/D turn (hold) · Space stop"

_KEYS_JS = """
if (!window.__gsTeleop) {
  window.__gsTeleop = true;
  var seq = 0;
  function io() {
    var all = document.querySelectorAll('input');
    for (var i = 0; i < all.length; i++) {
      if (String(all[i].value).indexOf('gs-key') !== 0) continue;
      var el = all[i];  // hide the box: climb while the parent holds only this input
      while (el.parentElement && el.parentElement.querySelectorAll('input').length === 1 &&
             !el.parentElement.hasAttribute('data-floating-window')) el = el.parentElement;
      if (el.style.display !== 'none') el.style.display = 'none';
      return all[i];
    }
    return null;
  }
  setInterval(io, 500);
  // Events are queued and sent together every 50 ms: the GUI syncs only a text box's latest
  // value, so a quick tap's "down" would otherwise be overwritten by its "up".
  var queue = [];
  function send(key, state) { queue.push(key + ':' + state); }
  setInterval(function () {
    if (!queue.length) return;
    var inp = io();
    if (!inp) return;
    seq += 1;
    Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')
      .set.call(inp, 'gs-key ' + seq + ' ' + queue.join(' '));
    queue = [];
    inp.dispatchEvent(new Event('input', {bubbles: true}));
  }, 50);
  var MAP = {ArrowUp: 'up', KeyW: 'up', ArrowDown: 'down', KeyS: 'down',
             ArrowLeft: 'left', KeyA: 'left', ArrowRight: 'right', KeyD: 'right',
             Space: 'stop'};
  function on(e, state) {
    var t = e.target;
    if (t && (t.tagName === 'INPUT' || t.tagName === 'TEXTAREA' || t.isContentEditable)) return;
    var k = MAP[e.code];
    if (!k) return;
    e.preventDefault(); e.stopPropagation();  // not for the camera or page scrolling
    if (state === 'down' && e.repeat) return;
    send(k, state);
  }
  window.addEventListener('keydown', function (e) { on(e, 'down'); }, true);
  window.addEventListener('keyup', function (e) { on(e, 'up'); }, true);
  window.addEventListener('blur', function () { send('left', 'up'); send('right', 'up'); });
}
"""


class KeyboardDriver:
    """Key presses -> the speed / turn sliders (and the Enable box)."""

    def __init__(self, enabled: Any, speed: Any, turn: Any, max_speed: float,
                 turn_rate: float, min_speed: float = 0.0):
        self.enabled, self.speed, self.turn = enabled, speed, turn
        self.max_speed, self.turn_rate = max_speed, turn_rate
        self.min_speed = min_speed  # negative: backwards (step 19)
        self.held: set[str] = set()
        self._seq = 0

    def message(self, text: str) -> None:
        """Handle "gs-key <seq> <key>:<down|up> ..." (stale or garbled ones are ignored)."""
        parts = text.split()
        if len(parts) < 3 or parts[0] != "gs-key" or not parts[1].isdigit():
            return
        seq = int(parts[1])
        if seq <= self._seq:
            return
        self._seq = seq
        for ev in parts[2:]:
            key, _, state = ev.partition(":")
            if state in ("down", "up"):
                self.press(key, state == "down")

    def press(self, key: str, down: bool) -> None:
        if key in ("left", "right"):
            (self.held.add if down else self.held.discard)(key)
        elif down and key == "up":
            self.speed.value = round(min(self.max_speed, self.speed.value + SPEED_STEP), 3)
        elif down and key == "down":
            self.speed.value = round(max(self.min_speed, self.speed.value - SPEED_STEP), 3)
        elif down and key == "stop":
            self.speed.value, self.held = 0.0, set()
        else:
            return
        self.turn.value = self.turn_rate * (("left" in self.held) - ("right" in self.held))
        self.enabled.value = True  # a key takes over from the random commands


_TRACK_JS = """
if (!window.__gsTrack) {
  window.__gsTrack = true;  // teleop: follow the robot (tick mjviser's Track camera once)
  var tries = 0, t = setInterval(function () {
    tries += 1;
    var l = Array.from(document.querySelectorAll('label'))
      .find(function (x) { return x.textContent.trim() === 'Track camera'; });
    var box = l && l.closest('div').parentElement.querySelector('input[type=checkbox]');
    if (box) { if (!box.checked) box.click(); clearInterval(t); }
    else if (tries > 100) clearInterval(t);
  }, 200);
}
"""


def attach(server: viser.ViserServer, enabled: Any, speed: Any, turn: Any, max_speed: float,
           turn_rate: float, track_camera: bool = False,
           min_speed: float = 0.0) -> KeyboardDriver:
    """Add the key help, the hidden key box and the page script to the open GUI folder
    (`track_camera`: the camera follows the robot, for teleop)."""
    driver = KeyboardDriver(enabled, speed, turn, max_speed, turn_rate, min_speed)
    server.gui.add_markdown(f"**Keyboard:** {KEYS}")
    box = server.gui.add_text("gs-key", initial_value="gs-key 0")
    js = base64.b64encode((_KEYS_JS + (_TRACK_JS if track_camera else "")).encode()).decode()
    server.gui.add_html(f'<img src="x" style="display:none" '
                        f'onerror="eval(atob(\'{js}\'))">')

    @box.on_update
    async def _(_event) -> None:  # async: handled in arrival order
        driver.message(str(box.value))

    return driver


# -- gait-teleop ---------------------------------------------------------------------------------


def main() -> None:
    import argparse
    import sys
    from pathlib import Path

    ap = argparse.ArgumentParser(prog="gait-teleop", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reference", required=True, type=Path,
                    help="the export (.npz) the policy was trained on")
    ap.add_argument("--checkpoint", type=Path, help="default: the newest for this export")
    ap.add_argument("--device", default=None)
    ap.add_argument("--forward-only", action="store_true",
                    help="no backwards commands (a policy trained before step 19)")
    a, rest = ap.parse_known_args()
    if a.forward_only:
        import os
        os.environ["GAIT_BACKWARDS"] = "0"
    from gait_studio.rl.evaluate import latest_checkpoint
    from gait_studio.rl.task import register
    ckpt = a.checkpoint or latest_checkpoint(a.reference)
    task = register(a.reference, teleop=True)
    print(f"[gait-teleop] {ckpt}\n[gait-teleop] keys: {KEYS}")
    sys.argv = ["gait-teleop", task, "--checkpoint-file", str(ckpt), "--viewer", "viser",
                "--num-envs", "1", *(["--device", a.device] if a.device else []), *rest]
    from mjlab.scripts.play import main as play_main
    play_main()

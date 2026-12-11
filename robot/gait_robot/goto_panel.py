"""The "Go to distance" folder, shared by gait-robot's viewer and gait-robot-sim's.

The odometry to steer by, a distance (m; negative: backwards), a top speed, Execute and Stop;
below them what the go-to layer reports (odometry.GoTo.status): its state, how far it has
come and still has to go, how far it is off the line, and the selected odometry's pose (for
a topic: whether it is alive, its rate and frames). `send(distance=, speed=)` /
`send(stop=True)` / `send(source=name)` reach the GoTo. The Odometry dropdown follows what
gait-robot reports (its sources, the one in use: also switched from the other viewer).
`truth`, if given (the simulator), is shown as well: the distance really walked.
"""

from __future__ import annotations

STATE_COLORS = {"running": "#2e9e44", "arrived": "#2e9e44", "cancelled": "#d9822b",
                "refused": "#d32f2f"}
OK, BAD = "#2e9e44", "#d32f2f"


class GoToPanel:
    def __init__(self, gui, send, max_speed: float = 0.7, expand: bool = False,
                 sources: tuple[str, ...] = ("leg odometry",), source: str | None = None):
        self.send = send
        self._quiet = False
        with gui.add_folder("Go to distance", expand_by_default=expand):
            gui.add_markdown("Walks straight ahead (negative: back); any key or button "
                             "takes over. Needs Policy mode.")
            self.source = gui.add_dropdown(
                "Odometry", tuple(sources), initial_value=source or sources[0],
                hint="leg odometry (encoders + IMU), or the robot stack's own estimate "
                     "(a nav_msgs/Odometry topic). Switching cancels a go-to under way.")
            self.source.on_update(lambda _: self._picked())
            self.distance = gui.add_number("Distance (m)", initial_value=1.0, step=0.1,
                                           min=-5.0, max=20.0)
            self.speed = gui.add_slider("Top speed (m/s)", min=0.05,
                                        max=round(float(max_speed), 2), step=0.05,
                                        initial_value=min(0.3, round(float(max_speed), 2)))
            go = gui.add_button_group("Go", ("Execute", "Stop"))
            go.on_click(lambda e: self._click(e.target.value))
            self.panel = gui.add_html(self.html(None))
        self._shown = None

    def _click(self, which: str) -> None:
        if which == "Stop":
            self.send(stop=True)
        else:
            self.send(distance=float(self.distance.value), speed=float(self.speed.value))

    def _picked(self) -> None:
        if not self._quiet:
            self.send(source=str(self.source.value))

    def _follow(self, st: dict) -> None:
        names = tuple(st.get("sources") or ())
        self._quiet = True
        try:
            if names and tuple(self.source.options) != names:
                self.source.options = names
            if st.get("source") and self.source.value != st["source"]:
                self.source.value = st["source"]
        finally:
            self._quiet = False

    def show(self, status: dict | None, truth: float | None = None) -> None:
        if status:
            self._follow(status)
        html = self.html(status, truth)
        if html != self._shown:
            self.panel.content = self._shown = html

    @staticmethod
    def html(st: dict | None, truth: float | None = None) -> str:
        style = "font-size:0.9em;line-height:1.5;font-variant-numeric:tabular-nums"
        if not st:
            return f"<div style='{style};opacity:0.7'>waiting for gait-robot</div>"
        state = st["state"]
        color = STATE_COLORS.get(state, "inherit")
        note = f" · {st['note']}" if st.get("note") else ""
        lines = [f"<b style='color:{color}'>{state}</b>{note}"]
        if st.get("id"):
            lines.append(f"walked {st['travelled']:+.2f} of {st['distance']:+.2f} m · "
                         f"to go {st['remaining']:+.2f} · off line {st['lateral'] * 100:+.0f} cm")
            if truth is not None:
                err = (f" (off the goal {(truth - st['distance']) * 100:+.0f} cm)"
                       if state == "arrived" else "")
                lines.append(f"sim truth: walked {truth:+.2f} m{err}")
        x, y, yaw = st["odom"]
        info = st.get("source_info")
        if info:  # a topic: is it alive?
            bad = info.get("problem")
            frames = " → ".join(f for f in info.get("frames") or () if f)
            alive = f"{info['rate']:.0f} Hz" + (f" · {frames}" if frames else "")
            lines.append(f"<span style='color:{BAD if bad else OK}'>●</span> "
                         f"{info['topic']} (domain {info['domain']}) · {bad or alive}")
            lines.append(f"pose x {x:+.2f} y {y:+.2f} m · yaw {yaw:+.0f}°")
        else:
            lines.append(f"odometry x {x:+.2f} y {y:+.2f} m · yaw {yaw:+.0f}° · "
                         f"stance {st.get('stance', '-')}")
        return f"<div style='{style}'>" + "".join(f"<div>{s}</div>" for s in lines) + "</div>"

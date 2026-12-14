"""Physics engine for The Rink (60 Hz fixed timestep).

Responsibilities:
  * skater motion: accelerate toward the last skate command, glide when it lapses
  * rounded-board collisions for skaters and the puck
  * puck carrying, gathering loose pucks, deflections and blocks
  * goalie saves and frozen pucks (whistle + faceoff)
  * goal detection through the net mouth, net frames that bounce the puck
  * period clock, intermissions and the final horn
"""

from __future__ import annotations

import math
import time
from typing import Callable, Optional

from rink.config import CONFIG, attacked_net
from rink.state import Phase, Player, StateManager, _touch_chain, s_dist


class PhysicsEngine:
    def __init__(self, state_manager: StateManager, on_goal: Optional[Callable[[], None]] = None) -> None:
        self.sm = state_manager
        self.on_goal = on_goal
        self._running = True

    # ---------------------------------------------------------------- loop
    def run(self) -> None:
        dt = 1.0 / CONFIG.TICK_RATE
        while self._running:
            start = time.perf_counter()
            self.tick(dt)
            sleep = dt - (time.perf_counter() - start)
            if sleep > 0:
                time.sleep(sleep)

    def stop(self) -> None:
        self._running = False

    def tick(self, dt: float) -> None:
        if not self.sm.acquire():
            return
        try:
            s = self.sm.state
            s.sim_time += dt
            if s.banner and s.sim_time > s.banner_until:
                s.banner = ""

            # Skaters can always move (warm-ups in the lobby, glide during pauses)
            for p in s.players.values():
                self.update_skater(p, dt)
            self.separate_players()

            if s.phase == Phase.WAITING or s.phase == Phase.FINAL:
                return
            if s.phase == Phase.GOAL:
                s.pause_remaining -= dt
                if s.pause_remaining <= 0:
                    self._after_goal_pause()
                return
            if s.phase == Phase.INTERMISSION:
                s.pause_remaining -= dt
                if s.pause_remaining <= 0:
                    s.period += 1
                    s.clock = CONFIG.PERIOD_LENGTH
                    s.phase = Phase.PLAYING
                    self.sm.reset_positions()
                    self.sm.log_event("period_start", period=s.period)
                    self.sm.faceoff("center")
                return

            # Phase.PLAYING
            self.update_puck(dt)
            if s.phase != Phase.PLAYING:  # a goal may have been scored
                return
            self.resolve_stale_shot()
            s.clock -= dt
            if s.clock <= 0:
                s.clock = 0.0
                self._end_period()
        finally:
            self.sm.release()

    # ------------------------------------------------------------- skaters
    def update_skater(self, p: Player, dt: float) -> None:
        s = self.sm.state
        max_speed = CONFIG.MAX_GOALIE_SPEED if p.is_goalie else CONFIG.MAX_SKATE_SPEED
        active = s.sim_time < p.cmd_expires
        steering = False
        tvx = tvy = 0.0
        if active and p.target is not None:
            # "arrive" steering: full speed far away, slow down inside 45 px, stop on the spot
            d = s_dist(p.x, p.y, p.target[0], p.target[1])
            steering = True
            if d > 3.0:
                frac = min(1.0, d / 45.0)
                tvx = (p.target[0] - p.x) / d * max_speed * frac
                tvy = (p.target[1] - p.y) / d * max_speed * frac
        elif active and (p.cmd_dx or p.cmd_dy):
            steering = True
            tvx, tvy = p.cmd_dx * max_speed, p.cmd_dy * max_speed
        if steering:
            ax, ay = tvx - p.vx, tvy - p.vy
            amag = math.hypot(ax, ay)
            step = CONFIG.SKATE_ACCEL * (1.4 if p.is_goalie else 1.0)
            if amag > step:
                ax, ay = ax / amag * step, ay / amag * step
            p.vx += ax
            p.vy += ay
        else:
            p.vx *= CONFIG.GLIDE_FRICTION
            p.vy *= CONFIG.GLIDE_FRICTION
        speed = math.hypot(p.vx, p.vy)
        if speed > max_speed:
            p.vx, p.vy = p.vx / speed * max_speed, p.vy / speed * max_speed
        p.x += p.vx
        p.y += p.vy

        if p.is_goalie:
            self._keep_goalie_home(p)
        hit = self.board_collision(p, p.radius, restitution=0.2)
        if hit and s.puck.carrier == p.key:
            pass  # carriers just slide along the boards

    def _keep_goalie_home(self, p: Player) -> None:
        """Goalies stay in their own end (between the boards and their blue line)."""
        if p.team == "Red":
            p.x = max(CONFIG.GOAL_LINE_LEFT - 25, min(CONFIG.BLUE_LINE_LEFT - 60, p.x))
        else:
            p.x = min(CONFIG.GOAL_LINE_RIGHT + 25, max(CONFIG.BLUE_LINE_RIGHT + 60, p.x))

    def separate_players(self) -> None:
        players = list(self.sm.state.players.values())
        for i in range(len(players)):
            a = players[i]
            for j in range(i + 1, len(players)):
                b = players[j]
                min_d = a.radius + b.radius
                d = s_dist(a.x, a.y, b.x, b.y)
                if 0 < d < min_d:
                    overlap = min_d - d
                    # goalies hold their ground in the crease; skaters bounce off them
                    share_a = 0.15 if a.is_goalie and not b.is_goalie else 0.85 if b.is_goalie and not a.is_goalie else 0.5
                    nx, ny = (b.x - a.x) / d, (b.y - a.y) / d
                    a.x -= nx * overlap * share_a
                    a.y -= ny * overlap * share_a
                    b.x += nx * overlap * (1 - share_a)
                    b.y += ny * overlap * (1 - share_a)
                    if a.team != b.team:
                        # bodies in contact slow each other down (no bulldozing)
                        a.vx *= 0.88
                        a.vy *= 0.88
                        b.vx *= 0.88
                        b.vy *= 0.88

    # -------------------------------------------------------------- boards
    @staticmethod
    def board_collision(obj, radius: float, restitution: float = CONFIG.BOARD_RESTITUTION) -> bool:
        """Keep a circle inside the rounded rink; reflect its velocity. Returns True on contact."""
        W, H, R = CONFIG.WIDTH, CONFIG.HEIGHT, CONFIG.CORNER_RADIUS
        hit = False
        cx = min(max(obj.x, R), W - R)
        cy = min(max(obj.y, R), H - R)
        in_corner = (obj.x < R or obj.x > W - R) and (obj.y < R or obj.y > H - R)
        if in_corner:
            dx, dy = obj.x - cx, obj.y - cy
            d = math.hypot(dx, dy)
            limit = R - radius
            if d > limit and d > 0:
                nx, ny = dx / d, dy / d
                obj.x, obj.y = cx + nx * limit, cy + ny * limit
                vn = obj.vx * nx + obj.vy * ny
                if vn > 0:
                    obj.vx -= (1 + restitution) * vn * nx
                    obj.vy -= (1 + restitution) * vn * ny
                hit = True
            return hit
        if obj.x < radius:
            obj.x, obj.vx, hit = radius, abs(obj.vx) * restitution, True
        elif obj.x > W - radius:
            obj.x, obj.vx, hit = W - radius, -abs(obj.vx) * restitution, True
        if obj.y < radius:
            obj.y, obj.vy, hit = radius, abs(obj.vy) * restitution, True
        elif obj.y > H - radius:
            obj.y, obj.vy, hit = H - radius, -abs(obj.vy) * restitution, True
        return hit

    # ---------------------------------------------------------------- puck
    def update_puck(self, dt: float) -> None:
        s = self.sm.state
        puck = s.puck

        if puck.carrier:
            carrier = s.players.get(puck.carrier)
            if carrier is None:
                puck.carrier = None
            else:
                self._carry(carrier, dt)
                return

        puck.vx *= CONFIG.PUCK_FRICTION
        puck.vy *= CONFIG.PUCK_FRICTION
        speed = math.hypot(puck.vx, puck.vy)
        if speed > CONFIG.MAX_PUCK_SPEED:
            puck.vx, puck.vy = puck.vx / speed * CONFIG.MAX_PUCK_SPEED, puck.vy / speed * CONFIG.MAX_PUCK_SPEED
            speed = CONFIG.MAX_PUCK_SPEED
        if speed < 0.02:
            puck.vx = puck.vy = 0.0
        if not (math.isfinite(puck.x) and math.isfinite(puck.y)):
            self.sm.faceoff("center")
            return

        # Sub-steps of <= 5 px so a 25 px/tick slapshot cannot tunnel through a goalie
        steps = max(1, math.ceil(speed / 5.0))
        for _ in range(steps):
            prev_x, prev_y = puck.x, puck.y
            puck.x += puck.vx / steps
            puck.y += puck.vy / steps
            if self.check_goal(prev_x, prev_y):
                return
            self.net_frame_collision(prev_x, prev_y)
            self.board_collision(puck, CONFIG.PUCK_RADIUS)
            self.player_contacts()
            if puck.carrier is not None or s.phase != Phase.PLAYING:
                return

    def _carry(self, p: Player, dt: float) -> None:
        s = self.sm.state
        puck = s.puck
        speed = math.hypot(p.vx, p.vy)
        if speed > 0.6:
            fx, fy = p.vx / speed, p.vy / speed
        else:  # face the net you attack
            net = attacked_net(p.team)
            d = s_dist(p.x, p.y, net["x"], net["y"]) or 1.0
            fx, fy = (net["x"] - p.x) / d, (net["y"] - p.y) / d
        puck.x = p.x + fx * (p.radius + 4)
        puck.y = p.y + fy * (p.radius + 4)
        puck.vx, puck.vy = p.vx, p.vy
        puck.last_touch, puck.last_touch_team = p.key, p.team
        if p.is_goalie:
            s.goalie_hold += dt
            if s.goalie_hold > CONFIG.GOALIE_FREEZE_LIMIT:
                self.sm.log_event("whistle", team=p.team, player=p.key)
                p.cooldown_until = s.sim_time + 1.0
                side = "red" if p.team == "Red" else "blue"
                spot = f"{side}_top" if puck.y < CONFIG.CENTER_Y else f"{side}_bottom"
                self.sm.faceoff(spot)
        else:
            s.goalie_hold = 0.0

    def player_contacts(self) -> None:
        """Saves, blocks, deflections and gathering a loose puck."""
        s = self.sm.state
        puck = s.puck
        speed = math.hypot(puck.vx, puck.vy)
        best: Optional[Player] = None
        best_d = 1e9
        for p in s.players.values():
            d = s_dist(p.x, p.y, puck.x, puck.y)
            if p.is_goalie and d < p.radius + CONFIG.PUCK_RADIUS:
                self._goalie_touch(p)
                return
            if d < best_d:
                best, best_d = p, d
        if best is None or best.is_goalie:
            return
        p = best
        if s.sim_time < p.cooldown_until:
            return
        if speed > CONFIG.PICKUP_MAX_SPEED:
            # too hot to handle: deflect off the skater's body
            if best_d < p.radius + CONFIG.PUCK_RADIUS:
                nx, ny = (puck.x - p.x) / (best_d or 1), (puck.y - p.y) / (best_d or 1)
                vn = puck.vx * nx + puck.vy * ny
                if vn < 0:
                    puck.vx -= 2 * vn * nx
                    puck.vy -= 2 * vn * ny
                    puck.vx *= 0.45
                    puck.vy *= 0.45
                    puck.x = p.x + nx * (p.radius + CONFIG.PUCK_RADIUS + 1)
                    puck.y = p.y + ny * (p.radius + CONFIG.PUCK_RADIUS + 1)
                    self._maybe_block(p)
                    puck.last_touch, puck.last_touch_team = p.key, p.team
                    s.last_touch_by_team[p.team] = p.key
            return
        if best_d < CONFIG.PICKUP_RANGE:
            self._gain_possession(p)

    def _goalie_touch(self, g: Player) -> None:
        s = self.sm.state
        shot = s.pending_shot
        if shot and shot["team"] != g.team:
            g.stats["saves"] += 1
            self.sm.log_event("save", team=g.team, player=g.key, other=self.sm.name_of(shot["shooter"]))
            s.pending_shot = None
        self._gain_possession(g, log_turnover=False)

    def _maybe_block(self, p: Player) -> None:
        s = self.sm.state
        shot = s.pending_shot
        if shot and shot["team"] != p.team and s.sim_time - shot["t"] < 1.2:
            p.stats["blocks"] += 1
            self.sm.log_event("block", team=p.team, player=p.key, other=self.sm.name_of(shot["shooter"]))
            s.pending_shot = None

    def _gain_possession(self, p: Player, log_turnover: bool = True) -> None:
        s = self.sm.state
        puck = s.puck
        prev_key, prev_team = puck.last_touch, puck.last_touch_team
        if s.pending_shot and s.pending_shot["team"] != p.team and not p.is_goalie:
            self._maybe_block(p)
        if prev_key and prev_team and prev_team != p.team and log_turnover and prev_key in s.players:
            prev = s.players[prev_key]
            # only a turnover if the previous team controlled it (a missed shot is not one)
            if puck.released_as != "shot":
                prev.stats["turnovers"] += 1
                self.sm.log_event("turnover", team=prev_team, player=prev_key, other=p.display_name,
                                  zone=_zone_name(puck.x, prev_team))
        puck.carrier = p.key
        puck.vx = puck.vy = 0.0
        puck.last_touch, puck.last_touch_team = p.key, p.team
        puck.released_as = None
        if s.pending_shot and s.pending_shot["team"] == p.team:
            s.pending_shot = None  # own rebound: shot is over
        _touch_chain(s, p)

    # ----------------------------------------------------------------- nets
    def check_goal(self, prev_x: float, prev_y: float) -> bool:
        """Puck crossing a goal line between the posts, travelling into the net."""
        s = self.sm.state
        puck = s.puck
        lo, hi = CONFIG.CENTER_Y - CONFIG.NET_HALF_WIDTH, CONFIG.CENTER_Y + CONFIG.NET_HALF_WIDTH
        for line, scoring_team, inward in (
            (CONFIG.GOAL_LINE_LEFT, "Blue", -1),   # left net is Red's -> Blue scores
            (CONFIG.GOAL_LINE_RIGHT, "Red", +1),
        ):
            crossed = (prev_x - line) * inward < 0 <= (puck.x - line) * inward
            if not crossed:
                continue
            t = (line - prev_x) / ((puck.x - prev_x) or 1e-9)
            y_at = prev_y + t * (puck.y - prev_y)
            if lo <= y_at <= hi:
                self._score(scoring_team)
                return True
        return False

    def net_frame_collision(self, prev_x: float, prev_y: float) -> None:
        """Bounce the puck off the back and sides of the nets."""
        puck = self.sm.state.puck
        lo, hi = CONFIG.CENTER_Y - CONFIG.NET_HALF_WIDTH, CONFIG.CENTER_Y + CONFIG.NET_HALF_WIDTH
        for line, outward in ((CONFIG.GOAL_LINE_LEFT, -1), (CONFIG.GOAL_LINE_RIGHT, +1)):
            back = line + outward * CONFIG.NET_DEPTH
            x_min, x_max = min(line, back), max(line, back)
            inside = x_min <= puck.x <= x_max and lo - CONFIG.PUCK_RADIUS <= puck.y <= hi + CONFIG.PUCK_RADIUS
            if not inside:
                continue
            if not (x_min <= prev_x <= x_max):
                # came in from behind the net
                puck.x = prev_x
                puck.vx = -puck.vx * 0.6
            else:
                puck.y = prev_y
                puck.vy = -puck.vy * 0.6

    def _score(self, team: str) -> None:
        s = self.sm.state
        puck = s.puck
        s.score[team] += 1
        # credit the scoring team's last player to touch it (also on deflections off opponents)
        shooter_key = puck.last_touch if puck.last_touch_team == team else s.last_touch_by_team.get(team)
        location = (s.pending_shot or {}).get("location", "a scramble")
        assists: list[str] = []
        if shooter_key and shooter_key in s.players:
            s.players[shooter_key].stats["goals"] += 1
            chain = [k for k in s.possession_chain if k != shooter_key and k in s.players
                     and s.players[k].team == team]
            for k in reversed(chain[-2:]):
                s.players[k].stats["assists"] += 1
                assists.append(s.players[k].display_name)
        self.sm.log_event(
            "goal", team=team, player=shooter_key or "", location=location,
            assists=assists, score=dict(s.score),
        )
        self.sm.set_banner(f"GOAL {team.upper()}!", CONFIG.GOAL_PAUSE)
        puck.vx = puck.vy = 0.0
        puck.carrier = None
        s.pending_shot = None
        s.phase = Phase.GOAL
        s.pause_remaining = CONFIG.GOAL_PAUSE
        if self.on_goal:
            try:
                self.on_goal()
            except Exception:
                pass

    def _after_goal_pause(self) -> None:
        s = self.sm.state
        s.phase = Phase.PLAYING
        self.sm.reset_positions()
        self.sm.faceoff("center")
        if s.clock <= 0:
            self._end_period()

    def resolve_stale_shot(self) -> None:
        s = self.sm.state
        shot = s.pending_shot
        if shot and s.sim_time - shot["t"] > 2.5:
            self.sm.log_event("miss", team=shot["team"], player=shot["shooter"], location=shot["location"])
            s.pending_shot = None

    # ---------------------------------------------------------- game clock
    def _end_period(self) -> None:
        s = self.sm.state
        self.sm.log_event("period_end", period=s.period, score_text=self.sm.score_text())
        if s.period < CONFIG.PERIODS:
            s.phase = Phase.INTERMISSION
            s.pause_remaining = CONFIG.INTERMISSION
            self.sm.set_banner(f"END OF PERIOD {s.period}", CONFIG.INTERMISSION)
        else:
            s.phase = Phase.FINAL
            self.sm.log_event("game_end", score_text=self.sm.score_text())
            self.sm.set_banner("FINAL", 10.0)
        s.puck.carrier = None
        s.puck.vx = s.puck.vy = 0.0


def _zone_name(x: float, team: str) -> str:
    from rink.commentary import zone_for
    return zone_for(x, team)

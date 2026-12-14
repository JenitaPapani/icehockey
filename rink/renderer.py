"""PyGame renderer for The Rink (main thread, 30 FPS).

Draws the ice, lines, circles, creases and nets, the skaters, the puck and a
HUD with score, period, clock, shots on goal and the server's LAN IP.
SPACE starts the game (or resumes from intermission / starts a new game).
"""

from __future__ import annotations

import math
import time

import pygame
import pygame.gfxdraw

from rink.config import CONFIG, FACEOFF_DOTS
from rink.state import Phase, StateManager

ICE = (244, 248, 251)
BOARDS = (255, 209, 102)
RED_LINE = (200, 16, 46)
BLUE_LINE = (29, 78, 216)
CREASE = (150, 200, 255)
HUD_BG = (13, 27, 42)
TEXT = (224, 230, 237)
TEAM_COLOURS = {"Red": (214, 40, 40), "Blue": (37, 99, 235)}


class Renderer:
    def __init__(self, state_manager: StateManager, local_ip: str = "127.0.0.1") -> None:
        self.sm = state_manager
        self.local_ip = local_ip
        self.width = int(CONFIG.WIDTH)
        self.height = int(CONFIG.HEIGHT) + CONFIG.HUD_HEIGHT
        self._ice: pygame.Surface | None = None
        self.screen: pygame.Surface | None = None

    # ------------------------------------------------------------------ setup
    def init_display(self) -> None:
        pygame.init()
        self.screen = pygame.display.set_mode((self.width, self.height))
        pygame.display.set_caption("The Rink - Agentic Ice Hockey")
        self.font = pygame.font.SysFont("arial", 15)
        self.font_bold = pygame.font.SysFont("arial", 26, bold=True)
        self.font_banner = pygame.font.SysFont("arial", 64, bold=True)
        self._ice = self._draw_static_ice()

    def _rounded_rect_mask(self) -> pygame.Surface:
        surf = pygame.Surface((int(CONFIG.WIDTH), int(CONFIG.HEIGHT)), pygame.SRCALPHA)
        pygame.draw.rect(surf, (255, 255, 255, 255), surf.get_rect(), border_radius=int(CONFIG.CORNER_RADIUS))
        return surf

    def _draw_static_ice(self) -> pygame.Surface:
        """Everything that never moves is drawn once."""
        W, H = int(CONFIG.WIDTH), int(CONFIG.HEIGHT)
        ice = pygame.Surface((W, H), pygame.SRCALPHA)
        ice.fill(ICE)
        # lines
        pygame.draw.rect(ice, RED_LINE, (int(CONFIG.CENTER_X) - 3, 0, 6, H))
        for x in (CONFIG.BLUE_LINE_LEFT, CONFIG.BLUE_LINE_RIGHT):
            pygame.draw.rect(ice, BLUE_LINE, (int(x) - 4, 0, 8, H))
        for x in (CONFIG.GOAL_LINE_LEFT, CONFIG.GOAL_LINE_RIGHT):
            pygame.draw.rect(ice, RED_LINE, (int(x) - 1, 0, 3, H))
        # circles
        cx, cy = int(CONFIG.CENTER_X), int(CONFIG.CENTER_Y)
        pygame.gfxdraw.aacircle(ice, cx, cy, 60, BLUE_LINE)
        pygame.gfxdraw.aacircle(ice, cx, cy, 59, BLUE_LINE)
        pygame.draw.circle(ice, BLUE_LINE, (cx, cy), 5)
        for name, (x, y) in FACEOFF_DOTS.items():
            if name == "center":
                continue
            pygame.gfxdraw.aacircle(ice, int(x), int(y), 60, RED_LINE)
            pygame.gfxdraw.aacircle(ice, int(x), int(y), 59, RED_LINE)
            pygame.draw.circle(ice, RED_LINE, (int(x), int(y)), 6)
        # creases
        r = int(CONFIG.CREASE_RADIUS)
        for x, start, end in ((CONFIG.GOAL_LINE_LEFT, -math.pi / 2, math.pi / 2),
                              (CONFIG.GOAL_LINE_RIGHT, math.pi / 2, 3 * math.pi / 2)):
            pts = [(x, cy)] + [
                (x + r * math.cos(a), cy + r * math.sin(a))
                for a in [start + (end - start) * i / 24 for i in range(25)]
            ]
            pygame.draw.polygon(ice, CREASE, pts)
        # nets
        nh, nd = int(CONFIG.NET_HALF_WIDTH), int(CONFIG.NET_DEPTH)
        pygame.draw.rect(ice, (60, 60, 60), (int(CONFIG.GOAL_LINE_LEFT) - nd, cy - nh, nd, 2 * nh), 3)
        pygame.draw.rect(ice, (60, 60, 60), (int(CONFIG.GOAL_LINE_RIGHT), cy - nh, nd, 2 * nh), 3)
        # clip to the rounded boards
        ice.blit(self._rounded_rect_mask(), (0, 0), special_flags=pygame.BLEND_RGBA_MIN)
        pygame.draw.rect(ice, BOARDS, ice.get_rect(), width=5, border_radius=int(CONFIG.CORNER_RADIUS))
        return ice

    # ------------------------------------------------------------------ loop
    def run(self) -> None:
        self.init_display()
        clock = pygame.time.Clock()
        running = True
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN and event.key == pygame.K_SPACE:
                    if self.sm.acquire():
                        try:
                            self.sm.start_game()
                        finally:
                            self.sm.release()
            self.draw_frame()
            pygame.display.flip()
            clock.tick(CONFIG.RENDER_FPS)
        pygame.quit()

    def draw_frame(self) -> None:
        snap = self.sm.read_snapshot()
        banner = self.sm.state.banner
        scr = self.screen
        scr.fill(HUD_BG)
        oy = CONFIG.HUD_HEIGHT
        scr.blit(self._ice, (0, oy))

        for p in snap["players"].values():
            colour = TEAM_COLOURS.get(p["team"], (120, 120, 120))
            r = int(CONFIG.GOALIE_RADIUS if p["position"] == "Goalie" else CONFIG.PLAYER_RADIUS)
            x, y = int(p["x"]), int(p["y"]) + oy
            pygame.gfxdraw.filled_circle(scr, x, y, r, colour)
            pygame.gfxdraw.aacircle(scr, x, y, r, colour)
            if p["has_puck"]:
                pygame.gfxdraw.aacircle(scr, x, y, r + 3, (20, 20, 20))
                pygame.gfxdraw.aacircle(scr, x, y, r + 2, (20, 20, 20))
            letter = self.font.render(p["position"][0], True, (255, 255, 255))
            scr.blit(letter, letter.get_rect(center=(x, y)))
            label = self.font.render(p["name"], True, (30, 30, 30))
            scr.blit(label, label.get_rect(center=(x, y - r - 10)))

        puck = snap["puck"]
        px, py = int(puck["x"]), int(puck["y"]) + oy
        pygame.gfxdraw.filled_circle(scr, px, py, int(CONFIG.PUCK_RADIUS), (15, 15, 15))
        pygame.gfxdraw.aacircle(scr, px, py, int(CONFIG.PUCK_RADIUS), (15, 15, 15))

        self._draw_hud(snap)
        if banner:
            text = self.font_banner.render(banner, True, (200, 16, 46))
            shadow = self.font_banner.render(banner, True, (255, 255, 255))
            rect = text.get_rect(center=(self.width // 2, oy + 120))
            scr.blit(shadow, rect.move(3, 3))
            scr.blit(text, rect)
        if snap["match_state"] == "Waiting":
            hint = self.font_bold.render("Press SPACE to drop the puck", True, (40, 40, 40))
            scr.blit(hint, hint.get_rect(center=(self.width // 2, oy + CONFIG.HEIGHT - 40)))

    def _draw_hud(self, snap: dict) -> None:
        m, s = divmod(int(snap["clock"]), 60)
        score = snap["score"]
        left = self.font_bold.render(f"RED {score['Red']}", True, TEAM_COLOURS["Red"])
        right = self.font_bold.render(f"{score['Blue']} BLUE", True, (107, 168, 255))
        mid = self.font_bold.render(f"P{snap['period']}  {m}:{s:02d}", True, TEXT)
        self.screen.blit(left, (20, 12))
        self.screen.blit(mid, mid.get_rect(center=(self.width // 2 - 140, 28)))
        self.screen.blit(right, (190, 12))
        info = self.font.render(
            f"{snap['match_state']}  |  SOG {snap['shots']['Red']}-{snap['shots']['Blue']}  |  IP: {self.local_ip}:{CONFIG.PORT}",
            True, TEXT,
        )
        self.screen.blit(info, (self.width // 2 - 40, 8))
        last = self.font.render(snap.get("last_event", "")[:110], True, (159, 179, 200))
        self.screen.blit(last, (self.width // 2 - 40, 30))

    def save_screenshot(self, path: str) -> None:
        """Render one frame off-screen and save it (used by tests / headless docs)."""
        if self.screen is None:
            self.init_display()
        self.draw_frame()
        pygame.image.save(self.screen, path)


def goal_horn():
    """Synthesise a short goal horn (no audio files needed). Returns a Sound or None."""
    try:
        import array
        if not pygame.mixer.get_init():
            pygame.mixer.init(frequency=22050, size=-16, channels=1)
        freq, channels = pygame.mixer.get_init()[0], pygame.mixer.get_init()[2]
        n = int(freq * 1.2)
        buf = array.array("h")
        for i in range(n):
            t = i / freq
            env = min(1.0, t * 20) * min(1.0, (1.2 - t) * 6)
            v = (math.sin(2 * math.pi * 220 * t) * 0.6 + math.sin(2 * math.pi * 277 * t) * 0.4)
            sample = int(9000 * env * (1 if v > 0 else -1) * min(1.0, abs(v) * 1.6))
            for _ in range(channels):
                buf.append(sample)
        return pygame.mixer.Sound(buffer=buf.tobytes())
    except Exception:
        return None


def play_horn_factory():
    sound = goal_horn()
    last = [0.0]

    def play() -> None:
        if sound is not None and time.time() - last[0] > 1.0:
            last[0] = time.time()
            sound.play()

    return play

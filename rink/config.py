"""Configuration for The Rink (game server).

All distances are in rink pixels. The rink coordinate system has its origin
at the top-left corner of the ice: x grows to the right (0..1200) and y grows
downwards (0..600). The HUD in the PyGame window is drawn *above* the ice and
is not part of the coordinate system, so agents never need to subtract it.
"""

import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))
load_dotenv()  # also allow a project-level .env


def _f(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except ValueError:
        return float(default)


@dataclass(frozen=True)
class RinkConfig:
    # --- Network -----------------------------------------------------------
    HOST: str = os.getenv("RINK_HOST", "0.0.0.0")
    PORT: int = int(os.getenv("RINK_PORT", "8000"))

    # --- Rink geometry -------------------------------------------------------
    WIDTH: float = 1200.0
    HEIGHT: float = 600.0
    CORNER_RADIUS: float = 120.0
    HUD_HEIGHT: int = 56                 # window only, not ice coordinates

    GOAL_LINE_LEFT: float = 90.0         # Red defends the LEFT net
    GOAL_LINE_RIGHT: float = 1110.0      # Blue defends the RIGHT net
    BLUE_LINE_LEFT: float = 450.0
    BLUE_LINE_RIGHT: float = 750.0
    CENTER_X: float = 600.0
    CENTER_Y: float = 300.0
    NET_HALF_WIDTH: float = 32.0         # goal mouth = CENTER_Y +/- this
    NET_DEPTH: float = 26.0
    CREASE_RADIUS: float = 52.0

    # --- Skaters ---------------------------------------------------------------
    PLAYER_RADIUS: float = 13.0
    GOALIE_RADIUS: float = 20.0
    SKATE_ACCEL: float = 0.32            # px / tick^2
    MAX_SKATE_SPEED: float = 5.2         # px / tick  (~310 px/s)
    MAX_GOALIE_SPEED: float = 3.6
    GLIDE_FRICTION: float = 0.965        # applied when no skate command is active
    ACTION_TTL: float = _f("ACTION_TTL", 2.5)  # seconds a skate command persists

    # --- Puck ----------------------------------------------------------------
    PUCK_RADIUS: float = 5.0
    PUCK_FRICTION: float = 0.991         # ice is slippery
    MAX_PUCK_SPEED: float = 30.0
    BOARD_RESTITUTION: float = 0.75
    PICKUP_RANGE: float = 20.0
    PICKUP_MAX_SPEED: float = 17.0       # faster pucks cannot be gathered by skaters
    CARRY_OFFSET: float = 15.0
    SHOT_MIN_SPEED: float = 13.0
    SHOT_MAX_SPEED: float = 26.0
    PASS_SPEED: float = 14.0
    SHOOT_RANGE: float = 22.0            # must be carrying (or touching) the puck
    CHECK_RANGE: float = 34.0
    CHECK_COOLDOWN: float = 0.9          # seconds the checked skater cannot pick up
    RELEASE_COOLDOWN: float = 0.35       # shooter/passer cannot instantly re-gather
    GOALIE_FREEZE_LIMIT: float = 3.0     # seconds before a held puck causes a faceoff

    # --- Game flow ---------------------------------------------------------------
    PERIODS: int = int(os.getenv("PERIODS", "3"))
    PERIOD_LENGTH: float = _f("PERIOD_LENGTH", 60.0)
    INTERMISSION: float = _f("INTERMISSION", 5.0)
    GOAL_PAUSE: float = 2.5
    TICK_RATE: int = 60
    RENDER_FPS: int = 30
    LOCK_TIMEOUT: float = 5.0
    MAX_EVENTS: int = 2000

    TEAMS: tuple = ("Red", "Blue")
    POSITIONS: tuple = ("Goalie", "Defense", "Center", "Wing")


CONFIG = RinkConfig()


def defended_net(team: str) -> dict:
    """Centre of the net a team defends (Red: left, Blue: right)."""
    x = CONFIG.GOAL_LINE_LEFT if team == "Red" else CONFIG.GOAL_LINE_RIGHT
    return {"x": x, "y": CONFIG.CENTER_Y}


def attacked_net(team: str) -> dict:
    """Centre of the net a team shoots at."""
    return defended_net("Blue" if team == "Red" else "Red")


# Faceoff spots and default positions ----------------------------------------
FACEOFF_DOTS = {
    "center": (600.0, 300.0),
    "red_top": (240.0, 170.0),
    "red_bottom": (240.0, 430.0),
    "blue_top": (960.0, 170.0),
    "blue_bottom": (960.0, 430.0),
}

# 3-on-3 + goalie (the NHL overtime format) keeps LLM call volume sane.
# Red defends the left net; Blue mirrors on the right.
DEFAULT_POSITIONS = {
    "Red": {
        "Goalie": (112.0, 300.0),
        "Defense": (380.0, 300.0),
        "Center": (560.0, 300.0),
        "Wing": (520.0, 170.0),
    },
    "Blue": {
        "Goalie": (1088.0, 300.0),
        "Defense": (820.0, 300.0),
        "Center": (640.0, 300.0),
        "Wing": (680.0, 430.0),
    },
}

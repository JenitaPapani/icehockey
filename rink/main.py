"""Start The Rink: API thread + physics thread + PyGame window (main thread).

    python -m rink.main                 # window; press SPACE to drop the puck
    python -m rink.main --headless      # no window; start with POST /api/control/start
    python -m rink.main --headless --autostart
"""

from __future__ import annotations

import argparse
import logging
import os
import socket
import threading
import time

import uvicorn

from rink import api
from rink.config import CONFIG
from rink.physics import PhysicsEngine
from rink.state import StateManager

logging.basicConfig(
    filename=os.path.join(os.path.dirname(__file__), "rink.log"),
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
log = logging.getLogger("rink")


def detect_local_ip() -> str:
    """LAN IP other machines can use to reach this server."""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            s.connect(("10.255.255.255", 1))  # no packet is sent
            return s.getsockname()[0]
        finally:
            s.close()
    except Exception:
        return "127.0.0.1"


def main() -> None:
    parser = argparse.ArgumentParser(description="The Rink - agentic ice hockey server")
    parser.add_argument("--headless", action="store_true", help="run without the PyGame window")
    parser.add_argument("--autostart", action="store_true", help="drop the puck immediately")
    parser.add_argument("--port", type=int, default=CONFIG.PORT)
    args = parser.parse_args()

    ip = detect_local_ip()
    sm = StateManager()
    api.state_manager = sm

    on_goal = None
    if not args.headless:
        try:
            import pygame
            pygame.mixer.init()
            from rink.renderer import play_horn_factory
            on_goal = play_horn_factory()
        except Exception as e:  # audio is optional
            log.warning("Audio disabled: %s", e)

    physics = PhysicsEngine(sm, on_goal=on_goal)
    threading.Thread(target=physics.run, daemon=True, name="physics").start()

    def serve() -> None:
        try:
            uvicorn.run(api.app, host=CONFIG.HOST, port=args.port, log_level="warning")
        except OSError as e:
            print(f"ERROR: cannot bind port {args.port}: {e}")
            os._exit(1)

    threading.Thread(target=serve, daemon=True, name="api").start()

    print("=" * 60)
    print(" THE RINK - agentic ice hockey")
    print(f" Agents connect to:  http://{ip}:{args.port}/api/state")
    print(f" Scoreboard:         http://{ip}:{args.port}/scoreboard")
    print(f" Live viewer:        http://{ip}:{args.port}/rink")
    print("=" * 60)
    log.info("Rink starting on %s:%s (LAN IP %s)", CONFIG.HOST, args.port, ip)

    if args.autostart:
        time.sleep(0.5)
        if sm.acquire():
            try:
                sm.start_game()
            finally:
                sm.release()

    if args.headless:
        print("Headless mode. Start the game with:  curl -X POST http://localhost:%d/api/control/start" % args.port)
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            pass
    else:
        from rink.renderer import Renderer
        try:
            Renderer(sm, local_ip=ip).run()
        finally:
            physics.stop()
    print("The Rink is closed. Goodbye!")


if __name__ == "__main__":
    main()

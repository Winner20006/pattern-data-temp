"""
inference.py
------------
Run with:   python3.12 inference.py

What this does automatically:
  1. Starts recording/gsi_recorder.py in the background (port 3000)
  2. Loads your RL model if one exists, otherwise falls back to a
     heuristic policy so the HUD still works while GSI is connected
  3. Optionally runs YOLO screen detection if weights are present
  4. Shows a live overlay HUD — double-click to close it

Options:
  --model    path to trained .zip  (default: rl/models/attacker_ppo_final)
  --yolo     path to YOLO .pt      (default: cs2_yolo_model/weights/best.pt)
  --no-overlay   run without the GUI window
  --hz       inference rate in Hz  (default: 10)
  --gsi-port port the GSI server listens on (default: 3000)
"""
from __future__ import annotations

import argparse
import queue
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Optional

import numpy as np
import requests

# ── make sure local rl/ package is importable ────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))

from rl.observation import encode_state
from rl.actions import Action, get_action_mask, NUM_ACTIONS

# ── constants ─────────────────────────────────────────────────────────────────
DEFAULT_YOLO  = "cs2_yolo_model/weights/best.pt"
DEFAULT_MODEL = "rl/models/attacker_ppo_final"
GSI_PORT      = 3000
CONF_THRESH   = 0.35
TARGET_HZ     = 10

ACTION_META = {
    Action.MOVE_FORWARD: ("MOVE FORWARD",  "#00d4ff", "Move toward the objective"),
    Action.MOVE_BACK:    ("MOVE BACK",     "#6b7280", "Retreat"),
    Action.STRAFE_LEFT:  ("STRAFE LEFT",   "#00d4ff", "Side-step left"),
    Action.STRAFE_RIGHT: ("STRAFE RIGHT",  "#00d4ff", "Side-step right"),
    Action.CROUCH_HOLD:  ("CROUCH HOLD",   "#fbbf24", "Hold a low angle"),
    Action.PEEK_CORNER:  ("PEEK CORNER",   "#fbbf24", "Peek around corner"),
    Action.ENGAGE_ENEMY: ("ENGAGE ENEMY",  "#ff4466", "Shoot the visible enemy"),
    Action.REPOSITION:   ("REPOSITION",    "#c084fc", "Change position"),
    Action.THROW_SMOKE:  ("THROW SMOKE",   "#6b7280", "Deploy smoke grenade"),
    Action.THROW_FLASH:  ("THROW FLASH",   "#fbbf24", "Throw flashbang"),
    Action.THROW_HE:     ("THROW HE",      "#ff8c00", "Throw HE grenade"),
    Action.PLANT_BOMB:   ("PLANT BOMB",    "#00ff88", "Plant the bomb NOW"),
    Action.RUSH_SITE:    ("RUSH SITE",     "#ff4466", "Fast push the bombsite"),
    Action.HOLD_ANGLE:   ("HOLD ANGLE",    "#fbbf24", "Hold a defensive angle"),
}

_WEAPON_MAP = {
    "ak47": "rifle",  "m4a1": "rifle",  "m4a1_silencer": "rifle", "m4a4": "rifle",
    "sg553": "rifle", "aug": "rifle",   "famas": "rifle",  "galil": "rifle",
    "awp": "sniper",  "ssg08": "sniper", "g3sg1": "sniper", "scar20": "sniper",
    "glock": "pistol", "usp_silencer": "pistol", "p250": "pistol",
    "deagle": "pistol", "cz75": "pistol", "tec9": "pistol", "fiveseven": "pistol",
    "dualberettas": "pistol", "revolver": "pistol",
    "knife": "knife",
}


# ═════════════════════════════════════════════════════════════════════════════
# Heuristic fallback policy (used when no trained model file is found)
# ═════════════════════════════════════════════════════════════════════════════
class HeuristicPolicy:
    """
    Simple rule-based policy that works without any trained weights.
    Gives sensible suggestions so the HUD is useful from day one.
    """
    def predict(self, obs: np.ndarray, action_masks: np.ndarray = None,
                deterministic: bool = True):
        # obs shape: (1, OBS_DIM)
        o = obs[0]

        # obs layout (see rl/observation.py):
        health    = o[4]          # 0-1
        alive     = o[6] > 0.5
        utility   = round(o[8] * 4)   # 0=none 1=smoke 2=flash 3=he
        n_enemies = o[57]         # 0-1 normalised
        enemy_vis = o[58] > 0.5
        bomb_det  = o[40] > 0.5
        bomb_plt  = o[42] > 0.5
        timer     = o[43]

        if not alive:
            action = int(Action.REPOSITION)
        elif bomb_plt:
            action = int(Action.HOLD_ANGLE)
        elif enemy_vis and health > 0.25:
            action = int(Action.ENGAGE_ENEMY)
        elif enemy_vis:
            action = int(Action.PEEK_CORNER)
        elif utility == 1:          # smoke available
            action = int(Action.THROW_SMOKE)
        elif utility == 2:          # flash available
            action = int(Action.THROW_FLASH)
        elif utility == 3:          # HE available
            action = int(Action.THROW_HE)
        elif bomb_det:
            action = int(Action.RUSH_SITE)
        else:
            action = int(Action.MOVE_FORWARD)

        # respect mask
        if action_masks is not None:
            mask = action_masks[0]
            if not mask[action]:
                valid = np.where(mask)[0]
                action = int(valid[0]) if len(valid) > 0 else 0

        return np.array([action]), None

    class policy:
        @staticmethod
        def get_distribution(*a, **kw):
            raise RuntimeError("no distribution for heuristic policy")


# ═════════════════════════════════════════════════════════════════════════════
# GSI server management
# ═════════════════════════════════════════════════════════════════════════════
def _port_open(port: int) -> bool:
    """Return True if something is already listening on port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.3)
        return s.connect_ex(("127.0.0.1", port)) == 0


def _start_gsi_server(port: int) -> Optional[subprocess.Popen]:
    """
    Launch recording/gsi_recorder.py in the background if port is free.
    Returns the Popen handle or None if server was already running.
    """
    if _port_open(port):
        print(f"[inference] GSI server already running on port {port}")
        return None

    recorder = Path(__file__).parent / "recording" / "gsi_recorder.py"
    if not recorder.exists():
        print(f"[inference] WARNING: {recorder} not found — cannot auto-start GSI server")
        print(f"[inference]          Start it manually: python recording/gsi_recorder.py")
        return None

    proc = subprocess.Popen(
        [sys.executable, str(recorder), "--port", str(port)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        bufsize=1,
        cwd=str(Path(__file__).parent),
    )

    # Stream GSI output with [GSI] prefix in a daemon thread
    def _stream():
        for line in iter(proc.stdout.readline, b""):
            txt = line.decode("utf-8", errors="replace").rstrip()
            if txt:
                print(f"\033[96m[GSI]\033[0m {txt}", flush=True)

    threading.Thread(target=_stream, daemon=True).start()

    # Wait up to 4 s for it to bind
    deadline = time.time() + 4.0
    while time.time() < deadline:
        if _port_open(port):
            print(f"[inference] GSI server started on port {port}")
            return proc
        time.sleep(0.15)

    print(f"[inference] WARNING: GSI server did not bind within 4 s — check recording/gsi_recorder.py")
    return proc


# ═════════════════════════════════════════════════════════════════════════════
# GSI reader
# ═════════════════════════════════════════════════════════════════════════════
class GSIReader:
    def __init__(self, port: int = GSI_PORT):
        self._base  = f"http://127.0.0.1:{port}"
        self._cache: dict = {}
        self._last  = 0.0

    def fetch(self) -> dict:
        try:
            r = requests.get(f"{self._base}/player", timeout=0.2)
            if r.ok:
                player = r.json()
                gmap   = requests.get(f"{self._base}/map",  timeout=0.2).json()
                bomb   = requests.get(f"{self._base}/bomb", timeout=0.2).json()
                self._cache = {"player": player, "map": gmap, "bomb": bomb}
                self._last  = time.time()
        except Exception:
            pass
        return self._cache

    @property
    def connected(self) -> bool:
        return (time.time() - self._last) < 3.0


# ═════════════════════════════════════════════════════════════════════════════
# YOLO detector
# ═════════════════════════════════════════════════════════════════════════════
class YOLODetector:
    def __init__(self, model_path: str, conf: float = CONF_THRESH):
        self._model = None
        self._conf  = conf
        if Path(model_path).exists():
            try:
                from ultralytics import YOLO
                self._model = YOLO(model_path)
                print(f"[inference] YOLO loaded  : {model_path}")
            except Exception as exc:
                print(f"[inference] YOLO load failed: {exc}")
        else:
            print(f"[inference] YOLO weights not found at {model_path!r} — vision disabled")

    def detect(self) -> list[dict]:
        if self._model is None:
            return []
        try:
            import cv2
            import mss
            with mss.mss() as sct:
                img   = np.array(sct.grab(sct.monitors[1]))
                frame = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
            h, w    = frame.shape[:2]
            results = self._model(frame, conf=self._conf, verbose=False)[0]
            dets = []
            for box in results.boxes:
                cls_id = int(box.cls[0])
                # classes: 0=none 1=ct_body 2=ct_head 3=t_body 4=t_head
                # We want T-side (enemy for CT player): cls 3 or 4
                if cls_id not in (3, 4):
                    continue
                c = float(box.conf[0])
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                dets.append({
                    "class":      "enemy",
                    "confidence": c,
                    "bbox_x":     (x1 + x2) / 2 / w,
                    "bbox_y":     (y1 + y2) / 2 / h,
                    "bbox_w":     (x2 - x1) / w,
                    "bbox_h":     (y2 - y1) / h,
                })
            return dets
        except Exception:
            return []


# ═════════════════════════════════════════════════════════════════════════════
# State builder
# ═════════════════════════════════════════════════════════════════════════════
def _weapon_cat(name: str) -> str:
    return _WEAPON_MAP.get(name.lower().replace("weapon_", ""), "rifle")


def _utility_from_weapons(weapons: dict) -> str:
    for w in weapons:
        c = w.lower().replace("weapon_", "")
        if c == "smokegrenade":              return "smoke"
        if c == "flashbang":                 return "flash"
        if c == "hegrenade":                 return "he"
        if c in ("molotov", "incgrenade"):   return "molotov"
    return "none"


def build_state(gsi: dict, detections: list, frame_id: int) -> dict:
    player_gsi = gsi.get("player", {})
    map_gsi    = gsi.get("map",    {})
    bomb_gsi   = gsi.get("bomb",   {})

    weapons     = player_gsi.get("weapons", {})
    active_name = next(
        (w for w, info in weapons.items()
         if isinstance(info, dict) and info.get("state") == "active"), ""
    )
    health = player_gsi.get("state", {}).get("health", 100)

    player = {
        "role":          "attacker",
        "position_x":   player_gsi.get("position", {}).get("x", 0) / 4096,
        "position_y":   player_gsi.get("position", {}).get("y", 0) / 4096,
        "crosshair_x":  player_gsi.get("forward",  {}).get("x", 0),
        "crosshair_y":  player_gsi.get("forward",  {}).get("y", 0),
        "health":       health,
        "armor":        player_gsi.get("state", {}).get("armor", 0),
        "alive":        health > 0,
        "weapon":       _weapon_cat(active_name),
        "utility_held": _utility_from_weapons(weapons),
    }

    enemies = [
        {
            "confidence":   d["confidence"],
            "bbox_x":       d["bbox_x"],
            "bbox_y":       d["bbox_y"],
            "bbox_w":       d.get("bbox_w", 0),
            "bbox_h":       d.get("bbox_h", 0),
            "distance_est": 1.0 - d["confidence"],
            "is_visible":   True,
        }
        for d in detections
    ]

    b_state   = bomb_gsi.get("state", "")
    b_planted = b_state in ("planted", "defusing")
    b_site    = bomb_gsi.get("position", "")
    if b_site not in ("A", "B"):
        b_site = "unknown"

    win_team = map_gsi.get("win_team", "")
    my_team  = player_gsi.get("team", "")

    return {
        "frame_id":       frame_id,
        "timestamp_sec":  time.time() % 60.0,
        "round_number":   map_gsi.get("round", 1),
        "map_name":       map_gsi.get("name", "de_dust2"),
        "player":         player,
        "enemies":        enemies,
        "bomb": {
            "detected":        bool(detections) or b_planted,
            "site":            b_site,
            "planted":         b_planted,
            "timer_remaining": bomb_gsi.get("countdown", -1),
        },
        "utility_active": {"smoke_count": 0, "flash_active": False, "fire_active": False},
        "game_events": {
            "kill_this_frame":   False,
            "death_this_frame":  not player["alive"],
            "assist_this_frame": False,
            "round_won":         bool(win_team and win_team == my_team),
            "round_lost":        bool(win_team and win_team != my_team),
        },
    }


# ═════════════════════════════════════════════════════════════════════════════
# Tkinter HUD overlay
# ═════════════════════════════════════════════════════════════════════════════
class HUD:
    W, H = 330, 200

    def __init__(self, q: queue.Queue):
        self._q    = q
        self._root = None
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        try:
            import tkinter as tk
        except ImportError:
            print("[inference] tkinter not available — overlay disabled")
            return

        root = tk.Tk()
        root.title("RL HUD")
        root.geometry(f"{self.W}x{self.H}+20+20")
        root.attributes("-topmost", True)
        root.attributes("-alpha", 0.88)
        root.configure(bg="#0f1117")
        root.resizable(False, False)
        root.overrideredirect(True)

        self._lbl_header = tk.Label(root, text="○ GSI — connecting…",
                                    font=("Courier", 9, "bold"),
                                    fg="#6b7280", bg="#0f1117")
        self._lbl_header.pack(pady=(6, 0))

        self._lbl_action = tk.Label(root, text="—",
                                    font=("Courier", 18, "bold"),
                                    fg="#00d4ff", bg="#0f1117",
                                    wraplength=self.W - 20)
        self._lbl_action.pack(pady=4)

        self._lbl_desc   = tk.Label(root, text="",
                                    font=("Courier", 9),
                                    fg="#94a3b8", bg="#0f1117",
                                    wraplength=self.W - 20)
        self._lbl_desc.pack()

        self._lbl_info   = tk.Label(root, text="",
                                    font=("Courier", 8),
                                    fg="#6b7280", bg="#0f1117")
        self._lbl_info.pack(pady=(2, 0))

        self._lbl_status = tk.Label(root, text="waiting for CS2…",
                                    font=("Courier", 8),
                                    fg="#6b7280", bg="#0f1117")
        self._lbl_status.pack(pady=(4, 0))

        self._lbl_mode   = tk.Label(root, text="",
                                    font=("Courier", 7),
                                    fg="#374151", bg="#0f1117")
        self._lbl_mode.pack(pady=(2, 0))

        # drag support
        self._dx = self._dy = 0
        root.bind("<ButtonPress-1>",
                  lambda e: (setattr(self, "_dx", e.x), setattr(self, "_dy", e.y)))
        root.bind("<B1-Motion>",
                  lambda e: root.geometry(
                      f"+{root.winfo_x()+e.x-self._dx}+{root.winfo_y()+e.y-self._dy}"))
        root.bind("<Double-Button-1>", lambda e: root.destroy())

        self._root = root
        root.after(50, self._poll)
        root.mainloop()

    def _poll(self):
        try:
            d = self._q.get_nowait()
            action  = d["action"]
            meta    = ACTION_META.get(action, (str(action), "#ffffff", ""))
            label, colour, desc = meta

            gsi_ok = d["gsi_ok"]
            self._lbl_header.config(
                text=f"{'●' if gsi_ok else '○'} GSI  |  {d['fps']:.1f} Hz",
                fg="#00ff88" if gsi_ok else "#ff4466",
            )
            self._lbl_action.config(text=label, fg=colour)
            self._lbl_desc.config(text=desc)
            self._lbl_info.config(
                text=f"conf {d['confidence']:.0%}  |  enemies {d['enemies']}"
                     f"  |  HP {d['health']}"
            )
            self._lbl_status.config(
                text="● live" if gsi_ok else "○ GSI not connected — open CS2",
                fg="#00ff88" if gsi_ok else "#ff4466",
            )
            self._lbl_mode.config(text=d.get("mode", ""))
        except queue.Empty:
            pass
        if self._root:
            self._root.after(50, self._poll)

    def push(self, data: dict):
        try:
            self._q.put_nowait(data)
        except queue.Full:
            pass


# ═════════════════════════════════════════════════════════════════════════════
# Inference engine
# ═════════════════════════════════════════════════════════════════════════════
class InferenceEngine:
    def __init__(self, model_path: str, yolo_path: str,
                 use_overlay: bool = True, hz: float = TARGET_HZ,
                 gsi_port: int = GSI_PORT):

        # ── 1. Start GSI server in background ───────────────────────────────
        self._gsi_proc = _start_gsi_server(gsi_port)

        # ── 2. Load RL model (or fall back to heuristic) ────────────────────
        model_zip = Path(model_path)
        if not model_zip.suffix:
            model_zip = Path(str(model_path) + ".zip")

        self._mode = "rl"
        if model_zip.exists() or Path(model_path).exists():
            try:
                from sb3_contrib import MaskablePPO
                print(f"[inference] Loading RL model: {model_path}")
                self.model = MaskablePPO.load(model_path)
                print(f"[inference] RL model loaded ✓")
            except Exception as exc:
                print(f"[inference] Could not load RL model ({exc})")
                print(f"[inference] Falling back to heuristic policy")
                self.model = HeuristicPolicy()
                self._mode = "heuristic"
        else:
            print(f"[inference] No model found at {model_path!r}")
            print(f"[inference] Running with built-in heuristic policy")
            print(f"[inference] (Train one with: python -m rl.train)")
            self.model = HeuristicPolicy()
            self._mode = "heuristic"

        # ── 3. GSI reader ────────────────────────────────────────────────────
        self.gsi = GSIReader(port=gsi_port)

        # ── 4. YOLO detector ─────────────────────────────────────────────────
        self.detector = YOLODetector(yolo_path)

        self.hz       = hz
        self.frame_id = 0
        self.hud: Optional[HUD] = None

        # ── 5. HUD overlay ───────────────────────────────────────────────────
        if use_overlay:
            q        = queue.Queue(maxsize=2)
            self.hud = HUD(q)
            time.sleep(0.6)   # let tkinter window appear

        mode_str = "RL model" if self._mode == "rl" else "heuristic (no model)"
        print(f"\n[inference] Ready — policy: {mode_str}")
        print(f"[inference] Ctrl+C to stop\n")
        print(f"  {'Step':>6}  {'Action':<18}  {'Conf':>5}  "
              f"{'Enm':>3}  {'HP':>3}  {'GSI':>5}")
        print("  " + "─" * 50)

    # ── confidence helper ──────────────────────────────────────────────────
    def _get_confidence(self, obs: np.ndarray, mask: np.ndarray) -> float:
        if self._mode == "heuristic":
            return 1.0
        try:
            import torch
            obs_t  = torch.tensor(obs,  dtype=torch.float32).unsqueeze(0)
            mask_t = torch.tensor(mask, dtype=torch.bool).unsqueeze(0)
            with torch.no_grad():
                dist = self.model.policy.get_distribution(obs_t, mask_t)
                probs = dist.distribution.probs.squeeze(0).cpu().numpy()
            return float(probs[self._last_action])
        except Exception:
            return 1.0

    # ── single inference step ──────────────────────────────────────────────
    def step(self):
        t0   = time.perf_counter()
        gsi  = self.gsi.fetch()
        dets = self.detector.detect()

        state = build_state(gsi, dets, self.frame_id)
        obs   = encode_state(state).reshape(1, -1)
        mask  = get_action_mask(state["player"]["utility_held"])

        action_arr, _ = self.model.predict(
            obs,
            action_masks=mask.reshape(1, -1),
            deterministic=True,
        )
        action = int(action_arr[0])
        self._last_action = action

        conf   = self._get_confidence(obs[0], mask)
        label  = ACTION_META.get(action, (str(action),))[0]
        gsi_ok = self.gsi.connected
        hp     = state["player"]["health"]
        fps    = 1.0 / max(time.perf_counter() - t0, 1e-9)

        print(f"  {self.frame_id:>6}  {label:<18}  {conf:>4.0%}  "
              f"{len(dets):>3}  {hp:>3}  {'OK' if gsi_ok else '--':>5}")

        if self.hud:
            self.hud.push({
                "action":     action,
                "confidence": conf,
                "enemies":    len(dets),
                "health":     hp,
                "gsi_ok":     gsi_ok,
                "fps":        fps,
                "mode":       f"policy: {self._mode}",
            })

        self.frame_id += 1

    # ── main loop ──────────────────────────────────────────────────────────
    def run(self):
        interval = 1.0 / self.hz
        try:
            while True:
                t = time.perf_counter()
                self.step()
                wait = interval - (time.perf_counter() - t)
                if wait > 0:
                    time.sleep(wait)
        except KeyboardInterrupt:
            print("\n[inference] Stopped.")
        finally:
            if self._gsi_proc and self._gsi_proc.poll() is None:
                self._gsi_proc.terminate()


# ═════════════════════════════════════════════════════════════════════════════
# Entry point
# ═════════════════════════════════════════════════════════════════════════════
def main():
    p = argparse.ArgumentParser(
        description="CS2 RL inference — runs GSI server + HUD overlay"
    )
    p.add_argument("--model",      default=DEFAULT_MODEL,
                   help="Path to trained .zip model")
    p.add_argument("--yolo",       default=DEFAULT_YOLO,
                   help="Path to YOLO .pt weights")
    p.add_argument("--no-overlay", action="store_true",
                   help="Disable the HUD window")
    p.add_argument("--hz",         type=float, default=TARGET_HZ,
                   help="Inference rate in Hz")
    p.add_argument("--gsi-port",   type=int,   default=GSI_PORT,
                   help="Port for the GSI server")
    args = p.parse_args()

    InferenceEngine(
        model_path  = args.model,
        yolo_path   = args.yolo,
        use_overlay = not args.no_overlay,
        hz          = args.hz,
        gsi_port    = args.gsi_port,
    ).run()


if __name__ == "__main__":
    main()
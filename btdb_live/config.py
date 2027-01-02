"""
Calibrated geometry, action tables, TOML specs, and HUD UV regions for BTDB1 Offside (Steam/PC).

All UV coordinates are normalized to the BTDB1 game client area (w, h) calibrated from
`calibration/offside_live_frame.png` (1506x850) and `calibration/offside_left.png` (480x640).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib
from typing import Dict, List, Tuple

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
CALIB_DIR = PROJECT_ROOT / "calibration"

# Legacy v2/v3 live runner is cleanly pinned to 63 actions / 23 sends (36..58) matching live 63-action checkpoints.
NUM_ACTIONS = 63
NUM_SENDS = 23
OBS_DIM = 796
GLOBAL_FEAT_DIM = 28
TRACK_BUCKETS = 16
BUCKET_FEAT_DIM = 6
MAX_OBS_TOWERS = 24
TOWER_FEAT_DIM = 12
BLOON_KIND_LEAD = 7
OBS_EXTRA_LEAD_FRAC_DIM = 4 * TRACK_BUCKETS  # 64 (self_ai, self_sent, opp_ai, opp_sent)
OBS_EXTRA_ECON_DIM = 8
OBS_EXTRA_DIM = OBS_EXTRA_LEAD_FRAC_DIM + OBS_EXTRA_ECON_DIM  # 72
V4_BASE_OBS_DIM = 994
V4_EXTRA_LEAD_FRAC_START = V4_BASE_OBS_DIM
V4_EXTRA_ECON_START = V4_EXTRA_LEAD_FRAC_START + OBS_EXTRA_LEAD_FRAC_DIM
V4_OBS_DIM = V4_BASE_OBS_DIM + OBS_EXTRA_DIM  # 1066
V5_PRIV_INTENT_OFFSET = V4_BASE_OBS_DIM       # 994
V5_PRIV_INTENT_DIM = 10
V5_COMBAT_TAIL_OFFSET = V5_PRIV_INTENT_OFFSET + V5_PRIV_INTENT_DIM  # 1004
V5_COMBAT_PLAYER_DIM = 13
V5_BASE_OBS_DIM = 1030
V5_EXTRA_LEAD_FRAC_START = V5_BASE_OBS_DIM
V5_EXTRA_ECON_START = V5_EXTRA_LEAD_FRAC_START + OBS_EXTRA_LEAD_FRAC_DIM
OBS_EXTRA_LEAD_FRAC_START = V5_EXTRA_LEAD_FRAC_START  # 1030
OBS_EXTRA_ECON_START = V5_EXTRA_ECON_START            # 1094
V5_OBS_DIM = V5_BASE_OBS_DIM + OBS_EXTRA_DIM          # 1102
V5_NUM_TYPES = 52
V5_PTR_TYPE_START = 6
V5_NUM_PTR_TYPES = 14
V5_PLACE_TYPES: Tuple[int, int, int] = (3, 4, 5)
V5_SEND_TYPE_START = 28
V5_NUM_SENDS = 24
V5_ORACLE_K = 128
V5_ORACLE_FEAT_DIM = 17
V5_TARGET_TOGGLE_MASK_COOLDOWN_S = 1.5
V5_ACE_PATH_MASK_COOLDOWN_S = 2.0
V5_SIM2REAL_PRIVILEGED_TAIL_INDICES: Tuple[int, ...] = (1004, 1005, 1006, 1007, 1008, 1025)
V5_ACTION_NAMES: Tuple[str, ...] = (
    "Wait1",
    "Wait4",
    "Wait12",
    "PlaceDart",
    "PlaceFarm",
    "PlaceAce",
    "UpgradeP1",
    "UpgradeP2",
    "Sell",
    "SetTargetFirst",
    "SetTargetLast",
    "SetTargetStrong",
    "SetTargetClose",
    "SetAceCircle",
    "SetAceFigInf",
    "SetAceFig8",
    "Ability",
    "CollectBank",
    "ReserveUpgradeP1",
    "ReserveUpgradeP2",
    "ReservePlaceDart",
    "ReservePlaceFarm",
    "ReservePlaceAce",
    "CancelReserve",
    "TowerBoost",
    "BloonBoost",
    "PlaceSpikesSentExit",
    "PlaceSpikesAiExit",
    "SendGroupedReds",
    "SendSpacedBlues",
    "SendGroupedBlues",
    "SendSpacedPinks",
    "SendGroupedGreens",
    "SendSpacedBlacks",
    "SendGroupedYellows",
    "SendSpacedWhites",
    "SendGroupedPinks",
    "SendSpacedLeads",
    "SendGroupedWhites",
    "SendGroupedBlacks",
    "SendCamoLeads",
    "SendGroupedZebras",
    "SendRegrowRainbows",
    "SendCamoRegrowRainbows",
    "SendFastCooldownCeramic",
    "SendMoab",
    "SendFastCooldownMoab",
    "SendBfb",
    "SendFastCooldownBfb",
    "SendZomg",
    "SendFastCooldownZomg",
    "SendGroupedRainbows",
)
DECISION_HZ = 4.0
DECISION_DT = 1.0 / DECISION_HZ
# V5 live decision cadence matching btdb-sim frame_skip=6 at 20 Hz (300 ms)
V5_DECISION_DT = 0.30
V5_DECISION_HZ = 1.0 / V5_DECISION_DT

# Exact Offside logical half-field dimensions (matches data/offside.toml & Assets/Textures/High/offside.xml)
MAP_WIDTH = 480.0
MAP_HEIGHT = 640.0

# Calibrated UV rectangles (u0, v0, u1, v1) inside the 16:9 BTDB1 Steam client window.
# Verified by exact green-turf alignment against calibration/offside_left.png (480x640).
LEFT_PITCH_UV: Tuple[float, float, float, float] = (0.1487, 0.0047, 0.4809, 0.8213)
RIGHT_PITCH_UV: Tuple[float, float, float, float] = (0.5191, 0.0047, 0.8513, 0.8213)

# Verified HUD OCR crop UV rectangles (u0, v0, u1, v1)
HUD_UV: Dict[str, Tuple[float, float, float, float]] = {
    "lives_p0": (0.177, 0.004, 0.222, 0.042),
    "lives_p1": (0.805, 0.004, 0.854, 0.044),
    "round_hdr": (0.455, 0.002, 0.540, 0.040),
    "round": (0.478, 0.042, 0.516, 0.072),
    "timer": (0.478, 0.782, 0.542, 0.826),
    "cash": (0.474, 0.834, 0.544, 0.878),
    "eco": (0.474, 0.888, 0.544, 0.932),
    "practice_banner": (0.630, 0.006, 0.790, 0.042),
}

# Player-2 (right-side) lives HUD boxes: when our player is on the RIGHT side,
# the green Wi-Fi signal icon moves from top-left to top-right, shifting BOTH
# lives counters left by ~0.025 in normalized U (verified on logs/private_live_frame.png).
HUD_UV_RIGHT_LIVES: Dict[str, Tuple[float, float, float, float]] = {
    "lives_p0": (0.148, 0.004, 0.193, 0.042),
    "lives_p1": (0.780, 0.004, 0.822, 0.044),
}

# Clickable UI button centers in normalized client UV coordinates (u, v)
# Verified directly on live 16:9 BTDB1 client captures:
#   - Left 3-tower:  `logs/private_live_overlay.png`, `logs/match5_start.png`
#   - Left 4-tower:  `logs/live_dryrun_overlay.png`
#   - Right 3-tower: `logs/private_live_frame.png`
#   - Right 4-tower: `logs/live_matches/.../t0045_r03_0027s_round.jpg`, `t0881_r22_0447s_round.jpg`
#   - Tower panel:   `logs/live_practice_overlay.png` (Left) & `t0320_r11_0199s_round.jpg` (Right)
UI_UV: Dict[str, Tuple[float, float]] = {
    # Bottom-left tower slots — Left side 4-tower layout (cols 0..3 left-to-right: Dart, Farm, Ace, Bonus)
    "tower_dart": (0.2172, 0.8772),
    "tower_farm": (0.2756, 0.8772),
    "tower_ace": (0.3341, 0.8772),
    # Bottom-right tower slots — Right side 4-tower layout (rigid +0.4342 translation, cols 0..3 left-to-right)
    "tower_dart_right": (0.6513, 0.8772),
    "tower_farm_right": (0.7099, 0.8772),
    "tower_ace_right": (0.7686, 0.8772),
    # Top-center boost circles
    "tower_boost": (0.448, 0.080),
    "bloon_boost": (0.498, 0.125),
    "spikes": (0.548, 0.080),
    # Activated abilities row — Left side (4-tower layout, cols 0..3 left-to-right)
    "ability_0": (0.2172, 0.9650),
    "ability_1": (0.2756, 0.9650),
    "ability_2": (0.3341, 0.9650),
    "ability_3": (0.3928, 0.9650),
    # Activated abilities row — Right side (4-tower layout, rigid +0.4342 shift, cols 0..3 left-to-right — NEVER mirrored!)
    "ability_0_right": (0.6513, 0.9669),
    "ability_1_right": (0.7099, 0.9669),
    "ability_2_right": (0.7686, 0.9669),
    "ability_3_right": (0.8271, 0.9669),
    # Old School 3-tower layout (SMFC under Dart = col 0, Farmer under Farm = col 1, GZ under Ace = col 2,
    # left-to-right on BOTH sides!)
    "ability_smfc_os": (0.2756, 0.9650),
    "ability_gz_os": (0.3928, 0.9650),
    "ability_smfc_os_right": (0.7091, 0.9650),
    "ability_gz_os_right": (0.8266, 0.9650),
    # Monkey Farmer icon directly under Banana Farm (col 1): default 4-tower & 3-tower Old School
    "farmer_left": (0.2756, 0.9650),
    "farmer_right": (0.7099, 0.9669),
    "farmer_left_os": (0.3342, 0.9650),
    "farmer_right_os": (0.7678, 0.9650),
    # Private Battle Bloon Send bar page arrows — Left side (`logs/private_live_overlay.png`)
    "send_prev": (0.5797, 0.9194),
    "send_next": (0.7997, 0.9183),
    # Private Battle Bloon Send bar page arrows — Right side (`logs/private_live_frame.png` & `t0045`):
    # Rigidly translated left by -0.4336 preserving left-to-right order (NEVER mirrored 1.0 - u!).
    "send_prev_right": (0.1461, 0.9195),
    "send_next_right": (0.3664, 0.9190),
    # Selected-tower bottom panel buttons (identical non-mirrored layout on BOTH Left & Right sides,
    # verified from logs/live_practice_overlay.png Left & t0320_r11_0199s_round.jpg Right)
    "panel_upg_p1": (0.672, 0.915),
    "panel_upg_p2": (0.825, 0.915),
    "panel_sell": (0.362, 0.905),
    "panel_target": (0.315, 0.960),
    # Safe neutral click point on center stone wall ABOVE the Private Battle '...' emote bubble (0.500, 0.500)
    # (kept for backward compatibility & right-click cancellation of held placement cursors).
    "neutral_wall": (0.500, 0.280),
    # Real tower-panel deselect points inside the OPPONENT's half-pitch (zero own selectable towers,
    # well below top lives HUD v=0.044 and clear of center divider, boosts, emote bubble, & Quit).
    "deselect_on_left": (0.800, 0.160),
    "deselect_on_right": (0.200, 0.160),
}

# BTDB1 Steam default keyboard shortcuts (Win32 virtual-key codes)
# Note: Tower placement & boosts can use clicks or hotkeys; upgrades/sell/target use hotkeys
# after clicking the tracked tower coordinate so no upgrade-panel layout assumptions are needed!
VK_CODES: Dict[str, int] = {
    "esc": 0x1B,
    "space": 0x20,
    "tab": 0x09,
    "backspace": 0x08,
    "comma": 0xBC,   # Path 1 upgrade (Left)
    "period": 0xBE,  # Path 2 upgrade (Right)
    "1": 0x31,       # Tower slot 1 (Dart)
    "2": 0x32,       # Tower slot 2 (Farm)
    "3": 0x33,       # Tower slot 3 (Ace)
    "f9": 0x78,      # Emergency kill switch
    "a": 0x41, "b": 0x42, "c": 0x43, "d": 0x44, "e": 0x45, "f": 0x46,
    "g": 0x47, "q": 0x51, "r": 0x52, "s": 0x53, "t": 0x54, "v": 0x56,
    "w": 0x57, "x": 0x58, "z": 0x5A,
}

# Exact 16 Dart zones, 4 Ace zones, and 18 Farm slots copied verbatim from crates/btdb-py/src/lib.rs
DART_ZONES: List[Tuple[float, float]] = [
    (444.0, 168.0),  # 0: Entrance anti-stall upper (nudged clear of track/wall seam)
    (418.0, 290.0),  # 1: Entrance anti-stall inner
    (340.0, 112.0),  # 2: Top-right peak outer
    (344.0, 190.0),  # 3: Upper pocket inside U-turn
    (244.0, 154.0),  # 4: Upper-left corner outer
    (294.0, 256.0),  # 5: Main diagonal left side (prime Juggernaut / Trip Dart)
    (372.0, 272.0),  # 6: Main diagonal right side (36px clear of diagonal track)
    (348.0, 384.0),  # 7: Mid-right elbow inner
    (426.0, 394.0),  # 8: Mid-right elbow outer
    (268.0, 474.0),  # 9: Bottom-right valley inner
    (354.0, 578.0),  # 10: Bottom-right valley outer (nudged clear of bottom W-vertex)
    (238.0, 316.0),  # 11: Center-pitch peak upper
    (242.0, 434.0),  # 12: Center-pitch peak inner (31px clear of W-peak)
    (124.0, 525.0),  # 13: Bottom-left valley outer (visually verified dark-green grass clear of W-vertex)
    (102.0, 432.0),  # 14: Penalty box approach
    (136.0, 286.0),  # 15: Goal mouth last-line defense (nudged clear of real BTDB1 track collar)
]

ACE_ZONES: List[Tuple[float, float]] = [
    (150.0, 205.0),  # 0: Center-left open pitch (nudged clear of diagonal track)
    (428.0, 535.0),  # 1: Bottom-right open corner (nudged clear of lower-right track)
    (135.0, 145.0),  # 2: Top-left open pitch
    (430.0, 120.0),  # 3: Top-right corner
]

# Visually verified track-free, cleanly spaced (dx>=68, dy>=64) Banana Farm slots on real BTDB1 Offside
FARM_SLOTS: List[Tuple[float, float]] = [
    (74.0, 82.0),
    (144.0, 82.0),
    (214.0, 82.0),
    (284.0, 82.0),
    (74.0, 148.0),
    (144.0, 148.0),
    (214.0, 148.0),
    (74.0, 214.0),
    (144.0, 214.0),
    (426.0, 84.0),
    (74.0, 548.0),
    (426.0, 482.0),
    (246.0, 548.0),
    (426.0, 552.0),
    (74.0, 482.0),
    (246.0, 482.0),
]

# BloonKind enum order matching crates/btdb-sim/src/config.rs (14 kinds total)
BLOON_NAMES: List[str] = [
    "Red", "Blue", "Green", "Yellow", "Pink",
    "Black", "White", "Lead", "Zebra", "Rainbow",
    "Ceramic", "Moab", "Bfb", "Zomg",
]
BLOON_RBE: List[float] = [
    1.0, 2.0, 3.0, 4.0, 5.0,
    11.0, 11.0, 23.0, 23.0, 47.0,
    104.0, 616.0, 3164.0, 16656.0,
]
BLOON_IS_MOAB: List[bool] = [
    False, False, False, False, False,
    False, False, False, False, False,
    False, True, True, True,
]
BLOON_MOAB_HP: List[float] = [
    0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 200.0, 700.0, 4000.0,
]


@dataclass(frozen=True)
class SendSpec:
    name: str
    bloon: str
    camo: bool
    regrow: bool
    unlock_round: int
    lock_round: int
    cost: float
    eco_delta: float
    count: int
    spacing_s: float
    cooldown_s: float

    def is_available(self, round_num: int) -> bool:
        if round_num < self.unlock_round:
            return False
        if self.lock_round is not None and self.lock_round > 0 and round_num > self.lock_round:
            return False
        return True


@dataclass(frozen=True)
class TowerSpec:
    base_cost: float
    footprint_radius: float
    path1_costs: Tuple[float, float, float, float]
    path2_costs: Tuple[float, float, float, float]


@dataclass
class LiveGameSpecs:
    dart: TowerSpec
    farm: TowerSpec
    ace: TowerSpec
    sends: List[SendSpec]
    track_pts: np.ndarray          # (N, 2) float32
    seg_starts: np.ndarray         # (N-1, 2) float32
    seg_vecs: np.ndarray           # (N-1, 2) float32
    seg_lens: np.ndarray           # (N-1,) float32
    seg_cum_lens: np.ndarray       # (N,) float32
    total_track_len: float
    min_x: float
    max_x: float
    min_y: float
    max_y: float
    track_half_width: float
    sell_ratio: float
    tb_cd: float
    tb_init_cd: float
    tb_dur: float
    bb_cd: float
    bb_dur: float
    smfc_cd: float
    smfc_dur: float
    gz_cd: float
    smfc_max_targets: int = 7
    smfc_radius: float = 9999.0
    spikes_cd: float = 4.0
    farm_bunches_per_round: Tuple[int, ...] = (2, 3, 7, 15, 6)
    farm_value_per_bunch: Tuple[float, ...] = (60.0, 60.0, 60.0, 60.0, 600.0)
    farm_valuable_mult: float = 1.50
    farm_bank_income_by_p1: Tuple[float, ...] = (675.0, 735.0, 945.0)
    farm_bank_interest_rate: float = 0.10
    farm_bank_capacity: float = 5000.0
    farm_bia_income_by_p1: Tuple[float, ...] = (1500.0, 1560.0, 1770.0)
    farm_bia_interest_rate: float = 0.20
    farm_bia_capacity: float = 20000.0
    ace_flight_speed: float = 185.0
    ace_circle_radius: float = 196.0
    ace_figure_radius: float = 128.0
    ace_turn_radius: float = 105.0
    all_sends: List[SendSpec] = None  # Full 24-send V5 table (including send #24 GroupedRainbows)

    def __post_init__(self) -> None:
        if self.all_sends is None:
            self.all_sends = list(self.sends)

    def point_at_frac(self, frac: float) -> Tuple[float, float]:
        """Return Offside (x, y) at arc-length fraction in [0, 1]."""
        target = float(np.clip(frac, 0.0, 1.0)) * self.total_track_len
        for i in range(len(self.seg_lens)):
            if target <= self.seg_cum_lens[i + 1] or i == len(self.seg_lens) - 1:
                local = (target - self.seg_cum_lens[i]) / max(self.seg_lens[i], 1e-6)
                local = float(np.clip(local, 0.0, 1.0))
                pt = self.seg_starts[i] + local * self.seg_vecs[i]
                return float(pt[0]), float(pt[1])
        return float(self.track_pts[-1, 0]), float(self.track_pts[-1, 1])

    def project_points(self, pts_xy: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Project (M, 2) Offside points onto the track polyline.
        Returns (track_fracs [M], min_dists [M]).
        """
        if len(pts_xy) == 0:
            return np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.float32)
        p = pts_xy.astype(np.float32)  # (M, 2)
        best_dist2 = np.full((len(p),), 1e18, dtype=np.float32)
        best_s = np.zeros((len(p),), dtype=np.float32)
        for i in range(len(self.seg_lens)):
            a = self.seg_starts[i]
            ab = self.seg_vecs[i]
            ab_len2 = float(ab[0] * ab[0] + ab[1] * ab[1])
            if ab_len2 < 1e-6:
                continue
            ap = p - a
            t = np.clip((ap[:, 0] * ab[0] + ap[:, 1] * ab[1]) / ab_len2, 0.0, 1.0)
            proj = a + t[:, None] * ab
            d2 = np.sum((p - proj) ** 2, axis=1)
            better = d2 < best_dist2
            best_dist2 = np.where(better, d2, best_dist2)
            best_s = np.where(better, self.seg_cum_lens[i] + t * self.seg_lens[i], best_s)
        fracs = np.clip(best_s / max(self.total_track_len, 1e-6), 0.0, 0.9999)
        return fracs, np.sqrt(best_dist2)

    def can_place_static(self, x: float, y: float, radius: float) -> bool:
        if x < self.min_x or x > self.max_x or y < self.min_y or y > self.max_y:
            return False
        _, d = self.project_points(np.array([[x, y]], dtype=np.float32))
        return float(d[0]) >= (radius + self.track_half_width)


def load_specs() -> LiveGameSpecs:
    with open(DATA_DIR / "towers.toml", "rb") as f:
        t = tomllib.load(f)
    with open(DATA_DIR / "sends.toml", "rb") as f:
        s = tomllib.load(f)
    offside_path = DATA_DIR / "maps" / "offside.toml"
    if not offside_path.exists():
        offside_path = DATA_DIR / "offside.toml"
    with open(offside_path, "rb") as f:
        m = tomllib.load(f)

    dart = TowerSpec(
        base_cost=float(t["dart_monkey"]["base_cost"]),
        footprint_radius=float(t["dart_monkey"]["footprint_radius"]),
        path1_costs=tuple(float(x) for x in t["dart_monkey"]["path1_costs"]),
        path2_costs=tuple(float(x) for x in t["dart_monkey"]["path2_costs"]),
    )
    farm = TowerSpec(
        base_cost=float(t["banana_farm"]["base_cost"]),
        footprint_radius=float(t["banana_farm"]["footprint_radius"]),
        path1_costs=tuple(float(x) for x in t["banana_farm"]["path1_costs"]),
        path2_costs=tuple(float(x) for x in t["banana_farm"]["path2_costs"]),
    )
    ace = TowerSpec(
        base_cost=float(t["monkey_ace"]["base_cost"]),
        footprint_radius=float(t["monkey_ace"]["footprint_radius"]),
        path1_costs=tuple(float(x) for x in t["monkey_ace"]["path1_costs"]),
        path2_costs=tuple(float(x) for x in t["monkey_ace"]["path2_costs"]),
    )

    all_sends = [
        SendSpec(
            name=str(item["name"]),
            bloon=str(item["bloon"]),
            camo=bool(item["camo"]),
            regrow=bool(item["regrow"]),
            unlock_round=int(item["unlock_round"]),
            lock_round=int(item["lock_round"]),
            cost=float(item["cost"]),
            eco_delta=float(item["eco_delta"]),
            count=int(item["count"]),
            spacing_s=float(item["spacing_s"]),
            cooldown_s=float(item["cooldown_s"]),
        )
        for item in s["sends"]
    ]
    sends = all_sends[:NUM_SENDS]

    pts = np.array(m["ai_path"], dtype=np.float32)
    seg_starts = pts[:-1]
    seg_vecs = pts[1:] - pts[:-1]
    seg_lens = np.linalg.norm(seg_vecs, axis=1)
    seg_cum = np.concatenate(([0.0], np.cumsum(seg_lens))).astype(np.float32)

    b = t["boosts"]
    return LiveGameSpecs(
        dart=dart,
        farm=farm,
        ace=ace,
        sends=sends,
        track_pts=pts,
        seg_starts=seg_starts,
        seg_vecs=seg_vecs,
        seg_lens=seg_lens,
        seg_cum_lens=seg_cum,
        total_track_len=float(seg_cum[-1]),
        min_x=float(m["min_x"]),
        max_x=float(m["max_x"]),
        min_y=float(m["min_y"]),
        max_y=float(m["max_y"]),
        track_half_width=float(m["track_collision_half_width"]),
        sell_ratio=float(t["sell_ratio"]),
        tb_cd=float(b["tower_boost_cooldown_s"]),
        tb_init_cd=float(b["tower_boost_initial_cooldown_s"]),
        tb_dur=float(b["tower_boost_duration_s"]),
        bb_cd=float(b["bloon_boost_cooldown_s"]),
        bb_dur=float(b["bloon_boost_duration_s"]),
        smfc_cd=float(t["dart_monkey"]["smfc_ability_cooldown_s"]),
        smfc_dur=float(t["dart_monkey"]["smfc_duration_s"]),
        smfc_max_targets=int(t["dart_monkey"].get("smfc_max_targets", 7)),
        smfc_radius=float(t["dart_monkey"].get("smfc_radius", 9999.0)),
        gz_cd=float(t["monkey_ace"]["gz_ability_cooldown_s"]),
        spikes_cd=float(b.get("spikes_cooldown_s", 4.0)),
        farm_bunches_per_round=tuple(int(x) for x in t["banana_farm"]["bunches_per_round"]),
        farm_value_per_bunch=tuple(float(x) for x in t["banana_farm"]["value_per_bunch"]),
        farm_valuable_mult=float(t["banana_farm"]["valuable_bananas_mult"]),
        farm_bank_income_by_p1=tuple(float(x) for x in t["banana_farm"]["bank_income_by_p1"]),
        farm_bank_interest_rate=float(t["banana_farm"].get("bank_interest_rate", 0.10)),
        farm_bank_capacity=float(t["banana_farm"].get("bank_capacity", 5000.0)),
        farm_bia_income_by_p1=tuple(float(x) for x in t["banana_farm"]["bia_income_by_p1"]),
        farm_bia_interest_rate=float(t["banana_farm"].get("bia_interest_rate", 0.20)),
        farm_bia_capacity=float(t["banana_farm"].get("bia_capacity", 20000.0)),
        ace_flight_speed=float(t["monkey_ace"].get("flight_speed", 185.0)),
        ace_circle_radius=float(t["monkey_ace"].get("circle_radius", 196.0)),
        ace_figure_radius=float(t["monkey_ace"].get("figure_radius", 128.0)),
        ace_turn_radius=float(t["monkey_ace"].get("turn_radius", 105.0)),
        all_sends=all_sends,
    )


def action_name(action_id: int, specs: LiveGameSpecs | None = None) -> str:
    if action_id == 0:
        return "Noop"
    if 1 <= action_id <= 16:
        z = action_id - 1
        x, y = DART_ZONES[z]
        return f"PlaceDart_Z{z}({int(x)},{int(y)})"
    if action_id == 17:
        return "PlaceFarm"
    if 18 <= action_id <= 21:
        z = action_id - 18
        x, y = ACE_ZONES[z]
        return f"PlaceAce_Z{z}({int(x)},{int(y)})"
    fixed = {
        22: "UpgDart_P1",
        23: "UpgDart_P2",
        24: "UpgFarm_P1",
        25: "UpgFarm_P2",
        26: "UpgAce_P1",
        27: "UpgAce_P2",
        28: "SellFarm",
        29: "SellDart",
        30: "CollectBank",
        31: "CycleAcePath",
        32: "Ability_SMFC",
        33: "Ability_GZ",
        34: "TowerBoost",
        35: "BloonBoost",
        59: "Spikes_Goal",
        60: "Spikes_Mid",
        61: "SellAce",
        62: "ToggleDartTarget",
    }
    if action_id in fixed:
        return fixed[action_id]
    if 36 <= action_id <= 58:
        idx = action_id - 36
        if specs is not None and idx < len(specs.sends):
            return f"Send_{specs.sends[idx].name}"
        return f"Send_{idx}"
    return f"Action_{action_id}"

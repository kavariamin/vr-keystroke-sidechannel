"""Simulate head-pose telemetry of a user typing on a VR virtual keyboard.

Model (simplified from the motion-side-channel literature):
* A QWERTY keyboard floats ``distance`` metres in front of the user.
* To hit a key the user shifts their gaze; the **head contributes only part of the gaze
  rotation** (the eyes do the rest). The fraction differs per user.
* Moves between keys follow a minimum-jerk profile, followed by a short dwell while the
  key is pressed.
* The headset reports yaw/pitch at 72 Hz with sensor noise plus physiological tremor.

Only the head pose is exposed, which is what any installed app (or WebXR page) can read
without special permissions.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

ROWS = ["qwertyuiop", "asdfghjkl", "zxcvbnm"]
ROW_OFFSETS = [0.0, 0.25, 0.75]          # staggered like a physical keyboard (in key widths)
KEYS = "".join(ROWS) + " "
KEY_INDEX = {k: i for i, k in enumerate(KEYS)}


def key_layout(pitch_m: float = 0.045, offset_xy: tuple[float, float] = (0.0, 0.0)) -> dict[str, np.ndarray]:
    """Key centre positions (x right, y up) in metres on the keyboard plane."""
    pos = {}
    for r, (row, off) in enumerate(zip(ROWS, ROW_OFFSETS)):
        for c, ch in enumerate(row):
            pos[ch] = np.array([(c + off - 4.5) * pitch_m, -r * pitch_m])
    pos[" "] = np.array([0.0, -3 * pitch_m])
    ox, oy = offset_xy
    return {k: v + np.array([ox, oy]) for k, v in pos.items()}


@dataclass
class User:
    head_fraction_yaw: float     # share of horizontal gaze rotation done by the head
    head_fraction_pitch: float
    bias_deg: np.ndarray         # resting head orientation offset (yaw, pitch)
    speed: float                 # movement-time multiplier
    tremor_deg: float

    @staticmethod
    def random(rng: np.random.Generator) -> "User":
        return User(
            head_fraction_yaw=rng.uniform(0.35, 0.6),
            head_fraction_pitch=rng.uniform(0.25, 0.5),
            bias_deg=rng.normal(0, 2.0, size=2),
            speed=rng.uniform(0.8, 1.25),
            tremor_deg=rng.uniform(0.05, 0.15),
        )


@dataclass
class Session:
    t: np.ndarray            # (T,) seconds
    pose: np.ndarray         # (T, 2) yaw, pitch in degrees
    text: str
    press_times: np.ndarray  # (len(text),) time each key was pressed (centre of dwell)


def _min_jerk(n: int) -> np.ndarray:
    s = np.linspace(0, 1, n)
    return 10 * s**3 - 15 * s**4 + 6 * s**5


def simulate(text: str, user: User, rng: np.random.Generator, hz: float = 72.0,
             distance_m: float = 0.55, layout: dict[str, np.ndarray] | None = None,
             sensor_noise_deg: float = 0.03) -> Session:
    layout = layout or key_layout()
    frac = np.array([user.head_fraction_yaw, user.head_fraction_pitch])

    def target(ch: str) -> np.ndarray:
        x, y = layout[ch]
        gaze = np.degrees(np.arctan2([x, y], distance_m))
        aim = rng.normal(0, 0.6, size=2)                     # imprecise aiming per keystroke (deg of gaze)
        return user.bias_deg + frac * (gaze + aim)

    dt = 1.0 / hz
    poses, press_times = [], []
    cur = target(text[0])
    t = 0.0
    for i, ch in enumerate(text):
        nxt = target(ch)
        if i > 0:
            dist = np.linalg.norm(nxt - cur)
            move_s = user.speed * (0.14 + 0.025 * dist + rng.uniform(0, 0.06))
            n = max(int(move_s * hz), 3)
            poses.extend(cur + (nxt - cur) * s for s in _min_jerk(n))
            t += n * dt
        dwell_n = max(int(user.speed * rng.uniform(0.12, 0.22) * hz), 4)
        poses.extend([nxt] * dwell_n)
        press_times.append(t + dwell_n * dt / 2)
        t += dwell_n * dt
        cur = nxt
    pose = np.asarray(poses, dtype=float)

    # physiological tremor (smoothed random walk) + IMU sensor noise
    tremor = np.cumsum(rng.normal(0, user.tremor_deg, size=pose.shape), axis=0)
    k = 9
    tremor = np.apply_along_axis(lambda v: np.convolve(v, np.ones(k) / k, mode="same"), 0, tremor)
    tremor -= np.apply_along_axis(lambda v: np.convolve(v, np.ones(61) / 61, mode="same"), 0, tremor)
    pose = pose + tremor + rng.normal(0, sensor_noise_deg, size=pose.shape)
    return Session(t=np.arange(len(pose)) * dt, pose=pose, text=text, press_times=np.asarray(press_times))

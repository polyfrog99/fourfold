"""Playback sequences and timing."""
from __future__ import annotations

from dataclasses import dataclass, asdict, field

PLAY_MODES = ("forward", "reverse", "pingpong")
PLAY_MODE_LABELS = {"forward": "Forward loop", "reverse": "Reverse loop", "pingpong": "Ping-pong (boomerang)"}


@dataclass
class PlaybackSettings:
    duration_ms: int = 150            # per frame
    mode: str = "forward"
    hold_ms: list = field(default_factory=lambda: [0, 0, 0, 0])  # extra time per source frame
    loop_count: int = 0               # 0 = infinite (GIF/WebP); videos repeat the cycle `video_repeats` times
    video_repeats: int = 6

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, d):
        s = cls()
        for k, v in (d or {}).items():
            if hasattr(s, k):
                setattr(s, k, v)
        return s


def sequence(n: int, mode: str) -> list[int]:
    """Indices of one loop cycle."""
    fwd = list(range(n))
    if mode == "reverse":
        return fwd[::-1]
    if mode == "pingpong":
        return fwd + fwd[-2:0:-1] if n > 2 else fwd
    return fwd


def timeline(n: int, s: PlaybackSettings) -> list[tuple[int, int]]:
    """One loop cycle as (frame index, duration ms) pairs."""
    hold = list(s.hold_ms) + [0] * n
    return [(i, max(10, int(s.duration_ms) + int(hold[i]))) for i in sequence(n, s.mode)]

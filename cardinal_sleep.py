"""Two-process exponential sleep/wake state machine synced to Minecraft sky time.

Tracks:
- Homeostatic load (`adenosine`): rises while awake/insomniac, decays during nrem/rem.
- Circadian term (`melatonin`): cosine target aligned to Minecraft time_of_day (12500..23500).
- Arousal-gated `insomnia` state when reclined with elevated arousal or `holding_phone=True`.
- Bounded rolling log of dream strings (`dream_journal`, max 8 entries).
"""

from __future__ import annotations

import math
import time
from typing import Any


STAGES = ("awake", "drowsy", "insomnia", "nrem", "rem")


def _clamp(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, float(value)))


class SleepHomeostat:
    """State machine managing sleep pressure, circadian phase, insomnia, and sleep stages."""

    def __init__(self) -> None:
        self.adenosine: float = 0.22  # Homeostatic sleep pressure [0, 1]
        self.melatonin: float = 0.12  # Circadian sleep propensity [0, 1]
        self.circadian_phase: float = (
            0.25  # [0, 1): 0.0=dawn, 0.25=noon, 0.52=dusk, 0.75=midnight
        )
        self.phone_blue_light: float = 0.0  # Recent screen-use scalar [0, 1]
        self.stage: str = "awake"  # awake | drowsy | insomnia | nrem | rem
        self.stage_seconds: float = 0.0
        self.sleep_cycle_seconds: float = 0.0
        self.insomnia_seconds: float = 0.0
        self.insomnia_intensity: float = 0.0
        self.sleep_debt: float = 0.0
        self.grogginess: float = 0.0
        self.want_sleep: bool = False
        self.want_wake: bool = False
        self.last_sleep_quality: float = 0.75
        self.total_sleep_seconds: float = 0.0
        self.dream_count: int = 0
        self.dream_journal: list[dict[str, Any]] = []  # Last 8 entries
        self._last_arousal: float = 0.20
        self._last_sleep_drive: float = 0.18

    @property
    def is_asleep(self) -> bool:
        return self.stage in ("nrem", "rem")

    @property
    def is_rem(self) -> bool:
        return self.stage == "rem"

    @property
    def is_insomniac(self) -> bool:
        return self.stage == "insomnia"

    def register_phone_screen(self, strength: float = 0.42) -> None:
        """Increase `phone_blue_light` and attenuate `melatonin` proportionally."""
        s = _clamp(strength)
        self.phone_blue_light = _clamp(
            self.phone_blue_light + (1.0 - self.phone_blue_light) * s
        )
        self.melatonin = _clamp(self.melatonin * (1.0 - 0.25 * s))

    def record_dream(
        self,
        text: str,
        *,
        step: int = 0,
        imagery: str = "",
        emotion: str = "",
        scene_id: int | None = None,
    ) -> dict[str, Any]:
        """Append a dream entry after optional de-duplication via `cardinal_resident_plan`."""
        clean = " ".join(str(text or "").split()).strip()[:240]
        if not clean:
            return {}
        try:
            from cardinal_resident_plan import (
                is_degenerate_thought,
                thoughts_too_similar,
            )
        except ImportError:
            is_degenerate_thought = None
            thoughts_too_similar = None
        if is_degenerate_thought is not None and is_degenerate_thought(clean):
            return {}
        if (
            thoughts_too_similar is not None
            and self.dream_journal
            and thoughts_too_similar(clean, self.dream_journal[-1].get("dream", ""))
        ):
            return {}
        self.dream_count += 1
        entry = {
            "id": self.dream_count,
            "step": int(step),
            "at": round(time.time(), 2),
            "dream": clean,
            "imagery": " ".join(str(imagery or "").split())[:160],
            "emotion": str(emotion or "")[:32],
            "scene_id": scene_id,
        }
        self.dream_journal.append(entry)
        del self.dream_journal[:-8]
        return entry

    def force_wake(self, *, reason: str = "woken") -> bool:
        """Reset stage to `awake`, setting `grogginess` when interrupted from nrem/rem."""
        was_sleeping = self.stage in ("nrem", "rem", "insomnia")
        if self.stage in ("nrem", "rem"):
            self.grogginess = _clamp(max(self.grogginess, 0.25 + 0.55 * self.adenosine))
            self.last_sleep_quality = round(
                _clamp(1.0 - self.adenosine - 0.35 * self.insomnia_intensity), 3
            )
        self.stage = "awake"
        self.stage_seconds = 0.0
        self.sleep_cycle_seconds = 0.0
        self.want_sleep = False
        self.want_wake = False
        if reason != "insomnia":
            self.insomnia_intensity = max(0.0, self.insomnia_intensity * 0.65)
        return was_sleeping

    def step(
        self,
        dt: float,
        *,
        posture: str = "standing",
        day: bool | None = None,
        time_of_day: int | None = None,
        effort: float = 0.0,
        executive_focus: float = 0.0,
        arousal: float = 0.2,
        unease: float = 0.05,
        startle: float = 0.02,
        curiosity: float = 0.35,
        pain: float = 0.0,
        holding_phone: bool = False,
    ) -> dict[str, Any]:
        """Advance state variables by `dt` seconds (clamped to [0, 10])."""
        dt = max(0.0, min(float(dt), 10.0))
        if dt <= 0.0:
            return self.snapshot()

        # 1. Screen-light exponential buildup/decay
        if holding_phone:
            self.phone_blue_light = _clamp(
                self.phone_blue_light
                + (1.0 - self.phone_blue_light) * (-math.expm1(-dt / 18.0))
            )
        else:
            self.phone_blue_light = _clamp(
                self.phone_blue_light * math.exp(-dt / 110.0)
            )

        # 2. Circadian phase and melatonin target
        if isinstance(time_of_day, (int, float)) and math.isfinite(time_of_day):
            mc_t = float(time_of_day) % 24000.0
            self.circadian_phase = mc_t / 24000.0
            night_angle = 2.0 * math.pi * ((mc_t - 18000.0) / 24000.0)
            mel_target = 0.44 + 0.38 * math.cos(night_angle)
            if 12500.0 <= mc_t <= 23500.0:
                mel_target = max(mel_target, 0.58)
            else:
                mel_target = min(mel_target, 0.18)
        elif day is not None:
            mel_target = 0.10 if day else 0.76
            self.circadian_phase = (self.circadian_phase + dt / 1200.0) % 1.0
        else:
            self.circadian_phase = (self.circadian_phase + dt / 1200.0) % 1.0
            mel_target = 0.40 + 0.34 * math.sin(
                2.0 * math.pi * self.circadian_phase - math.pi / 2.0
            )

        mel_target = _clamp(mel_target * (1.0 - 0.38 * self.phone_blue_light))
        self.melatonin = _clamp(
            self.melatonin + (mel_target - self.melatonin) * (-math.expm1(-dt / 45.0))
        )

        # 3. Weighted sleep drive and arousal scalars
        sleep_drive = _clamp(
            0.68 * self.adenosine + 0.42 * self.melatonin + 0.16 * self.sleep_debt
        )
        cortical_arousal = _clamp(
            0.34 * _clamp(arousal)
            + 0.30 * _clamp(unease)
            + 0.28 * _clamp(startle)
            + 0.18 * max(0.0, _clamp(curiosity) - 0.45)
            + 0.36 * self.phone_blue_light
            + 0.48 * _clamp(pain)
        )
        self._last_sleep_drive = sleep_drive
        self._last_arousal = cortical_arousal

        reclined = str(posture or "").casefold() in ("sleeping", "lying")
        in_bed = str(posture or "").casefold() == "sleeping"

        # 4. Stage transitions
        prev_stage = self.stage
        self.stage_seconds += dt

        if self.stage in ("nrem", "rem") and (
            _clamp(pain) >= 0.22 or _clamp(startle) >= 0.72 or not reclined
        ):
            self.force_wake(reason="disturbed" if reclined else "stood_up")
        elif reclined:
            insomnia_threshold = 0.56 if in_bed else 0.50
            if self.stage in ("awake", "drowsy"):
                if cortical_arousal >= insomnia_threshold or holding_phone:
                    if sleep_drive >= 0.45 or self.melatonin >= 0.45:
                        self.stage = "insomnia"
                elif sleep_drive >= 0.32 or in_bed:
                    self.stage = "nrem"
                    self.sleep_cycle_seconds = 0.0
            elif self.stage == "insomnia":
                self.insomnia_seconds += dt
                target_ins = _clamp(
                    0.35 + 0.55 * sleep_drive + 0.30 * (cortical_arousal - 0.45)
                )
                self.insomnia_intensity = _clamp(
                    self.insomnia_intensity
                    + (target_ins - self.insomnia_intensity) * (-math.expm1(-dt / 30.0))
                )
                if not holding_phone and (
                    cortical_arousal < insomnia_threshold - 0.08
                    or (self.stage_seconds >= 180.0 and self.adenosine >= 0.80)
                ):
                    self.stage = "nrem"
                    self.sleep_cycle_seconds = 0.0
            elif self.stage == "nrem":
                self.sleep_cycle_seconds += dt
                self.total_sleep_seconds += dt
                if self.stage_seconds >= 75.0:
                    self.stage = "rem"
            elif self.stage == "rem":
                self.sleep_cycle_seconds += dt
                self.total_sleep_seconds += dt
                if self.stage_seconds >= 120.0:
                    self.stage = "nrem"
        else:
            if self.stage in ("nrem", "rem"):
                self.force_wake(reason="upright")
            elif sleep_drive >= 0.72 and cortical_arousal >= 0.54:
                self.stage = "drowsy"
                self.insomnia_intensity = _clamp(
                    self.insomnia_intensity + 0.12 * (-math.expm1(-dt / 40.0))
                )
            elif sleep_drive >= 0.58:
                self.stage = "drowsy"
            else:
                self.stage = "awake"

        if self.stage != prev_stage:
            self.stage_seconds = 0.0

        # 5. Homeostatic load, sleep debt, and inertia updates
        if self.stage == "nrem":
            self.adenosine = _clamp(self.adenosine - dt / 240.0)
            self.sleep_debt = _clamp(self.sleep_debt - dt / 300.0)
            self.insomnia_intensity = _clamp(
                self.insomnia_intensity * math.exp(-dt / 45.0)
            )
            self.grogginess = _clamp(self.grogginess * math.exp(-dt / 60.0))
        elif self.stage == "rem":
            self.adenosine = _clamp(self.adenosine - dt / 420.0)
            self.sleep_debt = _clamp(self.sleep_debt - dt / 450.0)
            self.insomnia_intensity = _clamp(
                self.insomnia_intensity * math.exp(-dt / 60.0)
            )
        else:
            burn_mult = 1.0 + 0.55 * _clamp(effort) + 0.45 * _clamp(executive_focus)
            if self.stage == "insomnia":
                burn_mult *= 1.25
            self.adenosine = _clamp(self.adenosine + (dt / 1500.0) * burn_mult)
            if self.stage == "insomnia":
                self.sleep_debt = _clamp(self.sleep_debt + dt / 900.0)
            elif self.adenosine >= 0.78:
                self.sleep_debt = _clamp(self.sleep_debt + dt / 1200.0)
            else:
                self.sleep_debt = _clamp(self.sleep_debt * math.exp(-dt / 2400.0))
            self.grogginess = _clamp(self.grogginess * math.exp(-dt / 45.0))
            if self.stage == "awake":
                self.insomnia_intensity = _clamp(
                    self.insomnia_intensity * math.exp(-dt / 180.0)
                )

        # 6. Action flags consumed by the body controller
        self.want_sleep = (not reclined) and (
            sleep_drive >= 0.66 or (self.melatonin >= 0.60 and self.adenosine >= 0.48)
        )
        self.want_wake = reclined and (
            (
                self.stage in ("nrem", "rem")
                and (
                    (self.adenosine <= 0.14 and (day is True or self.melatonin <= 0.25))
                    or (self.adenosine <= 0.08 and self.sleep_cycle_seconds >= 90.0)
                )
            )
            or (
                self.stage == "insomnia"
                and day is True
                and self.melatonin <= 0.22
                and self.stage_seconds >= 150.0
            )
        )
        return self.snapshot()

    def fatigue_level(self) -> float:
        """Combined tiredness score [0, 1] from load, debt, insomnia, and grogginess."""
        return round(
            _clamp(
                0.55 * self.adenosine
                + 0.25 * self.sleep_debt
                + 0.20 * self.insomnia_intensity
                + 0.20 * self.grogginess
            ),
            4,
        )

    def executive_clarity_scale(self) -> float:
        """Multiplier in [0.62, 1.0] while awake (0.35 while asleep)."""
        if self.is_asleep:
            return 0.35
        strain = _clamp(
            max(0.0, self.adenosine - 0.60) * 1.1
            + 0.45 * self.sleep_debt
            + 0.45 * self.insomnia_intensity
            + 0.30 * self.grogginess
        )
        return round(_clamp(1.0 - 0.38 * strain, 0.62, 1.0), 4)

    def snapshot(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "asleep": self.is_asleep,
            "dreaming": self.is_rem,
            "insomnia": self.is_insomniac,
            "adenosine": round(self.adenosine, 4),
            "melatonin": round(self.melatonin, 4),
            "circadian_phase": round(self.circadian_phase, 4),
            "sleep_drive": round(self._last_sleep_drive, 4),
            "cortical_arousal": round(self._last_arousal, 4),
            "phone_blue_light": round(self.phone_blue_light, 4),
            "insomnia_intensity": round(self.insomnia_intensity, 4),
            "insomnia_seconds": round(self.insomnia_seconds, 1),
            "sleep_debt": round(self.sleep_debt, 4),
            "grogginess": round(self.grogginess, 4),
            "fatigue": self.fatigue_level(),
            "clarity_scale": self.executive_clarity_scale(),
            "stage_seconds": round(self.stage_seconds, 1),
            "sleep_cycle_seconds": round(self.sleep_cycle_seconds, 1),
            "total_sleep_seconds": round(self.total_sleep_seconds, 1),
            "last_sleep_quality": round(self.last_sleep_quality, 3),
            "want_sleep": bool(self.want_sleep),
            "want_wake": bool(self.want_wake),
            "dream_count": int(self.dream_count),
            "recent_dreams": list(self.dream_journal[-4:]),
        }

    def save(self) -> dict[str, Any]:
        return {
            "version": 1,
            "adenosine": self.adenosine,
            "melatonin": self.melatonin,
            "circadian_phase": self.circadian_phase,
            "phone_blue_light": self.phone_blue_light,
            "stage": self.stage,
            "stage_seconds": self.stage_seconds,
            "sleep_cycle_seconds": self.sleep_cycle_seconds,
            "insomnia_seconds": self.insomnia_seconds,
            "insomnia_intensity": self.insomnia_intensity,
            "sleep_debt": self.sleep_debt,
            "grogginess": self.grogginess,
            "last_sleep_quality": self.last_sleep_quality,
            "total_sleep_seconds": self.total_sleep_seconds,
            "dream_count": self.dream_count,
            "dream_journal": list(self.dream_journal[-8:]),
        }

    def restore(self, saved: dict[str, Any] | None) -> None:
        if not isinstance(saved, dict):
            return
        for field in (
            "adenosine",
            "melatonin",
            "circadian_phase",
            "phone_blue_light",
            "stage_seconds",
            "sleep_cycle_seconds",
            "insomnia_seconds",
            "insomnia_intensity",
            "sleep_debt",
            "grogginess",
            "last_sleep_quality",
            "total_sleep_seconds",
        ):
            val = saved.get(field)
            if isinstance(val, (int, float)) and math.isfinite(val):
                setattr(self, field, float(val))
        st = saved.get("stage")
        if st in STAGES:
            self.stage = st
        if isinstance(saved.get("dream_count"), int):
            self.dream_count = max(0, saved["dream_count"])
        if isinstance(saved.get("dream_journal"), list):
            cleaned_dreams = []
            try:
                from cardinal_resident_plan import (
                    is_degenerate_thought,
                    thoughts_too_similar,
                )
            except ImportError:
                is_degenerate_thought = lambda _s: False
                thoughts_too_similar = lambda _a, _b: False
            for row in saved["dream_journal"]:
                if not isinstance(row, dict) or not row.get("dream"):
                    continue
                if is_degenerate_thought(row["dream"]):
                    continue
                if cleaned_dreams and thoughts_too_similar(
                    row["dream"], cleaned_dreams[-1].get("dream", "")
                ):
                    continue
                cleaned_dreams.append(dict(row))
            self.dream_journal = cleaned_dreams[-8:]

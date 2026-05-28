"""Bilateral symmetry analysis and compensation pattern detection.

Uses MediaPipe 33-landmark pose output (normalized x,y,z in [0,1]).

Landmark index reference (MediaPipe BlazePose):
  11=L_SHOULDER  12=R_SHOULDER
  13=L_ELBOW     14=R_ELBOW
  15=L_WRIST     16=R_WRIST
  23=L_HIP       24=R_HIP
  25=L_KNEE      26=R_KNEE
  27=L_ANKLE     28=R_ANKLE
  29=L_HEEL      30=R_HEEL
  31=L_FOOT_IDX  32=R_FOOT_IDX
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple


# ── landmark pairs (left_idx, right_idx, joint_name) ──────────────────────────
_BILATERAL_PAIRS: List[Tuple[int, int, str]] = [
    (11, 12, "shoulder"),
    (13, 14, "elbow"),
    (15, 16, "wrist"),
    (23, 24, "hip"),
    (25, 26, "knee"),
    (27, 28, "ankle"),
]

# ── joint angle triplets (a, b, c) → angle at b ────────────────────────────────
_JOINT_ANGLES: Dict[str, Tuple[Tuple[int,int,int], Tuple[int,int,int]]] = {
    "knee":     ((23, 25, 27), (24, 26, 28)),   # L / R
    "hip":      ((11, 23, 25), (12, 24, 26)),
    "elbow":    ((11, 13, 15), (12, 14, 16)),
    "shoulder": ((13, 11, 23), (14, 12, 24)),
    "ankle":    ((25, 27, 31), (26, 28, 32)),
}

# Thresholds
_SYMMETRY_WARN_DEG  = 10.0   # angle asymmetry that triggers warning
_SYMMETRY_CRIT_DEG  = 20.0   # critical asymmetry
_HEIGHT_DIFF_WARN   = 0.03   # normalised y-difference that flags tilt
_HEIGHT_DIFF_CRIT   = 0.06


@dataclass
class JointSymmetry:
    joint_name: str
    left_angle: float
    right_angle: float
    asymmetry_deg: float        # |left - right|
    symmetry_score: float       # 0–100  (100 = perfect)
    flag: str                   # "ok" | "warning" | "critical"
    side_dominant: str          # "left" | "right" | "equal"


@dataclass
class CompensationFlag:
    pattern: str                # e.g. "lateral_trunk_shift", "knee_valgus_left"
    severity: str               # "mild" | "moderate" | "severe"
    description: str


@dataclass
class SymmetryResult:
    overall_symmetry_score: float           # 0–100
    joint_symmetry: List[JointSymmetry]
    compensations: List[CompensationFlag]
    posture_flags: List[str]                # e.g. ["hip_tilt_left", "forward_lean"]
    recommendations: List[str]
    raw_angles: Dict[str, Dict[str, float]] # {"knee": {"left": 92.3, "right": 88.1}, ...}

    def to_dict(self) -> Dict[str, Any]:
        return {
            "overall_symmetry_score": round(self.overall_symmetry_score, 2),
            "joint_symmetry": [
                {
                    "joint": js.joint_name,
                    "left_angle": round(js.left_angle, 2),
                    "right_angle": round(js.right_angle, 2),
                    "asymmetry_deg": round(js.asymmetry_deg, 2),
                    "symmetry_score": round(js.symmetry_score, 2),
                    "flag": js.flag,
                    "dominant_side": js.side_dominant,
                }
                for js in self.joint_symmetry
            ],
            "compensations": [
                {"pattern": c.pattern, "severity": c.severity, "description": c.description}
                for c in self.compensations
            ],
            "posture_flags": self.posture_flags,
            "recommendations": self.recommendations,
            "raw_angles": self.raw_angles,
        }


class SymmetryAnalyzer:
    """Compute bilateral symmetry and compensation patterns from pose landmarks.

    Accepts either:
      - A single frame: list of 33 landmarks, each with .x .y .z attributes
        OR each a dict {"x": float, "y": float, "z": float}
      - A sequence of frames (averaged for temporal stability).
    """

    def __init__(
        self,
        symmetry_warn_deg: float = _SYMMETRY_WARN_DEG,
        symmetry_crit_deg: float = _SYMMETRY_CRIT_DEG,
    ):
        self.warn = symmetry_warn_deg
        self.crit = symmetry_crit_deg

    # ── Public API ────────────────────────────────────────────────────────────

    def analyze_frame(self, landmarks: Sequence) -> SymmetryResult:
        """Analyze a single pose frame."""
        lms = self._normalize(landmarks)
        return self._run(lms)

    def analyze_sequence(self, frames: Sequence[Sequence]) -> SymmetryResult:
        """Average landmarks over a sequence then analyze."""
        if not frames:
            raise ValueError("frames must be non-empty")
        normalized = [self._normalize(f) for f in frames]
        n = len(normalized[0])
        avg = []
        for i in range(n):
            x = sum(f[i][0] for f in normalized) / len(normalized)
            y = sum(f[i][1] for f in normalized) / len(normalized)
            z = sum(f[i][2] for f in normalized) / len(normalized)
            avg.append((x, y, z))
        return self._run(avg)

    # ── Internal ──────────────────────────────────────────────────────────────

    @staticmethod
    def _normalize(landmarks: Sequence) -> List[Tuple[float, float, float]]:
        out = []
        for lm in landmarks:
            if hasattr(lm, "x"):
                out.append((float(lm.x), float(lm.y), float(lm.z)))
            elif isinstance(lm, dict):
                out.append((float(lm["x"]), float(lm["y"]), float(lm["z"])))
            elif isinstance(lm, (list, tuple)) and len(lm) >= 3:
                out.append((float(lm[0]), float(lm[1]), float(lm[2])))
            else:
                out.append((0.0, 0.0, 0.0))
        # Pad to 33 if short
        while len(out) < 33:
            out.append((0.0, 0.0, 0.0))
        return out

    @staticmethod
    def _angle(lms: List[Tuple], a: int, b: int, c: int) -> float:
        """3-point joint angle in degrees (at vertex b)."""
        def sub(p1, p2):
            return (p1[0]-p2[0], p1[1]-p2[1], p1[2]-p2[2])
        def dot(u, v):
            return u[0]*v[0] + u[1]*v[1] + u[2]*v[2]
        def norm(v):
            return math.sqrt(v[0]**2 + v[1]**2 + v[2]**2)
        ab = sub(lms[a], lms[b])
        cb = sub(lms[c], lms[b])
        m = norm(ab) * norm(cb)
        if m < 1e-9:
            return 0.0
        cos_a = max(-1.0, min(1.0, dot(ab, cb) / m))
        return math.degrees(math.acos(cos_a))

    def _joint_symmetry(self, lms: List[Tuple]) -> Tuple[List[JointSymmetry], Dict]:
        joint_syms: List[JointSymmetry] = []
        raw_angles: Dict[str, Dict[str, float]] = {}

        for joint_name, (left_trip, right_trip) in _JOINT_ANGLES.items():
            la = self._angle(lms, *left_trip)
            ra = self._angle(lms, *right_trip)
            asym = abs(la - ra)
            # Score: 100 at 0°, linearly decays to 0 at crit_deg
            score = max(0.0, 100.0 * (1.0 - asym / max(self.crit, 1.0)))

            if asym >= self.crit:
                flag = "critical"
            elif asym >= self.warn:
                flag = "warning"
            else:
                flag = "ok"

            if la > ra + 1.0:
                dominant = "left"
            elif ra > la + 1.0:
                dominant = "right"
            else:
                dominant = "equal"

            joint_syms.append(JointSymmetry(
                joint_name=joint_name,
                left_angle=la,
                right_angle=ra,
                asymmetry_deg=asym,
                symmetry_score=score,
                flag=flag,
                side_dominant=dominant,
            ))
            raw_angles[joint_name] = {"left": round(la, 2), "right": round(ra, 2)}

        return joint_syms, raw_angles

    def _detect_compensations(
        self,
        lms: List[Tuple],
        joint_syms: List[JointSymmetry],
    ) -> List[CompensationFlag]:
        flags: List[CompensationFlag] = []
        js_map = {js.joint_name: js for js in joint_syms}

        # ── Knee valgus / varus (medial collapse) ─────────────────────────────
        # Estimate: knee x should be between hip x and ankle x
        for side, hip_i, knee_i, ankle_i in [
            ("left",  23, 25, 27),
            ("right", 24, 26, 28),
        ]:
            hx, kx, ax = lms[hip_i][0], lms[knee_i][0], lms[ankle_i][0]
            hip_ankle_range = abs(ax - hx)
            if hip_ankle_range > 0.01:
                ratio = (kx - min(hx, ax)) / hip_ankle_range
                if ratio < 0.1 or ratio > 0.9:
                    severity = "severe" if (ratio < 0.0 or ratio > 1.0) else "moderate"
                    flags.append(CompensationFlag(
                        pattern=f"knee_valgus_{side}",
                        severity=severity,
                        description=f"{side.capitalize()} knee medially collapsed (knee x outside hip-ankle line)",
                    ))

        # ── Lateral trunk shift ────────────────────────────────────────────────
        mid_shoulder_x = (lms[11][0] + lms[12][0]) / 2
        mid_hip_x      = (lms[23][0] + lms[24][0]) / 2
        trunk_shift = abs(mid_shoulder_x - mid_hip_x)
        if trunk_shift > 0.06:
            sev = "severe" if trunk_shift > 0.12 else "moderate"
            side = "left" if mid_shoulder_x < mid_hip_x else "right"
            flags.append(CompensationFlag(
                pattern=f"lateral_trunk_shift_{side}",
                severity=sev,
                description=f"Trunk shifted {side} relative to hips (Δx={trunk_shift:.3f})",
            ))

        # ── Hip drop / Trendelenburg ───────────────────────────────────────────
        l_hip_y = lms[23][1]
        r_hip_y = lms[24][1]
        hip_height_diff = abs(l_hip_y - r_hip_y)
        if hip_height_diff > _HEIGHT_DIFF_WARN:
            low_side = "left" if l_hip_y > r_hip_y else "right"
            sev = "severe" if hip_height_diff > _HEIGHT_DIFF_CRIT else "moderate"
            flags.append(CompensationFlag(
                pattern=f"hip_drop_{low_side}",
                severity=sev,
                description=f"{low_side.capitalize()} hip drops (Trendelenburg sign, Δy={hip_height_diff:.3f})",
            ))

        # ── Shoulder elevation asymmetry ─────────────────────────────────────
        l_sh_y = lms[11][1]
        r_sh_y = lms[12][1]
        sh_diff = abs(l_sh_y - r_sh_y)
        if sh_diff > _HEIGHT_DIFF_WARN:
            high_side = "left" if l_sh_y < r_sh_y else "right"
            flags.append(CompensationFlag(
                pattern=f"shoulder_elevation_{high_side}",
                severity="moderate" if sh_diff > _HEIGHT_DIFF_CRIT else "mild",
                description=f"{high_side.capitalize()} shoulder elevated (Δy={sh_diff:.3f})",
            ))

        # ── Severe knee asymmetry → compensation ─────────────────────────────
        if "knee" in js_map and js_map["knee"].flag in ("warning", "critical"):
            side = js_map["knee"].side_dominant
            flags.append(CompensationFlag(
                pattern=f"knee_loading_compensation_{side}",
                severity="moderate",
                description=f"Uneven knee loading — {side} side carrying more load",
            ))

        return flags

    @staticmethod
    def _posture_flags(lms: List[Tuple]) -> List[str]:
        flags = []

        # Forward lean: shoulder x ahead of hip x (in body frame, x = lateral)
        # Using y-coordinate for vertical alignment — if shoulder y > hip y (lower) that's odd
        # Better: check if nose is significantly ahead of shoulders
        nose_z    = lms[0][2]
        sh_z_avg  = (lms[11][2] + lms[12][2]) / 2
        if nose_z < sh_z_avg - 0.05:
            flags.append("forward_head_posture")

        # Hip tilt — already captured in compensation, add simple flag
        l_hip_y, r_hip_y = lms[23][1], lms[24][1]
        if abs(l_hip_y - r_hip_y) > _HEIGHT_DIFF_WARN:
            side = "left" if l_hip_y > r_hip_y else "right"
            flags.append(f"hip_tilt_{side}")

        # Shoulder tilt
        l_sh_y, r_sh_y = lms[11][1], lms[12][1]
        if abs(l_sh_y - r_sh_y) > _HEIGHT_DIFF_WARN:
            side = "left" if l_sh_y > r_sh_y else "right"
            flags.append(f"shoulder_tilt_{side}")

        return flags

    @staticmethod
    def _recommendations(
        joint_syms: List[JointSymmetry],
        compensations: List[CompensationFlag],
    ) -> List[str]:
        recs = []
        for js in joint_syms:
            if js.flag == "critical":
                recs.append(
                    f"Critical {js.joint_name} asymmetry ({js.asymmetry_deg:.1f}°) — "
                    f"consult therapist before continuing."
                )
            elif js.flag == "warning":
                recs.append(
                    f"Monitor {js.joint_name} symmetry — {js.asymmetry_deg:.1f}° difference. "
                    f"Focus on {js.side_dominant}-side engagement."
                )
        for comp in compensations:
            if comp.severity in ("moderate", "severe"):
                recs.append(f"Compensation detected: {comp.description}")
        if not recs:
            recs.append("Posture symmetry is within normal range. Maintain current form.")
        return recs

    def _run(self, lms: List[Tuple]) -> SymmetryResult:
        joint_syms, raw_angles = self._joint_symmetry(lms)
        compensations = self._detect_compensations(lms, joint_syms)
        posture_flags = self._posture_flags(lms)

        scores = [js.symmetry_score for js in joint_syms]
        overall = sum(scores) / len(scores) if scores else 100.0

        recs = self._recommendations(joint_syms, compensations)

        return SymmetryResult(
            overall_symmetry_score=overall,
            joint_symmetry=joint_syms,
            compensations=compensations,
            posture_flags=posture_flags,
            recommendations=recs,
            raw_angles=raw_angles,
        )

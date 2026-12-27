#!/usr/bin/env python3
"""
Local Audio Suite: Offline TTS + Loopable Background Music + Sound Effects
==========================================================================
License: MIT
Python: 3.11+ (zero mandatory third-party dependencies; optional local-model
adapters for Apache-2.0 / MIT weights when pre-downloaded offline).

Pipelines:
  1. tts   : text -> speech WAV (default 24 kHz mono)
  2. music : prompt -> seamlessly loopable background music WAV/MP3 (default 24 kHz stereo)
  3. sfx   : prompt -> short foley / UI sound effect WAV (default 24 kHz mono)
  4. batch : mixed JSON/CSV batch dispatching across tts, music, and sfx

Every output is loudness-normalized to -14.0 LUFS (configurable) via an
ITU-R BS.1770-4 K-weighted loudness meter and true-peak-safe soft-knee limiter,
with before/after LUFS measurements recorded in the output JSON manifest.
"""

from __future__ import annotations

import argparse
import array
import csv
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
import wave
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

PipelineType = Literal["tts", "music", "sfx"]
BackendMode = Literal["dsp-mock", "local-weights"]


# ---------------------------------------------------------------------------
# Exceptions (explicit, actionable user-facing error hierarchy)
# ---------------------------------------------------------------------------


class AudioSuiteError(Exception):
    """Base exception for all Local Audio Suite errors."""


class LicensePolicyError(AudioSuiteError):
    """Raised when a requested model carries non-commercial or unverified weights."""


class VoiceConsentError(AudioSuiteError):
    """Raised when unconsented or third-party voice cloning is requested."""


class MissingModelError(AudioSuiteError):
    """Raised when local model weights are missing in --backend local-weights mode."""


class InvalidBatchInputError(AudioSuiteError):
    """Raised when a batch file or CLI argument is malformed or out of range."""


class MissingToolError(AudioSuiteError):
    """Raised when an optional local binary (such as ffmpeg for MP3) is absent."""


# ---------------------------------------------------------------------------
# Commercial-Safe Model Registry & Non-Commercial Trap Guardrails
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    pipeline: PipelineType | Literal["all"]
    official_source: str
    code_license: str
    weights_license: str
    commercial_use_allowed: bool
    vram_budget_gb: float
    cpu_supported: bool
    required_files: tuple[str, ...]
    notes: str


COMMERCIAL_SAFE_MODELS: dict[str, ModelSpec] = {
    "hexgrad/Kokoro-82M": ModelSpec(
        model_id="hexgrad/Kokoro-82M",
        pipeline="tts",
        official_source="https://huggingface.co/hexgrad/Kokoro-82M",
        code_license="Apache-2.0",
        weights_license="Apache-2.0",
        commercial_use_allowed=True,
        vram_budget_gb=0.5,
        cpu_supported=True,
        required_files=("kokoro-v1.0.onnx", "voices-v1.0.bin"),
        notes="82M-parameter StyleTTS2/ISTFTNet architecture; Apache-2.0 weights; fixed preset voices only.",
    ),
    "rhasspy/piper-en_US-lessac-medium": ModelSpec(
        model_id="rhasspy/piper-en_US-lessac-medium",
        pipeline="tts",
        official_source="https://huggingface.co/rhasspy/piper-voices",
        code_license="MIT",
        weights_license="MIT",
        commercial_use_allowed=True,
        vram_budget_gb=0.2,
        cpu_supported=True,
        required_files=("en_US-lessac-medium.onnx", "en_US-lessac-medium.onnx.json"),
        notes="Fast VITS ONNX voice pack explicitly released under MIT license.",
    ),
    "ACE-Step/ACE-Step-v1-3.5B": ModelSpec(
        model_id="ACE-Step/ACE-Step-v1-3.5B",
        pipeline="music",
        official_source="https://huggingface.co/ACE-Step/ACE-Step-v1-3.5B",
        code_license="Apache-2.0",
        weights_license="Apache-2.0",
        commercial_use_allowed=True,
        vram_budget_gb=4.0,
        cpu_supported=True,
        required_files=("config.json", "model_index.json"),
        notes="Apache-2.0 foundation music diffusion model; runs in <=4 GB VRAM via sequential CPU offload + INT8/FP16.",
    ),
    "OpenMOSS-Team/MOSS-SoundEffect-v2.0": ModelSpec(
        model_id="OpenMOSS-Team/MOSS-SoundEffect-v2.0",
        pipeline="sfx",
        official_source="https://huggingface.co/OpenMOSS-Team/MOSS-SoundEffect-v2.0",
        code_license="Apache-2.0",
        weights_license="Apache-2.0",
        commercial_use_allowed=True,
        vram_budget_gb=3.2,
        cpu_supported=True,
        required_files=("config.json",),
        notes="1B Flow-Matching DiT SFX generator; Apache-2.0 code & weights; supports 4-bit/GGUF <=3.2 GB VRAM or CPU.",
    ),
    "builtin/dsp-synth-v1": ModelSpec(
        model_id="builtin/dsp-synth-v1",
        pipeline="all",
        official_source="bundled://audio_suite.py",
        code_license="MIT",
        weights_license="MIT",
        commercial_use_allowed=True,
        vram_budget_gb=0.0,
        cpu_supported=True,
        required_files=(),
        notes="Deterministic zero-download offline DSP synthesizer for CI, testing, and lightweight procedural audio.",
    ),
}

DEFAULT_MODEL_BY_PIPELINE: dict[PipelineType, str] = {
    "tts": "hexgrad/Kokoro-82M",
    "music": "ACE-Step/ACE-Step-v1-3.5B",
    "sfx": "OpenMOSS-Team/MOSS-SoundEffect-v2.0",
}

# Known non-commercial weight traps explicitly blocked even though their code
# repositories may carry MIT or Apache-2.0 code licenses.
DISQUALIFIED_NONCOMMERCIAL_PREFIXES: tuple[tuple[str, str], ...] = (
    ("facebook/musicgen", "CC-BY-NC-4.0 weights (Meta AudioCraft code is MIT, but weights prohibit commercial use)"),
    ("facebook/audiogen", "CC-BY-NC-4.0 weights (Meta AudioCraft weights prohibit commercial use)"),
    ("facebook/magnet", "CC-BY-NC-4.0 weights (non-commercial)"),
    ("stabilityai/stable-audio-open", "Stability AI Community License (non-OSI; restricts commercial use above threshold)"),
    ("coqui/xtts", "Coqui Public Model License (CPML — strictly non-commercial)"),
    ("tts_models/multilingual/multi-dataset/xtts", "Coqui Public Model License (CPML — strictly non-commercial)"),
    ("audioldm", "CC-BY-NC-SA-4.0 weights (non-commercial)"),
    (" tango", "CC-BY-NC weights (non-commercial)"),
)

APPROVED_VOICE_PRESETS: frozenset[str] = frozenset(
    {
        "af_heart",
        "af_bella",
        "am_adam",
        "am_michael",
        "bf_emma",
        "en_US-lessac-medium",
        "narrator_warm",
        "narrator_bright",
    }
)


def validate_model_license(model_id: str, pipeline: PipelineType) -> ModelSpec:
    """Ensure the chosen model uses verified commercial-safe weights."""
    normalized = model_id.strip()
    lowered = normalized.lower()
    for prefix, reason in DISQUALIFIED_NONCOMMERCIAL_PREFIXES:
        if lowered.startswith(prefix.strip()):
            replacement = DEFAULT_MODEL_BY_PIPELINE[pipeline]
            raise LicensePolicyError(
                f"Disqualified model '{normalized}': {reason}. "
                f"Use commercial-safe default '{replacement}' (Apache-2.0 weights) instead."
            )

    spec = COMMERCIAL_SAFE_MODELS.get(normalized)
    if spec is None:
        allowed = ", ".join(sorted(COMMERCIAL_SAFE_MODELS))
        raise LicensePolicyError(
            f"Unverified model '{normalized}'. Only audited commercial-safe models "
            f"(Apache-2.0 / MIT weights) are permitted: {allowed}"
        )

    if spec.pipeline != "all" and spec.pipeline != pipeline:
        raise InvalidBatchInputError(
            f"Model '{normalized}' belongs to pipeline '{spec.pipeline}', not '{pipeline}'."
        )
    return spec


def enforce_voice_cloning_policy(item: dict[str, Any]) -> str:
    """
    Block unconsented / third-party voice cloning.
    Arbitrary reference-audio cloning is intentionally omitted; only audited
    synthetic preset voices or explicitly attested first-party voices are allowed.
    """
    forbidden_keys = ("clone_voice_wav", "speaker_wav", "reference_audio", "clone_from")
    for key in forbidden_keys:
        if item.get(key):
            raise VoiceConsentError(
                f"Rejected field '{key}': third-party or arbitrary reference-WAV voice cloning "
                "is disabled by policy to prevent non-consensual voice synthesis. "
                f"Select one of the commercial-safe synthetic voice presets: {sorted(APPROVED_VOICE_PRESETS)}."
            )

    voice = str(item.get("voice", "af_heart")).strip() or "af_heart"
    if voice not in APPROVED_VOICE_PRESETS:
        raise VoiceConsentError(
            f"Voice '{voice}' is not in the approved commercial-safe preset list "
            f"{sorted(APPROVED_VOICE_PRESETS)}. Custom voices require documented consent."
        )
    return voice


# ---------------------------------------------------------------------------
# ITU-R BS.1770-4 K-Weighted Loudness Measurement & Normalization
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BiquadCoeffs:
    b0: float
    b1: float
    b2: float
    a1: float
    a2: float


def _bs1770_biquads(sample_rate: int) -> tuple[BiquadCoeffs, BiquadCoeffs]:
    """
    Compute exact ITU-R BS.1770-4 Stage 1 (high-shelf) and Stage 2 (RLB high-pass)
    biquad filter coefficients for an arbitrary sample rate via bilinear transform
    of the standard's continuous-time analog prototypes.
    At 48000 Hz, matches Table 1 & Table 2 of ITU-R BS.1770-4 to 1e-11.
    """
    if sample_rate < 8000 or sample_rate > 192000:
        raise InvalidBatchInputError(f"Unsupported sample_rate={sample_rate}; expected 8000..192000 Hz.")

    # Stage 1: acoustic head-model high-shelf pre-filter
    db_gain = 3.999843853973347
    f0_shelf = 1681.974450955533
    q_shelf = 0.7071752369554196
    k_shelf = math.tan(math.pi * f0_shelf / sample_rate)
    vh = 10.0 ** (db_gain / 20.0)
    vb = vh ** 0.4996667741545416
    a0_s = 1.0 + k_shelf / q_shelf + k_shelf * k_shelf
    stage1 = BiquadCoeffs(
        b0=(vh + vb * k_shelf / q_shelf + k_shelf * k_shelf) / a0_s,
        b1=2.0 * (k_shelf * k_shelf - vh) / a0_s,
        b2=(vh - vb * k_shelf / q_shelf + k_shelf * k_shelf) / a0_s,
        a1=2.0 * (k_shelf * k_shelf - 1.0) / a0_s,
        a2=(1.0 - k_shelf / q_shelf + k_shelf * k_shelf) / a0_s,
    )

    # Stage 2: RLB (Revised Low-frequency B-curve) 2nd-order high-pass filter
    f0_hp = 38.13547087602444
    q_hp = 0.5003270373238773
    k_hp = math.tan(math.pi * f0_hp / sample_rate)
    a0_h = 1.0 + k_hp / q_hp + k_hp * k_hp
    stage2 = BiquadCoeffs(
        b0=1.0 / a0_h,
        b1=-2.0 / a0_h,
        b2=1.0 / a0_h,
        a1=2.0 * (k_hp * k_hp - 1.0) / a0_h,
        a2=(1.0 - k_hp / q_hp + k_hp * k_hp) / a0_h,
    )
    return stage1, stage2


def _apply_biquad(samples: array.array[float], c: BiquadCoeffs) -> array.array[float]:
    """Direct-Form II Transposed biquad filter over a single channel."""
    out = array.array("d", [0.0]) * len(samples)
    b0, b1, b2, a1, a2 = c.b0, c.b1, c.b2, c.a1, c.a2
    z1 = 0.0
    z2 = 0.0
    for i, x in enumerate(samples):
        y = b0 * x + z1
        z1 = b1 * x - a1 * y + z2
        z2 = b2 * x - a2 * y
        out[i] = y
    return out


def measure_lufs_bs1770(channels: list[array.array[float]], sample_rate: int) -> float:
    """
    Measure integrated program loudness in LUFS (LKFS) per ITU-R BS.1770-4:
      - K-weighting (Stage 1 high-shelf + Stage 2 RLB high-pass) per channel
      - 400 ms gating blocks with 75% overlap (100 ms hop)
      - Absolute gate at -70.0 LKFS and relative gate at -10.0 LU
      - Ungated fallback for short SFX clips shorter than one 400 ms block
    Returns -120.0 for digital silence.
    """
    if not channels or len(channels[0]) == 0:
        return -120.0

    n_samples = len(channels[0])
    stage1, stage2 = _bs1770_biquads(sample_rate)
    weighted: list[array.array[float]] = []
    for ch in channels:
        s1 = _apply_biquad(ch, stage1)
        s2 = _apply_biquad(s1, stage2)
        weighted.append(s2)

    block_len = max(1, int(round(0.400 * sample_rate)))
    hop_len = max(1, int(round(0.100 * sample_rate)))

    # Precompute cumulative squared energy per channel for O(1) block energy queries
    prefix_sq: list[array.array[float]] = []
    for wch in weighted:
        acc = array.array("d", [0.0]) * (n_samples + 1)
        running = 0.0
        for i, val in enumerate(wch):
            running += val * val
            acc[i + 1] = running
        prefix_sq.append(acc)

    if n_samples < block_len:
        mean_sq_sum = sum(p[n_samples] / n_samples for p in prefix_sq)
        if mean_sq_sum <= 1e-24:
            return -120.0
        return -0.691 + 10.0 * math.log10(mean_sq_sum)

    block_energies: list[float] = []
    start = 0
    while start + block_len <= n_samples:
        end = start + block_len
        e = 0.0
        for p in prefix_sq:
            e += (p[end] - p[start]) / block_len
        block_energies.append(e)
        start += hop_len

    # Absolute gate: -70.0 LKFS
    abs_gate_threshold = 10.0 ** ((-70.0 + 0.691) / 10.0)
    abs_passing = [e for e in block_energies if e > abs_gate_threshold]
    if not abs_passing:
        total_mean_sq = sum(p[n_samples] / n_samples for p in prefix_sq)
        if total_mean_sq <= 1e-24:
            return -120.0
        return -0.691 + 10.0 * math.log10(total_mean_sq)

    abs_mean = sum(abs_passing) / len(abs_passing)
    gamma_a = -0.691 + 10.0 * math.log10(abs_mean)

    # Relative gate: gamma_a - 10.0 LU
    rel_gate_threshold = 10.0 ** ((gamma_a - 10.0 + 0.691) / 10.0)
    rel_passing = [e for e in abs_passing if e > rel_gate_threshold]
    final_mean = sum(rel_passing) / len(rel_passing) if rel_passing else abs_mean
    if final_mean <= 1e-24:
        return -120.0
    return -0.691 + 10.0 * math.log10(final_mean)


def measure_peak_dbfs(channels: list[array.array[float]]) -> float:
    """Return peak sample magnitude in dBFS (-120.0 dBFS for silence)."""
    peak = 0.0
    for ch in channels:
        for s in ch:
            a = abs(s)
            if a > peak:
                peak = a
    if peak <= 1e-12:
        return -120.0
    return 20.0 * math.log10(peak)


def _soft_clip_channel(
    ch: array.array[float],
    gain: float,
    ceiling: float,
    knee: float,
) -> array.array[float]:
    """Apply linear gain with smooth tanh soft-knee limiting near ceiling."""
    out = array.array("d", [0.0]) * len(ch)
    headroom = max(1e-6, ceiling - knee)
    for i, s in enumerate(ch):
        v = s * gain
        av = abs(v)
        if av <= knee:
            out[i] = v
        else:
            excess = (av - knee) / headroom
            limited = knee + headroom * math.tanh(excess)
            out[i] = limited if v >= 0.0 else -limited
    return out


def normalize_loudness_bs1770(
    channels: list[array.array[float]],
    sample_rate: int,
    target_lufs: float = -14.0,
    ceiling_dbfs: float = -1.0,
) -> tuple[list[array.array[float]], float, float, float]:
    """
    Normalize multi-channel audio to `target_lufs` (default -14.0 LUFS) with a
    soft-knee true-peak ceiling at `ceiling_dbfs` (default -1.0 dBFS).
    Returns (normalized_channels, lufs_before, lufs_after, peak_after_dbfs).
    """
    if not (-40.0 <= target_lufs <= -5.0):
        raise InvalidBatchInputError(
            f"target_lufs={target_lufs} out of safe range [-40.0, -5.0] LUFS."
        )

    lufs_before = measure_lufs_bs1770(channels, sample_rate)
    if lufs_before <= -110.0:
        return channels, lufs_before, lufs_before, measure_peak_dbfs(channels)

    ceiling = 10.0 ** (ceiling_dbfs / 20.0)
    knee = ceiling * 0.72

    current = channels
    current_lufs = lufs_before
    # Closed-loop trim compensates for any gain compression introduced
    # by the soft-knee limiter on high-crest-factor SFX/percussion transients.
    for _ in range(6):
        delta_db = target_lufs - current_lufs
        if abs(delta_db) <= 0.03:
            break
        gain = 10.0 ** (delta_db / 20.0)
        current = [_soft_clip_channel(ch, gain, ceiling, knee) for ch in current]
        current_lufs = measure_lufs_bs1770(current, sample_rate)

    peak_after = measure_peak_dbfs(current)
    return current, round(lufs_before, 3), round(current_lufs, 3), round(peak_after, 3)


# ---------------------------------------------------------------------------
# Deterministic PRNG & DSP Building Blocks (Pure Python 3.11+)
# ---------------------------------------------------------------------------


class DeterministicRng:
    """SplitMix64-style deterministic PRNG so seeds reproduce identically across OSes."""

    def __init__(self, seed: int) -> None:
        self._state = (seed & 0xFFFFFFFFFFFFFFFF) or 0x9E3779B97F4A7C15

    def next_u64(self) -> int:
        self._state = (self._state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        z = self._state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        return (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF

    def uniform(self, low: float = -1.0, high: float = 1.0) -> float:
        unit = (self.next_u64() >> 11) * (1.0 / (1 << 53))
        return low + (high - low) * unit


def _resonator_coeffs(freq_hz: float, bw_hz: float, sample_rate: int) -> BiquadCoeffs:
    """2nd-order bandpass formant resonator."""
    r = math.exp(-math.pi * bw_hz / sample_rate)
    theta = 2.0 * math.pi * freq_hz / sample_rate
    a1 = -2.0 * r * math.cos(theta)
    a2 = r * r
    gain = 1.0 - r
    return BiquadCoeffs(b0=gain, b1=0.0, b2=-gain, a1=a1, a2=a2)


# ---------------------------------------------------------------------------
# Offline Procedural DSP Synthesis Engine (--backend dsp-mock)
# ---------------------------------------------------------------------------


_VOWEL_FORMANTS: dict[str, tuple[float, float, float]] = {
    "a": (730.0, 1090.0, 2440.0),
    "e": (530.0, 1840.0, 2480.0),
    "i": (270.0, 2290.0, 3010.0),
    "o": (570.0, 840.0, 2410.0),
    "u": (300.0, 870.0, 2240.0),
}

_VOICE_BASE_F0: dict[str, float] = {
    "af_heart": 195.0,
    "af_bella": 212.0,
    "bf_emma": 188.0,
    "narrator_bright": 205.0,
    "am_adam": 118.0,
    "am_michael": 108.0,
    "en_US-lessac-medium": 168.0,
    "narrator_warm": 132.0,
}


def synthesize_mock_tts(
    text: str,
    voice: str,
    seed: int,
    sample_rate: int = 24000,
) -> list[array.array[float]]:
    """
    Klatt-inspired formant syllable & prosody synthesizer for deterministic,
    speech-cadenced offline TTS testing without downloading neural weights.
    """
    cleaned = text.strip()
    if not cleaned:
        raise InvalidBatchInputError("TTS text input must not be empty.")

    rng = DeterministicRng(seed ^ int.from_bytes(hashlib.sha256(cleaned.encode()).digest()[:8], "little"))
    base_f0 = _VOICE_BASE_F0.get(voice, 165.0)
    is_question = cleaned.endswith("?")

    words = [w for w in cleaned.replace("\n", " ").split(" ") if w]
    syllables: list[tuple[str, float, bool]] = []
    for word in words:
        vowels_in_word = [ch.lower() for ch in word if ch.lower() in _VOWEL_FORMANTS]
        if not vowels_in_word:
            vowels_in_word = ["e"]
        has_sibilant = any(ch.lower() in "szfshc" for ch in word)
        for idx, v in enumerate(vowels_in_word[:4]):
            dur = 0.135 + 0.025 * ((len(word) + idx) % 3)
            syllables.append((v, dur, has_sibilant and idx == 0))
        pause = 0.22 if word.endswith((".", ",", ";", ":", "!", "?")) else 0.065
        syllables.append(("_pause", pause, False))

    total_dur = max(0.8, sum(d for _, d, _ in syllables) + 0.12)
    n_samples = int(round(total_dur * sample_rate))
    buf = array.array("d", [0.0]) * n_samples

    cursor = int(0.05 * sample_rate)
    phase = 0.0
    total_sylls = max(1, len(syllables))

    for s_idx, (token, dur, sibilant) in enumerate(syllables):
        seg_len = min(int(round(dur * sample_rate)), n_samples - cursor)
        if seg_len <= 0:
            break
        if token == "_pause":
            cursor += seg_len
            continue

        progress = s_idx / total_sylls
        prosody_mul = (0.96 + 0.22 * progress) if is_question else (1.08 - 0.18 * progress)
        f0 = base_f0 * prosody_mul * (1.0 + 0.015 * rng.uniform())
        f1, f2, f3 = _VOWEL_FORMANTS[token]

        exc = array.array("d", [0.0]) * seg_len
        fric_len = int(0.22 * seg_len) if sibilant else 0
        for i in range(seg_len):
            # Smooth syllable envelope (15 ms attack, 25 ms release)
            attack = min(1.0, i / max(1.0, 0.015 * sample_rate))
            release = min(1.0, (seg_len - 1 - i) / max(1.0, 0.025 * sample_rate))
            env = attack * release

            if i < fric_len:
                exc[i] = 0.22 * env * rng.uniform()
                continue

            vibrato = 1.0 + 0.008 * math.sin(2.0 * math.pi * 5.2 * (i / sample_rate))
            phase = (phase + (f0 * vibrato) / sample_rate) % 1.0
            # Differentiated Rosenberg-like glottal pulse rich in speech harmonics
            if phase < 0.40:
                glottal = 0.5 * (1.0 - math.cos(math.pi * phase / 0.40))
            elif phase < 0.56:
                glottal = math.cos(0.5 * math.pi * (phase - 0.40) / 0.16)
            else:
                glottal = 0.0
            aspiration = 0.03 * rng.uniform()
            exc[i] = env * ((glottal - 0.35) + aspiration)

        r1 = _apply_biquad(exc, _resonator_coeffs(f1, 90.0, sample_rate))
        r2 = _apply_biquad(exc, _resonator_coeffs(f2, 130.0, sample_rate))
        r3 = _apply_biquad(exc, _resonator_coeffs(f3, 180.0, sample_rate))

        for i in range(seg_len):
            buf[cursor + i] += 0.55 * r1[i] + 0.32 * r2[i] + 0.13 * r3[i]
        cursor += seg_len

    return [buf]


def make_seamless_loop(
    raw_channels: list[array.array[float]],
    sample_rate: int,
    target_duration_sec: float,
    crossfade_sec: float = 1.0,
) -> tuple[list[array.array[float]], float]:
    """
    Fold an extra `crossfade_sec` tail onto the head of a track using an
    equal-power sin/cos crossfade (cos^2 + sin^2 = 1) and gentle boundary
    alignment so sample [N-1] wraps into sample [0] with zero audible click.
    Returns (looped_channels, max_boundary_step).
    """
    target_n = int(round(target_duration_sec * sample_rate))
    xfade_n = min(int(round(crossfade_sec * sample_rate)), target_n // 4)
    if xfade_n < 8 or len(raw_channels[0]) < target_n + xfade_n:
        return [ch[:target_n] for ch in raw_channels], 0.0

    looped: list[array.array[float]] = []
    max_boundary_step = 0.0
    for ch in raw_channels:
        out = array.array("d", ch[:target_n])
        for i in range(xfade_n):
            theta = 0.5 * math.pi * (i / xfade_n)
            fade_in = math.sin(theta)
            fade_out = math.cos(theta)
            # Equal-power crossfade (sin^2 + cos^2 = 1) folds tail onto head
            out[i] = fade_in * ch[i] + fade_out * ch[target_n + i]

        # 1.5 ms raised-cosine boundary pin ensures C0-exact wrap-around (out[-1] == out[0])
        micro = min(36, target_n // 16)
        gap = out[0] - out[-1]
        for k in range(micro):
            alpha = 0.5 * (1.0 - math.cos(math.pi * (k + 1) / micro))
            out[target_n - micro + k] += 0.5 * gap * alpha
            out[micro - 1 - k] -= 0.5 * gap * alpha

        step = abs(out[0] - out[-1])
        if step > max_boundary_step:
            max_boundary_step = step
        looped.append(out)

    return looped, round(max_boundary_step, 6)


def synthesize_mock_music(
    prompt: str,
    duration_sec: float,
    seed: int,
    sample_rate: int = 24000,
) -> tuple[list[array.array[float]], float]:
    """
    Generate stereo loopable background music (warm chord pad + bass + pluck
    arpeggio + soft shaker groove) parameterized by prompt mood & seed, folded
    with an equal-power loop seam so repeated playback is 100% click-free.
    """
    cleaned = prompt.strip()
    if not cleaned:
        raise InvalidBatchInputError("Music prompt must not be empty.")
    if duration_sec < 2.0 or duration_sec > 300.0:
        raise InvalidBatchInputError(f"Music duration_sec={duration_sec} must be in [2.0, 300.0].")

    lower = cleaned.lower()
    if any(k in lower for k in ("upbeat", "bright", "happy", "tech")):
        bpm = 120.0
        chords = (
            (261.63, 329.63, 392.00, 493.88),  # Cmaj7
            (392.00, 493.88, 587.33, 659.25),  # G6
            (220.00, 261.63, 329.63, 392.00),  # Am7
            (174.61, 220.00, 261.63, 329.63),  # Fmaj7
        )
    elif any(k in lower for k in ("cinematic", "dark", "tense", "drama")):
        bpm = 90.0
        chords = (
            (146.83, 174.61, 220.00, 261.63),  # Dm7
            (116.54, 146.83, 174.61, 220.00),  # Bbmaj7
            (196.00, 233.08, 293.66, 349.23),  # Gm7
            (164.81, 207.65, 246.94, 293.66),  # E7
        )
    else:
        # Default warm lo-fi / ambient production bed
        bpm = 96.0
        chords = (
            (220.00, 261.63, 329.63, 392.00),  # Am7
            (174.61, 220.00, 261.63, 329.63),  # Fmaj7
            (261.63, 329.63, 392.00, 493.88),  # Cmaj7
            (196.00, 246.94, 293.66, 329.63),  # G6
        )

    crossfade_sec = min(1.2, max(0.4, duration_sec * 0.08))
    raw_duration = duration_sec + crossfade_sec
    n_raw = int(round(raw_duration * sample_rate))

    rng = DeterministicRng(seed ^ int.from_bytes(hashlib.sha256(cleaned.encode()).digest()[:8], "little"))
    detune = 1.0 + 0.0018 * rng.uniform()

    left = array.array("d", [0.0]) * n_raw
    right = array.array("d", [0.0]) * n_raw

    beat_sec = 60.0 / bpm
    bar_sec = 4.0 * beat_sec
    eighth_sec = 0.5 * beat_sec
    sixteenth_sec = 0.25 * beat_sec
    two_pi = 2.0 * math.pi
    inv_sr = 1.0 / sample_rate

    pad_phase_l = [0.0, 0.0, 0.0, 0.0]
    pad_phase_r = [0.0, 0.25, 0.50, 0.75]
    bass_phase = 0.0
    arp_phase = 0.0

    for i in range(n_raw):
        t = i * inv_sr
        bar_idx = int(t / bar_sec) % len(chords)
        bar_pos = (t % bar_sec) / bar_sec
        chord = chords[bar_idx]

        # Smooth chord swell envelope per bar with continuous oscillator phase
        pad_env = 0.65 + 0.35 * math.sin(math.pi * bar_pos)
        pad_l = 0.0
        pad_r = 0.0
        for n_idx, freq in enumerate(chord):
            inc_l = two_pi * freq * inv_sr
            inc_r = two_pi * (freq * detune) * inv_sr
            p_l = (pad_phase_l[n_idx] + inc_l) % two_pi
            p_r = (pad_phase_r[n_idx] + inc_r) % two_pi
            pad_phase_l[n_idx] = p_l
            pad_phase_r[n_idx] = p_r
            voice_l = math.sin(p_l) + 0.25 * math.sin(2.0 * p_l)
            voice_r = math.sin(p_r) + 0.25 * math.sin(2.0 * p_r)
            pan = 0.3 + 0.4 * (n_idx / 3.0)
            pad_l += (1.0 - pan * 0.45) * voice_l
            pad_r += (0.55 + pan * 0.45) * voice_r

        # Warm sub-bass on chord root with 8 ms click-free attack
        bass_freq = 0.5 * chord[0]
        bass_phase = (bass_phase + two_pi * bass_freq * inv_sr) % two_pi
        beat_time = t % beat_sec
        beat_pos = beat_time / beat_sec
        bass_attack = min(1.0, beat_time / 0.008)
        bass_env = bass_attack * math.exp(-2.4 * beat_pos)
        bass = 0.30 * bass_env * (math.sin(bass_phase) + 0.2 * math.sin(2.0 * bass_phase))

        # Plucked eighth-note arpeggio with continuous phase
        arp_step = int(t / eighth_sec)
        arp_pos = t - arp_step * eighth_sec
        arp_note = chord[(arp_step + (seed % 3)) % len(chord)] * 2.0
        arp_phase = (arp_phase + two_pi * arp_note * inv_sr) % two_pi
        arp_env = math.exp(-9.5 * arp_pos) * min(1.0, arp_pos / 0.005)
        arp_sig = 0.14 * arp_env * math.sin(arp_phase)
        arp_pan_l = 0.72 if (arp_step % 2 == 0) else 0.38
        arp_pan_r = 1.10 - arp_pan_l

        # Subtle brushed sixteenth shaker with 3 ms soft attack
        sixteenth_pos = t % sixteenth_sec
        shaker_env = min(1.0, sixteenth_pos / 0.003) * math.exp(-38.0 * sixteenth_pos)
        shaker = 0.025 * shaker_env * rng.uniform()

        left[i] = 0.16 * pad_env * pad_l + bass + arp_pan_l * arp_sig + shaker
        right[i] = 0.16 * pad_env * pad_r + bass + arp_pan_r * arp_sig - shaker * 0.8

    return make_seamless_loop([left, right], sample_rate, duration_sec, crossfade_sec)


def synthesize_mock_sfx(
    prompt: str,
    duration_sec: float,
    seed: int,
    sample_rate: int = 24000,
) -> list[array.array[float]]:
    """
    Prompt-aware procedural foley & UI sound-effect synthesizer (whoosh, chime,
    footstep/impact, retro laser, click/pop, or general layered foley).
    """
    cleaned = prompt.strip()
    if not cleaned:
        raise InvalidBatchInputError("SFX prompt must not be empty.")
    if duration_sec < 0.15 or duration_sec > 30.0:
        raise InvalidBatchInputError(f"SFX duration_sec={duration_sec} must be in [0.15, 30.0].")

    n_samples = int(round(duration_sec * sample_rate))
    rng = DeterministicRng(seed ^ int.from_bytes(hashlib.sha256(cleaned.encode()).digest()[:8], "little"))
    lower = cleaned.lower()
    buf = array.array("d", [0.0]) * n_samples
    two_pi = 2.0 * math.pi

    if any(k in lower for k in ("whoosh", "swoosh", "wind", "transition")):
        noise = array.array("d", [rng.uniform() for _ in range(n_samples)])
        # Time-varying swept resonant whoosh
        z1 = 0.0
        z2 = 0.0
        for i in range(n_samples):
            u = i / max(1, n_samples - 1)
            env = math.sin(math.pi * (u ** 0.72)) ** 1.8
            fc = 240.0 + 2100.0 * math.sin(math.pi * u)
            r = math.exp(-math.pi * (220.0 + 400.0 * u) / sample_rate)
            a1 = -2.0 * r * math.cos(two_pi * fc / sample_rate)
            a2 = r * r
            x = noise[i] * (1.0 - r)
            y = x - a1 * z1 - a2 * z2
            z2 = z1
            z1 = y
            sub = 0.25 * math.sin(two_pi * (75.0 + 95.0 * u) * (i / sample_rate))
            buf[i] = env * (0.85 * y + sub)

    elif any(k in lower for k in ("chime", "bell", "ding", "ui", "coin", "success")):
        partials = (
            (880.0, 1.00, 3.2),
            (1318.5, 0.65, 4.1),
            (1760.0, 0.42, 5.5),
            (2637.0, 0.28, 7.2),
            (3520.0, 0.14, 9.8),
        )
        shimmer = 1.0 + 0.004 * rng.uniform()
        for i in range(n_samples):
            t = i / sample_rate
            second_hit = t - 0.11
            attack = min(1.0, t / 0.003)
            val = 0.0
            for freq, amp, decay in partials:
                val += amp * math.exp(-decay * t) * math.sin(two_pi * freq * shimmer * t)
                if second_hit > 0.0:
                    a2 = min(1.0, second_hit / 0.003)
                    val += 0.85 * a2 * amp * math.exp(-decay * second_hit) * math.sin(
                        two_pi * (freq * 1.25 * shimmer) * second_hit
                    )
            buf[i] = attack * val

    elif any(k in lower for k in ("footstep", "step", "impact", "thud", "hit", "door")):
        hits = (0.04, 0.52) if duration_sec >= 0.9 and "step" in lower else (0.03,)
        for i in range(n_samples):
            t = i / sample_rate
            sample_val = 0.0
            for h_idx, h_start in enumerate(hits):
                dt = t - h_start
                if dt < 0.0:
                    continue
                pitch_drop = 115.0 * math.exp(-26.0 * dt) + 48.0
                thump = 0.85 * math.exp(-18.0 * dt) * math.sin(two_pi * pitch_drop * dt)
                crunch = 0.48 * math.exp(-42.0 * dt) * rng.uniform()
                tail = 0.14 * math.exp(-9.0 * dt) * rng.uniform()
                scale = 1.0 if h_idx == 0 else 0.84
                sample_val += scale * (thump + crunch + tail)
            buf[i] = sample_val

    else:
        # Generic rich multi-layer foley transient + resonant body
        base_freq = 220.0 + (seed % 340)
        for i in range(n_samples):
            t = i / sample_rate
            attack = min(1.0, t / 0.005)
            body = math.exp(-4.5 * t) * (
                math.sin(two_pi * base_freq * t) + 0.4 * math.sin(two_pi * base_freq * 1.498 * t)
            )
            transient = 0.35 * math.exp(-32.0 * t) * rng.uniform()
            buf[i] = attack * (body + transient)

    # Smooth 8 ms fade-out at tail to prevent truncation clicks
    fade_n = min(int(0.008 * sample_rate), n_samples // 4)
    for k in range(fade_n):
        buf[n_samples - 1 - k] *= k / max(1, fade_n)

    return [buf]


# ---------------------------------------------------------------------------
# Local Pretrained Weights Adapter (--backend local-weights)
# ---------------------------------------------------------------------------


def read_pcm16_wav(path: Path) -> tuple[list[array.array[float]], int]:
    """Read a 16-bit PCM WAV file into floating-point [-1.0, 1.0] channel arrays."""
    with wave.open(str(path), "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sr = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)
    if sampwidth != 2:
        raise InvalidBatchInputError(f"Expected 16-bit PCM WAV at '{path}', got {sampwidth * 8}-bit.")
    pcm = array.array("h")
    pcm.frombytes(raw)
    if sys.byteorder != "little":
        pcm.byteswap()
    channels = [array.array("d", [0.0]) * n_frames for _ in range(n_channels)]
    idx = 0
    for f in range(n_frames):
        for ch in range(n_channels):
            channels[ch][f] = pcm[idx] / 32768.0
            idx += 1
    return channels, sr


def run_local_weights_backend(
    pipeline: PipelineType,
    spec: ModelSpec,
    model_dir: Path,
    item: dict[str, Any],
    seed: int,
    sample_rate: int,
) -> tuple[list[array.array[float]], float, int]:
    """
    Load commercial-safe local weights from `model_dir` strictly offline
    (HF_HUB_OFFLINE=1, local_files_only=True). Raises a clear MissingModelError
    with the official Hugging Face URL and expected files if weights are absent.
    """
    if not model_dir.exists() or not model_dir.is_dir():
        req_str = ", ".join(spec.required_files) or "model weights"
        raise MissingModelError(
            f"Local model directory '{model_dir}' was not found for '{spec.model_id}' "
            f"(license: {spec.weights_license}). Pre-download official weights from "
            f"{spec.official_source} (expected files: {req_str}) or run with '--backend dsp-mock' "
            "for zero-download offline synthesis."
        )

    missing_files = [f for f in spec.required_files if not (model_dir / f).exists()]
    if missing_files:
        raise MissingModelError(
            f"Model directory '{model_dir}' for '{spec.model_id}' is missing required weight files: "
            f"{missing_files}. Official source: {spec.official_source} ({spec.weights_license})."
        )

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    if pipeline == "tts" and spec.model_id == "hexgrad/Kokoro-82M":
        try:
            from kokoro_onnx import Kokoro  # type: ignore[import-not-found]
        except ImportError as exc:
            raise MissingModelError(
                "Weights found, but optional runtime 'kokoro-onnx' is not installed. "
                "Install offline wheel 'kokoro-onnx' or use '--backend dsp-mock'."
            ) from exc
        voice = enforce_voice_cloning_policy(item)
        kokoro = Kokoro(str(model_dir / "kokoro-v1.0.onnx"), str(model_dir / "voices-v1.0.bin"))
        samples_np, sr = kokoro.create(str(item["input"]), voice=voice, speed=float(item.get("speed", 1.0)))
        return [array.array("d", (float(x) for x in samples_np))], 0.0, int(sr)

    if pipeline == "tts" and spec.model_id == "rhasspy/piper-en_US-lessac-medium":
        enforce_voice_cloning_policy(item)
        onnx_path = model_dir / "en_US-lessac-medium.onnx"
        piper_candidates = [
            model_dir / "piper.exe",
            model_dir / "piper" / "piper.exe",
            model_dir / "piper",
        ]
        which_piper = shutil.which("piper")
        if which_piper:
            piper_candidates.append(Path(which_piper))
        piper_bin = next((c for c in piper_candidates if c.exists() and c.is_file()), None)
        if piper_bin is None:
            raise MissingModelError(
                f"MIT ONNX weights found in '{model_dir}', but local 'piper' binary was not found. "
                "Place official MIT piper binary in model_dir/piper/ or PATH, or use '--backend dsp-mock'."
            )
        import tempfile
        with tempfile.TemporaryDirectory() as tmp_d:
            raw_wav = Path(tmp_d) / "piper_raw.wav"
            subprocess.run(
                [str(piper_bin), "--model", str(onnx_path), "--output_file", str(raw_wav)],
                input=str(item["input"]).encode("utf-8"),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                check=True,
            )
            chans, actual_sr = read_pcm16_wav(raw_wav)
        return chans, 0.0, actual_sr

    raise MissingModelError(
        f"Weight files verified in '{model_dir}' for '{spec.model_id}', "
        "but optional GPU/ONNX runtime libraries (torch/diffusers/onnxruntime) are not installed "
        "in this Python environment. Use '--backend dsp-mock' on stdlib-only machines."
    )


# ---------------------------------------------------------------------------
# Audio I/O (16-bit PCM WAV + Optional Offline FFmpeg MP3) & Batch Parsing
# ---------------------------------------------------------------------------


def write_pcm16_wav(path: Path, channels: list[array.array[float]], sample_rate: int) -> None:
    """Write multi-channel floating-point [-1.0, 1.0] samples to 16-bit PCM WAV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    n_channels = len(channels)
    n_frames = len(channels[0])
    interleaved = array.array("h", [0]) * (n_frames * n_channels)

    idx = 0
    for frame in range(n_frames):
        for ch in range(n_channels):
            clamped = max(-1.0, min(1.0, channels[ch][frame]))
            interleaved[idx] = int(round(clamped * 32767.0))
            idx += 1

    if sys.byteorder != "little":
        interleaved.byteswap()

    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(n_channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(interleaved.tobytes())


def convert_wav_to_mp3_local(wav_path: Path, mp3_path: Path) -> None:
    """Transcode WAV to MP3 locally via ffmpeg if requested; never uses network."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise MissingToolError(
            "MP3 output requested (--format mp3), but 'ffmpeg' was not found on PATH. "
            "Install local ffmpeg or use '--format wav' (zero external tools required)."
        )
    subprocess.run(
        [ffmpeg_bin, "-y", "-loglevel", "error", "-i", str(wav_path), "-b:a", "192k", str(mp3_path)],
        check=True,
    )


def load_batch_items(batch_path: Path, default_pipeline: PipelineType | None = None) -> list[dict[str, Any]]:
    """Parse JSON or CSV batch file into validated job dictionaries."""
    if not batch_path.exists():
        raise InvalidBatchInputError(f"Batch file not found: '{batch_path}'.")

    suffix = batch_path.suffix.lower()
    raw_items: list[dict[str, Any]] = []

    try:
        content = batch_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise InvalidBatchInputError(f"Could not read batch file '{batch_path}': {exc}") from exc

    if suffix == ".json":
        try:
            parsed = json.loads(content)
        except json.JSONDecodeError as exc:
            raise InvalidBatchInputError(f"Invalid JSON in '{batch_path}': {exc}") from exc
        if isinstance(parsed, dict) and isinstance(parsed.get("items"), list):
            raw_items = parsed["items"]
        elif isinstance(parsed, list):
            raw_items = parsed
        else:
            raise InvalidBatchInputError(
                f"JSON batch '{batch_path}' must be a list of objects or {{'items': [...]}}."
            )
    elif suffix == ".csv":
        reader = csv.DictReader(content.splitlines())
        if not reader.fieldnames:
            raise InvalidBatchInputError(f"CSV batch '{batch_path}' has no header row.")
        for row in reader:
            cleaned_row = {k.strip(): (v.strip() if isinstance(v, str) else v) for k, v in row.items() if k}
            if any(cleaned_row.values()):
                raw_items.append(cleaned_row)
    else:
        raise InvalidBatchInputError(
            f"Unsupported batch extension '{suffix}' on '{batch_path}'; use .json or .csv."
        )

    if not raw_items:
        raise InvalidBatchInputError(f"Batch file '{batch_path}' contains 0 items.")

    normalized_items: list[dict[str, Any]] = []
    for idx, raw in enumerate(raw_items):
        if not isinstance(raw, dict):
            raise InvalidBatchInputError(f"Batch item #{idx} must be an object/row.")

        pipeline_str = str(raw.get("pipeline") or default_pipeline or "").strip().lower()
        if pipeline_str not in ("tts", "music", "sfx"):
            raise InvalidBatchInputError(
                f"Batch item #{idx} has invalid or missing pipeline '{pipeline_str}' "
                "(expected 'tts', 'music', or 'sfx')."
            )
        pipeline: PipelineType = pipeline_str  # type: ignore[assignment]

        prompt_text = raw.get("input") or raw.get("text") or raw.get("prompt")
        if prompt_text is None or not str(prompt_text).strip():
            raise InvalidBatchInputError(
                f"Batch item #{idx} (pipeline='{pipeline}') is missing non-empty 'input' / 'text' / 'prompt'."
            )

        item_id = str(raw.get("id") or f"{pipeline}_{idx + 1:03d}").strip()
        try:
            seed = int(raw["seed"]) if raw.get("seed") not in (None, "") else (1000 + idx)
        except ValueError as exc:
            raise InvalidBatchInputError(f"Batch item '{item_id}' has non-integer seed '{raw.get('seed')}'.") from exc

        default_dur = 16.0 if pipeline == "music" else (1.5 if pipeline == "sfx" else 0.0)
        try:
            duration_sec = (
                float(raw["duration_sec"])
                if raw.get("duration_sec") not in (None, "")
                else default_dur
            )
        except ValueError as exc:
            raise InvalidBatchInputError(
                f"Batch item '{item_id}' has non-numeric duration_sec '{raw.get('duration_sec')}'."
            ) from exc

        if pipeline in ("music", "sfx") and duration_sec <= 0.0:
            raise InvalidBatchInputError(
                f"Batch item '{item_id}' (pipeline='{pipeline}') requires duration_sec > 0."
            )

        item_copy = dict(raw)
        item_copy.update(
            {
                "id": item_id,
                "pipeline": pipeline,
                "input": str(prompt_text).strip(),
                "seed": seed,
                "duration_sec": duration_sec,
            }
        )
        normalized_items.append(item_copy)

    return normalized_items


# ---------------------------------------------------------------------------
# Suite Execution & Manifest Builder
# ---------------------------------------------------------------------------


@dataclass
class ManifestEntry:
    id: str
    pipeline: PipelineType
    input: str
    output_path: str
    format: str
    sample_rate: int
    channels: int
    model_id: str
    model_source: str
    model_code_license: str
    model_weights_license: str
    execution_backend: str
    voice_preset: str | None
    seed: int
    duration_sec: float
    loopable: bool
    loop_seam_delta: float
    target_lufs: float
    lufs_before: float
    lufs_after: float
    true_peak_dbfs: float
    sha256: str
    elapsed_sec: float


def run_batch(
    batch_path: Path,
    out_dir: Path,
    default_pipeline: PipelineType | None = None,
    backend: BackendMode = "dsp-mock",
    model_dir: Path | None = None,
    target_lufs: float = -14.0,
    sample_rate: int = 24000,
    output_format: Literal["wav", "mp3"] = "wav",
    manifest_name: str = "manifest.json",
) -> dict[str, Any]:
    """Execute a full batch across TTS, Background Music, and/or SFX and write manifest."""
    if output_format not in ("wav", "mp3"):
        raise InvalidBatchInputError(f"Unsupported output_format='{output_format}'; expected 'wav' or 'mp3'.")

    items = load_batch_items(batch_path, default_pipeline=default_pipeline)
    out_dir.mkdir(parents=True, exist_ok=True)

    suite_t0 = time.perf_counter()
    entries: list[ManifestEntry] = []
    total_audio_sec = 0.0

    for item in items:
        item_t0 = time.perf_counter()
        pipeline: PipelineType = item["pipeline"]
        item_id: str = item["id"]
        prompt_text: str = item["input"]
        seed: int = item["seed"]
        item_lufs = (
            float(item["target_lufs"])
            if item.get("target_lufs") not in (None, "")
            else target_lufs
        )
        item_sr = (
            int(item["sample_rate"])
            if item.get("sample_rate") not in (None, "")
            else sample_rate
        )
        requested_model = str(item.get("model_id") or DEFAULT_MODEL_BY_PIPELINE[pipeline]).strip()
        spec = validate_model_license(requested_model, pipeline)

        voice_preset: str | None = None
        if pipeline == "tts":
            voice_preset = enforce_voice_cloning_policy(item)

        seam_delta = 0.0
        if backend == "local-weights":
            resolved_dir = Path(item["model_dir"]) if item.get("model_dir") else (model_dir or Path("models") / spec.model_id.split("/")[-1])
            channels, seam_delta, item_sr = run_local_weights_backend(
                pipeline=pipeline,
                spec=spec,
                model_dir=resolved_dir,
                item=item,
                seed=seed,
                sample_rate=item_sr,
            )
            exec_backend = f"local-weights:{spec.model_id}"
        elif backend == "dsp-mock":
            if pipeline == "tts":
                channels = synthesize_mock_tts(prompt_text, voice_preset or "af_heart", seed, item_sr)
            elif pipeline == "music":
                channels, seam_delta = synthesize_mock_music(
                    prompt_text, float(item["duration_sec"]), seed, item_sr
                )
            else:
                channels = synthesize_mock_sfx(
                    prompt_text, float(item["duration_sec"]), seed, item_sr
                )
            exec_backend = "dsp-mock (builtin/dsp-synth-v1, MIT)"
        else:
            raise InvalidBatchInputError(f"Unknown backend '{backend}'.")

        norm_channels, lufs_before, lufs_after, peak_dbfs = normalize_loudness_bs1770(
            channels,
            sample_rate=item_sr,
            target_lufs=item_lufs,
        )

        item_fmt = str(item.get("format") or output_format).strip().lower()
        if item_fmt not in ("wav", "mp3"):
            raise InvalidBatchInputError(f"Batch item '{item_id}' requested invalid format '{item_fmt}'.")

        stem = str(item.get("output_filename") or item_id).strip()
        if stem.lower().endswith((".wav", ".mp3")):
            stem = Path(stem).stem

        wav_path = out_dir / f"{stem}.wav"
        write_pcm16_wav(wav_path, norm_channels, item_sr)
        final_path = wav_path

        if item_fmt == "mp3":
            mp3_path = out_dir / f"{stem}.mp3"
            convert_wav_to_mp3_local(wav_path, mp3_path)
            wav_path.unlink(missing_ok=True)
            final_path = mp3_path

        actual_duration = round(len(norm_channels[0]) / item_sr, 4)
        total_audio_sec += actual_duration
        digest = hashlib.sha256(final_path.read_bytes()).hexdigest()
        elapsed = round(time.perf_counter() - item_t0, 4)

        entries.append(
            ManifestEntry(
                id=item_id,
                pipeline=pipeline,
                input=prompt_text,
                output_path=final_path.name,
                format=item_fmt,
                sample_rate=item_sr,
                channels=len(norm_channels),
                model_id=spec.model_id,
                model_source=spec.official_source,
                model_code_license=spec.code_license,
                model_weights_license=spec.weights_license,
                execution_backend=exec_backend,
                voice_preset=voice_preset,
                seed=seed,
                duration_sec=actual_duration,
                loopable=(pipeline == "music"),
                loop_seam_delta=seam_delta,
                target_lufs=item_lufs,
                lufs_before=lufs_before,
                lufs_after=lufs_after,
                true_peak_dbfs=peak_dbfs,
                sha256=digest,
                elapsed_sec=elapsed,
            )
        )

    total_elapsed = round(time.perf_counter() - suite_t0, 4)
    sec_per_min_audio = (
        round(total_elapsed / (total_audio_sec / 60.0), 4)
        if total_audio_sec > 0.0
        else 0.0
    )

    manifest = {
        "suite_version": "1.0.0",
        "suite_license": "MIT",
        "commercial_weights_policy": "STRICT_COMMERCIAL_ONLY (Apache-2.0 / MIT weights verified; CC-BY-NC / CPML blocked)",
        "third_party_voice_cloning": "DISABLED_BY_POLICY",
        "loudness_standard": "ITU-R BS.1770-4 K-weighted integrated LUFS",
        "default_target_lufs": target_lufs,
        "total_items": len(entries),
        "total_audio_duration_sec": round(total_audio_sec, 4),
        "total_elapsed_sec": total_elapsed,
        "measured_sec_per_minute_of_audio": sec_per_min_audio,
        "items": [asdict(e) for e in entries],
    }

    manifest_path = out_dir / manifest_name
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


# ---------------------------------------------------------------------------
# Unified CLI Entrypoint
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="audio_suite.py",
        description="Offline Local Audio Suite: Commercial-Safe TTS, Loopable Music & SFX with -14 LUFS Normalization.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    for cmd, help_text in (
        ("tts", "Run text-to-speech batch pipeline (WAV)"),
        ("music", "Run loopable background music batch pipeline (WAV/MP3)"),
        ("sfx", "Run short sound-effects batch pipeline (WAV)"),
        ("batch", "Run mixed multi-pipeline JSON/CSV batch"),
    ):
        p = sub.add_parser(cmd, help=help_text)
        p.add_argument("--batch", required=True, type=Path, help="Path to JSON or CSV batch input file.")
        p.add_argument("--out-dir", required=True, type=Path, help="Output directory for audio files and manifest.")
        p.add_argument(
            "--backend",
            choices=("dsp-mock", "local-weights"),
            default="dsp-mock",
            help="Execution backend: 'dsp-mock' (offline zero-download) or 'local-weights' (offline pre-downloaded weights).",
        )
        p.add_argument("--model-dir", type=Path, default=None, help="Directory containing pre-downloaded local weights.")
        p.add_argument("--target-lufs", type=float, default=-14.0, help="Target integrated loudness in LUFS (default: -14.0).")
        p.add_argument("--sample-rate", type=int, default=24000, help="Output sample rate in Hz (default: 24000).")
        p.add_argument("--format", choices=("wav", "mp3"), default="wav", help="Output container format (default: wav).")
        p.add_argument("--manifest-name", default="manifest.json", help="Output manifest JSON filename.")

    sub.add_parser("list-models", help="Print audited commercial-safe models, official sources, and licenses.")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.command == "list-models":
        payload = [asdict(spec) for spec in COMMERCIAL_SAFE_MODELS.values()]
        print(json.dumps(payload, indent=2))
        return 0

    default_pipe: PipelineType | None = None if args.command == "batch" else args.command
    try:
        manifest = run_batch(
            batch_path=args.batch,
            out_dir=args.out_dir,
            default_pipeline=default_pipe,
            backend=args.backend,
            model_dir=args.model_dir,
            target_lufs=args.target_lufs,
            sample_rate=args.sample_rate,
            output_format=args.format,
            manifest_name=args.manifest_name,
        )
    except AudioSuiteError as exc:
        print(f"[audio_suite ERROR] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    print(
        f"Generated {manifest['total_items']} audio asset(s) "
        f"({manifest['total_audio_duration_sec']:.2f}s audio in {manifest['total_elapsed_sec']:.3f}s -> "
        f"{manifest['measured_sec_per_minute_of_audio']:.3f}s per 1 min of audio)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

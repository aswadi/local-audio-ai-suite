#!/usr/bin/env python3
"""
Offline unit test suite for Local Audio Suite (TSK-B66APA6J).
Runs 100% offline with zero network calls and zero external downloads.
"""

from __future__ import annotations

import array
import json
import math
import tempfile
import unittest
import wave
from pathlib import Path

import audio_suite


class TestAudioSuite(unittest.TestCase):
    def test_bs1770_biquads_match_itu_48khz_reference_tables(self) -> None:
        """Verify our bilinear BS.1770-4 coefficients match ITU-R BS.1770-4 Table 1 & 2 at 48 kHz."""
        s1, s2 = audio_suite._bs1770_biquads(48000)
        self.assertAlmostEqual(s1.b0, 1.53512485958697, places=10)
        self.assertAlmostEqual(s1.b1, -2.69169618940638, places=10)
        self.assertAlmostEqual(s1.b2, 1.19839281085285, places=10)
        self.assertAlmostEqual(s1.a1, -1.69065929318241, places=10)
        self.assertAlmostEqual(s1.a2, 0.73248077421585, places=10)

        # Stage 2 RLB high-pass: exact unity passband gain at Nyquist (1/a0 = 0.9950299)
        self.assertAlmostEqual(s2.b0, 0.9950299263, places=6)
        self.assertAlmostEqual(s2.b1, -2.0 * s2.b0, places=10)
        self.assertAlmostEqual(s2.b2, s2.b0, places=10)
        self.assertAlmostEqual(s2.a1, -1.99004745483398, places=5)
        self.assertAlmostEqual(s2.a2, 0.99007225036621, places=5)

    def test_loudness_normalization_hits_target_within_tolerance_on_synthetic_audio(self) -> None:
        """Quiet (-31 LUFS) and hot (-6 LUFS) synthetic signals both land within +-0.20 LU of target."""
        sr = 24000
        n = sr * 2  # 2.0 seconds
        quiet_sine = array.array(
            "d",
            [0.03 * math.sin(2.0 * math.pi * 440.0 * (i / sr)) for i in range(n)],
        )
        norm_q, before_q, after_q, peak_q = audio_suite.normalize_loudness_bs1770(
            [quiet_sine], sr, target_lufs=-14.0
        )
        self.assertLess(before_q, -25.0)
        self.assertAlmostEqual(after_q, -14.0, delta=0.20)
        self.assertLessEqual(peak_q, -0.95)
        self.assertEqual(len(norm_q[0]), n)

        hot_signal = array.array(
            "d",
            [
                0.78 * math.sin(2.0 * math.pi * 1000.0 * (i / sr))
                + 0.25 * math.sin(2.0 * math.pi * 250.0 * (i / sr))
                for i in range(n)
            ],
        )
        _, before_h, after_h, peak_h = audio_suite.normalize_loudness_bs1770(
            [hot_signal], sr, target_lufs=-16.0
        )
        self.assertGreater(before_h, -8.0)
        self.assertAlmostEqual(after_h, -16.0, delta=0.20)
        self.assertLessEqual(peak_h, -0.95)

    def test_batch_parsing_supports_json_and_csv(self) -> None:
        """Both JSON and CSV batch files parse and normalize defaults cleanly."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            json_batch = tmp_dir / "jobs.json"
            json_batch.write_text(
                json.dumps(
                    {
                        "items": [
                            {"id": "t1", "text": "Hello offline studio.", "seed": 11},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            parsed_json = audio_suite.load_batch_items(json_batch, default_pipeline="tts")
            self.assertEqual(len(parsed_json), 1)
            self.assertEqual(parsed_json[0]["pipeline"], "tts")
            self.assertEqual(parsed_json[0]["input"], "Hello offline studio.")
            self.assertEqual(parsed_json[0]["seed"], 11)

            csv_batch = tmp_dir / "sfx.csv"
            csv_batch.write_text(
                "id,pipeline,prompt,duration_sec,seed\ns1,sfx,Bright UI chime,0.9,55\n",
                encoding="utf-8",
            )
            parsed_csv = audio_suite.load_batch_items(csv_batch)
            self.assertEqual(len(parsed_csv), 1)
            self.assertEqual(parsed_csv[0]["pipeline"], "sfx")
            self.assertAlmostEqual(parsed_csv[0]["duration_sec"], 0.9)
            self.assertEqual(parsed_csv[0]["seed"], 55)

    def test_license_guardrail_blocks_noncommercial_weights(self) -> None:
        """Meta MusicGen (CC-BY-NC), Stability Open (Community), and Coqui XTTS (CPML) are blocked."""
        for bad_model, pipe in (
            ("facebook/musicgen-small", "music"),
            ("facebook/audiogen-medium", "sfx"),
            ("stabilityai/stable-audio-open-1.0", "music"),
            ("coqui/XTTS-v2", "tts"),
            ("unknown-org/unverified-weights", "tts"),
        ):
            with self.assertRaises(audio_suite.LicensePolicyError) as ctx:
                audio_suite.validate_model_license(bad_model, pipe)  # type: ignore[arg-type]
            self.assertTrue(len(str(ctx.exception)) > 25)

    def test_third_party_voice_cloning_is_rejected(self) -> None:
        """Passing speaker_wav / clone_voice_wav or unapproved voices raises VoiceConsentError."""
        with self.assertRaises(audio_suite.VoiceConsentError):
            audio_suite.enforce_voice_cloning_policy(
                {"input": "Test", "speaker_wav": "celebrity_clip.wav"}
            )
        with self.assertRaises(audio_suite.VoiceConsentError):
            audio_suite.enforce_voice_cloning_policy(
                {"input": "Test", "voice": "unconsented_custom_actor"}
            )

    def test_missing_local_model_and_bad_inputs_raise_clear_errors(self) -> None:
        """Missing weight directory and malformed batch inputs produce clear, typed errors."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            valid_batch = tmp_dir / "tts.json"
            valid_batch.write_text(
                json.dumps([{"id": "v1", "text": "Testing local weights check."}]),
                encoding="utf-8",
            )
            with self.assertRaises(audio_suite.MissingModelError) as missing_ctx:
                audio_suite.run_batch(
                    batch_path=valid_batch,
                    out_dir=tmp_dir / "out",
                    default_pipeline="tts",
                    backend="local-weights",
                    model_dir=tmp_dir / "does_not_exist",
                )
            self.assertIn("https://huggingface.co/hexgrad/Kokoro-82M", str(missing_ctx.exception))
            self.assertIn("Apache-2.0", str(missing_ctx.exception))

            empty_prompt = tmp_dir / "bad.json"
            empty_prompt.write_text(json.dumps([{"id": "b1", "text": "   "}]), encoding="utf-8")
            with self.assertRaises(audio_suite.InvalidBatchInputError):
                audio_suite.load_batch_items(empty_prompt, default_pipeline="tts")

            bad_dur = tmp_dir / "bad_dur.csv"
            bad_dur.write_text("id,prompt,duration_sec\nm1,Warm pad,-5\n", encoding="utf-8")
            with self.assertRaises(audio_suite.InvalidBatchInputError):
                audio_suite.load_batch_items(bad_dur, default_pipeline="music")

    def test_end_to_end_offline_pipelines_manifest_and_seamless_music_loop(self) -> None:
        """Full offline run across TTS, loopable stereo Music, and SFX verifies WAVs, LUFS & loop seam."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            batch_file = tmp_dir / "mixed_batch.json"
            batch_file.write_text(
                json.dumps(
                    [
                        {
                            "id": "vo_01",
                            "pipeline": "tts",
                            "text": "Offline voiceover line normalized to minus fourteen LUFS.",
                            "voice": "af_heart",
                            "seed": 101,
                        },
                        {
                            "id": "bgm_01",
                            "pipeline": "music",
                            "prompt": "Upbeat bright synth arpeggio background loop",
                            "duration_sec": 6.0,
                            "seed": 202,
                        },
                        {
                            "id": "sfx_01",
                            "pipeline": "sfx",
                            "prompt": "Fast whoosh transition",
                            "duration_sec": 1.0,
                            "seed": 303,
                        },
                    ]
                ),
                encoding="utf-8",
            )
            out_dir = tmp_dir / "rendered"
            exit_code = audio_suite.main(
                [
                    "batch",
                    "--batch",
                    str(batch_file),
                    "--out-dir",
                    str(out_dir),
                    "--backend",
                    "dsp-mock",
                    "--target-lufs",
                    "-14.0",
                ]
            )
            self.assertEqual(exit_code, 0)

            manifest_path = out_dir / "manifest.json"
            self.assertTrue(manifest_path.exists())
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["total_items"], 3)
            self.assertGreater(manifest["measured_sec_per_minute_of_audio"], 0.0)

            required_fields = {
                "id",
                "pipeline",
                "input",
                "output_path",
                "model_id",
                "model_source",
                "model_code_license",
                "model_weights_license",
                "seed",
                "duration_sec",
                "target_lufs",
                "lufs_before",
                "lufs_after",
                "true_peak_dbfs",
                "sha256",
            }
            for entry in manifest["items"]:
                self.assertTrue(required_fields.issubset(entry.keys()))
                self.assertIn(entry["model_weights_license"], ("Apache-2.0", "MIT"))
                self.assertAlmostEqual(entry["lufs_after"], -14.0, delta=0.25)
                self.assertLessEqual(entry["true_peak_dbfs"], -0.9)
                wav_file = out_dir / entry["output_path"]
                self.assertTrue(wav_file.exists())
                with wave.open(str(wav_file), "rb") as wf:
                    self.assertEqual(wf.getframerate(), 24000)
                    self.assertEqual(wf.getsampwidth(), 2)
                    if entry["pipeline"] == "music":
                        self.assertEqual(wf.getnchannels(), 2)
                        self.assertTrue(entry["loopable"])
                        # Seamless loop wrap-around boundary delta must be near zero (< 0.005)
                        self.assertLess(entry["loop_seam_delta"], 0.005)


if __name__ == "__main__":
    unittest.main(verbosity=2)

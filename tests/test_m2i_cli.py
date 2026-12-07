"""Music2Idea (`m2i`) 模块化 CLI、确定性乐理内核、实时选区桥接与技能库完整性测试。"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
import urllib.request
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.m2i.cli import build_parser, run_cli  # noqa: E402
from core.m2i.metrics import diff_bar_ranges, lint_midi_project  # noqa: E402
from core.m2i.registry import REGISTRY  # noqa: E402
from core.m2i.theory import (  # noqa: E402
    analyze_harmony,
    bar_beat_to_time,
    compile_semantic_notes,
    estimate_key,
    time_to_bar_beat,
)
from core.midi.exporter import export_canonical_tracks_to_midi  # noqa: E402
from core.midi.schema import CanonicalCC, CanonicalNote, CanonicalTrack, MasterTempoGrid  # noqa: E402
from core.midi_editor_service import MidiEditorHttpServer, MidiEditorSessionState  # noqa: E402


def _make_royal_road_sample_tracks() -> tuple[list[CanonicalTrack], MasterTempoGrid]:
    """构造 4 小节 C 大调王道进行（Fmaj7 -> G7 -> Em7 -> Am7）的钢琴分解+延音踏板+贝斯样本。"""
    grid = MasterTempoGrid(bpm=120.0, beats_per_bar=4, steady=True)
    # 120 BPM => 1 拍 = 0.5 秒, 1 小节 = 2.0 秒
    piano_notes = [
        # Bar 1: Fmaj7 分解和弦（依靠 CC64 延音踏板合并成完整和弦）
        CanonicalNote(53, 0.0, 0.35, 84),  # F3
        CanonicalNote(57, 0.5, 0.85, 76),  # A3
        CanonicalNote(60, 1.0, 1.35, 78),  # C4
        CanonicalNote(64, 1.5, 1.85, 82),  # E4
        # Bar 2: G7
        CanonicalNote(55, 2.0, 2.35, 86),  # G3
        CanonicalNote(59, 2.5, 2.85, 74),  # B3
        CanonicalNote(62, 3.0, 3.35, 77),  # D4
        CanonicalNote(65, 3.5, 3.85, 80),  # F4
        # Bar 3: Em7
        CanonicalNote(52, 4.0, 4.35, 82),  # E3
        CanonicalNote(55, 4.5, 4.85, 72),  # G3
        CanonicalNote(59, 5.0, 5.35, 75),  # B3
        CanonicalNote(62, 5.5, 5.85, 79),  # D4
        # Bar 4: Am7 + 1 个刻意植入的短时低力度扒谱鬼音
        CanonicalNote(57, 6.0, 6.35, 85),  # A3
        CanonicalNote(60, 6.5, 6.85, 74),  # C4
        CanonicalNote(64, 7.0, 7.35, 77),  # E4
        CanonicalNote(67, 7.5, 7.85, 81),  # G4
        CanonicalNote(61, 6.2, 6.23, 18),  # 疑似扒谱毛刺（30ms, v18）
    ]
    piano_ccs = [
        CanonicalCC(64, 127, 0.0), CanonicalCC(64, 0, 1.95),
        CanonicalCC(64, 127, 2.0), CanonicalCC(64, 0, 3.95),
        CanonicalCC(64, 127, 4.0), CanonicalCC(64, 0, 5.95),
        CanonicalCC(64, 127, 6.0), CanonicalCC(64, 0, 7.95),
    ]
    bass_notes = [
        CanonicalNote(41, 0.0, 1.9, 92),  # F2
        CanonicalNote(43, 2.0, 3.9, 90),  # G2
        CanonicalNote(40, 4.0, 5.9, 88),  # E2
        CanonicalNote(45, 6.0, 7.9, 91),  # A2
    ]
    tracks = [
        CanonicalTrack(name="Piano", program=0, notes=piano_notes, control_changes=piano_ccs, role="piano"),
        CanonicalTrack(name="Bass", program=33, notes=bass_notes, role="bass"),
    ]
    return tracks, grid


class M2iTheoryAndMetricsTests(unittest.TestCase):
    """验证确定性乐理内核、踏板合并和声识别、伪影标注与段落对比。"""

    def test_bar_beat_tempo_roundtrip_steady_and_dynamic(self) -> None:
        steady = MasterTempoGrid(bpm=120.0, beats_per_bar=4, steady=True)
        self.assertEqual(time_to_bar_beat(0.0, steady), (1, 1.0))
        self.assertEqual(time_to_bar_beat(2.5, steady), (2, 2.0))
        self.assertAlmostEqual(bar_beat_to_time(2, 2.0, steady), 2.5, places=4)

        dyn = MasterTempoGrid(
            bpm=120.0,
            beats_per_bar=4,
            steady=False,
            tempo_changes=((0.0, 120.0), (2.0, 60.0)),
        )
        # 0..2s @ 120BPM = 4 beats (Bar 1 结束); 2..4s @ 60BPM = 2 beats => Bar 2 Beat 3.0
        self.assertEqual(time_to_bar_beat(4.0, dyn), (2, 3.0))
        self.assertAlmostEqual(bar_beat_to_time(2, 3.0, dyn), 4.0, places=4)

    def test_pedal_aware_royal_road_harmony_and_artifact_detection(self) -> None:
        tracks, grid = _make_royal_road_sample_tracks()
        key, chords = analyze_harmony(tracks, grid, step_beats=4.0)
        self.assertIn(key.name, ("C major", "A minor"))
        symbols = [c.symbol for c in chords]
        self.assertEqual(len(symbols), 4)
        self.assertTrue(symbols[0].startswith("F"))
        self.assertTrue(symbols[1].startswith("G"))
        self.assertTrue(symbols[2].startswith("Em"))
        self.assertTrue(symbols[3].startswith("Am"))

        sem = compile_semantic_notes(tracks, grid, key)
        flagged = [n for n in sem if n.artifact_flags]
        self.assertEqual(len(flagged), 1)
        self.assertEqual(flagged[0].pitch, 61)
        self.assertTrue(any(n.pedal_sustained for n in sem))

    def test_lint_and_diff_detect_clashes_and_section_entry(self) -> None:
        grid = MasterTempoGrid(bpm=120.0, beats_per_bar=4, steady=True)
        # Bar 1-2: 只有钢琴；Bar 3-4: 贝斯进场且在低音区与钢琴产生半音碰撞（C2=36 vs Db2=37）
        piano = CanonicalTrack(
            name="Piano",
            program=0,
            role="piano",
            notes=[
                CanonicalNote(60, 0.0, 1.8, 80),
                CanonicalNote(64, 2.0, 3.8, 80),
                CanonicalNote(36, 4.0, 5.8, 80),  # C2 低音
                CanonicalNote(60, 6.0, 7.8, 80),
            ],
        )
        bass = CanonicalTrack(
            name="Bass",
            program=33,
            role="bass",
            notes=[
                CanonicalNote(37, 4.0, 5.8, 88),  # Db2 与 C2 小二度碰撞
                CanonicalNote(43, 6.0, 7.8, 88),
            ],
        )
        lint = lint_midi_project([piano, bass], grid)
        codes = {iss["code"] for iss in lint["issues"]}
        self.assertIn("low_end_masking_clash", codes)

        diff = diff_bar_ranges([piano, bass], grid, a_start=1, a_end=2, b_start=3, b_end=4)
        self.assertIn("Bass", diff["entered_tracks"])
        self.assertEqual(diff["exited_tracks"], [])


class M2iCliAndLiveBridgeTests(unittest.TestCase):
    """验证插件化 CLI、实时钢琴窗选区同步、冻结快照、反向高亮与工程脚手架。"""

    def test_command_auto_discovery_registers_all_builtin_commands(self) -> None:
        build_parser()
        names = {spec.name for spec in REGISTRY.all_specs()}
        for expected in (
            "context",
            "inspect",
            "harmony",
            "audit",
            "lint",
            "diff",
            "focus",
            "propose-track",
            "init",
            "projects",
        ):
            self.assertIn(expected, names)

    def test_live_editor_session_selection_snapshot_and_reverse_commands(self) -> None:
        tracks, grid = _make_royal_road_sample_tracks()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mdir = root / "models"
            mdir.mkdir()
            web_dir = ROOT_DIR / "ui" / "midi_editor_web"
            mid_file = root / "royal_road.mid"
            export_canonical_tracks_to_midi(tracks, mid_file, tempo_grid=grid)

            state = MidiEditorSessionState(models_dir=mdir, web_root=web_dir, output_dir=root / "output")
            state.open_midi(mid_file)
            srv = MidiEditorHttpServer(state)
            srv.start()
            try:
                sess_file = state.session_dir / "session.json"
                self.assertTrue(sess_file.is_file(), "启动本地服务后应自动写入 .music2idea/session.json")

                # 模拟前端钢琴窗选中第 1 小节钢琴音符（ID 1..4）并创建冻结快照
                doc = state.get_bootstrap_payload()["document"]
                first_bar_ids = [str(n["id"]) for n in doc["tracks"][0]["notes"][:4]]
                state.update_ui_context(
                    {
                        "active_track_index": 0,
                        "selected_note_ids": first_bar_ids,
                        "playhead_sec": 0.5,
                    }
                )
                snap_res = state.create_selection_snapshot()
                self.assertTrue(snap_res["ok"])
                self.assertEqual(snap_res["snapshot_id"], "s01")
                self.assertIn("@m2i(sel=s01", snap_res["anchor"])

                # 即使随后清空当前选区，通过 --snapshot s01 仍可精确回读冻结选区
                state.update_ui_context({"selected_note_ids": []})
                res_ctx = run_cli(["context", "--snapshot", "s01", "--session-file", str(sess_file)], repo_root=root)
                self.assertTrue(res_ctx.ok, res_ctx.error)
                self.assertEqual(res_ctx.data["selection"]["count"], 4)

                res_ins = run_cli(["inspect", "--snapshot", "s01", "--session-file", str(sess_file)], repo_root=root)
                self.assertTrue(res_ins.ok, res_ins.error)
                self.assertEqual(res_ins.data["total_matched_notes"], 4)

                # 测试反向控制：m2i focus & m2i propose-track 推送指令至钢琴窗事件队列
                res_focus = run_cli(
                    ["focus", "--bars", "1-2", "--track", "Piano", "--label", "讲解王道前两小节", "--session-file", str(sess_file)],
                    repo_root=root,
                )
                self.assertTrue(res_focus.ok, res_focus.error)

                draft_notes = json.dumps(
                    [
                        {"pitch": 72, "bar": 1, "beat": 1.0, "duration_beats": 1.0, "velocity": 86},
                        {"pitch": 74, "bar": 1, "beat": 2.0, "duration_beats": 1.0, "velocity": 74},
                    ]
                )
                res_prop = run_cli(
                    ["propose-track", "--name", "AI灵感-高音点缀", "--notes-json", draft_notes, "--session-file", str(sess_file)],
                    repo_root=root,
                )
                self.assertTrue(res_prop.ok, res_prop.error)
                self.assertTrue(res_prop.data["pushed_live"])

                # 通过真实 HTTP 端点校验前端轮询可拿到两条反向指令
                url = f"{srv.base_url}/api/ui-events?since=0&token={state.token}"
                with urllib.request.urlopen(url, timeout=2.0) as resp:
                    ev_payload = json.loads(resp.read().decode("utf-8"))
                actions = [ev["action"] for ev in ev_payload["events"]]
                self.assertEqual(actions, ["focus_range", "add_draft_track"])
            finally:
                srv.stop()
                self.assertFalse((state.session_dir / "session.json").exists(), "停止服务后应清理 session.json")

    def test_offline_file_mode_and_project_scaffolding(self) -> None:
        tracks, grid = _make_royal_road_sample_tracks()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mid_file = root / "demo.mid"
            export_canonical_tracks_to_midi(tracks, mid_file, tempo_grid=grid)

            r_harm = run_cli(["harmony", "--file", str(mid_file), "--step", "4"], repo_root=root)
            self.assertTrue(r_harm.ok, r_harm.error)
            self.assertEqual(len(r_harm.data["chords"]), 4)

            r_init = run_cli(["init", "夜曲学习", "--goal", "learn", "--midi", str(mid_file), "--copy"], repo_root=root)
            self.assertTrue(r_init.ok, r_init.error)
            proj_dir = Path(r_init.data["project_dir"])
            self.assertTrue((proj_dir / "project.json").is_file())
            self.assertTrue((proj_dir / "notes.md").is_file())
            self.assertTrue((proj_dir / "midi" / "demo.mid").is_file())

            r_list = run_cli(["projects"], repo_root=root)
            self.assertTrue(r_list.ok, r_list.error)
            self.assertEqual(len(r_list.data["projects"]), 1)
            self.assertEqual(r_list.data["projects"][0]["name"], "夜曲学习")

    def test_skills_library_and_agents_md_integrity(self) -> None:
        skills_dir = ROOT_DIR / "skills"
        self.assertTrue((skills_dir / "README.md").is_file())
        self.assertTrue((skills_dir / "THIRD_PARTY_LICENSES" / "music-composition-skills" / "LICENSE").is_file())

        skill_files = list(skills_dir.glob("*/SKILL.md"))
        self.assertGreaterEqual(len(skill_files), 29)
        self.assertTrue((skills_dir / "m2i-acoustic-ears-audit" / "SKILL.md").is_file())
        for sf in skill_files:
            txt = sf.read_text(encoding="utf-8")
            self.assertTrue(txt.startswith("---"), f"{sf} 缺少 YAML frontmatter")
            self.assertIn("name:", txt[:500])
            self.assertIn("description:", txt[:800])

        agents_txt = (ROOT_DIR / "AGENTS.md").read_text(encoding="utf-8")
        self.assertIn("Music2Idea", agents_txt)
        self.assertIn("轨道 A", agents_txt)
        self.assertIn("轨道 B", agents_txt)

    def test_acoustic_proxy_ears_audit_faithful_vs_corrupted_and_roughness(self) -> None:
        import numpy as np
        import soundfile as sf

        sr = 22050
        grid = MasterTempoGrid(bpm=120.0, beats_per_bar=4, steady=True)
        # 4 小节 @ 120 BPM = 8.0 秒，每小节一个清晰三和弦
        bar_chords = [
            (0.0, [60, 64, 67]),  # Bar 1: C
            (2.0, [65, 69, 72]),  # Bar 2: F
            (4.0, [67, 71, 74]),  # Bar 3: G
            (6.0, [60, 64, 67]),  # Bar 4: C
        ]
        t_axis = np.arange(int(sr * 8.0), dtype=np.float32) / sr
        y = np.zeros_like(t_axis)
        faithful_notes = []
        for s_t, pitches in bar_chords:
            i0 = int(s_t * sr)
            i1 = int((s_t + 1.8) * sr)
            local_t = np.arange(i1 - i0, dtype=np.float32) / sr
            env = np.minimum(1.0, local_t / 0.015) * np.exp(-local_t * 1.4)
            for p in pitches:
                f0 = 440.0 * (2.0 ** ((p - 69) / 12.0))
                y[i0:i1] += 0.25 * env * (
                    np.sin(2.0 * np.pi * f0 * local_t) + 0.35 * np.sin(2.0 * np.pi * 2.0 * f0 * local_t)
                )
                faithful_notes.append(CanonicalNote(p, s_t, s_t + 1.75, 86))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            wav_path = root / "ref_piano.wav"
            sf.write(str(wav_path), y, sr)

            # A. 高忠实度 MIDI 应获得高色度分、高综合保真且无漏空
            good_mid = root / "good.mid"
            export_canonical_tracks_to_midi(
                [CanonicalTrack(name="Piano", program=0, notes=faithful_notes, role="piano")],
                good_mid,
                tempo_grid=grid,
            )
            res_good = run_cli(
                ["audit", "--file", str(good_mid), "--audio", str(wav_path), "--scope", "matched_stem"],
                repo_root=root,
            )
            self.assertTrue(res_good.ok, res_good.error)
            self.assertGreaterEqual(res_good.data["overall"]["chroma_similarity"], 0.85)
            self.assertGreaterEqual(res_good.data["overall"]["fidelity_score"], 75.0)
            self.assertEqual(res_good.data["overall"]["dropout_bars"], [])

            # B. 刻意破坏：删掉 Bar 2（漏音）并把 Bar 3 整体移错半音（错和弦）
            bad_notes = [n for n in faithful_notes if not (1.9 <= n.start < 3.9)]
            bad_notes = [
                CanonicalNote(n.pitch + 1, n.start, n.end, n.velocity) if (3.9 <= n.start < 5.9) else n
                for n in bad_notes
            ]
            bad_mid = root / "bad.mid"
            export_canonical_tracks_to_midi(
                [CanonicalTrack(name="Piano", program=0, notes=bad_notes, role="piano")],
                bad_mid,
                tempo_grid=grid,
            )
            res_bad = run_cli(
                ["audit", "--file", str(bad_mid), "--audio", str(wav_path), "--scope", "matched_stem"],
                repo_root=root,
            )
            self.assertTrue(res_bad.ok, res_bad.error)
            self.assertIn(2, res_bad.data["overall"]["dropout_bars"])
            bar3 = [b for b in res_bad.data["bars"] if b["bar"] == 3][0]
            self.assertIn("chroma_mismatch", bar3["flags"])
            self.assertLess(res_bad.data["overall"]["fidelity_score"], res_good.data["overall"]["fidelity_score"])

            # C. 无原声纯符号心理声学模式：低音半音簇粗糙度应明显高于清澈开放和弦
            muddy_mid = root / "muddy.mid"
            export_canonical_tracks_to_midi(
                [
                    CanonicalTrack(
                        name="Muddy",
                        program=0,
                        notes=[
                            CanonicalNote(36, 0.0, 1.8, 95),  # C2
                            CanonicalNote(37, 0.0, 1.8, 95),  # C#2
                            CanonicalNote(38, 0.0, 1.8, 95),  # D2
                        ],
                    )
                ],
                muddy_mid,
                tempo_grid=grid,
            )
            res_clean_sym = run_cli(["audit", "--file", str(good_mid), "--no-audio"], repo_root=root)
            res_muddy_sym = run_cli(["audit", "--file", str(muddy_mid), "--no-audio"], repo_root=root)
            self.assertEqual(res_muddy_sym.data["mode"], "symbolic_psychoacoustic_only")
            self.assertGreater(
                res_muddy_sym.data["overall"]["avg_roughness"],
                res_clean_sym.data["overall"]["avg_roughness"],
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)

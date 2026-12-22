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
            "patch",
            "init",
            "projects",
            "models",
            "download-model",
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
        self.assertGreaterEqual(len(skill_files), 30)
        self.assertTrue((skills_dir / "m2i-acoustic-ears-audit" / "SKILL.md").is_file())
        self.assertTrue((skills_dir / "m2i-score-restoration" / "SKILL.md").is_file())
        self.assertTrue((skills_dir / "m2i-score-restoration" / "reference.md").is_file())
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

    def test_score_surgical_patcher_cli_audit_delta_and_muted_filter(self) -> None:
        """验证 `m2i patch` 全原子外科修谱操作、静音轨审计跳过、干跑预演及导出往返。"""
        from core.midi.exporter import read_midi_to_canonical_tracks

        grid = MasterTempoGrid(bpm=120.0, beats_per_bar=4, steady=True)  # 2.0s / bar
        tracks = [
            CanonicalTrack(
                name="oboe",
                program=68,
                role="wind",
                notes=[
                    CanonicalNote(69, 0.0, 0.90, 88),
                    CanonicalNote(69, 0.98, 1.85, 86),  # 80ms 断裂长音 -> legato_stitch 缝合
                    CanonicalNote(61, 0.20, 0.22, 16),  # 极短低力度鬼音 -> only_artifacts 清除
                    CanonicalNote(84, 2.0, 3.0, 84),    # Bar 2 孤立高八度错音 -> transpose -12 -> 72
                ],
            ),
            CanonicalTrack(
                name="english horn",
                program=69,
                role="wind",
                notes=[
                    CanonicalNote(72, 4.0, 5.5, 85),  # Bar 3 跨轨乱跳碎片 -> merge_tracks 吸收进 oboe
                ],
            ),
            CanonicalTrack(
                name="trumpet",
                program=56,
                role="wind",
                default_muted=True,
                aux_reason="默认静音测试",
                notes=[
                    CanonicalNote(67, 0.0, 1.5, 70),  # Bar 1 串音 -> keep_bars "2" 剔除
                    CanonicalNote(72, 2.0, 3.5, 96),  # Bar 2 真实铜管齐奏 -> 保留并取消静音
                    CanonicalNote(67, 4.0, 5.5, 65),  # Bar 3 串音 -> 剔除
                ],
            ),
        ]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src_mid = root / "raw.mid"
            out_mid = root / "restored.mid"
            export_canonical_tracks_to_midi(tracks, src_mid, tempo_grid=grid)

            # 1) m2i lint 默认跳过已静音的 trumpet 轨
            res_lint = run_cli(["lint", "--file", str(src_mid)], repo_root=root)
            self.assertTrue(res_lint.ok, res_lint.error)
            self.assertEqual(res_lint.data["skipped_muted_tracks"], 1)

            # 2) 组装一套涵盖核心原子操作的精修补丁
            patch_spec = {
                "reason": "乐理外科精修验证",
                "operations": [
                    {"op": "legato_stitch", "track": "oboe", "bars": "1", "max_gap_sec": 0.14},
                    {"op": "prune_notes", "track": "oboe", "only_artifacts": True},
                    {"op": "transpose_notes", "track": "oboe", "bars": "2", "pitches": [84], "semitones": -12},
                    {"op": "merge_tracks", "from_track": "english horn", "to_track": "oboe"},
                    {"op": "keep_bars", "track": "trumpet", "bars": "2"},
                    {"op": "unmute_track", "track": "trumpet"},
                    {"op": "scale_velocity", "track": "trumpet", "factor": 0.90, "max_vel": 110},
                ],
            }
            patch_file = root / "patch.json"
            patch_file.write_text(json.dumps(patch_spec, ensure_ascii=False), encoding="utf-8")

            # 2a) --dry-run 不落盘
            res_dry = run_cli(
                ["patch", "--file", str(src_mid), "--patch", str(patch_file), "--out", str(out_mid), "--dry-run", "--no-audit"],
                repo_root=root,
            )
            self.assertTrue(res_dry.ok, res_dry.error)
            self.assertTrue(res_dry.data["dry_run"])
            self.assertFalse(out_mid.exists())

            # 2b) 正式执行并导出
            res_run = run_cli(
                ["patch", "--file", str(src_mid), "--patch", str(patch_file), "--out", str(out_mid), "--no-audit"],
                repo_root=root,
            )
            self.assertTrue(res_run.ok, res_run.error)
            self.assertTrue(out_mid.is_file())
            self.assertEqual(res_run.data["active_tracks_before"], 2)
            self.assertEqual(res_run.data["active_tracks_after"], 2)  # oboe + trumpet (english horn 已吸收)

            reloaded = read_midi_to_canonical_tracks(out_mid)
            by_name = {t.name: t for t in reloaded}
            self.assertIn("oboe", by_name)
            self.assertNotIn("english horn", by_name)
            self.assertIn("trumpet", by_name)
            self.assertFalse(by_name["trumpet"].default_muted)
            self.assertEqual(len(by_name["trumpet"].notes), 1)
            self.assertEqual(by_name["trumpet"].notes[0].pitch, 72)
            self.assertEqual(by_name["trumpet"].notes[0].velocity, 86)  # 96 * 0.90 = 86.4 -> 86
            oboe_pitches = [n.pitch for n in by_name["oboe"].notes]
            self.assertNotIn(61, oboe_pitches)  # 鬼音已清
            self.assertNotIn(84, oboe_pitches)  # 错八度已拉回 72
            self.assertEqual(oboe_pitches.count(69), 1)  # 断裂长音已缝合为 1 音
            self.assertEqual(oboe_pitches.count(72), 2)  # Bar2 拉回的 72 + Bar3 合并入的 72

            # 3) 验证新增原子操作：dedup_against_tracks + adjust_durations 与新增 lint 诊断
            tr_vln = CanonicalTrack(
                name="violin",
                program=48,
                role="strings",
                notes=[
                    CanonicalNote(72 + (i % 5), i * 0.25, i * 0.25 + 0.05, 86)  # 50ms 截断短音
                    for i in range(30)
                ],
            )
            tr_fl = CanonicalTrack(
                name="flutes",
                program=73,
                role="wind",
                notes=[CanonicalNote(84 + (i % 4), i * 0.5, i * 0.5 + 0.4, 88) for i in range(24)],
            )
            # 竖琴前半为独立音符，后半 20 音完全复制 violin 的同音同起音（触发 cross_track_bleed_duplicates）
            harp_notes = [CanonicalNote(60, i * 0.5, i * 0.5 + 0.35, 80) for i in range(4)] + [
                CanonicalNote(72 + (i % 5), i * 0.25 + 0.02, i * 0.25 + 0.20, 72) for i in range(10, 30)
            ]
            tr_harp = CanonicalTrack(name="orchestral harp", program=46, role="synth_misc", notes=harp_notes)
            src2 = root / "orch_bleed.mid"
            out2 = root / "orch_clean.mid"
            export_canonical_tracks_to_midi([tr_vln, tr_fl, tr_harp], src2, tempo_grid=grid)

            lint2 = run_cli(["lint", "--file", str(src2)], repo_root=root)
            codes2 = {iss["code"] for iss in lint2.data["issues"]}
            self.assertIn("cross_track_bleed_duplicates", codes2)
            self.assertIn("clipped_sustained_durations", codes2)

            patch2 = root / "patch2.json"
            patch2.write_text(
                json.dumps(
                    {
                        "operations": [
                            {"op": "dedup_against_tracks", "track": "orchestral harp", "reference_tracks": ["violin"], "onset_tol_sec": 0.12},
                            {"op": "adjust_durations", "track": "violin", "min_duration_sec": 0.16, "legato_fill_gap_sec": 0.10},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            r_p2 = run_cli(["patch", "--file", str(src2), "--patch", str(patch2), "--out", str(out2), "--no-audit"], repo_root=root)
            self.assertTrue(r_p2.ok, r_p2.error)
            re2 = {t.name: t for t in read_midi_to_canonical_tracks(out2)}
            self.assertEqual(len(re2["orchestral harp"].notes), 4)  # 仅保留独立 4 音，20 个串音重复全部清除
            self.assertGreaterEqual(min(n.end - n.start for n in re2["violin"].notes), 0.15)

    def test_models_catalog_and_download_probe_and_execute(self) -> None:
        """验证 `m2i models` 目录百科/配置/缺失检查与 `m2i download-model` 双线探测下载链路。"""
        import zipfile
        from unittest import mock
        from core.model_catalog import ALL_ASSET_ORDER, MODEL_ORDER, MODEL_SPECS, load_preferred_variants
        from core.pipeline import HardwareInfo

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mdir = root / "models"
            mdir.mkdir()
            for mid in MODEL_ORDER:
                if MODEL_SPECS[mid].requires_yaml:
                    (mdir / MODEL_SPECS[mid].yaml_filename).write_text("training: {}\n", encoding="utf-8")

            # 1) 全量目录查询（无需打开钢琴窗即可离线运行）
            r_all = run_cli(["models", "--models-dir", str(mdir), "--no-hw"], repo_root=root)
            self.assertTrue(r_all.ok, r_all.error)
            self.assertEqual(len(r_all.data["models"]), len(ALL_ASSET_ORDER))
            for item in r_all.data["models"]:
                self.assertTrue(item["what_it_does"], f"{item['model_id']} 缺少用途说明")
                self.assertTrue(item["effect_summary"], f"{item['model_id']} 缺少效果说明")
                self.assertTrue(item["config_requirements"]["recommended_precision"], f"{item['model_id']} 缺少精度要求")

            # 2) 按场景 --for 查询缺失清单与硬件适配告警
            r_sep = run_cli(
                ["models", "--models-dir", str(mdir), "--for", "six_stem_hybrid", "--refine-other", "--missing", "--no-hw"],
                repo_root=root,
            )
            self.assertTrue(r_sep.ok, r_sep.error)
            self.assertEqual(
                {m["model_id"] for m in r_sep.data["models"]},
                {"subroformer_base", "sw_fixed", "bowed_strings", "wind_mega53"},
            )

            low_hw = HardwareInfo(
                cuda_available=True,
                gpu_name="NVIDIA GeForce RTX 2060",
                vram_gb=6.0,
                cpu_count=8,
                recommend_autocast=True,
                recommend_low_vram=True,
                summary_text="GPU: RTX 2060 (6.0 GB · Turing · FP16)",
                recommended_precision="FP16",
                recommended_muscriptor_variant="small",
            )
            with mock.patch("core.pipeline.detect_hardware_info", return_value=low_hw):
                r_detail = run_cli(
                    ["models", "--models-dir", str(mdir), "muscriptor_large", "--for", "midi:auto"],
                    repo_root=root,
                )
                self.assertTrue(r_detail.ok, r_detail.error)
                self.assertIn("muscriptor_small", r_detail.data["target_resolution"]["required_model_ids"])
                self.assertEqual(r_detail.data["models"][0]["config_requirements"]["fits_current_hardware"], "tight_or_exceed")

            # 3) --probe-only 走智能双线并发测速探测链路（不写入文件）
            def probe(url):
                # 并发探测的执行顺序不固定，按线路返回首字节耗时。
                return {"reachable": True, "ttfb_s": .2 if url in MODEL_SPECS["leap_xe"].global_urls else 1.8}

            with mock.patch("core.downloader._probe_route_metrics", side_effect=probe):
                r_probe = run_cli(
                    ["download-model", "leap_xe", "--models-dir", str(mdir), "--probe-only", "--no-hw"],
                    repo_root=root,
                )
                self.assertTrue(r_probe.ok, r_probe.error)
                self.assertTrue(r_probe.data["probe_only"])
                self.assertEqual(len(r_probe.data["pending"]), 1)
                self.assertEqual(r_probe.data["pending"][0]["selected_primary_route"], "官方源")
                self.assertFalse((mdir / MODEL_SPECS["leap_xe"].filename).exists())

            # 4) 走真实 download_model 链路完成按场景下载、校验与 --set-default
            fake_ckpt = root / "payload.ckpt"
            with zipfile.ZipFile(fake_ckpt, "w") as zf:
                zf.writestr("archive/data.pkl", b"x" * 1024)
            ckpt_bytes = fake_ckpt.read_bytes()

            class FakeStreamResp:
                def __init__(self, payload: bytes) -> None:
                    self._payload = payload
                    self.status_code = 200
                    self.headers = {"Content-Length": str(len(payload))}

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    return False

                def raise_for_status(self) -> None:
                    return None

                def iter_content(self, chunk_size: int = 1024):
                    yield self._payload

            import hashlib
            from dataclasses import replace
            import numpy as np
            from safetensors.numpy import save

            weights = save({"weight": np.zeros(128, dtype=np.float32)})
            patched_specs = {
                "subroformer_base": replace(
                    MODEL_SPECS["subroformer_base"], size_bytes=len(weights), min_size_bytes=100,
                    sha256=hashlib.sha256(weights).hexdigest(),
                ),
                "sw_fixed": MODEL_SPECS["sw_fixed"].__class__(
                    **{**MODEL_SPECS["sw_fixed"].__dict__, "size_bytes": len(ckpt_bytes), "min_size_bytes": 100}
                ),
            }
            with (
                mock.patch.dict("core.model_catalog.MODEL_SPECS", patched_specs),
                mock.patch.dict("core.downloader.MODEL_SPECS", patched_specs),
                mock.patch.dict("core.m2i.commands.models_cmd.MODEL_SPECS", patched_specs),
                mock.patch("core.downloader._probe_route_metrics", return_value={"reachable": True, "ttfb_s": .1}),
                mock.patch("core.downloader.requests.get", side_effect=lambda url, **kw: FakeStreamResp(
                    weights if "safetensors" in url else ckpt_bytes
                )),
                mock.patch("core.downloader.auto_register_models"),
            ):
                r_dl = run_cli(
                    ["download-model", "--for", "six_stem_hybrid", "--models-dir", str(mdir), "--no-hw"],
                    repo_root=root,
                )
                self.assertTrue(r_dl.ok, r_dl.error)
                self.assertEqual({x["model_id"] for x in r_dl.data["downloaded"]}, {"subroformer_base", "sw_fixed"})
                self.assertTrue(r_dl.data["target_resolution"]["ready"])
                self.assertTrue((mdir / "subroformer" / patched_specs["subroformer_base"].filename).is_file())
                self.assertTrue((mdir / "subroformer" / "config.json").is_file())
                self.assertTrue((mdir / patched_specs["sw_fixed"].filename).is_file())

            # 5) 多规格模型下载后 --set-default 自动更新工作默认偏好
            sf_bytes = b"RIFF\x24\x00\x00\x00sfbkLIST\x00\x00\x00\x00" + b"\x00" * 64
            patched_sf = MODEL_SPECS["sgm_yamaha_grand_sf2"].__class__(
                **{**MODEL_SPECS["sgm_yamaha_grand_sf2"].__dict__, "size_bytes": len(sf_bytes), "min_size_bytes": 32}
            )
            with (
                mock.patch.dict("core.model_catalog.MODEL_SPECS", {"sgm_yamaha_grand_sf2": patched_sf}),
                mock.patch.dict("core.downloader.MODEL_SPECS", {"sgm_yamaha_grand_sf2": patched_sf}),
                mock.patch.dict("core.m2i.commands.models_cmd.MODEL_SPECS", {"sgm_yamaha_grand_sf2": patched_sf}),
                mock.patch("core.downloader._probe_route_metrics", return_value={"reachable": True, "ttfb_s": .05}),
                mock.patch("core.downloader.requests.get", side_effect=lambda *a, **kw: FakeStreamResp(sf_bytes)),
            ):
                r_sf = run_cli(
                    ["download-model", "sgm_yamaha_grand_sf2", "--set-default", "--models-dir", str(mdir), "--no-hw"],
                    repo_root=root,
                )
                self.assertTrue(r_sf.ok, r_sf.error)
                self.assertEqual(load_preferred_variants(mdir).get("soundfont_group"), "sgm_yamaha_grand_sf2")


if __name__ == "__main__":
    unittest.main(verbosity=2)

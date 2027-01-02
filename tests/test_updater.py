"""验证共享偏好与多线路 Git 更新模块的纯逻辑与保护分支。"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from core.app_prefs import AppPrefs, get_prefs_path, load_app_prefs, save_app_prefs
from core import archive_routes
from core.updater import (
    apply_fast_forward_update,
    check_for_updates,
    load_update_config,
    order_update_remotes,
)


class AppPrefsAndUpdaterTests(unittest.TestCase):
    def test_prefs_defaults_roundtrip_and_corrupt_recovery(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p = load_app_prefs(root)
            self.assertFalse(p.auto_update)
            self.assertEqual(p.update_source, "auto")
            self.assertFalse(p.lock_official_source)

            save_app_prefs(root, AppPrefs(auto_update=True, update_source="INVALID", lock_official_source=True))
            loaded = load_app_prefs(root)
            self.assertTrue(loaded.auto_update)
            self.assertEqual(loaded.update_source, "auto")
            self.assertTrue(loaded.lock_official_source)

            # 损坏 JSON 安全回退
            get_prefs_path(root).write_text("{bad json", encoding="utf-8")
            recovered = load_app_prefs(root)
            self.assertFalse(recovered.auto_update)
            self.assertEqual(recovered.update_source, "auto")

    def test_defaults_lock_and_legacy_preferences(self):
        root = Path(__file__).resolve().parents[1]
        cfg = load_update_config(root)
        self.assertTrue(cfg.enabled)
        remotes = cfg.remotes
        self.assertEqual(len(remotes), 1 + len(archive_routes.MIRRORS))
        self.assertEqual(AppPrefs(update_source="gitee").normalized().update_source, "mirror")
        with mock.patch("core.updater._probe_remote_latency") as probe:
            locked = order_update_remotes(remotes, update_source="mirror", lock_official=True)
            self.assertEqual(locked, [remotes[0]])
            probe.assert_not_called()
            probe.side_effect = lambda r, _: {remotes[0]: .11, remotes[1]: None, remotes[2]: .21}[r]
            self.assertEqual(order_update_remotes(remotes), [remotes[0], remotes[2], remotes[1]])
            preferred = order_update_remotes(remotes, update_source="mirror")
            self.assertEqual(preferred, [remotes[2], remotes[0], remotes[1]])

    def test_mirror_must_match_official_revision(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".git").mkdir()
            official, first, second = load_update_config(root).remotes
            revision = "b" * 40
            replies = [(0, "main", ""), (0, "", ""),
                       (0, "", ""), (0, "a"*40, ""),
                       (0, "", ""), (0, revision, ""),
                       (0, "0 1", ""), (0, "README.md", ""), (0, "更新说明", "")]
            with (mock.patch("core.updater.shutil.which", return_value="git"),
                  mock.patch("core.updater.order_update_remotes", return_value=[first, second, official]),
                  mock.patch.object(archive_routes, "latest", return_value=archive_routes.Version(revision)) as head,
                  mock.patch("core.updater._run_git", side_effect=replies) as git):
                result = check_for_updates(root)
                self.assertEqual(result.status, "update_available", result.message)
                self.assertEqual(result.remote_url, second.url)
                self.assertEqual(result.revision, revision)
                self.assertEqual(sum(c.args[1][0] == "rev-list" for c in git.call_args_list), 1)
                head.assert_called_once()
            with mock.patch("core.updater._run_git", return_value=(0, "", "")) as git:
                self.assertTrue(apply_fast_forward_update(root, result)[0])
                self.assertEqual(git.call_args.args[1], ["merge", "--ff-only", revision])

    def test_load_update_config_from_runtime_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_dir = root / "config"
            cfg_dir.mkdir()
            (cfg_dir / "runtime.json").write_text(
                json.dumps(
                    {
                        "update": {
                            "enabled": True,
                            "branch": "main",
                            "checkTimeoutMs": 5000,
                            "remotes": [
                                {"id": "origin", "name": "GH", "region": "global", "url": "https://github.com/x/y.git"},
                                {"id": "gitee", "name": "GT", "region": "cn", "url": "https://gitee.com/x/y.git"},
                            ],
                        }
                    }
                ),
                encoding="utf-8",
            )
            cfg = load_update_config(root)
            self.assertTrue(cfg.enabled)
            self.assertEqual(cfg.branch, "main")
            self.assertEqual([r.remote_id for r in cfg.remotes], ["origin"])

    def test_check_for_updates_safety_guards(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 无 .git 目录
            res_nogit = check_for_updates(root)
            self.assertEqual(res_nogit.status, "not_git")

            # 有 .git 但工作区脏 -> 保护跳过
            (root / ".git").mkdir()
            with (
                mock.patch("core.updater.shutil.which", return_value="git"),
                mock.patch("core.updater._run_git", side_effect=[(0, "main", ""), (0, "M foo.py", "")]),
            ):
                res_dirty = check_for_updates(root)
                self.assertEqual(res_dirty.status, "dirty")

            # 分支不符 -> 保护跳过
            with (
                mock.patch("core.updater.shutil.which", return_value="git"),
                mock.patch("core.updater._run_git", side_effect=[(0, "dev", "")]),
            ):
                res_branch = check_for_updates(root)
                self.assertEqual(res_branch.status, "wrong_branch")

            # 远端有包含 exe 与依赖清单的新提交 -> 标记双标志
            git_responses = [
                (0, "main", ""),
                (0, "", ""),
                (0, "origin\thttps://github.com/1deaaa/MusicToIdea.git (fetch)", ""),
                (0, "", ""),
                (0, "a"*40, ""),
                (0, "0\t3", ""),
                (0, "Music2Idea.exe\nconfig/runtime.json\nui/main_window.py", ""),
                (0, "chore: update launcher", ""),
            ]
            with (
                mock.patch("core.updater.shutil.which", return_value="git"),
                mock.patch("core.updater.order_update_remotes", side_effect=lambda rs, **kw: list(rs)),
                mock.patch("core.updater._run_git", side_effect=git_responses),
            ):
                res_upd = check_for_updates(root)
                self.assertEqual(res_upd.status, "update_available")
                self.assertEqual(res_upd.behind_count, 3)
                self.assertTrue(res_upd.needs_exe_replace)
                self.assertTrue(res_upd.needs_dep_sync)


if __name__ == "__main__":
    unittest.main()

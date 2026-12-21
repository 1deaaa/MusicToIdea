"""验证共享偏好与双远端 Git 更新模块的纯逻辑与保护分支。"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from core.app_prefs import AppPrefs, get_prefs_path, load_app_prefs, save_app_prefs
from core.updater import (
    UpdateRemote,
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

    def test_order_update_remotes_no_cn_bias(self) -> None:
        remotes = (
            UpdateRemote("origin", "GitHub", "global", "https://github.com/a/b.git", "https://github.com/a/b.git"),
            UpdateRemote("gitee", "Gitee", "cn", "https://gitee.com/a/b.git", "https://gitee.com/a/b.git"),
        )

        # lock_official 置顶 GitHub
        locked = order_update_remotes(remotes, update_source="auto", lock_official=True)
        self.assertEqual(locked[0].remote_id, "origin")

        # 显式 gitee 置顶 Gitee
        gitee_first = order_update_remotes(remotes, update_source="gitee", lock_official=True)
        self.assertEqual(gitee_first[0].remote_id, "gitee")

        # auto 模式无国内偏向，GitHub 快 10ms 也胜出
        with mock.patch("core.updater._probe_remote_latency", side_effect=[0.19, 0.20]):
            auto = order_update_remotes(remotes, update_source="auto", lock_official=False)
            self.assertEqual(auto[0].remote_id, "origin")

        with mock.patch("core.updater._probe_remote_latency", side_effect=[0.30, 0.12]):
            auto_cn = order_update_remotes(remotes, update_source="auto", lock_official=False)
            self.assertEqual(auto_cn[0].remote_id, "gitee")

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
            self.assertEqual(len(cfg.remotes), 2)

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

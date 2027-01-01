"""在临时目录中验证源码包升级，不使用本机 Git 或网络。"""

import io
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch, MagicMock

from core import archive_routes as routes, archive_update as archive
from core.app_prefs import AppPrefs
from core.updater import check_for_updates


def package(extra=None, revision="a"):
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as out:
        out.comment = (revision * 40).encode()
        files = dict.fromkeys(sorted(archive.REQUIRED), b"new")
        files.update(extra or {})
        for name, value in files.items():
            out.writestr("MusicToIdea-main/" + name, value)
    return data.getvalue()


class ArchiveUpdateTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for name in ("app.pyw", "Music2Idea.exe", ".runtime/python/test", "models/user.pt",
                     "projects/test.mid", ".music2idea/app_prefs.json", "core/user.py"):
            path = self.root / name
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(b"old")

    def test_zip_check_install_and_recheck(self):
        data = package({"models/user.pt": b"bad", "projects/test.mid": b"bad",
                        ".runtime/python/test": b"bad", ".music2idea/app_prefs.json": b"bad",
                        "models/test.yaml": b"config"})
        response = MagicMock()
        response.__enter__.return_value.iter_content.return_value = [data]
        response.__enter__.return_value.status_code = 200
        with patch.object(routes, "latest", return_value=None), patch.object(archive.requests, "get", return_value=response), patch("core.updater._run_git") as git:
            result = check_for_updates(self.root)
            self.assertEqual(result.status, "update_available", result.message)
            self.assertEqual((self.root / "app.pyw").read_bytes(), b"old")
            archive.install(self.root, result.archive)
            self.assertEqual(check_for_updates(self.root).status, "up_to_date")
            git.assert_not_called()
        for name in (".runtime/python/test", "models/user.pt", "projects/test.mid",
                     ".music2idea/app_prefs.json", "core/user.py"):
            self.assertEqual((self.root / name).read_bytes(), b"old")
        self.assertEqual((self.root / "models/test.yaml").read_bytes(), b"config")
        self.assertEqual(next(self.root.glob(".music2idea/backups/*/app.pyw")).read_bytes(), b"old")

    def test_remove_only_unmodified_obsolete_files(self):
        archive.install(self.root, package({"core/old.py": b"a", "core/local.py": b"b"}))
        (self.root / "core/local.py").write_bytes(b"changed")
        archive.install(self.root, package(revision="b"))
        self.assertFalse((self.root / "core/old.py").exists())
        self.assertEqual((self.root / "core/local.py").read_bytes(), b"changed")

    def test_fresh_zip_baseline_and_lightweight_check(self):
        data = package()
        for name in archive.REQUIRED:
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"new")
        response = MagicMock()
        response.__enter__.return_value.iter_content.return_value = [data]
        response.__enter__.return_value.status_code = 200
        with patch.object(routes, "latest", return_value=None), patch.object(archive.requests, "get", return_value=response):
            self.assertEqual(check_for_updates(self.root).status, "up_to_date")
        self.assertTrue((self.root / archive.STATE).exists())
        response.__enter__.return_value.status_code = 200
        response.__enter__.return_value.json.return_value = {"sha": "a" * 40, "commit": {"tree": {"sha": "b" * 40}}}
        with patch.object(archive.requests, "get", return_value=response) as get:
            self.assertEqual(check_for_updates(self.root).status, "up_to_date")
            get.assert_called_once()
            self.assertIn("api.github.com", get.call_args.args[0])
        (self.root / "app.pyw").write_bytes(b"local")
        archive.install(self.root, package({"core/new.py": b"x"}, revision="b"))
        self.assertEqual((self.root / "app.pyw").read_bytes(), b"local")

    def test_auto_selects_fastest_valid_mirror(self):
        version = routes.Version("a" * 40, routes.tree_id(dict.fromkeys(archive.REQUIRED, b"new")))

        def probe(url, *args, **kwargs):
            speed = 8_000_000 if routes.MIRRORS[1] in url else 400_000
            return dict(reachable=True, ttfb_s=.2, speed_bps=speed, sample_bytes=131072)

        with (patch.object(routes, "latest", return_value=version),
              patch.object(routes, "probe_route_metrics", side_effect=probe),
              patch.object(archive, "_download", return_value=package()) as download):
            result = check_for_updates(self.root)
            self.assertEqual(result.status, "update_available", result.message)
            self.assertEqual(result.remote_name, routes.MIRRORS[1])
            download.assert_called_once()
            self.assertIn(version.revision, download.call_args.args[0])

    def test_invalid_mirrors_fall_back_to_official(self):
        version = routes.Version("a" * 40, routes.tree_id(dict.fromkeys(archive.REQUIRED, b"new")))
        for bad in (package({"Music2Idea.exe": b"tampered"}), package(revision="b"), b"<html>"):
            with (self.subTest(bad=bad[:5]), patch.object(routes, "latest", return_value=version),
                  patch.object(routes, "probe_route_metrics", return_value=dict(
                      reachable=True, ttfb_s=.1, speed_bps=900000, sample_bytes=131072)),
                  patch.object(archive, "_download", side_effect=[bad, archive.requests.Timeout(), package()]) as download):
                result = check_for_updates(self.root, AppPrefs(update_source="gitee"))
                self.assertEqual(result.remote_name, routes.OFFICIAL, result.message)
                self.assertEqual(download.call_count, 3)
                self.assertEqual(archive.unpack(result.archive)[1]["Music2Idea.exe"], b"new")

    def test_lock_skips_all_mirrors(self):
        with (patch.object(routes, "latest", return_value=routes.Version("a" * 40, "b" * 40)) as latest,
              patch.object(routes, "probe_route_metrics") as probe,
              patch.object(archive, "_download", return_value=package()) as download):
            result = check_for_updates(self.root, AppPrefs(update_source="gitee", lock_official_source=True))
            self.assertEqual(result.remote_name, routes.OFFICIAL)
            self.assertFalse(latest.call_args.kwargs["allow_gitee"])
            probe.assert_not_called()
            self.assertTrue(download.call_args.args[0].startswith("https://codeload.github.com/"))

    def test_stale_gitee_cannot_change_target(self):
        atom = MagicMock()
        atom.__enter__.return_value.status_code = 200
        atom.__enter__.return_value.text = "<id>tag:github.com,2008:Grit::Commit/" + "a" * 40 + "</id>"
        with (patch.object(routes, "_commit", side_effect=[None, routes.Version("b" * 40, "c" * 40)]),
              patch.object(routes.requests, "get", return_value=atom),
              patch.object(routes, "probe_route_metrics") as probe,
              patch.object(archive, "_download", return_value=package()) as download):
            result = check_for_updates(self.root)
            self.assertEqual(result.remote_name, routes.OFFICIAL)
            self.assertTrue(download.call_args.args[0].endswith("a" * 40))
            probe.assert_not_called()

    def test_github_unavailable_requires_forward_history(self):
        history = [{"sha": "c" * 40, "commit": {"tree": {"sha": "d" * 40}}}, {"sha": "b" * 40}]
        response = MagicMock()
        response.__enter__.return_value.status_code = 200
        response.__enter__.return_value.json.return_value = history
        with (patch.object(routes, "_commit", return_value=None),
              patch.object(routes, "_feed_head", return_value=None),
              patch.object(routes.requests, "get", return_value=response)):
            self.assertEqual(routes.latest("main", 5, allow_gitee=True, current="b" * 40),
                             routes.Version("c" * 40, "d" * 40))
            self.assertIsNone(routes.latest("main", 5, allow_gitee=True, current="e" * 40))
            self.assertIsNone(routes.latest("main", 5, allow_gitee=True, current=""))

    def test_html_does_not_win_a_probe(self):
        response = MagicMock()
        response.__enter__.return_value.status_code = 200
        response.__enter__.return_value.iter_content.return_value = [b"<html>" + b"x" * 65536]
        with patch.object(routes.requests, "get", return_value=response):
            self.assertFalse(routes.probe_route_metrics("https://example.com", signature=b"PK\x03\x04")["reachable"])

    def test_late_lock_rolls_back(self):
        replace = Path.replace

        def locked(path, dest):
            if dest.name == "main_window.py":
                raise PermissionError("占用")
            return replace(path, dest)

        with patch.object(Path, "replace", locked), self.assertRaises(PermissionError):
            archive.install(self.root, package())
        self.assertEqual((self.root / "Music2Idea.exe").read_bytes(), b"old")
        self.assertEqual((self.root / "app.pyw").read_bytes(), b"old")
        self.assertFalse((self.root / "core/updater.py").exists())
        self.assertFalse((self.root / archive.STATE).exists())

    def test_invalid_package_and_git_guard(self):
        for name in ("core/../../test", "ui/C:/bad", "core/a:stream", "core/CON.txt", "APP.PYW"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                archive.install(self.root, package({name: b"bad"}))
        (self.root / ".git").mkdir()
        with self.assertRaises(ValueError):
            archive.install(self.root, package())
        self.assertEqual((self.root / "app.pyw").read_bytes(), b"old")

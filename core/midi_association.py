"""按用户注册 Windows 的 MIDI 打开方式，默认值交由系统设置确认。"""

from pathlib import Path
import sys

MIDI_EXTENSIONS = (".mid", ".midi")
APP = "Music2Idea"
PROG_ID = "Music2Idea.MIDI"
CAPABILITIES = r"Software\Music2Idea\Capabilities"
CLASSES = r"Software\Classes"


def midi_argument(arguments):
    """只接受一个本地 MIDI 路径。"""
    if len(arguments) == 1 and Path(arguments[0]).suffix.lower() in MIDI_EXTENSIONS:
        return Path(arguments[0]).resolve()
    return None


def association_entries(root):
    """用同一份便携运行环境打开文件。路径可含空格及中文。"""
    root = Path(root).resolve()
    python = root / ".runtime" / "python" / "pythonw.exe"
    script = root / "app.pyw"
    if not python.is_file() or not script.is_file():
        raise FileNotFoundError("请通过 Music2Idea.exe 完成便携环境部署后再设置。")
    icon = root / "Music2Idea.exe"
    key = CLASSES + "\\" + PROG_ID
    yield key, "", "Music2Idea MIDI 乐谱"
    yield key + r"\Application", "ApplicationName", APP
    yield key + r"\shell\open\command", "", f'"{python}" -I "{script}" "%1"'
    yield CAPABILITIES, "ApplicationName", APP
    yield CAPABILITIES, "ApplicationDescription", "在 Music2Idea 编曲台打开、试听与编辑 MIDI 乐谱"
    if icon.is_file():
        yield key + r"\DefaultIcon", "", f'"{icon}",0'
        yield CAPABILITIES, "ApplicationIcon", f'"{icon}",0'
    for ext in MIDI_EXTENSIONS:
        yield CAPABILITIES + r"\FileAssociations", ext, PROG_ID
        yield CLASSES + "\\" + ext + r"\OpenWithProgids", PROG_ID, ""
    yield r"Software\RegisteredApplications", APP, CAPABILITIES


def register_midi_app(root):
    import ctypes
    import winreg

    for path, name, value in association_entries(root):
        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, path) as key:
            winreg.SetValueEx(key, name, 0, winreg.REG_SZ, value)
    ctypes.windll.shell32.SHChangeNotify(0x08000000, 0, None, None)
    if sys.getwindowsversion().build >= 22000:
        return "ms-settings:defaultapps?registeredAppUser=" + APP
    return "ms-settings:defaultapps"

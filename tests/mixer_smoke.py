"""使用临时乐谱和独立的 Qt 浏览器实例验证混音台、CLI 和保存。"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory, gettempdir
from time import monotonic, sleep
import os
import shutil
import mido
from PySide6.QtCore import Qt, QUrl
from PySide6.QtWidgets import QApplication
from PySide6.QtWebEngineCore import QWebEngineSettings
from PySide6.QtWebEngineWidgets import QWebEngineView
from core.midi_editor_service import MidiEditorSessionState, MidiEditorHttpServer
from core.m2i.cli import run_cli


def pause(ms):
    until = monotonic() + ms/1000
    while monotonic() < until:
        QApplication.processEvents()
        sleep(.008)


def wait(predicate):
    end = monotonic() + 12
    while not predicate():
        pause(40)
        assert monotonic() < end, "混音台响应超时"


def smoke(root):
    source = root / "demo.mid"
    midi = mido.MidiFile()
    for i, name in enumerate(["Piano","Violin","Cello","Guitar","Bass","Harp","Strings","Choir","Flute","Drums"]):
        t = midi.add_track(name)
        t.append(mido.Message("program_change", channel=i, program=i*6))
        t.append(mido.Message("note_on", channel=i, note=48+i, velocity=65))
        t.append(mido.Message("note_off", channel=i, note=48+i, time=4800))
    midi.save(source)
    sf = os.getenv("M2I_TEST_SOUNDFONT")
    if sf:
        directory = root/"models"/"soundfonts"
        directory.mkdir(parents=True)
        shutil.copyfile(sf,directory/Path(sf).name)
    state = MidiEditorSessionState(root/"models", Path("ui/midi_editor_web").resolve())
    state.open_midi(source)
    server = MidiEditorHttpServer(state)
    app = QApplication.instance() or QApplication([])
    win = QWebEngineView()
    win.resize(1100,740)
    win.setAttribute(Qt.WA_ShowWithoutActivating)
    win.setWindowFlags(Qt.Tool | Qt.FramelessWindowHint | Qt.WindowTransparentForInput)
    win.setWindowOpacity(.001)
    win.settings().setAttribute(QWebEngineSettings.PlaybackRequiresUserGesture, False)
    win.page().setAudioMuted(True)
    win.show()
    win.load(QUrl(server.start()))
    def script(code):
        results = []
        win.page().runJavaScript(code,results.append)
        wait(lambda: results)
        return results[0]
    def command(*args):
        return invoke("mix", *args)

    def invoke(*args):
        with ThreadPoolExecutor(1) as pool:
            future = pool.submit(run_cli,[*args,"--session-file",str(state.session_dir/"session.json")])
            wait(future.done)
            result = future.result()
            assert result.ok, result.error
            return result.data
    try:
        wait(lambda: state.get_ui_context().get("mixer"))
        plan = ('[{"op":"merge_tracks","from_track":1,"to_track":2,"remove_source":false},'
                '{"op":"mute_track","track":1},{"op":"align_grid","anchors":[[2,2.2]]}]')
        result = invoke("patch","--patch",plan,"--preview-score","--no-audit")
        assert result["preview_id"]
        wait(lambda: script("!document.getElementById('score-preview').classList.contains('hidden')"))
        wait(lambda: state.get_ui_context().get("score_preview"))
        assert invoke("context")["score_preview"]["id"] == result["preview_id"]
        pause(200)
        if os.getenv("M2I_TEST_CAPTURE"):
            win.grab().save(os.environ["M2I_TEST_CAPTURE"])
        assert len(state.get_bootstrap_payload()["document"]["tracks"][2]["notes"]) == 1
        assert script("window.__music2IdeaEditor.getAudioEngine()._getDocument().tracks[2].notes.length") == 2
        script("document.querySelectorAll('#score-preview button')[0].click()")
        assert script("window.__music2IdeaEditor.getAudioEngine()._getDocument().tracks[2].notes.length===1")
        script("document.querySelectorAll('#score-preview button')[1].click()")
        assert script("window.__music2IdeaEditor.getAudioEngine()._getDocument().tracks[1].muted")
        script("document.querySelectorAll('#score-preview button')[2].click()")
        pause(350)
        assert script("window.__music2IdeaEditor.getAudioEngine()._getDocument().tracks[1].muted")
        assert script("window.__music2IdeaEditor.getAudioEngine()._getDocument().tempo_grid.tempo_changes[1][0]") == 2.2
        assert command("status")["tracks"][1]["muted"]
        assert not invoke("context")["score_preview"]
        script("document.getElementById('btn-undo').click()")
        pause(350)
        assert not script("window.__music2IdeaEditor.getAudioEngine()._getDocument().tracks[1].muted")
        assert len(state.get_bootstrap_payload()["document"]["tracks"][2]["notes"]) == 1
        assert script("window.__music2IdeaEditor.getAudioEngine()._getDocument().tempo_grid.bpm") == 120
        print("整谱 A/B、跨轨合并、静音、网格与撤销通过")
        view = command("status")["view"]
        result = command("set","--view",view,"--track","1","--volume","78","--pan","-21")
        assert result["tracks"][1]["volume"] == 78
        assert script("document.querySelectorAll('#mix-bank .mix-pos')[1].textContent") == "左 21"
        script("document.getElementById('btn-undo').click()")
        pause(220)
        assert command("status")["tracks"][1]["volume"] == 100
        script("document.getElementById('btn-redo').click()")
        pause(220)
        assert command("status")["tracks"][1]["volume"] == 78
        script("if(document.getElementById('mix-panel').hidden) document.getElementById('btn-mix').click()")
        script("document.getElementById('btn-play').click()")
        pause(600)
        peak = script("document.getElementById('mix-db').textContent")
        print("总控",peak,script("JSON.stringify((a=>[a.sfLoaded,a.ctx?.state,a.isPlaying,document.getElementById('mix-panel').hidden,document.visibilityState])(window.__music2IdeaEditor.getAudioEngine()))"))
        assert peak and not peak.startswith("—")
        if sf:
            assert script("window.__music2IdeaEditor.getAudioEngine().sfLoaded")
        for width in (1100,760):
            win.resize(width,740 if width == 1100 else 550)
            pause(260)
            win.grab().save(str(Path(gettempdir())/f"m2i-mixer-{width}.png"))
        assert command("swap")["tracks"][1]["volume"] == 100
        assert command("swap")["tracks"][1]["volume"] == 78
        script("window.confirm=()=>true;document.getElementById('mix-bake').click()")
        pause(250)
        script("document.getElementById('btn-save').click()")
        pause(500)
        values = {(m.control,m.value) for t in mido.MidiFile(source).tracks for m in t
                  if m.type == "control_change" and m.channel == 1}
        assert {(7,78),(10,43)} <= values, values
        script("document.getElementById('btn-undo').click()")
        pause(250)
        assert command("status")["tracks"][1]["pan"] == -21
        plan = '[{"track":1,"pan":-12},{"track":2,"pan":12}]'
        batch = command("apply","--plan",plan)
        assert [t["pan"] for t in batch["tracks"][1:3]] == [-12,12]
        script("""const slider=document.querySelectorAll('#mix-bank [data-key=volume]')[2];
                  slider.value=58; slider.dispatchEvent(new Event('input'));
                  slider.dispatchEvent(new Event('change'));""")
        pause(220)
        assert command("status")["tracks"][2]["volume"] == 58
        script("document.querySelector('#mix-bank [data-key=solo]').click()")
        pause(220)
        assert command("status")["warnings"]
        print("混音回读、交换、写入、撤销、批量和手调通过")
    finally:
        win.close()
        server.stop()
        app.processEvents()


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        smoke(Path(folder))

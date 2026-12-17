"""截取同一时段的原声、旧谱和新谱，整曲另选误暂存处。"""

import sys
from pathlib import Path

import soundfile as sf

from review.bench1215.score import root


def render():
    sys.path.append(str(root / "lib"))
    from review.bench1215.listen import listen

    folder = Path("output/rank1215/merge")
    for song, start in [("Track01917", 13), ("Track01878", 123)]:
        target = (folder / (song + "-AB")).resolve()
        if target.with_suffix(".wav").exists():
            raise FileExistsError(target)
        src = (
            root / "challenge" / (song + ".wav")
            if song == "Track01917"
            else root / "test" / song / "mix.flac"
        )
        listen(str(target), src, [folder / (song + "-" + k + ".mid") for k in ("before", "after")], start)
        assert sf.info(target.with_suffix(".wav")).duration == 38


if __name__ == "__main__":
    render()

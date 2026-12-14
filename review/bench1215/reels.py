"""将同一段原声、旧谱和新谱按相同音源依次输出。"""

from review.bench1215.listen import listen, root

base = root / "challenge"
for name in ["Track01940", "Track01917", "Track01968"]:
    listen(
        "challenge/" + name + "-AB",
        base / (name + ".wav"),
        [next((base / m / name).rglob("*Full_Score*.mid")) for m in ("before", "default")],
        12,
    )
if list((base / "full01877").rglob("*Full_Score*.mid")):
    listen(
        "challenge/full-AB",
        root / "test/Track01877/mix.flac",
        [next(d.rglob("*Full_Score*.mid")) for d in (root / "Track01877/auto", base / "full01877")],
        100,
    )

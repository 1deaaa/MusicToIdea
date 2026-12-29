"""打击乐路由与同键异义回归。"""

import unittest
from unittest.mock import Mock

import numpy as np

from core.midi.cymbals import balance_kit_dynamics, refine_cymbals
from core.midi.percussion import _restore_snare_hits, _tame_bleed, decode_hits
from core.midi.schema import CanonicalNote
from core.midi.tom_fills import refine_tom_fills
from core.model_catalog import MODEL_SPECS


class PercussionTests(unittest.TestCase):
    def test_soft_snare_needs_matching_strength_and_quiet_recording(self):
        notes = [CanonicalNote(38, i / 5, i / 5 + .08, 100) for i in range(1, 13)]
        scores = np.zeros((130, 2))
        strengths = np.ones_like(scores) * .85
        wave = np.sin(2 * np.pi * 1000 * np.arange(44100 * 3) / 44100)
        for i, n in enumerate(notes):
            frame = round(n.start * 50)
            scores[frame, 0] = .8
            if i < 3:
                pos = round(n.start * 44100)
                wave[pos - 220:pos + 2000] *= .15
            if i in (0, 3):
                scores[frame + 2, 1] = .95
                strengths[frame + 2, 1] = .45
            elif i == 1:
                strengths[frame, 1] = .4  # 另一鼓件的力度，不对应概率峰。
            elif i == 2:
                scores[frame, 0] = .1
                strengths[frame, 0] = .35
        before = _tame_bleed(notes, wave, notes)
        probs = {"kit": scores, "kit_vel": strengths}
        after = _tame_bleed(notes, wave, notes, kit_probs=probs, keys=[38, 40], fps=50)
        self.assertEqual(after[1:], before[1:])
        self.assertEqual(after[0].velocity, round(before[0].velocity * 10 ** (-4 / 40)))
        self.assertEqual(notes[0].velocity, 100)

    def test_snare_recovery_needs_both_heads_and_an_empty_gap(self):
        notes = [CanonicalNote(38, s, s + .08, 90) for s in (.2, .6, 1., 1.4, 3.8)]
        notes.append(CanonicalNote(49, .82, .9, 80))
        candidates = [CanonicalNote(p, s, s + .1, 72) for s, p in (
            (.1, 38), (.28, 38), (.4, 38), (.4, 40), (.8, 38), (1.2, 38), (1.6, 38), (4., 38),
        )]
        kit = np.ones((210, 2))
        drum = kit.copy()
        drum[60, 0] = .4
        result = _restore_snare_hits(notes, candidates, kit, drum, [38, 40], 50)
        recovered = CanonicalNote(38, .4, .5, 65)
        self.assertEqual(result, sorted([*notes, recovered], key=lambda n: n.start))
        kit[20] = 0
        self.assertIs(_restore_snare_hits(notes, candidates, kit, drum, [38, 40], 50), notes)

    def test_tom_fills_require_a_clear_direction_and_both_detectors(self):
        keys = (41, 43, 45, 47, 48, 50)
        notes = [CanonicalNote(47, t, t + .1, v) for t, v in zip((.2, .4, .6), (60, 115, 90))]
        notes.insert(1, CanonicalNote(49, .2, .3, 90))
        scores = np.zeros((50, len(keys)))
        scores[[10, 20, 30], 3] = .8

        def play(frequencies, second=scores):
            wave = np.zeros(44100)
            time = np.arange(6615) / 44100
            for i, hz in enumerate(frequencies, 1):
                start = i * 8820
                wave[start:start + len(time)] = np.sin(2 * np.pi * hz * time)
            return refine_tom_fills(notes, wave, scores, second, keys, 50)

        result = play([150, 120, 85])
        self.assertEqual([n.pitch for n in result], [47, 49, 47, 43])
        self.assertEqual([n.pitch for n in play([85, 105, 150])], [43, 49, 45, 47])
        self.assertEqual(play([120, 150, 180]), notes)
        self.assertEqual([(n.start, n.end, n.velocity) for n in result],
                         [(n.start, n.end, n.velocity) for n in notes])
        self.assertEqual(play([85, 90, 85]), notes)
        self.assertEqual(play([85, 150, 85]), notes)
        self.assertEqual(play([150, 120, 85], np.zeros_like(scores)), notes)
        self.assertEqual([n.pitch for n in notes], [47, 49, 47, 47])

    def test_crash_keeps_hits_and_uses_the_tail_to_check_loud_accents(self):
        time = np.arange(8820) / 44100
        strike = np.sin(2 * np.pi * 10000 * time)
        short = np.where(time < .08, strike, .05 * strike)
        wave = np.concatenate([short, strike] + [strike] * 13 + [short])
        notes = [CanonicalNote(49, i / 5, i / 5 + .1, 110 if i < 10 else 70) for i in range(16)]
        notes.extend([CanonicalNote(35, 0, .1, 112), CanonicalNote(49, 0, .1, 120)])
        result = balance_kit_dynamics(notes, wave, range(17))
        self.assertEqual(result[0], CanonicalNote(49, 0, .1, 93))
        self.assertEqual(result[1:], notes[1:])
        self.assertEqual(notes[0].velocity, 110)
        steady = [CanonicalNote(49, n.start, n.end, 110) for n in notes[:16]]
        self.assertEqual(balance_kit_dynamics(steady, wave, range(16)), steady)
        self.assertEqual(balance_kit_dynamics(notes, np.zeros_like(wave), range(16)), notes)

    def test_relative_cymbal_dynamics_keep_accents_and_other_instruments(self):
        # 相同力度的底鼓上，闭镲第一击偏轻，第二击偏响。
        time = np.arange(4410) / 44100
        bass = .4 * np.sin(2 * np.pi * 100 * time)
        strike = np.sin(2 * np.pi * 10000 * time)
        wave = np.concatenate([bass + amp * strike for amp in [.01, .4] + [.1] * 14])
        for pitch in (42, 51):
            notes = [CanonicalNote(pitch, i / 10, i / 10 + .08, 60 if i == 1 else 90)
                     for i in range(16)]
            notes.extend(CanonicalNote(key, 0, .08, 110) for key in (36, 38, 46, 49, 57))
            notes.append(CanonicalNote(pitch, 0, .08, 110))  # 同键但来自管弦分支
            updated = balance_kit_dynamics(notes, wave, range(len(notes) - 1))
            self.assertEqual([n.velocity for n in updated[:2]], [64 if pitch == 42 else 74, 66])
            self.assertEqual(updated[2:], notes[2:])
            self.assertEqual([n.velocity for n in notes[:2]], [90, 60])
            self.assertEqual([(n.pitch, n.start, n.end) for n in updated],
                             [(n.pitch, n.start, n.end) for n in notes])

    def test_cymbal_dynamics_skip_sparse_or_band_limited_recordings(self):
        notes = [CanonicalNote(42, i / 10, i / 10 + .08, 60 + i * 4) for i in range(16)]
        time = np.arange(44100 * 2) / 44100
        bass = np.sin(2 * np.pi * 100 * time)
        self.assertEqual(balance_kit_dynamics(notes, bass, range(16)), notes)
        high = np.sin(2 * np.pi * 10000 * time)
        self.assertEqual(balance_kit_dynamics(notes, high, range(15)), notes)

    def test_hat_review_only_rejects_extra_closed_hat_on_drum(self):
        from core.midi.hat_review import review

        primary = [CanonicalNote(p, t, t + 0.08) for p, t in
                   [(38, .2), (38, .4), (42, .4), (36, .6), (49, .8), (51, .8)]]
        extra = [CanonicalNote(p, t, t + 0.08) for p, t in
                 [(42, .2), (42, .6), (46, .6), (44, .6), (42, .8)]]
        keys = [42, 44, 46]
        scores = np.zeros((50, len(keys)))
        scores[30, 1] = .9
        noise = np.random.default_rng(3).normal(size=8820)
        wave = np.tile(noise, 5)
        notes = primary + extra
        updated = review(notes, primary, wave, scores, scores, keys, 50)
        self.assertEqual(updated, primary + extra[1:])
        self.assertEqual(review(notes, primary, wave * 0, scores, scores, keys, 50), notes)

    def test_band_dynamics_preserve_solo_hats_and_native_hits(self):
        t = np.arange(44100) / 44100
        wave = np.sin(2 * np.pi * 1000 * t) + np.sin(2 * np.pi * 10000 * t)
        hats = [CanonicalNote(42, i / 10, i / 10 + .08, 115 if i < 2 else 65) for i in range(8)]
        snare = [CanonicalNote(38, i / 10, i / 10 + .08, 115 if i == 0 else 65) for i in range(8) if i != 1]
        snare.append(CanonicalNote(38, .8, .88, 65))
        primary = hats + snare + [CanonicalNote(49, 0, .08), CanonicalNote(51, .8, .88)]
        notes = primary + [CanonicalNote(42, .8, .88, 115)]
        actual = _tame_bleed(notes, wave, primary)
        self.assertEqual([actual[i].velocity for i in (0, 8)], [101, 101])
        self.assertEqual([i for i, pair in enumerate(zip(notes, actual)) if pair[0] != pair[1]], [0, 8])
        self.assertEqual(_tame_bleed(notes, np.zeros_like(wave), primary), notes)

    def test_ride_repetition_needs_three_peers_and_quiet_tail(self):
        from core.midi.ride_review import recurring_rides

        x = np.zeros((4, 28))
        x[:, 15] = 9
        scores = np.tile([.01, .93, .04, .02], (4, 1))
        times = np.arange(4) * .25
        profiles = np.ones((4, 2, 1))
        tails = np.array([-15., -15., -15., -9.])

        def classify():
            return recurring_rides(x, scores, times, profiles, tails).tolist()

        self.assertEqual(classify(), [True, True, True, False])
        # 只有瞬态一致、尾响不同的音不能带动其他击打改判。
        profiles[3, 1] = -1.
        self.assertEqual(classify(), [False] * 4)
        profiles[3, 1] = 1.
        x[3, 0] = .2
        self.assertEqual(classify(), [False] * 4)
        x[3, 0] = 0.
        times[3] = 10.
        self.assertEqual(classify(), [False] * 4)

    def test_repeated_ride_weak_evidence_cannot_override_sustained_accent(self):
        from core.midi.ride_review import recurring_rides

        x = np.zeros((6, 28))
        x[:, 15] = 8
        x[0, 15] = 2
        x[1, 1] = .2
        scores = np.tile([.01, .93, .04, .02], (6, 1))
        notes = recurring_rides(x, scores, np.arange(6) / 3, np.ones((6, 2, 1)), np.zeros(6))
        self.assertEqual(notes.tolist(), [False, False, True, True, True, True])

    def test_local_ride_phrase_retains_similar_crashes_and_outer_beats(self):
        from unittest.mock import patch
        from core.midi.cymbals import _match_ride_phrases

        times = np.arange(16) * .25
        profiles = np.ones((16, 2, 1))
        profiles[8, 1] = -1
        possible = np.isin(np.arange(16), [0, 6, 8])
        accents = np.arange(16) == 15
        for similar in (False, True):
            profiles[15, 0] = 1 if similar else -1
            target = np.where(possible | accents, 49, 51)
            with patch("core.midi.cymbals._profiles", return_value=profiles):
                _match_ride_phrases(None, times, target, possible, times * 0, accents)
            self.assertEqual(np.flatnonzero(target == 49).tolist(),
                             [0, 6, 8, 15] if similar else [0, 8, 15])

    def test_ride_with_kick_keeps_possible_splash(self):
        from unittest.mock import patch
        from dettato.drums.infer import KEYS, FPS

        notes = [CanonicalNote(49, i / 4, i / 4 + .08) for i in range(1, 49)]
        kit = np.zeros((13 * FPS, len(KEYS)))
        kit[[round(n.start * FPS) for n in notes], KEYS.index(51)] = .91
        other = kit.copy()
        other[round(notes[20].start * FPS), KEYS.index(55)] = .08
        notes.append(CanonicalNote(36, notes[20].start, notes[20].end))
        with patch("core.midi.cymbals._profiles", return_value=np.ones((48, 2, 1))):
            result = refine_cymbals(notes, np.zeros(44100 * 13), kit, other, KEYS, FPS)
        self.assertEqual([n.pitch for n in result], [51] * 20 + [49] + [51] * 27 + [36])

    def test_swing_ride_requires_local_and_global_support(self):
        from core.midi.cymbals import _match_dominant_rides

        times = np.r_[np.arange(50) * .2 + .06 * (np.arange(50) % 2), 22., 22.4]
        tail = np.zeros(len(times))
        tail[2] = 5
        repeated = np.ones(len(times), dtype=bool)
        repeated[3] = False
        initial = np.full(len(times), 49)
        initial[:2] = [42, 54]
        target = initial.copy()
        _match_dominant_rides(None, times, target, repeated, tail, repeated)
        self.assertEqual(target.tolist(), [42, 54, 49, 49] + [51] * 46 + [49, 49])
        target = initial.copy()
        _match_dominant_rides(None, times, target, times < 7, tail, repeated)
        np.testing.assert_array_equal(target, initial)

    def test_swing_ride_uncertain_accent_needs_matching_timbre_on_both_sides(self):
        from unittest.mock import patch
        from core.midi.cymbals import _match_dominant_rides

        times = np.arange(48) * .2
        target = np.full(48, 49)
        repeated = np.ones(48, dtype=bool)
        repeated[[10, 20, 47]] = False
        profiles = np.ones((48, 2, 1))
        profiles[20, 1] = -1
        with patch("core.midi.cymbals._profiles", return_value=profiles):
            _match_dominant_rides(None, times, target, repeated, times * 0, ~repeated)
        self.assertEqual(np.flatnonzero(target == 49).tolist(), [20, 47])

    def test_tambourine_requires_sustained_dual_support_and_preserves_accents(self):
        from dettato.drums.infer import FPS, KEYS

        times = np.arange(40) * .2 + 1
        notes = [CanonicalNote(49, t, t + .08, 90) for t in times]
        notes.append(CanonicalNote(36, 3.2, 3.3))
        wave = np.zeros(10 * 44100)
        scores = np.zeros((10 * FPS, len(KEYS)))
        scores[:, KEYS.index(54)] = .7
        scores[3 * FPS, KEYS.index(49)] = .8
        result = refine_cymbals(notes, wave, scores, scores, KEYS, FPS)
        self.assertEqual([n.pitch for n in result], [54] * 10 + [49, 49] + [54] * 28 + [36])
        self.assertEqual([(n.start, n.end, n.velocity) for n in result],
                         [(n.start, n.end, n.velocity) for n in notes])
        for other in (np.zeros_like(scores), scores.copy()):
            other[5 * FPS:, KEYS.index(54)] = 0
            self.assertEqual(refine_cymbals(notes, wave, scores, other, KEYS, FPS), notes)

    def test_sparse_ride_phrase_survives_dense_tambourine_elsewhere(self):
        from core.midi.cymbals import _match_tambourine

        times = np.r_[np.arange(30) * .2, 15., 16., 17.]
        target = np.full(len(times), 51)
        target[:2] = (42, 46)
        _match_tambourine(times, target, times > 0, times < 0)
        self.assertEqual(target.tolist(), [42, 46] + [54] * 28 + [51] * 3)

    def test_layered_weak_crash_with_kick_next_to_accent(self):
        from dettato.drums.infer import FPS, KEYS

        times = np.arange(1., 4., .5)
        notes = [CanonicalNote(49, t, t + .08) for t in times]
        kit = np.zeros((5 * FPS, len(KEYS)))
        kit[:, KEYS.index(54)] = .2
        kit[:, KEYS.index(42)] = .65
        kit[FPS, KEYS.index(49)] = .9
        for kick in (35, 36):
            # 紧随重音的底鼓叠击需保留。远处的底鼓或错开 60 ms 的底鼓不足以保护。
            kicks = [CanonicalNote(kick, t, t + .08) for t in (1.54, 2.5)]
            result = refine_cymbals(notes + kicks, np.zeros(5 * 44100), kit, kit, KEYS, FPS)
            self.assertEqual([n.pitch for n in result], [49, 49, 42, 42, 42, 42, kick, kick])
            self.assertEqual(result[1], notes[1])
            kicks[0] = CanonicalNote(kick, 1.56, 1.64)
            result = refine_cymbals(notes + kicks, np.zeros(5 * 44100), kit, kit, KEYS, FPS)
            self.assertEqual(result[1].pitch, 42)

    def test_steady_rides_need_stable_spacing_timbre_and_distinct_accents(self):
        from unittest.mock import patch
        from core.midi.cymbals import _match_steady_rides

        times = np.arange(16) * .2 + 1
        repeated = times < 3.6
        tail = np.zeros(16)
        tail[0] = 5
        profiles = np.zeros((16, 2, 2))
        profiles[:, :, 0] = 1
        profiles[1, 0] = profiles[2, 1] = [0, 1]
        for stamps, accents, expected in (
            (times, ~repeated, [49] * 3 + [51] * 10 + [49] * 3),
            (times, times > 3.7, [49] * 16),
            (times + .04 * (np.arange(16) % 2), ~repeated, [49] * 16),
        ):
            target = np.full(16, 49)
            with patch("core.midi.cymbals._profiles", return_value=profiles):
                _match_steady_rides(None, stamps, target, repeated, tail, accents)
            self.assertEqual(target.tolist(), expected)

    def test_layered_cymbals_protect_accents_and_simultaneous_hats(self):
        from dettato.drums.infer import FPS, KEYS

        notes = [CanonicalNote(49, t, t + .08) for t in range(1, 7)]
        notes.append(CanonicalNote(42, 4, 4.08))
        kit = np.zeros((7 * FPS, len(KEYS)))
        kit[:, KEYS.index(54)] = .2
        kit[:, KEYS.index(42)] = .65
        other = kit.copy()
        kit[FPS, KEYS.index(44)] = .8
        kit[FPS, KEYS.index(51)] = .75
        # 真实叠击可能只有一个分支确认重镲，仍需原样保留。
        other[5 * FPS, KEYS.index(57)] = .139
        kit[6 * FPS, KEYS.index(49)] = .021
        wave = np.zeros(7 * 44100)
        result = refine_cymbals(notes, wave, kit, other, KEYS, FPS)
        self.assertEqual([n.pitch for n in result], [51, 42, 42, 49, 49, 49, 42])
        other[:, KEYS.index(54)] = 0
        self.assertEqual(refine_cymbals(notes, wave, kit, other, KEYS, FPS), notes)

    def test_stick_hat_requires_distinct_accent_and_no_existing_hit(self):
        from core.midi.cymbals import _match_stick_hats

        times = np.arange(1., 7.)
        hats = np.r_[3., np.arange(7., 15.)]
        strong = times > 3
        wave = np.zeros(16 * 44100)
        rng = np.random.default_rng(41)
        stick, accent = rng.normal(size=(2, 9 * 882))
        for ambiguous in (False, True):
            for t in np.r_[times, hats]:
                start = round(t * 44100) - 882
                wave[start:start + len(stick)] = accent if 4 <= t <= 6 and not ambiguous else stick
            target = np.full(6, 49)
            _match_stick_hats(wave, times, hats, target, strong, ~strong, np.zeros(6), times == 2)
            self.assertEqual(target.tolist(), [49] * 6 if ambiguous else [42, 46, 49, 49, 49, 49])

    def test_adjacent_phrase_preserves_similar_crash(self):
        from core.midi.cymbals import _match_rides

        times = np.array([.5, 1., 1.5, 7., 8.])
        wave = np.zeros(9 * 44100)
        clip = np.random.default_rng(6).normal(size=9 * 882)
        for t in times:
            start = round(t * 44100) - 882
            wave[start:start+len(clip)] = clip
        for accent, expected in [(False, 51), (True, 49)]:
            target = np.array([51, 51, 51, 49, 49])
            _match_rides(wave, times, target, np.arange(5) == 3,
                         np.array([False, False, False, False, accent]))
            self.assertEqual(target.tolist(), [51, 51, 51, expected, 49])

    def test_cymbal_velocity_needs_unique_same_family(self):
        from core.midi.cymbals import balance_cymbals

        def note(key, t, velocity=110):
            return CanonicalNote(key, t, t+.08, velocity)

        notes = [note(49, 1), note(35, 1), note(51, 2), note(49, 3), note(49, 3.08)]
        model = [note(57, 1.02, 70), note(51, 1.98), note(53, 2.02), note(49, 3.04)]
        result = balance_cymbals(notes, model)
        self.assertEqual(result, [note(49, 1, 90), *notes[1:]])
        self.assertEqual(notes[0].velocity, 110)

    def test_ride_profiles_require_both_attack_and_tail(self):
        from core.midi.cymbals import _match_rides

        times = np.arange(1, 8) * .5
        wave = np.zeros(4 * 44100)
        samples = np.arange(9 * 882) / 44100
        sound = np.sin(2 * np.pi * 9000 * samples)
        other = np.sin(2 * np.pi * 14000 * samples)
        for i, t in enumerate(times):
            a = round(t * 44100) - 882
            clip = sound.copy()
            if i == 4:
                clip[4*882:] = other[4*882:]
            if i == 5:
                clip[:4*882] = other[:4*882]
            wave[a:a+len(clip)] = clip * (i+1)
        result = np.array([51,51,51,49,49,49,49])
        _match_rides(wave, times, result, np.arange(7) != 6)
        self.assertEqual(result.tolist(), [51,51,51,51,49,49,49])

    def test_ride_pattern_protects_crash_accents_and_accompanying_drums(self):
        wave = np.random.default_rng(1).normal(0, .01, 44100 * 5)
        for start in range(22050, 44100 * 5, 22050):
            wave[start:start + 1764] *= 6
        wave[44100:55125] *= 10
        cymbals = [CanonicalNote(49, i / 2, i / 2 + .08, 90 + i) for i in range(1, 9)]
        kick = CanonicalNote(35, .5, .58)
        snare = CanonicalNote(38, 1, 1.08)
        keys = [49, 51, 42, 46, 57, 55, 52, 53, 59, 44]
        kit = np.zeros((250, len(keys)))
        kit[25:225:25, 1] = .8
        other = kit.copy()
        kit[76, 4] = .6
        other[100, 6] = .5
        notes = [kick, snare, *cymbals]
        out = refine_cymbals(notes, wave, kit, other, keys, 50)
        self.assertEqual([n.pitch for n in out], [35, 38, 51, 49, 49, 49, 51, 51, 51, 51])
        self.assertEqual([(n.start, n.end, n.velocity) for n in notes],
                         [(n.start, n.end, n.velocity) for n in out])
        self.assertTrue(all(n.pitch == 49 for n in cymbals))

    def test_gap_requires_matching_neighbors_and_weak_accent_scores(self):
        from dettato.drums.infer import FPS, KEYS

        wave = np.random.default_rng(5).normal(0, .01, 44100 * 5)
        notes = [CanonicalNote(49, i / 2, i / 2 + .08) for i in range(1, 9)]
        scores = np.zeros((250, len(KEYS)))
        for note in notes:
            start = round(note.start * 44100)
            wave[start:start + 1764] *= 8
            scores[round(note.start * FPS), KEYS.index(51)] = .9
        # 强瞬态处的弱候选，只有左右两侧都是 Ride 才允许补齐。
        wave[44100:45864] *= 10
        scores[50, KEYS.index(51)] = .3
        result = refine_cymbals(notes, wave, scores, scores, KEYS, FPS)
        self.assertEqual(result[1].pitch, 51)
        scores[75, KEYS.index(49)] = .6
        result = refine_cymbals(notes, wave, scores, scores, KEYS, FPS)
        self.assertEqual([n.pitch for n in result[:3]], [51, 49, 49])

    def test_repeated_sustained_crashes_do_not_become_ride(self):
        from dettato.drums.infer import FPS, KEYS

        wave = np.random.default_rng(3).normal(0, .001, 44100 * 5)
        notes = [CanonicalNote(49, i / 2, i / 2 + .08) for i in range(1, 10)]
        scores = np.zeros((250, len(KEYS)))
        for note in notes:
            start = round(note.start * 44100)
            wave[start:start + 12000] *= 12
            scores[round(note.start * FPS), KEYS.index(51)] = .91
        self.assertEqual(refine_cymbals(notes, wave, scores, scores, KEYS, FPS), notes)

    def test_openness_and_existing_hat_are_preserved(self):
        from dettato.drums.infer import FPS, KEYS

        wave = np.random.default_rng(2).normal(0, .01, 44100 * 4)
        notes = [CanonicalNote(49, i / 2, i / 2 + .08) for i in range(1, 8)]
        scores = np.zeros((200, len(KEYS)))
        for note in notes:
            start = round(note.start * 44100)
            wave[start:start + 1764] *= 8
            key = 46 if note.start == 1 else 42
            scores[round(note.start * FPS), KEYS.index(key)] = .9
        notes.append(CanonicalNote(42, 1.51, 1.59))
        result = refine_cymbals(notes, wave, scores, scores, KEYS, FPS)
        self.assertEqual([n.pitch for n in result], [42, 46, 49, 42, 42, 42, 42, 42])
        self.assertEqual(refine_cymbals(notes[:2], wave, scores, scores, KEYS, FPS), notes[:2])

    def test_dense_ride_requires_both_heads_and_short_neighbors(self):
        from dettato.drums.infer import FPS, KEYS

        notes = [CanonicalNote(49, i / 4, i / 4 + .08, 80 + i) for i in range(1, 12)]
        wave = np.random.default_rng(11).normal(0, .01, 44100 * 4)
        kit = np.zeros((4 * FPS, len(KEYS)))
        for note in notes:
            start = round(note.start * 44100)
            wave[start:start + 1764] *= 6
            frame = round(note.start * FPS)
            kit[frame, KEYS.index(51)] = .9
            # 弱重镲分数高于原有短尾规则的锚点阈值。
            kit[frame, KEYS.index(49)] = .006
        other = kit.copy()
        other[round(notes[2].start * FPS), KEYS.index(51)] = .1
        other[round(notes[4].start * FPS), KEYS.index(57)] = .8
        legacy = refine_cymbals(notes, wave, kit, other, KEYS, FPS, dense_ride=False)
        self.assertEqual(legacy, notes)
        result = refine_cymbals(notes, wave, kit, other, KEYS, FPS)
        self.assertEqual([n.pitch for n in result], [51, 51, 49, 51, 49, 51, 51, 51, 51, 51, 51])
        self.assertEqual([(n.start, n.end, n.velocity) for n in notes],
                         [(n.start, n.end, n.velocity) for n in result])
        self.assertEqual(refine_cymbals(notes[:5], wave, kit, other, KEYS, FPS), notes[:5])

    def test_same_key_can_have_two_roles(self):
        model = Mock(th_router=0.5, th_timpani=0.5)
        model.decode.return_value = ([0.1], [47], [0.8], "orchestral")
        values = np.zeros((10, 13))
        values[5, 6] = 0.9
        data = {"router": 0.8, "timpani": values}
        events = list(decode_hits(model, data, offset=2.0))
        self.assertEqual(events, [(False, 2.1, 47, 0.8), (True, 2.1, 47, 0.9)])
        self.assertFalse(model.decode.call_args.args[0]["timpani"].any())
        data["router"] = 0.1
        self.assertEqual(len(list(decode_hits(model, data))), 1)

    def test_config_is_available_offline(self):
        spec = MODEL_SPECS["dettato_drums"]
        self.assertIn("timpani_keys", spec.companion_files[0][3])
        self.assertFalse(spec.is_non_commercial)


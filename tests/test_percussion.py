"""打击乐路由与同键异义回归。"""

import unittest
from unittest.mock import Mock

import numpy as np

from core.midi.cymbals import refine_cymbals
from core.midi.percussion import decode_hits
from core.midi.schema import CanonicalNote
from core.model_catalog import MODEL_SPECS


class PercussionTests(unittest.TestCase):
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


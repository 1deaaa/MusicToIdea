"""分轨、联合共用的伴奏校时。"""

from dataclasses import replace
import unittest

from core.midi.accompaniment import align_accompaniment
from core.midi.mix_evidence import Candidate
from core.midi.schema import CanonicalCC, CanonicalNote, CanonicalTrack


class AccompanimentTests(unittest.TestCase):
    def setUp(self):
        self.chords = [
            CanonicalNote(pitch, i * .4 + .1, i * .4 + .49, 75)
            for i in range(5) for pitch in (60, 64, 67)
        ]
        self.track = CanonicalTrack("弦乐", 48, role="other", notes=self.chords)
        self.mix = [replace(n, start=n.start - .1, end=n.end - .1)
                    for n in self.chords if n.pitch != 67]

    def test_consistent_chords_move_together_without_overlapping_repeats(self):
        result, = align_accompaniment([self.track], self.mix)
        for original, aligned in zip(self.chords, result.notes):
            self.assertAlmostEqual(original.start - aligned.start, .08)
            self.assertEqual((original.pitch, original.velocity), (aligned.pitch, aligned.velocity))
        self.assertEqual(self.chords[0].start, .1)
        self.assertEqual(self.chords[2].end, .49)
        for a, b in zip(result.notes, result.notes[3:]):
            self.assertLessEqual(a.end, b.start)

    def test_rejects_single_chord_bleed_and_occupied_evidence(self):
        for mix in (self.mix[:2], self.mix[::2]):
            self.assertEqual(align_accompaniment([self.track], mix), [self.track])
        piano = CanonicalTrack("钢琴", 0, role="piano", notes=self.mix)
        tracks = [self.track, piano]
        self.assertEqual(align_accompaniment(tracks, self.mix), tracks)

    def test_protects_existing_performance_and_muted_tracks(self):
        for track in (replace(self.track, role="guitar"), replace(self.track, default_muted=True),
                      replace(self.track, pitch_bends=[(.3, 200)]),
                      replace(self.track, control_changes=[CanonicalCC(11, 95, .3)])):
            self.assertEqual(align_accompaniment([track], self.mix), [track])

    def test_short_releases_need_independent_attacks_and_direct_evidence(self):
        mix = [Candidate(n.pitch, n.start, n.start + .08, .9) for n in self.chords]
        weak = mix[0]._replace(confidence=.3)
        result, = align_accompaniment([self.track], [weak, *mix[1:]])
        self.assertEqual(result.notes[0], self.chords[0])
        for original, note, event in zip(self.chords[1:], result.notes[1:], mix[1:]):
            self.assertEqual(note, replace(original, end=event.end))
        self.assertEqual(align_accompaniment([self.track], mix[:6]), [self.track])
        for track in (replace(self.track, program=57),
                      replace(self.track, notes=[replace(n, end=n.start + .12) for n in self.chords])):
            self.assertEqual(align_accompaniment([track], mix), [track])

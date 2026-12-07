"""Jaw motion for local duck calls: envelope, packet timing and the receiving safety gates."""
import array
import math
from pathlib import Path
import sys
import threading
import unittest
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'python'))
from speech_mouth import MIN_DEGREES, MAX_DEGREES, MOUTH_ADVANCE_S, SOUND_MOUTH_SESSION
from sound_mouth import PACKET_POINTS, SEND_AHEAD_S, SoundMouth, jaw_points
import test_voice_motion as motion_fixture


def tone(amplitude=8000, seconds=.5, frequency=300, rate=24000):
    return array.array('h', (int(amplitude * math.sin(2 * math.pi * frequency * n / rate))
                             for n in range(int(seconds * rate)))).tobytes()


class FakeClock:
    """The cancel event's wait() advances time, so _run can be driven synchronously."""
    def __init__(self, now=100.):
        self.now = now

    def __call__(self):
        return self.now

    def event(self):
        clock = self

        class Event:
            cancelled = False

            def wait(self, seconds):
                clock.now += seconds
                return self.cancelled

            def set(self):
                self.cancelled = True
        return Event()


class JawPointsTest(unittest.TestCase):
    def test_silence_keeps_the_jaw_closed(self):
        points = jaw_points(bytes(2 * 24000), 24000)
        self.assertTrue(all(angle == MIN_DEGREES for _, angle in points))

    def test_a_loud_clip_opens_within_limits_and_closes_in_the_tail(self):
        points = jaw_points(tone(), 24000)
        angles = [angle for _, angle in points]
        self.assertGreater(max(angles), MIN_DEGREES + 3)
        self.assertLessEqual(max(angles), MAX_DEGREES)
        self.assertGreaterEqual(min(angles), MIN_DEGREES)
        self.assertEqual(angles[-1], MIN_DEGREES)
        offsets = [offset for offset, _ in points]
        self.assertEqual(offsets, sorted(offsets))
        self.assertGreater(offsets[-1], .5)  # The silent tail is included.

    def test_points_come_at_50_hz(self):
        offsets = [offset for offset, _ in jaw_points(tone(), 24000)]
        steps = {round(b - a, 3) for a, b in zip(offsets, offsets[1:])}
        self.assertEqual(steps, {.02})


class SoundMouthSenderTest(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()
        self.sent = []
        self.mouth = SoundMouth(self.sent.append, clock=self.clock)

    def run_clip(self, points, delay=.15):
        cancel = self.clock.event()
        first = self.clock() + delay - MOUTH_ADVANCE_S
        timed = [(first + offset, angle) for offset, angle in points]
        packets = [timed[i:i + PACKET_POINTS] for i in range(0, len(timed), PACKET_POINTS)]
        self.mouth._run(cancel, 7, packets)
        return first

    def test_packets_are_small_ordered_and_sent_just_ahead_of_their_first_point(self):
        points = [(i * .02, 5. + i % 3) for i in range(23)]
        first = self.run_clip(points)
        self.assertEqual([len(body['points']) for body in self.sent], [5, 5, 5, 5, 3])
        sequences = [body['sequence'] for body in self.sent]
        self.assertEqual(sequences, sorted(set(sequences)))
        stamps = [at for body in self.sent for at, _ in body['points']]
        self.assertEqual(stamps, sorted(stamps))
        self.assertAlmostEqual(stamps[0], first, places=3)
        self.assertAlmostEqual(stamps[-1], first + 22 * .02, places=3)
        for body in self.sent:
            self.assertEqual((body['session'], body['utterance']), (SOUND_MOUTH_SESSION, 7))
            self.assertLessEqual(len(body['points']), 8)

    def test_a_packet_never_leaves_more_than_the_receiver_accepts_ahead(self):
        sent_at = []
        self.mouth.send = lambda body: sent_at.append((self.clock(), body['points']))
        self.run_clip([(i * .02, 5.) for i in range(100)], delay=1.)
        for now, points in sent_at:
            self.assertLessEqual(points[-1][0] - now, SEND_AHEAD_S + PACKET_POINTS * .02 + .001)
            self.assertLess(points[-1][0] - now, 1.2)

    def test_stale_points_are_skipped_instead_of_poisoning_the_packet(self):
        self.clock.now = 105.
        cancel = self.clock.event()
        late = [(104.0, 5.), (104.02, 5.), (104.9, 6.), (105.0, 7.)]  # 1 s and .1 s late
        self.mouth._run(cancel, 7, [late])
        self.assertEqual([[round(a, 3), g] for a, g in self.sent[0]['points']], [[104.9, 6.], [105.0, 7.]])
        self.sent.clear()
        self.mouth._run(cancel, 7, [[(90., 5.)]])
        self.assertEqual(self.sent, [])

    def test_cancel_stops_sending(self):
        cancel = self.clock.event()
        cancel.set()
        self.mouth._run(cancel, 7, [[(101., 5.)]])
        self.assertEqual(self.sent, [])

    def test_stop_releases_the_jaw_with_an_empty_packet_and_a_newer_sequence(self):
        self.mouth.send = Mock()
        self.mouth.start([(0., 5.), (.02, 6.)], .15)
        self.mouth.stop()
        bodies = [call.args[0] for call in self.mouth.send.call_args_list]
        self.assertEqual(bodies[-1]['points'], [])
        self.assertEqual(bodies[-1]['session'], SOUND_MOUTH_SESSION)
        self.assertEqual([b['sequence'] for b in bodies], sorted({b['sequence'] for b in bodies}))
        self.mouth.stop()  # Nothing running: no extra packet.
        self.assertEqual(self.mouth.send.call_count, len(bodies))

    def test_each_clip_gets_a_newer_utterance_and_sequence(self):
        self.mouth.send = Mock()
        self.mouth.start([(0., 5.)], .15)
        first = self.mouth.utterance
        self.mouth.start([(0., 5.)], .15)
        self.assertEqual(self.mouth.utterance, first + 1)
        self.mouth.stop()
        sequences = [call.args[0]['sequence'] for call in self.mouth.send.call_args_list]
        self.assertEqual(sequences, sorted(set(sequences)))

    def test_counters_start_from_wall_clock_so_a_restart_stays_ahead(self):
        self.assertGreater(self.mouth.utterance, 1_700_000_000_000)
        self.assertGreater(self.mouth.sequence, 1_700_000_000_000)

    def test_ipc_failure_never_escapes(self):
        self.mouth.send = Mock(side_effect=OSError('socket gone'))
        self.run_clip([(0., 5.)])
        self.mouth.stop()

    def test_empty_clip_starts_nothing(self):
        self.mouth.send = Mock()
        self.mouth.start([], .15)
        self.mouth.send.assert_not_called()


class SoundMouthMotionTest(unittest.TestCase):
    """The receiving side: no chat session, but every other speech-jaw gate still applies."""
    def setUp(self):
        self.f = motion_fixture.VoiceMotionTest()
        self.f.setUp()
        self.c, self.access = self.f.c, self.f.access
        self.access.heartbeat(None)  # No chat session at all.
        self.sequence = 0

    def advance(self, seconds):
        end = self.f.now + seconds
        while self.f.now < end:
            self.f.now = min(end, self.f.now + .05)
            self.access.tick()

    def submit(self, points, utterance=1):
        self.sequence += 1
        return self.access.speech(SOUND_MOUTH_SESSION, utterance, self.sequence, points)

    def test_jaw_follows_a_sound_without_any_chat_session(self):
        self.assertIsNone(self.access.voice_session)
        self.assertTrue(self.submit([[self.f.now + .1, 6.], [self.f.now + .2, 9.]])['ok'])
        self.advance(.15)
        self.assertEqual(self.c.mouth, 6.)
        self.advance(.1)
        self.assertEqual(self.c.mouth, 9.)
        self.advance(.4)
        self.assertEqual(self.c.mouth, MIN_DEGREES)  # Lease ended: jaw restored.

    def test_other_sessions_still_need_a_fresh_chat_heartbeat(self):
        with self.assertRaisesRegex(ValueError, 'voice session'):
            self.access.speech(101, 1, 1, [[self.f.now + .1, 6.]])

    def test_stop_packet_closes_the_jaw_at_once(self):
        self.submit([[self.f.now + .1, 7.]])
        self.advance(.15)
        self.assertEqual(self.c.mouth, 7.)
        self.submit([])
        self.assertEqual(self.c.mouth, MIN_DEGREES)

    def test_a_new_clip_can_follow_a_stopped_one(self):
        self.submit([[self.f.now + .1, 7.]], utterance=1)
        self.advance(.15)
        self.submit([], utterance=1)
        self.submit([[self.f.now + .1, 8.]], utterance=2)
        self.advance(.15)
        self.assertEqual(self.c.mouth, 8.)

    def test_the_jaw_stays_shut_whenever_the_body_gates_say_so(self):
        changes = [dict(mode='shadow'), dict(mode='off'), dict(mode='calibrate'),
                   dict(mode='servo_debug'), dict(enabled=False),
                   dict(phase='getup'), dict(phase='default_pose'), dict(pick=True),
                   dict(roll=1000), dict(sitstand='sit'), dict(kick='left'), dict(kick='right'),
                   dict(ready=False), dict(watchdog=True)]
        for change in changes:
            with self.subTest(change=change):
                self.setUp()
                self.c.mode = change.get('mode', 'policy')
                self.c.feedback.enabled = change.get('enabled', True)
                self.c.recovery.phase = change.get('phase', 'walk')
                self.c.pick_active = change.get('pick', False)
                self.c.roulade_until = change.get('roll', 0)
                self.c.sitstand_phase = change.get('sitstand', 'idle')
                self.c.kick_until = 1000 if 'kick' in change else 0
                self.c.kick_side = change.get('kick')
                self.f.motion_status.update(full_robot_ready=change.get('ready', True),
                                            mcu_watchdog=change.get('watchdog', False))
                before = self.c.mode, self.c.input_source, self.c.bridge.notify.call_count
                self.submit([[self.f.now + .1, 6.]])
                self.advance(.2)
                self.assertEqual(self.c.mouth, 0)
                self.assertFalse(self.c.arm_pending)
                self.assertEqual(before, (self.c.mode, self.c.input_source, self.c.bridge.notify.call_count))

    def test_hold_mode_also_animates_the_jaw(self):
        self.c.mode = 'hold'
        self.submit([[self.f.now + .1, 6.]])
        self.advance(.15)
        self.assertEqual(self.c.mouth, 6.)

    def test_out_of_range_points_are_rejected(self):
        for points in ([[self.f.now + .1, MAX_DEGREES + 1]], [[self.f.now + 5., 6.]], [[self.f.now - 1., 6.]]):
            with self.subTest(points=points), self.assertRaises(ValueError):
                self.submit(points)
        self.assertEqual(self.c.mouth, 0)


if __name__ == '__main__':
    unittest.main()

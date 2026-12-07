"""Gentle Default pose: Hold walks to the Default pose at a limited speed instead of jumping."""
import sys
from pathlib import Path
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'python'))
import controller
import wire
from rl_core import DEFAULT_DEG, MOTOR_IDS, MOUTH_INDEX
import test_motion_baseline

CRouch = [a + (25. if i % 2 else -25.) for i, a in enumerate(DEFAULT_DEG)]  # Far from the Default pose.
CRouch[MOUTH_INDEX] = DEFAULT_DEG[MOUTH_INDEX]


class HoldRampTest(unittest.TestCase):
    def setUp(self):
        self.f = test_motion_baseline.BaselineTest()
        self.addCleanup(self.f.doCleanups)
        self.f.make_motion(enabled=False, synchronized_clock=True)
        self.c = self.f.c
        self.ticks = round(controller.HOLD_RAMP_S / controller.CONTROL_PERIOD)

    def sent(self):
        return wire.COMMAND.unpack(self.c.bridge.notify.call_args.args[1])

    def tick(self, angles, enabled=True):
        self.f.now += controller.CONTROL_PERIOD
        self.f.feedback(enabled=enabled, angles=angles, targets=angles)
        self.c.step()
        return self.sent()

    def start_hold_from(self, angles):
        self.f.feedback(enabled=False, angles=angles, targets=angles)
        self.c.set_mode('hold')
        first = self.tick(angles, enabled=False)
        self.assertEqual(first[4], wire.ARM)
        return first

    def test_enabling_in_hold_starts_at_the_measured_pose_then_moves_a_small_step(self):
        first = self.start_hold_from(CRouch)
        self.assertEqual(list(first[7:]), CRouch)  # Arming uses measured angles.
        after = self.tick(CRouch)
        self.assertEqual(after[4], wire.HOLD)
        far = max(abs(a - b) for i, (a, b) in enumerate(zip(self.c.policy.default_deg, CRouch)) if i != MOUTH_INDEX)
        moves = [abs(a - b) for a, b in zip(after[7:], CRouch)]
        self.assertLessEqual(max(moves), far / self.ticks + 1e-3)
        self.assertGreater(max(moves), 0)  # It really is moving.

    def test_every_joint_arrives_at_the_default_pose_in_two_seconds_and_stays(self):
        self.start_hold_from(CRouch)
        previous = list(CRouch)
        frames = []
        for _ in range(self.ticks + 20):
            frame = self.tick(previous)
            previous = list(frame[7:])
            frames.append(previous)
        self.assertEqual(frames[self.ticks - 1], self.c.policy.default_deg)
        self.assertEqual(frames[-1], self.c.policy.default_deg)
        self.assertNotEqual(frames[self.ticks // 2], self.c.policy.default_deg)

    def test_a_joint_already_in_place_does_not_move_and_the_mouth_is_not_ramped(self):
        self.start_hold_from(DEFAULT_DEG)
        frame = self.tick(DEFAULT_DEG)
        self.assertEqual(list(frame[7:]), self.c.policy.default_deg)

    def test_leaving_hold_and_coming_back_starts_the_ramp_over_from_the_measured_pose(self):
        self.start_hold_from(CRouch)
        for _ in range(40):
            self.tick(CRouch)
        self.c.set_mode('off')
        self.assertIsNone(self.c._hold_ramp)
        frame = self.start_hold_from(CRouch)
        self.assertEqual(list(frame[7:]), CRouch)
        again = self.tick(CRouch)
        self.assertLess(max(abs(a - b) for a, b in zip(again[7:], CRouch)), 2.)

    def test_a_new_enable_while_still_in_hold_starts_over(self):
        self.start_hold_from(CRouch)
        for _ in range(10):
            self.tick(CRouch)
        self.c.arm_pending = True  # What a torque drop followed by re-enable does.
        frame = self.tick(CRouch)
        self.assertEqual(frame[4], wire.ARM)
        self.assertIsNone(self.c._hold_ramp)

    def test_speed_none_keeps_the_manufacturers_instant_default_pose(self):
        with patch.object(controller, 'HOLD_RAMP_S', None):
            self.start_hold_from(CRouch)
            frame = self.tick(CRouch)
        self.assertEqual(list(frame[7:]), self.c.policy.default_deg)

    def test_other_modes_never_use_the_ramp(self):
        self.f.feedback(enabled=False, angles=CRouch, targets=CRouch)
        self.c.set_mode('shadow')
        self.tick(CRouch, enabled=False)
        self.assertIsNone(self.c._hold_ramp)

    def test_park_reaches_its_own_pose_and_hold_goes_back_to_default(self):
        self.f.feedback(enabled=True, angles=CRouch, targets=CRouch)
        self.c.set_hold_pose(controller.PARK_DEG)
        previous = list(CRouch)
        for _ in range(2 * self.ticks + 10):
            previous = list(self.tick(previous)[7:])
        self.assertEqual([round(a, 2) for a in previous], controller.PARK_DEG)
        self.c.set_hold_pose(None)
        for _ in range(self.ticks + 5):
            previous = list(self.tick(previous)[7:])
        self.assertEqual([round(a, 2) for a in previous], self.c.policy.default_deg)

    @patch.object(controller, 'PARK_HEAD_FIRST_S', 0.6)
    def test_park_can_move_neck_and_head_first_and_the_legs_after(self):
        legs = list(range(10))
        head = list(controller.PARK_HEAD_INDEX)
        self.assertEqual([MOTOR_IDS[i] for i in head], [30, 31, 32, 33])
        self.f.feedback(enabled=True, angles=CRouch, targets=CRouch)
        self.c.set_hold_pose(controller.PARK_DEG)
        head_ticks = round(controller.PARK_HEAD_FIRST_S / controller.CONTROL_PERIOD)
        previous = list(CRouch)
        for n in range(1, head_ticks + 1):
            previous = list(self.tick(previous)[7:])
            if n == head_ticks // 2:
                self.assertTrue(all(previous[i] == CRouch[i] for i in legs))  # Legs wait.
                self.assertTrue(any(previous[i] != CRouch[i] for i in head))  # Head is already moving.
        for i in head:
            self.assertAlmostEqual(previous[i], controller.PARK_DEG[i], places=1)
        self.assertTrue(all(abs(previous[i] - CRouch[i]) < 1.5 for i in legs))  # Legs just starting.

    def test_park_moves_neck_and_legs_together_by_default(self):
        self.assertEqual(controller.PARK_HEAD_FIRST_S, 0.0)
        self.f.feedback(enabled=True, angles=CRouch, targets=CRouch)
        self.c.set_hold_pose(controller.PARK_DEG)
        half = list(self.tick(CRouch)[7:])
        for _ in range(self.ticks // 2 - 1):
            half = list(self.tick(half)[7:])
        for i in (0, 2, 10):  # A leg joint, a hip joint and the neck are all about half way.
            done = (half[i] - CRouch[i]) / (controller.PARK_DEG[i] - CRouch[i])
            self.assertAlmostEqual(done, .5, delta=.05)

    def test_park_is_forgotten_when_leaving_hold(self):
        self.c.set_hold_pose(controller.PARK_DEG)
        self.c.set_mode('off')
        self.assertIsNone(self.c.hold_pose)
        self.c.set_mode('hold')
        self.assertIsNone(self.c.hold_pose)

    def test_park_pose_is_mirrored_and_keeps_the_jaw_closed(self):
        p = controller.PARK_DEG
        self.assertEqual(len(p), 15)
        for left, right in zip(p[0:5], p[5:10]):
            self.assertEqual(left, -right)
        self.assertEqual(p[MOUTH_INDEX], 0.0)


    def test_park_reads_an_optional_custom_pose_file_each_press(self):
        import json, tempfile
        with tempfile.TemporaryDirectory() as d:
            with patch.object(controller, 'DATA', Path(d)):
                self.c.park()
                self.assertEqual(self.c.hold_pose, controller.PARK_DEG)
                custom = list(controller.PARK_DEG); custom[10] = 40.; custom[MOUTH_INDEX] = 9.
                (Path(d) / 'park-pose.json').write_text(json.dumps(custom))
                self.c.park()
                self.assertEqual(self.c.hold_pose[10], 40.)
                self.assertEqual(self.c.hold_pose[MOUTH_INDEX], 0.)  # Jaw is never taken from the file.
                (Path(d) / 'park-pose.json').write_text('[1, 2]')
                self.c.park()
                self.assertEqual(self.c.hold_pose, controller.PARK_DEG)


if __name__ == '__main__':
    unittest.main()

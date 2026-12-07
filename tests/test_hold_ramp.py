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
        self.step_deg = controller.HOLD_RAMP_DPS * controller.CONTROL_PERIOD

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
        moves = [abs(a - b) for a, b in zip(after[7:], CRouch)]
        self.assertLessEqual(max(moves), self.step_deg + 1e-4)
        self.assertGreater(max(moves), self.step_deg * .9)  # It really is moving.

    def test_every_joint_closes_in_on_the_default_pose_and_stops_there(self):
        self.start_hold_from(CRouch)
        previous = list(CRouch)
        frame = None
        for _ in range(int(60 / self.step_deg) + 50):
            frame = self.tick(previous)
            target = list(frame[7:])
            jump = max(abs(a - b) for i, (a, b) in enumerate(zip(target, previous)) if i != MOUTH_INDEX)
            self.assertLessEqual(jump, self.step_deg + 1e-4)  # Never faster than the limit.
            previous = target
        self.assertEqual(list(frame[7:]), self.c.policy.default_deg)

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
        self.assertLessEqual(max(abs(a - b) for a, b in zip(again[7:], CRouch)), self.step_deg + 1e-4)

    def test_a_new_enable_while_still_in_hold_starts_over(self):
        self.start_hold_from(CRouch)
        for _ in range(10):
            self.tick(CRouch)
        self.c.arm_pending = True  # What a torque drop followed by re-enable does.
        frame = self.tick(CRouch)
        self.assertEqual(frame[4], wire.ARM)
        self.assertIsNone(self.c._hold_ramp)

    def test_speed_none_keeps_the_manufacturers_instant_default_pose(self):
        with patch.object(controller, 'HOLD_RAMP_DPS', None):
            self.start_hold_from(CRouch)
            frame = self.tick(CRouch)
        self.assertEqual(list(frame[7:]), self.c.policy.default_deg)

    def test_other_modes_never_use_the_ramp(self):
        self.f.feedback(enabled=False, angles=CRouch, targets=CRouch)
        self.c.set_mode('shadow')
        self.tick(CRouch, enabled=False)
        self.assertIsNone(self.c._hold_ramp)


if __name__ == '__main__':
    unittest.main()

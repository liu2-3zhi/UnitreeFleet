import math
import unittest

from relative_position import (
    estimate_ground_pose,
    formation_velocity,
    ground_marker_to_map_pose,
)


class RelativePositionTests(unittest.TestCase):
    def test_manual_markers_are_normalized_to_the_reference_ground_frame(self):
        markers = {
            "reference": (1.0, 2.0, 0.1, math.pi / 4),
            "follower": (3.0, 5.0, 0.2, math.pi / 2),
        }

        pose = ground_marker_to_map_pose(markers, "follower", "reference")

        self.assertAlmostEqual(pose[0], 2.0)
        self.assertAlmostEqual(pose[1], 3.0)
        self.assertAlmostEqual(pose[2], 0.1)
        self.assertAlmostEqual(pose[3], math.pi / 4)

    def test_odometry_delta_is_projected_onto_marked_ground_heading(self):
        marker = (5.0, 8.0, 0.0, math.pi / 2)

        pose = estimate_ground_pose(
            marker,
            initial_pose=(10.0, 20.0, 0.0),
            current_pose=(10.0, 21.0, math.pi / 4),
        )

        self.assertAlmostEqual(pose[0], 4.0)
        self.assertAlmostEqual(pose[1], 8.0)
        self.assertAlmostEqual(pose[2], 3 * math.pi / 4)

    def test_formation_velocity_is_bounded_and_zero_at_target(self):
        command = formation_velocity(
            current_pose=(0.0, 0.0, 0.0),
            target_pose=(10.0, 0.0, math.pi),
        )

        self.assertLessEqual(math.hypot(command[0], command[1]), 0.25)
        self.assertLessEqual(abs(command[2]), 0.35)
        self.assertGreater(command[0], 0.0)

        self.assertEqual(
            formation_velocity((1.0, 2.0, 0.3), (1.0, 2.0, 0.3)),
            (0.0, 0.0, 0.0),
        )


if __name__ == "__main__":
    unittest.main()

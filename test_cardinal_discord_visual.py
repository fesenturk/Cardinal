"""Same-turn visual measurements must appear independently, including a true zero effect."""

from io import BytesIO
import unittest
from unittest.mock import patch

from cardinal_discord_synapses import (
    _activity_volume,
    _drawing_tools,
    _scene,
    _view_axes,
    render_reply_activity,
)


class ReplyPictureTests(unittest.TestCase):
    def picture(self, **fields):
        images, _, _ = _drawing_tools()
        return images.open(
            BytesIO(render_reply_activity(dict(neuro_step=19, **fields)))
        ).convert("RGB")

    def test_face_is_bound_to_turn_and_expression_changes_portrait_pixels(self):
        def face(**emotions):
            image = self.picture(
                face_state=dict(step=19, emotions=emotions, regulation={})
            )
            return image.crop((8, 4, 173, 168)).tobytes()

        self.assertNotEqual(face(joy=1.0), face(sadness=1.0))
        mismatched = dict(step=18, emotions={"fear": 1.0}, regulation={})
        self.assertIsNone(
            render_reply_activity(dict(neuro_step=19, face_state=mismatched))
        )

    def test_body_relative_xyz_renders_at_rest_and_freezes_with_its_turn(self):
        from cardinal_motor_output import (
            motor_output,
            checked_output,
            speech_only,
            text_with_axes,
        )

        origin = motor_output(19, 0.0, 0.0, 0.0)
        right = motor_output(19, 1.0, 0.0, 0.0)
        still = self.picture(body_connected=False, motor_output=origin)
        moving = self.picture(body_connected=False, motor_output=right)
        # The marker itself moves on the axes in the attachment.
        box = (0, still.height - 190, 246, still.height)
        self.assertNotEqual(still.crop(box).tobytes(), moving.crop(box).tobytes())
        self.assertIsNone(
            render_reply_activity(dict(neuro_step=20, motor_output=right))
        )
        self.assertIsNone(checked_output(dict(right, y=float("nan")), 19))
        text = text_with_axes(
            "Taking a step.", {"neuro_step": 19, "motor_output": right}
        )
        self.assertIn("X +1.000", text)
        self.assertEqual(speech_only(text), "Taking a step.")
        self.assertLessEqual(
            len(text_with_axes("x" * 2000, {"neuro_step": 19, "motor_output": right})),
            2000,
        )

    def test_region_activity_and_both_muting_effects_draw_without_synaptic_edges(self):
        fly = dict(
            units=438,
            firing=28,
            mean_rate=0.18,
            regions=[
                dict(
                    name="Superior lateral protocerebrum (left)",
                    units=46,
                    firing=4,
                    mean_rate=0.29,
                )
            ],
        )
        areas = dict(step=19, window_ms=50, fly=fly)
        effect = dict(
            method="readout_ablation_tv_v1",
            positions=[1, 4, 12],
            without_fly=0.0,
            without_human=0.023,
        )
        region_only = self.picture(region_activity=areas)
        combined = self.picture(region_activity=areas, reply_effect=effect)
        zero_both = self.picture(
            region_activity=areas, reply_effect={**effect, "without_human": 0.0}
        )
        self.assertNotEqual(
            region_only.crop((530, 70, 1010, 150)).tobytes(),
            combined.crop((530, 70, 1010, 150)).tobytes(),
        )
        self.assertNotEqual(
            zero_both.crop((770, 78, 1010, 142)).tobytes(),
            combined.crop((770, 78, 1010, 142)).tobytes(),
        )
        self.assertEqual(
            region_only.crop((0, 175, 1040, 568)).tobytes(),
            combined.crop((0, 175, 1040, 568)).tobytes(),
        )

    def test_highlights_follow_registered_triangles_and_use_depth(self):
        group = {
            "unit": "µm",
            "names": ["A", "B"],
            "points": [
                [-40, 0, 30, 0],
                [-35, -10, 0, 0],
                [-30, 12, 0, 0],
                [30, -8, 0, 1],
                [37, 10, 0, 1],
                [42, 0, 30, 1],
            ],
            "triangles": [[0, 1, 2], [3, 4, 5]],
        }
        _scene.cache_clear()
        self.addCleanup(_scene.cache_clear)
        with patch(
            "cardinal_discord_synapses._reply_geometry", return_value={"fly": group}
        ):

            def panel(name):
                return _activity_volume(
                    "fly", [{"name": name, "mean_rate": 0.4}], {}, 280, 200
                )

            _drawing_tools()
            from PIL import ImageChops

            empty = panel("missing")
            for name, left, right in (("A", 0, 140), ("B", 140, 280)):
                bounds = ImageChops.difference(panel(name), empty).getbbox()
                self.assertIsNotNone(bounds)
                self.assertGreaterEqual(bounds[0], left)
                self.assertLessEqual(bounds[2], right)
        self.assertNotEqual(
            _view_axes("fly", (0, 0, 20))[:2], _view_axes("fly", (0, 0, 0))[:2]
        )

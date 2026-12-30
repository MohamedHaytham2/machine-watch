"""اختبارات الخادم والموديل: python -m unittest discover -s tests"""

import json
import unittest

import app


class FeatureTests(unittest.TestCase):
    def test_derived_columns_follow_train_formula(self):
        feats = app.row_to_features({"air_temp": 300, "process_temp": 310,
                                     "rpm": 1500, "torque": 40, "tool_wear": 100})
        self.assertAlmostEqual(feats["temp_diff"], 10.0)
        self.assertAlmostEqual(feats["strain"], 4000.0)
        self.assertAlmostEqual(feats["power"], 40 * 1500 * 2 * 3.141592653589793 / 60, places=4)

    def test_one_hot_type(self):
        feats = app.row_to_features({"type": "h"})
        self.assertEqual((feats["type_L"], feats["type_M"], feats["type_H"]), (0, 0, 1))

    def test_missing_type_falls_back_to_m(self):
        feats = app.row_to_features({})
        self.assertEqual(feats["type_M"], 1)


class PredictionTests(unittest.TestCase):
    def test_worn_tool_and_high_speed_is_flagged(self):
        out = app.predict({"air_temp": 303, "process_temp": 312, "rpm": 2800,
                           "torque": 60, "tool_wear": 200, "type": "L"})
        self.assertGreater(out["proba"], 0.5)
        self.assertEqual(out["level"], "danger")

    def test_calm_readings_stay_low(self):
        out = app.predict({"air_temp": 298, "process_temp": 308, "rpm": 1300,
                           "torque": 20, "tool_wear": 5, "type": "M"})
        self.assertLess(out["proba"], 0.15)
        self.assertEqual(out["level"], "ok")

    def test_probability_is_a_probability(self):
        out = app.predict({"rpm": 2000, "torque": 45, "tool_wear": 120})
        self.assertGreaterEqual(out["proba"], 0.0)
        self.assertLessEqual(out["proba"], 1.0)

    def test_payload_is_json_serialisable(self):
        json.dumps(app.predict({"rpm": 2000}))


if __name__ == "__main__":
    unittest.main()

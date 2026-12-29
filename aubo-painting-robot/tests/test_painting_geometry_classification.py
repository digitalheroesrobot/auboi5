import unittest
from unittest.mock import patch

import numpy as np

from core.f6_surfaces import DEFAULT_SURFACE, SURFACES
from core.painting_geometry import (
    INSPECTION_TYPES,
    attach_small_circular_holes,
    classify_painting_geometry,
    inspection_catalogue,
)


class GeometryInspectionClassificationTests(unittest.TestCase):
    def test_unrecognized_valid_patch_defaults_to_curved_surface(self):
        vertices = np.asarray(
            [[0.0, 0.0, 0.0], [40.0, 0.0, 0.0], [0.0, 40.0, 0.0]],
            dtype=float,
        )
        faces = np.asarray([[0, 1, 2]], dtype=int)
        labels = np.asarray([7], dtype=int)
        patches = [{"patch_id": 7, "classification": "curved", "cylindrical_fit": {}}]

        with patch("core.painting_geometry.detect_bore", return_value=None), patch(
            "core.painting_geometry.circular_pattern", return_value=None
        ):
            result = classify_painting_geometry(vertices, faces, labels, patches)

        record = result["patches"][0]
        self.assertEqual(record["type"], "side_surface")
        self.assertEqual(record["recommended_method"], DEFAULT_SURFACE)
        self.assertEqual(record["group_id"], 4)
        self.assertEqual(DEFAULT_SURFACE, "visible_side")

    def test_inspection_catalogue_uses_only_the_four_surface_types(self):
        patches = [
            {"patch_id": 1, "type": "surface", "recommended_method": "auto", "group_id": 1},
            {"patch_id": 2, "type": "hole", "recommended_method": "internal_circular", "group_id": 2},
            {"patch_id": 3, "type": "circle", "recommended_method": "flange", "group_id": 3},
            {"patch_id": 4, "type": "side_surface", "recommended_method": "visible_side", "group_id": 4},
            {"patch_id": 5, "type": "side_surface", "recommended_method": "visible_side", "group_id": 44},
            {"patch_id": 6, "type": "hole", "recommended_method": "internal_helical", "group_id": 66},
        ]
        report = {
            "painting_geometry": {
                "patches": patches,
                "neighbors": {},
                "world_vertical_local": [0.0, 0.0, 1.0],
            },
            "painting_group_overrides": {
                "1": {"surface_type": "large_opening"},
                "2": {"surface_type": "hole"},
                "3": {"surface_type": "flange"},
                "4": {"surface_type": "visible_side"},
                "5": {"surface_type": "visible_side"},
                "6": {"surface_type": "hole"},
            },
        }

        result = inspection_catalogue(report)
        records = {record["patch_id"]: record for record in result["patches"]}

        self.assertEqual(set(SURFACES), {"large_opening", "hole", "flange", "visible_side"})
        self.assertEqual(records[1]["surface_type"], "large_opening")
        self.assertEqual(records[2]["surface_type"], "hole")
        self.assertEqual(records[3]["surface_type"], "flange")
        self.assertEqual(records[4]["surface_type"], "visible_side")
        self.assertEqual(records[5]["surface_type"], "visible_side")
        self.assertEqual(records[6]["surface_type"], "hole")
        self.assertEqual(
            {patch_id: record["group_id"] for patch_id, record in records.items()},
            {1: 1, 2: 2, 3: 3, 4: 4, 5: 4, 6: 2},
        )
        self.assertEqual(result["group_count"], 4)
        self.assertEqual(
            [INSPECTION_TYPES[records[i]["type"]][0] for i in range(1, 5)],
            ["Large Opening", "Circular Bore", "Flange", "Curved Surface"],
        )
        self.assertTrue(all(record["surface_type"] in SURFACES for record in records.values() if record["type"] != "invalid"))
        self.assertNotIn("review", {record["type"] for record in records.values()})

    def test_small_bore_still_attaches_to_a_flange(self):
        records = [
            {
                "patch_id": 1,
                "type": "hole",
                "recommended_method": None,
                "diameter_mm": 12.0,
                "reason": "verified bore",
            },
            {
                "patch_id": 2,
                "type": "circle",
                "recommended_method": "circular",
                "reason": "planar_circle",
            },
        ]
        neighbors = {1: {2}, 2: {1}}

        attach_small_circular_holes(records, neighbors, sprayer_diameter_mm=45.0)

        self.assertEqual(records[0]["type"], "circle")
        self.assertEqual(records[0]["attached_to"], 2)
        self.assertEqual(records[0]["recommended_method"], "circular")

    def test_legacy_automatic_method_is_normalized_to_curved_surface(self):
        report = {
            "painting_geometry": {
                "patches": [
                    {"patch_id": 9, "type": "surface", "recommended_method": "auto", "group_id": 1}
                ],
                "neighbors": {},
                "world_vertical_local": [0.0, 0.0, 1.0],
            }
        }

        result = inspection_catalogue(report)
        record = result["patches"][0]

        self.assertEqual(record["surface_type"], DEFAULT_SURFACE)
        self.assertEqual(record["type"], "side_surface")
        self.assertEqual(record["group_id"], 4)
        self.assertEqual(INSPECTION_TYPES[record["type"]][0], "Curved Surface")


if __name__ == "__main__":
    unittest.main()

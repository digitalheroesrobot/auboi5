import unittest

import numpy as np
import trimesh

from core.geometry_analyzer import (
    analyze_geometry,
    filter_small_surface_patches,
    restore_pre_filter_patch_labels,
)
from stages.stage2_surface_identification import FACE_EXCLUDED, identify_paintable_surfaces
from core.painting_geometry import (
    classify_painting_geometry,
    face_type_colors,
    filter_painting_catalogue,
)


class SmallPatchFilterTests(unittest.TestCase):
    def test_small_circle_fit_alone_does_not_protect_a_sliver(self):
        from stages.stage1_geometry import protected_surface_ids
        records = [{"patch_id":0,"type":"circle"}, {"patch_id":1,"type":"circle"},
                   {"patch_id":2,"type":"hole"}, {"patch_id":3,"type":"circle","attached_to":1}]
        patches = [dict(r, area=area) for r,area in zip(records,[7.53,95,45,42])]
        labels, kept, _ = filter_small_surface_patches(
            np.arange(4), patches, 100, preserve_patch_ids=protected_surface_ids(records))
        np.testing.assert_array_equal(labels, [-1,1,2,3])
        self.assertEqual(len(kept),3)

    def test_small_generic_patch_is_excluded_but_special_feature_is_preserved(self):
        labels = np.array([0, 0, 1, 2, 2], dtype=np.int32)
        patches = [
            {"patch_id": 0, "area": 250.0, "face_count": 2, "classification": "planar"},
            {"patch_id": 1, "area": 12.0, "face_count": 1, "classification": "planar"},
            {"patch_id": 2, "area": 45.0, "face_count": 2, "classification": "curved"},
        ]

        filtered, retained, report = filter_small_surface_patches(
            labels, patches, 100.0, preserve_patch_ids={2}
        )

        np.testing.assert_array_equal(filtered, [0, 0, -1, 2, 2])
        self.assertEqual({item["patch_id"] for item in retained}, {0, 2})
        self.assertEqual(report["excluded_patch_count"], 1)
        self.assertEqual(report["excluded_face_count"], 1)
        self.assertEqual(report["excluded_patch_ids"], [1])
        self.assertEqual(report["preserved_small_patch_ids"], [2])
        self.assertEqual(report["excluded_patches"][0]["face_indices"], [2])

    def test_largest_patch_is_retained_when_all_patches_are_below_threshold(self):
        labels = np.array([0, 1, 1], dtype=np.int32)
        patches = [
            {"patch_id": 0, "area": 20.0, "face_count": 1, "classification": "planar"},
            {"patch_id": 1, "area": 35.0, "face_count": 2, "classification": "curved"},
        ]

        filtered, retained, report = filter_small_surface_patches(
            labels, patches, 100.0
        )

        np.testing.assert_array_equal(filtered, [-1, 1, 1])
        self.assertEqual([item["patch_id"] for item in retained], [1])
        self.assertEqual(report["fallback_kept_largest_patch_id"], 1)

    def test_excluded_triangles_are_not_reintroduced_as_catalogue_surfaces(self):
        mesh = trimesh.creation.box(extents=(10.0, 10.0, 10.0))
        labels = np.zeros(len(mesh.faces), dtype=np.int32)
        labels[0] = -1
        patches = [
            {
                "patch_id": 0,
                "classification": "invalid",
                "area": float(mesh.area_faces[1:].sum()),
                "face_count": len(mesh.faces) - 1,
            }
        ]

        catalogue = classify_painting_geometry(
            mesh.vertices, mesh.faces, labels, patches
        )

        self.assertEqual(
            [record["patch_id"] for record in catalogue["patches"]],
            [0],
        )
        colors = face_type_colors(labels, catalogue)
        np.testing.assert_array_equal(colors[0], [101, 108, 115])

    def test_original_patch_labels_can_be_reconstructed_for_saved_setting_migration(self):
        filtered = np.array([0, -1, 2, -1], dtype=np.int32)
        excluded = [
            {"patch_id": 1, "face_indices": [1]},
            {"patch_id": 3, "face_indices": [3]},
        ]

        restored = restore_pre_filter_patch_labels(filtered, excluded)

        np.testing.assert_array_equal(restored, [0, 1, 2, 3])
        self.assertIsNone(
            restore_pre_filter_patch_labels(filtered, [{"patch_id": 1, "face_indices": [1]}])
        )

    def test_catalogue_pruning_removes_only_excluded_ids_and_keeps_links_valid(self):
        catalogue = {
            "patches": [
                {"patch_id": 0, "type": "circle", "group_id": 3},
                {"patch_id": 1, "type": "hole", "attached_to": 0, "group_id": 3},
                {"patch_id": 2, "type": "side_surface", "group_id": 4},
            ],
            "neighbors": {"0": [1, 2], "1": [0], "2": [0]},
            "counts": {"circle": 1, "hole": 1, "side_surface": 1},
            "group_count": 3,
        }

        filtered = filter_painting_catalogue(catalogue, {2})

        self.assertEqual(
            [record["patch_id"] for record in filtered["patches"]],
            [0, 1],
        )
        self.assertEqual(filtered["neighbors"], {"0": [1], "1": [0]})
        self.assertEqual(filtered["patches"][1]["group_id"], 3)
        self.assertEqual(filtered["excluded_patch_ids"], [2])

    def test_stage2_marks_stage1_filtered_triangles_excluded(self):
        mesh = trimesh.creation.box(extents=(50.0, 50.0, 20.0))
        report, labels = analyze_geometry(mesh, coordinate_unit="mm")
        excluded_patch = int(np.unique(labels)[0])
        excluded_faces = labels == excluded_patch
        labels = labels.copy()
        labels[excluded_faces] = -1
        report["surface_segmentation"]["patches"] = [
            patch for patch in report["surface_segmentation"]["patches"]
            if int(patch["patch_id"]) != excluded_patch
        ]
        report["surface_segmentation"]["patch_count"] = len(
            report["surface_segmentation"]["patches"]
        )

        result = identify_paintable_surfaces(
            mesh, report, labels, coordinate_unit="mm"
        )

        np.testing.assert_array_equal(
            result["face_status_labels"][excluded_faces],
            np.full(np.count_nonzero(excluded_faces), FACE_EXCLUDED, dtype=np.uint8),
        )

    def test_invalid_labels_and_mismatched_patch_records_fail_closed(self):
        with self.assertRaises(ValueError):
            filter_small_surface_patches(
                np.array([0, -2], dtype=np.int32),
                [{"patch_id": 0, "area": 10.0}],
                100.0,
            )
        with self.assertRaises(ValueError):
            filter_small_surface_patches(
                np.array([0, 1], dtype=np.int32),
                [{"patch_id": 0, "area": 10.0}],
                100.0,
            )


if __name__ == "__main__":
    unittest.main()

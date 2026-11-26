
import cv2
import numpy as np

from .config import ROAD_CLASS_ID


class RoadDetector:

    def __init__(self):
        self.smoothed_error = 0.0
        self.alpha = 0.35

    def detect(self, segmentation_mask):

        height, width = segmentation_mask.shape
        image_center = width / 2

        # Treat road and road markings as part of the same drivable surface.
        road_mask = np.isin(
            segmentation_mask,
            [ROAD_CLASS_ID, 5]
        ).astype(np.uint8)

        # Bridge gaps caused by lane markings and imperfect segmentation.
        kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (7, 15)
        )

        road_mask = cv2.morphologyEx(
            road_mask,
            cv2.MORPH_CLOSE,
            kernel
        )

        count, labels, stats, centroids = (
            cv2.connectedComponentsWithStats(
                road_mask,
                connectivity=8
            )
        )

        if count <= 1:
            return self.failed_result(image_center, segmentation_mask)

        # Anchor the road to the bottom-centre of the image.
        anchor = labels[
            int(height * 0.90):,
            int(width * 0.30):int(width * 0.70)
        ]

        anchor_labels = anchor[anchor > 0]

        if len(anchor_labels) == 0:
            return self.failed_result(image_center, segmentation_mask)

        candidate_labels, candidate_counts = np.unique(
            anchor_labels,
            return_counts=True
        )

        selected_label = int(
            candidate_labels[np.argmax(candidate_counts)]
        )

        component = (labels == selected_label).astype(np.uint8)

        # Measure road position at three distances.
        regions = {
            "far": (0.60, 0.72),
            "middle": (0.72, 0.84),
            "near": (0.84, 0.96)
        }

        centers = {}

        for name, (start, end) in regions.items():

            rows = np.linspace(
                int(height * start),
                int(height * end),
                6,
                dtype=int
            )

            row_centers = []

            for y in rows:

                xs = np.where(component[y] > 0)[0]

                if len(xs) < 5:
                    continue

                # Use the centre of the selected road component.
                row_centers.append(
                    (int(xs[0]) + int(xs[-1])) / 2
                )

            if len(row_centers) < 3:
                continue

            centers[name] = float(np.median(row_centers))

        if "near" not in centers:
            return self.failed_result(image_center, segmentation_mask)

        if "middle" not in centers:
            centers["middle"] = centers["near"]

        # The middle region is the primary steering target.
        target_center = centers["middle"]

        # If far road is visible, anticipate its direction.
        if "far" in centers:

            far_shift = (
                centers["far"] - centers["middle"]
            ) / image_center

            target_center += far_shift * width * 0.85

        error = (
            target_center - image_center
        ) / image_center

        error = float(np.clip(error, -1.0, 1.0))

        self.smoothed_error = (
            self.alpha * error
            + (1 - self.alpha) * self.smoothed_error
        )

        return {
            "road_center": target_center,
            "image_center": image_center,
            "error": self.smoothed_error,
            "detected": True,
            "debug_mask": segmentation_mask,
            "tracked_centers": list(centers.values()),
            "tracked_rows": list(centers.keys())
        }

    def failed_result(self, image_center, segmentation_mask):

        return {
            "road_center": None,
            "image_center": image_center,
            "error": 0.0,
            "detected": False,
            "debug_mask": segmentation_mask,
            "tracked_centers": [],
            "tracked_rows": []
        }

    def reset(self):
        self.smoothed_error = 0.0

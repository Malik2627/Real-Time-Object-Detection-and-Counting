"""
counter.py
----------
Per-frame object counting module.

Provides the ObjectCounter class to count detected objects by class name
and calculate the total number of detections in a single video frame.

Note: These are per-frame detection counts, NOT unique object tracking
counts across multiple frames.
"""


class ObjectCounter:
    """Counts detected objects by class name for the current frame."""

    def __init__(self):
        """Initialize the counter state."""
        self.last_counts = {}
        self.last_total = 0

    def count_objects(self, detections):
        """Count detected objects by their class names.

        Args:
            detections: List of detection dictionaries returned by
                ObjectDetector.detect_objects(). Each dictionary is expected
                to contain a "class_name" key.

        Returns:
            dict[str, int]: A dictionary mapping class names to their counts
                for the current frame, sorted from highest count to lowest.
                Returns an empty dictionary if no objects are detected.
        """
        if not detections:
            self.last_counts = {}
            self.last_total = 0
            return {}

        counts = {}
        for det in detections:
            class_name = det.get("class_name")
            if not class_name:
                continue
            counts[class_name] = counts.get(class_name, 0) + 1

        # Sort by highest count first, then alphabetically for a steady display
        sorted_counts = dict(
            sorted(counts.items(), key=lambda item: (-item[1], item[0]))
        )

        self.last_counts = sorted_counts
        self.last_total = sum(sorted_counts.values())
        return sorted_counts

    def get_total_count(self, class_counts):
        """Calculate the total number of detected objects from a count dictionary.

        Args:
            class_counts: Dictionary mapping class names to integer counts.

        Returns:
            int: Total count of detected objects in the current frame.
        """
        if not class_counts:
            return 0
        return sum(class_counts.values())

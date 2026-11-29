"""Per-frame geometry interpolation for prerecorded/replayed demo presentation.

Like Enzo's standalone demo, this may use the next cached geometry sample to draw
the current frame. It must never be used to build classifier inputs or windows.
"""
from bisect import bisect_left
from types import SimpleNamespace

import numpy as np


class DisplayTrack:
    def __init__(self, track):
        track = track.sort_values("frame")
        if track.frame.duplicated().any():
            raise ValueError("Display track needs unique frames")
        self.frames = track.frame.astype(int).tolist()
        self.rows = {int(row.frame): row for row in track.itertuples()}

    def at(self, frame):
        if frame in self.rows:
            return self.rows[frame]
        right = bisect_left(self.frames, frame)
        if right == 0 or right == len(self.frames):
            return None
        left_frame, right_frame = self.frames[right - 1], self.frames[right]
        left, other = self.rows[left_frame], self.rows[right_frame]
        weight = (frame - left_frame) / (right_frame - left_frame)
        row = left._asdict()
        row["frame"] = int(frame)
        for name in ["x1", "y1", "x2", "y2"]:
            row[name] = float((1 - weight) * getattr(left, name) + weight * getattr(other, name))
        for name in ["kx", "ky"]:
            a, b = np.asarray(getattr(left, name)), np.asarray(getattr(other, name))
            row[name] = ((1 - weight) * a + weight * b).tolist()
        # Do not invent visible joints across an interval with missing endpoints.
        confidence = np.minimum(np.asarray(left.kc), np.asarray(other.kc))
        confidence[confidence < .3] = 0
        row["kc"] = confidence.tolist()
        # The head region also needs endpoint interpolation: recomputing it from
        # changing joint visibility can make the crop jump between samples.
        row["display_head_endpoints"] = (left, other, weight)
        return SimpleNamespace(**{k: v for k, v in row.items() if k != "Index"})

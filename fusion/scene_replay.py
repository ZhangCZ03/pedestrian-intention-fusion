"""Read spatial replay maps by exact source frame, never by last available frame."""
from pathlib import Path

import numpy as np


class SceneReplay:
    def __init__(self, frames, segmentation, inverse_depth):
        self.frames = np.asarray(frames)
        self.segmentation = np.asarray(segmentation)
        self.inverse_depth = np.asarray(inverse_depth)
        if (self.frames.ndim != 1 or not np.issubdtype(self.frames.dtype, np.integer)
                or len(self.frames) == 0 or (self.frames < 0).any()
                or (np.diff(self.frames) <= 0).any()):
            raise ValueError('Spatial map frame numbers must be unique and increasing')
        if (self.segmentation.ndim != 3 or self.segmentation.shape != self.inverse_depth.shape
                or len(self.segmentation) != len(self.frames)):
            raise ValueError('Spatial maps and frame index must align')
        if (not np.issubdtype(self.segmentation.dtype, np.integer)
                or self.segmentation.min() < 0 or self.segmentation.max() > 18
                or not np.isfinite(self.inverse_depth).all()
                or (self.inverse_depth < 0).any()):
            raise ValueError('Invalid spatial replay maps')

    @classmethod
    def load(cls, path):
        with np.load(Path(path), allow_pickle=False) as data:
            return cls(data['frames'], data['segmentation'], data['inverse_depth'])

    def at(self, frame):
        i = int(np.searchsorted(self.frames, frame))
        if i == len(self.frames) or int(self.frames[i]) != frame:
            return None
        return self.segmentation[i], self.inverse_depth[i].astype(np.float32)

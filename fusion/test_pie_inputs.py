"""Protect PIE head RGB preprocessing and explicit missing-head behavior."""
from types import SimpleNamespace
import unittest

import numpy as np

from .pie_features import head_input


class PieHeadInputTests(unittest.TestCase):
    def example(self):
        image=np.zeros((1080,1920,3),np.uint8)
        image[:]=[31,67,191]  # BGR
        row=SimpleNamespace(x1=180,y1=100,x2=380,y2=600,
                            kx=[280.,270.,290.]+[0.]*14,
                            ky=[135.,130.,130.]+[0.]*14,
                            kc=[.9]*3+[0.]*14)
        return image,row

    def test_real_face_uses_square_rgb_network_input(self):
        image,row=self.example()
        crop,pixels,source=head_input(image,row)
        self.assertEqual(source,'face_keypoints')
        self.assertEqual(crop.shape,(64,64,3))
        self.assertEqual(crop.dtype,np.uint8)
        np.testing.assert_array_equal(crop[32,32],[191,67,31])
        self.assertGreater(pixels,4)

    def test_one_visible_face_point_does_not_fabricate_head_prediction(self):
        image,row=self.example();row.kc=[.9]+[0.]*16
        crop,_,source=head_input(image,row)
        self.assertIsNone(crop)
        self.assertEqual(source,'partial_keypoints')

    def test_small_face_is_masked_even_with_keypoint_confidence(self):
        image,row=self.example()
        crop,_,_=head_input(image,row,min_pixels=10000)
        self.assertIsNone(crop)


if __name__=='__main__':unittest.main()

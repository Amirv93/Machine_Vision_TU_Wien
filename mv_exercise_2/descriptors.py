#!/usr/bin/env python
# -*- coding: utf-8 -*-

""" Descriptor function

Author: Amir Vafaie
MatrNr: 01529355
"""
from typing import List, Tuple

import numpy as np
import cv2

def compute_descriptors(img: np.ndarray,
                        keypoints: List[cv2.KeyPoint],
                        patch_size: int) -> Tuple[List[cv2.KeyPoint], np.ndarray]:
    """ Calculate a descriptor on patches of the image, centred on the locations of the KeyPoints.

    Calculate a descriptor vector for each keypoint in the list. KeyPoints that are too close to the border to include
    the whole patch are filtered out. The descriptors are returned as a k x m matrix with k being the number of filtered
    KeyPoints and m being the length of a descriptor vector (patch_size**2). The descriptor at row i of
    the descriptors array is the descriptor for the KeyPoint filtered_keypoint[i].

    :param img: Grayscale input image
    :type img: np.ndarray with shape (height, width) with dtype = np.float32 and values in the range [0., 1.]

    :param keypoints: List of keypoints at which to compute the descriptors
    :type keypoints: List[cv2.KeyPoint]

    :param patch_size: Value defining the width and height of the patch around each keypoint to calculate descriptor.
    :type patch_size: int

    :return: (filtered_keypoints, descriptors):
        filtered_keypoints: List of the filtered keypoints.
            Locations too close to the image boundary to cut out the image patch should not be contained.
        descriptors: k x m matrix containing the patch descriptors.
            Each row vector stores the descriptor vector of the respective corner.
            with k being the number of descriptors and m being the length of a descriptor (usually patch_size**2).
            The descriptor at row i belongs to the KeyPoint at filtered_keypoints[i]
    :rtype: (List[cv2.KeyPoint], np.ndarray)
    """
    ######################################################
    # h: height of image in pixels
    # w: width of image in pixels
    w,h = img.shape

    # First row of descriptors will be zero, so that the array has the right shape and other results can be appended to
    # it. This row will not be returned at the end.
    descriptors = np.zeros((1,patch_size**2), dtype=np.float32)
    filtered_keypoints = []

    for keypoint in keypoints:
        y,x = keypoint.pt
        # The boundaries of the patch are calculated. The min boundaries are the same for even and odd patch sizes.
        # for odd patch sizes the max boundaries should be increased by one.
        x_min = int(x - np.floor(patch_size / 2))
        y_min = int(y - np.floor(patch_size / 2))
        x_max = int(x + np.floor(patch_size / 2))
        y_max = int(y + np.floor(patch_size / 2))
        if patch_size % 2 != 0:
            x_max += 1
            y_max += 1
        # conditional to make sure patch does not go outside of image
        if (x_min >= 0) & (x_max <= w) & (y_min >= 0) & (y_max <= h):
            descriptor_mat = img[x_min:x_max, y_min:y_max]
            descriptors = np.append(descriptors,descriptor_mat.reshape((1,patch_size**2)),axis=0)
            filtered_keypoints.append(keypoint)

    ######################################################
    return filtered_keypoints, descriptors[1:,:]

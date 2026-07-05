#!/usr/bin/env python
# -*- coding: utf-8 -*-

""" Hysteresis thresholding

Author: Amir Vafaie
MatrNr: 01529355
"""

import cv2
import numpy as np


def hyst_thresh(edges_in: np.array, low: float, high: float) -> np.array:
    """ Apply hysteresis thresholding.

    Apply hysteresis thresholding to return the edges as a binary image. All connected pixels with value > low are
    considered a valid edge if at least one pixel has a value > high.

    :param edges_in: Edge strength of the image in range [0.,1.]
    :type edges_in: np.array with shape (height, width) with dtype = np.float32 and values in the range [0., 1.]

    :param low: Value below all edges are filtered out
    :type low: float in range [0., 1.]

    :param high: Value which a connected element has to contain to not be filtered out
    :type high: float in range [0., 1.]

    :return: Binary edge image
    :rtype: np.array with shape (height, width) with dtype = np.float32 and values either 0 or 1
    """
    ######################################################
    edges_in_normalized = edges_in / np.max(edges_in)
    bitwise_img  = np.where(edges_in_normalized > low, edges_in_normalized, 0)
    bitwise_img_uint8 = (bitwise_img*255).astype(np.uint8)
    num,connected = cv2.connectedComponents(bitwise_img_uint8, connectivity=8)
    for i in range(1,num):
        idx = np.nonzero(connected == i)
        if (edges_in_normalized[idx]>=high).any():
            bitwise_img[idx] = 1.
        else:
            bitwise_img[idx] = 0.
    ######################################################
    return bitwise_img

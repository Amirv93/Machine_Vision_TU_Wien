#!/usr/bin/env python
# -*- coding: utf-8 -*-

""" Non-Maxima Suppression

Author: Amir Vafaie
MatrNr: 01529355
"""

import cv2
import numpy as np
from numpy.ma.extras import dstack


def non_max(gradients: np.array, orientations: np.array) -> np.array:
    """ Apply Non-Maxima Suppression and return an edge image.

    Filter out all the values of the gradients array which are not local maxima.
    The orientations are used to check for larger pixel values in the direction of orientation.

    :param gradients: Edge strength of the image in range [0.,1.]
    :type gradients: np.array with shape (height, width) with dtype = np.float32 and values in the range [0., 1.]

    :param orientations: angle of gradient in range [-np.pi, np.pi]
    :type orientations: np.array with shape (height, width) with dtype = np.float32 and values in the range [-pi, pi]

    :return: Non-Maxima suppressed gradients
    :rtype: np.array with shape (height, width) with dtype = np.float32 and values in the range [0., 1.]
    """
    ######################################################
    # The orientation is divided into 8 equal sections of Pi/4 degrees. The first section is between Pi/8 and -Pi/8. Both Pixels
    # before and after are checked. This creates a symmetry and means that only 4 checks are needed.
    # gradients array is padded on all sides with a width of 1 with zeros. This is done to avoid IndexError without wrapping the
    # array. After that, the padded array is rolled, such that the index of the pixel we are interested in is the same as that of
    # the pixel to its east, northeast, north, etc. in the rolled array.
    # No especial treatment is implemented fo the pixels on the edges and corners of image. The padding means that those pixels
    # only have to satisfy the maximum gradient condition in one side to be counted as an edge.

    edges = np.zeros_like(gradients, dtype=np.float32)
    pi = np.pi

    gradients_pad = np.pad(gradients,1)
    gradients_e = np.roll(gradients_pad, shift=-1, axis=1)
    gradients_ne = np.roll(gradients_pad, (1, -1), axis=(0, 1))
    gradients_n = np.roll(gradients_pad, 1, axis=0)
    gradients_nw = np.roll(gradients_pad, (1, 1), axis=(0, 1))
    gradients_w = np.roll(gradients_pad, 1, axis=1)
    gradients_sw = np.roll(gradients_pad, (-1, 1), axis=(0, 1))
    gradients_s = np.roll(gradients_pad, shift=-1, axis=0)
    gradients_se = np.roll(gradients_pad, (-1, -1), axis=(0, 1))

    ###### East and West direction #####
    # gradients in east or west direction. argwhere is used, because the indices should be increased by 1 for the padded
    # array.
    orientations_e_w = np.argwhere((np.abs(orientations) <= pi / 8) | (orientations <= -7 * pi / 8) | (orientations >= 7 * pi / 8))
    padded_idx_e_w = tuple(orientations_e_w.T + 1)
    diff_1 = gradients_pad[padded_idx_e_w] - gradients_e[padded_idx_e_w]
    diff_2 = gradients_pad[padded_idx_e_w] - gradients_w[padded_idx_e_w]
    # We checked if our pixel is larger than both its neighbours and the corresponding indices are taken from orientations_e_w.
    # These indices match the gradients array. The gradient of those pixels is saved to edges.
    idx_keep = tuple(orientations_e_w[np.nonzero((diff_1 > 0) & (diff_2 > 0))].T)
    edges[idx_keep] = gradients[idx_keep]

    ###### Northeast and Southwest direction #####
    # gradients in northeast or southwest direction
    orientations_ne_sw = np.argwhere(
        (np.abs(orientations - pi / 4) < pi / 8) | (np.abs(orientations + 3 * pi / 4) < pi / 8))
    padded_idx_ne_sw = tuple(orientations_ne_sw.T + 1)
    diff_1 = gradients_pad[padded_idx_ne_sw] - gradients_ne[padded_idx_ne_sw]
    diff_2 = gradients_pad[padded_idx_ne_sw] - gradients_sw[padded_idx_ne_sw]

    idx_keep = tuple(orientations_ne_sw[np.nonzero((diff_1 > 0) & (diff_2 > 0))].T)
    edges[idx_keep] = gradients[idx_keep]

    ###### North and South direction #####
    # gradients in north or south direction
    orientations_n_s = np.argwhere(
        (np.abs(orientations - pi / 2) <= pi / 8) | (np.abs(orientations + pi / 2) <= pi / 8))
    padded_idx_n_s = tuple(orientations_n_s.T + 1)
    diff_1 = gradients_pad[padded_idx_n_s] - gradients_n[padded_idx_n_s]
    diff_2 = gradients_pad[padded_idx_n_s] - gradients_s[padded_idx_n_s]

    idx_keep = tuple(orientations_n_s[np.nonzero((diff_1 > 0) & (diff_2 > 0))].T)
    edges[idx_keep] = gradients[idx_keep]

    ###### Northwest and Southeast direction #####
    # gradients in northwest or southeast direction
    orientations_nw_se = np.argwhere(
        (np.abs(orientations - 3 * pi / 4) < pi / 8) | (np.abs(orientations + pi / 4) < pi / 8))
    padded_idx_nw_se = tuple(orientations_nw_se.T + 1)
    diff_1 = gradients_pad[padded_idx_nw_se] - gradients_nw[padded_idx_nw_se]
    diff_2 = gradients_pad[padded_idx_nw_se] - gradients_se[padded_idx_nw_se]

    idx_keep = tuple(orientations_nw_se[np.nonzero((diff_1 > 0) & (diff_2 > 0))].T)
    edges[idx_keep] = gradients[idx_keep]

    ######################################################
    # Gradients was already normalized, so there is no need to normalize edges.
    return edges

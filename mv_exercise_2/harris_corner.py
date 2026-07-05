#!/usr/bin/env python
# -*- coding: utf-8 -*-

""" Corner detection with the Harris corner detector

Author: Amir Vafaie
MatrNr: 01529355
"""
from http.client import responses

import numpy as np
import cv2

from typing import List

from helper_functions import non_max


def harris_corner(img: np.ndarray,
                  sigma1: float,
                  sigma2: float,
                  k: float,
                  threshold: float) -> List[cv2.KeyPoint]:
    """ Detect corners using the Harris corner detector

    In this function, corners in a grayscale image are detected using the Harris corner detector.
    They are returned in a list of OpenCV KeyPoints (https://docs.opencv.org/4.x/d2/d29/classcv_1_1KeyPoint.html).
    Each KeyPoint includes the attributes, pt (position), size, angle, response. The attributes size and angle are not
    relevant for the Harris corner detector and can be set to an arbitrary value. The response is the result of the
    Harris corner formula.

    :param img: Grayscale input image
    :type img: np.ndarray with shape (height, width) with dtype = np.float32 and values in the range [0., 1.]

    :param sigma1: Sigma for the first Gaussian filtering
    :type sigma1: float

    :param sigma2: Sigma for the second Gaussian filtering
    :type sigma2: float

    :param k: Coefficient for harris formula
    :type k: float

    :param threshold: Minimum value of the Harris response (R) for a corner to be detected.
    :type threshold: float

    :return: keypoints:
        corners: List of cv2.KeyPoints containing all detected corners after thresholding and non-maxima suppression.
            Each keypoint has the attribute pt[x, y], size, angle, response.
                pt: The x, y position of the detected corner in the OpenCV coordinate convention.
                size: The size of the relevant region around the keypoint. Not relevant for Harris and is set to 1.
                angle: The direction of the gradient in degree. Relative to image coordinate system (clockwise).
                response: Result of the Harris corner formula R = det(M) - k*trace(M)**2
    :rtype: List[cv2.KeyPoint]

    """
    
    ######################################################
    kernel_width_1 = int(2 * np.ceil(3 * sigma1) + 1)
    kernel_1 = cv2.getGaussianKernel(kernel_width_1, sigma1)
    gauss_1 = np.outer(kernel_1, kernel_1.T)
    d_gauss_1 = np.gradient(gauss_1)

    kernel_width_2 = int(2 * np.ceil(3 * sigma2) + 1)
    kernel_2 = cv2.getGaussianKernel(kernel_width_2, sigma2)
    gauss_2 = np.outer(kernel_2, kernel_2.T)

    Ix = cv2.filter2D(src=img, ddepth=-1, kernel=d_gauss_1[0])
    Iy = cv2.filter2D(src=img, ddepth=-1, kernel=d_gauss_1[1])

    Ixx = cv2.filter2D(src=Ix**2, ddepth=-1, kernel=gauss_2)
    Iyy = cv2.filter2D(src=Iy**2, ddepth=-1, kernel=gauss_2)
    Ixy = cv2.filter2D(src=Ix*Iy, ddepth=-1, kernel=gauss_2)

    detM = Ixx*Iyy - Ixy**2
    traceM = Ixx + Iyy

    R = detM - k * (traceM**2)
    # normalizing R
    R = R/np.max(R)

    idx_non_max = non_max(R)
    R[~idx_non_max] = 0
    idx_y,idx_x = np.nonzero(R > threshold)

    keypoints = []
    for y,x in zip(idx_y, idx_x):
        keypoints.append(cv2.KeyPoint(x=float(x), y=float(y), size=1, angle= np.arctan2(y,x), response=R[y, x]))

    ######################################################
    return keypoints

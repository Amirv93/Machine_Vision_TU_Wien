#!/usr/bin/env python3
# -*- coding: utf-8 -*-

""" Find the projective transformation matrix (homography) between from a source image to a target image.

Author: Amir Vafaie
MatrNr: 01529355
"""

import numpy as np
from helper_functions import *


def find_homography_ransac(source_points: np.ndarray,
                           target_points: np.ndarray,
                           confidence: float,
                           inlier_threshold: float) -> Tuple[np.ndarray, np.ndarray, int]:
    """Return estimated transforamtion matrix of source_points in the target image given matching points

    Return the projective transformation matrix for homogeneous coordinates. It uses the RANSAC algorithm with the
    Least-Squares algorithm to minimize the back-projection error and be robust against outliers.
    Requires at least 4 matching points.

    :param source_points: Array of points. Each row holds one point from the source (object) image [x, y]
    :type source_points: np.ndarray with shape (n, 2)

    :param target_points: Array of points. Each row holds one point from the target (scene) image [x, y].
    :type target_points: np.ndarray with shape (n, 2)

    :param confidence: Solution Confidence (in percent): Likelihood of all sampled points being inliers.
    :type confidence: float

    :param inlier_threshold: Max. Euclidean distance of a point from the transformed point to be considered an inlier
    :type inlier_threshold: float

    :return: (homography, inliers, num_iterations)
        homography: The projective transformation matrix for homogeneous coordinates with shape (3, 3)
        inliers: Is True if the point at the index is an inlier. Boolean array with shape (n,)
        num_iterations: The number of iterations that were needed for the sample consensus
    :rtype: Tuple[np.ndarray, np.ndarray, int]
    """
    ######################################################
    # size of samples
    m = 4
    n = source_points.shape[0]
    num_iterations = 0
    epsilon = m/n
    while (1-epsilon**m)**num_iterations >= (1 - confidence):
        # Sample 4 random indices from 0 to n and splitting target_points and source_points accordingly
        idx = np.random.choice(n, size=m, replace=False)
        # estimate model
        best_suggested_homography = find_homography_leastsquares(source_points[idx],target_points[idx])
        # finding predicted targets. A row of ones is appended to source_points. It needs to be transposed
        # to use the equation from the exercise introduction pdf.
        source_points_appended = np.append(source_points, np.ones((n, 1)), axis=1)
        target_points_pred = best_suggested_homography @ source_points_appended.T
        # dividing by weighting factor, which is the third row of the array.
        target_points_pred = target_points_pred[0:2,:]/target_points_pred[2,:]
        # calculating error euclidian norm
        error = target_points.T - target_points_pred
        error_norm = np.linalg.norm(error,ord=2,axis=0)
        inliers_num = sum(error_norm < inlier_threshold)
        if num_iterations == 0:
            best_inliers = error_norm < inlier_threshold
        elif inliers_num > sum(best_inliers):
            best_inliers = error_norm < inlier_threshold
            epsilon = sum(best_inliers) / n
        else:
            pass
        num_iterations += 1

    best_suggested_homography = find_homography_leastsquares(source_points[idx], target_points[idx])

    ######################################################
    return best_suggested_homography, best_inliers, num_iterations


def find_homography_leastsquares(source_points: np.ndarray, target_points: np.ndarray) -> np.ndarray:
    """Return projective transformation matrix of source_points in the target image given matching points

    Return the projective transformation matrix for homogeneous coordinates. It uses the Least-Squares algorithm to
    minimize the back-projection error with all points provided. Requires at least 4 matching points.

    :param source_points: Array of points. Each row holds one point from the source image (object image) as [x, y]
    :type source_points: np.ndarray with shape (n, 2)

    :param target_points: Array of points. Each row holds one point from the target image (scene image) as [x, y].
    :type target_points: np.ndarray with shape (n, 2)

    :return: The projective transformation matrix for homogeneous coordinates with shape (3, 3)
    :rtype: np.ndarray with shape (3, 3)
    """
    ######################################################
    n = source_points.shape[0]
    A = np.zeros((2*n,2*n))
    b = np.zeros((2*n,1))
    for i in range(n):
        A[2*i, 0:3] = np.array([source_points[i, 0], source_points[i, 1], 1])
        A[2*i + 1, 3:6] = np.array([source_points[i, 0], source_points[i, 1], 1])
        A[2*i:2*(i+1), 6:] = np.array([[-target_points[i,0]*source_points[i,0], -target_points[i,0]*source_points[i,1]],
                              [-target_points[i,1]*source_points[i,0], -target_points[i,1]*source_points[i,1]]])
        b[2*i:2*(i+1),:] = np.array([[target_points[i,0]],
                                     [target_points[i,1]]])

    homography = np.linalg.lstsq(A, b, rcond=None)[0]
    homography = np.append(homography,np.ones((1,1)),axis=0)
    homography = homography.reshape((3,3))

    ######################################################
    return homography

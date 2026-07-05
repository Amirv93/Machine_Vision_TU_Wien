#!/usr/bin/env python3
# -*- coding: utf-8 -*-

""" Fit Plane in pointcloud

Author: FILL IN
MatrNr: FILL IN
"""

from typing import Tuple

import copy

import numpy as np
import open3d as o3d


def fit_plane(pcd: o3d.geometry.PointCloud,
              confidence: float,
              inlier_threshold: float) -> Tuple[np.ndarray, np.ndarray]:
    """ Find dominant plane in pointcloud with sample consensus.

    Detect a plane in the input pointcloud using sample consensus. The number of iterations is chosen adaptively.
    The concrete error function is given as a parameter.

    :param pcd: The (down-sampled) pointcloud in which to detect the dominant plane
    :type pcd: o3d.geometry.PointCloud (http://www.open3d.org/docs/release/python_api/open3d.geometry.PointCloud.html)

    :param confidence: Solution Confidence (in percent): Likelihood of all sampled points being inliers.
    :type confidence: float

    :param inlier_threshold: Max. distance of a point from the plane to be considered an inlier (in meters)
    :type inlier_threshold: float

    :return: (best_plane, best_inliers)
        best_plane: Array with the coefficients of the plane equation ax+by+cz+d=0 (shape = (4,))
        best_inliers: Boolean array with the same length as pcd.points. Is True if the point at the index is an inlier
    :rtype: tuple (np.ndarray[a,b,c,d], np.ndarray)
    """
    ######################################################
    points = np.asarray(pcd.points)
    n_points = points.shape[0]
    m = 3
    # first estimate of epsilon
    epsilon = m / n_points
    num_iterations = 0
    while (1 - epsilon ** m) ** num_iterations >= (1 - confidence):
        # Sample m random indices from 0 to n
        idx = np.random.choice(n_points, size=m, replace=False)
        # a, b and c in plane equation
        best_plane = np.linalg.lstsq(points[idx], np.ones((m, 1)), rcond=None)[0]
        # rotating the vector if z-component is negative. d in plane equation should
        # become +1 as well. If not, d remains -1 as defined in pdf.
        if best_plane[2] < 0:
            best_plane *= -1
            d = 1.
        else:
            d = -1.
        # calculating predictions for all points. pred will be zero for a point on the plane
        pred = points @ best_plane + d
        # calculating absolute value of error
        error = np.abs(pred)
        inliers_num = sum(error < inlier_threshold)
        if num_iterations == 0:
            best_inliers = error < inlier_threshold
        elif inliers_num > sum(best_inliers):
            # saving the new best_inliers and updating epsilon
            best_inliers = error < inlier_threshold
            epsilon = sum(best_inliers) / n_points
        else:
            pass
        num_iterations += 1

    # calculating best plane again and appending d and using ravel to bring best_plane in the desired size
    best_plane = np.linalg.lstsq(points[best_inliers.ravel()], np.ones((sum(best_inliers)[0],1)), rcond=None)[0]
    best_plane = np.append(best_plane, d * np.ones((1,1)), axis=0).ravel()


    return best_plane, best_inliers

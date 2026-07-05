#!/usr/bin/env python3
# -*- coding: utf-8 -*-

""" Find clusters of pointcloud

Author: FILL IN
MatrNr: FILL IN
"""

from typing import Tuple

import numpy as np
import open3d as o3d
from scipy.spatial import distance
from scipy.stats import anderson
import matplotlib.pyplot as plt
from webencodings import labels

from helper_functions import plot_clustering_results, silhouette_score

def kmeans(points: np.ndarray,
           n_clusters: int,
           n_iterations: int,
           max_singlerun_iterations: int,
           centers_in: np.ndarray = None) -> Tuple[np.ndarray, np.ndarray]:
    """ Find clusters in the provided data coming from a pointcloud using the k-means algorithm.

    :param points: The (down-sampled) points of the pointcloud to be clustered.
    :type points: np.ndarray with shape=(n_points, 3)

    :param n_clusters: The number of clusters to form as well as the number of centroids to generate.
    :type n_clusters: int

    :param n_iterations: Number of time the k-means algorithm will be run with different centroid seeds.
        The final results will be the best output of n_iterations consecutive runs in terms of inertia.
    :type n_iterations: int

    :param max_singlerun_iterations: Maximum number of iterations of the k-means algorithm for a single run.
    :type max_singlerun_iterations: int

    :param centers_in: Start centers of the k-means algorithm.  If centers_in = None, the centers are randomly sampled
        from input data for each iteration.
    :type centers_in: np.ndarray with shape = (n_clusters, 3) or None

    :return: (best_centers, best_labels)
        best_centers: Array with the centers of the calculated clusters (shape = (n_clusters, 3) and dtype=np.float32)
        best_labels: Array with a different label for each cluster for each point (shape = (n_points),) and dtype=int)
            The label i corresponds with the center in best_centers[i] and therefore are in the range [0, n_clusters-1]
    :rtype: Tuple[np.ndarray, np.ndarray]
    """
    ######################################################
    n_points = points.shape[0]
    min_inertia = np.inf

    for itr in range(n_iterations):
        # choosing random centroids if none is provided
        if centers_in is None:
            idx_centers = np.random.choice(n_points, size=n_clusters, replace=False)
            centers_tmp = points[idx_centers]
        else:
            centers_tmp = centers_in.copy()

        for signlerun_itr in range(max_singlerun_iterations):
            # calculating distances of centroids from all points
            distances = distance.cdist(centers_tmp, points, metric='euclidean')
            # assigning labels based on the smallest distance for each point
            labels_tmp = np.argmin(distances, axis=0)

            inertia = 0
            for cluster in range(n_clusters):
                # finding the index of points belonging to each cluster
                members_idx = np.nonzero(labels_tmp == cluster)
                # updating the centroid
                # The if condition is added to handle a RuntimeWarning regarding mean of empty arrays.
                if points[members_idx].shape[0] == 0:
                    centers_tmp[cluster] = centers_tmp[cluster]
                else:
                    centers_tmp[cluster] = np.mean(points[members_idx], axis=0)
                # updating inertia with new centroid
                inertia += np.sum(distance.cdist(centers_tmp[cluster].reshape(1,3), points[members_idx], metric='euclidean'))
            # storing data for min_inertia
            if inertia < min_inertia:
                min_inertia = inertia
                centers = centers_tmp.copy()
                labels = labels_tmp.copy()
            else:
                pass

    return centers, labels


def iterative_kmeans(points: np.ndarray,
                     max_n_clusters: int,
                     n_iterations: int,
                     max_singlerun_iterations: int) -> Tuple[np.ndarray, np.ndarray]:
    """ Applies the k-means algorithm multiple times and returns the best result in terms of silhouette score.

    This algorithm runs the k-means algorithm for all number of clusters until max_n_clusters. The silhouette score is
    calculated for each solution. The clusters with the highest silhouette score are returned.

    :param points: The (down-sampled) points of the pointcloud that should be clustered
    :type points: np.ndarray with shape=(n_points, 3)

    :param max_n_clusters: The maximum number of clusters that is tested.
    :type max_n_clusters: int

    :param n_iterations: Number of time each k-means algorithm will be run with different centroid seeds.
        The final results will be the best output of n_iterations consecutive runs in terms of inertia.
    :type n_iterations: int

    :param max_singlerun_iterations: Maximum number of iterations of each k-means algorithm for a single run.
    :type max_singlerun_iterations: int

    :return: (best_centers, best_labels)
        best_centers: Array with the centers of the calculated clusters (shape = (n_clusters, 3) and dtype=np.float32)
        best_labels: Array with a different label for each cluster for each point (shape = (n_points),) and dtype=int)
            The label i corresponds with the center in best_centers[i] and therefore are in the range [0, n_clusters-1]
    :rtype: Tuple[np.ndarray, np.ndarray]
    """
    ######################################################
    score = 0
    # the minimum number of clusters is assumed to be 1 and max_n_clusters should be investigated as well.
    for n_cluster in range(1, max_n_clusters+1):
        centers_tmp, labels_tmp = kmeans(points, n_cluster, n_iterations, max_singlerun_iterations, centers_in=None)
        score_tmp = silhouette_score(points, centers_tmp, labels_tmp)
        if score_tmp > score:
            score = score_tmp
            centers = centers_tmp.copy()
            labels = labels_tmp.copy()
        else:
            pass

    return centers, labels


def gmeans(points: np.ndarray,
           tolerance: float,
           max_singlerun_iterations: int) -> Tuple[np.ndarray, np.ndarray]:
    """ Find clusters in the provided data coming from a pointcloud using the g-means algorithm.

    The algorithm was proposed by Hamerly, Greg, and Charles Elkan. "Learning the k in k-means." Advances in neural
    information processing systems 16 (2003).

    :param points: The (down-sampled) points of the pointcloud to be clustered
    :type points: np.ndarray with shape=(n_points, 3)

    :param max_singlerun_iterations: Maximum number of iterations of the k-means algorithm for a single run.
    :type max_singlerun_iterations: int

    :return: (best_centers, best_labels)
        best_centers: Array with the centers of the calculated clusters (shape = (n_clusters, 3) and dtype=np.float32)
        best_labels: Array with a different label for each cluster for each point (shape = (n_points,) and dtype=int)
            The label i corresponds with the center in best_centers[i] and therefore are in the range [0, n_clusters-1]
    :rtype: Tuple[np.ndarray, np.ndarray]
    """
    ######################################################
    # python list to store centers as numpy arrays. It functions as a FIFO object.
    array_centers = []
    # python list to store index of members for each center. array_labels[i] holds the index of points in the cluster
    # with center array_centers[i]. Also a FIFO object.
    array_labels = []
    # n_centers is defined to ensure entering the while loop below.
    n_centers = len(array_centers)
    # Step 1: The mean of all points is appended to array_centers as the initial center point.
    array_centers.append(np.mean(points, axis=0).reshape(1, 3))
    # Since all points belong to this cluster, an array of integers from 0 to n_points-1 is appended to array_labels.
    array_labels.append(np.arange(0, points.shape[0]))

    while n_centers != len(array_centers):
        # n_centers is set equal to length of array_centers. If all clusters are gaussian, no new center will be added
        # to array_centers and we will exit the while loop.
        n_centers = len(array_centers)

        # Step 2:
        # first center and the corresponding indices are poped.
        c_parent = array_centers.pop(0)
        # if the cluster is gaussian, this array will be directly appended to array_labels. If not, it will be divided
        # according to l_children and each part is appended.
        members_idx = array_labels.pop(0)
        members = points[members_idx]
        # k is the number of clusters.
        k = 1
        # Since center_in is provided, n_iteration is set to 1. Since k=1, all entries in l_parent are 0.
        c_parent, l_parent = kmeans(members, k, 1, max_singlerun_iterations, c_parent)

        # Step 3:
        members_cov = np.cov(members.T)
        eigvals, eigvecs = np.linalg.eig(members_cov)
        max_idx = np.argmax(eigvals)
        child_1 = c_parent + eigvecs[:, max_idx] * np.sqrt(eigvals[max_idx] / np.pi)
        child_2 = c_parent - eigvecs[:, max_idx] * np.sqrt(eigvals[max_idx] / np.pi)
        c_children = np.vstack((child_1, child_2))

        # Step 4: k is the number of clusters.
        k = 2
        # k=2, so entries in l_children are either 0 or 1. l_children has the same size as members_idx.
        c_children, l_children = kmeans(members, k, 1, max_singlerun_iterations, c_children)

        # Step 5:
        v = child_1 - child_2
        x_projected = (members @ v.T) / np.linalg.norm(v, ord=2) ** 2

        # Step 6:
        estimation, critical, _ = anderson(x_projected.ravel())
        if estimation <= critical[-1] * tolerance:
            is_gaussian = True
        else:
            is_gaussian = False

        # Step 7:
        if is_gaussian:
            # c_parent and corresponding index are appended to the end of the python list.
            array_centers.append(c_parent.reshape(1, 3))
            # since array_labels holds the index of points from the pointcloud, members_idx is the right value.
            array_labels.append(members_idx)
        else:
            # first the data for child_1 is appended and the data for child_2.
            array_centers.append(c_children[0].reshape(1, 3))
            # finding the index of those members that now belong to child 1.
            idx_child1 = np.nonzero(l_children == 0)
            array_labels.append(members_idx[idx_child1])

            array_centers.append(c_children[1].reshape(1, 3))
            idx_child2 = np.nonzero(l_children == 1)
            array_labels.append(members_idx[idx_child2])

    # Entries of array_centers are stacked on top of each other to get the right shape.
    centers = np.vstack(array_centers)
    # labels is constructed form array_labels.
    labels = np.zeros((points.shape[0],), dtype=np.int32)
    # label for each cluster
    cluster_label = 0
    for array in array_labels:
        labels[array] = cluster_label
        cluster_label += 1

    return centers, labels


def dbscan(points: np.ndarray,
           eps: float = 0.05,
           min_samples: int = 10) -> np.ndarray:
    """ Find clusters in the provided data coming from a pointcloud using the DBSCAN algorithm.

    The algorithm was proposed in Ester, Martin, et al. "A density-based algorithm for discovering clusters in large
    spatial databases with noise." kdd. Vol. 96. No. 34. 1996.

    :param points: The (down-sampled) points of the pointcloud to be clustered
    :type points: np.ndarray with shape=(n_points, 3)

    :param eps: The maximum distance between two samples for one to be considered as in the neighborhood of the other.
    :type eps: float

    :param min_samples: The number of samples (or total weight) in a neighborhood for a point to be considered as a core
        point. This includes the point itself.
    :type min_samples: float

    :return: Labels array with a different label for each cluster for each point (shape = (n_points,) and dtype=int)
            The label -1 is assigned to points that are considered to be noise.
    :rtype: np.ndarray
    """
    ######################################################
    '''
     The code for dbscan was created using chatgpt and the following prompt:
     
     You are getting a set of points in 3d space as numpy array.
     Using numpy library and cdist method of scipy for distance, write a code for dbscan algorithm.
     
     The link to chat is provided below:
     https://chatgpt.com/s/t_6944805011008191bdc38905b60774cf
     '''
    ######################################################
    n_points = points.shape[0]
    labels = np.full(n_points, -1, dtype=int)  # -1 = noise initially
    cluster_id = 0

    # Precompute all pairwise distances (n x n)
    D = distance.cdist(points, points, metric='euclidean')

    visited = np.zeros(n_points, dtype=bool)

    for i in range(n_points):
        if visited[i]:
            continue
        visited[i] = True

        neighbors = np.where(D[i] <= eps)[0]

        # Not enough neighbors → noise
        if len(neighbors) < min_samples:
            labels[i] = -1
            continue

        # Create a new cluster
        labels[i] = cluster_id
        seeds = list(neighbors)

        # Grow the cluster
        j = 0
        while j < len(seeds):
            p = seeds[j]
            if not visited[p]:
                visited[p] = True
                p_neighbors = np.where(D[p] <= eps)[0]
                if len(p_neighbors) >= min_samples:
                    # Add density-reachable points
                    seeds.extend([n for n in p_neighbors if n not in seeds])
            # Assign cluster if not assigned
            if labels[p] == -1:
                labels[p] = cluster_id
            j += 1

        cluster_id += 1

    return labels

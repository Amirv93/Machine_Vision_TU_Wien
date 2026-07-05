#!/usr/bin/env python
# -*- coding: utf-8 -*-

""" Edge detection with the Sobel filter

Author: Amir Vafaie
MatrNr: 01529355
"""

import cv2
import numpy as np


def sobel(img: np.array) -> (np.array, np.array):
    """ Apply the Sobel filter to the input image and return the gradient and the orientation.

    :param img: Grayscale input image
    :type img: np.array with shape (height, width) with dtype = np.float32 and values in the range [0., 1.]
    :return: (gradient, orientation): gradient: the normalized edge strength of the image in range [0.,1.],
                                      orientation: angle of gradient in range [-np.pi, np.pi]
    :rtype: (np.array, np.array)
    """
    ######################################################
    sobel_kernel = np.array([
      [1.,2.,1.],
      [0.,0.,0.],
      [-1.,-2.,-1.]
      ],np.float32)

    Gx = cv2.filter2D(src=img,ddepth=-1,kernel=sobel_kernel.T)
    Gy = cv2.filter2D(src=img,ddepth=-1,kernel=sobel_kernel)

    gradient = np.sqrt(Gx**2 + Gy**2)
    orientation = np.arctan2(Gy,Gx)
    ######################################################
    return gradient/np.max(gradient), orientation

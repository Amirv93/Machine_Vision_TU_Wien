#!/usr/bin/env python
# -*- coding: utf-8 -*-

""" Blur the input image with Gaussian filter kernel

Author: Amir Vafaie
MatrNr: 01529355
"""

import cv2
import numpy as np

def blur_gauss(img: np.array, sigma: float) -> np.array:
    """ Blur the input image with a Gaussian filter with standard deviation of sigma.

    :param img: Grayscale input image
    :type img: np.array with shape (height, width) with dtype = np.float32 and values in the range [0., 1.]

    :param sigma: The standard deviation of the Gaussian kernel
    :type sigma: float

    :return: Blurred image
    :rtype: np.array with shape (height, width) with dtype = np.float32 and values in the range [0.,1.]
    """
    ######################################################
    kernel_width = int(2 * np.ceil(3*sigma) + 1)

    # Gaussian kernel created based on code from https://www.kaggle.com/code/dasmehdixtr/gaussian-filter-implementation-from-scratch
    ax = np.linspace(-(kernel_width - 1) / 2., (kernel_width - 1) / 2., kernel_width)
    xx,yy = np.meshgrid(ax,ax)
    kernel_blur = np.exp(-0.5 * (np.square(xx) + np.square(yy)) / np.square(sigma))/(2*np.pi*(sigma**2))

    img_blur = cv2.filter2D(src=img,ddepth=-1,kernel=kernel_blur)
    ######################################################
    return img_blur/np.max(img_blur)

"""
This file contains three useful contour functions that were used in this project.
"""

import numpy as np

def Quadratic(X):
    x1 = X[0]
    x2 = X[1]

    t1 = np.square(x1)
    t2 = 100*np.square(x2)

    return t1 + t2

def Parabola(X):
    x1 = X[0]
    x2 = X[1]

    t1 = np.square(x1)
    t2 = np.square(x2)

    return t1 + t2

def Himmelblau(X):
    x1 = X[0]
    x2 = X[1]

    t1 = np.square(np.square(x1) + x2 - 11)
    t2 = np.square(x1 + np.square(x2) - 7)
    return t1 + t2
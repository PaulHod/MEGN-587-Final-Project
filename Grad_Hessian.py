"""
This file contains functions that calculate the gradient and Hessian of a function, given
the function itself, a current x value, and an array that makes up the space
"""

import numpy as np

def gradient(f, x, space):
    # Dimensionality of x
    variables = range(np.size(x))

    # Measure dx
    dx = np.array([space[i,1]-space[i,0]
                   for i in variables])

    # Calculate gradient
    grad = np.zeros(np.size(x))

    for i in variables:
        xplus = x.copy()
        xminus = x.copy()

        xplus[i] += dx[i]
        xminus[i] -= dx[i]

        grad[i] = (f(xplus) - f(xminus))/(2*dx[i])

    return grad

def Hessian(f, x, space):
    # Dimensionality of x
    variables = range(np.size(x))

    # Measure dx
    dx = np.array([space[i,1]-space[i,0]
                   for i in variables])

    # Calculate Hessian
    H = np.zeros((np.size(x),np.size(x)))

    for i in variables:

        xplus = x.copy()
        xminus = x.copy()

        xplus[i] += dx[i]
        xminus[i] -= dx[i]

        # Diagonals
        H[i,i] = (f(xplus) - 2*f(x) + f(xminus))/(dx[i]**2)

        # Off diagonals
        for j in variables[i+1:]:

            # Calculate offsets in ij
            xpp = xplus.copy()
            xpm = xplus.copy()
            xmp = xminus.copy()
            xmm = xminus.copy()

            xpp[j] += dx[j]
            xpm[j] -= dx[j]
            xmp[j] += dx[j]
            xmm[j] -= dx[j]

            H[i,j] = (f(xpp) - f(xpm) - f(xmp) + f(xmm))\
                    /(4*dx[i]*dx[j])
            H[j,i] = H[i,j]

    return H


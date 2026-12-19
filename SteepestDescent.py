"""
This file contains the gradient_descent function that performs steepest descent
given an alpha value, function, initial state, axes for each variable, and minimum gradient
that controls termination
The function then returns the path the method took in terms of the objective function and variables
"""

import numpy as np
import matplotlib.pyplot as plt
from Grad_Hessian import gradient

def gradient_descent(alpha, f, x0, axes, min_grad):
    x_path = [x0]
    f_path = [f(x0)]

    x = x0
    grad = min_grad+1
    while np.linalg.norm(grad) > min_grad:

        grad = gradient(f, x, axes)
        x = x - alpha*grad

        x_path.append(x)
        f_path.append(f(x))

    return np.array(f_path), np.array(x_path)

def gradient_ascent(alpha, f, x0, axes, min_grad):
    x_path = [x0]
    f_path = [f(x0)]

    x = x0
    grad = min_grad+1
    while np.linalg.norm(grad) > min_grad:

        grad = gradient(f, x, axes)
        x = x + alpha*grad

        x_path.append(x)
        f_path.append(f(x))

    return np.array(f_path), np.array(x_path)

# def f(x):
#     return np.square(x[0])+np.square(x[1])

# x0 = np.array([5,5])
# bounds = np.array([[-10,10],[-10,10]])
# steps = 1000

# x1 = np.linspace(bounds[0,0],bounds[0,1],steps)
# x2 = np.linspace(bounds[1,0],bounds[1,1],steps)
# axes = np.array([x1, x2])
# X1, X2 = np.meshgrid(x1, x2)
# F = f((X1, X2))

# f_path, path = gradient_descent(0.01, f, x0, axes, 0.000001)

# path = np.array(path)

# fig = plt.figure()
# ax = fig.add_subplot(111, projection='3d')
# ax.set_xlabel("x1")
# ax.set_ylabel("x2")
# ax.set_zlabel("f")
# ax.plot_surface(X1, X2, F, alpha=0.35)
# ax.scatter(path[:,0], path[:,1], f_path, linewidth=2, color = 'red')
# plt.show()
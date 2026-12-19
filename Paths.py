"""
This file was used to graph the paths taken by different iterative methods over different
objective functions f
"""

import numpy as np
import matplotlib.pyplot as plt
from Contours import *
from NewtonsMethod import Newtons_Method
from SteepestDescent import gradient_descent

f = Quadratic

thetas = np.array([0, np.pi/3, 2*np.pi/3, np.pi, 4*np.pi/3, 5*np.pi/3])
skew = np.deg2rad(10)
r = 7

x0 = np.array([[6,4],
               [8,-3]], dtype=float)

x1_bounds = [-1, 9]
x2_bounds = [-5, 5]

x1 = np.linspace(*x1_bounds, 500)
x2 = np.linspace(*x2_bounds, 500)
axes = np.array([x1, x2])

X1, X2 = np.meshgrid(x1, x2)
F = f([X1, X2])

# Figure formatting
plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 11,
    'mathtext.fontset': 'stix',
    'axes.labelsize': 13,
    'axes.titlesize': 13,
    'legend.fontsize': 10
})

fig, ax = plt.subplots(figsize=(5, 5),
                       layout='constrained')

# Objective function contours
topograph = ax.contour(
    X1, X2, F,
    levels=15,
    colors='gray',
    linewidths=0.8,
    alpha=0.65
)

ax.clabel(topograph, inline=True, fontsize=8, fmt='%g')

for i, x in enumerate(x0):

    f_Newton, Newton_path = Newtons_Method(0.25, f, x, axes, 0.0001)
    f_Grad, Grad_path = gradient_descent(0.0075, f, x, axes, 0.0001)

    # Gradient descent path
    ax.plot(
        Grad_path[:, 0], Grad_path[:, 1],
        color='#C44E52',
        linestyle='--',
        linewidth=1.5,
        marker='o',
        markersize=3,
        label='Gradient Descent' if i == 0 else None,
        zorder=3
    )

    # Newton's method path
    ax.plot(
        Newton_path[:, 0], Newton_path[:, 1],
        color='#4C72B0',
        linestyle='--',
        linewidth=1.5,
        marker='s',
        markersize=3,
        label="Newton's Method" if i == 0 else None,
        zorder=4
    )


# Starting positions
ax.scatter(
    x0[:, 0], x0[:, 1],
    color='black',
    s=15,
    zorder=5,
    label='Starting Position'
)

# Axis formatting
ax.set_xlabel(r'$x_1$')
ax.set_ylabel(r'$x_2$')
ax.set_title(
    r'$f(x)=x_1^2+100\cdot x_2^2$',
    fontsize=11
)

ax.set_xlim(x1_bounds)
ax.set_ylim(x2_bounds)
ax.set_aspect('equal')

ax.axhline(0, color='black', linewidth=0.5, alpha=0.25)
ax.axvline(0, color='black', linewidth=0.5, alpha=0.25)


minima = np.array([
    [ 3.000000,  2.000000],
    [-2.805118,  3.131312],
    [-3.779310, -3.283186],
    [ 3.584428, -1.848126]
])

maxima = np.array([
    [-0.270845, -0.923039]
])

saddles = np.array([
    [-0.127961, -1.953715],
    [-3.073026, -0.081353],
    [ 0.086678,  2.884255],
    [ 3.385154,  0.073852]
])

ax.scatter(
    0, 0,
    edgecolor='black',
    color = "g",
    marker='*',
    s=200,
    zorder=5,
    label = "Local Minima"
    )

ax.tick_params(direction='in')

# Legend
ax.legend(
    loc='upper center',
    bbox_to_anchor=(0.5, -0.13),
    frameon=False,
    ncol=2
)

plt.savefig('Quadratic_Vectors.pdf', bbox_inches='tight')
plt.show()
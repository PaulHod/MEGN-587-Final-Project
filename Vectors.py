"""
This file was used to graph different iteration vectors given starting conditions within
an objective function f
"""

import numpy as np
import matplotlib.pyplot as plt
from Contours import *
from Grad_Hessian import *

f = Parabola

thetas = np.array([0, np.pi/3, 2*np.pi/3, np.pi, 4*np.pi/3, 5*np.pi/3])
skew = 0
r = 2

x0 = np.array([[r*np.sin(thetas[0]+skew), r*np.cos(thetas[0]+skew)],
               [r*np.sin(thetas[1]+skew), r*np.cos(thetas[1]+skew)],
               [r*np.sin(thetas[2]+skew), r*np.cos(thetas[2]+skew)],
               [r*np.sin(thetas[3]+skew), r*np.cos(thetas[3]+skew)],
               [r*np.sin(thetas[4]+skew), r*np.cos(thetas[4]+skew)],
               [r*np.sin(thetas[5]+skew), r*np.cos(thetas[5]+skew)],], dtype=float)

x1_bounds = [-3, 3]
x2_bounds = [-3, 3]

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

# Vector formatting
arrow_settings = {
    'angles': 'xy',
    'scale_units': 'xy',
    'scale': 1,
    'width': 0.008,
    'headwidth': 4,
    'headlength': 5,
    'headaxislength': 4.5,
    'zorder': 4
}

for i, x in enumerate(x0):

    # Calculate search directions
    grad_vector = gradient(f, x, axes)
    H = Hessian(f, x, axes)
    Newt_vector = np.linalg.solve(H, grad_vector)

    # Normalize vectors
    grad_vector /= np.linalg.norm(grad_vector)
    Newt_vector /= np.linalg.norm(Newt_vector)

    # Gradient descent
    ax.quiver(
        *x, *(-grad_vector),
        color='#C44E52',
        label=r'$-\nabla f$ (Gradient Descent)'
              if i == 0 else None,
        **arrow_settings
    )

    # Newton's method
    ax.quiver(
        *x, *(-Newt_vector),
        color='#4C72B0',
        label=r'$-H^{-1}\nabla f$ (Newton)'
              if i == 0 else None,
        **arrow_settings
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
ax.set_title(r'$f(x)=x_1^2+x_2^2$')

ax.set_xlim(x1_bounds)
ax.set_ylim(x2_bounds)
ax.set_aspect('equal')

ax.axhline(0, color='black', linewidth=0.5, alpha=0.25)
ax.axvline(0, color='black', linewidth=0.5, alpha=0.25)

ax.scatter(
    0, 0,
    edgecolor='black',
    color = "g",
    marker='*',
    s=200,
    zorder=5,
    label = "Global Minimum"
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
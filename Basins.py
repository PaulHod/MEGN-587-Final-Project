"""
This file creates the basin of attraction plot for different methods on different contours,
Alter the Method and Contour variables to be the desired functions, then the resolution,
alpha value, and other parameters can be changed to alter the graphing.
"""

import numpy as np
import matplotlib.pyplot as plt

from NewtonsMethod import Newtons_Method
from SteepestDescent import gradient_descent, gradient_ascent
from Grad_Hessian import Hessian
from Contours import *

Method = Newtons_Method
Contour = Himmelblau

bounds = np.array([[4,-4],[4,-4]])

# Increase this number to increase the resolution of the graph
# However it will also greatly increase runtime
# Along with that alpha has a great effect on runtime
points = 100

x1 = np.linspace(bounds[0,0],bounds[0,1],points)
x2 = np.linspace(bounds[1,0],bounds[1,1],points)
X1, X2 = np.meshgrid(x1, x2)
starting_positions = np.column_stack((X1.ravel(), X2.ravel()))

x1 = np.linspace(bounds[0,0],bounds[0,1],1000)
x2 = np.linspace(bounds[1,0],bounds[1,1],1000)
axes = np.array([x1, x2])
X1, X2 = np.meshgrid(x1, x2)
F = Contour([X1,X2])

# Basin of attraction plot
end_positions = np.full_like(starting_positions, np.nan)
for i, x0 in enumerate(starting_positions):
    try:
        something, path = Method(0.5, Contour, x0, axes, 0.00001)
        print(i,x0)
        end_positions[i,:] = path[-1,:]

    except np.linalg.LinAlgError:
        print(f"Singular Hessian encountered for x0 = {x0}")

sinks = []
sink_starts = []
tollerance = 0.01
for start, end in zip(starting_positions, end_positions):

    if not np.all(np.isfinite(end)):
        continue

    found = False
    for i, sink in enumerate(sinks):
        # Check if endpoint belongs to an existing sink
        if np.linalg.norm(end - sink) < tollerance:
            sink_starts[i].append(start)
            found = True
            break

    # If no matching sink exists, create a new category
    if not found:
        sinks.append(end.copy())
        sink_starts.append([start])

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

# Basin colors
cmap = plt.get_cmap('tab10')

# Keep track of stationary point legend entries
used_labels = set()

basin_grid = np.full(len(starting_positions), np.nan)

for i, sink in enumerate(sinks):
    for j, end in enumerate(end_positions):
        if np.linalg.norm(end - sink) < tollerance:
            basin_grid[j] = i

basin_grid = basin_grid.reshape(points, points)

X_basin, Y_basin = np.meshgrid(
    np.linspace(*bounds[0], points),
    np.linspace(*bounds[1], points)
)

ax.pcolormesh(
    X_basin, Y_basin, basin_grid,
    cmap='tab10',
    vmin=-0.5,
    vmax=9.5,
    shading='nearest',
    alpha=0.65,
    zorder=1,
    rasterized=True
)

for i, (sink, starts) in enumerate(zip(sinks, sink_starts)):

    starts = np.array(starts)

    # Plot basin of attraction
    # ax.scatter(
    #     starts[:, 0], starts[:, 1],
    #     color=cmap(i % 10),
    #     marker='s',
    #     s=20,
    #     alpha=0.75,
    #     linewidths=0,
    #     zorder=1
    # )

    # Classify stationary point
    eigenvalues = np.linalg.eigvalsh(
        Hessian(Contour, sink, axes)
    )

    if np.all(eigenvalues > 0):
        color = 'green'
        label = 'Local Minima'

    elif np.all(eigenvalues < 0):
        color = 'red'
        label = 'Local Maxima'

    elif np.any(eigenvalues > 0) and np.any(eigenvalues < 0):
        color = 'blue'
        label = 'Saddle Points'

    else:
        color = 'gray'
        label = 'Unclassified Points'

    # Plot stationary point
    ax.scatter(
        sink[0], sink[1],
        color=color,
        edgecolor='black',
        linewidth=0.8,
        marker='*',
        s=200,
        zorder=5,
        label=label if label not in used_labels else None
    )

    used_labels.add(label)

# Objective function contours
topograph = ax.contour(
    X1, X2, F,
    levels=20,
    colors='gray',
    linewidths=0.8,
    alpha=1,
    zorder=2
)

ax.clabel(topograph, inline=True, fontsize=8, fmt='%g')

# Axis formatting
ax.set_xlabel(r'$x_1$')
ax.set_ylabel(r'$x_2$')

ax.set_title(
    r'$f(x)=(x_1^2+x_2-11)^2+(x_1+x_2^2-7)^2$',
    fontsize=11
)

ax.set_xlim(np.min(bounds[0]), np.max(bounds[0]))
ax.set_ylim(np.min(bounds[1]), np.max(bounds[1]))
ax.set_aspect('equal')

ax.axhline(0, color='black', linewidth=0.5, alpha=0.25)
ax.axvline(0, color='black', linewidth=0.5, alpha=0.25)

ax.tick_params(direction='in')

# Legend
ax.legend(
    loc='upper center',
    bbox_to_anchor=(0.5, -0.13),
    frameon=False,
    ncol=3,
    columnspacing=1.2,
    handletextpad=0.5,
    labelspacing=0.4
)

plt.savefig(
    f'Himmelblau_Basins_{Method.__name__}.png',
    bbox_inches='tight'
)

plt.show()
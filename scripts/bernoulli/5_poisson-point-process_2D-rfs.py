"""
Docstring for scripts.bernoulli.poisson-point-process_2D-rfs

5. Poisson point process (PPP) in 2D

Homogeneous PPP on a region A⊂R2A⊂R2:

    Number of points N∼Poisson(λ∣A∣).

    Given N, points are i.i.d. uniform on A.

Coding exercises

Exercise 5.1 – Simulate a 2D PPP
lam=50, x_min=0, x_max=10, y_min=0, y_max=10
"""

import numpy as np
import matplotlib.pyplot as plt

NUM_SIMS = 20_000

def PPP_rfs(lam=50, x_min=0, x_max=10, y_min=0, y_max=10):
    # sample the number of poits from the Poisson distribution
    area_react = (x_max-x_min)*(y_max-y_min)
    N = np.random.poisson(lam=lam*area_react) # here lam refers to the intensity function
    x_sampled = np.random.uniform(low=x_min, high=x_max, size=N)
    y_sampled = np.random.uniform(low=y_min, high=y_max, size=N)
    return np.asarray(x_sampled), np.asarray(y_sampled)

# for _ in range(NUM_SIMS):
xs, ys = PPP_rfs(lam=50, x_min=0, x_max=10, y_min=0, y_max=10)

plt.figure()
plt.scatter(xs, ys, s=5)
plt.xlabel("x")
plt.ylabel("y")
plt.title("Homogeneous PPP in 2D")
plt.axis("equal")
plt.show()

"""
Exercise 5.2 – Empirical intensity

Task:

    Divide the region into a grid (e.g. 10×10).

    Over many realisations, count number of points per cell and verify:

        Mean count ≈ λ×cell area

        Variance ≈ same as mean (Poisson).

"""
# Since the constructed are for 10X10 units
# Divide the cell into 5X5 unit cells
# coutnt the number of points in each cell
x_min=0
x_max=10
y_min=0
y_max=10
step = 2
lam=50

x_pts_len = []
y_pts_len = []
xy_pts_len = []

for _ in range(NUM_SIMS):
    xs, ys = PPP_rfs(lam=50, x_min=0, x_max=10, y_min=0, y_max=10)
    for y_i in range(y_min, y_max, step):
        for x_i in range(x_min, x_max, step):
            x_grid = ((xs>x_i) & (xs< x_i+step)).sum()
            y_grid = ((ys>y_i) & (ys< y_i+step)).sum()

            x_pts_len.append(x_grid)
            y_pts_len.append(y_grid)
            # print((x_grid), (y_grid))

            xy_grid = ((xs>x_i) & (xs< x_i+step) & (ys>y_i) & (ys< y_i+step)).sum()
            xy_pts_len.append(xy_grid)


print("Mean per cell (MC):", np.asarray(xy_pts_len).mean(), "theory:", lam*step*step)
print("Var  per cell (MC):", np.asarray(xy_pts_len).var(),  "theory:", lam*step*step)
print(f"Mean count: {lam*(step*step)}")

"""
Conceptual questions:

    1. In PMBM, the PPP part encodes undetected targets: why does a PPP make sense for that interpretation?
    Ans: PPP models the misdetections that are possible as well as the possible clutter
​

    2. What changes if the process is inhomogeneous, i.e. intensity λ(x) varies over space?
    Ans: Mean value per unit cell changes
"""
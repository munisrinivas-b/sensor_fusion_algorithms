"""
1. Constant-velocity (CV) motion model in 2D

State: xk=[px,vx,py,vy]Txk=[px,vx,py,vy]T.
Discrete-time with sampling interval ΔtΔt:
xk+1=Fxk+qk,qk∼N(0,Q)
xk+1=Fxk+qk,qk∼N(0,Q)

with:
F=[1 Δt 000100001Δt0001]
F=
1000Δt100001000Δt1

and standard “white-acceleration” process noise.
​Exercise 1.1 – Simulate CV trajectories

Task:

    Use the above FF and a process noise covariance QQ (e.g. acceleration std = 1 m/s²).

    Initial state: x0=[0,10,0,0]Tx0=[0,10,0,0]T (moving along x with 10 m/s, no y‑motion).

    Simulate 100 trajectories of length 50 steps.

    Plot a few trajectories in the x–y plane.

"""

import numpy as np
import matplotlib.pyplot as plt

TRAJ_LEN = 50
NUM_TRAJS = 100

def sim_trajectories(dt = 0.5, traj_len = TRAJ_LEN, num_trajs = NUM_TRAJS):
    F = np.asarray([
        [1., dt, 0., 0.],
        [0., 1., 0., 0.],
        [0., 0., 1., dt],
        [0., 0., 0., 1.]
    ])

    q = sigma_a = 1.
    Q = np.array([
        [dt**4/4, dt**3/2,      0,         0     ],
        [dt**3/2, dt**2,        0,         0     ],
        [0,        0,     dt**4/4,   dt**3/2],
        [0,        0,     dt**3/2,   dt**2  ],
    ]) * q**2

    traj_lst = []

    x = np.asarray([0., 10, 0., 0.]).T # initialize the state

    for traj_idx in range(num_trajs):
        # simulate for each traj
        curr_traj = []
        x_k = x.copy()
        for traj_step in range(traj_len):
            q_k = np.random.multivariate_normal(mean=np.zeros(len(x)), cov=Q) #sampled from the N(0, Q)
            x_k = F @ x_k + q_k
            curr_traj.append([x_k[0], x_k[2]])
        
        traj_lst.append(curr_traj)

    return traj_lst

traj_lst = sim_trajectories()
traj_arr = np.asarray(traj_lst)

for i in range(traj_arr.shape[0]):
    plt.plot(traj_arr[i, :, 0], traj_arr[i, :, 1])

plt.xlabel("x [m]")
plt.ylabel("y [m]")
plt.title("Constant Velocity 2D Trajectories")
plt.axis("equal")
plt.show()

"""
Conceptual questions:

    1. For this CV model, which state components are directly coupled in F and which are independent?
    Ans: velocity components are indepedent, posision is coupled with velocity

    px is directly coupled to vx, and py to vy.
    The x- and y- dimensions are independent in this model (block-diagonal structure).

    2. How does increasing σa change the spread of trajectories?
    Ans: Sigma-a increases the covariance hence the increasing the sigma-a increases the spread

    Q∝σa^2. Increasing σa increases the process noise covariance.
    Physically, it means you assume stronger random accelerations; trajectories deviate more from ideal straight-line motion.
    In plots: as σa increases, the cloud of trajectories around the mean path gets wider.


    3. In PMBM, this motion model is used inside each Bernoulli (track) component. What does the process noise represent physically?
    Ans: Process noise represents the unmodelled components of our process model


    Process noise models:

        Random accelerations, driver inputs, road curvature not captured by the constant-velocity assumption.

        Model mismatches (e.g. small steering, bumps, friction changes).

"""
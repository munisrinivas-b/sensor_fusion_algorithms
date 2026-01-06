"""
3. Linear measurement models

In PMBM/GM-PHD it is standard to use:
zk=Hxk+rk,rk∼N(0,R)

Examples: position-only, position + bounding box, or radar-like.
Exercise 3.1 – Position-only measurements

For CV state xk=[px,vx,py,vy]T, define:
H=[10000010],zk=[px,py]T+rk

Task:

    Simulate one CV trajectory as in Exercise 1.1.

    Generate noisy measurements zkzk with R=σz2I, e.g. σz=2 m.

    Plot:

        True trajectory (px,py)

        Noisy measurements as scatter

"""

# this program builds ontop of the prog-6 with measurements added with noise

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

    q = sigma_a = 1.0
    sigma_z = 2.
    Q = np.array([
        [dt**4/4, dt**3/2,      0,         0     ],
        [dt**3/2, dt**2,        0,         0     ],
        [0,        0,     dt**4/4,   dt**3/2],
        [0,        0,     dt**3/2,   dt**2  ],
    ]) * q**2

    meas_dim = 2

    R = np.eye(meas_dim)  * sigma_z**2# two measurements i.e, px and py
    H = np.asarray([
        [1., 0., 0., 0.],
        [0., 0., 1., 0.]
    ])

    traj_lst = []
    meas_lst = []

    x = np.asarray([0., 10, 0., 0.]).T # initialize the state

    for traj_idx in range(num_trajs):
        # simulate for each traj
        curr_traj = []
        curr_meas = []
        x_k = x.copy()
        for traj_step in range(traj_len):
            q_k = np.random.multivariate_normal(mean=np.zeros(len(x)), cov=Q) #sampled from the N(0, Q)
            r_k = np.random.multivariate_normal(mean=np.zeros(meas_dim), cov=R) #sampled from the N(0, R)

            #  Forward propagate the current state
            x_k = F @ x_k + q_k

            # simulate  measurement by adding noise
            z_k = (H @ x_k) + r_k

            curr_traj.append([x_k[0], x_k[2]])
            curr_meas.append(z_k)
        
        traj_lst.append(curr_traj)
        meas_lst.append(curr_meas)

    return traj_lst, meas_lst

traj_lst, meas_lst = sim_trajectories(num_trajs=1, traj_len=TRAJ_LEN)
traj_arr = np.asarray(traj_lst)
meas_arr = np.asarray(meas_lst)

print(traj_arr.shape, meas_arr.shape)

for i in range(traj_arr.shape[0]):
    plt.plot(traj_arr[i, :, 0], traj_arr[i, :, 1], label='True traj')
    plt.scatter(meas_arr[i, :, 0], meas_arr[i, :, 1], color='red', marker='*', label="measurements")

plt.xlabel("x [m]")
plt.ylabel("y [m]")
plt.title("Constant Velocity 2D Trajectories")
plt.axis("equal")
plt.legend()
plt.show()


"""
Conceptual questions:

    1. What does the measurement noise covariance RR control visually in your scatter?
    Ans: The devaition in the noise sample increased, i.e, the distance between two successive measurements increased

    2. How do F,Q,H,R together define a linear-Gaussian state-space model used inside each track in PMBM?
    Ans: Together they form the Kalman filter with F : motion model, Q : process noise covariance, H : measurement transformation matrix and R : measurement noise covariance
​

    3. If you only observe position, why can you still estimate velocity in a Kalman filter?
    Ans: Kalman gain upadatest the predition with the weightage using the kalman gain


"""


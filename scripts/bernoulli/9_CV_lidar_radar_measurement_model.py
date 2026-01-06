"""
4. Simple multi-sensor measurement model (LiDAR + radar style)

You eventually want PMBM that fuses LiDAR and radar. Distinguish two measurement models for the same CV state.

​

Assume state xk=[px,vx,py,vy]T
LiDAR (Cartesian) measurement:

Radar (polar-like, linearised for now):

Approximated as:
zkR=[pxkvxk]+rkR,rkR∼N(0,RR)

(Just to practice different H and R.)
Exercise 4.1 – Two different H matrices

Task:

    Define:

        HL=[1000;0010]HL=[1000;0100]


    Simulate one CV trajectory.

    Generate:

        LiDAR-like measurements zLzL with small position noise.

        Radar-like measurements zRzR with noisier position and velocity.

    Plot:

        True px vs time.

        LiDAR position measurements vs time.

        Radar position measurements vs time.

"""

import numpy as np
import matplotlib.pyplot as plt

# simulate measurements for both the lidar and radar seperately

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
    sigma_z_L = 10.
    sigma_z_R = 2.

    Q = np.array([
        [dt**4/4, dt**3/2,      0,         0     ],
        [dt**3/2, dt**2,        0,         0     ],
        [0,        0,     dt**4/4,   dt**3/2],
        [0,        0,     dt**3/2,   dt**2  ],
    ]) * q**2

    meas_dim = 2

    R_L = np.eye(meas_dim) * sigma_z_L**2# two measurements i.e, px and py
    H_L = np.asarray([
        [1., 0., 0., 0.],
        [0., 0., 1., 0.]
    ])

    R_R = np.eye(meas_dim) * sigma_z_R**2# two measurements i.e, px and vx
    H_R = np.asarray([
        [1., 0., 0., 0.],
        [0., 1., 0., 0.]
    ])

    traj_lst = []
    lidar_meas_lst = []
    radar_meas_lst = []

    x = np.asarray([0., 10, 0., 0.]).T # initialize the state

    for traj_idx in range(num_trajs):
        # simulate for each traj
        curr_traj = []
        curr_lidar_meas = []
        curr_radar_meas = []

        x_k = x.copy()
        for traj_step in range(traj_len):
            q_k = np.random.multivariate_normal(mean=np.zeros(len(x)), cov=Q) #sampled from the N(0, Q)
            r_L_k = np.random.multivariate_normal(mean=np.zeros(meas_dim), cov=R_L) #sampled from the N(0, R_L)
            r_R_k = np.random.multivariate_normal(mean=np.zeros(meas_dim), cov=R_R) #sampled from the N(0, R_R)

            #  Forward propagate the current state
            x_k = F @ x_k + q_k

            # simulate  measurement by adding noise
            z_L_k = (H_L @ x_k) + r_L_k
            z_R_k = (H_R @ x_k) + r_R_k

            curr_traj.append([x_k[0], x_k[2]])
            curr_lidar_meas.append(z_L_k)
            curr_radar_meas.append(z_R_k)
        
        traj_lst.append(curr_traj)
        lidar_meas_lst.append(curr_lidar_meas)
        radar_meas_lst.append(curr_radar_meas)

    return traj_lst, lidar_meas_lst, radar_meas_lst

traj_lst, lidar_meas_lst, radar_meas_lst = sim_trajectories(num_trajs=1, traj_len=TRAJ_LEN)
traj_arr = np.asarray(traj_lst)
lidar_meas_arr = np.asarray(lidar_meas_lst)
radar_meas_arr = np.asarray(radar_meas_lst)

print(traj_arr.shape, radar_meas_arr.shape)

for i in range(traj_arr.shape[0]):
    # plt.plot(traj_arr[i, :, 0], traj_arr[i, :, 1], label='True traj')
    # plt.scatter(lidar_meas_arr[i, :, 0], lidar_meas_arr[i, :, 1], color='red', marker='*', label="lidar measurements")
    # plt.scatter(radar_meas_arr[i, :, 0], radar_meas_arr[i, :, 1], color='g', marker='o', label="radar measurements")
    plt.plot(traj_arr[i, :, 0], label='True traj(Px)')
    plt.plot(lidar_meas_arr[i, :, 0], color='red', marker='*', label="lidar measurements(Px)")
    plt.plot(radar_meas_arr[i, :, 0], color='g', marker='o', label="radar measurements(Px)")

plt.xlabel("x [m]")
plt.ylabel("y [m]")
plt.title("Constant Velocity 2D Trajectories")
plt.axis("equal")
plt.legend()
plt.show()

"""
Conceptual questions:

    1.  What information does LiDAR measurement give that Radar doesn’t, and vice versa (in this simplified model)?
    Ans:    a. lidar gives accurate position, where as the radar doesnot. Radar gives accurate velocity where as the lidar won't.
            b. Radar might give multiple detections for the same object

    2. In PMBM, how would you perform sequential updates for LiDAR and then Radar for a single Bernoulli track?
    Ans: Get the prediction using the motion model, update it using the lidar and them immediately update using the Radar (Let me know if the approach is wrong),
        In this case the position information p_x gets updated twice by lidar and radar measurements, however p_y only by the lidar and the v_x only by the radar

    3. How would different RL, RR influence which sensor “dominates” the fused estimate?
    Ans: If RL is more then the model trusts the Radar more in Px and Vx; if RR is more then the model trusts the Lidar mode in the Px, Py values

"""
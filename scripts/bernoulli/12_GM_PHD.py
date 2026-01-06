"""
Docstring for scripts.bernoulli.12_GM_PHD

Exercise P2: GM-PHD Prediction (2D CV)

Setup

    State x = [p_x, v_x, p_y, v_y]^T (4D)

    F_k = [[1, dt, 0, 0],, [0, 0, 1, dt], ] with dt=0.1

Q_k = diag([0, 0.05, 0, 0.05]) (velocity diffusion)

Birth GM: 4 components at (±50,±50), w_birth=[0.025]*4 each

"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

np.random.seed(42)
SIM_STEPS = 10

def Gaussian_pdf(x, mu, cov):
    exp_pwr =  -0.5*(np.asarray((x-mu)).T @ np.linalg.inv(cov) @ np.asarray((x-mu)))
    n = len(x)
    multiplicant = 1/((np.sqrt(2*np.pi)**n)*np.sqrt(np.linalg.det(cov)))
    val = multiplicant * np.exp(exp_pwr)
    # print(val)
    return val


class Gaussians:
    def __init__(self, mu = None, P = None, w = None, birth_bool = False):
        self.mu = mu
        self.P = P
        self.w = w # weight associated with this gaussian
        self.birth_bool = birth_bool
        self.z = None # measurement estimate
        self.S = None # innovation covairances
        self.K = None # kalman gain
        self.pred = False   # set to true, if this state corresponds to predicted values
        self.upd = False    # set to true, if this state corresponds to updated values


    def __str__(self):
        return (f"Gaussians State:\n"
                f"  mu: {self.mu}\n"
                f"  w:  {self.w}\n"
                f"  Upd/Pred: {self.upd}/{self.pred}")

class GM_PHD:
    def __init__(self, dim_x = None, dim_z = None, P_S = 0.75, P_D = 0.99, J_max = None):
        self.dt = 1
        self.dim_x = dim_x
        self.dim_z = dim_z
        
        if dim_x is not None:
            self.state = np.zeros(dim_x)    # [x, v_x, y, v_y]
            self.P = np.eye(dim_x)
        else:
            self.state = None    # [x, v_x, y, v_y]
            self.P = None

        self.P_S = P_S # probability of survival
        self.P_D = P_D # probability of detection
        self.J_max = J_max
        self.lamb_c = 3
        # surveillance area for the clutter
        self.x_min = -50
        self.x_max = 50
        self.y_min = -50
        self.y_max = 50
        self.clutter_int = self.lamb_c/((self.y_max-self.y_min) * (self.x_max-self.x_min))

        self.F = np.asarray([
            [1., self.dt, 0., 0.],
            [0., 1., 0., 0.],
            [0., 0., 1., self.dt],
            [0., 0., 0., 1.]
        ])
        self.Q = np.diag([0, 0.05, 0., 0.05])
        self.R = np.diag([0.3, 0.3])
        self.H = np.asarray([
            [1., 0., 0., 0.],
            [0., 0., 1., 0.],
        ])

        self.track_lst = []

        # Ground truth generation
        self.traj_GT = []
        self.meas_GT = []
        self.clutter_GT = []
        self.SIM_TIME = 25 # generate trajectory for 25 steps

        # number of detected targets in each frame
        self.num_tragets = []

    def generate_GT(self):
        # intial means
        sim_targets = [
            np.asarray([-20, 2.0,  10, 1.0]),   # starts left, goes right+up
            np.asarray([0, 0.5, -15, 0.0]),     # center, slow right
            np.asarray([15, -1.0,   5, 2.0]),   # right, goes left+up fast
        ]
        
        for target in sim_targets:
            x = target.copy()
            traj = []
            for t in range(self.SIM_TIME):
                # use noise to N(0,Q) for the motion with noise
                x = (self.F @ x) + np.random.multivariate_normal(mean=np.zeros_like(x), cov=self.Q)
                traj.append([x[0], x[2]])
            self.traj_GT.append(traj)

    def generate_measurements(self):
        gt_traj_arr = np.asarray(self.traj_GT) #(num_trajs, len of each traj, 2)
        
        meas_lst = []
        clutter_lst = []
        # measurements are in the fashion of (num_meas[3+clutter], 2)
        for time_step in range(gt_traj_arr.shape[1]):
            curr_meas = []
            clutter_meas = []
            for traj_id in range(gt_traj_arr.shape[0]):
                if np.random.uniform(low=0, high=1) < self.P_D:
                    # object detected
                    xy_coord = gt_traj_arr[traj_id][time_step]
                    xy_coord_arr = np.asarray(xy_coord)
                    xy_coord_arr += np.random.multivariate_normal(mean=np.zeros(2), cov=self.R)
                    curr_meas.append(xy_coord_arr.tolist())
                
            # Add clutter
            # print("num clutter : ", np.random.poisson(10))
            for clutter_idx in range(np.random.poisson(self.lamb_c)):
                clutter_meas.append([np.random.uniform(self.x_min, self.x_max), np.random.uniform(self.y_min, self.y_max)])

            meas_lst.append(curr_meas)
            clutter_lst.append(clutter_meas)

        self.meas_GT = meas_lst
        self.clutter_GT = clutter_lst

    def init_targets(self, num_targets = 2, random_init = False):
       
        # intialise the given number of targets randomly
        if random_init:
            for i in range(num_targets):
                # Initilaze the tracklets with (P_x, V_x, P_y, V_y)
                self.track_lst.append(Gaussians(    mu=[np.random.uniform(-50, 50), np.random.uniform(0, 5), np.random.uniform(-50, 50), np.random.uniform(0, 5)], 
                                                    P=np.eye(self.dim_x)*2,
                                                    w=1.0,
                                                    birth_bool = False)
                                                )
        else:
            # init the gaussians from the Ground truth
            for traj in self.traj_GT:
                # each traj is of shape [25, 2] , num_timesteps, xy_coords
                x_coord, y_coord = traj[0]
                self.track_lst.append(Gaussians(    mu=[x_coord, np.random.uniform(0, 5), y_coord, np.random.uniform(0, 5)], 
                                                    P=np.eye(self.dim_x)*2,
                                                    w=1.0,
                                                    birth_bool = False)
                                                )
        
        print("Targets initialized : ", len(self.track_lst))
    
    def get_sum_W(self):
        """
        return sum of weights in the tracklist of the current time-step
        """
        sum_w_j = 0.
        for track in self.track_lst:
            sum_w_j+=track.w
        return sum_w_j

    def get_confidence_ellipse(self, mu = None, P = None):
        eig_val, eig_vecs = np.linalg.eigh(P)
        order = eig_val.argsort()[::-1]
        eig_val, eig_vecs = eig_val[order], eig_vecs[:, order]

        # Calculate angle of rotation (in degrees)
        theta = np.degrees(np.arctan2(*eig_vecs[:, 0][::-1]))

        # 3. Create the 3-sigma Ellipse
        # Width and height are 2 * n_sigma * sqrt(eigenvalue)
        width, height = 2 * 3 * np.sqrt(eig_val)

        return Ellipse(xy=(mu[0], mu[2]), width=width, height=height, angle=theta,
                      edgecolor='b', fc='none', lw=1, ls='--')


    def plot_GT(self, trajs_arr, meas_lst, clutter_lst):
        print(f"num trajs : {len(self.traj_GT)} , {np.asarray(self.traj_GT).shape}")
        for traj in trajs_arr:
            traj = np.asarray(traj)
            plt.plot(traj[:, 0], traj[:, 1], marker='.', ls='--')
        
        # each first idx in meas_lst tells us about the timestep - now we have 25 timesteps
        for meas in meas_lst:
            meas = np.asarray(meas)
            plt.scatter(meas[:, 0], meas[:, 1], marker='*')

        print(len(clutter_lst), len(clutter_lst[0]))
        # first dim = time steps : in out case there are a total of 25
        # second dim = number of clutter meas
        for clutter in clutter_lst:
            clutter = np.asarray(clutter)
            plt.scatter(clutter[:, 0], clutter[:, 1], marker='+')

        print(f"Meas list : {len(self.meas_GT)}")
        plt.xlabel('X (m)')
        plt.ylabel('Y (m)')
        # plt.legend("Ground truth")
        plt.show()

    def plot_track_lst(self):

        plt.ion()            
        if not hasattr(self, "fig"):
            self.fig, self.ax = plt.subplots(figsize=(6,6))
        else:
            self.ax.clear()

        # Extract XY coordinates
        x_coords = [track.mu[0] for track in self.track_lst if not track.birth_bool]
        y_coords = [track.mu[2] for track in self.track_lst if not track.birth_bool]

        x_coords_birth_comp = [track.mu[0] for track in self.track_lst if track.birth_bool]
        y_coords_birth_comp = [track.mu[2] for track in self.track_lst if track.birth_bool]

        # get the confidence ellipse using the covariance matrix
        ellipse_lst = []
        for track in self.track_lst:
            # ix_ function returns the cross product of the index of the matrix P i.e, here
            # [a[0,0]   a[0,2]]
            # [a[2,0]   a[2,0]]
            if not track.birth_bool:
                ellipse_lst.append(self.get_confidence_ellipse(track.mu, track.P[np.ix_([0, 2], [0, 2])]))

        self.ax.scatter(x_coords, y_coords, c = 'b', label="trck list values")
        self.ax.scatter(x_coords_birth_comp, y_coords_birth_comp, c = 'y', marker = '*',label="birth values")

        # add the ellipse pathces
        for e in ellipse_lst:
            self.ax.add_patch(e)

        self.ax.set_xlabel("X (m)")
        self.ax.set_ylabel("Y (m)")
        self.ax.legend()
        self.ax.grid(True)
        self.ax.axis('equal')
        self.fig.canvas.draw()
        # plt.pause(0.1)       # allows update without blocking
        plt.waitforbuttonpress() # press enter to move onto the next

    def gmphd_predict(self):

        ## for each of the traget do the prediction and update weight
        for track in self.track_lst:
            track.w *= self.P_S
            track.mu = self.F @ track.mu
            track.P = self.F @ track.P @ self.F.T + self.Q
            track.pred = True
            # print("Mu : ", track.mu)
            # print("w : ", track.w)
            # print("Mu : ", track.mu)
            
        ## Append birht targets (intially - Birth GM: 4 components at (±50,±50), w_birth=[0.025]*4 each)
        # for i in range(4):
        #     gauss = Gaussians(  mu=[np.random.uniform(-50, 50), np.random.uniform(0, 5), np.random.uniform(-50, 50), np.random.uniform(0, 5)], 
        #                         P=np.eye(self.dim_x)*2,
        #                         w=0.025,
        #                         birth_bool = True)
        #     self.track_lst.append(gauss)
        """birth_means = [
            np.array([ 50., 0.,  50., 0.]),
            np.array([-50., 0.,  50., 0.]),
            np.array([ 50., 0., -50., 0.]),
            np.array([-50., 0., -50., 0.]),
        ]
        birth_cov = np.diag([5., 1., 5., 1.])
        birth_w = 0.025  # each

        for m in birth_means:
            self.track_lst.append(Gaussians(mu=m.copy(), P=birth_cov.copy(),
                                            w=birth_w, birth_bool=True))"""

        # for track in self.track_lst:
        #     print("Track : ", track)

    def gmphd_update(self, observations):
        
        missed_det_hyps = []
        # update - 1
        # Add missed detection hypotheses
        for track in self.track_lst:
            hyp = Gaussians(mu = track.mu, 
                            P = track.P,
                            w = track.w*(1-self.P_D))
            
            missed_det_hyps.append(hyp)

        # update - 2, Compute the residuals 
        for track in self.track_lst:
            track.z = self.H @ track.mu
            track.S = self.H @ track.P @ self.H.T + self.R
            track.K = track.P @ self.H.T @ np.linalg.inv(track.S)
            track.P = (np.eye(len(track.mu)) - track.K @ self.H) @ track.P

        det_hyps = []
        # update - 3
        # update the weights according to the measurement received
        
        for obs in observations:
            # print("meas data : ", obs)
            w_k = np.zeros(len(self.track_lst))
            
            for idx, track in enumerate(self.track_lst):
                # weight update
                w_k[idx] = self.P_D * track.w * Gaussian_pdf(obs, track.z ,track.S)

            # print("W_k's : ", w_k)
            den = (self.clutter_int + np.sum(w_k))
            # print(type(w_k), w_k)
            w_k /= den
            for idx, track in enumerate(self.track_lst):
                if w_k[idx] > 1e-5:
                    # print("weights: ", w_k[idx])

                    updated_mu = track.mu + track.K @ (obs - track.z)
                    updated_P = track.P # redundant, but keeping to maintain the flow
                    det_hyps.append(Gaussians(mu=updated_mu, P=updated_P, w=w_k[idx]))

        # update the existing track list with the missed detection hypotheses and the detection hypotheses
        self.track_lst = missed_det_hyps + det_hyps


    def prune(self, T = 1e-5, U = 4, J_max = 100):
        # from :  https://www.ee.cuhk.edu.hk/~wkma/publications/gmphd_2col.pdf - simulation results - example - 1
        """
        Docstring for prune
        
        :param self: Description
        :param T: Truncation threshold
        :param U: Merging threshold
        :param J_max: maximum allowable number of Gaussian terms 
        """

        truncated_lst = []
        new_track_lst = []
        # Truncated list - using T
        for idx, track in enumerate(self.track_lst):
            if track.w > T:
                truncated_lst.append(track)
        
        len_truncated_lst = len(truncated_lst)
        while len_truncated_lst > 0:
            high_weighted_gaussian = truncated_lst[0]
            for gauss in truncated_lst:
                if gauss.w > high_weighted_gaussian.w:
                    high_weighted_gaussian = gauss
            
            # remove the guassians that has mahalanaobis dist less than U
            L = []
            to_remove_idx = []

            wt_sum = 0.
            for i, gauss in enumerate(truncated_lst):
                mu_diff = (np.asarray(gauss.mu) - np.asarray(high_weighted_gaussian.mu))
                cov_inv = np.linalg.inv(np.asarray(gauss.P))
                maha_dist = mu_diff.T @ cov_inv @ mu_diff
                # print("Maha dist : ", maha_dist)
                if(maha_dist <= U):
                    L.append(gauss)
                    to_remove_idx.append(i)
                    wt_sum += gauss.w # use this to find the normalzied means and cov

            # print("To delete idx : ", to_remove_idx)
            for idx in sorted(to_remove_idx, reverse=True):
                del truncated_lst[idx]

            mu_new = np.zeros_like(L[0].mu)
            P_new = np.zeros_like(L[0].P)

            for l in L:
                mu_new = np.asarray(mu_new) + l.w*l.mu
            mu_new /= wt_sum

            for l in L:
                mu_diff = np.asarray(mu_new) - np.asarray(l.mu)
                P_new = P_new + l.w * (l.P + np.outer(mu_diff, mu_diff.T))
            P_new /= wt_sum

            # after excluding the certain mixtures
            len_truncated_lst = len(truncated_lst)
            print(f"Length of Truncated list : {len_truncated_lst}")
            new_track_lst.append(Gaussians(mu=mu_new, P=P_new,w=wt_sum))

        print(f"New Track list size : {len(new_track_lst)}")
        self.track_lst = new_track_lst

        # store the number of targes per frame
        self.num_tragets.append(len(self.track_lst))

    def get_track_lst(self):
        return self.track_lst
    
    def get_num_targets_frame_wise(self):
        return self.num_tragets

wt_lst = []
test_GM_PHD = GM_PHD(dim_x=4, dim_z=2, P_D=0.95)
# test_GM_PHD.init_targets()
# wt_lst.append(test_GM_PHD.get_sum_W())
# for i in range(SIM_STEPS):
#     test_GM_PHD.plot_track_lst()
#     test_GM_PHD.gmphd_predict()
#     wt_lst.append(test_GM_PHD.get_sum_W())
test_GM_PHD.generate_GT()
test_GM_PHD.generate_measurements()
test_GM_PHD.plot_GT(test_GM_PHD.traj_GT, test_GM_PHD.meas_GT, test_GM_PHD.clutter_GT)
test_GM_PHD.init_targets()
# test_GM_PHD.gmphd_predict()
# test_GM_PHD.plot_track_lst()

# print("measurement data", len(self.meas_GT)," , ", len(self.clutter_GT))
# for idx, meas in enumerate(zip(self.meas_GT, self.clutter_GT)):
    # meas[0] - measurement RFS - cardinality 2 or 3
    # meas[1] - cluttere RFS - cardinality follows poisson distrbution
    # print(len(meas[0]), " , ", len(meas[1]))
# Z_k = test_GM_PHD.meas_GT[0] + test_GM_PHD.clutter_GT[0] # concat the measurements with clutter
# test_GM_PHD.gmphd_update(observations=Z_k)
# test_GM_PHD.plot_track_lst()

accumulated_track_list = []
fig, ax = plt.subplots(figsize=(6,6))

for idx in range(len(test_GM_PHD.meas_GT)):
    print("Time step : ", idx, " , ", len(test_GM_PHD.track_lst))
    test_GM_PHD.gmphd_predict()
    Z_k = test_GM_PHD.meas_GT[idx] + test_GM_PHD.clutter_GT[idx] # concat the measurements with clutter
    test_GM_PHD.gmphd_update(observations=Z_k)
    # test_GM_PHD.plot_track_lst()
    test_GM_PHD.prune()
    accumulated_track_list += test_GM_PHD.get_track_lst()


# plot the accumulated tracklets infromation against the Ground truth

for meas in test_GM_PHD.meas_GT:
    meas = np.asarray(meas)
    ax.scatter(meas[:, 0], meas[:, 1], marker='*')

for clutter in test_GM_PHD.clutter_GT:
    clutter = np.asarray(clutter)
    ax.scatter(clutter[:, 0], clutter[:, 1], marker='+')

ellipse_lst = []
for track in accumulated_track_list:
    # ix_ function returns the cross product of the index of the matrix P i.e, here
    # [a[0,0]   a[0,2]]
    # [a[2,0]   a[2,0]]
    if not track.birth_bool:
        ellipse_lst.append(test_GM_PHD.get_confidence_ellipse(track.mu, track.P[np.ix_([0, 2], [0, 2])]))
    ax.scatter(track.mu[0], track.mu[2])

# add the ellipse pathces
for e in ellipse_lst:
    ax.add_patch(e)

for traj in test_GM_PHD.traj_GT:
    traj = np.asarray(traj)
    plt.plot(traj[:, 0], traj[:, 1], marker='.', ls='--')

# ax.scatter(x_coords, y_coords)
plt.show()
    

plt.plot(test_GM_PHD.get_num_targets_frame_wise(), marker='x')
plt.show()


# meas_lst = np.asarray(test_GM_PHD.meas_GT)
# clutte_lst = np.asarray(test_GM_PHD.clutter_GT)
# print(meas_lst.shape, clutte_lst.shape)
# plt.ioff()
# plt.show()    # keep last figure open

# plt.plot(wt_lst, marker='x', color='r')
# plt.xlabel("Time step")
# plt.ylabel("Weights")
# plt.show()

"""
Conceptual Questions

    P2.1: What is ∑_j w_j in GM-PHD interpretation?
    Ans: gives the numbe of objects present in the environment

    P2.2: Without births, how does ∑w_j evolve with p_S=0.95?
    ANs: Scaled by P_S after every iteration.

    P2.3: For nuScenes, where would you place birth components (3-5 locations)?
    Ans: For the measurements that has the low weightage after updation, treat this as the possible tracks.


"""
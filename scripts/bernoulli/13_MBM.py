import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import copy
from murty import Murty
import math

np.random.seed(42)

P_D = 0.9 
P_S = 0.9

def Gaussian_pdf(x, mu, cov):
    """
    Docstring for Gaussian_pdf
    Compute the value of the Gaussian PDF at value x with mean mu and covariance cov
    """
    # print("Inside gaussian pDF")
    # print(f"X : {x}, \n MU : {mu} \n covar : {cov}")
    exp_pwr =  -0.5*(np.asarray((x-mu)).T @ np.linalg.inv(cov) @ np.asarray((x-mu)))
    n = len(x)
    multiplicant = 1/((np.sqrt(2*np.pi)**n)*np.sqrt(np.linalg.det(cov)))
    val = multiplicant * np.exp(exp_pwr)
    return val

class Gaussian:
    def __init__(self, mu=None, cov=None):
        self.mu = mu if mu is not None else None
        self.cov = cov if cov is not None else None

class Bernoulli:
    """
    Docstring for Bernoulli
     Store the existence probability and the gaussian components
    """
    _track_id = 0
    def __init__(self, w = None, r = 0., mu = None, cov = None):
        
        Bernoulli._track_id += 1
        self.id = Bernoulli._track_id
        # print("new bernoulli created with ID : ", self.id)
        self.w = w
        self.r = r      # existence probability
        self.density = Gaussian(mu,cov)
        self.p = None   # N(x; mu, cov) ==> evaluated at x
        self.state = Kalman(dim_x=4, dim_z=2, gaussian=self.density)
        self.meas_used = None   # if this state is none then that bernoulli corrresponds
                                # mis-detection hypothesis
                                # else
                                # it has been updated by some measuremnet from the incoming ones

    def __repr__(self):
        # return f"ID : {self.id} , w : {self.w}, r : {self.r}, \n state : {self.state.x} \n cov : {self.state.P}"
        return f"ID : {self.id} , w : {self.w}, r : {self.r} , (x, y) : ({self.state.x[0]} , {self.state.x[2]})\n\n"
class GT:
    def __init__(self, sim_time = 25):
        self.traj_lst = [] # (num_trajs, simulation_time, 2)
        self.meas_lst = []
        self.clut_lst = []

        self.SIM_TIME = sim_time
        self.P_D = 0.9
    
    def return_traj_data(self):
        return self.traj_lst, self.meas_lst, self.clut_lst

    def generate_traj(self):
        # intial means
        sim_targets = [
            np.asarray([-20, 2.0,  10, 1.0]),   # starts left, goes right+up
            np.asarray([-20, 2.0,  12, 1.0]),
            # np.asarray([0, 0.5, -15, 0.0]),     # center, slow right
            # np.asarray([15, -1.0,   5, 2.0]),   # right, goes left+up fast
        ]
        
        for target in sim_targets:
            x = target.copy()
            traj = []
            for t in range(self.SIM_TIME):
                # use noise to N(0,Q) for the motion with noise
                x = (Kalman.F @ x) + np.random.multivariate_normal(mean=np.zeros_like(x), cov=Kalman.Q)
                traj.append([x[0], x[2]])
            self.traj_lst.append(traj)

    def generate_measurements(self):
        gt_traj_arr = np.asarray(self.traj_lst) #(num_trajs, len of each traj, 2)
        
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
                    xy_coord_arr += np.random.multivariate_normal(mean=np.zeros(2), cov=Kalman.R)
                    curr_meas.append(xy_coord_arr.tolist())
                
            # Add clutter
            # print("num clutter : ", np.random.poisson(10))
            for clutter_idx in range(np.random.poisson(MBM.lamb_c)):
                clutter_meas.append([np.random.uniform(MBM.x_min, MBM.x_max), np.random.uniform(MBM.y_min, MBM.y_max)])

            meas_lst.append(curr_meas)
            clutter_lst.append(clutter_meas)

        self.meas_lst = meas_lst
        self.clut_lst = clutter_lst

    def plot_gt(self, trajs_arr=None, meas_lst=None, clutter_lst=None):
        if trajs_arr is None:
            trajs_arr = self.traj_lst
        
        if meas_lst is None:
            meas_lst = self.meas_lst

        if clutter_lst is None:
            clutter_lst = self.clut_lst
            
        for traj in trajs_arr:
            traj = np.asarray(traj)
            plt.plot(traj[:, 0], traj[:, 1], marker='.', ls='--', markersize=10)
        
        # each first idx in meas_lst tells us about the timestep - now we have 25 timesteps
        for meas_idx, meas in enumerate(meas_lst):
            meas = np.asarray(meas).squeeze()
            # print(f"{meas_idx} -- ", meas)
            try:
                plt.scatter(meas[:, 0], meas[:, 1], marker='*')
            except:
                plt.scatter(meas[0], meas[1], marker='*')
            # if(len(meas) != 0):
            #     plt.scatter(meas[0], meas[1], marker='*')

        # print(len(clutter_lst), len(clutter_lst[0]))
        # first dim = time steps : in out case there are a total of 25
        # second dim = number of clutter meas
        for clutter in clutter_lst:
            clutter = np.asarray(clutter)
            # plt.scatter(clutter[:, 0], clutter[:, 1], marker='+')

        # print(f"Meas list : {len(self.meas_lst), self.meas_lst}")
        plt.xlabel('X (m)')
        plt.ylabel('Y (m)')
        # plt.legend("Ground truth")
        plt.show()


class Kalman:
    dt = 1.
    F = np.asarray([
            [1., dt, 0., 0.],
            [0., 1., 0., 0.],
            [0., 0., 1., dt],
            [0., 0., 0., 1.]
        ])
    Q = np.diag([0, 0.05, 0., 0.05])
    R = np.diag([0.3, 0.3])

    def __init__(self, dim_x = None, dim_z = None, gaussian = Gaussian()):
        self.dim_x = dim_x if dim_x is not None else None
        self.dim_z = dim_z if dim_z is not None else None
        self.gaussian = gaussian # comprises the params required to represent the gaussian distribution
        self.dt = 1.
        self.x = gaussian.mu # [ x, x_dot, y, y_dot]
        self.P = gaussian.cov
        
        # can move the below variables to static or class variables to reduce the occupancy of memory
        self.Q = np.diag([0, 0.05, 0., 0.05])
        self.R = np.diag([0.3, 0.3])
        self.H = np.asarray([
            [1., 0., 0., 0.],
            [0., 0., 1., 0.],
        ])
        self.F = np.asarray([
            [1., self.dt, 0., 0.],
            [0., 1., 0., 0.],
            [0., 0., 1., self.dt],
            [0., 0., 0., 1.]
        ])

        self.pred_bool = False
        self.update_bool = False

    def predict(self):
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        # set the pred_bool to true indicating that the prediction is donb
        self.pred_bool = True
        
class GlobalHypothesis:
    # general structure H_idx : (a^1, a^2, a^3 ,...., a^nk)
    def __init__(self, weight=None, bernoullis=None):
        self.weight = weight if weight is not None else None
        self.mb_lst = bernoullis if bernoullis is not None else []          # a^i's
        self.child_hyp_lst = bernoullis if bernoullis is not None else []   # stores the intermediate associations with measurements required to form the global hypothesis/hypotheses;
                                                                            # has (a^i, miss), (a^i, 1), (a^i, 2),....(q^i, m_kth measurement)
        self.filtered_child_hyp_lst = []  # from the child hypothesis, store the single-target hypothesis after the murty assignment
                                          # like [  [track1,z1, track2, z2],
                                          #         [track1,z2, track2, z1],
                                          #         [track1,z_miss, track2, z1], ...
                                          #  ]

        self.MAP_hyp = []
        self.MAP_hyp_bers_pruned = []
        self.cost_mat = None

    def __repr__(self):
        # print only the Pruned hypothesis
        return f"{self.MAP_hyp_bers_pruned}"

class MBM:
    p_S = 0.9
    p_D = 0.9
    lamb_c = 10
    x_min = -50
    x_max = 50
    y_min = -50
    y_max = 50
    def __init__(self):
        self.glob_hyp_lst = [] # GlobalHypotheses()

    def init_bernoulli(self, traj_lst, meas_lst, clut_lst):
        hyp = GlobalHypothesis()

        print("Initialziation list")

        for traj in traj_lst:
            # each traj is of shape [25, 2] , num_timesteps, xy_coords
            x_coord, y_coord = traj[0]
            # print(f"X, Y {x_coord}, {y_coord}")
            ber = Bernoulli(w=1.0, r=1.0, mu = [x_coord, np.random.uniform(0, 5), y_coord, np.random.uniform(0, 5)], cov=np.eye(4)*2)
            hyp.mb_lst.append(ber)
        
        # print(len(meas_lst[0]), " , ", len(clut_lst[0]))
        for meas in meas_lst[0]:
            x_coord, y_coord = meas[0], meas[1]
            # print(f"X, Y {x_coord}, {y_coord}")
            ber = Bernoulli(w=1.0, r=1.0, mu = [x_coord, np.random.uniform(0, 5), y_coord, np.random.uniform(0, 5)], cov=np.eye(4)*2)
            hyp.mb_lst.append(ber)

        for clut in clut_lst[0]:
            x_coord, y_coord = clut[0], clut[1]
            # print(f"X, Y {x_coord}, {y_coord}")
            ber = Bernoulli(w=1.0, r=1.0, mu = [x_coord, np.random.uniform(0, 5), y_coord, np.random.uniform(0, 5)], cov=np.eye(4)*2)
            hyp.mb_lst.append(ber)

        self.glob_hyp_lst.append(hyp)
        print(f"Initialised {len(self.glob_hyp_lst)} hypotheses with {[[len(hyp.mb_lst)] for hyp in self.glob_hyp_lst]}")

    def predict_mbm(self, p_S = 0.9):
        # for each of the bernoulli present in the RFS, update
        # a. weight associated
        # b. Existence probability
        # c. proabability value

        print("******************************************************************")
        print(f"[before prediction] Len of hyp list {len(self.glob_hyp_lst)}")
        for h_idx, hyp in enumerate(self.glob_hyp_lst): # each hyp is of GlobalHypothesis type
            print(f"[Hyp - {h_idx} has got {len(hyp.mb_lst)} bers]")
            for ber in hyp.mb_lst:
                # print("curr ber ID ", ber.id)
                # no change in the weight
                ber.w = ber.w
                # scale the existence probabilty by P_S(x)
                ber.r *= p_S
                # forward propagate the state
                ber.state.predict()

        print(f"[After prediction] Len of hyp list {len(self.glob_hyp_lst)}")
        print("******************************************************************")

        """TODO : Add poisson birth components"""

    def update_mbm(self, z = None, p_D = 0.9, gating_threshold = 20):
        
        print(f"[Update] Incoming observations : {len(z)}")

        num_incomin_meas = len(z)

        for h_idx, hyp in enumerate(self.glob_hyp_lst): # hyp is of type GlobalHypothesis()
            # for each of the bernoulli in the current hypthesis, 
            # create a misdetection hyp + m_k measurement updates & add them to the mb_lst
            print(f"{h_idx} th Global hypothesis has got {len(hyp.mb_lst)} elements")

            num_tracks       = len(hyp.mb_lst)
            hyp.cost_mat = np.full((num_tracks, num_tracks+num_incomin_meas), fill_value=0.)
            hyp.child_hyp_lst = [[0.]*(num_tracks+num_incomin_meas) for _ in range(num_tracks)]
            # print(new_cost_arr.shape)

            for ber_idx, ber in enumerate(hyp.mb_lst):
                ## for each of the existing bernoulli's form a new misdetection hyp.
                new_ber = copy.deepcopy(ber)
                new_ber.w *= (1 - new_ber.r + new_ber.r * (1-p_D))
                new_ber.r = ( new_ber.r * (1-p_D) ) / (1 - new_ber.r + new_ber.r * (1-p_D))
                hyp.child_hyp_lst[ber_idx][ber_idx] = copy.deepcopy(new_ber) # cannot add directly to the self.mb_lst as it is the current iterating one

                # this corresponds to the track-misdetection, when normalized the weight becomes one and then taking log will result in zero
                hyp.cost_mat[ber_idx][ber_idx] = new_ber.w

                ## create a detection hypothesis
                for obs_idx, obs in enumerate(z):
                    z_arr = np.asarray(obs)
                    obs_new_ber = copy.deepcopy(ber)
                    innov_covar = obs_new_ber.state.H @ obs_new_ber.state.P @ obs_new_ber.state.H.T + obs_new_ber.state.R
                    S_inv = np.linalg.inv(innov_covar)

                    x_bar = obs_new_ber.state.H @ obs_new_ber.state.x

                    ## check the ellipsiodal gating for the current measurement
                    if ((z_arr-x_bar).T @ S_inv @ (z_arr-x_bar) < gating_threshold):
                        # print("Gating passed for the measuremet\n")
                        # follow this steps in the same sequence
                        obs_new_ber.w = (obs_new_ber.w * obs_new_ber.r * p_D * Gaussian_pdf(x=z_arr, mu=x_bar, cov=innov_covar))/(10/2500)
                    else:
                        obs_new_ber.w = 0 # observating gating using N(z_arr; x_bar, innov_cov)

                    hyp.cost_mat[ber_idx][num_tracks+obs_idx] = obs_new_ber.w

                    obs_new_ber.r = 1. # as this object got detected

                    residue = z_arr - (obs_new_ber.state.H @ obs_new_ber.state.x)

                    # update the state vec
                    obs_new_ber.state.x = obs_new_ber.state.x + (obs_new_ber.state.P @ obs_new_ber.state.H.T @ S_inv @ residue)
                    obs_new_ber.state.P = obs_new_ber.state.P - (obs_new_ber.state.P @ obs_new_ber.state.H.T @ S_inv @ obs_new_ber.state.H @ obs_new_ber.state.P)
                    obs_new_ber.state.update_bool = True

                    obs_new_ber.meas_used = z_arr.copy()

                    hyp.child_hyp_lst[ber_idx][num_tracks+obs_idx] = obs_new_ber # store the updated bernoulli
                
            print(f"[{h_idx} Update] Number of child hypotheses formed : {len(hyp.child_hyp_lst)}")

        # Go through previous hypotheses and do cost_matrix + Murty's algo        
        
        # for each hypothesis, using it's child hypothesis generted create a cost mat and filtered child hypotheses
        for h_idx, hyp in enumerate(self.glob_hyp_lst):
            # each hyp here is a belongs to mathcal(A)
            cost_map = {}
            predicted_hyp_wt = 1.   # W^a_k|(k-1)

            print("stored cost mat : \n", hyp.cost_mat.shape)
            # normalize this cost mat with the diagonal element
            cost_mat_rows = hyp.cost_mat.shape[0]
            for row_idx in range(cost_mat_rows):
                # print(f"row : {row_idx} : " , hyp.cost_mat[row_idx])
                hyp.cost_mat[row_idx] = -np.log(hyp.cost_mat[row_idx]/hyp.cost_mat[row_idx][row_idx])
                # print(f"row after : {row_idx} : " , hyp.cost_mat[row_idx])

            # print(hyp.cost_mat)
            # exit(0)

            for ber in hyp.mb_lst:
                predicted_hyp_wt = predicted_hyp_wt*ber.w

            print(f"Hyp--{h_idx} weight of the hypotheses : {predicted_hyp_wt}")
            # print(f"child hyp lst id's {[ber.id for ber in hyp.child_hyp_lst]}")

            # create a cost dict
            # for ber in hyp.child_hyp_lst:
            #     if ber.id not in cost_map:
            #         cost_map[ber.id] = []
                
            #     # first bernoulli is the mis-detection hyp
            #     cost_map[ber.id].append(ber.w)

            # cost_mat_arr = np.array(list(cost_map.values()))
            # cost_mat_arr = cost_mat_arr/cost_mat_arr[:, 0].reshape(-1, 1)

            # num_cols_pre_concat = cost_mat_arr.shape[1] # append the number of zeros of shape (tracks X tracks-1)

            # curr_track_nums = len(hyp.mb_lst)
            # zeros_arr = np.zeros((curr_track_nums, curr_track_nums-1))
            # cost_mat_arr = np.concatenate((cost_mat_arr, zeros_arr), axis=1)

            # cost_mat_arr = -np.log(cost_mat_arr) # keep the likelihood ratio of the mis-detection as well, it will become zero

            # if the numbe of rows > numb of cols then the algo fails
            # print("Len of child hypo list in for this parent : ", len(hyp.child_hyp_lst))
            # print("cost matrix : \n", cost_mat_arr.shape)
            
            cost_mat_arr = hyp.cost_mat.copy()
            mgen = Murty(cost_mat_arr)

            print("cost matrix : \n", cost_mat_arr.shape)
            print("Current ber iD's : ", cost_map.keys())
            num_rows = cost_mat_arr.shape[0]
            num_cols = cost_mat_arr.shape[1]
            print("Num tracks, Num measurments : ", num_rows, " , ", num_cols)

            N_h = 20
            print("starting murty\n")
            print(f"New hypothesis to draw : {math.ceil(N_h*predicted_hyp_wt)}, predicted hyp wt: {predicted_hyp_wt}")
            # print("cost matrix \n:", cost_mat_arr)

            new_possible_hyp = []  # store the new hypothesis bers
            for i in range(math.ceil(N_h*predicted_hyp_wt)):  
                new_possible_hyp.clear()
                # print("before draw")
                ok, cost, sol = mgen.draw() # num of cols >= num of rows, else it will break
                # print("After draw")
                print(ok, " , ", cost, " , ", sol)

                if not ok:
                    print("Break")
                    break
                # for the child hyp columnn soluton, the actual idx in the chils_gyp_list is added with +1 to 
                # take care of mis-detection single target hyp i.e, child_hyp_lst = mis_detection_hyp + measuremetn_hyp
               
                # sol is np array, you can safely add +1, it will braodcast
                # sol += curr_track_nums

                # pick the elements from the current hyp.child_hyp_lst and store the appropriate ones to the next stage
                # for idx, sol_idx in enumerate(sol):
                #     corrected_idx = (idx*(num_cols_pre_concat)) + sol_idx
                #     # print("corrected idx: ", corrected_idx)
                #     new_possible_hyp.append(copy.deepcopy(hyp.child_hyp_lst[corrected_idx]))


                # alternate - direct mapping
                for track_idx, col_idx in enumerate(sol):
                    new_possible_hyp.append(copy.deepcopy(hyp.child_hyp_lst[track_idx][col_idx]))
                    
                # check for the id's in the new_glob_hyp
                # print(f"new glob hyp ID : {[ber.id for ber in new_global_hyp]}")
                
                # store all the possible feasible associations for each track that the murty suggests
                hyp.filtered_child_hyp_lst.append(new_possible_hyp.copy())
            print(f"Hyp--{h_idx} child hypothesis list size: {len(hyp.child_hyp_lst)}")
            print(f"Hyp--{h_idx} Filtered child hypothesis list size: {len(hyp.filtered_child_hyp_lst)}")


        incoming_meas = np.asarray(z)
        # from this set of feasible associations pick the best one and mark it as an MAP 
        for h_idx, hyp in enumerate(self.glob_hyp_lst):
            new_glob_hyp_wt_vec = []

            print(f"Hyp--{h_idx} number of filtered child hyp before pruning: {len(hyp.filtered_child_hyp_lst)}")
            if(len(hyp.filtered_child_hyp_lst) != 0):
                # print("MUNIIIIIIIIIIIIii")
                for child_hyp in hyp.filtered_child_hyp_lst:
                    # print("child hyp : ", child_hyp)
                    wt = 1.
                    for ber in child_hyp:
                        # print(ber.w)
                        wt  *= ber.w
                    # print("hypothesis wt : ", wt)
                    new_glob_hyp_wt_vec.append(wt)

                # filter the hpothesis that has got the highest weightae - MAP
                MAP_hyp = hyp.filtered_child_hyp_lst[np.argmax(new_glob_hyp_wt_vec)] # pick only one hypothesis from the filtered_child_hyps
                # print("GLOABL MAP : ", MAP_hyp)
                MAP_hyp_bers_pruned = []
                for ber in MAP_hyp:
                    print("[MAP] ber check: ", ber)
                    if ber.r >= 0.2:
                        MAP_hyp_bers_pruned.append(ber)
                        # print("Measurment used : ", ber.meas_used )
                        # remove the measrument that has been used to update
                        mask = ~np.all(incoming_meas == ber.meas_used, axis=1)
                        incoming_meas = incoming_meas[mask]

                hyp.MAP_hyp = MAP_hyp
                hyp.MAP_hyp_bers_pruned = copy.deepcopy(MAP_hyp_bers_pruned)
            
            # if you forward propofate the mis-detction hypothesis if MAP is empty, then this will get forward propagated forever, 
            # instead, say that the both of the tracklets lost, and forward propagagte the current measuement and mark it as misdetection hypothesis
            
            # if all the hypotheses are pruned due to the miss-detection, keep the predicted hypotehsis
            # if(len(MAP_hyp_bers_pruned) == 0):
            #     print("Pruned all the elements, hence adding the mis detection hypothesis ones here")
            #     for ber in hyp.mb_lst:
            #         ## for each of the existing bernoulli's form a new misdetection hyp.
            #         new_ber = copy.deepcopy(ber)
            #         new_ber.w *= (1 - new_ber.r + new_ber.r * (1-p_D))
            #         new_ber.r = ( new_ber.r * (1-p_D) ) / (1 - new_ber.r + new_ber.r * (1-p_D))
            #         hyp.MAP_hyp_bers_pruned.append(copy.deepcopy(new_ber))

        
        # remove the prev hyp
        glob_hyp_lst_cpy = copy.deepcopy(self.glob_hyp_lst)
        self.glob_hyp_lst.clear()
        # add the newly generated hypothesis

        # print("MUNIIIIIIIIIIIIIIIIIIIIIIIII")
        glob_hyp = GlobalHypothesis()
        print(len(glob_hyp_lst_cpy), glob_hyp_lst_cpy)
        for idx, hyp in enumerate(glob_hyp_lst_cpy):
            for ber in hyp.MAP_hyp_bers_pruned:
                print("Bers present at the end : ", ber.id)
                glob_hyp.mb_lst.append(copy.deepcopy(ber))

        # exit(0)

        meas_glob_hyp = GlobalHypothesis()
        # add the missed measurments as mis-detection bers in the mb_lst
        for meas in incoming_meas.tolist():
            # print("Measrument updated: ", meas)
            x_coord, y_coord = meas[0], meas[1]
            # New birth track - Not as mis-detection hypothsis
            ber = Bernoulli(w=1, r=1.0, mu = [x_coord, np.random.uniform(0, 5), y_coord, np.random.uniform(0, 5)], cov=np.eye(4)*2)
            ber.state.predict()
            # glob_hyp.mb_lst.append(copy.deepcopy(ber))
            meas_glob_hyp.mb_lst.append(copy.deepcopy(ber))
        
        # exit(0)
        self.glob_hyp_lst.append(glob_hyp)
        self.glob_hyp_lst.append(meas_glob_hyp)


    def plot_tracks(self, gt_tracks = None):

        self.fig, self.ax = plt.subplots(figsize=(6,6))

        traj_lst = []
        meas_lst = []
        clut_lst = []
        
        if gt_tracks is not None:
            traj_lst = gt_tracks[0]
            meas_lst = gt_tracks[1]
            clut_lst = gt_tracks[2]

        for traj in traj_lst:
            traj = np.asarray(traj)
            self.ax.plot(traj[:, 0], traj[:, 1], marker='.', ls='--', markersize=10)
        
        # each first idx in meas_lst tells us about the timestep - now we have 25 timesteps
        for meas_idx, meas in enumerate(meas_lst):
            meas = np.asarray(meas).squeeze()
            # print(f"{meas_idx} -- ", meas)
            try:
                plt.scatter(meas[:, 0], meas[:, 1], marker='*')
            except:
                plt.scatter(meas[0], meas[1], marker='*')
            # if(len(meas) != 0):
            #     plt.scatter(meas[0], meas[1], marker='*')

        # for clutter in clut_lst:
        #     clutter = np.asarray(clutter)
        #     self.ax.scatter(clutter[:, 0], clutter[:, 1], marker='+')

        # plt.show()
        x_coords = [ber.state.x[0] for hyp in self.glob_hyp_lst for ber in hyp.mb_lst]
        y_coords = [ber.state.x[2] for hyp in self.glob_hyp_lst for ber in hyp.mb_lst]

        self.ax.scatter(x_coords, y_coords, marker='*', color='b')
        for hyp in self.glob_hyp_lst:
            for ber in hyp.mb_lst:
                self.ax.add_patch(self.get_confidence_ellipse(mu=ber.state.x, P= ber.state.P[np.ix_([0, 2], [0, 2])]))
                self.ax.annotate(ber.id, (ber.state.x[0], ber.state.x[2]), xytext=(1, 1), textcoords='offset points',ha='left',va='bottom')
        self.ax.axis('equal')
        self.ax.grid()
        # self.ax.set_xlim(-50., 50.)
        # self.ax.set_ylim(-50., 50.) 
        plt.show()

    def get_confidence_ellipse(self, mu = None, P = None):
        # print(f"Mu : {mu},\nCOV : {P}")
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

traj_GT = GT()
traj_GT.generate_traj()
traj_GT.generate_measurements()
# traj_GT.plot_gt()
traj_lst, meas_lst, clut_lst = traj_GT.return_traj_data()

test = MBM()
test.init_bernoulli(traj_lst, meas_lst, clut_lst)
# test.plot_tracks()
# exit(0)

print(len(meas_lst), len(clut_lst))

for i, (meas, clut) in enumerate(zip(meas_lst, clut_lst)):
    test.predict_mbm()
    # meas and clut is of type list
    # test.plot_tracks()
    observations = meas + clut # extend the two lists

    # if(i>1):
        # pass the observations to the update step
    test.update_mbm(z=observations)
    
    test.plot_tracks(gt_tracks=[traj_lst, meas_lst, clut_lst])
    
    # if(i==3):
    # exit(0)

"""
TODO:
perform the prediction for the single trakc
perform the update [misdetection hyp, detection hyp, murty's algo, pruning]
"""
# test.predict_mbm()
# test.plot_tracks()
# test.update_mbm(z=[2., 8.])
# test.update_mbm(z=[200., 800.])
# test.plot_tracks()

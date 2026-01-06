"""
Exercise P1: Scalar Toy PHD

Setup

    1D state space x ∈ [-10, 10], discretize into N=100 grid points x_i

    Represent PHD v as array v[i] ≈ v(x_i)

    Motion: x_{k+1} = x_k + w_k, w_k ∼ N(0, q=0.1)

    Measurements z ∈ [-10, 10], p_D=0.9, clutter Poisson λ_c=5 uniform over grid

    Birth: uniform over [-2,2] with total weight 0.1/step, p_S=0.95
"""
import numpy as np
import matplotlib.pyplot as plt
import random



"""
1. Implement prediction: convolve v with N(0,q) kernel (use FFT), scale by p_S, add birth

"""

# Target 1 at x=-3, Target 2 at x=+3 (position only, no velocity yet)
# Two gaussians : V_0 = N(x; -3.0, 0.5**2) + N(x; 3.0, 0.5**2); currently each are weighted 1.0 equally



class PHD:
    def __init__(self):
        self.x = np.linspace(start=-40, stop=40, num=10000)
        self.w = np.ones(2) # intiwl weights are set to 1
        self.lamb_c = 5     # clutter intensity
        self.P_D = 0.9      # probability of detection
        self.P_S = 0.95     # probability of survival
        self.sigma_init = 0.5  # initial uncertainty
        self.sigma_z = 0.25 # Measurement uncertainity
        self.sigma_q = np.sqrt(0.1)
        self.dx = self.x[1] - self.x[0]

        self.V_k = 0.     # PHD at time instant-k
        self.init_means = None

        # Propagation model noise step
        self.w_k = 0.

        self.prediceted_PHD = 0.
        self.posterior_PHD = 0.

        # plotting attributes\  
        plt.ion()                                      #  interactive mode
        self.fig, self.ax = plt.subplots(figsize=(8,4))     #  one window forever
        
    def initialise_PHD(self, input_lst):
        self.init_means = input_lst
     
        # iterate over the list and initilaize the targets at the given location
        for mean in self.init_means:
            self.V_k += (1/(self.sigma_init*np.sqrt(2*np.pi)))*np.exp(-0.5*((self.x-mean)/self.sigma_init)**2)

        # Area under the PHD curve should be 2 as there are 2 Gausians, 
        # which in turin is equal to the integration of PHD = Expected number of objects
        assert np.trapz(self.V_k, self.x) == len(input_lst), "wrong intialization strategy"

    def init_plot(self):
        
        self.ax.clear()
        self.ax.plot(self.x, self.V_k, label="Initial PHD", lw=3)

        for m in self.init_means:
            self.ax.axvline(m, color='r', linestyle="--", alpha=0.5)

        self.ax.set_title("Initial PHD")
        self.ax.legend()
        self.ax.grid(True)
        self.fig.canvas.draw()
        plt.pause(0.1)

    # predicted PHD = propagated PHD + birth PHD
    def prediction(self, sigma_q = np.sqrt(0.1)):
    ## propagated PHD
        # we need to propagate Motion: x_{k+1} = x_k + w_k, w_k ∼ N(0, q=0.1)
        # in our case x_k is a R.V and w_k is also a random var, x_{k+1} is sum of them
        # addition of 2 RV is equal to convolving their distributions
        self.w_k = (1/(sigma_q*np.sqrt(2*np.pi)))*np.exp(-0.5*((self.x-1)/(sigma_q))**2)
        convolution_result = np.convolve(self.V_k, self.w_k,mode='same') *self.dx
        propaged_V_k = convolution_result * self.P_S   # P_S refers to the probaility of survival here

    ## Birth PHD - uniform distribution [-2,2] weighted 0.1
        birth_phd = np.zeros(len(self.x))
        birth_density = 0.1/4
        birth_phd[(self.x>=-2) & (self.x<=2)] = birth_density

        self.prediceted_PHD = propaged_V_k + birth_phd
        self.V_k = self.prediceted_PHD
        print("Predicted mass : ", np.trapz(self.prediceted_PHD, self.x))

    def plot_prediction(self):
        
        self.ax.cla()
        self.ax.clear()
        self.ax.plot(self.x, self.V_k, label="Initial", lw=2)
        self.ax.plot(self.x, self.prediceted_PHD, label="Prediction", color='orange', lw=3)
        self.ax.set_title("Initial + Prediction")
        self.ax.legend()
        self.fig.canvas.draw()
        plt.pause(0.1)
        

    def update_with_meas(self, meas_lst, plot_meas=True):
        """
        3 steps
        """
        ## step-1: scale predicted_PHD = propaged_phd + birth by (1-P_D) to account for the missing detections
        updated_phd_1 = (1-self.P_D) * self.prediceted_PHD
        
        clutter_intensity = self.lamb_c / 20 # lamb_c/sensor_area(in this case between [-10, 10])
        updated_phd = np.zeros_like(self.x)

        ## step-2: use measurement likelihood to estimate the second part of the posterior PHD
        for z in meas_lst:
            # Measurement likilihood
            g_z_x = np.exp(-0.5*((self.x-z)/self.sigma_z)**2)/(self.sigma_z*np.sqrt(2*np.pi))
            
            if(plot_meas):
                # plot the incoming measurements
                self.ax.plot(self.x, g_z_x, label="Measurement", color='r', ls='--')

            # Posterior running sum
            num = self.P_D * g_z_x * self.prediceted_PHD
            den = clutter_intensity + np.trapz(num, self.x)
            updated_phd += num/den

        ## step-3: combine both the missed detection likelihood and the updated likelihood by measurement
        self.posterior_PHD = updated_phd_1 + updated_phd
        self.fig.canvas.draw()
        print("Final number of objects : ", np.trapz(self.posterior_PHD, self.x))
    def plot_posterior(self):

        self.ax.plot(self.x, self.posterior_PHD, label="Posterior", color='green', lw=2)
        self.ax.set_title("Prediction + Measurements + Posterior")
        self.ax.legend()
        plt.grid()
        self.fig.canvas.draw()
        # plt.show()  # block here

phd_test = PHD()
phd_test.initialise_PHD([-3., 3.]) # generate to targets at the given mean
phd_test.init_plot()
phd_test.prediction()
phd_test.plot_prediction()
phd_test.update_with_meas(meas_lst=[-3.5, 3.2, 0.])
phd_test.plot_posterior()

meas_lst=[-3.5, 3.2, 0.]
for _ in range(20):
    phd_test.prediction()
    phd_test.plot_prediction()
    meas_lst = np.array(np.asarray(meas_lst) + np.asarray([1.0, 1.0, 0.])).tolist()
    print("input measuremetn : ", meas_lst)
    phd_test.update_with_meas(meas_lst, plot_meas = True)
    phd_test.plot_posterior()
    plt.waitforbuttonpress()


plt.ioff()
plt.show()

"""
Ready for conceptual questions:

    P1.1: ∫_S v(x) dx = ?
    Ans: Number of objects present under the updated or curretn integrnd PHD

    Expected number of targets in region S. The integral gives the expected count, not the actual count (which is random).


    P1.2: p_D=0.1, λ_c=20 → peak behavior?
    Ans: posterior PDF is equal to the predicted PDF almost all the time
    (1-p_D)=0.9 undetected term dominates. High clutter → detection terms num/den very small (large den). Posterior ≈ 0.9 × predicted PHD, peaks barely sharpen/move.


    P1.3: Why multiple peaks without discrete tracks?
    Ans: Didnot get the question

    v_k(x) = sum of many terms: survivals + births + detections
    Each term creates its own Gaussian peak
    Peaks coexist via superposition (just add them up)
    No track labels, just expected density peaks.

"""

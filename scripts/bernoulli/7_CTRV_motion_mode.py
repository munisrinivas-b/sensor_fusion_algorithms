"""
2. Constant-turn-rate (CTRV) motion model (nonlinear)

Now move to a nonlinear model you’ll eventually need an EKF/UKF for.

State: xk=[px,py,v,θ,ω]T
where v is speed, θ heading, ω turn rate.

Discrete-time propagation (CTRV):
pxk+1=pxk+vkωk(sin⁡(θk+ωkΔt)−sin⁡(θk)),pyk+1=pyk+vkωk(−cos⁡(θk+ωkΔt)+cos⁡(θk)),vk+1=vk,θk+1=θk+ωkΔt,ωk+1=ωk,
pxk+1pyk+1vk+1θk+1ωk+1=pxk+ωkvk(sin(θk+ωkΔt)−sin(θk)),=pyk+ωkvk(−cos(θk+ωkΔt)+cos(θk)),=vk,=θk+ωkΔt,=ωk,

with appropriate limits when ω→0.
Exercise 2.1 – Implement CTRV propagation

Task:

    Implement a function step_ctrv(x, dt, process_noise):

        Handles both ω≠0ω=0 and ω≈0ω≈0 (turning vs straight).

        Adds Gaussian noise on acceleration/turn rate.

    Simulate a car moving in a circle (e.g. v=10v=10 m/s, ω=π/20ω=π/20 rad/s) for 200 steps.

    Plot trajectory px,pypx,py.

"""

# detailed motion model when omege = 0 and omega != 0
# Since this is a nonlinear model, 
## a. The state can't be propagated using the matrix multiplication, we need to go by equations
## b. Where as the covariances can be propagated by linearizing the motion model i.e, Jacobian F = df/dx

import numpy as np
import matplotlib.pyplot as plt

NUM_STEPS = 350

def simulation(num_steps = NUM_STEPS):
    x = np.asarray([0, 0, 10, 0, np.pi/20]).T # x, y, v, theta, omega
    dt = 0.1
    traj = []
    for i in range(num_steps):
        x_ = x[0]
        y_ = x[1]
        v_ = x[2]
        theta_ = x[3]
        omega_ = x[4]
        
        if omega_ < 1e-3:
            x_ += v_*np.cos(theta_)*dt
            y_ += v_*np.sin(theta_)*dt
        else:
            x_ += (v_/omega_)*(np.sin(theta_ + omega_*dt) - np.sin(theta_))
            y_ += (v_/omega_)*(-np.cos(theta_ + omega_*dt) + np.cos(theta_))

        theta_ += omega_*dt

        x = np.asarray([x_, y_, v_, theta_, omega_]).T

        # print(np.asarray(x).shape)
        traj.append([x[0], x[1]])
    return traj

traj_lst = simulation()
traj_arr = np.asarray(traj_lst)
print(traj_arr.shape)

# for i in range(traj_arr.shape[0]):
plt.plot(traj_arr[:, 0], traj_arr[:, 1])

plt.xlabel("x [m]")
plt.ylabel("y [m]")
plt.title("Constant Turn Rate and Velocity (CTRV) Trajectory")
plt.axis("equal")
plt.show()

"""
Conceptual questions:

    1. Why is CTRV motion model nonlinear?
    Ans:  Due to the presence of the sin terms and the division of v/w.

    Correct and concise. The key nonlinearities are:
    Trigonometric functions of state variables: sin⁡(θ+ωΔt)sin(θ+ωΔt)
    State-dependent division: v/ω


    2. Why does PMBM often assume linear models (e.g. constant velocity) or approximate CTRV via EKF/UKF?
    Ans: Kalman filter operates with the linear models, for the non linear models we need to linearize
    
    
    Correct intuition. More precisely:

    Linear PMBM requires xk+1=Fxkxk+1=Fxk (constant FF) and zk=Hxkzk=Hxk.

    CTRV has state-dependent f(x)f(x) → EKF-PMBM where:

        Propagate mean nonlinearly: xk+1∣k=f(xk∣k)xk+1∣k=f(xk∣k)

        Linearize locally: Fk=∂f/∂x∣xk+1∣kFk=∂f/∂x∣xk+1∣k

        Covariance update uses time-varying FkFk: Pk+1∣k=FkPkFkT+QPk+1∣k=FkPkFkT+Q


    3. In a multi‑model PMBM (MM‑TPMBM), how would you combine CV and CTRV models?
    Ans: Didnot know the concept


"""
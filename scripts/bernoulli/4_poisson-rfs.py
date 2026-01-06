# Good notes on poissos point process
# https://hpaulkeeler.com/wp-content/uploads/2018/08/PoissonPointProcess.pdf
# regarding the time-interval between events as exponential
# https://stats.stackexchange.com/questions/411018/poisson-distribution-why-does-time-between-events-follow-an-exponential-distrib

"""
4. Poisson process (1D time) & Poisson RFS

A Poisson RFS on a space S has random cardinality N∼Poisson(λ), and given N, 
points are i.i.d. from spatial pdf s(x).
​
Coding exercises

Exercise 4.1 – Simple 1D Poisson process (time)

Simulate events on [0,T] with rate λ.
lam=0.2, T=100.0
"""

import numpy as np
import matplotlib.pyplot as plt

NUM_SIM = 20_000
rand_card_lst = []
times_lst = []
dt_lst = [] # delta time, time differences

def poisson_sample(lamb = 0.2, time = 100):
    # Note that the lamb = 0.2 is a rate, time = 1000
    # mean = lambda * time = 200

    # sample cardinality from the poisson PD
    random_cardinality = np.random.poisson(lam=lamb*time) # this random cardinality is drawn the possion distribution
    
    # sample event times
    times = np.random.uniform(low=0, high=time, size=random_cardinality)

    return random_cardinality, np.sort(times)

for _ in range(NUM_SIM):
    random_cardinality, times = poisson_sample()
    rand_card_lst.append(random_cardinality)
    times_lst.extend(times)
    dt_lst.extend(np.diff(times))

print(f"Mean of the cardinality : E[|X|] = {np.asarray(rand_card_lst).mean()}")
print(f"Varaince of the cardinality : Var[|X|] = {np.asarray(rand_card_lst).var()}")

# Create a figure with 1 row and 2 columns of subplots
fig, axs = plt.subplots(nrows=1, ncols=2, figsize=(10, 4))

arr = np.asarray(times_lst).shape
axs[0].hist(np.asarray(times_lst).flatten(), bins=100, color='skyblue', edgecolor='black', density = True)
axs[0].set_title('Histogram of time events')
axs[0].set_xlabel('event times')
axs[0].set_ylabel('Frequency (Count)')

"""
Exercise 4.2 – Inter-arrival times

Task:

    For many runs, collect inter-arrival times Δt and verify they look exponential.
"""
deltas = np.asarray(dt_lst)
rate = 0.2  # for a homogeneous Poisson process
x = np.linspace(0, deltas.max(), 200)
pdf = rate * np.exp(-rate * x)
axs[1].hist(np.asarray(dt_lst).flatten(), bins=100, color='skyblue', edgecolor='black',density = True)
axs[1].plot(x, pdf, 'r-', linewidth=2)
axs[1].set_title('Histogram of diffrence in time events')
axs[1].set_xlabel('difference between successive event times')
axs[1].set_ylabel('Frequency (Count)')

plt.tight_layout()
plt.show()

"""
Conceptual questions:

    1. For a Poisson process with rate λ, what are:

        a. E[N] on [0,T]?
        Ans: here N represents the cardinatelity that has been drawn from the possion distribution with rate 0.2 and time interval 100
            => E[N] = lambda*T = 20
 
        b. Distribution of inter-arrival times?
        Ans: Exponentail (but i am not clear how it is)
            # https://www.math.uchicago.edu/~may/VIGRE/VIGRE2010/REUPapers/Mcquighan.pdf
            # https://hpaulkeeler.com/wp-content/uploads/2018/08/PoissonPointProcess.pdf - in detail
            # [optional]  https://m1r.zakvarty.com/02-simulation

    2. Why is Poisson RFS a good model for clutter or undetected targets in PMBM?
    Ans: Poisson RFS anticipates number of clutters present using the clutter rate(lambda) and the specified time interval(T),
        where each interval (0,T) is disjoint and independent to each other.

        GPT Ans:


    Clutter (false alarms) is often spatially and temporally random:

        The number of clutter points in any region is random.

        Counts in disjoint regions are approximately independent.

    A Poisson RFS models exactly this:

        N∼Poisson(λ∣A∣)N∼Poisson(λ∣A∣) in a region AA.

        Given NN, clutter locations are i.i.d. from some spatial pdf (e.g. uniform over FOV).

    For undetected targets in PMBM:

        The PPP part represents “potential targets that have not yet generated a detection.”

        The Poisson intensity encodes where/how many such undetected objects are expected.

"""
"""
Docstring for scripts.bernoulli.multi-bernoulli
"""
"""
2. Multi-Bernoulli process (finite independent Bernoullis)

A multi-Bernoulli RFS is the union of independent Bernoulli RFSs {X1,…,XM}.

Coding exercises

Exercise 2.1 – Sample a Multi-Bernoulli RFS

Assume M=3 potential objects, with:

    r=[0.9,0.5,0.2]
    means = [0, 5, 10] with STD of 1.0
    Conditional states Gaussian with different means.

    Task:

    A . Compute the theoretical pmf of ∣X∣∣X∣ using all subsets of {1,2,3}{1,2,3}.
    B. Compare to Monte Carlo estimates.

"""

import numpy as np

def multi_bernoulli_rfs(mean, std, r):
    """
    Docstring for multi_bernoulli_rfs
    
    :param mean: Normal distribution means
    :param std: Normal dist SD's
    :param r: existence probabilities
    """
    X = set()

    # for each of the existential probabillity, check for it's existence and add it to the set appropriately
    for i in range(3):
        if np.random.rand() < r[i]:
            X.add(np.random.normal(loc=mean[i], scale=std[i]))

    return X

samples = []
cardinality = []
NUM_SIMS = 20_000

for _ in range(NUM_SIMS):
    sample = multi_bernoulli_rfs(mean=[0., 5., 10.], std=[1., 1., 1.], r=[0.9, 0.5, 0.2])
    samples.append(sample)
    cardinality.append(len(sample))

# for the above experiment, X can take 0,1,2,3 values when sampled using differnt existential probabilities
card_arr = np.asarray(cardinality)
zero_card =  (card_arr==0).sum()
one_card =   (card_arr==1).sum()
two_card =   (card_arr==2).sum()
three_card = (card_arr==3).sum()

print(f"P(|X| = 0) = {zero_card/NUM_SIMS}")
print(f"P(|X| = 1) = {one_card/NUM_SIMS}")
print(f"P(|X| = 2) = {two_card/NUM_SIMS}")
print(f"P(|X| = 3) = {three_card/NUM_SIMS}")

'''
Theroretical computation:
| Subset | Objects present | ∣X∣ | Probability |
| ∅ | none | 0 | (1−0.9)(1−0.5)(1−0.2)=0.04 |
| {1} | 1 | 1 | 0.9(0.5)(0.8)=0.36 |
| {2} | 2 | 1 | 0.1(0.5)(0.8)=0.04 |
| {3} | 3 | 1 | 0.1(0.5)(0.2)=0.01 |
| {1,2} | 1,2 | 2 | 0.9(0.5)(0.8)=0.36 |
| {1,3} | 1,3 | 2 | 0.9(0.5)(0.2)=0.09 |
| {2,3} | 2,3 | 2 | 0.1(0.5)(0.2)=0.01 |
| {1,2,3} | all | 3 | 0.9(0.5)(0.2)=0.09 |
'''

print(f"Theoreotical E[|X]: {np.asarray([0.9, 0.5, 0.2]).sum()}") ## Expectation of individual Binomial RV's E[B_1] + E[B_2] + E[B_3] = r[0] + r[1] + r[2]
print(f"Montecarlo : E[|X] : {(one_card/NUM_SIMS) + 2*(two_card/NUM_SIMS) + 3*(three_card/NUM_SIMS)}")
print(f"Montecarlo E[|X|] : {card_arr.mean()}")

"""
Conceptual questions:

    1. How does ∣X∣ distribute in terms of the ri?
    Ans:  

    
    2. What happens if all ri=1?
    Ans:  Then p(|X| = 3) = 1, rest all probabilites are zero


    3. Why is multi-Bernoulli a natural model for “a fixed list of hypothesized tracks” in tracking?
    Ans: Each track can appear with a probability of "r" and disappear with a probability of "(1-r)"


    A Multi-Bernoulli RFS is a probabilistic list of tracks, where each track independently exists or not.
"""

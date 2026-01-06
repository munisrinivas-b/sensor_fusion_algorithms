"""
Docstring for scripts.bernoulli.bernoulli
Exercise 1.1 – Sample a Bernoulli RFS in 1D

Task:

    Let existence probability r=0.7r=0.7.

    If it exists, sample position x∼N(0,1).

    Run 10 000 trials and estimate:

        Probability that the set is empty

        Mean and variance of x conditioned on existence.

"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm

def sample_bernoulli(mean=0, var=1, existential_prob=0.5):
    X = set()
    if np.random.rand() < existential_prob:
        X.add(np.random.normal(loc=mean, scale=var))

    return X # return an empty set if ihe existence prob condition donot meet
    
NUM_TRIALS = 10000
zero_cnt = 0
samples = []
cardinality = []

for _ in range(NUM_TRIALS):
    sample_val = sample_bernoulli(existential_prob=0.7)
    
    cardinality.append(len(sample_val))

    if len(sample_val) == 0:
        zero_cnt += 1
    elif len(sample_val) == 1:
        samples.append(sample_val.pop())

print(f"Total zero counts : {zero_cnt}\nEmpty set prob : {zero_cnt/NUM_TRIALS}")
# when the threshold crosses the existential probability, a sample is drawn from the
# normal distribution with mean = 0, variance = 1, hence the drawn samples mean and var should be of 0 and 1.
print(f"Conditional mean on existence : {np.asarray(samples).mean()}")
print(f"Conditional var on existence : {np.asarray(samples).var()}")

"""
Exercise 1.2 – Visualization of existence

Task:

    Plot a histogram of the cardinality (0 or 1) across trials.

    Plot the empirical pdf of x when it exists and compare to N(0,1).
"""

# Create a figure with 1 row and 2 columns of subplots
fig, axs = plt.subplots(nrows=1, ncols=2, figsize=(10, 4))

axs[0].hist(np.asarray(cardinality), bins=2, color='skyblue', edgecolor='black')
axs[0].set_title('Histogram of Cardinality')
axs[0].set_xlabel('Cardinality')
axs[0].set_ylabel('Frequency (Count)')

# Plotting emperical PDF of drawn samples with the actual pdf
x = np.linspace(start=-5, stop=5, num=5*NUM_TRIALS)
y = norm.pdf(x, loc=0, scale = 1)
axs[1].plot(x, y, color='blue', linewidth=2)
axs[1].hist(np.asarray(samples), bins=100, color='red', edgecolor='black', density=True)


plt.tight_layout()
plt.show()


"""

Conceptual questions:

    1. In a Bernoulli RFS, what are the only possible cardinalities?
    Answer: 0 if the set is empty, 1 if the sample drawn is above the existential probab


        More precise wording:

            P(∣X∣=1)=r (object exists)

            P(∣X∣=0)=1−r (no object)



    2. How does increasing r affect:

        a. P(empty set)
        Ans: decreases, P(∣X∣=0)=1−r. Increasing r decreases this linearly.

        b. The mean of the number of objects?
        Ans: I believe here we are referring to the mean of the cardinality, since the cardinatlity can be {0,1}
        with P(card = 0) = 3/10 and P(card = 1) = 7/10, mean = 0*0.3 + 1*0.7 = 0.7

    3. In the PMBM context, what is the role of a Bernoulli component?
    Ans: I donot know


    In PMBM, each Bernoulli component represents one potential tracked object with:

        Existence probability r

        State density p(x)

    The MBM (mixture of multi-Bernoulli) is a weighted collection of such hypotheses, each hypothesis being a set of Bernoulli components corresponding to one data-association scenario.
"""




"""
Docstring for scripts.bernoulli.multi-bernoulli-mixture
"""

"""
Exercise 3.1 – Sample from a finite MBM

Define two MB components (hypotheses):

    Hypothesis 1 (weight w1=0.6):

        r(1)=[0.9, 0.3]

        Means [0,5]

    Hypothesis 2 (weight w2=0.4):

        r(2)=[0.2, 0.8]

        Means [0,5]
"""

import numpy as np
import matplotlib.pyplot as plt

# create two hypothesis with corresponding values
Hypotheses = [
    {"w" : 0.6, "r" : [0.9, 0.3], "mu" : [0, 5]},
    {"w" : 0.4, "r" : [0.2, 0.8], "mu" : [0, 5]}
]


NUM_SIM = 20_000

hyp_0_cnt = 0
hyp_1_cnt = 0
card_lst = []

def sample_multi_bernoulli(hyp):
    r   = hyp["r"]
    mu  = hyp["mu"]

    X = set()
    # iterate throught the elements
    for i in range(len(r)):
        # check for the existence probabiliutes
        if np.random.rand() < r[i]:
            X.add(np.random.normal(loc=mu[i], scale=1.0))
    
    return X

for _ in range(NUM_SIM):
    hyp_selected = np.random.choice(a=len(Hypotheses), size=1, p=[hyp["w"] for hyp in Hypotheses])
    if(hyp_selected[0] == 0):
        hyp_0_cnt+=1
    else:
        hyp_1_cnt+=1

    sample = sample_multi_bernoulli(Hypotheses[hyp_selected.item()])
    card_lst.append(len(sample))

print(f"Hyp 0 selected for {hyp_0_cnt/NUM_SIM}")
print(f"Hyp 1 selected for {hyp_1_cnt/NUM_SIM}")
print(f"E[|X|] : {np.asarray(card_lst).mean()}")

"""
Theoreotical computation of E[|x|]

Hypotheseis-1
0 elemenets in the set-X 
prob = (1-0.9) (1-0.3) = 0.07

1 elemenets in the set-X (Picked either first one or the second one) 
prob = (0.9) (1-0.3) + (1-0.9) (0.3) = 0.66

2 elemenets in the set-X (Picked both first one or the second one) 
prob = (0.9) (0.3) = 0.27

-----------------
Hypotheseis-2
0 elemenets in the set-X 
prob = 0.16

1 elemenets in the set-X (Picked either first one or the second one) 
prob = 0.68

2 elemenets in the set-X (Picked both first one or the second one) 
prob = 0.16

-------------------------------------
Hypothesis 1 weights 0.6 and hyp-2 weights 0.4

|X|     0       1       2 
P(|X|)  0.106   0.668   0.226

E[|X|] = 1.12 : matching with the MC simulation
"""


"""
Note that here for every hypothesis we have different distribution for the |X|

For each hypothesis, estimate E[∣X∣∣hypothesis=h]
for hyp = 0:
E[|x| | hyp = 0] = 0*0.07 + 1*0.66 + 2*0.27 = 1.2
E[|x| | hyp = 1] = 0*0.16 + 1*0.68 + 2*0.16 = 1

E[|X|]  = p(hyp = 0) E[|x| | hyp = 0] +  p(hyp = 1) E[|x| | hyp = 1]
        = 0.6 * 1.2 + 0.4 * 1
        = 1.12
"""


"""
Conceptual questions:

    What does a mixture over multi-Bernoulli components represent in tracking?
    (Hint: multiple data association hypotheses.)
    A: Each mixture represents a different hypothesis with corresponsing weightages
    GPT ans:
    Good, but can be a bit sharper:

    Each MB component corresponds to one global data-association hypothesis (who generated which measurement).

    The mixture weights are the posterior probabilities of these hypotheses.

    So an MBM represents “a weighted set of alternative explanations for the current measurements.”

​

    Why does PMBM = PPP + MBM?
    A: not yet covered, but I think MBM corresponds to the multiple hypothesis for the object detections
    GPT ans:
    PPP part: models the undetected/never-detected targets as a Poisson point process (random number of potential objects with only intensity information).

    MBM part: models the detected/track-maintained targets, where each Bernoulli corresponds to a track, and multiple MB components correspond to different association histories.

    Hence PMBM = PPP (undetected) + MBM (detected with multiple hypotheses).


    In PMBM implementation, which part corresponds to “undetected targets” and which to “tracked targets”?
    Ans: Not yet covered

    Fill it with:
    Undetected targets → Poisson Point Process (PPP) intensity component.

    Tracked/detected targets → Multi‑Bernoulli Mixture (MBM) components (each Bernoulli = one track hypothesis).

    This is exactly how PMBM is structured in the standard derivations
"""
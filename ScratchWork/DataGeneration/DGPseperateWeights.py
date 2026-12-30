# Thanks Claude
import torch
import numpy as np
rng = np.random.default_rng(seed=40)
torch.manual_seed(212)

# --------------------- Parameters --------------------- #
K    = 5     # number of factors
N    = 21    # units (1 treated + N-1 controls)
T    = 7     # time periods
S    = 1000   # number of datasets to generate
M    = 10    # number of outcomes
mu_0 = 1.0   # mean for mu_jk; positive ensures positive within-unit correlation
# -----------------------------------------------------

# --------------------- True Weights -----------------
def generate_gamma_true(M):
    # One independent simplex draw per outcome: shape (M, N-1)
    w = rng.exponential(1, size=(M, N-1))
    return torch.tensor(w / w.sum(axis=1, keepdims=True), dtype=torch.float64)  # (M, N-1)                            # (N-1,)
# ----------------------------------------------------

# --------------------- Factors ---------------------
def generate_factors():
    return rng.normal(0, 1, size=(T, K))                    # (T, K)
# ---------------------------------------------------

# --------------------- Loadings ---------------------
def generate_loadings(M, gamma_true):
    # gamma_true: (M, N-1) — independent simplex weights per outcome
    mu = rng.normal(mu_0, 1, size=(M, K))                   # (M, K)

    # Control loadings: lambda_control[i, j, k] ~ N(mu[j,k], 1)
    Lambda_control = rng.normal(mu, 1, size=(N-1, M, K))    # (N-1, M, K)

    # Treated loading for outcome j is the gamma*(j)-weighted sum of control
    # loadings for outcome j — one loop per outcome, mirrors original style
    lambda_treated = np.stack([
        sum(gamma_true[j, i].item() * Lambda_control[i, j, :]
            for i in range(N-1))
        for j in range(M)
    ])                                                       # (M, K)

    return lambda_treated, Lambda_control
# ----------------------------------------------------

# --------------------- Outcomes ---------------------
def generate_outcomes(lambda_treated, Lambda_control, f):
    # just puts all the loadings together into a single array.
    # Slices along the first axis are unit i's (M, K) loading matrix
    Lambda_all = np.concatenate([lambda_treated[None], Lambda_control], axis=0)  # (N, M, K)

    outcomes = []
    for i in range(N):
        # the i-th slice - which is the loadings of unit i!
        lambda_i = Lambda_all[i]                             # (M, K)
        # outcomes_i is the matrix of outcomes for unit i.
        # Entries are collections of outcomes at time period t
        outcomes_i = [
            # each outcome j loads on the K factors: sum_k lambda_ijk * f_tk
            lambda_i @ f[t] + rng.normal(0, 1, size=M)       # y_ijt = sum_k lambda_ijk*f_tk + eps_ijt
            for t in range(T)
        ]
        outcomes.append(outcomes_i)
    return np.array(outcomes)                                # (N, T, M)
# ----------------------------------------------------

# --------------------- Reshape (unchanged) ----------
def reshape_data(outcomes):
    # entries are still time periods. (All outcomes) 
    treated = torch.tensor(outcomes[0])                     # (T, M)
    # first entry is outcomes for first control unit
    # within that entry, the first element is the outcomes at time 0.
    control = torch.tensor(outcomes[1:])                    # (N-1, T, M)

    # just a different shape
    # the list of treated outcomes is now (M,1) for each time point t.
    treated_outcomes_list = [
        treated[t, :].unsqueeze(1) for t in range(T)       # (M, 1) per t
    ]
    control_outcomes_list = [
        control[:, t, :].T for t in range(T)               # (M, N-1) per t
    ]
    return treated_outcomes_list, control_outcomes_list
# ----------------------------------------------------

# --------------------- Generate Data ----------------
def generate_data(M, gamma_true):
    f = generate_factors()
    lambda_treated, Lambda_control = generate_loadings(M, gamma_true)
    return reshape_data(generate_outcomes(lambda_treated, Lambda_control, f))

def make_data_dict(S=S, M=M):
    # gamma_true_list: (S, M, N-1) — per-outcome weights for each dataset
    gamma_true_list = torch.stack([generate_gamma_true(M) for _ in range(S)])   # (S, M, N-1)
    data_dict = {s: generate_data(M, gamma_true_list[s]) for s in range(S)}
    return data_dict, gamma_true_list

if __name__ == "__main__":
    data_dict, gamma_true = make_data_dict()
    torch.save((data_dict, gamma_true), 
               "/Users/jseid1/LearnQMethod/ScratchWork/data_dict_seperate_weights.pt")
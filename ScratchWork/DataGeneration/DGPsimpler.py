# Thanks Claude
import torch
import numpy as np
rng = np.random.default_rng(seed=40)
torch.manual_seed(212)

# --------------------- Parameters --------------------- #
K    = 1     # single factor
N    = 10    # units (1 treated + N-1 controls)
T    = 7     # time periods
S    = 100   # number of datasets to generate
m    = 10    # number of outcomes
mu_0 = 1.0   # prior mean for mu_j; positive ensures positive within-unit correlation
# -----------------------------------------------------

# --------------------- True Weights -----------------
def generate_gamma_true():
    # Draw gamma* uniformly from the simplex via normalised exponentials
    w = rng.exponential(1, size=N-1)
    return torch.tensor(w / w.sum(), dtype=torch.float64)                                     # (N-1,)
# ----------------------------------------------------

# --------------------- Factors ---------------------
def generate_factors():
    return rng.normal(0, 1, size=T)                         # (T,)
# ---------------------------------------------------

# --------------------- Loadings ---------------------
def generate_loadings(m, gamma_true):
    # Outcome-level means shared across all units: mu_j ~ N(mu_0, 1)
    mu = rng.normal(mu_0, 1, size=m)                        # (M,)

    # Control loadings drawn hierarchically: lambda_ij ~ N(mu_j, 1)
    Lambda_control = rng.normal(mu, 1, size=(N-1, m))       # (N-1, M)

    # Treated loadings: exact linear combination of control loadings
    # This guarantees gamma* is the true solution by construction
    lambda_treated = gamma_true.numpy() @ Lambda_control             # (M,)

    return lambda_treated, Lambda_control
# ----------------------------------------------------

# --------------------- Outcomes ---------------------
def generate_outcomes(lambda_treated, Lambda_control, f):
    # just puts all the loadings together into a single array.
    # Rows of this array are unit i's loadings
    Lambda_all = np.vstack([lambda_treated, Lambda_control]) # (N, M)

    outcomes = []
    for i in range(N):
        # the i-th row - which is the loadings of unit i!
        lambda_i = Lambda_all[i]                             # (M,)
        # outcomes_i is the matrix of outcomes for unit i = 0.
        # Entries are collections of outcomes at time period t 
        outcomes_i = [
            # multiply each loading by the same scalar factor.
            lambda_i * f[t] + rng.normal(0, 1, size=m)      # y_ijt = lambda_ij*f_t + eps_ijt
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
def generate_data(m, gamma_true):
    f = generate_factors()
    lambda_treated, Lambda_control = generate_loadings(m, gamma_true)
    return reshape_data(generate_outcomes(lambda_treated, Lambda_control, f))

def make_data_dict(S=S, m=m):
    # gamma* is fixed across all S datasets — the Monte Carlo averages over
    # draws of loadings and factors, not over different true parameters
    gamma_true = generate_gamma_true()
    data_dict  = {s: generate_data(m, gamma_true) for s in range(S)}
    return data_dict, gamma_true

if __name__ == "__main__":
    data_dict, gamma_true = make_data_dict()
    torch.save((data_dict, gamma_true), 
               "/Users/jseid1/LearnQMethod/ScratchWork/data_dict_simpler.pt")
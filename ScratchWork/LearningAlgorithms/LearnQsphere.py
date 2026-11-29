
from Helpers.sphere import secular_equation, positive_root, get_SCM
import torch
import numpy as np

def learnQsphere(A,b):
    # compute the rank of A and get its SVD
    R = (torch.linalg.matrix_rank(A)).item()
    U, S, Vh = torch.linalg.svd(A, full_matrices=True)
    b_tilde = U.T @ b

    # get the 2-norm of the SCM solution
    w_hat = get_SCM(A, b)
    # return the squared norm, ie ||x||_2^2
    SCM_norm2 = np.linalg.norm(w_hat, ord=2)**2
    print("SCM norm2: ", SCM_norm2)

    # if the unconstrained optimizer is feasible, use it
    beta_OLS = torch.linalg.lstsq(A, b, rcond=None).solution
    OLS_norm2 = torch.linalg.norm(beta_OLS, ord=2) ** 2
    if (OLS_norm2 <= SCM_norm2):
        # return the OLS solution
        return sum([(b_tilde[r]/S[r]) * Vh.T[:,r] for r in range(R)])
    else: 
        # find a positive root of the secular equation
        l = positive_root(S, b_tilde, R, SCM_norm2)
        return sum([((S[r] * b_tilde[r])/(S[r]**2 + l)) * Vh.T[:,r] for r in range(R)])
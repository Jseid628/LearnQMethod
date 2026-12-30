
from Helpers.sphere import positive_root, get_SCM
import torch
import numpy as np

def LearnQsphere(A,b, r2 = None):
    # compute the rank of A and get its SVD
    R = (torch.linalg.matrix_rank(A)).item()
    U, Sig, Vh = torch.linalg.svd(A, full_matrices=True)
    b_tilde = U.T @ b

    if (r2 is None):
        # get the 2-norm of the SCM solution
        w_hat = get_SCM(A, b)
        # return the squared norm, ie ||x||_2^2
        SCM_norm2 = np.linalg.norm(w_hat, ord=2)**2
        norm_constraint = SCM_norm2
    else:
        norm_constraint = r2
        
    # if the unconstrained optimizer is feasible, use it
    beta_OLS = torch.linalg.lstsq(A, b, rcond=None).solution
    OLS_norm2 = torch.linalg.norm(beta_OLS, ord=2) ** 2
    if (OLS_norm2 <= norm_constraint):
        # return the OLS solution
        return sum([(b_tilde[r]/Sig[r]) * Vh.T[:,r] for r in range(R)])
    else: 
        # find a positive root of the secular equation
        l = positive_root(Sig, b_tilde, R, norm_constraint)
        return sum([((Sig[r] * b_tilde[r])/(Sig[r]**2 + l)) * Vh.T[:,r] for r in range(R)])
import torch
import numpy as np
from scipy.optimize import brentq
import cvxpy as cp

# The secular equation we need to solve
def secular_equation(l, Sigma, b, R, a2):
    return sum([((Sigma[r] * b[r])/(Sigma[r]**2 + l))**2 for r in range(R)]) - a2

def positive_root(Sigma, b, R, a2):
    # bounds for the root
    low = 0
    high = np.sqrt(sum((Sigma[r] * b[r])**2 for r in range(R)) / a2)
    return brentq(secular_equation, low, high, args=(Sigma, b, R, a2), xtol=1e-14, rtol=4 * np.finfo(float).eps)

def get_SCM(A, b):
    # compute the SCM solution
    w_var = cp.Variable(A.size()[1])
    discrepancy = cp.Minimize(cp.sum_squares(A @ w_var - b.numpy().reshape(-1)))
    constraints = [cp.sum(w_var) == 1, w_var >= 0]
    prob = cp.Problem(discrepancy, constraints)
    prob.solve()
    return w_var.value
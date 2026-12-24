"""Spin-free one-electron decoupling and even observables. Atomic units unless specified."""
import numpy as np


def scalar_decoupling(S,T,V,W,c):
    """Spin-free one-electron X2C in a common, linearly independent AO basis."""
    from scipy.linalg import eigh,block_diag
    n = len(S)
    K = T/(2*c*c)
    H = np.block([[V,T],[T,W/(4*c*c)-T]])
    e,U = eigh(H,block_diag(S,K),driver="gvd")
    if not e[n-1] < -c*c < e[n]:
        raise ValueError("Check separation of the electronic subspace")
    X = np.linalg.solve(U[:n,n:].T,U[n:,n:].T).T
    metric = S+X.T@K@X
    def power(A,p):
        w,v = eigh(A,driver="evd")
        if w.min()<=1.e-12:
            raise ValueError("Ill-conditioned metric")
        return (v*w**p)@v.T
    A = power(S,-.5)
    R = A@power(A@metric@A,-.5)@power(S,.5)
    return X,R,H,metric


def picture_even(X,R,large,small):
    """Pull a block diagonal operator back into the original AO metric."""
    return R.T@(large+X.T@small@X)@R

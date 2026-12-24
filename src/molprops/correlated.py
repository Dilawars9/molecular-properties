"""MP2 densities and determinant-space coupled-cluster adjoints. Atomic units unless specified."""
import numpy as np


def mp2_pairs(O,V,F,mol):
    """Real closed-shell semicanonical MP2 with fixed occupied and virtual spaces."""
    from pyscf import ao2mo
    from scipy.linalg import eigh
    eo,U = eigh(O.T@F@O,driver="evd")
    ev,W = eigh(V.T@F@V,driver="evd")
    o,v = O@U,V@W
    gaps = eo[:,None]-ev
    if gaps.max()>=-1.e-9:
        raise ValueError("Require separated occupied and virtual blocks")
    g = ao2mo.general(mol,(o,v,o,v),compact=False)
    g = g.reshape(len(eo),len(ev),len(eo),len(ev)).transpose(0,2,1,3)
    denominator = gaps[:,None,:,None]+gaps[None,:,None,:]
    t = g/denominator
    tau = 2*t-t.swapaxes(2,3)
    energy = np.einsum("ijab,ijab",tau,g)
    doo = -2*np.einsum("ikab,jkab->ij",t,tau,optimize=True)
    dvv = 2*np.einsum("ijac,ijbc->ab",t,tau,optimize=True)
    return energy,o@doo@o.T+v@dvv@v.T


def cluster_matrix(t1,t2):
    """Small real closed-shell CCSD excitation matrix in alpha-major determinant order."""
    from itertools import combinations
    from scipy.sparse import csr_matrix,kron,eye
    no,nv = t1.shape
    n = no+nv
    strings = sorted(sum(1<<i for i in occ) for occ in combinations(range(n),no))
    index = {s:i for i,s in enumerate(strings)}
    size = len(strings)
    if size**2>600:
        raise ValueError("Use a smaller demonstration space")
    identity = eye(size,format="csr")
    ops = []
    for i in range(no):
        for a in range(no,n):
            M = np.zeros((size,size))
            for j,s in enumerate(strings):
                if s&(1<<i) and not s&(1<<a):
                    between = s&((1<<a)-(1<<(i+1)))
                    M[index[s^(1<<i)^(1<<a)],j] = (-1)**between.bit_count()
            e = csr_matrix(M)
            ops.append(kron(e,identity,format="csr")+kron(identity,e,format="csr"))
    cluster = csr_matrix((size**2,size**2))
    g = t2.transpose(0,2,1,3).reshape(len(ops),-1)
    for p,op in enumerate(ops):
        cluster += t1.ravel()[p]*op
        for q,other in enumerate(ops):
            cluster += .5*g[p,q]*(op@other)
    ranks = np.array([(s>>no).bit_count() for s in strings])
    rank = (ranks[:,None]+ranks).ravel()
    return cluster,np.flatnonzero((rank==1)|(rank==2)),int(rank.max())


def similarity(H,T,degree):
    """Apply the finite exp(-T) H exp(T) polynomial to a determinant matrix."""
    def left(A,operator):
        result = A.copy()
        term = A
        for k in range(1,degree+1):
            term = (operator@term)/k
            result += term
        return result
    return left(left(H.T,T.T).T,-T)


def projected_adjoint(bar,indices):
    """At a converged pure-excitation root solve J^T lambda = -dE/dt."""
    J = bar[np.ix_(indices,indices)]-bar[0,0]*np.eye(len(indices))
    b = bar[0,indices]
    return J,np.linalg.solve(J.T,-b)

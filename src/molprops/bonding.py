"""Real-space densities, populations, charge models and topology. Atomic units unless specified."""
import numpy as np


def population_matrix(D,S,method):
    """One real spin or total density. The diagonal gives AO populations."""
    if method=="Mulliken":
        return D@S
    if method!="Löwdin":
        raise ValueError("Choose Mulliken or Löwdin")
    from scipy.linalg import eigh
    s,U = eigh(S,driver="evd")
    if s[0]<=1e-10*s[-1]:
        raise ValueError("Check linear dependence before assigning AO labels")
    root = (U*np.sqrt(s))@U.T
    return root@D@root


def group_map(labels):
    """Incidence matrix from AO rows to integer labels starting at zero."""
    labels = np.asarray(labels,int)
    if labels.ndim!=1 or labels.min()<0:
        raise ValueError("Expected a vector of nonnegative group labels")
    return np.eye(labels.max()+1)[labels]


def pair_indices(Da,Db,S,labels,method):
    """Spin-resolved Mayer (Mulliken) or Wiberg (Löwdin), real AO basis."""
    G = group_map(labels)
    T = [population_matrix(D,S,method) for D in (Da,Db)]
    full = 2*G.T@sum(t*t.T for t in T)@G
    return full-np.diag(np.diag(full))


def stock_weights(table,q):
    """table[atom, charge+1, point] for integer charges -1, 0 and +1."""
    q = np.asarray(q,float)
    if np.any(abs(q)>1) or table.shape[:2]!=(len(q),3):
        raise ValueError("Extend the ionic library, do not clip charges")
    i = np.arange(len(q))
    u = np.abs(q[:,None])
    pro = (1-u)*table[:,1]+u*table[i,1+np.sign(q).astype(int)]
    if np.any(pro<0):
        raise ValueError("Negative reference density")
    pro = pro+1.e-100
    return pro/pro.sum(axis=0)


def stock_iteration(Z,mass,table,tol=1e-8,limit=150):
    """Undamped Hirshfeld-I. mass[g] is quadrature weight times density."""
    q = np.zeros(len(Z))
    history = [q.copy()]
    for _ in range(limit):
        new = Z-stock_weights(table,q)@mass
        history.append(new.copy())
        if np.max(abs(new-q))<tol:
            return np.array(history)
        q = new
    raise RuntimeError("Stockholder charges did not converge")


def surface_points(R,radii,scale,count,phase=0.):
    """Exposed Fibonacci sphere samples. All lengths use the same units."""
    from scipy.spatial.distance import cdist
    r = scale*np.asarray(radii)
    j = np.arange(count)+.5
    z = 1-2*j/count
    t = np.pi*(3-np.sqrt(5))*j+phase
    xy = np.sqrt(1-z*z)
    unit = np.column_stack((xy*np.cos(t),xy*np.sin(t),z))
    p = (R[:,None,:]+r[:,None,None]*unit).reshape(-1,3)
    return p[np.all(cdist(p,R)>=r-1e-10,axis=1)]


def restrained_fit(A,V,C,target,heavy,a=0.,b=.1,tol=1e-10):
    """Equality-constrained fit with heavy-site hyperbolic restraints."""
    from scipy.linalg import null_space
    if a<0 or b<=0:
        raise ValueError("Nonnegative strength and positive smoothing required")
    p = np.linalg.lstsq(C,target,rcond=None)[0]
    if not np.allclose(C@p,target,rtol=0,atol=1e-10):
        raise ValueError("Inconsistent constraints")
    U = null_space(C)
    X = A/np.sqrt(len(V))
    y = V/np.sqrt(len(V))
    s = np.linalg.svd(X@U,compute_uv=False)
    q = p.copy()
    history = []
    for _ in range(500):
        w = a*np.asarray(heavy)/np.hypot(q,b)
        M = np.vstack([X,np.diag(np.sqrt(w))])
        rhs = np.r_[y,np.zeros(len(p))]-M@p
        z,_,rank,_ = np.linalg.lstsq(M@U,rhs,rcond=None)
        if rank<len(z):
            raise ValueError("Unresolved charge directions")
        q = p+U@z
        r = X@q-y
        history.append(.5*(r@r)+a*(heavy@(np.hypot(q,b)-b)))
        g = X.T@r+a*heavy*q/np.hypot(q,b)
        if np.linalg.norm(U.T@g)<tol:
            return q,s,np.array(history)
    raise RuntimeError("Constrained gradient still large")


def orbital_fields(ao,C):
    """Density, gradient and positive kinetic density for doubly occupied real MOs."""
    psi = ao[0]@C
    g = ao[1:4]@C
    rho = 2*np.einsum("gi,gi->g",psi,psi)
    grad = 4*np.einsum("xgi,gi->gx",g,psi)
    tau = np.einsum("xgi,xgi->g",g,g)
    return rho,grad,tau


def localization(rho,grad,tau,cutoff=5e-4):
    """Spin-paired ELF. Omitted points carry NaN to distinguish vacuum from zero."""
    if cutoff<=0:
        raise ValueError("Use a positive density cutoff")
    good = rho>=cutoff
    r = rho[good]
    tw = np.sum(grad[good]**2,axis=1)/(8*r)
    uniform = .3*(3*np.pi**2)**(2/3)*r**(5/3)
    values = np.full(len(rho),np.nan)
    values[good] = 1/(1+((tau[good]-tw)/uniform)**2)
    return values


def density_jet(mol,D,point):
    """Value, gradient and Cartesian Hessian for one real AO density, bohr."""
    from pyscf.dft.numint import eval_ao
    a = eval_ao(mol,np.array(point,float).reshape(1,3),deriv=2)[:,0]
    v,J = a[0],a[1:4]
    H = a[[[4,5,6],[5,7,8],[6,8,9]]]
    t = D@v
    return v@t,2*J@t,2*(H@t+J@D@J.T)


def density_stationary(jet,start,radius=.25,tol=1e-10,limit=60):
    """Local Newton search with a length cap. Verify the root after convergence."""
    x = np.array(start,float)
    for j in range(limit):
        rho,g,H = jet(x)
        w,V = np.linalg.eigh(H)
        if rho<1e-7 or min(abs(w))<1e-8:
            raise ValueError("Vacuum or nearly degenerate critical point")
        if np.linalg.norm(g)<tol:
            return x,rho,w,V,j
        d = np.linalg.solve(H,-g)
        x += d*min(1.,radius/np.linalg.norm(d))
    raise RuntimeError("No stationary point reached")


def ascent_paths(jet,x,w,V,centers,step=.025,stop=.12):
    """RK4 paths on both sides of a (3,-1) saddle. Stop near a nucleus."""
    if not (w[1]<0<w[2]) or step<=0 or stop<=step:
        raise ValueError("Check saddle signature and integration step")
    def tangent(p):
        g = jet(p)[1]
        norm = np.linalg.norm(g)
        if norm<1e-12:
            raise ValueError("Gradient too small to orient path")
        return g/norm
    result = []
    for sign in (-1,1):
        p = x+sign*1e-3*V[:,2]
        curve = [x,p]
        for _ in range(2000):
            d = np.linalg.norm(centers-p,axis=1)
            if min(d)<stop:
                result.append((int(d.argmin()),np.array(curve)))
                break
            k1 = tangent(p)
            k2 = tangent(p+step*k1/2)
            k3 = tangent(p+step*k2/2)
            k4 = tangent(p+step*k3)
            p = p+step*(k1+2*k2+2*k3+k4)/6
            curve.append(p)
        else:
            raise RuntimeError("Endpoint unresolved")
    return result

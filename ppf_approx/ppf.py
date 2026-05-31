import numpy as np
import mpmath as mp
import cmath as cm
import math
import scipy as sp
import warnings
from .lt_fptd import lt_fptd   
from .mfpt import mfpt   

def ppf(m_ord, n_ord, v, D, x0, r, tval, correction = True, verbose = False):
    """
    Perform the Pade-partial fraction approximation to invert a Laplace transform of the bounded and biased Brownian trajectory with stochastic resetting

    Parameters
    ----------
    m_ord : Integer
        Numerator order of the Pade approximation.
    n_ord : Integer
        Denominator order of the Pade approximation.
    v : Float
        Drift constant.
    D : Float
        Diffusion constant.
    x0 : Float
        Initial position. Must be from 0 <= x0 < 1.
    r : Float
        Resetting rate.
    tval : Array
        Range of time values at which the PPF will be performed. Single values are accepted.
    correction : Boolean, optional
        Determines whether the PPF will perform the correction steps or not. The default is True.

    Returns
    -------
    Array
        PPF-inverted FPT distribution.

    """
    #STEP 1: Pade Approximation
    #Compute for the m+n-th Taylor approximants
    # def lt_fpt(s):
    #     return float(lt_fptd(v,D,s,x0,r))
    lt_fpt = lambda s: lt_fptd(v, D, s, x0, r)
    g = np.array([float(mp.diff(lt_fpt, 0, i)/mp.fac(i)) for i in range(int(m_ord+n_ord+1))])
    
    #Solve for the numerator and denominator coefficients of the Pade approximation
    M = np.zeros((n_ord, n_ord))
    minus_m = []
    
    for ind1, i in enumerate(np.arange(m_ord+1, m_ord+n_ord+1)):
        j_bot = max(0, i-n_ord)
        
        row = np.zeros(n_ord)
        for ind2, j in enumerate(np.arange(j_bot, i+1)):
            if ind2 == 0:
                minus_m.append(g[j])
            else:
                row[ind2-1] = g[j]
        
        M[ind1] = row
        
    minus_m = -np.array(minus_m).T
    
    bud = np.linalg.solve(M , minus_m)
    #Denominator coefficients
    b = np.ones(n_ord+1)
    b[:n_ord] = np.flip(bud)
    #Numerator coefficients
    a = np.ones(m_ord+1)
    for i in range(m_ord+1):
        a[i] = np.sum([g[i-j]*b[j] for j in np.arange(0,i+1)])
    
    #STEP 2: Partial fraction decomposition
    #Partial fraction decomposition performed via residue theorem
    gammaj, alphaj, _ = sp.signal.residue(np.flip(a), np.flip(b), tol = 1e-30)
    
    realgammaj = []
    compgammaj = []
    
    realalphaj = []
    compalphaj = []
    
    unstable_alpha = []

    for i in range(n_ord):
        if np.real(alphaj[i])<0:
            if np.iscomplex(alphaj[i]):
                compgammaj.append(gammaj[i])
                compalphaj.append(alphaj[i])
            else:
                realgammaj.append(np.real(gammaj[i]))
                realalphaj.append(np.real(alphaj[i]))
        else:
            unstable_alpha.append(alphaj[i])
    if len(unstable_alpha)>0 and verbose:
        print(f"Dropping {len(unstable_alpha)} roots with Re(alpha)>0")
    real_rt_checker, real_mult = sp.signal.unique_roots(realalphaj, tol = 1e-30)
    
    phigammaj = []
    mgammaj = []
    sigmagammaj = []
    omegagammaj = []
    
    for i, num in enumerate(compgammaj):
        conjnum = np.conj(num)
        conjpairs = []
        for j in range(i+1, len(compgammaj)):
            if np.isclose(conjnum, compgammaj[j], atol = 1e-30):
                conjpairs.append(compgammaj[j])
                
                kgj, pgj = cm.polar(num)
                mgammaj.append(2*kgj)
                phigammaj.append(pgj)
                
                sigmagammaj.append(np.real(compalphaj[j]))
                omegagammaj.append(np.abs(np.imag(compalphaj[j])))
                
            if len(conjpairs) > 1:
                raise Exception("Found repeating complex roots!")

    #STEP 3: Inversion
    def inversion(t):
        valreal = np.zeros(len(realalphaj))
        for j in range(len(real_rt_checker)):
            valreal_i = np.zeros(real_mult[j])
            for i in range(real_mult[j]):
                valreal_i[i] = float((realgammaj[j]/mp.fac((i+1)-1)) * (t**((i+1)-1)) * mp.exp(realalphaj[j] * t))
            valreal[j] = np.sum(valreal_i)
            # val[j] = b[j]*alphaj[j]*np.exp(-alphaj[j]*t)
        
        valcomp = np.zeros(len(phigammaj))
        for j in range(len(phigammaj)):
            valcomp[j] = float((mgammaj[j])*mp.exp(sigmagammaj[j]*t)*mp.cos(omegagammaj[j]*t + phigammaj[j]))
        
        val = np.sum(valreal) + np.sum(valcomp)
        return float(val)
    
    inversion_vec = np.vectorize(inversion)
    
    #STEP 4: Corrections
    if correction:
        ana_mfpt = mfpt(v, D, x0, r)
        
        #Correction 1: Recentering to the analytical mean
        app_mfpt = sp.integrate.quad(lambda t: t*inversion(t), 0, np.inf)[0]
        tval_centered = tval-np.abs(ana_mfpt-app_mfpt)
        fpt_appr = inversion_vec(tval_centered)
    
        #Correction 2: Truncation to nonnegaative values
        fpt_appr = fpt_appr.clip(min = 0)
        
        #Correction 3: Smoothing near the origin/removal of erratic modes
        def diff_inversion(t):
            t = float(np.atleast_1d(t)[0])
            return float(mp.diff(inversion, t, 1))
        
        def diff2_inversion(t):
            t = float(np.atleast_1d(t)[0])
            return float(mp.diff(inversion, t, 2))
        
        def modrootfinder(tg):
            root = sp.optimize.fsolve(lambda t: diff_inversion(t),float(tg))[0]
            check = np.isclose(diff_inversion(root), 0)
            if check:
                return root
            else:
                raise ValueError("scipy.optimize.fsolve returned a false positive result")
        
        warnings.filterwarnings("error")
        rootvals = []
        for tg in np.linspace(0, ana_mfpt, 100):
            try:
                rootvals.append(modrootfinder(tg))
            except ValueError:
                pass
        warnings.resetwarnings()
        
        unique_roots, root_count = np.unique(np.array(rootvals).round(decimals=4), return_counts = True)
        diff2_inversion_vec = np.vectorize(diff2_inversion)
        secdv = diff2_inversion_vec(unique_roots)
        
        mode_idx = np.argmax(root_count)
        is_mode_max = (secdv[mode_idx] < 0)
        
        if is_mode_max and len(unique_roots) > 1:
            fpt_appr[np.where(tval < unique_roots[mode_idx-1])] = 0
        
        #Correction 4: Renormalization
        fpt_appr /= sp.integrate.quad(inversion, 0, np.inf)[0] 
    
    else:   
        fpt_appr = inversion_vec(tval)
    
    return fpt_appr
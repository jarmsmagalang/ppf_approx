from .lt_fptd import lt_fptd   
import numpy as np

def delta(M, k):
    if k == 0:
        return (2*M)/5
    else:
        return ((2*k*np.pi)/5)*((1/np.tan((k*np.pi)/M)) + 1j)

def gamma(M, k):
    if k == 0:
        return (1/2)*np.exp(delta(M, 0))
    else:
        cotterm = 1/np.tan((k*np.pi)/M)
        term1 = 1j*((k*np.pi)/M)*(1+cotterm**2)
        term2 = 1j*cotterm
        
        return (1+term1-term2)*np.exp(delta(M,k))

def talbot(M, t, v, D, x0, r):
    if t == 0:
        return 0
    else:
        series_sum = 0
        for k in np.arange(0,M-1):
            term1 = gamma(M,k)
            term2 = lt_fptd(v, D, delta(M, k)/t, x0, r)
            # if np.isnan(np.real(term1*term2)):
            #     series_sum += 0
            # else:
            series_sum += np.real(term1*term2)
        return (2/(5*t))*series_sum

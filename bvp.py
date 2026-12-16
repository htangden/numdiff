import numpy as np
import scipy as sp
import scipy.linalg
import matplotlib.pyplot as plt

class BC(object):
    def __init__(self, value):
        self.value = value

class Dirichlet(BC):
    def __init__(self, value):
        super().__init__(value)

class Neumann(BC):
    def __init__(self, value):
        super().__init__(value)

def FDMd2dx2(L, BCleft, BCright, N=100):

    upper_diag = 1 * np.ones((N-1,))
    main_diag = -2 * np.ones((N,))
    lower_diag = 1 * np.ones((N-1,))

    BCcorr = np.zeros((N,))

    if type(BCright) is Neumann:
        dx = L/(N)
        lower_diag[-1] = 2
        BCcorr[N-1] = 2*BCright.value / dx
        grid = np.linspace(dx, L, N)
    else:
        dx = L/(N+1)
        BCcorr[N-1] = BCright.value / (dx**2)
        grid = np.linspace(dx, L-dx, N)

    if type(BCleft) is Dirichlet:
        BCcorr[0] = BCleft.value / (dx**2)

    A = 1/(dx**2) * sp.sparse.diags([lower_diag, main_diag, upper_diag], [-1, 0, 1])
    A = A.tocsr()

    return (dx, grid, A, BCcorr)

def FDMddx(L, BCleft, BCright, N=100):

    upper_diag = 1 * np.ones((N-1,))
    main_diag = np.zeros((N,))
    lower_diag = -1 * np.ones((N-1,))

    BCcorr = np.zeros((N,))

    if type(BCright) is Neumann:
        dx = L/(N)
        lower_diag[-1] = 0
        BCcorr[N-1] = BCright.value
        grid = np.linspace(dx, L, N)
    else:
        dx = L/(N+1)
        BCcorr[N-1] = BCright.value / (2*dx)
        grid = np.linspace(dx, L-dx, N)

    if type(BCleft) is Dirichlet:
        BCcorr[0] = - BCleft.value / (2 * dx) 

    A = 1/(2*dx) * sp.sparse.diags([lower_diag, main_diag, upper_diag], [-1, 0, 1])
    A = A.tocsr()

    return (dx, grid, A, BCcorr)



def FDMSTurmLiouville(L, BCleft, BCright, q, N=100):
    upper_diag = 1 * np.ones((N-1,))
    main_diag = -2 * np.ones((N,))
    lower_diag = 1 * np.ones((N-1,))


    if type(BCright) is Neumann:
        dx = L/(N)
        lower_diag[-1] = 2
        grid = np.linspace(dx, L, N)
    else:
        dx = L/(N+1)
        grid = np.linspace(dx, L-dx, N)

    main_diag -= dx**2 * q(grid)


    T = 1/(dx**2) * sp.sparse.diags([lower_diag, main_diag, upper_diag], [-1, 0, 1])
    T = T.tocsr()

    return (dx, grid, T)

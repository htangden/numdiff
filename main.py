import numpy as np
import scipy as sp
import scipy.linalg
import matplotlib.pyplot as plt
from ivp import *
from solver import *
from evaluator import *
from helper import *
from bvp import *

plt.rcParams.update({
    "text.usetex": True,
    "font.family": "serif",
    "font.serif": ["Computer Modern Roman"],
    "text.latex.preamble": (
        r"\usepackage{amsmath}"
    ),
})
def RMS(v, dx):
    return np.sqrt(dx * np.sum(v**2))

def plot_error_loglog(f, L, left, right, y):
    plt.figure()
    plt.title(r"Error for different $\Delta x$ on problem $y'' = 10 \cdot e^{-x}$, $y(0) = 11$, $y(10) = 11 + e^{-10}$")

    Ns = [2**(i+7) for i in range(10)]
    errors = np.zeros_like(Ns, dtype=np.float64)
    dxs = np.zeros_like(Ns, dtype=np.float64)
    for i, N in enumerate(Ns):
        (dx, grid, A, BCcorr) = FDMd2dx2(L, Dirichlet(left), Dirichlet(right), N=N)
        RHS = f(grid) - BCcorr
        u = sp.sparse.linalg.spsolve(A, RHS)
        ys = y(grid)

        difference = ys - u
        errors[i] = RMS(difference, dx)
        dxs[i] = dx

    plt.loglog(dxs, errors, label="Error (RMS)")
    plt.loglog(dxs, dxs**2, label=r"Reference $\mathcal{O}(\Delta x^2)$")
    plt.xlabel(r"$\Delta x$")
    plt.ylabel("Error")
    plt.legend()
 


def plot_exact_bvp(f, L, left, right, y):
    plt.figure()
    plt.title(r"Approximation to $y'' = 10 \cdot e^{-x}$, $y(0) = 11$, $y(10) = 11 + e^{-10}$")

    (dx, grid, A, BCcorr) = FDMd2dx2(L, Dirichlet(left), Dirichlet(right))
    RHS = f(grid) - BCcorr
    u = sp.sparse.linalg.spsolve(A, RHS)
    plt.scatter(grid, u, color='red', label="Approximation")

    x = np.linspace(0,L, 10000)
    plt.plot(x, y(x), label="$y = 10e^{-x} + x + 1$")
    plt.legend()

def sturm_liouville():
    L = 1
    q = lambda x: 0 #x**2
    N = 1000
    (dx, grid, T) = FDMSTurmLiouville(L, Dirichlet(0), Neumann(0), q, N=N)
    l, v = sp.sparse.linalg.eigs(T, k=N//10, sigma=-22)
    i = np.argsort(np.abs(l))
    l = l[i]
    v = v[:,i]
    v /= v.max(axis=0)
    for i in range(N//10):
        v[:,i] = -v[:,i] if (v[1,i] < 0) else v[:,i]
    number_of_eigenfunctions = 5
    fewer_v = v[:,:number_of_eigenfunctions]
    plt.figure()
    plt.title(r"Approximate Sturm Liouville solution $y'' - x^2 y = \lambda y$, Homogenous Dirichlet BC")

    for i in range(number_of_eigenfunctions):
        plt.plot(grid, np.sin((i + 1/2)*np.pi*grid), label=f"Analytic Eigenfunction {i}")

    plt.plot(grid, fewer_v, label=l[:number_of_eigenfunctions])

    plt.legend()

def sturm_liouville_order():
    Ns = np.pow(2, [*range(7, 13)])
    error = []
    plt.figure()
    plt.title(r"Error Sturm Liouville  $y'' = \lambda y$ vs $\Delta x$")
    analytic = [-(1/2 + k)**2*np.pi**2 for k in range(3)]
    for N in Ns:
        L = 1
        q = lambda x: 0
        (dx, grid, T) = FDMSTurmLiouville(L, Dirichlet(0), Neumann(0), q, N=N)
        l, v = sp.sparse.linalg.eigs(T, k=N//10, sigma=-22)

        sort = np.argsort(np.abs(l))
        l = l[sort]
        error.append([l[i] - analytic[i] for i in range(3)])

    plt.loglog(1/Ns, error, label=[f"Error eig no. {i+1}" for i in range(3)])
    plt.loglog(1/Ns, (1/Ns)**2, label='Reference quadratic')
    plt.legend()


def schrödinger():
    L = 1
    #V = lambda x: 0 
    #V = lambda x: 800*np.sin(np.pi * x)**2
    #V = lambda x: 1000*x**3*(1-x)
    #V = lambda x: 500*abs(np.sin(6*np.pi*x))
    V = lambda x: 100*(10-abs(np.sin(3*np.pi*x)*x))
    N = 1000
    (dx, grid, T) = FDMSTurmLiouville(L, Dirichlet(0), Dirichlet(0), V, N=N)
    minusE, psi = sp.sparse.linalg.eigs(T, k=N//10, sigma=-22)
    i = np.argsort(np.abs(minusE))
    minusE = minusE[i]
    psi = psi[:,i]


    for i in range(N//10):
        psi[:,i] = psi[:,i] / np.sqrt(RMS((psi[:,i]**2), dx=1/(N+1)))

    psi_at_energy = np.copy(psi)
    probability_at_energy = np.copy(psi)**2
    for i in range(N//10):
        psi_at_energy[:,i] -= minusE[i]
        probability_at_energy[:,i] -= minusE[i]

    number_of_eigenfunctions = 6
    fewer_psi = psi[:,:number_of_eigenfunctions]
    fewer_at_energy = psi_at_energy[:,:number_of_eigenfunctions]
    fewer_prob_at_energy = probability_at_energy[:,:number_of_eigenfunctions]

    plt.figure()
    plt.title(r"Approximate solution $\psi'' - V(x) \psi = - E \psi$, Homogenous Dirichlet BC")
    plt.plot(grid, fewer_psi, label=minusE[:number_of_eigenfunctions])

    plt.figure()
    plt.title(r"Probability function solution $\psi'' - V(x) \psi = - E \psi$, Homogenous Dirichlet BC")
    plt.plot(grid, fewer_psi**2, label=minusE[:number_of_eigenfunctions])

    plt.figure()
    plt.title(r"Approimate solution $\psi'' - V(x) \psi = - E \psi$ at energy level, Homogenous Dirichlet BC")
    plt.plot(grid, fewer_at_energy, label=minusE[:number_of_eigenfunctions])

    plt.figure()
    plt.title(r"Probability function solution $\psi'' - V(x) \psi = - E \psi$ at energy level, Homogenous Dirichlet BC")
    plt.plot(grid, fewer_prob_at_energy, label=minusE[:number_of_eigenfunctions])
    plt.plot(grid, V(grid), label="Potential")

    for i in range(number_of_eigenfunctions):
        plt.plot(grid, - minusE[i] * np.ones(len(grid)), label=f"Energy level {i}")




    plt.legend()


def plot_beam_deflection():
    N = 999
    q = lambda x: -50000
    (dx, grid, A, BCcorr) = FDMd2dx2(L, Dirichlet(0), Neumann(0), N = N)
    RHS = q(grid) - BCcorr
    M = sp.sparse.linalg.spsolve(A, RHS)

    plt.figure()
    plt.title(r"Approximation of $M'' = q(x)$")
    plt.xlabel("m")
    plt.ylabel(r"Nm")
    plt.plot(grid, M, label="Bending moment")
    plt.legend()

    #M[round(x/dx)]
    E = 1.9e11
    I = lambda x: 1e-3 * (3 - 2* np.cos(np.pi * x/L)**12)

    (dx, grid, A, BCcorr) = FDMd2dx2(L, Dirichlet(0), Dirichlet(0), N = N)
    RHS = M / (E * I(grid))  - BCcorr
    u = sp.sparse.linalg.spsolve(A, RHS)
    
    plt.figure()
    plt.title(r"Approximation of $u'' = \frac{M}{EI})$")
    plt.xlabel("m")
    plt.ylabel("m")
    plt.plot(grid, u, label="Displacement")
    plt.legend()

    # A = np.ones((N, 3))
    # A[:,1] = grid
    # A[:,2] = grid**2
    # c = np.linalg.inverse(A.T @ A) @ A.T @ M
    # M = lambda x: c[0] + c[1] * x + c[2] * x**2

 
if __name__ == "__main__":
    f = lambda x: 10*np.exp(-x)
    y = lambda x: 10*np.exp(-x) + 1 + x
    L = 10
    left = 11
    right = 11+10*np.exp(-10)
    #plot_exact_bvp(f, L, left, right, y)
    #plot_error_loglog(f, L, left, right, y)
    #plot_beam_deflection()
    #sturm_liouville()
    #sturm_liouville_order()
    schrödinger()
    plt.show()

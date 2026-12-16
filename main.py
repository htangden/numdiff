import numpy as np
import scipy as sp
import scipy.linalg
import matplotlib.pyplot as plt
from pde import *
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
def plot_diffusion():
    T = 1
    M = 1000
    N = 100
    tt = np.linspace(0, T, M+1)
    xx = np.linspace(0, 1, N)
    [TT, XX] = np.meshgrid(tt, xx)

    def g(x):
        return 0.5 - abs(x-0.5)
        #return 100000 * x**10 * (1-x)**10
    diff_pde = Diffusion(0, T, g)
    solver = CrankNicolson(diff_pde, N, M)
    _, U = solver.integrate()

    fig = plt.figure()
    dt = 1/(M+1)
    dx = 1/(N+2)
    fig.suptitle(r"Crank Nicolson: $\frac{\Delta t}{\Delta x^2} = $" + f"{dt/(dx**2):.3f}")
    ax = fig.add_subplot(projection='3d')
    ax.view_init(45, 150, 0)
    ax.plot_surface(TT, XX, U, cmap=plt.colormaps['viridis'])
    
def plot_convection():
    a = 1
    d = 0.1

    T = 1
    t0 = 0
    M = 300
    N = 300
    tt = np.linspace(0, T, M+1)
    xx = np.linspace(0, 1, N)
    [TT, XX] = np.meshgrid(tt, xx)
    def g(x):
        return np.exp(-100*(x-0.5)**2)
    diff_pde = Convection(a, d, 0, T, g, Dirichlet(0), Neumann(0))
    solver = ConvDiffSolver(diff_pde, N, M)
    _, U = solver.integrate()

    fig = plt.figure()
    dt = 1/(M+1)
    dx = 1/(N+2)
    fig.suptitle(r"Advection Trapezoidal MOL Homogenous Neumann: $\frac{\Delta t}{\Delta x^2} = $" + f"{dt/(dx**2):.3f}")
    ax = fig.add_subplot(projection='3d')
    ax.view_init(45, 150, 0)
    ax.plot_surface(TT, XX, U, cmap=plt.colormaps['viridis'])

 
def plot_advection():
    a = 5
    t0 = 0
    T = 1
    g = lambda x: np.exp(-100*(x-0.5)**2)
    advection = Advection(a, t0, T, g)

    N = 200
    M = 1000
    solver = LaxWendroff(advection, N, M)
    U = solver.solve()
    
    tt = np.linspace(0, T, M)
    xx = np.linspace(0, 1, N+1)
    [TT, XX] = np.meshgrid(tt, xx)

    fig = plt.figure()
    dt = 1/(M)
    dx = 1/(N)
    fig.suptitle(r"Advection Trapezoidal MOL Homogenous Neumann: $\frac{\Delta t}{\Delta x^2} = $" + f"{dt/(dx**2):.3f}")
    ax = fig.add_subplot(projection='3d')
    ax.view_init(70, 170, 0)
    ax.plot_surface(TT, XX, U, cmap=plt.colormaps['viridis'])

if __name__ == "__main__":
    #plot_convection()
    plot_advection()
    plt.show()
    #plt.savefig("./figures/project3/testing.png")

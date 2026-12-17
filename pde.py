import numpy as np
import scipy as sp
import scipy.linalg
import matplotlib.pyplot as plt
from collections.abc import Callable
from helper import *
from solver import *
from bvp import *
from ivp import *

class DiffusionSolver(ExplicitEuler):
    def __init__(self, diffusion : Diffusion, N : int, M : int):
        L = diffusion.T - diffusion.t0
        
        (dx, grid, Tdx, BCcorr) = FDMd2dx2(L, Dirichlet(0), Dirichlet(0), N)
        y0 = diffusion.ivc(grid)
        semi_discretization = LTE(diffusion.t0, diffusion.T, y0, Tdx)

        super().__init__(semi_discretization, M)
        self.label = f"Diffusion explicit euler: $M={M}$"

class CrankNicolson(TrapezoidalLTE):
    def __init__(self, diffusion : Diffusion, N : int, M : int):
        L = diffusion.T - diffusion.t0
        
        (dx, grid, Tdx, BCcorr) = FDMd2dx2(L, Dirichlet(0), Dirichlet(0), N)
        y0 = diffusion.ivc(grid)
        semi_discretization = LTE(diffusion.t0, diffusion.T, y0, Tdx)

        super().__init__(semi_discretization, M)
        self.label = f"Diffusion CrankNicolson: $M={M}$"

class ConvDiffSolver(TrapezoidalLTE):
    def __init__(self, convection : Convection, N : int, M : int):
        L = convection.T - convection.t0
        print("L:", L)

        (dx, grid, Tdx, BCcorrT) = FDMd2dx2(L, convection.BCleft, convection.BCright, N)
        (dx, grid, Sdx, BCcorrS) = FDMddx(L, convection.BCleft, convection.BCright, N)
        y0 = convection.ivc(grid)

        matrix = convection.d * Tdx - convection.a * Sdx
        semi_discretization = LTE(convection.t0, convection.T, y0, matrix)

        super().__init__(semi_discretization, M)
        self.label = f"Convection Diffusion Trapezoidal: $M={M}$"

class LaxWendroff(Solver):
    def __init__(self, advection : Advection, N, M):
        L = advection.T - advection.t0
        self.a = advection.a

        self.N = N
        self.M = M
        self.dx = 1/N
        self.dt = 1/(M-1)
        self.mu = self.dt/self.dx

        self.U = np.zeros((self.N+1, self.M))
        self.U[:,0] = advection.ivc(np.linspace(0, 1, N+1))


    def solve(self):
        for i in range(self.M-1):
            self.U[:,i+1] = self.LWstep(self.U[:,i])
        return self.U

    def LWstep(self, U : np.ndarray):
        first_term = self.a * self.mu / 2 * ( 1 + self.a * self.mu ) * np.roll(U, 1) 
        second_term = ( 1 - self.a**2 * self.mu**2 ) * U 
        third_term = self.a * self.mu / 2 * ( 1 - self.a * self.mu ) * np.roll(U, -1) 
        return first_term + second_term - third_term

class BurgerSolver(Solver):
    def __init__(self, burger : Burger, N, M):
        self.L = burger.T - burger.t0
        self.d = burger.d

        self.N = N
        self.M = M
        self.dx = 1/N
        self.dt = 1/(M-1)
        self.mu = self.dt/self.dx

        self.U = np.zeros((self.N+1, self.M))
        self.U[:,0] = burger.ivc(np.linspace(0, 1, N+1))

        upper_corner = np.array([1])
        upper_diag = 1 * np.ones((self.N,))
        main_diag = -2 * np.ones((self.N+1,))
        lower_diag = 1 * np.ones((self.N,))
        lower_corner = np.array([1])
        Tdx = 1/(self.dx**2) * sp.sparse.diags([lower_corner, lower_diag, main_diag, upper_diag, upper_corner], [-self.N, -1, 0, 1, self.N])
        Tdx = Tdx.tocsr()
        self.LHS = (sp.sparse.eye(self.N+1) - self.d * self.dt / 2 * Tdx)
        self.RHS = (sp.sparse.eye(self.N+1) + self.d * self.dt / 2 * Tdx)



    def solve(self):
        for i in range(self.M-1):
            self.U[:,i+1] = self.LWstep(self.U[:,i])
        return self.U

    def LW(self, U : np.ndarray):
        nextU = np.roll(U, -1)
        pastU = np.roll(U, 1)
        Ux = (nextU - pastU) / (2 * self.dx)
        Uxx = (nextU - 2*U + pastU) / (self.dx**2)
        return U - self.dt * (U * Ux) + self.dt**2 * (2*U*np.square(Ux) + np.square(U)*Uxx)/2

    def LWstep(self, U : np.ndarray):
        return sp.sparse.linalg.spsolve(self.LHS, self.RHS * self.LW(U))



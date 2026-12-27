# Project 01 - Fermat's Principle
# Fundamentals of Photonics - Chapter 1
# Comparison of analytical, numerical, and paraxial solutions 

import numpy as np
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from pathlib import Path
figures_dir = Path(__file__).resolve().parent / "figures"
figures_dir.mkdir(exist_ok=True)

# Refractive index parameters
n0 = 1.5
alpha = 0.2

# Initial conditions
y0 = 0.5
theta0 = np.radians(5)

# Spatial domains
y = np.linspace(-2, 2, 1000)
z = np.linspace(0, 100, 1000)

#plotting refractive index profile 
n = n0*np.sqrt(1 - alpha**2 * y**2)
n_derivative = np.gradient(n, y)
n_derivative_analytical = (-n0 * alpha**2 * y) / np.sqrt(1 - alpha**2 * y**2)

#figure 1: Refractive index profile
plt.figure(1)
plt.plot(y, n, label="Refractive Index")
plt.xlabel("Transverse Position y (m)")
plt.ylabel("Refractive Index n(y)")
plt.title("Graded Refractive Index Profile")
plt.legend()
plt.grid(True)

#figure 2: Derivative of refractive index (dn/dy using the numerical and analytical methods)
plt.figure(2)
plt.plot(y, n_derivative, label="Numerical Derivative")
plt.plot(y, n_derivative_analytical, "r--", label="Analytical Derivative")
plt.axhline(0, color="black", linestyle="--")
plt.xlabel("Transverse Position y (m)")
plt.ylabel("dn/dy (1/m)")
plt.title("Refractive Index Gradient")
plt.legend()
plt.grid(True)

#method 1: Exact analytical solution
C = n0*np.sqrt(1 - alpha**2 * y0**2) * np.cos(theta0)
beta = (n0*alpha)/C
y_exact = y0*np.cos(beta*z) + (np.tan(theta0)/beta)*np.sin(beta*z)

#method 2: Paraxial approximation 
y_paraxial = y0*np.cos(alpha*z) + (np.tan(theta0)/alpha)*np.sin(alpha*z)

#method 3: Numerical solution using solve_ivp
def ray_equation(z,u): 
    u1 = u[0]
    u2 = u[1]

    du1_dz = u2
    du2_dz = -beta**2 * u1

    return [du1_dz, du2_dz]
initial_conditions = [y0, np.tan(theta0)]
solution = solve_ivp(ray_equation, (0, 100), initial_conditions, t_eval=z, rtol=1e-8, atol=1e-10)
y_numerical = solution.y[0]

#figure 3: Comparison of all 3 solutions 
plt.figure(3)
plt.plot(z, y_exact, 'b-', linewidth=2, label="Exact Analytical Solution")
plt.plot(z, y_paraxial, 'r--', label="Paraxial Approximation")
plt.plot(z, y_numerical, 'g:', linewidth=2, label="Numerical Solution")
plt.axhline(0, color="black", linestyle="--", alpha=0.5)
plt.xlabel("Propagation Distance z (m)")
plt.ylabel("Transverse Position y (m)")
plt.title("Graded-Index Ray Trajectory")
plt.legend()
plt.grid(True)

#error analysis 
E1 = np.abs(y_exact - y_numerical)
E2 = np.abs(y_exact - y_paraxial)

#error statistics
max_E1 = np.max(E1)
max_E2 = np.max(E2)

mean_E1 = np.mean(E1)
mean_E2 = np.mean(E2)

print(f"Maximum numerical error: {max_E1:.6e} m")
print(f"Maximum paraxial error: {max_E2:.6e} m")

print(f"Mean numerical error: {mean_E1:.6e} m")
print(f"Mean paraxial error: {mean_E2:.6e} m")

#figure 4: Numerical error 
plt.figure(4)
plt.plot(z, E1, label="Numerical Error")
plt.xlabel("Propagation Distance z (m)")
plt.ylabel("Absolute Error (m)")
plt.title("Numerical Solution Error")
plt.legend()
plt.grid(True)

#figure 5: Paraxial approximation error
plt.figure(5)
plt.plot(z, E2, label="Paraxial Approximation Error")
plt.xlabel("Propagation Distance z (m)")
plt.ylabel("Absolute Error (m)")
plt.title("Paraxial Approximation Error")
plt.legend()
plt.grid(True)

plt.savefig(figures_dir / "04_refractive_index_profile.png", dpi=300, bbox_inches="tight")
plt.savefig(figures_dir / "05_refractive_index_gradient.png", dpi=300, bbox_inches="tight")
plt.savefig(figures_dir / "06_graded_index_ray_trajectory.png", dpi=300, bbox_inches="tight")
plt.savefig(figures_dir / "07_numerical_error.png", dpi=300, bbox_inches="tight")
plt.savefig(figures_dir / "08_paraxial_approximation_error.png", dpi=300, bbox_inches="tight")

plt.show()

#conclusion 
#For this miniproject, 3 different methods were used to determine the trajectory of light through a graded index medium. 
#Specifically, an exact analytical solution and paraxial approximation were first derived and calulated, then a numerical 
#solution was obtained by using the solve_ivp() function. Looking at the results, the oscillations are caused by the light
#bending towards the region with a higher refractive index. The numerical solution follows the analytical solution closely, 
#On the other hand, the paraxial approximation deviates from the exact solution as the propagation distance increases, 
#because the paraxial approximation assumes small angles. 
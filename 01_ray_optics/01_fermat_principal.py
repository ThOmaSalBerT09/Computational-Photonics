# Project 01 - Fermat's Principle
# Fundamentals of Photonics - Chapter 1
# Verifying Fermat's principle and Snell's law using numerical methods

import numpy as np
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from scipy.optimize import brentq
from pathlib import Path

# Create folder to store figures
figures_dir = Path(__file__).resolve().parent / "figures"
figures_dir.mkdir(exist_ok=True)

# Refractive indices
n1 = 1.0
n2 = 1.5

# Geometry (meters)
a = 3
b = 3
d = 8

# Possible crossing positions
x = np.linspace(0, d, 1000)

L1 = np.sqrt(a**2 + x**2) 
L2 = np.sqrt(b**2 + (d - x)**2)
Optical_path_length = n1 * L1 + n2 * L2; 

#method 1: calculating the minimum based on the array smallest value
smallest_value = Optical_path_length[0]
smallest_index = 0
for i in range(1, len(Optical_path_length)): 
    if Optical_path_length[i] < smallest_value: 
        smallest_value = Optical_path_length[i]
        smallest_index = i

smallest_x = x[smallest_index]; 
plt.figure(1)
plt.plot(x, Optical_path_length)
plt.scatter(smallest_x,n1*np.sqrt(a**2 + smallest_x**2) + n2*np.sqrt(b**2 + (d-smallest_x)**2),color='red', label='Minimum')
plt.xlabel("Crossing Position x (m)")
plt.ylabel("Optical Path Length (m)")
plt.title("Fermat's Principle")
plt.grid()
print(smallest_value)
print("the minimum (searching through the array) occurs at x =", smallest_x)

#method 2: applicaton of the Fermat's principle to find the smallest value
derivative_Optical_path_length = np.gradient(Optical_path_length, x) 
for i in range(1, len(derivative_Optical_path_length)):
    if derivative_Optical_path_length[i-1] < 0 and derivative_Optical_path_length[i] >= 0:
        smallest_x_derivative = x[i]
        break

plt.figure(2)
plt.plot(x, derivative_Optical_path_length)
plt.axhline(0, color="red", linestyle="--")
plt.axvline(smallest_x_derivative, color="green", linestyle="--", label="Root")
plt.xlabel("Crossing Position x (m)")
plt.ylabel("Derivative of OPL")
plt.title("Fermat's Principle - Derivative")
plt.grid()
print("the minimum (Fermat's principle) occurs at x =", smallest_x_derivative)

#method 3: analytical derivative 
def analytical_derivative(x):
    return n1 * x / np.sqrt(a**2 + x**2) - n2 * (d - x) / np.sqrt(b**2 + (d - x)**2)
smallest_x_analytical = brentq(analytical_derivative, 0, d) #solves for the root of the derivative function (when f(x) = 0)
print("the minimum (analytical derivative) occurs at x =", smallest_x_analytical)

#comparing the results of the three methods
E1 = abs(smallest_x - smallest_x_analytical)
E2 = abs(smallest_x_derivative - smallest_x_analytical)
print("the error between the array search and the analytical derivative is", E1)
print("the error between the Fermat's principle and the analytical derivative is", E2)

#Calculating the angles of incidence and refraction 
angle_of_incidence = np.arctan(smallest_x_analytical / a)
angle_of_refraction = np.arctan((d - smallest_x_analytical) / b)
print("the angle of incidence is", np.degrees(angle_of_incidence), "degrees")
print("the angle of refraction is", np.degrees(angle_of_refraction), "degrees")

#verifying Snell's law (n1 * sin(theta1) = n2 * sin(theta2))
left_side = n1*np.sin(angle_of_incidence); 
right_side = n2*np.sin(angle_of_refraction)
error_snell = abs(left_side - right_side)
print("Left side of Snell's law:", left_side)
print("Right side of Snell's law:", right_side)
print("the error in Snell's law is", error_snell)

#plotting the ray path 
plt.figure(3)
plt.plot([0, smallest_x_analytical], [a, 0],'b-', linewidth=2, label='Incident Ray')
plt.plot([smallest_x_analytical, d], [0, -b],'r-', linewidth=2, label='Refracted Ray')
plt.axhline(0, color='black', label='Boundary')
plt.axvline(smallest_x_analytical, color='gray',linestyle='--', label='Normal') #plotting normal line at the point of incidence
plt.axhspan(0, a+1, color='lightblue', alpha=0.3)
plt.axhspan(-b-1, 0, color='orange', alpha=0.15)
plt.text(0.2, a-0.5, f'n1 = {n1}')
plt.text(0.2, -b+0.5, f'n2 = {n2}')
plt.scatter([0, smallest_x_analytical, d],[a, 0, -b], color='black')
plt.text(0, a+0.2, 'A')
plt.text(smallest_x_analytical+0.2, 0.2, 'P')
plt.text(d, -b-0.3, 'B')
plt.xlabel("Horizontal Position (m)")
plt.ylabel("Vertical Position (m)")
plt.title("Ray Path - Fermat's Principle")
plt.axis('equal')
plt.xlim(-1, d+1)
plt.ylim(-b-1, a+1)
plt.legend()
plt.grid(alpha=0.3)

#to save figures
plt.figure(1)
plt.savefig(figures_dir / "01_optical_path_length.png", dpi=300, bbox_inches="tight")

plt.figure(2)
plt.savefig(figures_dir / "02_opl_derivative.png", dpi=300, bbox_inches="tight")

plt.figure(3)
plt.savefig(figures_dir / "03_ray_trajectory.png", dpi=300, bbox_inches="tight")

plt.show()

#conclusion 
#3 different methods were used to find the minimum path length for the crossing position x. Method 3 used the analytical 
#derivative and numerical root, was the most accurate of the 3. The main difference between all 3 methods is the accuracy of the results. 
#Specfically both method 1 and 2 depend on the sampling resolution, while method 3 is independ of the sampling resolution. As such, 
#error can simply be reduced by increasing the sampling resolution for methods 1 and 2. Upon finding crossing position x, the angle of incidence and refraction were 
#calculted, with snell's law verified numerically. The overall conclusion of this mini project is to demonstrate how snell's law follows 
#the Fermat principle, in terms of minimizing the optical path length. 
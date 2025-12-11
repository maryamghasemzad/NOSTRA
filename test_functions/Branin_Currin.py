import numpy as np


#####Define Sphere function
def branin(x1):
    term1 = (x1[:,1] - (5.1 / (4 * np.pi**2)) * x1[:,0]**2 + (5 / np.pi) * x1[:,0] - 6)**2
    term2 = 10 * (1 - 1 / (8 * np.pi)) * np.cos(x1[:,0])
    return term1 + term2 + 10

def currin(x1):
  Cur=4.9+21.15*x1[:,0]-2.17*x1[:,1]-15.88*x1[:,0]**2-1.38*x1[:,1]**2-5.26*x1[:,1]*x1[:,0]
  return Cur
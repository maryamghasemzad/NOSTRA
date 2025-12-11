import numpy as np


def Sphere(x1):
  sph=(x1[:,0]-8)**2+(x1[:,1]-8)**2
  return sph

def bohachovskey(x1):
  boha=x1[:,0]**2+2*x1[:,1]**2-0.3*np.cos(3*np.pi*x1[:,0])-0.4*np.cos(4*np.pi*x1[:,0])+0.7
  return boha
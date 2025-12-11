import sys
import os
nostra_path='/Users/Maryam/Desktop/NOSTRA/Package/nostra'
test_functions_path='/Users/Maryam/Desktop/NOSTRA/Package/test_functions'
sys.path+=[nostra_path,test_functions_path]

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
from scipy.optimize import minimize
from numpy.linalg import eig
from pyDOE import lhs
from mpl_toolkits.mplot3d import Axes3D
from scipy import*
from scipy.stats import qmc
from sklearn.preprocessing import MinMaxScaler
from collections import Counter
from informedgp import InformedGP
from mobo import MOBO
from ackley_rastrigin import ackley
from ackley_rastrigin import rastrigin

n_samples = 10
n_dimensions = 2
sampler = qmc.LatinHypercube(d=n_dimensions)
# Generate LHS samples
lhs_samples = sampler.random(n=n_samples)
# Scale the samples to the desired range (-10, 10)
X_train= qmc.scale(lhs_samples, l_bounds=[-10, -10], u_bounds=[10, 10])
X1, X2 =  np.meshgrid(np.linspace(-10,10, 50), np.linspace(-10, 10, 50))
X_test = np.c_[X1.ravel(), X2.ravel()]
Noise_level_1=0.15  ####standard deviation of the noise
Noise_level_2=0.15
y_train1=ackley(X_train)+np.random.normal(0,Noise_level_1,1)  
y_train2=rastrigin(X_train)+np.random.normal(0,Noise_level_2,1)
gp1=InformedGP()
gp1.fit(X_train,y_train1)
f1_mean , f1_variance=gp1.predict(X_train)
print(f'the posterior mean is {f1_mean} and the posterior variance is {f1_variance}')

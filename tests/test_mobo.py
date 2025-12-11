import sys
import os
nostra_path='/Users/Maryam/Desktop/NOSTRA/Package/nostra'
test_functions_path='/Users/Maryam/Desktop/NOSTRA/Package/test_functions'
high_dimension_path='C:/Users/Maryam/Desktop/NOSTRA/Package/high_dimension'
sys.path+=[nostra_path,test_functions_path,high_dimension_path]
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
Noise_level_1=0.15  ####standard deviation of the noise
Noise_level_2=0.15
sampler = qmc.LatinHypercube(d=n_dimensions)
# Generate LHS samples
lhs_samples = sampler.random(n=n_samples)
# Scale the samples to the desired range (-10, 10)
X_train= qmc.scale(lhs_samples, l_bounds=[-10, -10], u_bounds=[10, 10])
X1, X2 =  np.meshgrid(np.linspace(-10,10, 50), np.linspace(-10, 10, 50))
X_test = np.c_[X1.ravel(), X2.ravel()]
y_train1=ackley(X_train)+np.random.normal(0,Noise_level_1,n_samples)  
y_train2=rastrigin(X_train)+np.random.normal(0,Noise_level_2,n_samples)
optimizer_min=MOBO(mode='min')
optimizer_min.trust_region(X_test,X_train,y_train1,y_train2)

#the number of clusters suggested by Elbow method
#c_range=10
optimal_k_=optimizer_min.elbow_cluster(X_test,10)
print (f' The optimum number of clusters is {optimal_k_}')

next_sample,y1,y2=optimizer_min.next_sample(X_test,X_train,y_train1,y_train2,optimal_k_,ackley,rastrigin,Noise_level_1,Noise_level_2)
print(f'The next sample to select is {next_sample}')

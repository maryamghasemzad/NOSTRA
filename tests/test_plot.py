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
from plot import plot

n_samples = 10
n_dimensions = 2
sampler = qmc.LatinHypercube(d=n_dimensions)
# Generate LHS samples
lhs_samples = sampler.random(n=n_samples)
# Scale the samples to the desired range (-10, 10)
X_train= qmc.scale(lhs_samples, l_bounds=[-10, -10], u_bounds=[10, 10])
y_train2=rastrigin(X_train)
omega1_range = [-5, 0]
omega2_range = [-8, 1]

# optimizer_min=MOBO(mode='min')
# optimizer_min.trust_region(X_test,X_train,y_train1,y_train2)

#the number of clusters suggested by Elbow method
#c_range=10
# optimal_k_=optimizer_min.elbow_cluster(X_test,10)
# print (f' The optimum number of clusters is {optimal_k_}')

# next_sample,y1,y2=optimizer_min.next_sample(X_test,X_train,y_train1,y_train2,optimal_k_,ackley,rastrigin)
# print(f'The next sample to select is {next_sample}')
plt=plot()
plt.plot_posterior_noise_marginal_distribution(X_train,y_train2, omega1_range, omega2_range)

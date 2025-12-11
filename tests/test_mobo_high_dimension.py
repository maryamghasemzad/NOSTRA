import sys
import os
nostra_path='C:/Users/Maryam/Desktop/NOSTRA/Package/nostra'
high_dimension_path='C:/Users/Maryam/Desktop/NOSTRA/Package/high_dimension'
sys.path+=[nostra_path,high_dimension_path]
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
from mobo_high_dimension import MOBO_high_dimension
from DLTZ2 import g_term,f1,f2



N = 10  # number of samples
X_test=5000  #Number of Candidates
X_train = np.random.rand(N, 5) ## 5 dimensional problem
# Evaluate objectives
Noise_level_1=0.15  ####standard deviation of the noise
Noise_level_2=0.15
y_train1 = np.array([f1(x) for x in X_train])+np.random.normal(0,Noise_level_1,N)
y_train2 = np.array([f2(x) for x in X_train])+np.random.normal(0,Noise_level_2,N)
X_test = np.random.rand(X_test, 5)  ###5 dimension
optimizer_min=MOBO_high_dimension(mode='min')
optimizer_min.trust_region(X_test,X_train,y_train1,y_train2)
#the number of clusters suggested by Elbow method
#c_range=10
optimal_k_=optimizer_min.elbow_cluster(X_test,10)
print (f' The optimum number of clusters is {optimal_k_}')

next_sample,y1,y2=optimizer_min.next_sample(X_test,X_train,y_train1,y_train2,optimal_k_,f1,f2,Noise_level_1,Noise_level_2)
print(f'The next sample to select is {next_sample}')



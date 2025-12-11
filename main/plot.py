import numpy as np
from scipy.stats import norm, lognorm
from scipy.linalg import cholesky, cho_solve
from scipy.optimize import minimize
from informedgp import InformedGP
from collections import Counter
from kneed import KneeLocator
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
from informedgp import InformedGP


class plot(InformedGP):
    def __init__(self,param=1):
        self.param=param
    

    def plot_hyperparameter_joint_distribution(self,x_train,y_train, omega1_range, omega2_range):
        ruf=np.linspace(min(omega1_range),max(omega1_range),100)
        nug=np.linspace(min(omega2_range),max(omega2_range),100) 
        rough_mean=(min(omega1_range)+max(omega1_range))/2
        nugget_mean=10**((min(omega2_range)+max(omega2_range))/2)
        x_t,y_t=np.meshgrid(ruf,nug)
        z1=np.zeros((len(x_t[0]),len(y_t[0])))
        for i in range(len(x_t[0])):
            for j in range(len(y_t[0])):
                omega=np.array([x_t[i][j],y_t[i][j]])
                z1[i,j]=InformedGP().negative_log_posterior(omega,x_train,y_train,rough_mean,nugget_mean)

        plt.figure(figsize=(8, 6))
        levels = np.linspace(np.min(z1), np.max(z1), 10)
        plt.contourf(x_t, y_t, z1,levels=levels , cmap='viridis') 
        cbar=plt.colorbar(label='Negative_log_posterior')
        plt.xlabel('Omega_1',c='black')
        plt.ylabel('omega_2',c='black')
        plt.title('Posterior distribution',c='w')
        plt.grid(True)
        plt.gca().tick_params(axis='x', colors='black')
        plt.gca().tick_params(axis='y', colors='black')
        plt.show()


    def plot_posterior_roughnss_marginal_distribution(self,x_train,y_train, omega1_range, omega2_range):
        ruf=np.linspace(min(omega1_range),max(omega1_range),100)
        z1=np.zeros(len(ruf))
        rough_mean=(min(omega1_range)+max(omega1_range))/2
        noise=10**((min(omega2_range)+max(omega2_range))/2)
        for i in range(len(z1)):
            omega=np.array([ruf[i],noise])
            z1[i]=InformedGP().negative_log_posterior(omega,x_train,y_train,rough_mean,noise)
        plt.figure(figsize=(8, 6))
        plt.plot(ruf,z1)
        plt.xlabel('Roughness',c='black')
        plt.ylabel('Z values',c='black')
        plt.title('Posterior distribution',c='w')
        plt.gca().tick_params(axis='x', colors='black')
        plt.gca().tick_params(axis='y', colors='black')
        plt.show()

    def plot_posterior_noise_marginal_distribution(self,x_train,y_train, omega1_range, omega2_range):
        rough_mean=(min(omega1_range)+max(omega1_range))/2
        nugget_mean=10**((min(omega2_range)+max(omega2_range))/2)
        noise=np.linspace(min(omega2_range),max(omega2_range),100)
        z1=np.zeros(len(noise))
        for i in range(len(noise)):
            omega=np.array([rough_mean,noise[i]])
            z1[i]=InformedGP().negative_log_posterior(omega,x_train,y_train,rough_mean,noise[i])
        plt.figure(figsize=(8, 6))
        plt.plot(noise,z1)
        plt.xlabel('Roughness',c='black')
        plt.ylabel('Z values',c='black')
        plt.title('Posterior distribution',c='w')
        plt.gca().tick_params(axis='x', colors='black')
        plt.gca().tick_params(axis='y', colors='black')
        plt.show()
import numpy as np
from scipy.stats import norm, lognorm
from scipy.linalg import cholesky, cho_solve
from scipy.optimize import minimize
from pyDOE import lhs
class InformedGP:
    """
    Gaussian Process-like model with informed prior on correlation length (omega) 
    and nugget term.
    """

    def __init__(self, param=1):
        self.param = param
        self.hyperparameters_=None  ## hyperparameters are not passing through and I will find in fit and will store in self, thats why I initialize

    def correlation(self, x, xp, omega):
        """
        Squared exponential correlation function.
        """
        sqdist = np.sum(x**2, axis=1).reshape(-1, 1) + np.sum(xp**2, axis=1) - 2*np.dot(x, xp.T)
        return np.exp(- (10**omega[0]*sqdist))

    def prior(self, roughness,nugget, mean_omega=-2.5, mean_nugget=10**-3.5):
        """
        Prior distribution for omega and nugget.
        omega: Gaussian prior
        nugget: Lognormal prior ( because delta^2=10^nugget)
        """          
        prior_ruf=(1.0/np.sqrt(2*np.pi))*np.exp(-(roughness-mean_nugget)**2/2)
        prior_nug=(1.0/((10**nugget)*np.sqrt(2*np.pi)))*np.exp(-(np.log(10**(nugget))-mean_omega)**2) #lognormal
        return prior_ruf*prior_nug

    def negative_log_likelihood(self, omega,xtrain, ytrain):
        n = len(xtrain)
        K = self.correlation(xtrain, xtrain, omega)+(10**omega[1])*np.eye(xtrain.shape[0])
        a=10**omega[1]
        if np.linalg.det(K)==0 or np.linalg.det(K)<=0 :
            eigenvalues, eigenvectors = np.linalg.eig(K)
            min_eigenvalue = np.min(eigenvalues)
            a=10**-8-np.real(min_eigenvalue)
            K = self.correlation(xtrain, xtrain, omega)+a*np.eye(xtrain.shape[0])
     
        K_inv = np.linalg.inv(K )
        var=(np.dot(ytrain.T, np.dot(K_inv, ytrain)))/n
        if var<=0:
            eigenvalues, eigenvectors = np.linalg.eig(K)
            min_eigenvalue = np.min(eigenvalues)
            a=10**-8-np.real(min_eigenvalue)
            K = self.correlation(xtrain, xtrain, omega)+a*np.eye(xtrain.shape[0])
        K_inv = np.linalg.inv(K )
        var=(np.dot(ytrain.T, np.dot(K_inv, ytrain)))/n
        log_likelihood =-(n/2)*np.log(var)- 0.5*np.log(np.linalg.det(K))
        return -log_likelihood  # Return negative log-likelihood for minimization

    def negative_log_posterior(self, omega, xtrain, ytrain, mean_omega=-2.5,mean_nugget=10**-9):

        liklihood=-self.negative_log_likelihood(omega,xtrain,ytrain)

        prior_distribution=self.prior(omega[0],10**omega[1],mean_omega,mean_nugget)

        posterior=(np.exp(liklihood)*prior_distribution)
     
        return(-posterior)




    
    def fit(self,xtrain,ytrain,mean_omega=-2.5,mean_nugget=10**-9):
        """
        Fit the model by finding MAP estimate of hyperparameters.
        Stores the optimal hyperparameters inside the object.
        """
        dimension = 2
        num_samples = 10
        lhs_samples = lhs(dimension, samples=num_samples)
        lowerbound1, upperbound1 = -4.8, -0.2
        lowerbound2, upperbound2 = -7.8, 0.8
        lhs_samples1=np.zeros(lhs_samples.shape)
        lhs_samples1[:,0]=lowerbound1+lhs_samples[:,0]*(upperbound1-lowerbound1)
        lhs_samples1[:,1]=lowerbound2+lhs_samples[:,1]*(upperbound2-lowerbound2)
        opt_hyper=[]
        optimum_hyperparameter_value=[]
        for i in range(len(lhs_samples1)):
            init_hyps=lhs_samples[i]
            hyps=minimize(self.negative_log_posterior,init_hyps,args=(xtrain,ytrain,-2.5,10**-3.5),method='Powell')
            opt_hyper.append(hyps.fun)
            optimum_hyperparameter_value.append(hyps.x)
        opt_hyper=np.array(opt_hyper)
        index=np.argmin(opt_hyper)
        self.hyperparameters_=optimum_hyperparameter_value[index]
        self.xtrain_=xtrain  ###I can use these for the other function without passing them again
        self.ytrain_=ytrain   ###puttting _ is just naming convention
        return  self
                       
                       
    def predict(self,xstar):   ###I can use hyperparameters,xtrain, ytrain stored in the fit 
        omega=self.hyperparameters_
        xtrain, ytrain=self.xtrain_, self.ytrain_
        n = len(xtrain)
        K = self.correlation(xtrain, xtrain, omega) + (10**omega[1]) * np.eye(n)
     
        # Ensure positive definiteness
        try:
            L = cholesky(K, lower=True)
        except np.linalg.LinAlgError:
            # Add small jitter if K is not PD
            jitter = 1e-8 * np.eye(n)
            L = cholesky(K + jitter, lower=True)

                # Solve for alpha = K^-1 ytrain efficiently
        alpha = cho_solve((L, True), ytrain)

        # Predictive mean
        K_star = self.correlation(xtrain, xstar, omega)
        f_star = K_star.T.dot(alpha)

        # Predictive variance
        v = cho_solve((L, True), K_star)
        var_f_star = self.correlation(xstar, xstar, omega) - K_star.T.dot(v)
        return f_star, var_f_star
    
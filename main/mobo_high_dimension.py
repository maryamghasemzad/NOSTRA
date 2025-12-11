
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

class MOBO_high_dimension(InformedGP):
    def __init__(self,param=1,mode='min'):
        super().__init__(param=param)
        if mode not in ["min", "max"]:
            raise ValueError("mode must be 'min' or 'max'")
        self.mode = mode
        self.weights_=None
        
        # wrappers for Pareto selection
    def get_pareto(self, data):
        if self.mode == "min":
            return self.get_pareto_minimize(data)
        else:
            return self.get_pareto_maximize(data)
        
    ###wrappers for hypevolume selection
    def hypervolume(self,PF,ref_point):
        if self.mode=='min':
            return self.Hypervolume_for_minimize(PF,ref_point)
        else:
            return self.Hypervolume_for_maximization(PF,ref_point)
        
        
    def get_pareto_minimize(self,data):
        is_pareto = np.ones(data.shape[0], dtype=bool)
        for i, cost in enumerate(data):
            if is_pareto[i]:
                is_pareto[is_pareto] = np.any(data[is_pareto] <= cost, axis=1)
                
        return is_pareto
    
    def get_pareto_maximize(self,data):
        is_pareto = np.ones(data.shape[0], dtype=bool)
        for i, cost in enumerate(data):
            if is_pareto[i]:
                is_pareto[is_pareto] = np.any(data[is_pareto] >= cost, axis=1)
                
        return is_pareto
    
    def Hypervolume_for_minimize(self,sorted_PF,Ref_point):
        area=0
        for i in range (len(sorted_PF)):
            if i!=len(sorted_PF)-1:
                if sorted_PF[i][0]==sorted_PF[i-1][0]:
                    if i!=0:
                        area+=(sorted_PF[i+1][0]-sorted_PF[i][0])*(Ref_point[1]-min(sorted_PF[i][1],sorted_PF[i-1][1]))
                    elif i==0:
                        area+=(sorted_PF[1][0]-sorted_PF[0][0])*(Ref_point[1]-min(sorted_PF[1][1],sorted_PF[0][1]))
                else:
                    area+=(sorted_PF[i+1][0]-sorted_PF[i][0])*(Ref_point[1]-sorted_PF[i][1])
            elif i==len(sorted_PF)-1:
                if sorted_PF[i][0]==sorted_PF[i-1][0]:
                    area+=(Ref_point[0]-sorted_PF[i][0])*(Ref_point[1]-min(sorted_PF[i][1],sorted_PF[i-1][1]))
                else:
                    area+=(Ref_point[0]-sorted_PF[i][0])*(Ref_point[1]-sorted_PF[i][1])
        return(area)
    
    
    def Hypervolume_for_maximization(self,sorted_PF,Ref_point):
        area=0
        i=0
        while i < len(sorted_PF):
            if i!=len(sorted_PF)-1:
                if sorted_PF[i][0]==sorted_PF[i+1][0]:
                    if i!=0:
                        (sorted_PF)
                        unique_first_components = sorted_PF[:, 0]==sorted_PF[i][0]
                        same_x=sorted_PF[unique_first_components]
                        max_y=max(same_x[:,1])
                        area+=(sorted_PF[i][0]-sorted_PF[i-1][0])*(max_y-Ref_point[1])
                        i=i+len(same_x)

                    elif i==0:
                        unique_first_components = sorted_PF[:, 0]==sorted_PF[i][0]
                        same_x=sorted_PF[unique_first_components]
                        max_y=max(same_x[:,1])
                        area+=(sorted_PF[i][0]-Ref_point[0])*(max_y-Ref_point[1])
                        i=i+len(same_x)

                else:
                  if i!=0:
                      area+=(sorted_PF[i][0]-sorted_PF[i-1][0])*(sorted_PF[i][1]-Ref_point[1])
                      i+=1
                  elif i==0:
                      area+=(sorted_PF[i][0]-Ref_point[0])*(sorted_PF[i][1]-Ref_point[1])
                      i+=1
            elif i==len(sorted_PF)-1:
                if sorted_PF[i][0]==sorted_PF[i-1][0]:
                #   continue
                    i+=1
                else:
                    area+=(sorted_PF[i][0]-sorted_PF[i-1][0])*(sorted_PF[i][1]-Ref_point[1])
                    i+=1

        return(area)
    

    def plot_pareto(self, PF, xlabel="y1", ylabel="y2"):
        """
        Plot the Pareto front.

        Parameters
        ----------
        PF : np.ndarray
            Array of shape (n_points, 2), the Pareto front points.
        xlabel : str, optional
            Label for the x-axis (default: "y1").
        ylabel : str, optional
            Label for the y-axis (default: "y2").
        """
        fig, ax = plt.subplots(figsize=(6, 5))

        ax.scatter(PF[:, 0], PF[:, 1], 
                   label="Pareto Front", 
                   c="red", marker="x", s=80)

        ax.set_xlabel(xlabel, fontsize=14, fontfamily="serif", labelpad=10)
        ax.set_ylabel(ylabel, fontsize=14, fontfamily="serif", labelpad=10)
        ax.tick_params(axis="x", colors="black")
        ax.tick_params(axis="y", colors="black")
        ax.legend()

        plt.tight_layout()
        plt.show()
        
        
    def trust_region(self,candidates,xtrain,ytrain1,ytrain2):  
        gp1=InformedGP().fit(xtrain,ytrain1)
        gp2=InformedGP().fit(xtrain,ytrain2)
        f_star1,var_f_star1=gp1.predict(candidates)
        f_star2,var_f_star2=gp2.predict(candidates)
        values=np.zeros((len(candidates),1000,2))
        for kk in range (0,len(candidates)):
            y_test1=np.random.normal(f_star1[kk], abs(var_f_star1[kk][kk]),1000)
            y_test2=np.random.normal(f_star2[kk], abs(var_f_star2[kk][kk]),1000)
            values[kk,:,0]=y_test1
            values[kk,:,1]=y_test2
        Pareto_X=[]
        for i in range(0,1000):
          candidate_points=values[:,i]
          pareto_front=self.get_pareto(candidate_points)
          pareto_candidates=candidate_points[pareto_front]
          x_values=candidates[pareto_front]
          Pareto_X.append(x_values)
        flattened_array = np.concatenate(Pareto_X)
        points_as_tuples = [tuple(point) for point in flattened_array]
        point_counts = Counter(points_as_tuples)  ###Here I can calculate how many times each point has been in pareto front
        a=[]
        for i in range(0,len(candidates)):
            a.append(point_counts[tuple(candidates[i])]) ####a is the weight given to each candidate
        self.weights_=a
        return self
    
    def plot_trust_region(self):
        a=self.weights_
        fig = plt.figure(figsize=(12, 12))
        ##Plot Histogram of frequency of being Pareto front
        ax = fig.add_subplot(111)
        X1, X2 =  np.meshgrid(np.linspace(-10,10, 50), np.linspace(-10, 10, 50))
        c=ax.contourf(X1,X2 ,np.array(a).reshape(X1.shape), levels=50, cmap='coolwarm')
        cbar=plt.colorbar(c)
        cbar.ax.tick_params(labelsize=12)  # Set font size for colorbar ticks
        for label in cbar.ax.get_yticklabels():
          label.set_fontfamily('serif')
        plt.xticks(fontsize=12,fontfamily='serif')
        plt.yticks(fontsize=12, fontfamily='serif')
        plt.xlabel('Input Variable 1', fontsize=16, fontfamily='serif')
        plt.ylabel('Input Variable 2', fontsize=16,fontfamily='serif')
        plt.show()

    def elbow_cluster(self,candidates,c_range):
        """
        c_range is the number of ranges to search for
        the optimum number of clusters
        """
        weights=self.weights_
        weights=np.array(weights)
        data=np.hstack((candidates,weights.reshape(-1,1)))
        scaler = StandardScaler()  ### Be careful , here the code  does standardization
        scaled_data = scaler.fit_transform(data)
      #  Determine the WCSS for a range of K values
        n_samples = data.shape[0]  # Number of data points
        K_range = range(1, c_range)  # K values from 1 to c_range
        wcss = []
        for K in K_range:
            kmeans = KMeans(n_clusters=K, random_state=42)
            kmeans.fit(scaled_data)
            wcss.append(kmeans.inertia_)
      # Automatically detect the elbow point using KneeLocator
        knee_locator = KneeLocator(K_range, wcss, curve="convex", direction="decreasing")
        optimal_K = knee_locator.elbow
        return(optimal_K)
    
    def apply_K_means(self,n_clusters,candidates):
        """
        This function returns the design space and 
        weights assigened to each of the candidates
        """
        weights=self.weights_
        weights=np.array(weights)
        data=np.hstack((candidates,weights.reshape(-1,1)))
        scaler=StandardScaler()
        scaled_data=scaler.fit_transform(data)
        kmeans=KMeans(n_clusters=n_clusters,random_state=42)
        labels=kmeans.fit_predict(scaled_data)
        centroids=kmeans.cluster_centers_
        centroids_orginal=scaler.inverse_transform(centroids)
        labeled_data=np.hstack((data,labels.reshape(-1,1)))  
        return(labeled_data)
    
    def next_sample(self,candidates,xtrain,ytrain1,ytrain2,n_clusters,function1,function2,Noise_level_1,Noise_level_2):
        ####Fit GP and predict the value for all the candidates
        gp1=InformedGP().fit(xtrain,ytrain1)
        f_star1,var_f_star1=gp1.predict(candidates)
        gp2=InformedGP().fit(xtrain,ytrain2)
        f_star2,var_f_star2=gp2.predict(candidates)
        labeled_data=self.apply_K_means(n_clusters,candidates)
        
        b=list(labeled_data)
        sorted_array=sorted(b,key=lambda x:x[-1])
        labeled_data=np.array(sorted_array)
        weight=labeled_data[:,2] 
        clusters=labeled_data[:,3]
        unique_fourth_values = np.unique(clusters)
        grouped_third_columns= {value:weight[clusters == value] for value in unique_fourth_values}
        grouped_third_columns_mean= {value:np.max( weight[clusters == value]) for value in unique_fourth_values}  
        initial_candidates=np.column_stack((ytrain1,ytrain2))
        is_pareto=self.get_pareto(initial_candidates)
        initial_pareto=initial_candidates[is_pareto]
        EHVI=np.zeros(len(candidates))
        HVIs=[]
        initial_sorted_pareto=sorted(initial_pareto,key=lambda x:x[0],reverse=False)
        initial_sorted_pareto=np.array(initial_sorted_pareto)
        for i in range(len(candidates)):
            y_test1=np.random.normal(f_star1[i],abs(var_f_star1[i][i]),10)
            y_test2=np.random.normal(f_star2[i],abs(var_f_star2[i][i]),10)
            HVI=np.zeros(len(y_test1))
            for j in range(len(y_test1)):
                secondary_candidates=np.append(initial_candidates,np.array([y_test1[j],y_test2[j]])).reshape(-1,2)
                is_pareto2=self.get_pareto(secondary_candidates)
                secondary_pareto=secondary_candidates[is_pareto2]
                secondary_sorted_pareto=sorted(secondary_pareto,key=lambda x:x[0],reverse=False)
                secondary_sorted_pareto=np.array(secondary_sorted_pareto)
                Ref_point_1=max(max(secondary_sorted_pareto[:,0]),max(initial_sorted_pareto[:,0]))
                Ref_point_2=max(max(secondary_sorted_pareto[:,1]),max(initial_sorted_pareto[:,1]))
                Refs_point=np.column_stack((Ref_point_1,Ref_point_2))
                a=self.hypervolume(np.array(secondary_sorted_pareto),Refs_point[0])
                b=self.hypervolume(np.array(initial_sorted_pareto),Refs_point[0])
                HVI[j]=a-b
            for j in range(n_clusters):
                if labeled_data[i][3]==j:
                    EHVI[i]=np.array(HVI).mean()*(list(grouped_third_columns_mean.values())[j])
                    HVIs.append(HVI)
        c1=np.where(EHVI==max(EHVI))[0]
        if np.array(candidates[c1[0]] in xtrain==True).any():
            return None   # 
        y_1=function1(candidates[c1[0]].reshape(-1,len(candidates[0])))+np.random.normal(0,Noise_level_1,1)
        y_2=function2(candidates[c1[0]].reshape(-1,len(candidates[0])))+np.random.normal(0,Noise_level_2,1)
        return(candidates[c1[0]],y_1,y_2)


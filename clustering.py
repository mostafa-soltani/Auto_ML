import pandas as pd 
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from scipy.cluster import hierarchy
from sklearn.cluster import DBSCAN,KMeans,AgglomerativeClustering
from scipy.spatial.distance import squareform, pdist
import kneed 

best_model = {}


def clustering(x = None,df = None,epsilon = 2 ,min_sam = 4,columns=None,max_k = 10,n_cluster = 3 ,auto_k = False):
    def visual_hierarchy(x):
        scaler = StandardScaler()
        x = scaler.fit_transform(x)
        print('==== hierarchy is running ====')
        
        dist = pdist(x , metric = 'euclidean')
        dist = dist.reshape(-1,1)
        print(dist.shape)
        Z = hierarchy.linkage(dist , method = 'complete')
        fig = plt.figure(figsize = (15,48))

        hierarchy.dendrogram(
            Z,
            leaf_font_size = 10,
            orientation = 'right'
        )

        plt.title('hierarchy dendrogram ')
        plt.show()


        agglom = AgglomerativeClustering(n_clusters = 6, linkage = 'complete')
        agglom.fit(dist)

        return agglom

    def visual_DBSCAN(x,epsilon = 2 ,min_sam = 4):
        scaler = StandardScaler()
        x = scaler.fit_transform(x)
        print('==== DBSCAN is running ====')
        db = DBSCAN(eps = epsilon, min_samples = min_sam)
        db.fit(x)
        labels = db.labels_

        core_sample_mask = np.zeros_like(labels,dtype = bool)
        core_sample_mask[db.core_sample_indices_] = True

        unique_labels = set(labels)
        
        color = plt.cm.Spectral(np.linspace(0,1,len(unique_labels)))

        x = scaler.inverse_transform(x)

        for k,col in zip(unique_labels,color):
            if k == -1:
                col = 'k'
            class_member_mask = (labels == k)

            xy = x[class_member_mask & core_sample_mask]
            plt.scatter(xy[:,0],xy[:,1], s = 50, c = [col], marker = u'o', alpha = 0.5)

            xy = x[class_member_mask & ~ core_sample_mask]
            plt.scatter(xy[:,0],xy[:,1], s = 50 , c = [col], marker = u'o', alpha = 0.5)

        plt.title('DBSCAN clustering density')
        plt.show()

        return db

    def visual_KMeans(
        df,
        columns=None,
        max_k = 10,
        n_cluster = 3 ,
        auto_k = False
        ):

        print('==== KMeans is running ====')
        
        # choose the columns
        if columns == None:
            columns = df.columns[:3]
            x = df[columns].values

        # scale the data
        scaler = StandardScaler()
        x = scaler.fit_transform(x)

        # choose the best k by it self
        if auto_k:
            # choose the wcss
            wcss = []
            k_values = range(1,max_k+1)
            for k in k_values:
                km = KMeans(n_clusters = k, random_state = 42)
                km.fit(x)
                wcss.append(km.inertia_)

            
            kneedle = kneed.KneeLocator(k_values,wcss,curve = 'convex',direction = 'decreasing')
            best_k = kneedle.knee
            print(f'best k is {best_k}')

            km = KMeans(n_clusters = best_k ,random_state = 42)
            labels = km.fit_predict(x)

            plt.axvline(best_k, color='red', linestyle='--', label=f'Best K={best_k}')
            plt.plot(k_values, wcss, 'bo-')
            plt.xlabel('Number of clusters (K)')
            plt.ylabel('Within-Cluster Sum of Squares (WCSS)')
            plt.title('Elbow Method For Optimal K')
            plt.legend()
            plt.show()
            
        else:
            km = KMeans(n_clusters = n_cluster,random_state = 42)
            labels = km.fit_predict(x)

        centroids = km.cluster_centers_
        centroids_plot = scaler.inverse_transform(centroids)
        x = scaler.inverse_transform(x)

        # 2D version 
        fig = plt.figure(figsize = (7,5))
        plt.scatter(
            x[:,0],
            x[:,1],
            c = labels,
            s = 40,
            marker = 'o',
            alpha = 0.5
        )
        # centroid 2D
        plt.scatter(
            centroids_plot[:,0],
            centroids_plot[:,1],
            c = 'red',
            s = 80,
            marker = 'X',
            alpha = 0.5
        )

        plt.xlabel(columns[0],fontsize = 12)
        plt.ylabel(columns[1],fontsize = 12)
        plt.title('2D visualization ')
        plt.show()

        # 3D version
        if len(columns) >=3:
            fig = plt.figure(figsize = (8,6))
            ax = fig.add_subplot(111,projection = '3d')

            ax.scatter(
                x[:,0],
                x[:,1],
                x[:,2],
                c = labels,
                s = 50,
                marker = 'o',
                alpha = 0.7
            )

            # centroid 3D
            ax.scatter(
                centroids_plot[:,0],
                centroids_plot[:,1],
                centroids_plot[:,2],
                c = 'red',
                s = 80,
                marker = 'X',
                alpha = 0.7
            )


            ax.set_xlabel(columns[0])
            ax.set_ylabel(columns[1])
            ax.set_zlabel(columns[2])

            ax.view_init(elev = 45, azim = 150)

            plt.show()
        
        return km , labels , centroids
    dbscan = visual_DBSCAN(x,epsilon,min_sam)
    hierarchy_model = visual_hierarchy(x)
    kmeans = visual_KMeans(df,columns,max_k,n_cluster,auto_k)

    return dbscan , hierarchy_model , kmeans
import pandas as pd
import numpy as np 
from regression import regression
from classification import classification
from clustering import clustering

def run(
         train_x = None,
         train_y = None,
         test_x = None,
         test_y = None,
         x = None,
         df = None,
         score = None,
         epsilon = 2,
         min_sam = 4,
         columns=None,
         max_k = 10,
         n_cluster = 3,
         auto_k = False,
         task = None):
    #if task.lower() == 'regression' or 'Regresstion' or 'regressor':
        #best_model = regression(train_x,train_y,test_x,test_y,score)

        #best_name  = max(best_model,key = lambda name: best_model[name]['scores']['r2_score'])
        #print(f'the best model for this dataset is {best_name}')
        #r2_score_ = best_model[best_name]['scores']['r2_score']
        #print(f'and the score based on r2 score is {r2_score_}')
            
        #return best_model[best_name]['model']
    
    
    if task.lower() == 'classification' or 'Classification' or 'classifier':
        best_model = classification(train_x,train_y,test_x,test_y,score)

        best_name = max(best_model,key = lambda name: best_model[name]['scores']['accuracy_score'])
        print(f'the best model for this dataset is {best_name}')
        accuracy_score_ = best_model[best_name]['scores']['accuracy_score']
        print(f'and the score based on accuracy score is {accuracy_score_}')
        
        return best_model[best_name]['model']
    
    if task.lower() == 'clustering' or 'Clustering' or 'cluster':
        visual_DBSCAN ,visual_hierarchy , visual_KMeans  = clustering(x = None,df = None,epsilon = 2 ,min_sam = 4,columns=None,max_k = 10,n_cluster = 3 ,auto_k = False)
        km,labels,centroids = visual_KMeans(
                df = df,
                columns = columns,
                max_k = max_k,
                n_cluster = n_cluster,
                auto_k = auto_k
            )
            
    best_model['kmeans'] = {
                'model':km,
                'labels':labels,
                'centroids':centroids
            }

    if x is None or epsilon is None or min_sam is None:
        raise ValueError('for DBSCAN you should fill x , epsilon and min_sam')
    
    db = visual_DBSCAN(x = x,
                        epsilon = epsilon,
                        min_sam = min_sam)

    best_model['dbscan'] = {
            'model':db,
            'labels':db.labels_
        }

    if x is None  :
        raise ValueError('for hierarchy you must fill x ')
    
    agglom = visual_hierarchy(x = x)

    best_model['hierarchy'] = {
            'model':agglom

            }

    print('please intrer the best model you want to use: (KMeans, DBSCAN, hierarchy)')
    b = input('==> ')
    if b == 'kmeans' or 'KMeans' or 'km' or 'mean' or 'k':
            return best_model['kmeans']['model']
    else:
        print(Exception)

    if b == 'dbscan' or 'DBSCAN' or 'db' or 'scan':
        return best_model['dbscan']['model']
    else:
        raise Exception
import pandas as pd
import numpy as np 
from preprocess import preprocess_x
from gridsearch import grid_search
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier,GradientBoostingClassifier,ExtraTreesClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score,f1_score
from sklearn.pipeline import Pipeline

best_model = {}




models = {
    'DecisionTree':{
        'model': DecisionTreeClassifier(random_state = 42),
        'param_grid':{
            'criterion':['gini', 'entropy', 'log_loss'],
            'min_samples_leaf':[2,4,6,5,8,7]}
    },
    'RandomForestClassifier':{
        'model': RandomForestClassifier(random_state = 42),
        'param_grid':{
            'n_estimators':[50,90,100,120,150,200],
            'criterion':['gini', 'entropy', 'log_loss'],
            'min_samples_leaf':[2,3,4,5,6,7,8]
        }
    },
    'Gradientboostingclassifier':{
        'model': GradientBoostingClassifier(random_state = 42),
        'param_grid':{
            'loss':['log_loss', 'exponential'],
            'learning_rate':[0.001,0.01,0.1],
            'n_estimators':[50,10,150,200]
        }
    },
    'ExtraTree':{
        'model':ExtraTreesClassifier(random_state = 42),
        'param_grid':{
            'n_estimators':[50,100,150,200],
            'criterion':['gini', 'entropy', 'log_loss'],
            'min_samples_leaf':[2,3,4,5,6,7,8]
        }
    },
    'Knn':{
        'model':KNeighborsClassifier(),
        'param_grid':{
            'n_neighbors':[2,3,4,5,6,7,8],
            'weights':['uniform', 'distance'],
            'algorithm':['auto', 'ball_tree', 'kd_tree', 'brute'],
            'leaf_size':[10,15,20,25,30,35]
        }
    },
    'svm':{
        'model':SVC(),
        'param_grid':{
            'C':[0.001,0.01,0.1,1,10,50,100],
            'kernel':['linear', 'poly', 'rbf', 'sigmoid'],
            'degree':[1,2,3]
        }
    }
}


decision_tree_classifier          = list(models.items())[0]
random_forest_classifier          = list(models.items())[1]#random-forest-classifier
gradient_boosting_classifier      = list(models.items())[2]#gradient-boosting-classifier
extra_tree_classifier             = list(models.items())[3]#extra-tree-classifier
k_neares_neghibors_classifier     = list(models.items())[4]#knn classiifier
support_vector_machine_classifier = list(models.items())[5]#support-vector-machine classifier

def classification(train_x,train_y,test_x,test_y,score):


    def decisiontree_cf_func(train_x,train_y,test_x,test_y, score = False):
        model = decision_tree_classifier[1]['model']
        param_grid = decision_tree_classifier[1]['param_grid']

        print('==== decision tree is running ====')

        preprocessor = preprocess_x(train_x)
        try:

            pipe = Pipeline([
                ('preprocess',preprocessor),
                ('model',model)
            ])
            prametr = {f'model__{k}':v for k,v in param_grid.items()}
            grid = grid_search(pipe,prametr,scoring = 'accuracy',cv = 5)
            grid.fit(train_x,train_y)
        
            best_grid = grid.best_estimator_

            yhat = best_grid.predict(test_x)
            score = accuracy_score(test_y,yhat)
            f1__score = f1_score(test_y,yhat)

            if score == True:
                print(f'accuracy score and f1 score for decisiontree is {score}, {f1__score}')
                #print(f'f1 score for decisiontree is {f1__score}')

            
            
            best_model['decisiontree'] = {
                'model':best_grid, 
                'scores':{
                    'accuracy_score':score,
                    'f1_score':f1__score
                }}
            
            return best_model 

        except Exception as e:
            raise e
            return None
        





    def randomforest_cf_func(train_x,train_y,test_x,test_y,score = False):
        model = random_forest_classifier[1]['model']
        param_grid = random_forest_classifier[1]['param_grid']

        print('==== random forest classifier is running ====')

        preprocessor = preprocess_x(train_x)

        try:
            pipe = Pipeline([
                ('preprocess',preprocessor),
                ('model',model)
            ])

            parametr = {f'model__{k}':v for k,v in param_grid.items()}
            
            grid = grid_search(pipe,parametr,scoring = 'accuracy',cv = 5)
            grid.fit(train_x,train_y)
            best_grid = grid.best_estimator_

            yhat = best_grid.predict(test_x)

            score = accuracy_score(test_y,yhat)
            f1__score = f1_score(test_y,yhat)

            if score == True:
                print(f'accuracy score and f1 score for decisiontree is {score}, {f1__score}')
                #print(f'f1 score for randomforest is {f1__score}')

            best_model['randomforest'] = {
                'model':best_grid,
                'scores':{
                    'accuracy_score':score,
                    'f1_score':f1__score 
                }}
            
            return best_model

        except Exception as e:
            raise e
            return None



    def gradientb_cf_func(train_x,train_y,test_x,test_y,score = False):
        model = gradient_boosting_classifier[1]['model']
        param_grid = gradient_boosting_classifier[1]['param_grid']

        print('==== gradient boosting classifier is running ====')

        preprocessor = preprocess_x(train_x)
        try:

            pipe = Pipeline([
                ('preprocess',preprocessor),
                ('model',model)
            ])
            parametr = {f'model__{k}':v for k,v in param_grid.items()}
            grid = grid_search(pipe, parametr,scoring = 'accuracy', cv = 5)
            grid.fit(train_x,train_y)
            best_grid = grid.best_estimator_
        
            yhat = best_grid.predict(test_x)
        
            score = accuracy_score(test_y,yhat)
            f1__score = f1_score(test_y,yhat)

            if score == True:
                print(f'accuracy score and f1 score for decisiontree is {score}, {f1__score}')            
                #print(f'f1 score for gradientboosting is {f1__score}')

            best_model['gradientboosting'] = {
                'model':best_grid,
                'scores':{
                    'accuracy_score':score,
                    'f1_score':f1__score 
                }}
            return best_model
        except Exception as e:
            raise e
            return None
        



    def extra_tree_cf_func(train_x,train_y,test_x,test_y,score = False):
        model = extra_tree_classifier[1]['model']
        param_grid = extra_tree_classifier[1]['param_grid']

        print('==== extra tree is running ====')

        preprocessor = preprocess_x(train_x)

        try:

            pipe = Pipeline([
                ('preprocessor',preprocessor),
                ('model',model)
            ])
        
            parametr = {f'model__{k}':v for k,v in param_grid.items()}
            
            grid = grid_search(pipe ,parametr ,scoring = 'accuracy',cv = 5)
            grid.fit(train_x,train_y)
            best_grid = grid.best_estimator_
        
            yhat = best_grid.predict(test_x)
        
            score = accuracy_score(test_y,yhat)
            f1__score = f1_score(test_y,yhat)
        
            if score == True:
                print(f'accuracy score and f1 score for decisiontree is {score}, {f1__score}')            
                #print(f'f1 score for extratree is {f1__score}')

        
            best_model['extratree'] = {
                'model':best_grid,
                'scores':{
                    'accuracy_score':score,
                    'f1_score':f1__score
                }
            }

            return best_model

        except Exception as e:
            raise e
            return None
        

    def knn_cf_func(train_x,train_y,test_x,test_y,score = False):
        model = k_neares_neghibors_classifier[1]['model']
        param_grid = k_neares_neghibors_classifier[1]['param_grid']

        print('==== knn classifier is running ====')

        preprocessor = preprocess_x(train_x)

        try:
            pipe = Pipeline([
                ('preprocessor',preprocessor),
                ('model',model)
            ])

            parametr = {f'model__{k}':v for k,v in param_grid.items()}
            
            grid = grid_search(pipe, parametr, scoring = 'accuracy', cv = 5)
            grid.fit(train_x,train_y)

            best_grid = grid.best_estimator_

            yhat = best_grid.predict(test_x)

            score = accuracy_score(test_y,yhat)
            f1__score = f1_score(test_y,yhat,average='weighted')

            if score == True:
                print(f'accuracy score and f1 score for knn is {score}, {f1__score}')
                #print(f'f1 score for knn is {f1__score}')

            best_model['knn']={
                'model': best_grid,
                'scores':{
                    'accuracy_score':score,
                    'f1_score':f1__score
                }
            }

            return best_model

        except Exception as e:
            raise e
            return None
        

    def svm_cf_func(train_x,train_y,test_x,test_y,score = False):
        model = support_vector_machine_classifier[1]['model']
        param_grid = support_vector_machine_classifier[1]['param_grid']

        print('==== support-vector-machine is running ====')

        preprocessor = preprocess_x(train_x)

        try:
            pipe = Pipeline([
                ('preprocessor', preprocessor),
                ('model',model)
            ])

            parametr = {f'model__{k}':v for k,v in param_grid.items()}
            
            grid = grid_search(pipe,parametr,scoring = 'accuracy', cv = 5)

            grid.fit(train_x,train_y)

            best_grid = grid.best_estimator_

            yhat = best_grid.predict(test_x)

            score = accuracy_score(test_y, yhat)
            f1__score = f1_score(test_y,yhat)

            if score == True:
                print(f'accuracy score and f1 score for svm is {score}, {f1__score}')
                #print(f'f1 score for svm is {f1__score}')

            best_model['svm'] = {
                'model': best_grid,
                'scores':{
                    'accuracy_score': score,
                    'f1_score': f1__score
                }
            }

            return best_model

        except Exception as e:
            raise e

        
    best_model = decisiontree_cf_func(train_x,train_y,test_x,test_y,score)
    best_model = randomforest_cf_func(train_x,train_y,test_x,test_y,score)
    best_model = gradientb_cf_func(train_x,train_y,test_x,test_y,score)
    best_model = extra_tree_cf_func(train_x,train_y,test_x,test_y,score)
    best_model = svm_cf_func(train_x,train_y,test_x,test_y,score)
    best_model = knn_cf_func(train_x,train_y,test_x,test_y,score)
    
    return best_model
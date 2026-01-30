import pandas as pd 
import numpy as np
from sklearn.ensemble import RandomForestRegressor,GradientBoostingRegressor,ExtraTreesRegressor
from sklearn.linear_model import LinearRegression, Lasso, Ridge
from sklearn.metrics import r2_score,mean_absolute_error,mean_squared_error
from sklearn.svm import SVR
from sklearn.pipeline import Pipeline
from preprocess import preprocess_x
from gridsearch import grid_search

best_model = {}

models = {'linear_regression':{
        'model':LinearRegression(),
        'param_grid':{}
    },
    'randomforest':{
        'model' : RandomForestRegressor(random_state = 42),
        'param_grid':{
            'n_estimators':[50,10,150,200],
            'criterion':['squared_error', 'absolute_error', 'friedman_mse', 'poisson'],
            'min_samples_leaf':[2,3,4,5,6],
            'max_depth':[2,3]
        }
    },
    'gradientboosting':{
        'model': GradientBoostingRegressor(random_state = 42),
        'param_grid':{
            'loss':['huber', 'absolute_error', 'quantile', 'squared_error'],
            'learning_rate':[0.001,0.01,0.1,0.5,0.9],
            'n_estimators':[50,100,150,200],
        }
    },
    'extratree':{
        'model': ExtraTreesRegressor(),
        'param_grid':{
            'criterion':['squared_error', 'friedman_mse', 'absolute_error', 'poisson'],
            'n_estimators':[50,100,150,200],
            'min_samples_leaf':[2,3,4,5,6,7]
        }
    },
    'svr':{
        'model': SVR(),
        'param_grid':{
            'kernel':['linear', 'poly', 'rbf', 'sigmoid'],
            'degree':[1,2,3],
            'gamma':['scale', 'auto'],
            'epsilon':[0.01,0.1,0.5,1]
        }
    },
    'Lasso':{
        'model':Lasso(),
        'param_grid':{
            'alpha':[0.001,0.01,0.1,0.5,1,3,4]
        }
    },
    'Ridge':{
        'model':Ridge(),
        'param_grid':{
            'alpha':[0.001,0.01,0.1,0.5,1,3,4]
        }
    }

}



linear_regression_regressor       = list(models.items())[0]#simple_linear_regressor
random_forest_regressor           = list(models.items())[1]#random-forest-regressor
gradient_boosting_regressor       = list(models.items())[2]#gradient-boosting-regressor
extra_tree_regressor              = list(models.items())[3]#extra-tree-regressor
support_vector_machine_regressor  = list(models.items())[4]#support-vector-machine regressor
lasso                             = list(models.items())[5]#lasso regressor
ridge                             = list(models.items())[6]#ridge regressor


def regression(train_x,train_y,test_x,test_y,score):
    best_model = {}
    def linear_regrssion_r_func(train_x =None,train_y = None,test_x = None,test_y = None, score = False):
        name = linear_regression_regressor[0]
        model = linear_regression_regressor[1]['model']
        param_grid = linear_regression_regressor[1]['param_grid']

        print(f'==== {name} is running ====')

        preprocessor1 = preprocess_x(train_x)

        try:
            pipe = Pipeline([
                ('preprocssor',preprocessor1),
                ('model',model)
            ])
        
            pipe.fit(train_x,train_y)
            
            yhat = pipe.predict(test_x)
        
            r2score = r2_score(test_y,yhat)
            mae = mean_absolute_error(test_y,yhat)
            mse = mean_squared_error(test_y, yhat)

            if score:
                print(f'r2 score is {r2score}')
                print(f'mean abslute error is {mae}')
                print(f'mean squerd error is {mse}')
        
            best_model[name] = {
                'name':name,
                'model':pipe,
                'scores':{
                    'r2_score':r2score,
                    'mean-absolute-error':mae,
                    'mean-squared-error':mse
                }
            }

            return best_model

        except Exception as e:
            raise e
            return None
        


    def random_forest_r_func(train_x, train_y,test_x,test_y,score = False):
        name = random_forest_regressor[0]
        model = random_forest_regressor[1]['model']
        param_grid = random_forest_regressor[1]['param_grid']

        print(f'==== {name} is running ====')

        prprocssor = preprocess_x(train_x)

        try:

            pipe = Pipeline([
                ('preprocessor',prprocssor),
                ('model',model)
            ])
        
            parametr = {f'model__{k}':v for k,v in param_grid.items()}
        
            grid = grid_search(pipe,parametr,scoring = 'r2', cv = 5)
        
            grid.fit(train_x,train_y)
            best_grid = grid.best_estimator_
        
            yhat = best_grid.predict(test_x)
        
            r2__score = r2_score(test_y,yhat)
            mae = mean_absolute_error(test_y,yhat)
            mse = mean_squared_error(test_y,yhat)
        
            if score:
                print(f'r2 score is {r2__score}')
                print(f'mean abslute error is {mae}')
                print(f'mean squerd error is {mse}')
        
            best_model[name] = {
                'name':name,
                'model':best_grid,
                'scores':{
                    'r2_score':r2__score,
                    'mean-absolute-error':mae,
                    'mean-squared-error':mse
                }
            }
        
            return best_model
            
        except Exception as e:
            raise e 
            return None

        
        

    def gradient_r_func(train_x,train_y,test_x,test_y, score = False):
        name = gradient_boosting_regressor[0]
        model = gradient_boosting_regressor[1]['model']
        param_grid = gradient_boosting_regressor[1]['param_grid']

        print(f'==== {name} is running ====')

        preprocessor = preprocess_x(train_x)

        try:

            pipe = Pipeline([
                ('preprocessor',preprocessor),
                ('model',model)
            ])
        
            parametr = {f'model__{k}':v for k,v in param_grid.items()}
            
            grid = grid_search(
                pipe,
                parametr,
                scoring = 'r2',
                cv = 5
            )

            grid.fit(train_x,train_y)
            best_grid = grid.best_estimator_
        
            yhat = best_grid.predict(test_x)
        
            r2__score = r2_score(test_y,yhat)
            mae = mean_absolute_error(test_y,yhat)
            mse = mean_squared_error(test_y,yhat)
        
            if score:
                print(f'r2 score is {r2__score}')
                print(f'mean abslute error is {mae}')
                print(f'mean squerd error is {mse}')
        
            best_model[name] = {
                'name': name,
                'model':best_grid,
                'scores':{
                    'r2_score':r2__score,
                    'mean-absolute-error':mae,
                    'mean-squared-error':mse
                }
            }

            return best_model

        except Exception as e:
            raise e
            return None
        
    def extra_tree_r_func(train_x,train_y,test_x,test_y, score = False):
        name = extra_tree_regressor[0]
        model = extra_tree_regressor[1]['model']
        param_grid = extra_tree_regressor[1]['param_grid']

        print(f'==== {name} is running ====')

        preprocessor = preprocess_x(train_x)

        try:

            pipe = Pipeline([
                ('preprocessor',preprocessor),
                ('model',model)
            ])

            parametr = {f'model__{k}':v for k,v in param_grid.items()}
            grid = grid_search(pipe,parametr,scoring = 'r2',cv= 5)
            grid.fit(train_x,train_y)
            best_grid = grid.best_estimator_
            yhat = best_grid.predict(test_x)
        
            r2__score = r2_score(test_y,yhat)
            mae = mean_absolute_error(test_y,yhat)
            mse = mean_squared_error(test_y,yhat)
        
            if score:
                print(f'r2 score is {r2__score}')
                print(f'mean abslute error is {mae}')
                print(f'mean squerd error is {mse}')
        
            best_model[name] = {
                'name':name,
                'model': best_grid,
                'scores':{
                    'r2_score':r2__score,
                    'mean-absolute-error':mae,
                    'mean-squared-error':mse
                }
            }
        
            return best_model

        except Exception as e:
            raise 
            return None
        

    def svr_r_func(train_x,train_y,test_x,tes_y, score = False):
        name = support_vector_machine_regressor[0]
        model = support_vector_machine_regressor[1]['model']
        param_grid = support_vector_machine_regressor[1]['param_grid']

        print(f'==== {name} is running ====')

        preprocessor = preprocess_x(train_x)

        try:
            pipe = Pipeline([
                ('preprocessor',preprocessor),
                ('model',model)
            ])
            parametr = {f'model__{k}':v for k,v in param_grid.items()}
            grid = grid_search(pipe,parametr,scoring = 'r2',cv = 5)
            grid.fit(train_x,train_y)
            best_grid = grid.best_estimator_

            yhat = best_grid.predict(test_x)

            r2__score = r2_score(test_y,yhat)
            mae = mean_absolute_error(test_y,yhat)
            mse = mean_squared_error(test_y, yhat)

            if score:
                print(f'r2 score is {r2__score}')
                print(f'mean abslute error is {mae}')
                print(f'mean squerd error is {mse}')

            best_model[name] = {
                'name':name,
                'model':best_grid,
                'scores':{
                    'r2_score':r2__score,
                    'mean-absolute-error':mae,
                    'mean-squared-error':mse
                }
            }

            return best_model
        except Exception as e:
            raise e
            return None
        

    def lasso_r_func(train_x,train_y,test_x,test_y, score = False):
        name = lasso[0]
        model = lasso[1]['model']
        param_grid = lasso[1]['param_grid']

        print(f'==== {name} is runnung ====')

        preprocessor = preprocess_x(train_x)

        try:
            pipe = Pipeline([
                ('preprocessor',preprocessor),
                ('model',model)
            ])

            parametr = {f'model__{k}':v for k,v in param_grid.items()}
            
            grid = grid_search(pipe,parametr,scoring = 'r2',cv = 5)
            grid.fit(train_x,train_y)
            best_grid = grid.best_estimator_
            yhat = best_grid.predict(test_x)

            r2__score = r2_score(test_y,yhat)
            mae = mean_absolute_error(test_y,yhat)
            mse = mean_squared_error(test_y,yhat)

            if score:
                print(f'r2 score is {r2__score}')
                print(f'mean abslute error is {mae}')
                print(f'mean squerd error is {mse}')

            best_model[name] = {
                'name':name,
                'model':best_grid,
                'scores':{
                    'r2_score':r2__score,
                    'mean-absolute-error':mae,
                    'mean-squared-error':mse
                }
                
            }

            return best_model

        except Exception as e:
            raise e
            return None
        


    def ridge_r_func(train_x,train_y,test_x,test_y, score = False):
        name = ridge[0]
        model = ridge[1]['model']
        param_grid = ridge[1]['param_grid']

        print(f'==== {name} is running ====')

        preprocessor = preprocess_x(train_x)

        try:
            pipe = Pipeline([
                ('preprocessor',preprocessor),
                ('model',model)
            ])

            parametr = {f'model__{k}':v for k,v in param_grid.items()}
                
            grid = grid_search(pipe, parametr, scoring = 'r2', cv = 5)
            grid.fit(train_x,train_y)
            best_grid = grid.best_estimator_

            yhat = best_grid.predict(test_x)

            r2__score = r2_score(test_y,yhat)
            mae = mean_absolute_error(test_y,yhat)
            mse = mean_squared_error(test_y,yhat)

            if score:
                print(f'r2 score is {r2__score}')
                print(f'mean abslute error is {mae}')
                print(f'mean squerd error is {mse}')

            best_model[name] = {
                'name':name,
                'model':best_grid,
                'scores':{
                    'r2_score':r2__score,
                    'mean-absolute-error':mae,
                    'mean-squared-error':mse
                }
            }

            return best_model

        except Exception as e:
            raise e
            return None
    best_model = linear_regrssion_r_func(train_x,train_y,test_x,test_y,score)
    best_model = random_forest_r_func(train_x,train_y,test_x,test_y,score)
    best_model = extra_tree_r_func(train_x,train_y,test_x,test_y,score)
    best_model = gradient_r_func(train_x,train_y,test_x,test_y,score)
    best_model = svr_r_func(train_x,train_y,test_x,test_y,score)
    best_model = lasso_r_func(train_x,train_y,test_x,test_y,score)
    best_model = ridge_r_func(train_x,train_y,test_x,test_y,score)

    return best_model

        

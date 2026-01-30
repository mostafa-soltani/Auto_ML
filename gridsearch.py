from sklearn.model_selection import GridSearchCV



def grid_search(pipe,param_grid,scoring,cv):
    try:
        grid = GridSearchCV(
            estimator = pipe ,
            param_grid = param_grid,
            scoring = scoring,
            cv = cv,
            n_jobs = -1,
            error_score = 'raise'
        )
        return grid
    except Exception as e:
        raise e

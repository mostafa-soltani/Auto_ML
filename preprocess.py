import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer

def preprocess_x(x):
    if isinstance(x, np.ndarray):
        x = pd.DataFrame(x)

    num_colm = x.select_dtypes(include = ['int64','float64']).columns
    cat_colm = x.select_dtypes(include = ['object','category','bool']).columns

    num_pipe = Pipeline([
        ('imputer',SimpleImputer(strategy = 'median')),
        ('scaler',StandardScaler())
        
    ])

    cat_pipe = Pipeline([
        ('imputer',SimpleImputer(strategy = 'most_frequent')),
        ('encoder',OneHotEncoder(sparse_output= False, handle_unknown='ignore'))
    ])

    return ColumnTransformer([
        ('num',num_pipe,num_colm),
        ('cat',cat_pipe,cat_colm)
    ])

def preprocss_y(y):
    if y.dtype == int or float:
        scaler = StandardScaler()
        y = scaler.fit_transform(y)

    else:
        encoder = LabelEncoder()
        y = encoder.fit_transform(y)
    return y
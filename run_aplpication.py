import application 
import pandas as pd
from sklearn.model_selection import train_test_split
from preprocess import preprocss_y




path = 'C:/Users/PARDAZESHGARAN/Desktop/iris.data.csv'
path2 = 'data.csv'

df = pd.read_csv(path2)

x = df[['radius_mean', 'texture_mean', 'perimeter_mean',   
       'area_mean', 'smoothness_mean', 'compactness_mean', 'concavity_mean', 
       'concave points_mean', 'symmetry_mean', 'fractal_dimension_mean',     
       'radius_se', 'texture_se', 'perimeter_se', 'area_se', 'smoothness_se',
       'compactness_se', 'concavity_se', 'concave points_se', 'symmetry_se', 
       'fractal_dimension_se', 'radius_worst', 'texture_worst',
       'perimeter_worst', 'area_worst', 'smoothness_worst',
       'compactness_worst', 'concavity_worst', 'concave points_worst',       
       'symmetry_worst', 'fractal_dimension_worst']]
y = df[['diagnosis']].values

y = preprocss_y(y).ravel()

train_x,test_x,train_y,test_y = train_test_split(x,y,test_size=0.2,random_state=42)

best_model = application.run(task='classification',train_x=train_x,train_y=train_y,test_x=test_x,test_y=test_y,score=True)
import pandas as pd 
import numpy as np 
import matplotlib.pyplot as plt 
import seaborn as sns 
from sklearn.pipeline import Pipeline 
from sklearn.preprocessing import FunctionTransformer, StandardScaler , OrdinalEncoder , OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split 
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.ensemble import RandomForestRegressor 
from sklearn.model_selection import RandomizedSearchCV
import joblib 







 # Step 1 :- Trying to understand about the data and its structure 
df= pd.read_csv("Student Social Media And Mental Health Impact.csv")
print (df.shape)
print (df.head(3))
print (df.isnull().sum())
print(df.duplicated().sum())
print(df.info())
print(df.describe())
print (df.columns)

# Step 2 :- Will now perform EDA on the data to understand the relationship between the features and the target variable .

# Note :- Before predicting anything , we will first check if our Target Variable  is centralized , left skewed or right skewed 

sns.histplot(df["Mental_Health_Score"], kde=True)
plt.show()
sns.heatmap(df.corr(numeric_only=True), annot=True)
plt.show()
print ( df["Stress_Level"].unique())
order=['Low', 'Medium', 'High', 'Very High']
sns.boxplot(x='Stress_Level', y='Mental_Health_Score', data=df, order=order)
plt.show()
sns.scatterplot(x="Avg_Daily_Usage_Hours", y="Mental_Health_Score", data=df)
plt.show()
sns. scatterplot( x="Sleep_Hours_Per_Night",y="Mental_Health_Score", data=df)
plt.show()
platforms_counts = df["Most_Used_Platform"].value_counts()
sns.countplot(x="Most_Used_Platform", data=df, order=platforms_counts.index)
plt.show()

# Now we will check the Outliers in the data  by IQR ( Interquartile Range ) method and will remove them from the data to improve the model performance

num_features= df.select_dtypes(include="number")
print(num_features)
Q1=num_features.quantile(0.25)
Q3=num_features.quantile(0.75)
IQR=Q3-Q1

Lower_Bound=Q1-1.5*IQR
Upper_Bound=Q3+1.5*IQR

Outliers= (num_features < Lower_Bound) | (num_features > Upper_Bound)
print(Outliers.sum())

# Now we will perform Data Cleaning 

df= df.drop_duplicates()
df["Physical_Activity_Hours"]= df["Physical_Activity_Hours"].clip(lower=0)
num_cols= df.select_dtypes(include="number")
print(num_cols.skew())

# Now we will perform Feature Engineering Step 
top_countries=df["Country"].value_counts().index[:10].tolist()

def grouping_countries(country):
    if country in top_countries:
        return country
    else:
        return "Other"
    

df["Grouped_countries"]=df["Country"]= df["Country"].apply(grouping_countries)
print(df["Grouped_countries"].value_counts())

# Now we will create column transformer and Pipeline 

skews_cols =["Study_Hours"]
other_numeric_cols= ["Age", "Avg_Daily_Usage_Hours", "Sleep_Hours_Per_Night", "Physical_Activity_Hours","Daily_Unlocks"]
ordinal_cols= ["Stress_Level"]
normal_cols=["Gender", "Academic_Level", "Most_Used_Platform", "Grouped_countries","Purpose_Of_Use"]
feature_cols= skews_cols + other_numeric_cols + ordinal_cols + normal_cols
x=df[feature_cols]
y=df["Mental_Health_Score"]


skew_pipeline= Pipeline(steps=[("Log_Transform", FunctionTransformer(np.log1p)), ("Scaler", StandardScaler())])

plain_numeric_pipeline= Pipeline(steps=[("Scaler", StandardScaler())])

ordinal_pipeline=Pipeline(steps=[("encoder" , OrdinalEncoder(categories=[['Low', 'Medium', 'High', 'Very High']]))])

nominal_pipeline=Pipeline(steps=[("encoder", OneHotEncoder(handle_unknown="ignore"))])

preprocessor= ColumnTransformer(transformers=[("skew_pipeline", skew_pipeline, skews_cols), ("plain_numeric_pipeline", plain_numeric_pipeline, other_numeric_cols), ("ordinal_pipeline", ordinal_pipeline, ordinal_cols), ("nominal_pipeline", nominal_pipeline, normal_cols)])

x_train,x_test,y_train,y_test= train_test_split(x,y, test_size=0.3, random_state=42)

# Now we will make the Pipeline for the Model 

lr_pipeline= Pipeline(steps=[("preprocessor", preprocessor), ("regressor", LinearRegression())])

lr_pipeline.fit(x_train, y_train)
lr_predicts= lr_pipeline.predict(x_test)
lr_r2_score= r2_score(y_test, lr_predicts)

# For finding accuracy of the Training Dataset 

lr_train_prediction= lr_pipeline.predict(x_train)
lr_r2_train_score= r2_score(y_train, lr_train_prediction)

print("R2 Score for Linear Regression Model on Test Dataset is :- ", lr_r2_score)
print("R2 Score for Linear Regression Model on Training Dataset is :- ", lr_r2_train_score)

# Implementing Random Forest Regressor Model 

rf_pipeline=Pipeline(steps=[("preprocessor", preprocessor), ("Random Forest Regressor", RandomForestRegressor(random_state=42))])

rf_pipeline.fit(x_train , y_train)
rf_predicts=rf_pipeline.predict(x_test)
rf_predicts_train = rf_pipeline.predict(x_train)

rf_r2_score= r2_score(y_test , rf_predicts)
rf_r2_train_score= r2_score(y_train , rf_predicts_train)

print("R2 Score for Random Forest Regressor Model on Test Dataset is :- ", rf_r2_score)
print("R2 Score for Random Forest Regressor Model on Training Dataset is :- ", rf_r2_train_score)

# Now we will perform Hyperparameter Tuning on the Random Forest Regressor Model to immprove the performance of the Model 
 
param_grid ={ "Random Forest Regressor__n_estimators" : [100, 200, 300], "Random Forest Regressor__max_depth" : [5, 10, 15], "Random Forest Regressor__min_samples_split" : [2, 5, 10], "Random Forest Regressor__min_samples_leaf" : [1, 2, 4]} 
random_search= RandomizedSearchCV(estimator=rf_pipeline, param_distributions=param_grid, n_iter=15, cv=5,scoring="r2",random_state=42, n_jobs=-1)
random_search.fit(x_train, y_train)
random_search_best_model = random_search.best_params_
print("Best Hyperparameters for Random Forest Regressor Model are :- ", random_search_best_model)
rf_best_pipeline= random_search.best_estimator_
rf_best_predicts= rf_best_pipeline.predict(x_test)
rf_best_r2_score= r2_score(y_test , rf_best_predicts)
rf_best_predicts_train = rf_best_pipeline.predict(x_train)
rf_best_r2_train_score= r2_score(y_train, rf_best_predicts_train)
print("R2 Score for Random Forest Regressor Model after Hyperparameter Tuning on Test Dataset is :- ", rf_best_r2_score)
print("R2 Score for Random Forest Regressor Model after Hyperparameter Tuning on Training Dataset is :- ", rf_best_r2_train_score)

# Now we are going to save the whole model into the Pickle file 

joblib.dump(rf_pipeline,"Mental Health Model.pkl" )

print(df.columns.tolist())
















 













 



#step 1 : import necessary libraries
import numpy as np
import matplotlib.pyplot as plt 
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


#step 2 : load the dataset


#data set is taken from kaggle 'https://www.kaggle.com/datasets/zee4zainali/housing-price-dataset'

df = pd.read_csv('C:/Users/putnala sravya reddy/Documents/SYNTAX_ML/Housing.csv')



#step 3 : explore the dataset
print('first 5 rows of the dataset:')
print(df.head())
print('\nDataset Information:')
print(df.info())
print('\nStatistics')
print(df.describe())

#step 4 : Prepare the data 

X = df.drop('price',axis=1)  # drop the column price , axis = 1 means drop along column
y = df['price']

# defining feature groups 
numeric_features = ['area','bedrooms','bathrooms','stories','parking']
categorical_features = ['mainroad','guestroom','basement','hotwaterheating','airconditioning','prefarea','furnishingstatus']

#preprocessing (feature scaling)

preprocessor = ColumnTransformer(
     transformers = [
         ('numerical',StandardScaler(),numeric_features),
         ('categorical',OneHotEncoder(),categorical_features)
     ]
)

#step 5 : Split the data into training and testing sets 
X_train,X_test,y_train,y_test = train_test_split(X,y,test_size = 0.2,random_state=42)

#step 6 : Create and train the models

mlr_model = Pipeline(
   [ ('preprocessor',preprocessor),
    ('mlr',LinearRegression())]
)

ridge_model = Pipeline(
    [('preprocessor',preprocessor),
    ('ridge',Ridge(alpha = 10.0))]
)

lasso_model = Pipeline(
   [ ('preprocessor',preprocessor),
    ('lasso',Lasso(alpha = 0.05,max_iter = 50000))]

)

elasticnet_model = Pipeline(

    [('preprocessor',preprocessor),
    ('elasticnet',ElasticNet(alpha = 1.0,l1_ratio = 0.5))]
)

mlr_model.fit(X_train,y_train)
ridge_model.fit(X_train,y_train)
lasso_model.fit(X_train,y_train)
elasticnet_model.fit(X_train,y_train)

ridge_params = {'ridge__alpha': [0.01, 0.1, 1, 10, 100, 1000]}
ridge_search = GridSearchCV(ridge_model, ridge_params, cv=5, scoring='neg_mean_squared_error')
ridge_search.fit(X_train, y_train)
print("Best Ridge alpha:", ridge_search.best_params_)

lasso_params = {'lasso__alpha': [0.0001, 0.001, 0.01, 0.1, 1]}
lasso_search = GridSearchCV(lasso_model, lasso_params, cv=5, scoring='neg_mean_squared_error')
lasso_search.fit(X_train, y_train)
print("Best Lasso alpha:", lasso_search.best_params_)

elastic_params = {
    'elasticnet__alpha': [0.001, 0.01, 0.1, 1],
    'elasticnet__l1_ratio': [0.2, 0.5, 0.8]
}
elastic_search = GridSearchCV(elasticnet_model, elastic_params, cv=5, scoring='neg_mean_squared_error')
elastic_search.fit(X_train, y_train)
print("Best ElasticNet params:", elastic_search.best_params_)

# After tuning
best_ridge = ridge_search.best_estimator_

best_lasso = lasso_search.best_estimator_

best_elastic = elastic_search.best_estimator_

#step 6 : lets compare all the model's coefficients before Tuning after tuning

print('\n Coefficients Before Tuning:')
print('-'*80)
print(f'{"feature": <30} {"MLR":<10} {"Ridge":<10}{"Lasso":<10} {"Elastic Net":<12}')
print('-'*80)


features = [name.split("__")[-1] for name in preprocessor.get_feature_names_out()]

mlr_coef = mlr_model.named_steps['mlr'].coef_
ridge_coef = ridge_model.named_steps['ridge'].coef_
lasso_coef = lasso_model.named_steps['lasso'].coef_
elastic_coef = elasticnet_model.named_steps['elasticnet'].coef_


for feature, mlr, ridge, lasso, elastic in zip(features, mlr_coef, ridge_coef, lasso_coef, elastic_coef):
    print(f"{feature :<30} {mlr:<10.1f} {ridge:<10.1f} {lasso:<10.1f} {elastic:<12.1f}")

print('\n Coefficients After Tuning:')
print('-'*80)
print(f'{"feature": <30} {"MLR":<10} {"Ridge":<10}{"Lasso":<10} {"Elastic Net":<12}')
print('-'*80)


best_ridge_coef = best_ridge.named_steps['ridge'].coef_
best_lasso_coef = best_lasso.named_steps['lasso'].coef_
best_elastic_coef = best_elastic.named_steps['elasticnet'].coef_

for feature, mlr, ridge, lasso, elastic in zip(features, mlr_coef, best_ridge_coef, best_lasso_coef, best_elastic_coef):
    print(f"{feature :<30} {mlr:<10.1f} {ridge:<10.1f} {lasso:<10.1f} {elastic:<12.1f}")

#step 7 : Predicting test data and printing metrics before tuning and after tuning

models = {
    'MLR' : mlr_model,
    'Ridge' : ridge_model,
    'Lasso' : lasso_model,
    'ElasticNet':elasticnet_model
}

best_models = {
    'MLR' : mlr_model,
    'Ridge' : best_ridge,
    'Lasso' : best_lasso,
    'ElasticNet':best_elastic
}
results = {}
best_model_results = {}
for name, model in models.items():
    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test,y_pred)
    r2 = r2_score(y_test,y_pred)
    results[name] = { 'mse' : mse , 'r2' : r2}

best_model_results = {}
for name, model in best_models.items():
    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test,y_pred)
    r2 = r2_score(y_test,y_pred)
    best_model_results[name] = { 'mse' : mse , 'r2' : r2}

print('\nCalculated MSE and r2 for each model before and after tuning')
print(f'{'before tuning  ' : <20}{'mse':<13}{'r2':>15}')
print('-'*50)
for name,metrics in results.items():
    print(f'{name : <12} {metrics['mse'] :<17.2f}{metrics['r2'] :>16.2f}')
print('-'*50)
print(f'{'after tuning ' : <20}{'mse':<13}{'r2':>15}')
print('-'*50)
for name,metrics in best_model_results.items():
    print(f'{name : <12} {metrics['mse'] :<17.2f}{metrics['r2'] :>16.2f}')





#step 8 : Let's plot the necessary comparisions

# 1. Training and testing error plots in subplots
alphas = [0.01, 0.1, 1, 10, 100, 1000]
ridge_train_errors, ridge_test_errors = [], []
lasso_train_errors, lasso_test_errors = [], []
elastic_train_errors, elastic_test_errors = [], []

for alpha in alphas:
    ridge = Pipeline([
        ('preprocessor', preprocessor),
        ('ridge', Ridge(alpha=alpha))
    ])
    lasso = Pipeline([
        ('preprocessor', preprocessor),
        ('lasso', Lasso(alpha=alpha, max_iter=50000))
    ])
    elastic = Pipeline([
        ('preprocessor', preprocessor),
        ('elasticnet', ElasticNet(alpha=alpha, max_iter=50000, l1_ratio=0.5))
    ])
    
    ridge.fit(X_train, y_train)
    lasso.fit(X_train, y_train)
    elastic.fit(X_train, y_train)
    
    ridge_train_errors.append(mean_squared_error(y_train, ridge.predict(X_train)))
    ridge_test_errors.append(mean_squared_error(y_test, ridge.predict(X_test)))
    
    lasso_train_errors.append(mean_squared_error(y_train, lasso.predict(X_train)))
    lasso_test_errors.append(mean_squared_error(y_test, lasso.predict(X_test)))
    
    elastic_train_errors.append(mean_squared_error(y_train, elastic.predict(X_train)))
    elastic_test_errors.append(mean_squared_error(y_test, elastic.predict(X_test)))

# Create subplots
fig, axes = plt.subplots(1, 3, figsize=(18, 6), sharey=True)

# Ridge subplot
axes[0].plot(alphas, ridge_train_errors, label='Train Error', marker='o')
axes[0].plot(alphas, ridge_test_errors, label='Test Error', marker='o')
axes[0].set_xscale('log')
axes[0].set_title('Ridge Regression')
axes[0].set_xlabel('Alpha')
axes[0].set_ylabel('Mean Squared Error')
axes[0].legend()

# Lasso subplot
axes[1].plot(alphas, lasso_train_errors, label='Train Error', marker='s')
axes[1].plot(alphas, lasso_test_errors, label='Test Error', marker='s')
axes[1].set_xscale('log')
axes[1].set_title('Lasso Regression')
axes[1].set_xlabel('Alpha')
axes[1].legend()

# Elastic Net subplot
axes[2].plot(alphas, elastic_train_errors, label='Train Error', marker='^')
axes[2].plot(alphas, elastic_test_errors, label='Test Error', marker='^')
axes[2].set_xscale('log')
axes[2].set_title('Elastic Net Regression')
axes[2].set_xlabel('Alpha')
axes[2].legend()

plt.suptitle('Training vs Testing Error Across Regularization Strengths', fontsize=16)
plt.savefig('training_testing_error.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.tight_layout()
plt.show()

#2.A coefficient shrinkage path plot showing how feature weights change as regularization increases


alphas = np.logspace(-4, 2, 100)  # range of alpha values
coefs_lasso = []
coefs_ridge = []
coefs_elastic = []

for alpha in alphas:
    lasso = Pipeline([
        ('preprocessor', preprocessor),
        ('lasso', Lasso(alpha=alpha, max_iter=50000))
    ])
    ridge = Pipeline([
        ('preprocessor', preprocessor),
        ('ridge', Ridge(alpha=alpha))
    ])
    elastic = Pipeline([
        ('preprocessor', preprocessor),
        ('elasticnet', ElasticNet(alpha=alpha, l1_ratio=0.5, max_iter=50000))
    ])
    
    lasso.fit(X_train, y_train)
    ridge.fit(X_train, y_train)
    elastic.fit(X_train, y_train)
    
    coefs_lasso.append(lasso.named_steps['lasso'].coef_)
    coefs_ridge.append(ridge.named_steps['ridge'].coef_)
    coefs_elastic.append(elastic.named_steps['elasticnet'].coef_)

# Convert to arrays for plotting
coefs_lasso = np.array(coefs_lasso)
coefs_ridge = np.array(coefs_ridge)
coefs_elastic = np.array(coefs_elastic)

# Create subplots
fig, axes = plt.subplots(1, 3, figsize=(18, 6), sharey=True)

# Ridge subplot
for i in range(coefs_ridge.shape[1]):
    axes[0].plot(alphas, coefs_ridge[:, i])
    axes[0].set_xscale('log')
    axes[0].set_title('Ridge Coefficient Paths')
    axes[0].set_xlabel('Alpha')
    axes[0].set_ylabel('Coefficient Value')

# Lasso subplot
for i in range(coefs_lasso.shape[1]):
    axes[1].plot(alphas, coefs_lasso[:, i])
    axes[1].set_xscale('log')
    axes[1].set_title('Lasso Coefficient Paths')
    axes[1].set_xlabel('Alpha')

# Elastic Net subplot
for i in range(coefs_elastic.shape[1]):
    axes[2].plot(alphas, coefs_elastic[:, i])
    axes[2].set_xscale('log')
    axes[2].set_title('Elastic Net Coefficient Paths')
    axes[2].set_xlabel('Alpha')

plt.suptitle('Coefficient Shrinkage Paths for Ridge, Lasso, and Elastic Net', fontsize=16)
plt.savefig('coefficient_shrinkage.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.tight_layout()
plt.show()

#step 9 : lets predict for new data point
new_data = pd.DataFrame({
    'area': [3000],
    'bedrooms': [4],
    'bathrooms': [3],
    'stories': [2],
    'parking': [2],
    'mainroad': ['yes'],
    'guestroom': ['no'],
    'basement': ['yes'],
    'hotwaterheating': ['no'],
    'airconditioning': ['yes'],
    'prefarea': ['yes'],
    'furnishingstatus': ['furnished']
})
predicted_price = best_elastic.predict(new_data)
print('\nPredictions for new data  using the best ElasticNet model:')
print(f'Predicted Price = {predicted_price[0]:.2f}')

#for Ridge 
prediction_price_ridge = best_ridge.predict(new_data)
print('\nPredictions for new data  using the best Ridge model:')
print(f'Predicted Price = {prediction_price_ridge[0]:.2f}')
#for Lasso
prediction_price_lasso = best_lasso.predict(new_data)
print('\nPredictions for new data  using the best Lasso model:')  
print(f'Predicted Price = {prediction_price_lasso[0]:.2f}')
#for MLR
predictions_mlr = mlr_model.predict(new_data)
print('\nPredictions for new data  using the MLR model:')
print(f'Predicted Price = {predictions_mlr[0]:.2f}')


print('MLR gave the best predictions based on the metrics calculated earlier.')



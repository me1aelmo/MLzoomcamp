# Add before posting to public repo
import warnings
warnings.filterwarnings('ignore')

import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer

import xgboost

from pathlib import Path
import joblib

RANDOM_STATE = 1996

data = pd.read_csv('data/ENB2012_data.csv')
model_param = joblib.load('models/XGB_params.joblib')

columnNames = {
    'X1': 'relative_compactness',
    'X2': 'surface_area',
    'X3': 'wall_area',
    'X4': 'roof_area',
    'X5': 'overall_height',
    'X6': 'orientation',
    'X7': 'glazing_area',
    'X8': 'glazing_area_distribution',
    'Y1': 'heating_load',
    'Y2': 'cooling_load'
}

data.columns = data.columns.map(lambda x: columnNames[x])

preprocess = ColumnTransformer([
	('ohe', OneHotEncoder(handle_unknown='ignore'), ['overall_height']),
	('scaler', StandardScaler(), ['surface_area', 'glazing_area'])
])

estimator = xgboost.XGBRegressor(            
			tree_method='hist',
			multi_strategy='multi_output_tree',
			random_state=RANDOM_STATE, n_jobs=1, **model_param)

pipeline = Pipeline([
    ('preprocess', preprocess),
    ('estimator', estimator)
])

input_features = ['surface_area', 'overall_height', 'glazing_area']
target_features = ['heating_load', 'cooling_load']
X = data[input_features]
y = data[target_features]

final_model = pipeline.fit(X, y)

model_dir = Path('models/')
model_dir.mkdir(exist_ok=True)
joblib.dump(final_model,  model_dir / 'model.joblib')
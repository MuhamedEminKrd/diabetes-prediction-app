import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import GradientBoostingClassifier
import joblib

print("Loading data...")
df = pd.read_csv('diabetes_prediction_dataset.csv')
df.drop_duplicates(keep = 'first' , inplace = True , ignore_index = True)

# Data balancing
df1 = df[df['diabetes'] == 1]
df0 = df[df['diabetes'] == 0]
count_1 = len(df1)
df_0_sampled = df0.sample(n = count_1 + 1500, random_state=42)
df = pd.concat([df1, df_0_sampled])
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

X = df.drop(columns = 'diabetes')
y = df['diabetes']

X_train , X_test , y_train , y_test = train_test_split(X , y , test_size = 0.2 ,random_state = 42)

mapping_dict = {
    'never': 0,
    'former': 1,
    'ever': 1,
    'not current': 1,
    'current': 2,
    'No Info': -1
}
X_train['smoking_history_mapped'] = X_train['smoking_history'].map(mapping_dict)
X_test['smoking_history_mapped'] = X_test['smoking_history'].map(mapping_dict)
X_train.drop(columns = 'smoking_history' , inplace = True)
X_test.drop(columns = 'smoking_history' , inplace = True)

print("Preprocessing data...")
transformer = ColumnTransformer([
    ('one-hot' , OneHotEncoder(drop = 'first' , sparse_output = False) , ['gender'])
], remainder = 'passthrough' , verbose_feature_names_out = False)
transformer.set_output(transform = 'pandas')
X_train_transformed = transformer.fit_transform(X_train)

smote = SMOTE(sampling_strategy = 'auto' , random_state = 42)
X_train_smote , y_train_smote = smote.fit_resample(X_train_transformed , y_train)

print("Training model...")
model = GradientBoostingClassifier(subsample=0.7, n_estimators=300, min_samples_split=10, min_samples_leaf=1, max_depth=8, learning_rate=0.01)
model.fit(X_train_smote, y_train_smote)

print("Saving model and transformer...")
joblib.dump(model, 'diabetes_model.pkl')
joblib.dump(transformer, 'transformer.pkl')
print("Done!")

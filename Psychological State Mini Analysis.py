#!/usr/bin/env python
# coding: utf-8

# In[118]:


import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from scipy.stats import spearmanr

# Initial info
data = pd.read_csv("psychological_state_dataset.csv")
print(data.head())

# Any missing values?
missing_val_count_by_column = (data.isnull().sum())
print(missing_val_count_by_column[missing_val_count_by_column > 0])

print(data['Cognitive Load'].unique())


# In[119]:


# Data Cleaning
# This function removes the extra dots and converts strings to logical physiological floats
def clean_bio_data(val):
    if isinstance(val, str):
        # remove all dots and assume the first two digits are the integer part.
        clean_str = val.replace('.', '')
        return float(clean_str) / 10**(len(clean_str) - 2)
    return val

data['HRV_cleaned'] = data['HRV (ms)'].apply(clean_bio_data)
data['Heart Rate (BPM)'] = pd.to_numeric(data['Heart Rate (BPM)'])


# In[120]:


# Standardization
from sklearn.preprocessing import StandardScaler

# This puts HRV and Heart Rate on a comparable scale 
scaler = StandardScaler()
metrics = ['HRV_cleaned', 'Heart Rate (BPM)']
df_scaled = pd.DataFrame(scaler.fit_transform(data[metrics]), columns=metrics)

load_order = ['Low', 'Moderate', 'High']
data['Cognitive Load'] = pd.Categorical(data['Cognitive Load'], categories=load_order, ordered=True)

# Re-attach the categorical label for grouping
df_scaled['Cognitive Load'] = data['Cognitive Load']

# Reshape for plotting, long format
df_melted = df_scaled.melt(
    id_vars='Cognitive Load', 
    var_name='Metric', 
    value_name='Standardized Value'
)


# In[121]:


# Visualization
fig, axes = plt.subplots(1, 2, figsize=(14, 9))

for i, metric in enumerate(metrics):
    sns.lineplot(ax=axes[i], data=data, x='Cognitive Load', y=metric, marker='o', color='orange')
    axes[i].set_title(f'Mean {metric} vs. Load')
    axes[i].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()


# In[122]:


# CORRELATION 
import matplotlib.pyplot as plt
import numpy as np

# Using 1, 2, 3 ensures Spearman can detect the "direction" of the trend
load_map = {'Low': 0, 'Moderate': 1, 'High': 2}
data['Cognitive_Load_Rank'] = data['Cognitive Load'].map(load_map)

spearman_corr = data[['Cognitive_Load_Rank', 'HRV_cleaned', 'Heart Rate (BPM)']].corr(method='spearman')

# Visualize the Spearman Heatmap
plt.figure(figsize=(12, 10))
sns.heatmap(spearman_corr, annot=True, cmap='YlOrBr', fmt=".2f")
plt.title('Spearman Correlation Heatmap')
plt.show()

print(data['Cognitive_Load_Rank'])


# In[123]:


# Check whether individulized approach is possible
id_counts = data.groupby('ID')[['Heart Rate (BPM)', 'HRV_cleaned']].count()

print(id_counts)


# In[132]:


from sklearn.preprocessing import StandardScaler, LabelEncoder

le = LabelEncoder()
data['Gender_Enc'] = le.fit_transform(data['Gender'])

features = ['HRV_cleaned', 'Heart Rate (BPM)', 'Age', 'Gender_Enc']
X = data[features]
y = data['Cognitive_Load_Rank']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# SVR
svr = SVR(kernel='rbf', C=10, epsilon=0.1) # Increased C for more flexibility
svr.fit(X_train_scaled, y_train)
svr_preds_age_gender = svr.predict(X_test_scaled)

# XGB
xgb = XGBRegressor(n_estimators=100, max_depth=3, learning_rate=0.03)
xgb.fit(X_train, y_train)
xgb_preds_age_gender = xgb.predict(X_test)


# Reuse the code 

# RMSE
rmse_svr_age_gender = calculate_rmse(y_test, svr_preds_age_gender)
rmse_xgb_age_gender = calculate_rmse(y_test, xgb_preds_age_gender)


results = pd.DataFrame({
    'Metric': ['RMSE (Lower is Better)', 'R² (Higher is Better)'],
    'XGBoost': [rmse_xgb_age_gender, r2_score(y_test, xgb_preds_age_gender)],
    'SVR': [rmse_svr_age_gender, r2_score(y_test, svr_preds_age_gender)]
})

print("--- Model Comparison ---")
print(results)


# In[153]:


import matplotlib.pyplot as plt
import seaborn as sns

# Ensure y_test is numeric for calculation
y_test_numeric = y_test.astype(float)
plt.style.use('ggplot')

# --- PLOT 1: Metric Comparison ---
plt.figure(figsize=(10, 6))
results_melted = results.melt(id_vars='Metric', var_name='Model', value_name='Value')
sns.barplot(data=results_melted, x='Metric', y='Value', hue='Model', palette='Set2')

plt.title('Performance Metrics: XGBoost vs SVR')
plt.ylabel('Score')
plt.show()

# --- PLOT 2: Residual Distribution ---
plt.figure(figsize=(10, 6))
svr_res = y_test_numeric - svr_preds_age_gender
xgb_res = y_test_numeric - xgb_preds_age_gender

sns.kdeplot(svr_res, label='SVR', fill=True, color="skyblue")
sns.kdeplot(xgb_res, label='XGBoost', fill=True, color="salmon")

plt.axvline(0, color='orange', linestyle='--')
plt.title('Error (Residual) Distribution')
plt.xlabel('Prediction Error (Actual - Predicted)')
plt.ylabel('Density')
plt.legend()
plt.show()


# In[ ]:





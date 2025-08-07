import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
from collections import Counter
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import RandomizedSearchCV
from catboost import Pool, CatBoostClassifier, cv, CatBoost
import seaborn as sns
import json 





# # Two Year 

# # Load all datasets
# topical2023 = pd.read_stata(r'C:\Users\amora\Documents\SchoolWork\Graduate\Practicum\Project\original_datafiles\nsch_2023e_topical.dta')
# topical2022 = pd.read_stata(r'C:\Users\amora\Documents\SchoolWork\Graduate\Practicum\Project\original_datafiles\nsch_2022e_topical.dta')





# # Add year indicators
# topical2022['survey_year'] = 2022
# topical2023['survey_year'] = 2023

# # Find common columns across all 3
# common_cols = set(topical2022.columns) & set(topical2023.columns)
# common_cols = list(common_cols) + ['survey_year']  # Include survey_year explicitly

# # Combine using only shared columns
# topical_allyear = pd.concat([
#     topical2022[common_cols],
#     topical2023[common_cols]
# ], ignore_index=True)

# # Preview
# print("Combined dataset shape:", topical_allyear.shape)
# print("First few rows:")
# print(topical_allyear.head())



############################################################################################################################################################################################################
# Full Multiyear 

# Load all datasets
topical2023 = pd.read_stata(r'C:\Users\amora\Documents\SchoolWork\Graduate\Practicum\Project\original_datafiles\nsch_2023e_topical.dta')
topical2022 = pd.read_stata(r'C:\Users\amora\Documents\SchoolWork\Graduate\Practicum\Project\original_datafiles\nsch_2022e_topical.dta')
topical2021 = pd.read_stata(r'C:\Users\amora\Documents\SchoolWork\Graduate\Practicum\Project\original_datafiles\nsch_2021e_topical.dta')
topical2020 = pd.read_stata(r'C:\Users\amora\Documents\SchoolWork\Graduate\Practicum\Project\original_datafiles\nsch_2020e_topical.dta')
topical2019 = pd.read_stata(r'C:\Users\amora\Documents\SchoolWork\Graduate\Practicum\Project\original_datafiles\nsch_2019e_topical.dta')
topical2018 = pd.read_stata(r'C:\Users\amora\Documents\SchoolWork\Graduate\Practicum\Project\original_datafiles\nsch_2018e_topical.dta')
topical2017 = pd.read_stata(r'C:\Users\amora\Documents\SchoolWork\Graduate\Practicum\Project\original_datafiles\nsch_2017e_topical.dta')




# Add year indicators
topical2017['survey_year'] = 2017
topical2018['survey_year'] = 2018
topical2019['survey_year'] = 2019
topical2020['survey_year'] = 2020
topical2021['survey_year'] = 2021
topical2022['survey_year'] = 2022
topical2023['survey_year'] = 2023

# Find common columns across all 3
common_cols = set(topical2021.columns) & set(topical2022.columns) & set(topical2023.columns) & set(topical2020.columns) & set(topical2019.columns) & set(topical2018.columns) & set(topical2017.columns)
common_cols = list(common_cols) + ['survey_year']  # Include survey_year explicitly

# Combine using only shared columns
topical_allyear = pd.concat([
    topical2017
    [common_cols],
    topical2018[common_cols],
    topical2019[common_cols],
    topical2020[common_cols],
    topical2021[common_cols],
    topical2022[common_cols],
    topical2023[common_cols]
], ignore_index=True)

# Preview
print("Combined dataset shape:", topical_allyear.shape)
print("First few rows:")
print(topical_allyear.head())

###################################################################################################################################################################################
# Identify numeric columns with low unique values (possible categorical codes)

ADHD_data_all = topical_allyear[topical_allyear['k2q31a'] == 1]

# Filter only records where severity is not null
df = ADHD_data_all[ADHD_data_all['k2q31c'].notnull()]

df.to_csv(r"C:\Users\amora\Documents\SchoolWork\Graduate\Practicum\Project\modified_datafiles\multiyear_rawdata.csv", index=False)

# Set target variable
target_var = 'k2q31c'

# Drop ADHD-specific variables (leakage)
X = df.drop(columns=['k2q31a', 'k2q31b','fipsst', 'hhid', 'stratum', 'survey_year', 'year' ])  # drop target + related vars
y = df[target_var]  # target

# Identify numeric columns with low unique values (possible categorical codes)
potential_categorical_codes = []
for col in df.columns:
    if pd.api.types.is_numeric_dtype(df[col]):
        nunique = df[col].nunique(dropna=True)
        if 2 <= nunique <= 10:
            potential_categorical_codes.append((col, nunique, df[col].unique()))

# Display the first 15 matches
potential_categorical_codes[:15]
print(len(potential_categorical_codes))

# Convert likely categorical numeric columns to string (for categorical encoding later)
cat_col_names = [col for col, _, _ in potential_categorical_codes]
df[cat_col_names] = df[cat_col_names].astype("category")

# Report updated data types for verification
df[cat_col_names].dtypes.head(10)



X[cat_col_names] = X[cat_col_names].astype(str)

print(y.value_counts(normalize=True))

X = X.drop(columns=['k2q31c'])

# Detect all categorical columns correctly
categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
numerical_cols = X.select_dtypes(include=['number']).columns.tolist()


# Check duplicates in numerical_cols
num_dups = [item for item, count in Counter(numerical_cols).items() if count > 1]
print("Duplicate numerical columns:", num_dups)

# Check duplicates in categorical_cols
cat_dups = [item for item, count in Counter(categorical_cols).items() if count > 1]
print("Duplicate categorical columns:", cat_dups)


# 3. Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, test_size=0.2, random_state=42)


param_dist = {
    'depth': [4, 6, 8],
    'learning_rate': [0.01, 0.05, 0.1],
    'l2_leaf_reg': [1, 3, 5, 7, 10],
    'bagging_temperature': [0.0, 0.5, 1.0],
    'class_weights': [[1, 1, 3], [1, 0.9, 3.5], [1, 0.8, 4]]
}


# 4. Fit CatBoost (no pipeline!)

cat_model = CatBoostClassifier(
    iterations=500,
    loss_function='MultiClass',
    eval_metric='TotalF1',
    cat_features=categorical_cols,
    verbose=0,
    random_state=42
)


search = RandomizedSearchCV(
    cat_model,
    param_distributions=param_dist,
    n_iter=20,
    scoring='f1_macro',
    cv=3,
    verbose=2,
    n_jobs=2
)

search.fit(X_train, y_train)
print("Best Params:", search.best_params_)

# 5. Predict & Evaluate
best_model = search.best_estimator_
y_pred = best_model.predict(X_test)

# Evaluate
print(classification_report(y_test, y_pred))
print("Accuracy Score:", accuracy_score(y_test, y_pred))

print(classification_report(y_test, y_pred))
print(f"\nAccuracy Score: {accuracy_score(y_test, y_pred):.2f}")

cm = confusion_matrix(y_test, y_pred)
ConfusionMatrixDisplay(confusion_matrix=cm).plot()
plt.title("Confusion Matrix (CatBoost)")
plt.show()

best_cat = search.best_estimator_
importances = best_cat.get_feature_importance()
feature_names = X_train.columns if hasattr(X_train, 'columns') else [f'Feature_{i}' for i in range(len(importances))]

importances_df = pd.DataFrame({
    'Feature': feature_names,
    'Importance': importances
}).sort_values(by='Importance', ascending=False)

# Plot top 20
top_n = 20
top_features = importances_df.head(top_n)

plt.figure(figsize=(10, 6))
sns.barplot(data=top_features, x='Importance', y='Feature')
plt.title(f'Top {top_n} Feature Importances (CatBoost)')
plt.tight_layout()
plt.show()



#####################################################################################################################
#Save results
X_test.to_csv("ModelResults/cat_X_test.csv", index=False)
y_test.to_csv("ModelResults/cat_y_test.csv", index=False)
pd.DataFrame(y_pred, columns=["prediction"]).to_csv("ModelResults/cat_y_pred.csv", index=False)

y_score = best_model.predict_proba(X_test)
np.save("ModelResults/cat_y_score.npy", y_score)


importances_df.to_csv("ModelResults/cat_feature_importances.csv", index=False)

best_cat.save_model("catboost_multiyear_model.cbm")

# Save CatBoost parameters
params = best_cat.get_params()
with open("ModelResults/cat_params.json", "w") as f:
    json.dump(params, f)

# Save categorical columns list (if applicable)
with open("ModelResults/cat_categorical_cols.json", "w") as f:
    json.dump(categorical_cols, f)

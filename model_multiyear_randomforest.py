from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder
from collections import Counter
import pandas as pd
import numpy as np
import json 
import joblib
from sklearn.model_selection import RandomizedSearchCV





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
common_cols = list(common_cols) + ['survey_year']  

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

##################################################################################################################################################################################

ADHD_data_all = topical_allyear[topical_allyear['k2q31a'] == 1]

# Filter only records where severity is not null
df = ADHD_data_all[ADHD_data_all['k2q31c'].notnull()]

df.to_csv(r"C:\Users\amora\Documents\SchoolWork\Graduate\Practicum\Project\modified_datafiles\multiyear_rawdata.csv", index=False)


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

# Drop ADHD-specific variables (leakage)
X = df.drop(columns=['k2q31a', 'k2q31b', 'k2q31c','fipsst', 'hhid', 'stratum', 'survey_year', 'year' ])  # drop target + related vars
y = df['k2q31c']  # target

print(y.value_counts(normalize=True))

# Encode target labels
le = LabelEncoder()
y_encoded = le.fit_transform(y)  # This will turn [1.0, 2.0, 3.0] → [0, 1, 2]
# Split train/test
X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, stratify=y_encoded, test_size=0.2, random_state=42)

# Detect all categorical columns correctly
categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
numerical_cols = X.select_dtypes(include=['number']).columns.tolist()

# Check duplicates in numerical_cols
num_dups = [item for item, count in Counter(numerical_cols).items() if count > 1]
print("Duplicate numerical columns:", num_dups)

# Check duplicates in categorical_cols
cat_dups = [item for item, count in Counter(categorical_cols).items() if count > 1]
print("Duplicate categorical columns:", cat_dups)

preprocessor = ColumnTransformer([
    ('num', SimpleImputer(strategy='median'), numerical_cols),
    ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_cols)
])






######################################################################################################################
#Model 1 starts

# Model pipeline

# Build pipeline
clf = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', RandomForestClassifier(random_state=42))
])


# Custom class weights
custom_weights = [
    {0: 1, 1: 1, 2: 3},
    {0: 1, 1: 0.9, 2: 3.5},
    {0: 1, 1: 0.8, 2: 4}
]


param_grid = {
    'classifier__n_estimators': [100, 200, 300],
    'classifier__max_depth': [10, 20, 30, None],
    'classifier__min_samples_split': [2, 5, 10],
    'classifier__min_samples_leaf': [1, 2],
    'classifier__class_weight': custom_weights  # your custom weights
}


grid_search = RandomizedSearchCV(
    estimator=clf,
    param_distributions=param_grid,
    n_iter=30,  # Increase if you want deeper coverage
    scoring='f1_macro',
    cv=5,
    verbose=2,
    random_state=42,
    n_jobs=-1
)

grid_search.fit(X_train, y_train)

best_model = grid_search.best_estimator_
# Predict and evaluate
y_pred = best_model.predict(X_test)
print("Best Parameters:", grid_search.best_params_)
print("Classification Report (Best Model):")
print(classification_report(y_test, y_pred))

# Accuracy
RFaccuracy = accuracy_score(y_test, y_pred)
print(f"Test Set Accuracy (Best Tuned Model): {RFaccuracy:.2f}")

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=sorted(y.unique()))
disp.plot()
plt.title("Confusion Matrix")
plt.show()

# Extract feature names and importances from best_model
model = best_model.named_steps['classifier']
feature_names = best_model.named_steps['preprocessor'].get_feature_names_out()
importances = model.feature_importances_

# Check alignment
print(f"Features: {len(feature_names)}, Importances: {len(importances)}")

# Create Series
feature_importances = pd.Series(importances, index=feature_names)

# Plot top 20
top_features = feature_importances.sort_values(ascending=False).head(20)
top_features.plot(kind='barh', figsize=(10, 6))
plt.title("Top 20 Feature Importances")
plt.xlabel("Importance")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()

# Optional: Save and print importance table
importance_df = feature_importances.reset_index()
importance_df.columns = ['feature', 'importance']
print(importance_df.sort_values('importance', ascending=False).head(20))
importance_df.to_csv("feature_importance_table.csv", index=False)


#######################################################################################################################################################################################
#Save results
X_test.to_csv("ModelResults/rf/rf_X_test.csv", index=False)
pd.Series(y_test).to_csv("ModelResults/rf/rf_y_test.csv", index=False, header=["true_label"])
pd.DataFrame(y_pred, columns=["prediction"]).to_csv("ModelResults/rf/rf_y_pred.csv", index=False)


y_score = best_model.predict_proba(X_test)
np.save("ModelResults/rf/rf_y_score.npy", y_score)


importance_df.to_csv("ModelResults/rf/rf_feature_importances.csv", index=False)

# Save the full pipeline
joblib.dump(best_model, "ModelResults/rf/rf_model_pipeline.joblib")

with open("ModelResults/rf/rf_categorical_columns.json", "w") as f:
    json.dump(categorical_cols, f)

with open("ModelResults/rf/rf_numerical_columns.json", "w") as f:
    json.dump(numerical_cols, f)


params = grid_search.best_params_
with open("ModelResults/rf/rf_best_params.json", "w") as f:
    json.dump(params, f)

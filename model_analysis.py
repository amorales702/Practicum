import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix, ConfusionMatrixDisplay,roc_curve, auc
from sklearn.preprocessing import label_binarize
import numpy as np
from catboost import CatBoostClassifier
import joblib
import re
import textwrap


# Function to match label using regex
def find_label(feature_name):
    for _, row in feature_definitions.iterrows():
        pattern = row['Feature']
        if re.search(pattern, feature_name):  # or re.fullmatch(pattern, feature_name) if more strict
            return row['Label']
    return feature_name  # fallback to original if no match


def fuzzy_label_match(feature_name):
    for _, row in feature_definitions.iterrows():
        if row['Feature'] in feature_name:
            return row['Label']
    return feature_name  # fallback if no match


# all_features = []
feature_definitions = pd.read_csv('modified_datafiles/featurelist.csv')



#CatBoosting


# Load saved data
cat_X_test = pd.read_csv("ModelResults/cat/cat_X_test.csv")
cat_y_test = pd.read_csv("ModelResults/cat/cat_y_test.csv").squeeze()
cat_y_pred = pd.read_csv("ModelResults/cat/cat_y_pred.csv").squeeze()


# Load model
cat_model = CatBoostClassifier()
cat_model.load_model("ModelResults/cat/catboost_multiyear_model.cbm")


# Confusion Matrix
cm = confusion_matrix(cat_y_test, cat_y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=[1, 2, 3])
disp.plot()
plt.title("Confusion Matrix (CatBoost)")
plt.show()

# Classification Report
print('Cat Boost performance')
print(classification_report(cat_y_test, cat_y_pred))
print(f"Cat Boost Accuracy Score: {accuracy_score(cat_y_test, cat_y_pred):.2f}")



# Binarize the output
y_test_bin = label_binarize(cat_y_test, classes=[1, 2, 3])
y_score = np.load("ModelResults/cat/cat_y_score.npy")

for i, class_label in enumerate([1, 2, 3]):
    fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_score[:, i])
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, label=f'Class {class_label} (AUC = {roc_auc:.2f})')

plt.plot([0, 1], [0, 1], 'k--')  # Diagonal line
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Multi-class ROC Curve (CatBoost)')
plt.legend(loc='lower right')
plt.show()
##########################################################################################################################################################################################
# RF

# Load saved data
rf_X_test = pd.read_csv("ModelResults/rf/rf_X_test.csv")
rf_y_test = pd.read_csv("ModelResults/rf/rf_y_test.csv").squeeze()
rf_y_pred = pd.read_csv("ModelResults/rf/rf_y_pred.csv").squeeze()


# Load model
rf_model = joblib.load("ModelResults/rf/rf_model_pipeline.joblib")


# Confusion Matrix
cm = confusion_matrix(rf_y_test, rf_y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=[1, 2, 3])
disp.plot()
plt.title("Confusion Matrix (RandomForest)")
plt.show()



# Classification Report
print('Random Forest Boost performance')
print(classification_report(rf_y_test, rf_y_pred))
print(f"Random Forest Accuracy Score: {accuracy_score(rf_y_test, rf_y_pred):.2f}")


# Binarize the output
y_test_bin = label_binarize(rf_y_test, classes=[0, 1, 2])
y_score = np.load("ModelResults/rf/rf_y_score.npy")

for i, class_label in enumerate([1, 2, 3]):
    fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_score[:, i])
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, label=f'Class {class_label} (AUC = {roc_auc:.2f})')

plt.plot([0, 1], [0, 1], 'k--')  # Diagonal line
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Multi-class ROC Curve (Random Forest)')
plt.legend(loc='lower right')
plt.show()



##########################################################################################################################################################################################
# XGB


# Load saved data
xgb_X_test = pd.read_csv("ModelResults/xgb/xgb_X_test.csv")
xgb_y_test = pd.read_csv("ModelResults/xgb/xgb_y_test.csv").squeeze()
xgb_y_pred = pd.read_csv("ModelResults/xgb/xgb_y_pred.csv").squeeze()


# Load model
xgb_model = joblib.load("ModelResults/xgb/xgb_model_pipeline.joblib")


# Confusion Matrix

cm = confusion_matrix(xgb_y_test, xgb_y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=[1, 2, 3])
disp.plot()
plt.title("Confusion Matrix (XGB)")
plt.show()

# Classification Report
print('XGB performance')
print(classification_report(xgb_y_test, xgb_y_pred))
print(f"XGB Accuracy Score: {accuracy_score(xgb_y_test, xgb_y_pred):.2f}")

# Feature Importances (if saved)
importances_df = pd.read_csv("ModelResults/xgb/xgb_feature_importances.csv")


importances_df = importances_df.sort_values('importance', ascending= False) 

# Plot top 20
top_n = 5
top_features = importances_df.head(top_n)
top_features.columns = top_features.columns.str.capitalize()
#all_features.append(top_features)

top_features['Feature'] = top_features['Feature'].str.replace(r'^(num__|cat_)', '', regex=True).str.lower()

# Ensure feature_definitions Feature column is also lowercase for matching
feature_definitions['Feature'] = feature_definitions['Feature'].str.lower()

# Apply function to create a Label column
top_features['Label'] = top_features['Feature'].apply(fuzzy_label_match)

# Wrap y-axis labels
top_features = top_features.copy()
top_features['Wrapped Label'] = top_features['Label'].apply(lambda x: textwrap.fill(x, 25))

plt.figure(figsize=(10, 6))
sns.barplot(data=top_features, x='Importance', y='Wrapped Label')

plt.title(f'Top {top_n} Feature Importances (Extreme Gradient Boost)', fontsize=14)
plt.xlabel("Importance")
plt.ylabel("")

plt.tight_layout()
plt.show()



# Binarize the output
y_test_bin = label_binarize(xgb_y_test, classes=[0, 1, 2])
y_score = np.load("ModelResults/xgb/xgb_y_score.npy")

for i, class_label in enumerate([1, 2, 3]):
    fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_score[:, i])
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, label=f'Class {class_label} (AUC = {roc_auc:.2f})')

plt.plot([0, 1], [0, 1], 'k--')  # Diagonal line
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Multi-class ROC Curve (xgb)')
plt.legend(loc='lower right')
plt.show()

#####################################################################################################################################################

print(top_features['Feature'])
print(feature_definitions['Feature'])

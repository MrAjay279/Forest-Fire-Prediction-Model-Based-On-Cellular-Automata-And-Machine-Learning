import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import os

from sklearn.metrics import (
    confusion_matrix, ConfusionMatrixDisplay,
    accuracy_score, classification_report
)
from sklearn.model_selection import train_test_split

# Create static folder if not exists
os.makedirs("static", exist_ok=True)

# Load data and model
df = pd.read_csv("Datasets.csv")
pipeline = joblib.load("model_pipeline.pkl")

features = pipeline["preprocessor"]["features"]
scaler = pipeline["preprocessor"]["scaler"]
model = pipeline["model"]
target = 'Label'

# Drop NA
df = df.dropna(subset=features + [target])

# Split data
X = df[features]
y = df[target]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale
X_test_scaled = scaler.transform(X_test)

# Predict
y_pred = model.predict(X_test_scaled)

# 1. Accuracy Bar Plot
accuracy = accuracy_score(y_test, y_pred)
plt.figure(figsize=(6, 4))
plt.bar(["Accuracy"], [accuracy], color='forestgreen')
plt.ylim(0, 1)
plt.title("Model Accuracy")
plt.savefig("static/accuracy_chart.png", bbox_inches='tight')
plt.close()

# 2. Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot(cmap=plt.cm.Blues)
plt.title("Confusion Matrix")
plt.savefig("static/confusion_matrix.png", bbox_inches='tight')
plt.close()

# 3. Feature Importance
importances = model.feature_importances_
plt.figure(figsize=(10, 6))
sns.barplot(x=importances, y=features, palette="rocket")
plt.title("Feature Importances")
plt.xlabel("Importance")
plt.ylabel("Features")
plt.savefig("static/feature_importance.png", bbox_inches='tight')
plt.close()

# 4. Classification Report Heatmap
report = classification_report(y_test, y_pred, output_dict=True)
report_df = pd.DataFrame(report).iloc[:-1, :].T  # Remove 'accuracy'
plt.figure(figsize=(8, 4))
sns.heatmap(report_df, annot=True, cmap="YlGnBu", fmt=".2f")
plt.title("Classification Report")
plt.savefig("static/classification_report.png", bbox_inches='tight')
plt.close()

# 5. Prediction Distribution
plt.figure(figsize=(6, 4))
sns.histplot(y_test, label='Actual', color='blue', kde=True, stat="density")
sns.histplot(y_pred, label='Predicted', color='orange', kde=True, stat="density")
plt.title("Actual vs Predicted Distribution")
plt.legend()
plt.savefig("static/prediction_distribution.png", bbox_inches='tight')
plt.close()

# 6. Enhanced Confusion Matrix (Custom Heatmap)
plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='YlOrBr',
            xticklabels=model.classes_, yticklabels=model.classes_)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Enhanced Confusion Matrix")
plt.savefig("static/enhanced_confusion_matrix.png", bbox_inches='tight')
plt.close()

print("✅ All charts saved in 'static/' folder:")
print(" - accuracy_chart.png")
print(" - confusion_matrix.png")
print(" - feature_importance.png")
print(" - classification_report.png")
print(" - prediction_distribution.png")
print(" - enhanced_confusion_matrix.png")

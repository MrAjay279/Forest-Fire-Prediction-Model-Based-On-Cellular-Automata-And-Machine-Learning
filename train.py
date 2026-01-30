import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score

# Load data
df = pd.read_csv("Datasets.csv")  # Change filename if needed

# Define the features and target
features = ['Temperature', 'RH', 'Ws', 'Rain', 'FFMC', 'DMC', 'DC', 'ISI', 'BUI', 'FWI']
target = 'Label'

# Clean any missing values if needed
df = df.dropna(subset=features + [target])

# Split into features and target
X = df[features]
y = df[target]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Initialize models
models = {
    "RandomForest": RandomForestClassifier(random_state=42),
    "DecisionTree": DecisionTreeClassifier(random_state=42),
    "XGBoost": XGBClassifier(random_state=42)
}

# Dictionary to store model pipelines
pipelines = {}

# Train and evaluate each model
for model_name, model in models.items():
    # Train the model
    model.fit(X_train_scaled, y_train)
    
    # Evaluate the model
    y_pred = model.predict(X_test_scaled)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy of {model_name}: {accuracy:.4f}")
    
    # Save the model and preprocessor
    pipeline = {
        "model": model,
        "preprocessor": {
            "scaler": scaler,
            "features": features
        }
    }
    
    # Save the model to disk
    joblib.dump(pipeline, f"{model_name}_pipeline.pkl")
    print(f"✅ {model_name} model pipeline saved as {model_name}_pipeline.pkl")

# Now, the code will train three models: Random Forest, Decision Tree, and XGBoost,
# print the accuracy for each model, and save them into separate files.

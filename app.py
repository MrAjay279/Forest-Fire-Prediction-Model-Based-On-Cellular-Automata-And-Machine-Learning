from flask import Flask, render_template, request
import joblib
import numpy as np
import os

class FireRiskPredictionApp:
    def __init__(self):
        self.app = Flask(__name__)
        
        # Dictionary to load models from the saved pipeline files
        self.models = {
            "RandomForest": joblib.load("RandomForest_pipeline.pkl"),
            "DecisionTree": joblib.load("DecisionTree_pipeline.pkl"),
            "XGBoost": joblib.load("XGBoost_pipeline.pkl")
        }

        self.app.add_url_rule('/', 'index', self.index)
        self.app.add_url_rule('/predict', 'predict', self.predict, methods=['GET', 'POST'])
        self.app.add_url_rule('/charts', 'charts', self.charts)
        self.app.add_url_rule('/simulate', 'simulate', self.simulate)

    def index(self):
        return render_template('index.html')

    def predict(self):
        if request.method == 'POST':
            try:
                selected_model = request.form['model']  # Get the model selected by the user
                model_pipeline = self.models[selected_model]
                model = model_pipeline["model"]
                scaler = model_pipeline["preprocessor"]["scaler"]
                features = model_pipeline["preprocessor"]["features"]
                
                # Extract input values from the form
                input_values = [float(request.form[f]) for f in features]
                
                # Scale the input values
                scaled_values = scaler.transform([input_values])
                
                # Make a prediction
                prediction = model.predict(scaled_values)[0]
                result = "🔥 High Fire Risk" if prediction == 1 else "✅ Low Fire Risk"
                
                return render_template('predict.html', prediction=result)
            except Exception as e:
                return render_template('predict.html', prediction=f"Error: {e}")
        return render_template('predict.html', prediction=None)

    def charts(self):
        return render_template('charts.html')

    def simulate(self):
        os.system("python simulate.py")
        return render_template('simulation.html')

    def run(self):
        self.app.run(debug=True)


if __name__ == '__main__':
    app = FireRiskPredictionApp()
    app.run()

from flask import Flask, render_template, request, jsonify
import numpy as np
import pandas as pd
import joblib
import os

app = Flask(__name__)

# Load the model
model_path = os.path.join('model', 'model.pkl')
if os.path.exists(model_path):
    model = joblib.load(model_path)
else:
    # Train model if it doesn't exist
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler


    # Prefer the new comma-separated CSV if present
    csv_converted_path = os.path.join('model', 'heart_converted.csv')
    if os.path.exists(csv_converted_path):
        data = pd.read_csv(csv_converted_path, sep=',')
    elif os.path.exists(os.path.join('model', 'heart.csv')):
        data = pd.read_csv(os.path.join('model', 'heart.csv'), sep='\t')
    elif os.path.exists('D:/heart_disease.csv'):
        data = pd.read_csv('D:/heart_disease.csv', sep='\t')
    else:
        raise FileNotFoundError(
            "Dataset not found: 'model/heart_converted.csv', 'model/heart.csv' or 'D:/heart_disease.csv'. Please place the heart disease dataset in one of these locations.")


    # Use the provided dataset columns
    label_col = 'Heart Disease Status'
    if label_col not in data.columns:
        raise ValueError(f"Label column '{label_col}' not found in dataset. Columns found: {list(data.columns)}")

    feature_cols = [
        'Age', 'Gender', 'Blood Pressure', 'Cholesterol Level', 'Exercise Habits', 'Smoking',
        'Family Heart Disease', 'Diabetes', 'BMI', 'High Blood Pressure', 'Low HDL Cholesterol',
        'High LDL Cholesterol', 'Alcohol Consumption', 'Stress Level', 'Sleep Hours',
        'Sugar Consumption', 'Triglyceride Level', 'Fasting Blood Sugar', 'CRP Level', 'Homocysteine Level'
    ]
    for col in feature_cols:
        if col not in data.columns:
            raise ValueError(f"Feature column '{col}' not found in dataset. Columns found: {list(data.columns)}")


    X = data[feature_cols]
    y = data[label_col]

    # One-hot encode categorical features
    X_encoded = pd.get_dummies(X)

    X_train, X_test, y_train, y_test = train_test_split(X_encoded, y, test_size=0.2, random_state=42)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train_scaled, y_train)

    # Save the model, scaler, and columns used for training
    os.makedirs('model', exist_ok=True)
    joblib.dump(model, model_path)
    joblib.dump(scaler, os.path.join('model', 'scaler.pkl'))
    joblib.dump(X_encoded.columns.tolist(), os.path.join('model', 'model_columns.pkl'))

@app.route('/')
def home():
    return render_template('index.html', prediction=None, probability=None)

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    prediction = None
    probability = None
    if request.method == 'POST':
        try:
            features = {
                'Age': float(request.form['Age']),
                'Gender': float(request.form['Gender']),
                'Blood Pressure': float(request.form['Blood_Pressure']),
                'Cholesterol Level': float(request.form['Cholesterol_Level']),
                'Exercise Habits': float(request.form['Exercise_Habits']),
                'Smoking': float(request.form['Smoking']),
                'Family Heart Disease': float(request.form['Family_Heart_Disease']),
                'Diabetes': float(request.form['Diabetes']),
                'BMI': float(request.form['BMI']),
                'High Blood Pressure': float(request.form['High_Blood_Pressure']),
                'Low HDL Cholesterol': float(request.form['Low_HDL_Cholesterol']),
                'High LDL Cholesterol': float(request.form['High_LDL_Cholesterol']),
                'Alcohol Consumption': float(request.form['Alcohol_Consumption']),
                'Stress Level': float(request.form['Stress_Level']),
                'Sleep Hours': float(request.form['Sleep_Hours']),
                'Sugar Consumption': float(request.form['Sugar_Consumption']),
                'Triglyceride Level': float(request.form['Triglyceride_Level']),
                'Fasting Blood Sugar': float(request.form['Fasting_Blood_Sugar']),
                'CRP Level': float(request.form['CRP_Level']),
                'Homocysteine Level': float(request.form['Homocysteine_Level'])
            }
            # ...existing code for prediction...
            features_array = np.array(list(features.values())).reshape(1, -1)
            scaler = joblib.load(os.path.join('model', 'scaler.pkl'))
            features_scaled = scaler.transform(features_array)
            prediction = model.predict(features_scaled)[0]
            probability = model.predict_proba(features_scaled)[0][1]
            return render_template('predict.html', prediction=prediction, probability=probability, features=features)
        except Exception as e:
            return render_template('predict.html', error=str(e), prediction=prediction, probability=probability)
    # Always pass prediction/probability=None for GET
    return render_template('predict.html', prediction=prediction, probability=probability)

@app.route('/about')
def about():
    return render_template('about.html', prediction=None, probability=None)

@app.route('/contact')
def contact():
    return render_template('contact.html', prediction=None, probability=None)

if __name__ == '__main__':
    app.run(debug=True)

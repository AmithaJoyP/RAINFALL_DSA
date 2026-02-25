from flask import Flask, render_template, request, jsonify
import pickle
import numpy as np
import pandas as pd
import os

app = Flask(__name__)

# Load model and artifacts
def load_artifacts():
    """Load all saved model artifacts"""
    try:
        with open('rainfall_prediction_model.pkl', 'rb') as f:
            model = pickle.load(f)
        
        with open('encoder.pkl', 'rb') as f:
            encoder = pickle.load(f)
        
        with open('scaler.pkl', 'rb') as f:
            scaler = pickle.load(f)
        
        with open('feature_columns.pkl', 'rb') as f:
            feature_columns = pickle.load(f)
        
        with open('subdivisions.pkl', 'rb') as f:
            subdivisions = pickle.load(f)
        
        return model, encoder, scaler, feature_columns, subdivisions
    except FileNotFoundError as e:
        print(f"Error loading artifacts: {e}")
        print("Please run train_model.py first to generate model files!")
        return None, None, None, None, None

# Load artifacts at startup
model, encoder, scaler, feature_columns, subdivisions = load_artifacts()

@app.route('/')
def home():
    """Home page route"""
    return render_template('index.html', subdivisions=subdivisions)

@app.route('/predict', methods=['POST'])
def predict():
    """Prediction endpoint"""
    try:
        if model is None:
            return jsonify({
                'error': 'Model not loaded. Please train the model first.'
            }), 500
        
        # Get form data
        data = request.form
        
        # Extract features
        subdivision = data.get('subdivision')
        jan = float(data.get('jan', 0))
        feb = float(data.get('feb', 0))
        mar = float(data.get('mar', 0))
        apr = float(data.get('apr', 0))
        may = float(data.get('may', 0))
        jun = float(data.get('jun', 0))
        jul = float(data.get('jul', 0))
        aug = float(data.get('aug', 0))
        sep = float(data.get('sep', 0))
        oct = float(data.get('oct', 0))
        nov = float(data.get('nov', 0))
        dec = float(data.get('dec', 0))
        lag1 = float(data.get('lag1', 0))
        rolling_mean = float(data.get('rolling_mean', 0))
        
        # Create input dataframe
        input_data = pd.DataFrame({
            'SUBDIVISION': [subdivision],
            'JAN': [jan],
            'FEB': [feb],
            'MAR': [mar],
            'APR': [apr],
            'MAY': [may],
            'JUN': [jun],
            'JUL': [jul],
            'AUG': [aug],
            'SEP': [sep],
            'OCT': [oct],
            'NOV': [nov],
            'DEC': [dec],
            'ANNUAL_RAINFALL_LAG1': [lag1],
            'ANNUAL_RAINFALL_ROLLING_MEAN': [rolling_mean]
        })
        
        # One-hot encode subdivision
        subdivision_encoded = encoder.transform(input_data[['SUBDIVISION']])
        subdivision_df = pd.DataFrame(
            subdivision_encoded,
            columns=encoder.get_feature_names_out(['SUBDIVISION']),
            index=input_data.index
        )
        
        # Concatenate encoded features
        input_data = pd.concat([input_data, subdivision_df], axis=1).drop('SUBDIVISION', axis=1)
        
        # Scale numerical features
        numerical_features = ['JAN', 'FEB', 'MAR', 'APR', 'MAY', 'JUN', 'JUL', 'AUG', 'SEP', 'OCT', 'NOV', 'DEC','ANNUAL_RAINFALL_LAG1', 'ANNUAL_RAINFALL_ROLLING_MEAN']
        
        input_data[numerical_features] = scaler.transform(input_data[numerical_features])
        
        # Make prediction
        prediction = model.predict(input_data)[0]
        
        # Return result
        return render_template('index.html',  subdivisions=subdivisions,prediction=round(prediction, 2),subdivision=subdivision,form_data=data)
    
    except Exception as e:
        return render_template('index.html', subdivisions=subdivisions,error=f"Error making prediction: {str(e)}")

@app.route('/about')
def about():
    """About page route"""
    return render_template('about.html')

@app.route('/api/predict', methods=['POST'])
def api_predict():
    """API endpoint for predictions (JSON)"""
    try:
        if model is None:
            return jsonify({
                'success': False,
                'error': 'Model not loaded'
            }), 500
        
        data = request.get_json()
        
        # Create input dataframe
        input_data = pd.DataFrame({
            'SUBDIVISION': [data['subdivision']],
            'JAN': [data['jan']],
            'FEB': [data['feb']],
            'MAR': [data['mar']],
            'APR': [data['apr']],
            'MAY': [data['may']],
            'JUN': [data['jun']],
            'JUL': [data['jul']],
            'AUG': [data['aug']],
            'SEP': [data['sep']],
            'OCT': [data['oct']],
            'NOV': [data['nov']],
            'DEC': [data['dec']],
            'ANNUAL_RAINFALL_LAG1': [data['lag1']],
            'ANNUAL_RAINFALL_ROLLING_MEAN': [data['rolling_mean']]
        })
        
        # Encode and scale
        subdivision_encoded = encoder.transform(input_data[['SUBDIVISION']])
        subdivision_df = pd.DataFrame(
            subdivision_encoded,
            columns=encoder.get_feature_names_out(['SUBDIVISION']),
            index=input_data.index
        )
        
        input_data = pd.concat([input_data, subdivision_df], axis=1).drop('SUBDIVISION', axis=1)
        
        numerical_features = ['JAN', 'FEB', 'MAR', 'APR', 'MAY', 'JUN', 'JUL', 'AUG', 'SEP', 'OCT', 'NOV', 'DEC','ANNUAL_RAINFALL_LAG1', 'ANNUAL_RAINFALL_ROLLING_MEAN']
        
        input_data[numerical_features] = scaler.transform(input_data[numerical_features])
        
        # Predict
        prediction = model.predict(input_data)[0]
        
        return jsonify({
            'success': True,
            'prediction': round(prediction, 2),
            'subdivision': data['subdivision']
        })
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400

if __name__ == '__main__':
    if model is None:
        print("\n" + "="*60)
        print("WARNING: Model files not found!")
        print("Please run 'python train_model.py' first to train the model.")
        print("="*60 + "\n")
    
    app.run(debug=True, host='0.0.0.0', port=5000)

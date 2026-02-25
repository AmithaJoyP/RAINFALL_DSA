import numpy as np
import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

def load_and_preprocess_data(csv_path):
    """Load and preprocess the rainfall dataset"""
    print("Loading dataset...")
    df = pd.read_csv(csv_path)
    
    # Replace 'NA' string with NaN
    df.replace('NA', np.nan, inplace=True)
    
    # Get numerical columns
    numerical_cols = df.select_dtypes(include=np.number).columns.tolist()
    if 'YEAR' in numerical_cols:
        numerical_cols.remove('YEAR')
    
    # Fill missing values with median
    print("Handling missing values...")
    for col in numerical_cols:
        if df[col].isnull().any():
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val)
    
    # Remove duplicates
    df.drop_duplicates(inplace=True)
    
    print(f"Dataset shape after preprocessing: {df.shape}")
    return df

def create_features(df):
    """Create lag and rolling mean features"""
    print("Creating features...")
    
    # Sort by SUBDIVISION and YEAR
    df = df.sort_values(['SUBDIVISION', 'YEAR']).reset_index(drop=True)
    
    # Create lag feature (previous year's annual rainfall)
    df['ANNUAL_RAINFALL_LAG1'] = df.groupby('SUBDIVISION')['ANNUAL'].shift(1)
    
    # Create rolling mean feature (3-year average)
    df['ANNUAL_RAINFALL_ROLLING_MEAN'] = df.groupby('SUBDIVISION')['ANNUAL'].transform(
        lambda x: x.rolling(window=3, min_periods=1).mean().shift(1)
    )
    
    # Drop rows with NaN in lag features
    df.dropna(subset=['ANNUAL_RAINFALL_LAG1', 'ANNUAL_RAINFALL_ROLLING_MEAN'], inplace=True)
    
    return df

def prepare_training_data(df):
    """Prepare features and target for model training"""
    print("Preparing training data...")
    
    # Select feature columns
    feature_cols = ['SUBDIVISION', 'JAN', 'FEB', 'MAR', 'APR', 'MAY', 'JUN', 
                    'JUL', 'AUG', 'SEP', 'OCT', 'NOV', 'DEC',
                    'ANNUAL_RAINFALL_LAG1', 'ANNUAL_RAINFALL_ROLLING_MEAN']
    
    X = df[feature_cols].copy()
    y = df['ANNUAL'].copy()
    
    # One-hot encode SUBDIVISION
    ohe = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    subdivision_encoded = ohe.fit_transform(X[['SUBDIVISION']])
    subdivision_df = pd.DataFrame(
        subdivision_encoded,
        columns=ohe.get_feature_names_out(['SUBDIVISION']),
        index=X.index
    )
    
    # Concatenate and drop original SUBDIVISION column
    X = pd.concat([X, subdivision_df], axis=1).drop('SUBDIVISION', axis=1)
    
    # Scale numerical features
    numerical_features = ['JAN', 'FEB', 'MAR', 'APR', 'MAY', 'JUN', 'JUL', 'AUG', 'SEP', 'OCT', 'NOV', 'DEC',
'ANNUAL_RAINFALL_LAG1', 'ANNUAL_RAINFALL_ROLLING_MEAN']
    
    scaler = StandardScaler()
    X[numerical_features] = scaler.fit_transform(X[numerical_features])
    
    return X, y, ohe, scaler, feature_cols

def train_models(X, y):
    """Train multiple models and return the best one"""
    print("\nTraining models...")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42, max_depth=15),
        "Gradient Boosting": GradientBoostingRegressor(random_state=42, n_estimators=150),
        "Support Vector Regressor": SVR(kernel='rbf')
    }
    
    best_model = None
    best_model_name = None
    best_r2 = -float('inf')
    
    results = {}
    
    for model_name, model in models.items():
        print(f"\nTraining {model_name}...")
        model.fit(X_train, y_train)
        
        # Predictions
        y_pred = model.predict(X_test)
        
        # Metrics
        mse = mean_squared_error(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        results[model_name] = {
            'MSE': mse,
            'MAE': mae,
            'R2': r2
        }
        
        print(f"  MSE: {mse:.2f}")
        print(f"  MAE: {mae:.2f}")
        print(f"  R2 Score: {r2:.4f}")
        
        # Track best model
        if r2 > best_r2:
            best_r2 = r2
            best_model = model
            best_model_name = model_name
    
    print(f"\n{'='*50}")
    print(f"Best Model: {best_model_name}")
    print(f"Best R2 Score: {best_r2:.4f}")
    print(f"{'='*50}")
    
    return best_model, best_model_name, results

def save_artifacts(model, ohe, scaler, feature_cols, subdivisions):
    """Save model and preprocessing artifacts"""
    print("\nSaving model and artifacts...")
    
    # Save model
    with open('rainfall_prediction_model.pkl', 'wb') as f:
        pickle.dump(model, f)
    
    # Save encoder
    with open('encoder.pkl', 'wb') as f:
        pickle.dump(ohe, f)
    
    # Save scaler
    with open('scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
    
    # Save feature columns
    with open('feature_columns.pkl', 'wb') as f:
        pickle.dump(feature_cols, f)
    
    # Save subdivisions list
    with open('subdivisions.pkl', 'wb') as f:
        pickle.dump(subdivisions, f)
    
    print("All artifacts saved successfully!")

def main():
    """Main training pipeline"""
    print("="*60)
    print("RAINFALL PREDICTION MODEL TRAINING")
    print("="*60)
    
    # Load and preprocess data
    df = load_and_preprocess_data('Sub_Division_IMD_2017.csv')
    
    # Get unique subdivisions
    subdivisions = sorted(df['SUBDIVISION'].unique().tolist())
    
    # Create features
    df = create_features(df)
    
    # Prepare training data
    X, y, ohe, scaler, feature_cols = prepare_training_data(df)
    
    # Train models
    best_model, best_model_name, results = train_models(X, y)
    
    # Save artifacts
    save_artifacts(best_model, ohe, scaler, feature_cols, subdivisions)
    
    print("\n" + "="*60)
    print("TRAINING COMPLETED SUCCESSFULLY!")
    print("="*60)
    print(f"\nModel saved as: rainfall_prediction_model.pkl")
    print(f"Best Model: {best_model_name}")
    
    return results

if __name__ == "__main__":
    results = main()
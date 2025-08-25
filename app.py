import os
import pandas as pd
import numpy as np
import pickle
import json
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# ML Libraries
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# MLflow for tracking
import mlflow
import mlflow.sklearn
import mlflow.tensorflow

# Flask for backend
from flask import Flask, render_template, request, jsonify
from flask_cors import CORS

# Create directories
os.makedirs('data', exist_ok=True)
os.makedirs('models', exist_ok=True)
os.makedirs('templates', exist_ok=True)
os.makedirs('static', exist_ok=True)

class DatasetGenerator:
    """Generate synthetic dataset for diet and fitness recommendations"""
    
    def __init__(self):
        self.activities = ['Running', 'Walking', 'Cycling', 'Swimming', 'Weightlifting', 
                           'Yoga', 'Dancing', 'Boxing', 'Tennis', 'Basketball']
        self.diet_types = ['Mediterranean', 'Keto', 'Vegetarian', 'Vegan', 'Paleo', 
                          'Low-carb', 'Balanced', 'High-protein']
        
    def generate_dataset(self, n_samples=5000):
        """Generate synthetic diet and fitness dataset"""
        np.random.seed(42)
        
        data = {
            'age': np.random.randint(18, 70, n_samples),
            'gender': np.random.choice(['Male', 'Female'], n_samples),
            'height': np.random.normal(170, 10, n_samples),  # cm
            'weight': np.random.normal(70, 15, n_samples),   # kg
            'activity_level': np.random.choice(['Sedentary', 'Light', 'Moderate', 'Active', 'Very Active'], n_samples),
            'fitness_goal': np.random.choice(['Weight Loss', 'Muscle Gain', 'Maintenance', 'Endurance'], n_samples),
            'medical_conditions': np.random.choice(['None', 'Diabetes', 'Hypertension', 'Heart Disease'], n_samples, p=[0.7, 0.1, 0.1, 0.1]),
            'preferred_activity': np.random.choice(self.activities, n_samples),
            'diet_preference': np.random.choice(self.diet_types, n_samples)
        }
        
        df = pd.DataFrame(data)
        
        # Calculate BMI
        df['bmi'] = df['weight'] / ((df['height'] / 100) ** 2)
        
        # Generate target variables (calories and workout duration)
        df['recommended_calories'] = self._calculate_calories(df)
        df['recommended_workout_duration'] = self._calculate_workout_duration(df)
        
        return df
    
    def _calculate_calories(self, df):
        """Calculate recommended daily calories based on features"""
        base_calories = np.where(df['gender'] == 'Male', 2000, 1800)
        
        # Age factor
        age_factor = np.where(df['age'] < 30, 1.1, 
                             np.where(df['age'] < 50, 1.0, 0.9))
        
        # Activity factor
        activity_multiplier = {
            'Sedentary': 1.0,
            'Light': 1.2,
            'Moderate': 1.4,
            'Active': 1.6,
            'Very Active': 1.8
        }
        activity_factor = df['activity_level'].map(activity_multiplier)
        
        # Goal factor
        goal_factor = np.where(df['fitness_goal'] == 'Weight Loss', 0.8,
                              np.where(df['fitness_goal'] == 'Muscle Gain', 1.2, 1.0))
        
        # BMI factor
        bmi_factor = np.where(df['bmi'] < 18.5, 1.1,
                             np.where(df['bmi'] > 25, 0.9, 1.0))
        
        calories = base_calories * age_factor * activity_factor * goal_factor * bmi_factor
        return np.round(calories + np.random.normal(0, 100, len(df))).astype(int)
    
    def _calculate_workout_duration(self, df):
        """Calculate recommended workout duration in minutes"""
        base_duration = 30
        
        # Activity level factor
        activity_multiplier = {
            'Sedentary': 0.8,
            'Light': 1.0,
            'Moderate': 1.3,
            'Active': 1.5,
            'Very Active': 1.8
        }
        activity_factor = df['activity_level'].map(activity_multiplier)
        
        # Goal factor
        goal_factor = np.where(df['fitness_goal'] == 'Weight Loss', 1.3,
                              np.where(df['fitness_goal'] == 'Muscle Gain', 1.2, 1.0))
        
        # Age factor
        age_factor = np.where(df['age'] < 30, 1.2,
                             np.where(df['age'] < 50, 1.0, 0.8))
        
        duration = base_duration * activity_factor * goal_factor * age_factor
        return np.round(duration + np.random.normal(0, 10, len(df))).astype(int)

class DietFitnessModel:
    """ML Model for diet and fitness recommendations"""
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.sklearn_model = None
        self.tf_model = None
        
    def preprocess_data(self, df):
        """Preprocess the dataset"""
        df_processed = df.copy()
        
        # Encode categorical variables
        categorical_cols = ['gender', 'activity_level', 'fitness_goal', 
                           'medical_conditions', 'preferred_activity', 'diet_preference']
        
        for col in categorical_cols:
            if col not in self.label_encoders:
                self.label_encoders[col] = LabelEncoder()
                df_processed[col] = self.label_encoders[col].fit_transform(df[col])
            else:
                df_processed[col] = self.label_encoders[col].transform(df[col])
        
        return df_processed
    
    def train_sklearn_model(self, X_train, y_train_calories, y_train_duration):
        """Train sklearn RandomForest model"""
        # Train model for calorie prediction
        self.sklearn_model_calories = RandomForestRegressor(n_estimators=100, random_state=42)
        self.sklearn_model_calories.fit(X_train, y_train_calories)
        
        # Train model for workout duration prediction
        self.sklearn_model_duration = RandomForestRegressor(n_estimators=100, random_state=42)
        self.sklearn_model_duration.fit(X_train, y_train_duration)
        
        return self.sklearn_model_calories, self.sklearn_model_duration
    
    def train_tensorflow_model(self, X_train, y_train_calories, y_train_duration, X_val, y_val_calories, y_val_duration):
        """Train TensorFlow neural network model"""
        # Model for calorie prediction
        self.tf_model_calories = keras.Sequential([
            layers.Dense(64, activation='relu', input_shape=(X_train.shape[1],)),
            layers.Dropout(0.3),
            layers.Dense(32, activation='relu'),
            layers.Dropout(0.2),
            layers.Dense(16, activation='relu'),
            layers.Dense(1)
        ])
        
        self.tf_model_calories.compile(optimizer='adam', loss='mse', metrics=['mae'])
        
        # Model for duration prediction
        self.tf_model_duration = keras.Sequential([
            layers.Dense(64, activation='relu', input_shape=(X_train.shape[1],)),
            layers.Dropout(0.3),
            layers.Dense(32, activation='relu'),
            layers.Dropout(0.2),
            layers.Dense(16, activation='relu'),
            layers.Dense(1)
        ])
        
        self.tf_model_duration.compile(optimizer='adam', loss='mse', metrics=['mae'])
        
        # Train models
        history_calories = self.tf_model_calories.fit(
            X_train, y_train_calories,
            validation_data=(X_val, y_val_calories),
            epochs=50, batch_size=32, verbose=0
        )
        
        history_duration = self.tf_model_duration.fit(
            X_train, y_train_duration,
            validation_data=(X_val, y_val_duration),
            epochs=50, batch_size=32, verbose=0
        )
        
        return self.tf_model_calories, self.tf_model_duration
    
    def predict(self, X, model_type='sklearn'):
        """Make predictions"""
        if model_type == 'sklearn':
            calories_pred = self.sklearn_model_calories.predict(X)
            duration_pred = self.sklearn_model_duration.predict(X)
        else:
            calories_pred = self.tf_model_calories.predict(X, verbose=0).flatten()
            duration_pred = self.tf_model_duration.predict(X, verbose=0).flatten()
        
        return calories_pred, duration_pred

class MLflowTracker:
    """MLflow experiment tracking"""
    
    def __init__(self, experiment_name="diet_fitness_recommendation"):
        mlflow.set_experiment(experiment_name)
    
    def log_experiment(self, model, X_test, y_test_calories, y_test_duration, model_type):
        """Log experiment to MLflow"""
        with mlflow.start_run(run_name=f"{model_type}_model_{datetime.now().strftime('%Y%m%d_%H%M%S')}"):
            # Make predictions
            calories_pred, duration_pred = model.predict(X_test, model_type)
            
            # Calculate metrics for calories
            mse_calories = mean_squared_error(y_test_calories, calories_pred)
            r2_calories = r2_score(y_test_calories, calories_pred)
            mae_calories = mean_absolute_error(y_test_calories, calories_pred)
            
            # Calculate metrics for duration
            mse_duration = mean_squared_error(y_test_duration, duration_pred)
            r2_duration = r2_score(y_test_duration, duration_pred)
            mae_duration = mean_absolute_error(y_test_duration, duration_pred)
            
            # Log parameters
            mlflow.log_param("model_type", model_type)
            mlflow.log_param("test_size", len(X_test))
            
            # Log metrics
            mlflow.log_metric("mse_calories", mse_calories)
            mlflow.log_metric("r2_calories", r2_calories)
            mlflow.log_metric("mae_calories", mae_calories)
            mlflow.log_metric("mse_duration", mse_duration)
            mlflow.log_metric("r2_duration", r2_duration)
            mlflow.log_metric("mae_duration", mae_duration)
            
            # Log models
            if model_type == 'sklearn':
                mlflow.sklearn.log_model(model.sklearn_model_calories, "calories_model")
                mlflow.sklearn.log_model(model.sklearn_model_duration, "duration_model")
            else:
                mlflow.tensorflow.log_model(model.tf_model_calories, "calories_model")
                mlflow.tensorflow.log_model(model.tf_model_duration, "duration_model")
            
            print(f"{model_type.upper()} Model Metrics:")
            print(f"Calories - MSE: {mse_calories:.2f}, R2: {r2_calories:.3f}, MAE: {mae_calories:.2f}")
            print(f"Duration - MSE: {mse_duration:.2f}, R2: {r2_duration:.3f}, MAE: {mae_duration:.2f}")
            print("-" * 50)

def train_models():
    """Main training pipeline"""
    print("Starting Diet & Fitness Recommendation System Training...")
    
    # Generate dataset
    print("1. Generating dataset...")
    generator = DatasetGenerator()
    df = generator.generate_dataset(5000)
    df.to_csv('data/diet_fitness_dataset.csv', index=False)
    print(f"Dataset saved with {len(df)} samples")
    
    # Initialize model and MLflow tracker
    model = DietFitnessModel()
    tracker = MLflowTracker()
    
    # Preprocess data
    print("2. Preprocessing data...")
    df_processed = model.preprocess_data(df)
    
    # Prepare features and targets
    feature_cols = ['age', 'gender', 'height', 'weight', 'bmi', 'activity_level', 
                   'fitness_goal', 'medical_conditions', 'preferred_activity', 'diet_preference']
    X = df_processed[feature_cols]
    y_calories = df_processed['recommended_calories']
    y_duration = df_processed['recommended_workout_duration']
    
    # Scale features
    X_scaled = model.scaler.fit_transform(X)
    
    # Split data
    X_train, X_test, y_train_cal, y_test_cal, y_train_dur, y_test_dur = train_test_split(
        X_scaled, y_calories, y_duration, test_size=0.2, random_state=42
    )
    
    X_train, X_val, y_train_cal, y_val_cal, y_train_dur, y_val_dur = train_test_split(
        X_train, y_train_cal, y_train_dur, test_size=0.2, random_state=42
    )
    
    # Train sklearn models
    print("3. Training sklearn models...")
    model.train_sklearn_model(X_train, y_train_cal, y_train_dur)
    tracker.log_experiment(model, X_test, y_test_cal, y_test_dur, 'sklearn')
    
    # Train TensorFlow models
    print("4. Training TensorFlow models...")
    model.train_tensorflow_model(X_train, y_train_cal, y_train_dur, X_val, y_val_cal, y_val_dur)
    tracker.log_experiment(model, X_test, y_test_cal, y_test_dur, 'tensorflow')
    
    # Save models
    print("5. Saving models...")
    with open('models/diet_fitness_model.pkl', 'wb') as f:
        pickle.dump(model, f)
    
    print("Training completed! Models saved to 'models/' directory")
    print("Run 'mlflow ui' to view experiment tracking results")
    
    return model

def generate_recommendations(user_data, calories, duration):
    """Generate personalized recommendations"""
    recommendations = {}
    
    # Diet recommendations
    diet_tips = {
        'Weight Loss': [
            "Focus on lean proteins and vegetables",
            "Reduce portion sizes gradually",
            "Drink plenty of water before meals",
            "Avoid processed foods and sugary drinks"
        ],
        'Muscle Gain': [
            "Increase protein intake (1.6-2.2g per kg body weight)",
            "Eat frequent, balanced meals",
            "Include complex carbohydrates post-workout",
            "Consider protein supplements if needed"
        ],
        'Maintenance': [
            "Follow a balanced diet with all food groups",
            "Practice portion control",
            "Include variety in your meals",
            "Stay hydrated throughout the day"
        ],
        'Endurance': [
            "Focus on complex carbohydrates for energy",
            "Stay well-hydrated during activities",
            "Include anti-inflammatory foods",
            "Time your meals around workouts"
        ]
    }
    
    # Workout recommendations
    workout_tips = {
        'Weight Loss': [
            "Combine cardio with strength training",
            "Try high-intensity interval training (HIIT)",
            "Aim for 150-300 minutes of moderate exercise weekly",
            "Include activities you enjoy to stay consistent"
        ],
        'Muscle Gain': [
            "Focus on compound exercises",
            "Progressive overload is key",
            "Allow adequate rest between sessions",
            "Target all major muscle groups twice per week"
        ],
        'Maintenance': [
            "Mix different types of exercises",
            "Aim for at least 150 minutes of moderate activity weekly",
            "Include flexibility and balance exercises",
            "Stay active throughout the day"
        ],
        'Endurance': [
            "Gradually increase workout duration",
            "Include both steady-state and interval training",
            "Don't forget strength training",
            "Focus on proper recovery and rest days"
        ]
    }
    
    # Get recommendations based on fitness goal
    fitness_goal = user_data['fitness_goal']
    recommendations['diet'] = diet_tips.get(fitness_goal, diet_tips['Maintenance'])
    recommendations['workout'] = workout_tips.get(fitness_goal, workout_tips['Maintenance'])
    
    # Add specific recommendations based on medical conditions
    if user_data['medical_conditions'] != 'None':
        medical_condition = user_data['medical_conditions']
        if medical_condition == 'Diabetes':
            recommendations['medical'] = [
                "Monitor blood sugar levels regularly",
                "Choose complex carbohydrates over simple sugars",
                "Exercise at consistent times daily",
                "Consult your doctor before starting new routines"
            ]
        elif medical_condition == 'Hypertension':
            recommendations['medical'] = [
                "Limit sodium intake to less than 2300mg daily",
                "Include potassium-rich foods like bananas",
                "Avoid high-intensity exercises initially",
                "Practice stress-reduction techniques"
            ]
        elif medical_condition == 'Heart Disease':
            recommendations['medical'] = [
                "Start with low-intensity exercises",
                "Focus on heart-healthy foods like omega-3 rich fish",
                "Monitor your heart rate during workouts",
                "Get medical clearance before exercising"
            ]
    
    return recommendations

# Flask Backend
app = Flask(__name__)
CORS(app)

# Load trained model
try:
    with open('models/diet_fitness_model.pkl', 'rb') as f:
        trained_model = pickle.load(f)
    print("Trained model loaded successfully!")
except FileNotFoundError:
    print("No trained model found. Please run training first.")
    trained_model = None

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        if trained_model is None:
            return jsonify({'error': 'Model not trained yet. Please train the model first.'})
        
        # Get form data
        data = request.get_json()
        
        # Prepare input data
        input_data = pd.DataFrame([{
            'age': int(data['age']),
            'gender': data['gender'],
            'height': float(data['height']),
            'weight': float(data['weight']),
            'activity_level': data['activity_level'],
            'fitness_goal': data['fitness_goal'],
            'medical_conditions': data['medical_conditions'],
            'preferred_activity': data['preferred_activity'],
            'diet_preference': data['diet_preference']
        }])
        
        # Calculate BMI
        input_data['bmi'] = input_data['weight'] / ((input_data['height'] / 100) ** 2)
        
        # Preprocess
        input_processed = trained_model.preprocess_data(input_data)
        feature_cols = ['age', 'gender', 'height', 'weight', 'bmi', 'activity_level', 
                       'fitness_goal', 'medical_conditions', 'preferred_activity', 'diet_preference']
        X_input = input_processed[feature_cols]
        X_input_scaled = trained_model.scaler.transform(X_input)
        
        # Make predictions with both models
        sklearn_calories, sklearn_duration = trained_model.predict(X_input_scaled, 'sklearn')
        tf_calories, tf_duration = trained_model.predict(X_input_scaled, 'tensorflow')
        
        # Generate recommendations
        recommendations = generate_recommendations(input_data.iloc[0], sklearn_calories[0], sklearn_duration[0])
        
        return jsonify({
            'sklearn_predictions': {
                'calories': int(sklearn_calories[0]),
                'workout_duration': int(sklearn_duration[0])
            },
            'tensorflow_predictions': {
                'calories': int(tf_calories[0]),
                'workout_duration': int(tf_duration[0])
            },
            'recommendations': recommendations,
            'bmi': round(input_data['bmi'].iloc[0], 1)
        })
        
    except Exception as e:
        return jsonify({'error': str(e)})

@app.route('/train', methods=['POST'])
def train_models_endpoint():
    """Endpoint to train models"""
    try:
        global trained_model
        trained_model = train_models()
        return jsonify({'message': 'Models trained successfully!'})
    except Exception as e:
        return jsonify({'error': str(e)})

if __name__ == '__main__':
    # Check if models exist, if not train them
    if not os.path.exists('models/diet_fitness_model.pkl'):
        print("No trained model found. Training models...")
        train_models()
        try:
            with open('models/diet_fitness_model.pkl', 'rb') as f:
                trained_model = pickle.load(f)
        except FileNotFoundError:
            trained_model = None
    
    print("\n" + "="*50)
    print("🏋️‍♂️ Diet & Fitness Recommendation System")
    print("="*50)
    print("🚀 Server starting on http://localhost:5000")
    print("📊 MLflow UI: Run 'mlflow ui' in terminal")
    print("="*50 + "\n")
    
    app.run(debug=True, host='0.0.0.0', port=5000)
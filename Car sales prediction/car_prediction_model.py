import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
import joblib

from car_prediction_preprocessing import preprocess_car_data

def train_and_evaluate_model(file_path):
    # Preprocess the data
    X_processed, y, preprocessor_pipeline, _, _ = preprocess_car_data(file_path)

    # Split data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(X_processed, y, test_size=0.2, random_state=42)

    # Initialize and train the RandomForestRegressor model
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # Make predictions on the test set
    y_pred = model.predict(X_test)

    # Evaluate the model
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print(f"Mean Absolute Error: {mae:.2f}")
    print(f"R-squared: {r2:.2f}")

    # Save the trained model and preprocessor pipeline
    joblib.dump(model, 'f:\\Projects\\ShadowFox\\Car sales prediction\\car_prediction_model.pkl')
    joblib.dump(preprocessor_pipeline, 'f:\\Projects\\ShadowFox\\Car sales prediction\\car_prediction_preprocessor.pkl')

    print("Model and preprocessor saved successfully.")
    return model, preprocessor_pipeline

if __name__ == "__main__":
    file_path = 'f:\\Projects\\ShadowFox\\Car sales prediction\\car_sales_data.csv'
    trained_model, trained_preprocessor = train_and_evaluate_model(file_path)
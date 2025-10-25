import pandas as pd
import joblib

def predict_car_price(new_car_features):
    # Load the trained model and preprocessor
    model = joblib.load('f:\\Projects\\ShadowFox\\Car sales prediction\\car_prediction_model.pkl')
    preprocessor_pipeline = joblib.load('f:\\Projects\\ShadowFox\\Car sales prediction\\car_prediction_preprocessor.pkl')

    # Create a DataFrame from the new car features
    new_car_df = pd.DataFrame([new_car_features])

    # Preprocess the new car features using the loaded pipeline
    new_car_processed = preprocessor_pipeline.transform(new_car_df)

    # Make a prediction
    predicted_price = model.predict(new_car_processed)

    return predicted_price[0]

if __name__ == "__main__":
    # Example usage:
    # The features should match the order and type of the training data
    # Manufacturer,Model,Engine size,Fuel type,Year of manufacture,Mileage
    example_car = {
        'Manufacturer': 'Ford',
        'Model': 'Fiesta',
        'Engine size': 1.0,
        'Fuel type': 'Petrol',
        'Year of manufacture': 2015,
        'Mileage': 50000
    }

    predicted_price = predict_car_price(example_car)
    print(f"Predicted selling price for the example car: {predicted_price:.2f}")

    # You can also take user input for prediction
    print("\nEnter details for a new car to predict its price:")
    manufacturer = input("Manufacturer: ")
    model = input("Model: ")
    engine_size = float(input("Engine size (e.g., 1.0): "))
    fuel_type = input("Fuel type (e.g., Petrol, Diesel, Hybrid): ")
    year_of_manufacture = int(input("Year of manufacture: "))
    mileage = int(input("Mileage: "))

    user_car = {
        'Manufacturer': manufacturer,
        'Model': model,
        'Engine size': engine_size,
        'Fuel type': fuel_type,
        'Year of manufacture': year_of_manufacture,
        'Mileage': mileage
    }

    user_predicted_price = predict_car_price(user_car)
    print(f"Predicted selling price for your car: {user_predicted_price:.2f}")
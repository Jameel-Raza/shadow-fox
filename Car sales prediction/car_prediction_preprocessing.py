import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

def preprocess_car_data(file_path):
    # Load the dataset
    df = pd.read_csv(file_path)

    # Define target and features
    X = df.drop('Price', axis=1)
    y = df['Price']

    # Identify categorical and numerical features
    categorical_features = X.select_dtypes(include=['object']).columns
    numerical_features = X.select_dtypes(include=['int64', 'float64']).columns

    # Create preprocessing pipelines for numerical and categorical features
    numerical_transformer = StandardScaler()
    categorical_transformer = OneHotEncoder(handle_unknown='ignore')

    # Create a column transformer to apply different transformations to different columns
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numerical_transformer, numerical_features),
            ('cat', categorical_transformer, categorical_features)
        ])

    # Create a preprocessing pipeline
    pipeline = Pipeline(steps=[('preprocessor', preprocessor)])

    # Fit and transform the data
    X_processed = pipeline.fit_transform(X)

    return X_processed, y, pipeline, categorical_features, numerical_features

if __name__ == "__main__":
    file_path = 'f:\\Projects\\ShadowFox\\Car sales prediction\\car_sales_data.csv'
    X_processed, y, preprocessor_pipeline, cat_features, num_features = preprocess_car_data(file_path)

    print("Shape of processed features:", X_processed.shape)
    print("First 5 rows of processed features (sparse matrix representation):\n", X_processed[:5])
    print("Target variable (first 5 values):\n", y.head())
    print("Categorical features identified:", cat_features.tolist())
    print("Numerical features identified:", num_features.tolist())
import pandas as pd
from sklearn.impute import SimpleImputer

def date_to_season(date):
    """Convert date to season."""
    month = date.month
    if month in [12, 1, 2]:
        return 'Summer'
    elif month in [3, 4, 5]:
        return 'Autumn'
    elif month in [6, 7, 8]:
        return 'Winter'
    else:
        return 'Spring'

def handle_missing_values(df):
    """Handle missing values in the dataset."""
    numeric_features = df.select_dtypes(include=['float64', 'int64']).columns
    categorical_features = df.select_dtypes(include=['object']).columns
    
    num_imputer = SimpleImputer(strategy='median')
    df[numeric_features] = num_imputer.fit_transform(df[numeric_features])
    
    cat_imputer = SimpleImputer(strategy='most_frequent')
    df[categorical_features] = cat_imputer.fit_transform(df[categorical_features])
    
    return df
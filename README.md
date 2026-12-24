# Australian Rain Prediction Model

## Overview
This project implements machine learning models to predict rainfall in Australia using historical weather data. It compares the performance of Random Forest and Logistic Regression classifiers to predict whether it will rain today based on various weather parameters.

Pipeline design, evaluation and known limitations: [ARCHITECTURE.md](ARCHITECTURE.md).

## Dataset
The dataset contains daily weather observations from multiple Australian weather stations. 
Source: [Weather Dataset](https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/_0eYOqji3unP1tDNKWZMjg/weatherAUS-2.csv)

### Features
- **Temperature**: MinTemp, MaxTemp
- **Wind**: WindGustSpeed, WindSpeed9am, WindSpeed3pm
- **Humidity**: Humidity9am, Humidity3pm
- **Pressure**: Pressure9am, Pressure3pm
- **Cloud**: Cloud9am, Cloud3pm
- **RainYesterday**: Whether it rained the previous day
- **Season**: Derived from dates (Summer, Autumn, Winter, Spring)

## Data Preprocessing
1. **Handling Missing Values**
   - Removed columns with high missing rates (Sunshine, Evaporation)
   - Numerical features: Imputed with median values
   - Categorical features: Imputed with most frequent values

2. **Feature Engineering**
   - Converted dates to seasonal categories
   - Renamed target variables for clarity:
     - RainToday → RainYesterday
     - RainTomorrow → RainToday

3. **Data Transformation**
   - Standardization for numerical features
   - One-hot encoding for categorical features

## Models

### Random Forest Classifier
- **Hyperparameters Tuned**:
  - n_estimators: [50, 100]
  - max_depth: [None, 10, 20]
  - min_samples_split: [2, 5]
- **Cross-validation**: 5-fold stratified

### Logistic Regression
- **Hyperparameters Tuned**:
  - solver: liblinear
  - penalty: [l1, l2]
  - class_weight: [None, balanced]

## Project Structure
```
rain-prediction/
├── data/                # Dataset storage
├── notebook/            # Jupyter notebooks
├── src/                # Source code
├── outputs/            # Model outputs and figures
├── requirements.txt    # Dependencies
└── README.md          # Project documentation
```

## Setup and Installation

1. Clone the repository
```bash
git clone [repository-url]
```

2. Install dependencies
```bash
pip install -r requirements.txt
```

## Required Libraries
```python
numpy==1.24.3
pandas==2.0.3
matplotlib==3.7.2
scikit-learn==1.3.0
seaborn==0.12.2
jupyter==1.0.0
```

## Usage

1. Run the Jupyter notebook:
```bash
jupyter notebook notebooks/RainClassifier.ipynb
```

2. The notebook contains:
   - Data loading and preprocessing
   - Model training and evaluation
   - Visualization of results

## Results
- Model performance evaluated using:
  - Accuracy score
  - Classification report (Precision, Recall, F1-score)
  - Confusion matrix visualization
- Comparative analysis between Random Forest and Logistic Regression

## Contributing
1. Fork the repository
2. Create a feature branch
3. Commit changes
4. Push to the branch
5. Create a Pull Request

## License
This project is licensed under the MIT License - see the LICENSE file for details.
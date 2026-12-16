# Car Price Prediction

An end-to-end Machine Learning-based Django web application developed to predict the selling price of used cars based on their specifications. The project combines data preprocessing, feature engineering, regression modelling, and model evaluation with an interactive web interface.

🔗 **[View Live Demo](https://car-price-predictor-w1gb.onrender.com/)**

## Features

- **Car Price Prediction:** Estimates used car selling prices based on vehicle specifications.
- **13 Input Features:** Uses vehicle details including brand, year, kilometers driven, fuel type, transmission, mileage, engine capacity, power, torque, and seating capacity.
- **Interactive Web Interface:** Allows users to enter vehicle details and generate instant predictions.
- **Data Preprocessing:** Includes feature cleaning, categorical encoding, and feature scaling.
- **Model Comparison:** Evaluates Linear Regression and Random Forest Regressor.
- **Model Evaluation:** Uses MAE, MSE, RMSE, and R² Score to compare model performance.

## Tech Stack

- **Programming Language:** Python 3.13
- **Backend Framework:** Django 6.0
- **Machine Learning:** Scikit-learn 1.8.0, Joblib
- **Data Manipulation:** Pandas, NumPy
- **Preprocessing:** StandardScaler, OneHotEncoder
- **Model Evaluation:** MAE, MSE, RMSE, R² Score
- **Frontend:** HTML, CSS, Bootstrap
- **Deployment:** Render, Gunicorn, WhiteNoise

## Application Input Features

The application uses 13 vehicle attributes to predict the selling price.

| Category | Input Features |
|---|---|
| Vehicle Information | Brand, Manufacturing Year |
| Usage Information | Kilometers Driven, Owner |
| Fuel & Transmission | Fuel Type, Seller Type, Transmission |
| Engine Specifications | Mileage, Engine (CC), Max Power (BHP) |
| Performance | Torque (Nm), Torque at RPM |
| Seating | Seats |

**Target Variable:** Selling Price

## Machine Learning Workflow

1. **Data Loading:** Loaded and inspected the car price dataset using Pandas.
2. **Data Cleaning:** Cleaned feature values and prepared categorical data.
3. **Preprocessing:** Applied StandardScaler and OneHotEncoder for feature transformation.
4. **Model Training:** Implemented Linear Regression and Random Forest Regressor.
5. **Model Evaluation:** Compared both models using MAE, MSE, RMSE, and R² Score.
6. **Model Selection:** Selected Random Forest Regressor and saved the trained model and preprocessing components for Django integration.

## Model Evaluation & Comparison

The following results were obtained during model evaluation:

| Evaluation Metric | Linear Regression | Random Forest |
|---|---:|---:|
| MAE | 172020.99 | 67608.07 |
| MSE | 1.094906 × 10¹¹ | 2.240385 × 10¹⁰ |
| RMSE | 330893.61 | 149679.16 |
| R² Score | 84.82% | **96.89%** |

## Why Random Forest Regressor Was Selected

**Selected Model: Random Forest Regressor**

Random Forest Regressor performed better across all evaluated metrics compared to Linear Regression.

- **Higher R² Score:** 96.89% compared to 84.82%.
- **Lower MAE:** 67,608.07 compared to 172,020.99.
- **Lower MSE:** 2.24 × 10¹⁰ compared to 1.09 × 10¹¹.
- **Lower RMSE:** 149,679.16 compared to 330,893.61.

These results indicate better predictive performance with considerably lower errors in this experiment.

## Application Workflow

1. Users enter the 13 vehicle specifications through the Django web interface.
2. The predictor application processes and encodes the input using the saved preprocessing components.
3. Processed features are passed to the trained Random Forest model.
4. The application displays the estimated selling price.

## Installation & Local Setup

### Prerequisites

- Python 3.13+
- Git

### 1. Clone the Repository

```bash
git clone https://github.com/dhimanad2004/Car-Price-Predictor.git
cd Car-Price-Predictor
```

### 2. Create and Activate Virtual Environment

**Windows:**

```bash
python -m venv car_pred
car_pred\Scripts\activate
```

**macOS / Linux:**

```bash
python3 -m venv car_pred
source car_pred/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Apply Database Migrations

```bash
python manage.py migrate
```

### 5. Start the Development Server

```bash
python manage.py runserver
```

Open your browser and visit:

```text
http://127.0.0.1:8000/
```

## About

Car Price Prediction demonstrates the practical application of Machine Learning in estimating used vehicle prices. It combines data preprocessing, feature engineering, regression modelling, model evaluation, and Django-based web application development.

## Live Demo

🔗 **[Car Price Prediction – Live Application](https://car-price-predictor-w1gb.onrender.com/)**

## Author

**Ankush Dhiman**

MCA | Aspiring Data Analyst & Machine Learning Enthusiast

LinkedIn: [Ankush Dhiman](https://www.linkedin.com/in/ankush-dhiman-1a162a390/)

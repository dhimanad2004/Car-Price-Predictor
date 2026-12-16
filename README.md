Car Price Prediction

A Machine Learning-based Django web application developed to predict the selling price of used cars based on their specifications. The project involves data preprocessing, feature engineering, regression model development, and comparative evaluation to integrate the best-performing prediction model into an interactive web interface.


LIVE LINK:- https://car-price-predictor-w1gb.onrender.com/

Features

• Car Price Prediction: Estimates the selling price of used cars based on vehicle specifications.
• 13 Input Features: Uses brand, manufacturing year, kilometers driven, fuel type, seller type, transmission, owner, mileage, engine capacity, maximum power, torque, torque RPM, and seating capacity.
• Interactive Web Interface: Allows users to enter vehicle details through a clean Django form (home.html) and generate instant price predictions.
• Data Preprocessing: Includes feature cleaning, scaling, and categorical encoding.
• Model Comparison: Evaluates Linear Regression and Random Forest Regressor.
• Model Evaluation: Uses MAE, MSE, RMSE, and R² Score to compare model performance.

Tech Stack

• Backend Framework: Python 3.13, Django 6.0
• Machine Learning: Scikit-learn 1.8.0, Joblib
• Data Manipulation: Pandas, NumPy
• Model Evaluation: MAE, MSE, RMSE, R² Score
• Frontend: HTML, CSS, Bootstrap
• Deployment: Railway, Gunicorn, WhiteNoise

Project Structure

Show Code
Download diagram SVG

Application Input Features

The application uses the following 13 vehicle attributes to predict the selling price:

Category	Input Features
Vehicle Information
	Brand, Manufacturing Year
Usage Information
	Kilometers Driven, Owner
Fuel & Transmission
	Fuel Type, Seller Type, Transmission
Engine Specifications
	Mileage, Engine (CC), Max Power (BHP)
Performance
	Torque (Nm), Torque at RPM
Seating
	Seats

Target Variable: Selling Price

Machine Learning Workflow

1. Data Loading: Loaded and inspected the car price dataset using Pandas.
2. Data Cleaning: Cleaned feature strings and prepared categorical data.
3. Preprocessing: Applied feature scaling (StandardScaler) and categorical encoding (OneHotEncoder).
4. Model Training: Implemented Linear Regression and Random Forest Regressor.
5. Model Evaluation: Compared both models using MAE, MSE, RMSE, and R² Score.
6. Model Selection & Serialization: Selected Random Forest Regressor and exported the trained model and preprocessors inside car_price_model/ for Django inference in predictor/views.py.

Model Evaluation & Comparison

The following results were obtained during model evaluation:

Evaluation Metric	Linear Regression	Random Forest Regressor
MAE
	172020.99	67608.07
MSE
	1.094906e+11	2.240385e+10
RMSE
	330893.61	149679.16
R² Score
	0.8482	0.9689


Why Random Forest Regressor Was Selected

Random Forest Regressor was selected as the final model because it performed better across all evaluated metrics.
• Higher R² Score: 96.89% compared to 84.82% for Linear Regression.
• Lower MAE: 67608.07 compared to 172020.99.
• Lower MSE: 2.24 × 10¹⁰ compared to 1.09 × 10¹¹.
• Lower RMSE: 149679.16 compared to 330893.61.
These results indicate that Random Forest Regressor provides better predictions with considerably lower errors than Linear Regression in this experiment.
Selected Model: Random Forest Regressor

Application Workflow

1. Users enter the 13 vehicle specifications on home.html.
2. The predictor app processes and encodes the input data using the saved preprocessing pipeline in car_price_model/.
3. The processed features are passed to the trained Random Forest model.
4. The application displays the estimated selling price on the results page.

Installation & Local Setup


Prerequisites

• Python 3.13+
• Git

1. Clone the Repository

bash
git clone https://github.com/dhimanad2004/Car-Price-Predictor.git
cd Car-Price-Predictor
Use code with caution.

2. Create and Activate Virtual Environment

Windows:
bash
python -m venv car_pred
car_pred\Scripts\activate
Use code with caution.
macOS / Linux:
bash
python3 -m venv car_pred
source car_pred/bin/activate
Use code with caution.

3. Install Dependencies

bash
pip install -r requirements.txt
Use code with caution.

4. Apply Database Migrations

bash
python manage.py migrate
Use code with caution.

5. Run the Development Server

bash
python manage.py runserver
Use code with caution.
Open your browser and visit http://127.0.0.1:8000/ to use the application.

About

Car Price Prediction demonstrates the practical application of Machine Learning in estimating used vehicle prices. It combines data preprocessing, feature engineering, regression modelling, and model evaluation with a live Django prediction interface.

LIVE LINK:- https://car-price-predictor-w1gb.onrender.com/

Author

Ankush Dhiman
MCA | Aspiring Data Analyst & Machine Learning Enthusiast
LinkedIn: https://www.linkedin.com/in/ankush-dhiman-1a162a390/

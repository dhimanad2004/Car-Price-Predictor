from django.shortcuts import render
from django.conf import settings
import pandas as pd
import joblib
import os

#loading the ml file using os becuase the ml file is stored at some other location in the same folder

MODEL_PATH = os.path.join(settings.BASE_DIR, "car_price_model")

model = joblib.load(os.path.join(MODEL_PATH, "car_price_model.joblib"))
encoder = joblib.load(os.path.join(MODEL_PATH, "encoder.joblib"))
scaler = joblib.load(os.path.join(MODEL_PATH, "standard_scaler.joblib"))

#this funciton is the main backend for the home.html file where the prediction will be showen

def home(request):

    prediction = None
#this line check if the user press submit button after filling the data
#because it changes the meathod to post insted of get
    if request.method == "POST":

    #gettig the inputs from the user from the html page

        brand = request.POST.get("brand")

        year = int(request.POST.get("year"))
        km_driven = int(request.POST.get("km_driven"))

        fuel = request.POST.get("fuel")
        seller_type = request.POST.get("seller_type")
        transmission = request.POST.get("transmission")

        owner = request.POST.get("owner")

        owner_mapping = {
            "First Owner": 1,
            "Second Owner": 2,
            "Third Owner": 3,
            "Fourth & Above Owner": 4,
            "Test Drive Car": 0
        }
#this is to make the order of the owner same as the encoded order in the main dataframe in the ml model
        owner = owner_mapping[owner]
#till this the get data will be save in the encoded form 


        mileage = float(request.POST.get("mileage"))
        engine = float(request.POST.get("engine"))
        max_power = float(request.POST.get("max_power"))

        torque_nm = float(request.POST.get("torque_nm"))
        torque_rpm = float(request.POST.get("torque_rpm"))

        seats = int(request.POST.get("seats"))

        #creating the data frame for the one hot encoded data

        cat_data = pd.DataFrame(
            [[brand, fuel, seller_type, transmission]],
            columns=["brand", "fuel", "seller_type", "transmission"]
        )

        encoded = encoder.transform(cat_data)

        encoded_df = pd.DataFrame(
            encoded,
            columns=encoder.get_feature_names_out(
                ["brand", "fuel", "seller_type", "transmission"]
            )
        )

        #creating data frame to store the numerical value taken by the user

        num_df = pd.DataFrame({
            "year": [year],
            "km_driven": [km_driven],
            "owner": [owner],
            "mileage": [mileage],
            "engine": [engine],
            "max_power": [max_power],
            "seats": [seats],
            "torque(Nm)": [torque_nm],
            "torque_at_rpm": [torque_rpm]
        })

        # Merge Numerical + Encoded

        final_input = pd.concat([num_df, encoded_df], axis=1)

        #arranging the column in the order table  has them 

        final_input = final_input.reindex(
            columns=scaler.feature_names_in_
        )

        #scaling the value get buy the user soo that the model can read them 
         

        scaled_input = scaler.transform(final_input)

         
        #prediction the value using the joblib varible
        
        prediction = model.predict(scaled_input)
        pred = model.predict(scaled_input)

        print("Raw Prediction:", pred)

        prediction = round(float(pred[0]), 2)

        print("Final Prediction:", prediction)

        
    return render(request,"home.html",{"prediction": prediction})
import sys
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib as plt
import joblib
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
import warnings
warnings.filterwarnings('ignore')
data=pd.read_csv("z_Car.csv")
print("done with the data loading")
data1=pd.read_csv("z_Car.csv")


#to check which env is being used for the program 
print(sys.executable)


cols=data.columns
data["engine"].nunique()
data["engine"].dtype()
#restructuring the data





# Create a new brand column
data["brand"] = data["name"].str.split().str[0]

# Drop the original name column
data.drop(columns=["name"], inplace=True)





#converting milage to int only by removing the kmpl from the string 
#1.removing the " kmpl" and " km/kg"from string 
#2.converting the string datatype to int 
data["mileage"]=data["mileage"].str.replace(" kmpl"," ")
data["mileage"]=data["mileage"].str.replace(" km/kg"," ")
data["mileage"]=data["mileage"].astype(float)
print("done with the conversion")


#converting the engine to int by removing the string cc and converting number to int or float in same way 
#by removing ("  CC")and (" cc") and the empty string at end
data["engine"]=data["engine"].str.replace("cc"," ")
data["engine"]=data["engine"].str.replace("CC"," ")
data["engine"]=data["engine"].str.replace(" ","")
#data["enigne"]=data["engine"].str.replace('CC','')

#converting the empty string to nan 
data["engine"]=data["engine"].replace("",float("nan"))
data["engine"]=data["engine"].astype(float)
print("done with conversion to float")


#converting the max_power to floar and removing the " bhp"from it and stroing to float

print(data["max_power"].nunique())
data["max_power"]=data["max_power"].str.replace(" bhp"," ")
data["max_power"]=data["max_power"].str.replace(".bhp"," ")
data["max_power"]=data["max_power"].replace(" ",float("nan"))


data["max_power"]=data["max_power"].astype(float)
print("data conversion done")


#seprating the torque in two column (torque and rpm)
print(data["torque"].head(20))
#since value are split by the @ in the column 
#so we will use str.split function to split the value right where the @ is present

#data[["torque_value","rpm"]]=data["torque"].str.split("@",expand=True)  #expand =True will save it in data frame insted of python list

print(data["torque"].unique())
dd=data["torque"].value_counts()

#so by the observation we can see that some dont have @ and some have at 
#new approcah
#Replace " at " with "@".
#For values like 480Nm (no @), append @ so the RPM becomes NaN.
#Split the column using @.

##Replace " at " with "@".
data["torque"]=data["torque"].str.replace(" ","") #to remove the spaces in between 
data["torque"]=data["torque"].str.replace("at","@")
data["torque"]=data["torque"].str.replace(" at","@")
data["torque"]=data["torque"].str.replace(" at ","@")

#checking for the unique values
print(data["torque"].unique())



#converting nm to Nm
data["torque"]=data["torque"].str.replace("nm","Nm")

#removing commas
data["torque"]=data["torque"].str.replace(",","")


#handeling 480 nm special case
data["torque"]=data["torque"].str.replace("480Nm","480Nm@")

#again checking for the unique data after cleaning
print(data["torque"].unique())

# making function to drop rows where the torque have kgm notation 
for i in data.index:
    if "kgm" in str(data.loc[i,"torque"]):
        data=data.drop(i) 
print("done")


#lets start splitting data right where the @lies in the data 
#data[["torque_value","rpm"]]=data["torque"].str.split("@",expand=True)  #expand =True will save it in data frame insted of python list
#still error may be due to more than one @

#chekcing 
for value in data["torque"]:
    if pd.notna(value):
        if value.count("@")>1:
            print(value)
            
            
# #removing 48@3000+/-500(NM@rpm) using drop command
# 48@3000+/-500(NM@rpm) from the data 

#finding the index of both of the columns

#chekcing 
print(data[data["torque"]=="48@3000+/-500(NM@rpm)"])  #this will give use the index along with the row 
#found at (6737,1267)

data=data.drop([1267,6737])
print("done")

#trying to split the data
data[["torque_value","rpm"]]=data["torque"].str.split("@",expand=True)  #expand =True will save it in data frame insted of python list


print(data["rpm"].unique())
    

#deleting the torque column
data=data.drop("torque",axis=1) 

#renaming torque_value to torque_value(Nm)
data=data.rename(columns={"torque_value":"torque(Nm)"
                          ,"rpm":"torque_at_rpm"})
print("done")       


#converting all teh data to nan where the nm does not lie


def clean_torque(x):
    if "Nm" in str(x):
        return x
    else:
        return float("nan")
    
data["torque(Nm)"]=data["torque(Nm)"].apply(clean_torque)
print("done")


#removing Nm from the troque(Nm)
data["torque(Nm)"]=data["torque(Nm)"].str.replace("Nm","")
print("done")




#removing rpm form the rpm column 
data["torque_at_rpm"]=data["torque_at_rpm"].str.replace("rpm","")
print("done")


#concverting torque(Nm) to flat from string 
#data["torque(Nm)"]=data["torque(Nm)"].astype(float)
#not coverting soo checking all value by converting them to float if not converting then well print that number 


for value in data["torque(Nm)"]:
    try:                                  #try check if the value is convertable wihtout any error if not then print the value 
        float(value)
    except:
        print(value)
print("done")

#found the culpret (400/2000rpm)
data["torque(Nm)"]=data["torque(Nm)"].replace("400/2000rpm",float("nan"))
#trying to convert the data again

data["torque(Nm)"]=data["torque(Nm)"].astype(float)
#done conversion 


#working on last column to clean it 

#removing the value after (-) in torque_at_valuefor value in data["torque_at_rpm"]:
def rem(x):
    if '-' in str(x):
        x=x.split('-')
        return x[0] 
    elif '~' in str(x):
        x=x.split('~')
        return x[0]#so that it return the first part of the splited string 
    elif x == '':
        return np.nan
    else:
        return x
data["torque_at_rpm"]=data["torque_at_rpm"].apply(rem)  

print(data["torque_at_rpm"].unique())

#dealing with "" string to nan

#data["torque_at_rpm"]=data["torque_at_rpm"].str.replace('',np.nan) #not working 
print("done")

#replacing 
data["torque_at_rpm"]=data["torque_at_rpm"].str.replace("rpm","")
data["torque_at_rpm"]=data["torque_at_rpm"].str.replace("RPM","")
data["torque_at_rpm"]=data["torque_at_rpm"].replace('',float("nan"))









#replacing torque_at_rpm
data["torque_at_rpm"]=data["torque_at_rpm"].replace("4000+/",float("nan"))

#changing the data type of both new columns to float 
data["torque_at_rpm"]=data["torque_at_rpm"].astype(float)
print("done...") 

#lets start with handeling null value in all the columns 
print(data.columns)   
cols = data.columns

print(data.isnull().sum())

#from this list we have 
    # torque_at_rpm
    # torque(Nm)
    # seats
    # max_power
    # engine
    # mileage
    
  


desc=data.describe()
data.shape
data.info
data.isnull().sum()
print(data["mileage"])
#soo all the value iin this dataset are unique 

#starting with mileage
#finding the percentage of null value
null_per=(data["mileage"].isnull().sum()/len(data))*100
print(null_per)
#around 2% value are null 
#keeping column 
#analysing the data using graph for bell curve etc 
sns.histplot(data["mileage"])
sns.distplot(data["mileage"])
#so the data has the bell curve filling it with mean 
data["mileage"]=data["mileage"].fillna(data["mileage"].mean()) #it meand fill the nana places with mean data of overall column 
print("done")
a=sns.distplot(data["mileage"])
#done


#curing engine
#all col have same no of value as null so same percetage each time soo no need to check again and again 
sns.distplot(data["engine"])
#right skewed fill with median 
data["engine"]=data["engine"].fillna(data["mileage"].median())
print("done")

sns.distplot(data["engine"])



#curing null of max_power
#null percent 
null_per=(data["max_power"].isnull().sum()/len(data["max_power"]))*100
print(null_per)

sns.distplot(data["max_power"])
#right skewed value so putting median 
data["max_power"]=data["max_power"].fillna(data["max_power"].median())
print("done")

sns.distplot(data["max_power"])


#curing seats null values
sns.distplot(data["seats"])
#right skewed meadian
data["seats"]=data["seats"].fillna(data["mileage"].median())
print("done")


# curing torque(Nm)  null values 
sns.distplot(data["torque(Nm)"])
data["torque(Nm)"]=data["torque(Nm)"].fillna(data["torque(Nm)"].median())
print("done")

sns.distplot(data["torque(Nm)"])

#working on torque_at_rpm null values
sns.distplot(data["torque_at_rpm"])
#also right skewed median 

#checking the skeweness of all the cols 
#how to eveluate 
# if no between -0.5 and 0.5 then bell curve
# if between 0.5 to 1 then right skewed
# if between -0.5 to -1 then left skewed
# if greater than 1 highly right skewed 
# if  less then -1 then left skewed 


    



data1=pd.read_csv("z_Car.csv")
for i in data1.select_dtypes(np.number):
    print(f"skewness of {i}",data1[i].skew())

#here the value between 0.4 then we have a bell curve 
#using mean to fill the data 
data["torque_at_rpm"]=data["torque_at_rpm"].fillna(data["torque_at_rpm"].mean())
print("done")


print(data.dtypes)

#reseting the index of the data set so that when we do create new dataframe with one hot enoded column 
#no index missmatch occure
data = data.reset_index(drop=True)
print("done with reseting index ready for encoding")






#transforming categorical data to numerical (encoding)

#-----------------------------------brand here------------------------------------------

one_hot_column=['brand','fuel','seller_type','transmission'] 


#label ecoding part 
owner_mapping = {
    "First Owner": 1,
    "Second Owner": 2,
    "Third Owner": 3,
    "Fourth & Above Owner": 4,
    "Fifth": 4,
    "Test Drive Car": 0
}

print(data.isnull().sum())

#label encoding 
data["owner"]=data['owner'].map(owner_mapping)   #it will apply our specific label encoidng to the owner column 

#one  hot encoding ('name','fuel','seller_type','transmission')
#object 
encoder=OneHotEncoder(sparse_output=False,handle_unknown='ignore')
encoded_data=encoder.fit_transform(data[one_hot_column])   #conversion 


print(encoder.shape)

#getting column names 
column_name=encoder.get_feature_names_out(one_hot_column)



#converting encoded data to dataframe along with renaming the column
encoded_data=pd.DataFrame(encoded_data,
                          columns=column_name)
a=encoded_data.head()


# putting this data to the original dataframe 
#Remove the original categorical columns
#which is ('brand','fuel','seller_type','transmission')
data=data.drop(columns=one_hot_column)
#adding encoded column to the original data 
data=pd.concat([data,encoded_data],axis=1) #this will add all the encoded cols to the original dataframe
#done with one hot encoding 

data.columns
#dropping Unnamed: 0 from the data frame of no use
data=data.drop(columns=["Unnamed: 0"])
print("done")


#final dataSet check
print(data.info())
print(data.isnull().sum())
print(data.head())




#scaling -> train test split -> training model -> testing 

#fact -> done scaler before splitting the data as scaler calculate the mean and std deviation soo 
#splitting the data first 

#traget column "selling_price"
X=data.drop("selling_price",axis=1) #so we seprate the target column from the data
y=data["selling_price"]

X_train,X_test,y_train,y_test=train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42)
print("done with data splitting ")



# Applying Standard Scaling

std_scaler = StandardScaler()

# fit_transform():
# 1. Calculates (learns) the mean and standard deviation from X_train.
# 2. Uses those values to scale X_train.

X_train = std_scaler.fit_transform(X_train)

# transform():
# Uses the SAME mean and standard deviation learned from X_train
# to scale X_test. We don't fit on X_test because that would cause
# data leakage and make the evaluation unreliable.

X_test = std_scaler.transform(X_test)



#lets start prediction 

#1 linear regression 
Lin_reg=LinearRegression() #object

Lin_reg.fit(X_train,y_train) #fiting the data to the model 
#fit here makes the realtion between the input data and traget data 


#making prediction 
y_pred=Lin_reg.predict(X_test)
print(y_pred[:10])


#testing linear regression 
mae_lr=mean_absolute_error(y_test,y_pred) #this will compare all the predicted value to the actual value we will found how far they are from the actual value 
mse_lr=mean_squared_error(y_test,y_pred)
rmse_lr=mse_lr**0.5
r2_score_lr=r2_score(y_test,y_pred)

print("mean absolute error:",mae_lr)
print("mean square error:",mse_lr)
print("root mean square error:",rmse_lr)
print("R2 score:",r2_score_lr)
print(data["selling_price"].describe())



#trying random forest 
rf_model=RandomForestRegressor(random_state=42)
rf_model.fit(X_train,y_train)
y_pred_rf=rf_model.predict(X_test)
print(y_pred_rf[:10])
mae_rf=mean_absolute_error(y_test,y_pred_rf)
mse_rf=mean_squared_error(y_test,y_pred_rf)
rmse_rf=mse_rf**0.5
r2_score_rf=r2_score(y_test,y_pred_rf)

print("mean absolute error of random forest:",mae_rf)
print("mean squared error of random forest:",mse_rf)
print("root mean squared error of random forest:",rmse_rf)
print("R2 score of random forest:",r2_score_rf)


#saving the files 
#files ("model file","one hot encoder object ","standard scaler ")

#saving random forest model 
joblib.dump(rf_model,"car_price_model.joblib")
#one hot encoder object 
joblib.dump(encoder,"encoder.joblib")
#standard sclaer 
joblib.dump(std_scaler,"standard_scaler.joblib")

print("done sving all the files")
print("done with model")





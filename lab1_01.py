import numpy as np 
import pandas as pd 
import matplotlib.pyplot as plt 
from sklearn import linear_model
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

df=pd.read_csv("FuelConsumption.csv")
print(df.describe())
cdf=df[["Engine size (L)","Cylinders","CO2 emissions (g/km)"]]
cdf=cdf.rename(columns={"Engine size (L)":"Engine_size_L"})
cdf=cdf.rename(columns={"CO2 emissions (g/km)":"CO2_emissions"})
cdf.hist()
plt.show()
plt.scatter(cdf.Cylinders, cdf.CO2_emissions, color="blue")
plt.xlabel("Cylinders")
plt.ylabel("CO2 Emissions")
plt.show()
X=cdf.Cylinders.to_numpy()
Y=cdf.CO2_emissions.to_numpy()

x_train, x_test, y_train, y_test=train_test_split(X,Y,test_size=0.2,random_state=42)
regressor=linear_model.LinearRegression()
regressor.fit(x_train.reshape(-1,1),y_train)

print("Coefficient: ",regressor.coef_[0])
print("Intercept: ",regressor.intercept_)

plt.scatter(x_train,y_train)
plt.plot(x_train, regressor.coef_*x_train+regressor.intercept_,"-r")
plt.show()
plt.xlabel("Cylinders")
plt.ylabel("CO2 Emissions")

y_pred=regressor.predict(x_test.reshape(-1,1))
print("Mean absolute error %.2f" % mean_absolute_error(y_test,y_pred))
print("Mean squared error: %.2f" % mean_squared_error(y_test,y_pred))
print("Root mean squared error: %.2f" % np.sqrt(mean_squared_error(y_test,y_pred)))
print("R-2 Score: %.2f" % r2_score(y_test,y_pred))
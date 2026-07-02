import numpy as np 
import pandas as pd 
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn import linear_model
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
# %matplotlib inline
df=pd.read_csv("FuelConsumption.csv")
#df.sample(5)
print(df.describe())
cdf =df[['Engine size (L)','Cylinders','Combined (L/100 km)','CO2 emissions (g/km)']]
print(cdf.sample(10))
cdf=cdf.rename(columns={'Engine size (L)':'Engine_size_L'})
cdf=cdf.rename(columns={'Combined (L/100 km)':'Combined_L'})
cdf=cdf.rename(columns={'CO2 emissions (g/km)':'CO2_emissions'})
viz=cdf[['Cylinders','Engine_size_L','Combined_L','CO2_emissions']]
viz.hist()
plt.show()
plt.scatter(cdf.Combined_L,cdf.CO2_emissions,color='blue')
plt.xlabel("Combined Fuel Consumption")
plt.ylabel("CO2 Emissions")
plt.show()
X=cdf.Combined_L.to_numpy()
Y=cdf.CO2_emissions.to_numpy()
x_train,x_test,y_train,y_test = train_test_split(X,Y,test_size=0.2,random_state=42)

regressor=linear_model.LinearRegression()
# x_train is 1D array but sklearn models expects 2D arrays so we covert to 2D using the reshape(no_of_observations ,no_features methods)
regressor.fit(x_train.reshape(-1,1),y_train)

print("Coefficient: ",regressor.coef_[0])
print("Intercept: ",regressor.intercept_)

plt.scatter(x_train,y_train)
plt.plot(x_train, regressor.coef_*x_train+regressor.intercept_,"-r")
plt.xlabel("Combine L")
plt.ylabel("CO2 Emissions")
plt.show()

y_pred=regressor.predict(x_test.reshape(-1,1))
print("Mean absolute error: %.2f" % mean_absolute_error(y_test,y_pred))
print("Mean squared error: %.2f" % mean_squared_error(y_test,y_pred))
print("Root man squared error: %.2f" % np.sqrt(mean_squared_error(y_test,y_pred)))
print("R2-score: %.2f" % r2_score(y_test,y_pred))
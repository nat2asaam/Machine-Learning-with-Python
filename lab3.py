import numpy as np 
import pandas as pd 
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import log_loss
import matplotlib.pyplot as plt 
import warnings
warnings.filterwarnings("ignore")
churn_df=pd.read_excel("Telco_customer_churn.xlsx")
print(churn_df.sample(10))
print(churn_df.describe())
churn_df=churn_df[["Tenure Months","Gender","Monthly Charges","CLTV","Payment Method","Churn Value"]]
print(churn_df.describe())

churn_df["Churn Value"]=churn_df["Churn Value"].astype("int")
churn_df["Gender"]=churn_df["Gender"].map({"Male":1, "Female":0})
churn_df = pd.get_dummies(churn_df, columns=["Payment Method"], drop_first=True)

X=np.asarray(churn_df.drop("Churn Value",axis=1))
print(X[:5])
Y=np.asarray(churn_df["Churn Value"])
print(Y[:5])

X_norm=StandardScaler().fit(X).transform(X)
print(X_norm[:5])

X_train,X_test,Y_train,Y_test=train_test_split(X_norm,Y,test_size=0.2,random_state=42)
LR=LogisticRegression().fit(X_train,Y_train)
Y_hat=LR.predict(X_test)
print(Y_hat[:10])
Y_hat_prob=LR.predict_proba(X_test)
print(Y_hat_prob[:10])

coefficients=pd.Series(LR.coef_[0],index=churn_df.columns[:-1])
coefficients.sort_values().plot(kind="barh")
plt.title("Feature Coefficients in Logistic Regression Churn Model")
plt.xlabel("Coefficient Values")
plt.show()

log_loss_value=log_loss(Y_test,Y_hat_prob)
print(log_loss_value)
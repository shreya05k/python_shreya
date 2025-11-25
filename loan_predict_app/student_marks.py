import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import joblib

df=pd.read_csv("student_version.csv")

x=df[["study_hours","attendance"]]
y=df["expected_marks"]

x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.25,random_state=42)

model=LinearRegression()
model.fit(x_train,y_train)

joblib.dump(model,"marks_model.pkl")
print("model saved as marks_model.pkl!")

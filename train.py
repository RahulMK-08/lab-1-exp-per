

import joblib
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

X,y=load_iris(return_X_y=True)
x_train,x_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)

model=LogisticRegression(max_iter=200,C=0.02)

model.fit(x_train,y_train)


acc=accuracy_score(y_test,model.predict(x_test))


joblib.dump(model,"model.joblib")



with open("metrix.txt","w")as f:
    f.write(f"accuracy={acc:.4f}\n")

print(f"accuracy:{acc:.4f}")
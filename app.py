
import streamlit as st
import pandas as pd
import numpy as np
import os
import pickle
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

BASE_DIR=os.path.dirname(os.path.abspath(__file__))
RAW_DIR=os.path.join(BASE_DIR,"data","raw")
CLEAN_DIR=os.path.join(BASE_DIR,"data","cleaned")
MODEL_DIR=os.path.join(BASE_DIR,"models")

os.makedirs(RAW_DIR,exist_ok=True)
os.makedirs(CLEAN_DIR,exist_ok=True)
os.makedirs(MODEL_DIR,exist_ok=True)

st.set_page_config(page_title="Stacking Classifier",layout="wide")
st.title("Stacking Classifier with Breast Cancer Dataset")

@st.cache_data
def load_data():
    data=load_breast_cancer(as_frame=True)
    return data.frame

df=load_data()
st.dataframe(df)

strategy=st.selectbox("Missing Value Strategy",["Mean","Median"])
imp=SimpleImputer(strategy=strategy.lower())
df[df.columns[:-1]]=imp.fit_transform(df[df.columns[:-1]])

X=df.drop(columns=["target"])
y=df["target"]

scaler=StandardScaler()
X=scaler.fit_transform(X)

test_size=st.sidebar.slider("Test Size",0.1,0.5,0.25)
random_seed=st.sidebar.slider("Random Seed",1,100,42)

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=test_size,random_state=random_seed,stratify=y)

estimators=[
("rf",RandomForestClassifier()),
("knn",KNeighborsClassifier()),
("svc",SVC(probability=True))
]

model=StackingClassifier(
    estimators=estimators,
    final_estimator=LogisticRegression()
)

model.fit(X_train,y_train)
pred=model.predict(X_test)

st.success(f"Accuracy: {accuracy_score(y_test,pred):.4f}")

cm=confusion_matrix(y_test,pred)
fig,ax=plt.subplots()
sns.heatmap(cm,annot=True,fmt="d",ax=ax)
st.pyplot(fig)

report=pd.DataFrame(classification_report(y_test,pred,output_dict=True)).transpose()
st.dataframe(report)

with open(os.path.join(MODEL_DIR,"stacking_classifier.pkl"),"wb") as f:
    pickle.dump(model,f)

import streamlit as st
import pandas as pd
from tensorflow.keras.models import load_model
import pickle

st.title("Passenger survival chance int the Titanic journey")

pclass=st.slider("ENter the passenger classfor the user", 1,3)
sex=st.selectbox("ENter the passenger gender", ['male', 'female'])
sibsp=st.slider('Enter the passenger total number of siblings and spouse',1,8)
parch=st.slider("Enter the passenger total number of Parents and child", 0,6)
fare=st.number_input("Enter the fare of the passenger")
embarked=st.selectbox("Enter the passenger station from where they started the journey", ['Queenstown','Southhampton','Chebourg'])


data=pd.DataFrame([{'Pclass':pclass, 'Sex':sex, 'SibSp': sibsp, 'Parch':parch, 'Fare':fare, 'Embarked':embarked}])



model=load_model('model.h5')

with open('label_encoder.pkl', 'rb') as file:
    label=pickle.load(file)

with open('onehot_encoder.pkl', 'rb') as file:
    onehot=pickle.load(file)

with open('scaler.pkl', 'rb') as file:
    scaler=pickle.load(file)

data['Sex']=label.transform(data['Sex'])

embarked=onehot.transform(data[['Embarked']])
embarked=pd.DataFrame(embarked, columns=onehot.get_feature_names_out())

data=pd.concat([data.drop(columns=['Embarked']), embarked], axis=1)

data[['Pclass','SibSp' ,'Parch', 'Fare']]=scaler.transform(data[['Pclass','SibSp' ,'Parch', 'Fare']])

y=model.predict(data)
y=y[0][0]

def chance(y):
    if y>0.5:
        return 'The passenger will survive the journey'
    else:
        return "The passenger won't survive the journey"
    
if st.button('predict survival chance'):
    st.write("Probability of passenger survival chance", y)
    st.write(chance(y))
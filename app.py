import streamlit as st
import pickle as p
import pandas as pd
from sklearn.preprocessing import LabelEncoder

with open("used_phone.pkl","rb") as f:
    model=p.load(f)

df=pd.read_csv('used_phone.csv')

brand_model_map=df.groupby('brand')['model'].unique().to_dict()
brand_list=list(brand_model_map.keys())

st.title("ML-Based Smartphone Price Prediction")
st.sidebar.header("Enter Your Phone Details.")
selected_brand=st.sidebar.selectbox("Select Brand ",brand_list)
selected_model=st.sidebar.selectbox("Select Model ",brand_model_map[selected_brand])
ram=st.sidebar.selectbox("RAM(GB)",sorted(df['ram_gb'].unique()))
storage=st.sidebar.selectbox("Storage(GB)",sorted(df['storage_gb'].unique()))
condition=st.sidebar.selectbox("Condition",sorted(df['condition'].unique()))
battery=st.sidebar.slider("Battery Health(%)",50,100,80) # min , max , default
age=st.sidebar.slider("Age of Phone",0,5,1)# min , max , default
original_price=st.sidebar.number_input("Original Price (INR)",1000,200000,15000)# min , max , default

le_brand=LabelEncoder()
le_model=LabelEncoder()
le_condition=LabelEncoder()

df['brand']=le_brand.fit_transform(df['brand'])
df['model']=le_model.fit_transform(df['model'])
df['condition']=le_condition.fit_transform(df['condition'])

brand_encoded = le_brand.transform([selected_brand])
model_encoded = le_model.transform([selected_model])
condition_encoded = le_condition.transform([condition])


input_data=pd.DataFrame({
    "brand":[brand_encoded],
    "model":[model_encoded],
    "ram_gb":[ram],
    "storage_gb":[storage],
    "condition":[condition_encoded],
    "battery_health":[battery],
    "age_years":[age],
    "original_price":[original_price],
})

if st.sidebar.button("Predict"):
    predicated_price=model.predict(input_data)[0]
    st.success(f"Estimated Used Phone Price : {int(predicated_price):,}")

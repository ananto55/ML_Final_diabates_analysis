import gradio as gr
import gradio as gr
import pandas as pd
import pickle


with open("diabetes_analysis.pkl", "rb") as f:
    model = pickle.load(f)



def predict_diabetes(pregnancies, glucose, bp, skin, insulin, bmi, dpf, age):

    data = pd.DataFrame([[pregnancies, glucose, bp, skin, insulin, bmi, dpf, age]],
                        columns=[
                            "Pregnancies", "Glucose", "BloodPressure",
                            "SkinThickness", "Insulin", "BMI",
                            "DiabetesPedigreeFunction", "Age"
                        ])

    result = model.predict(data)[0]

    if result == 1:
        return "Diabetic"
    elif result==0:
        return "Not Diabetic"



app = gr.Interface(
    fn=predict_diabetes,
    inputs=[
        gr.Number(label="Pregnancies"),
        gr.Number(label="Glucose"),
        gr.Number(label="Blood Pressure"),
        gr.Number(label="Skin Thickness"),
        gr.Number(label="Insulin"),
        gr.Number(label="BMI"),
        gr.Number(label="Diabetes Pedigree Function"),
        gr.Number(label="Age"),
    ],
    outputs="text",
    title="Diabetes Prediction App"
)

app.launch()
import gradio as gr
import pandas as pd
import numpy as np
import pickle

def apply_feature_engineering(df):
    if isinstance(df, np.ndarray):
        df = pd.DataFrame(
            df,
            columns=[
                'ph', 'Hardness', 'Solids', 'Chloramines', 'Sulfate',
                'Conductivity', 'Organic_carbon',
                'Trihalomethanes', 'Turbidity'
            ]
        )

    df_new = df.copy()

    df_new['is_ph_safe'] = df_new['ph'].between(6.5, 8.5).astype(int)
    df_new['is_turbidity_safe'] = (df_new['Turbidity'] < 5.0).astype(int)
    df_new['is_sulfate_safe'] = (df_new['Sulfate'] < 250).astype(int)
    df_new['solids_per_conductivity'] = df_new['Solids'] / (df_new['Conductivity'] + 0.001)

    bins = [-np.inf, 60, 120, 180, np.inf]
    labels = [1, 2, 3, 4]
    df_new['hardness_category'] = (
        pd.cut(df_new['Hardness'], bins=bins, labels=labels)
        .fillna(3)
        .astype(int)
    )

    df_new['total_organic_load'] = (
        df_new['Organic_carbon'] + df_new['Trihalomethanes']
    )

    return df_new


# load the model
with open( "svc_model.pkl", "rb" ) as file:
  svc_loaded_model = pickle.load(file)

#main logic
def water_classification(ph, Hardness, Solids, Chloramines, Sulfate, Conductivity, Organic_carbon, Trihalomethanes, Turbidity):
  
  input_df = pd.DataFrame([[
    ph, Hardness, Solids, Chloramines, Sulfate, Conductivity, Organic_carbon, Trihalomethanes, Turbidity
  ]],
  columns=[
    'ph', 'Hardness', 'Solids', 'Chloramines', 'Sulfate', 'Conductivity',
    'Organic_carbon', 'Trihalomethanes', 'Turbidity'
  ])

  #prediction
  prediction = svc_loaded_model.predict(input_df)[0]
  result = "Potable" if prediction == 1 else "Not Potable"

  return f"This water is: {result}"

inputs = [
    gr.Slider(minimum=0,maximum=14,value=7,step=0.4,label="ph"),
    gr.Slider(minimum=100,maximum=300,value=200,step=10,label="Hardness"),
    gr.Slider(minimum=2.5,maximum=45000,value=20000,step=500,label="Solids"),
    gr.Slider(minimum=2.5,maximum=12.5,value=8,step=0.3,label="Chloramines"),
    gr.Slider(minimum=200,maximum=450,value=350,step=10,label="Sulfate"),
    gr.Slider(minimum=200,maximum=650,value=400,step=20,label="Conductivity"),
    gr.Slider(minimum=5,maximum=25,value=15,step=3,label="Organic_carbon"),
    gr.Slider(minimum=25,maximum=105,value=70,step=5,label="Trihalomethanes"),
    gr.Slider(minimum=2,maximum=10,value=4,step=0.2,label="Turbidity")
]

# interface 
app = gr.Interface(
  fn = water_classification,
  inputs = inputs,
  outputs ='text',
  title="Water Quality Classification"
)

app.launch()
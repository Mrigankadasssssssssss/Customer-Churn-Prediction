import streamlit as st
import pandas as pd
import pickle, json
from pathlib import Path
import plotly.graph_objects as go
import seaborn as sns
import matplotlib.pyplot as plt


BASE = Path(__file__).resolve().parent
model = pickle.load(open(BASE / "model" / "churn_model.pkl", "rb"))
scaler = pickle.load(open(BASE / "model" / "scaler.pkl", "rb"))
encoders = pickle.load(open(BASE / "model" / "label_encoders.pkl", "rb"))
with open(BASE / "model" / "meta.json", "r") as f:
    meta = json.load(f)


st.set_page_config(page_title="Customer Churn Predictor", layout="centered", initial_sidebar_state="expanded")
st.markdown(
    '<style>body { background-color: #0e1117; color: #e6eef8; } .stButton>button{background-color:#1f2937;color:#e6eef8} .stTextInput>div>div>input{background-color:#111827;color:#e6eef8} .stSelectbox>div>div{background-color:#111827;color:#e6eef8}</style>',
    unsafe_allow_html=True
)

st.title("📊 Customer Churn Prediction")


tabs = st.tabs(["EDA", "Predict", "Info"])


with tabs[0]:
    st.header("Exploratory Data Analysis")
    df = pd.read_csv(BASE / "data_sample_for_eda2.csv")  

    
    st.sidebar.header("🔍 Filters for EDA")
    gender_filter = st.sidebar.multiselect("Gender", options=df["gender"].unique(), default=df["gender"].unique())
    internet_filter = st.sidebar.multiselect("Internet Service", options=df["InternetService"].unique(), default=df["InternetService"].unique())
    senior_filter = st.sidebar.multiselect("Senior Citizen", options=df["SeniorCitizen"].unique(), default=df["SeniorCitizen"].unique())

   
    df_filtered = df[
        (df["gender"].isin(gender_filter)) &
        (df["InternetService"].isin(internet_filter)) &
        (df["SeniorCitizen"].isin(senior_filter))
    ]


    col1, col2, col3 = st.columns(3)
    col1.metric("Total Customers", f"{len(df_filtered):,}")
    col2.metric("Churn Rate", f"{df_filtered['Churn'].mean() * 100:.2f}%")
    col3.metric("Avg Monthly Charges", f"${df_filtered['MonthlyCharges'].mean():.2f}")

    st.write("---")

    
    churn_counts = df_filtered['Churn'].value_counts().sort_index()
    labels = ['No', 'Yes']
    values = [int(churn_counts.get(0, 0)), int(churn_counts.get(1, 0))]
    fig1 = go.Figure(data=[go.Pie(labels=labels, values=values, hole=0.3)])
    fig1.update_layout(title_text='Churn Distribution', paper_bgcolor='rgba(0,0,0,0)', font_color='#e6eef8')
    st.plotly_chart(fig1, use_container_width=True, key="churn_pie")

    
    gender_churn = df_filtered.groupby('gender')['Churn'].mean() * 100
    fig_gender = go.Figure([go.Bar(x=gender_churn.index, y=gender_churn.values, marker_color='skyblue')])
    fig_gender.update_layout(title='Churn Rate by Gender', yaxis_title='Churn Rate (%)',
                             paper_bgcolor='rgba(0,0,0,0)', font_color='#e6eef8')
    st.plotly_chart(fig_gender, use_container_width=True, key="gender_churn")

    
    senior_churn = df_filtered.groupby('SeniorCitizen')['Churn'].mean() * 100
    fig_senior = go.Figure([go.Bar(x=['No', 'Yes'], y=senior_churn.values, marker_color='orange')])
    fig_senior.update_layout(title='Churn Rate by Senior Citizen', yaxis_title='Churn Rate (%)',
                             paper_bgcolor='rgba(0,0,0,0)', font_color='#e6eef8')
    st.plotly_chart(fig_senior, use_container_width=True, key="senior_churn")

    
    internet_churn = df_filtered.groupby('InternetService')['Churn'].mean() * 100
    fig_internet = go.Figure([go.Bar(x=internet_churn.index, y=internet_churn.values, marker_color='violet')])
    fig_internet.update_layout(title='Churn Rate by Internet Service', yaxis_title='Churn Rate (%)',
                               paper_bgcolor='rgba(0,0,0,0)', font_color='#e6eef8')
    st.plotly_chart(fig_internet, use_container_width=True, key="internet_churn")

    
    tenure_churn = df_filtered.groupby('tenure')['Churn'].mean().rolling(3).mean()
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=tenure_churn.index, y=tenure_churn.values, mode='lines', name='Churn rate (rolling)'))
    fig2.update_layout(title='Tenure vs Churn Rate (rolling)', xaxis_title='Tenure (months)',
                       yaxis_title='Churn Rate', paper_bgcolor='rgba(0,0,0,0)', font_color='#e6eef8')
    st.plotly_chart(fig2, use_container_width=True, key="tenure_churn")

   
    fig3 = go.Figure()
    fig3.add_trace(go.Box(x=df_filtered['Churn'].map({0: 'Stay', 1: 'Churn'}), y=df_filtered['MonthlyCharges'], name='MonthlyCharges'))
    fig3.update_layout(title='Monthly Charges by Churn/Stay', paper_bgcolor='rgba(0,0,0,0)', font_color='#e6eef8')
    st.plotly_chart(fig3, use_container_width=True, key="monthly_charges_box")

  
    corr = df_filtered.select_dtypes(include='number').corr()
    fig, ax = plt.subplots()
    sns.heatmap(corr, annot=False, cmap='coolwarm', ax=ax)
    st.pyplot(fig)

    st.write('---')
    st.subheader('Top features used in the model')
    st.write(meta.get('features', []))


with tabs[1]:
    st.header("Make a prediction")
    with st.form('predict_form'):
        
        gender = st.selectbox("Gender", options=list(encoders['gender'].classes_))

        senior = st.selectbox("Senior Citizen (0 = No, 1 = Yes)", options=[0, 1], index=0)
        tenure = st.slider("Tenure (months)", 0, 72, 12)
        MonthlyCharges = st.number_input("Monthly Charges", min_value=0.0, max_value=10000.0, value=70.0, step=0.1)
        Contract = st.selectbox("Contract", options=list(encoders['Contract'].classes_))
        InternetService = st.selectbox("Internet Service", options=list(encoders['InternetService'].classes_))
        OnlineSecurity = st.selectbox("Online Security", options=list(encoders['OnlineSecurity'].classes_))
        TechSupport = st.selectbox("Tech Support", options=list(encoders['TechSupport'].classes_))
        PaymentMethod = st.selectbox("Payment Method", options=list(encoders['PaymentMethod'].classes_))
        PaperlessBilling = st.selectbox("Paperless Billing", options=list(encoders['PaperlessBilling'].classes_))
        
        submitted = st.form_submit_button('Predict')

    if submitted:
        
        input_df = pd.DataFrame({
            'Contract': [Contract],
            'gender': [gender],  
            'SeniorCitizen': [senior],
            'tenure': [tenure],
            'MonthlyCharges': [MonthlyCharges],
            'InternetService': [InternetService],
            'OnlineSecurity': [OnlineSecurity],
            'TechSupport': [TechSupport],
            'PaymentMethod': [PaymentMethod],
            'PaperlessBilling': [PaperlessBilling]
        })

        
        for c, le in encoders.items():
            if c in input_df.columns:
                input_df[c] = le.transform(input_df[c].astype(str))

        
        input_df[meta['num_cols']] = scaler.transform(input_df[meta['num_cols']])

       
        X = input_df[meta['features']]
        proba = model.predict_proba(X)[0][1]
        pred = int(proba > 0.5)

        
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=float(proba * 100),
            domain={'x': [0, 1], 'y': [0, 1]},
            title={'text': "Churn Probability (%)"},
            gauge={
                'axis': {'range': [0, 100]},
                'bar': {'color': "darkred" if proba > 0.5 else "darkgreen"},
                'steps': [
                    {'range': [0, 30], 'color': "lightgreen"},
                    {'range': [30, 60], 'color': "yellow"},
                    {'range': [60, 100], 'color': "red"}]
            }
        ))
        fig_gauge.update_layout(paper_bgcolor='rgba(0,0,0,0)', font_color='#e6eef8')
        st.plotly_chart(fig_gauge, use_container_width=True, key="gauge_chart")

        if pred == 1:
            st.error(f'⚠️ Predicted: Customer likely to churn (probability: {proba:.2f})')
        else:
            st.success(f'✅ Predicted: Customer likely to stay (probability: {proba:.2f})')

        st.write('---')
        st.subheader('Model info & interpretation')
        try:
            importances = model.feature_importances_
            feat_names = meta['features']
            imp_df = pd.DataFrame({'feature': feat_names, 'importance': importances}).sort_values('importance', ascending=False)
            st.table(imp_df.reset_index(drop=True))
        except Exception:
            st.write('Feature importances not available.')



with tabs[2]:
    st.header('About this app')
    st.write('This web app uses a Random Forest classifier trained on selected features from the Telco Customer Churn dataset. '
             'For production-grade results, retrain the model on the full dataset and perform hyperparameter tuning.')
    st.write('Features used:')
    st.write(meta.get('features', []))
    st.write('Notes: TotalCharges were cleaned and missing values filled. Categorical features are label-encoded.')

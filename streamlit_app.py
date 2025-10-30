
import streamlit as st
import joblib
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, classification_report

st.set_page_config(page_title='Intent Classifier', layout='wide')
st.title('🤖 Intent Classifier — TF-IDF + Logistic Regression (Baseline)')

@st.cache_resource
def load_artifacts():
    model = joblib.load('tfidf_model.joblib')
    vectorizer = joblib.load('tfidf_vectorizer.joblib')
    return model, vectorizer

model, vectorizer = load_artifacts()
st.sidebar.success('✅ Model loaded successfully!')

st.subheader('🗣️ Predict Intent for a Single Message')
msg = st.text_input('Enter a customer message:')
if st.button('Predict'):
    if msg.strip():
        x = vectorizer.transform([msg])
        pred = model.predict(x)[0]
        st.success(f'**Predicted intent:** {pred}')
        if hasattr(model, 'predict_proba'):
            probs = model.predict_proba(x)[0]
            top = sorted(zip(model.classes_, probs), key=lambda x: x[1], reverse=True)[:10]
            st.table(pd.DataFrame({'Intent':[p[0] for p in top],'Probability (%)':[round(p[1]*100,2) for p in top]}))
    else:
        st.warning('Please enter a message first!')

st.subheader('📊 Evaluate Model on a CSV (optional)')
uploaded_csv = st.file_uploader('Upload a CSV with columns: customer_chat, intent', type=['csv'])
if uploaded_csv is not None:
    df = pd.read_csv(uploaded_csv)
    if 'customer_chat' in df.columns and 'intent' in df.columns:
        X = vectorizer.transform(df['customer_chat'].astype(str))
        preds = model.predict(X)
        acc = accuracy_score(df['intent'], preds)
        st.write(f'✅ Accuracy: {acc*100:.2f}%')
        report = classification_report(df['intent'], preds, zero_division=0, output_dict=True)
        st.dataframe(pd.DataFrame(report).transpose())
    else:
        st.error('❌ CSV must have columns: customer_chat, intent')

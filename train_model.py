import pandas as pd
import pickle, json
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from pathlib import Path


BASE = Path(__file__).resolve().parent
MODEL_DIR = BASE / "model"
MODEL_DIR.mkdir(exist_ok=True)


df = pd.read_csv('WA_Fn-UseC_-Telco-Customer-Churn.csv')


df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df['TotalCharges'] = df['TotalCharges'].fillna(df['MonthlyCharges'] * df['tenure'])

features = [
    "Contract",               
    "gender",                 
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "InternetService",
    "OnlineSecurity",
    "TechSupport",
    "PaymentMethod",
    "PaperlessBilling"
]

target = 'Churn'


df = df[features + [target]].copy()
df[target] = df[target].map({'Yes': 1, 'No': 0})


cat_cols = [c for c in features if df[c].dtype == 'object']
num_cols = [c for c in features if c not in cat_cols]

encoders = {}
for c in cat_cols:
    le = LabelEncoder()
    df[c] = le.fit_transform(df[c].astype(str))
    encoders[c] = le


scaler = StandardScaler()
df[num_cols] = scaler.fit_transform(df[num_cols])


X = df[features]
y = df[target]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

print('Model accuracy (approx):', model.score(X_test, y_test))

pickle.dump(model, open(MODEL_DIR / 'churn_model.pkl', 'wb'))
pickle.dump(scaler, open(MODEL_DIR / 'scaler.pkl', 'wb'))
pickle.dump(encoders, open(MODEL_DIR / 'label_encoders.pkl', 'wb'))

with open(MODEL_DIR / 'meta.json', 'w') as f:
    json.dump({'features': features, 'num_cols': num_cols, 'cat_cols': cat_cols}, f)


df_eda = pd.read_csv('WA_Fn-UseC_-Telco-Customer-Churn.csv')
df_eda['TotalCharges'] = pd.to_numeric(df_eda['TotalCharges'], errors='coerce')
df_eda['TotalCharges'] = df_eda['TotalCharges'].fillna(df_eda['MonthlyCharges'] * df_eda['tenure'])
df_eda = df_eda[features + [target]].copy()
df_eda[target] = df_eda[target].map({'Yes': 1, 'No': 0})
df_eda.to_csv(BASE / "data_sample_for_eda2.csv", index=False)
print("data_sample_for_eda1.csv saved with 'Contract' and 'gender' columns.")

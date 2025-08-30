import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer
import io

def load_and_preprocess(filepath_or_buffer):
    if isinstance(filepath_or_buffer, str):
        df = pd.read_csv(filepath_or_buffer)
    else:
        # It's a file-like object (uploaded in Streamlit)
        df = pd.read_csv(io.StringIO(filepath_or_buffer.getvalue().decode("utf-8")))

    # Continue as before
    if 'id' in df.columns:
        df = df.drop('id', axis=1)

    imputer = SimpleImputer(strategy='most_frequent')
    df_imputed = pd.DataFrame(imputer.fit_transform(df), columns=df.columns)

    label_encoders = {}
    for col in df_imputed.select_dtypes(include='object'):
        le = LabelEncoder()
        df_imputed[col] = le.fit_transform(df_imputed[col])
        label_encoders[col] = le

    target_col = 'Class/ASD'
    X = df_imputed.drop(columns=[target_col])
    y = df_imputed[target_col]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return X_scaled, y, label_encoders, scaler

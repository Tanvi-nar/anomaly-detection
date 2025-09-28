# train_and_export.py
import os
import pickle
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import IsolationForest
from sklearn.decomposition import PCA
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

# -----------------------------
# CONFIG
# -----------------------------
MODELS_DIR = "models"
USE_PCA = True          # set False if you don't want PCA in the pipeline
PCA_VARIANCE = 0.95     # keep 95% variance (or set explicit n_components)

os.makedirs(MODELS_DIR, exist_ok=True)

# -----------------------------
# (A) Load your dataset here
# -----------------------------
# If you already have a CSV dataset, load it here:
df = pd.read_csv("C:/Users/Dell/Desktop/nsl_kdd_like_subset_train.csv")
  # put file in project root or use full path

# For demo, we synthesize realistic-ish data similar to your app:
def create_sample_network_data(num_samples=2000, anomaly_ratio=0.15, seed=42):
    rng = np.random.default_rng(seed)
    data = {
        'duration': np.abs(rng.exponential(5, num_samples)),
        'protocol_type': rng.choice(['tcp', 'udp', 'icmp'], num_samples, p=[0.7, 0.2, 0.1]),
        'service': rng.choice(['http', 'ftp', 'smtp', 'ssh', 'dns'], num_samples, p=[0.6, 0.1, 0.1, 0.1, 0.1]),
        'flag': rng.choice(['SF', 'S0', 'REJ', 'RSTO'], num_samples, p=[0.8, 0.1, 0.05, 0.05]),
        'src_bytes': np.abs(rng.lognormal(5, 2, num_samples)),
        'dst_bytes': np.abs(rng.lognormal(6, 2, num_samples)),
        'logged_in': rng.choice([0, 1], num_samples, p=[0.3, 0.7]),
        'count': rng.poisson(3, num_samples),
        'srv_count': rng.poisson(2, num_samples),
        'serror_rate': rng.beta(1, 20, num_samples),
        'rerror_rate': rng.beta(1, 20, num_samples),
        'same_srv_rate': rng.beta(8, 2, num_samples),
        'diff_srv_rate': rng.beta(2, 8, num_samples),
    }
    df = pd.DataFrame(data)
    # Create labels only for reference; IF is unsupervised
    n_anom = int(num_samples * anomaly_ratio)
    anom_idx = rng.choice(num_samples, size=n_anom, replace=False)
    df['label'] = 'normal'
    df.loc[anom_idx, 'label'] = 'anomaly'
    return df

df = create_sample_network_data()

# -----------------------------
# (B) Encode categoricals
# -----------------------------
categorical_cols = ['protocol_type', 'service', 'flag']
label_encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le

# -----------------------------
# (C) Build feature matrix (drop label if present)
# -----------------------------
if 'label' in df.columns:
    X = df.drop(columns=['label'])
else:
    X = df.copy()

feature_names = X.columns.tolist()

# -----------------------------
# (D) Scale (and optional PCA)
# -----------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

pca = None
X_for_models = X_scaled
if USE_PCA:
    pca = PCA(n_components=PCA_VARIANCE, svd_solver='full')
    X_for_models = pca.fit_transform(X_scaled)

# -----------------------------
# (E) Train models
# -----------------------------
iso_forest = IsolationForest(
    n_estimators=100,
    contamination=0.15,
    random_state=42,
    verbose=0
)
iso_forest.fit(X_for_models)

autoencoder = Sequential([
    Dense(32, activation='relu', input_shape=(X_for_models.shape[1],)),
    Dense(16, activation='relu'),
    Dense(32, activation='relu'),
    Dense(X_for_models.shape[1], activation='linear')
])
autoencoder.compile(optimizer='adam', loss='mse')
autoencoder.fit(X_for_models, X_for_models, epochs=20, batch_size=32,
                verbose=1, validation_split=0.1)

# -----------------------------
# (F) Save artifacts
# -----------------------------
joblib.dump(iso_forest, os.path.join(MODELS_DIR, 'best_isolation_forest.pkl'))
autoencoder.save(os.path.join(MODELS_DIR, 'autoencoder.h5'))
joblib.dump(scaler, os.path.join(MODELS_DIR, 'scaler.pkl'))
joblib.dump(feature_names, os.path.join(MODELS_DIR, 'feature_names.pkl'))

with open(os.path.join(MODELS_DIR, 'label_encoders.pkl'), 'wb') as f:
    pickle.dump(label_encoders, f)

# Save PCA only if used
if pca is not None:
    joblib.dump(pca, os.path.join(MODELS_DIR, 'pca.pkl'))

print("✅ All models and preprocessing objects saved to 'models/'")

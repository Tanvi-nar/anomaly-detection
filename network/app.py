from flask import Flask, render_template, request, redirect, url_for, flash, jsonify, send_file
import pandas as pd
import numpy as np
import joblib
import pickle
import os
from werkzeug.utils import secure_filename
from tensorflow.keras.models import load_model, Sequential
from tensorflow.keras.layers import Dense
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import IsolationForest
import matplotlib.pyplot as plt
import io
import base64
import random

# -------------------------
# Flask Config
# -------------------------
app = Flask(__name__)
app.secret_key = 'network_intrusion_detection_secret_key'
app.config['UPLOAD_FOLDER'] = 'uploads/'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
app.config['TEMPLATES_AUTO_RELOAD'] = True

# Create necessary directories
os.makedirs('uploads', exist_ok=True)
os.makedirs('models', exist_ok=True)

ALLOWED_EXTENSIONS = {'.csv', '.txt'}

# ---- Global artifacts (loaded at startup) ----
iso_forest = None
autoencoder = None
scaler = None
pca = None                 # OPTIONAL: will be loaded if models/pca.pkl exists
label_encoders = None
feature_names = None


# -------------------------
# Helpers
# -------------------------
def allowed_file(filename: str) -> bool:
    _, ext = os.path.splitext(filename.lower())
    return ext in ALLOWED_EXTENSIONS

def create_sample_network_data(num_samples=1000, anomaly_ratio=0.2):
    """Create realistic sample network data for demonstration"""
    np.random.seed(42)
    data = {
        'duration': np.abs(np.random.exponential(5, num_samples)),
        'protocol_type': np.random.choice(['tcp', 'udp', 'icmp'], num_samples, p=[0.7, 0.2, 0.1]),
        'service': np.random.choice(['http', 'ftp', 'smtp', 'ssh', 'dns'], num_samples, p=[0.6, 0.1, 0.1, 0.1, 0.1]),
        'flag': np.random.choice(['SF', 'S0', 'REJ', 'RSTO'], num_samples, p=[0.8, 0.1, 0.05, 0.05]),
        'src_bytes': np.abs(np.random.lognormal(5, 2, num_samples)),
        'dst_bytes': np.abs(np.random.lognormal(6, 2, num_samples)),
        'logged_in': np.random.choice([0, 1], num_samples, p=[0.3, 0.7]),
        'count': np.random.poisson(3, num_samples),
        'srv_count': np.random.poisson(2, num_samples),
        'serror_rate': np.random.beta(1, 20, num_samples),
        'rerror_rate': np.random.beta(1, 20, num_samples),
        'same_srv_rate': np.random.beta(8, 2, num_samples),
        'diff_srv_rate': np.random.beta(2, 8, num_samples),
    }
    df = pd.DataFrame(data)

    # Inject anomalies
    n_anomalies = int(num_samples * anomaly_ratio)
    anomaly_indices = random.sample(range(num_samples), n_anomalies)
    for idx in anomaly_indices:
        df.loc[idx, 'duration'] = np.random.exponential(50)
        df.loc[idx, 'src_bytes'] = np.random.lognormal(10, 3)
        df.loc[idx, 'dst_bytes'] = np.random.lognormal(1, 1)
        df.loc[idx, 'count'] = np.random.poisson(20)
        df.loc[idx, 'serror_rate'] = np.random.beta(8, 2)

    df['label'] = 'normal'
    df.loc[anomaly_indices, 'label'] = 'anomaly'
    return df


# -------------------------
# Train / Load
# -------------------------
def train_models():
    """
    Demo training if pretrained artifacts are missing.
    For production, prefer running a separate training script and only loading here.
    """
    global iso_forest, autoencoder, scaler, label_encoders, feature_names, pca

    print("Creating sample training data...")
    train_df = create_sample_network_data(2000, 0.15)

    print("Preprocessing data...")
    label_encoders = {}
    categorical_cols = ['protocol_type', 'service', 'flag']
    for col in categorical_cols:
        le = LabelEncoder()
        train_df[col] = le.fit_transform(train_df[col])
        label_encoders[col] = le

    X = train_df.drop('label', axis=1)
    feature_names = X.columns.tolist()

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # OPTIONAL: No PCA in demo training (kept simple).
    pca = None
    X_for_models = X_scaled

    print("Training Isolation Forest...")
    iso_forest = IsolationForest(
        n_estimators=100,
        contamination=0.15,
        random_state=42,
        verbose=0
    )
    iso_forest.fit(X_for_models)

    print("Training Autoencoder...")
    autoencoder = Sequential([
        Dense(32, activation='relu', input_shape=(X_for_models.shape[1],)),
        Dense(16, activation='relu'),
        Dense(32, activation='relu'),
        Dense(X_for_models.shape[1], activation='linear')
    ])
    autoencoder.compile(optimizer='adam', loss='mse')
    autoencoder.fit(X_for_models, X_for_models, epochs=20, batch_size=32, verbose=0, validation_split=0.1)

    print("Saving models...")
    joblib.dump(iso_forest, 'models/best_isolation_forest.pkl')
    autoencoder.save('models/autoencoder.h5')
    joblib.dump(scaler, 'models/scaler.pkl')
    joblib.dump(feature_names, 'models/feature_names.pkl')
    with open('models/label_encoders.pkl', 'wb') as f:
        pickle.dump(label_encoders, f)
    # NOTE: no PCA saved in demo training
    print("Models trained and saved successfully!")


def load_models():
    """Load trained models or train them if set is incomplete."""
    global iso_forest, autoencoder, scaler, label_encoders, feature_names, pca

    try:
        required = [
            'models/best_isolation_forest.pkl',
            'models/autoencoder.h5',
            'models/scaler.pkl',
            'models/feature_names.pkl',
            'models/label_encoders.pkl',
        ]
        missing = [p for p in required if not os.path.exists(p)]
        pca_path = 'models/pca.pkl'

        if missing:
            print(f"[load_models] Missing {missing}. Retraining...")
            train_models()
        else:
            print("[load_models] Loading existing models...")
            iso_forest = joblib.load('models/best_isolation_forest.pkl')
            # critical: avoid keras metrics deserialization issues
            autoencoder = load_model('models/autoencoder.h5', compile=False)
            scaler = joblib.load('models/scaler.pkl')
            feature_names = joblib.load('models/feature_names.pkl')
            with open('models/label_encoders.pkl', 'rb') as f:
                label_encoders = pickle.load(f)
            pca = joblib.load(pca_path) if os.path.exists(pca_path) else None

        # Sanity check
        ok = all([
            iso_forest is not None,
            autoencoder is not None,
            scaler is not None,
            label_encoders is not None,
            feature_names is not None
        ])
        if not ok:
            print("[load_models] Sanity check failed. Retraining...")
            import shutil
            shutil.rmtree('models', ignore_errors=True)
            os.makedirs('models', exist_ok=True)
            train_models()
            iso_forest = joblib.load('models/best_isolation_forest.pkl')
            autoencoder = load_model('models/autoencoder.h5', compile=False)
            scaler = joblib.load('models/scaler.pkl')
            feature_names = joblib.load('models/feature_names.pkl')
            with open('models/label_encoders.pkl', 'rb') as f:
                label_encoders = pickle.load(f)
            pca = joblib.load(pca_path) if os.path.exists(pca_path) else None

        print("[load_models] All models ready.")
        return True

    except Exception as e:
        import traceback
        print("[load_models] ERROR:", e)
        traceback.print_exc()
        return False


def models_ready() -> bool:
    """Check if all essential global artifacts are available (PCA is optional)."""
    return all([
        iso_forest is not None,
        autoencoder is not None,
        scaler is not None,
        label_encoders is not None,
        feature_names is not None
    ])


def ensure_models_loaded():
    """Ensure models are loaded before handling a request."""
    if not models_ready():
        print("Models not ready — loading now...")
        ok = load_models()
        if not ok or not models_ready():
            raise RuntimeError("Model artifacts failed to load. Check console logs for details.")


# -------------------------
# Inference preprocessing
# -------------------------
def preprocess_data(df: pd.DataFrame):
    """Preprocess input data using saved encoders/scalers (and optional PCA)."""
    if not models_ready():
        raise RuntimeError("Models/encoders not loaded yet. Try again after startup.")

    processed_df = df.copy()

    # Label encode categoricals (map unseen labels to 0)
    categorical_columns = ['protocol_type', 'service', 'flag']
    for col in categorical_columns:
        if col in processed_df.columns:
            le = label_encoders[col]
            known = set(le.classes_)
            processed_df[col] = processed_df[col].apply(
                lambda x: le.transform([x])[0] if x in known else 0
            )

    # Ensure expected features exist and order matches training
    for feature in feature_names:
        if feature not in processed_df.columns:
            processed_df[feature] = 0
    processed_df = processed_df[feature_names]

    # Scale and optional PCA
    scaled_data = scaler.transform(processed_df)
    if pca is not None:
        scaled_data = pca.transform(scaled_data)

    return processed_df, scaled_data


# -------------------------
# Plotting (centralized)
# -------------------------
def make_results_plot(mse: np.ndarray, threshold: float, iso_anomalies: int, ae_anomalies: int) -> str:
    """Create the side-by-side bar + histogram plot and return it as base64 PNG."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

    # Plot 1: Anomaly counts
    ax1.bar(['Isolation Forest', 'Autoencoder'], [iso_anomalies, ae_anomalies], alpha=0.8)
    ax1.set_title('Anomaly Detection Results')
    ax1.set_ylabel('Number of Anomalies Detected')
    ax1.grid(axis='y', alpha=0.3)

    # Plot 2: Reconstruction error distribution
    ax2.hist(mse, bins=30, alpha=0.7, edgecolor='black')
    ax2.axvline(threshold, color='red', linestyle='--', label=f'Threshold: {threshold:.4f}')
    ax2.set_title('Reconstruction Error Distribution')
    ax2.set_xlabel('Mean Squared Error')
    ax2.set_ylabel('Frequency')
    ax2.legend()
    ax2.grid(alpha=0.3)

    plt.tight_layout()

    img = io.BytesIO()
    plt.savefig(img, format='png', bbox_inches='tight')
    img.seek(0)
    return base64.b64encode(img.getvalue()).decode('utf8')


# -------------------------
# Routes
# -------------------------
@app.route('/')
def index():
    return render_template('index.html')


@app.route('/upload', methods=['GET', 'POST'])
def upload_file():
    ensure_models_loaded()

    if request.method == 'POST':
        if 'file' not in request.files:
            flash('No file selected')
            return redirect(request.url)

        file = request.files['file']

        if file.filename == '':
            flash('No file selected')
            return redirect(request.url)

        if not allowed_file(file.filename):
            flash('Please upload a CSV or TXT file')
            return redirect(request.url)

        # Save and parse
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        try:
            if filename.lower().endswith('.csv'):
                df = pd.read_csv(filepath)
            else:
                # TXT fallback: try CSV reader; if no headers, align to known features best-effort
                df = pd.read_csv(filepath, header=None)
                if len(df.columns) <= len(feature_names):
                    df.columns = feature_names[:len(df.columns)]

            # Preprocess
            original_df, scaled_data = preprocess_data(df)

            # Predictions
            iso_predictions = iso_forest.predict(scaled_data)
            iso_binary = np.where(iso_predictions == -1, 1, 0)

            reconstructions = autoencoder.predict(scaled_data, verbose=0)
            mse = np.mean(np.power(scaled_data - reconstructions, 2), axis=1)
            threshold = np.percentile(mse, 95)
            ae_binary = (mse > threshold).astype(int)

            # Results
            results_df = original_df.copy()
            results_df['Isolation_Forest_Prediction'] = np.where(iso_binary == 1, 'Anomaly', 'Normal')
            results_df['Autoencoder_Prediction'] = np.where(ae_binary == 1, 'Anomaly', 'Normal')
            results_df['Reconstruction_Error'] = mse

            iso_anomalies = int(np.sum(iso_binary))
            ae_anomalies = int(np.sum(ae_binary))
            total_records = int(len(results_df))

            # Save results
            results_path = os.path.join(app.config['UPLOAD_FOLDER'], 'results.csv')
            results_df.to_csv(results_path, index=False)

            # Plot (shared)
            plot_url = make_results_plot(mse, threshold, iso_anomalies, ae_anomalies)

            return render_template(
                'results.html',
                tables=[results_df.head(20).to_html(classes='data', index=False)],
                titles=results_df.columns.values,
                total_records=total_records,
                iso_anomalies=iso_anomalies,
                ae_anomalies=ae_anomalies,
                plot_url=plot_url,
                results_path=results_path
            )

        except Exception as e:
            flash(f'Error processing file: {str(e)}')
            return redirect(request.url)

    return render_template('upload.html')


@app.route('/demo')
def demo():
    """Generate demo data and show results (uses current models)."""
    ensure_models_loaded()

    demo_data = create_sample_network_data(50, 0.3)
    demo_filepath = os.path.join(app.config['UPLOAD_FOLDER'], 'demo_data.csv')
    demo_data.to_csv(demo_filepath, index=False)

    original_df, scaled_data = preprocess_data(demo_data)

    iso_predictions = iso_forest.predict(scaled_data)
    iso_binary = np.where(iso_predictions == -1, 1, 0)

    reconstructions = autoencoder.predict(scaled_data, verbose=0)
    mse = np.mean(np.power(scaled_data - reconstructions, 2), axis=1)
    threshold = np.percentile(mse, 95)
    ae_binary = (mse > threshold).astype(int)

    results_df = original_df.copy()
    results_df['Isolation_Forest_Prediction'] = np.where(iso_binary == 1, 'Anomaly', 'Normal')
    results_df['Autoencoder_Prediction'] = np.where(ae_binary == 1, 'Anomaly', 'Normal')
    results_df['Reconstruction_Error'] = mse

    iso_anomalies = int(np.sum(iso_binary))
    ae_anomalies = int(np.sum(ae_binary))
    total_records = int(len(results_df))

    results_path = os.path.join(app.config['UPLOAD_FOLDER'], 'demo_results.csv')
    results_df.to_csv(results_path, index=False)

    # Use the same plot function with real mse/threshold
    plot_url = make_results_plot(mse, threshold, iso_anomalies, ae_anomalies)

    return render_template(
        'results.html',
        tables=[results_df.head(20).to_html(classes='data', index=False)],
        titles=results_df.columns.values,
        total_records=total_records,
        iso_anomalies=iso_anomalies,
        ae_anomalies=ae_anomalies,
        plot_url=plot_url,
        results_path=results_path
    )


@app.route('/download')
def download_results():
    results_path = os.path.join(app.config['UPLOAD_FOLDER'], 'results.csv')
    if os.path.exists(results_path):
        return send_file(results_path, as_attachment=True)
    else:
        flash('No results file found')
        return redirect(url_for('index'))


@app.route('/api/predict', methods=['POST'])
def api_predict():
    """API endpoint for single prediction (Isolation Forest only for now)."""
    ensure_models_loaded()
    try:
        data = request.get_json()
        if not data:
            return jsonify({'error': 'No data provided'}), 400

        df = pd.DataFrame([data])
        _, scaled_data = preprocess_data(df)

        prediction = iso_forest.predict(scaled_data)
        result = 'Anomaly' if prediction[0] == -1 else 'Normal'

        return jsonify({
            'prediction': result,
            'confidence': 'high',
            'model': 'Isolation Forest'
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/health')
def api_health():
    return jsonify({
        'status': 'healthy',
        'models_loaded': models_ready(),
        'pca_loaded': pca is not None
    })


# -------------------------
# Entry point
# -------------------------
if __name__ == '__main__':
    # Load models before starting the server (synchronous)
    load_models()
    # Tip: Flask debug reloader can initialize twice; disable if it’s an issue.
    app.run(debug=True, host='0.0.0.0', port=5000)

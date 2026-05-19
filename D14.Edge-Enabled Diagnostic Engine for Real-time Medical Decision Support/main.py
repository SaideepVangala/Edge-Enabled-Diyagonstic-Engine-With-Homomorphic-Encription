from imblearn.over_sampling import SMOTE
from flask import Flask, render_template, request, session, redirect, url_for
from sklearn.preprocessing import normalize, StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, recall_score, confusion_matrix, precision_score, f1_score, roc_curve, auc, classification_report
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import PassiveAggressiveClassifier, RidgeClassifier
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib
matplotlib.use('Agg')
from werkzeug.security import generate_password_hash, check_password_hash

import pandas as pd
import numpy as np
import joblib
import os
import tempfile
import pickle
import warnings
import smtplib
import random
import time
from email.mime.text import MIMEText

warnings.filterwarnings('ignore')
from secure_encryption import privacyPreservingTrain, privacyPreservingTest

app = Flask(__name__)
app.secret_key = 'dropboxapp1234'



SMTP_SERVER = "smtp.gmail.com"
SMTP_PORT = 587
EMAIL_ADDRESS = "sakinformatics.web@gmail.com"

EMAIL_PASSWORD = "spcw eoyx jbbk panx"


def send_otp_email(to_email, otp):

    subject = "Login OTP Verification"
    body = f"Your OTP is: {otp}\nValid for 5 minutes."

    msg = MIMEText(body)
    msg['Subject'] = subject
    msg['From'] = EMAIL_ADDRESS
    msg['To'] = to_email

    server = smtplib.SMTP(SMTP_SERVER, SMTP_PORT)
    server.starttls()
    server.login(EMAIL_ADDRESS, EMAIL_PASSWORD)
    server.send_message(msg)
    server.quit()




@app.route('/')
def index():
    return render_template("index.html")


@app.route('/Signup')
def Signup():
    return render_template("Signup.html")


@app.route('/Login')
def Login():
    return render_template("Login.html")




@app.route('/SignupAction', methods=['POST'])
def SignupAction():

    username = request.form['t1']
    password = generate_password_hash(request.form['t2'])
    contact = request.form['t3']
    email = request.form['t4']
    address = request.form['t5']
    age = request.form['age']
    gender = request.form['gender']

    users = []

    if os.path.exists('static/user.db'):
        with open('static/user.db', 'rb') as file:
            users = pickle.load(file)

    for u in users:
        if u.split(",")[0] == username:
            return render_template("Signup.html", error="Username already exists")

    users.append(f"{username},{password},{contact},{email},{address},{age},{gender}")

    with open('static/user.db', 'wb') as file:
        pickle.dump(users, file)

    return render_template("Signup.html", error='Signup successful')




@app.route('/UserLogin', methods=['POST'])
def UserLogin():

    username = request.form['t1']
    password = request.form['t2']

    if os.path.exists('static/user.db'):

        with open('static/user.db', 'rb') as file:
            users = pickle.load(file)

        for u in users:

            try:
                # Try new format first
                parts = u.split(",")
                if len(parts) >= 7:
                    name, pw_hash, contact, email, address, age, gender = parts[:7]
                else:
                    # Fallback for old format (should be cleared but safe to keep)
                    name, pw_hash, contact, email, address = parts[:5]
            except:
                continue

            if name == username and check_password_hash(pw_hash, password):

                # Generate OTP
                otp = str(random.randint(100000, 999999))

                session['otp'] = otp
                session['otp_time'] = time.time()
                session['temp_user'] = username

                send_otp_email(email, otp)

                return render_template("VerifyOTP.html")

    return render_template("Login.html", error='Invalid Login')




@app.route('/VerifyOTP', methods=['POST'])
def VerifyOTP():

    entered_otp = request.form['otp']

    if 'otp' not in session:
        return redirect(url_for('Login'))

    if time.time() - session['otp_time'] > 300:
        session.pop('otp', None)
        return render_template("Login.html", error="OTP expired")

    if entered_otp == session['otp']:

        username = session['temp_user']

        session.pop('otp', None)
        session['user'] = username

        # Load Dataset Properties for display on Home Page
        home_content = ""
        datasets = ['heart', 'hypothyroid']
        for ds in datasets:
            try:
                df = pd.read_csv(f'Dataset/{ds}.csv')
                home_content += f'<div style="margin-bottom:30px; background:white; padding:20px; border-radius:10px; box-shadow:0 2px 5px rgba(0,0,0,0.05);">'
                home_content += f'<h3 style="color:#2C3E50; border-bottom:2px solid #3498DB; padding-bottom:10px;">{ds.capitalize()} Dataset Properties</h3>'
                home_content += f'<p><strong>Rows:</strong> {df.shape[0]} | <strong>Columns:</strong> {df.shape[1]}</p>'
                home_content += f'<h4>Features:</h4><p style="font-size:0.9em; color:#555;">{", ".join(df.columns)}</p>'
                # Description
                desc = df.describe().to_html(classes="table table-bordered table-striped", border=0, justify="center")
                home_content += f'<h4>Statistical Summary:</h4><div style="overflow-x:auto;">{desc}</div>'
                home_content += '</div>'
            except Exception as e:
                home_content += f'<p style="color:red">Error loading {ds}: {e}</p>'

        return render_template("AdminScreen.html", error=f"Welcome {username}", home_content=home_content)

    return render_template("VerifyOTP.html", error="Invalid OTP")


# ---------- Dataset Selection ----------
@app.route('/selectdata')
def selection():
    return render_template('AdminScreen.html', select=True)

# ---------- EDA Route ----------
@app.route('/EDA')
def eda():
    # Ensure directory exists
    results_dir = 'static/results'
    if not os.path.exists(results_dir):
        os.makedirs(results_dir)
    
    datasets = ['heart', 'hypothyroid']
    eda_data = {}

    for ds_name in datasets:
        eda_data[ds_name] = []
        
        # Check if plots already exist for this dataset (Simple caching strategy)
        # We look for the "completed" marker or check for key files. 
        # Let's check for the presence of the heatmap as a proxy for "analysis done" 
        # or simply check if any files for this dataset exist.
        existing_plots = [f for f in os.listdir(results_dir) if f.startswith(ds_name) and f.endswith('.png')]
        
        if existing_plots and len(existing_plots) > 5:
            # Only skip if we have a significant number of plots (heuristic for "complete")
            # If fewer, we probably failed last time, so regenerate.
            eda_data[ds_name] = existing_plots
            continue
        
        # Clear old plots if regenerating
        for f in existing_plots:
            try:
                os.remove(os.path.join(results_dir, f))
            except:
                pass

        # Load data
        file_path = f'Dataset/{ds_name}.csv'
        if not os.path.exists(file_path):
            continue
            
        df = pd.read_csv(file_path)
        
        # Preprocessing for EDA: Encode categorical columns to ensure validation passes
        # We create a copy for plotting to not mess up original data visualization where categorical might be better
        # For correlation and pairplot, we NEED numeric.
        df_encoded = df.copy()
        le = LabelEncoder()
        for col in df_encoded.select_dtypes(include='object').columns:
            df_encoded[col] = le.fit_transform(df_encoded[col])

        # Limit to first 10 numerical features for cleaner plotting if too many
        numeric_cols = df_encoded.select_dtypes(include=[np.number]).columns.tolist()
        cat_cols = df.select_dtypes(exclude=[np.number]).columns.tolist() # Use original for cat analysis if needed
        
        # 1. Correlation Heatmap
        if len(numeric_cols) > 1:
            try:
                plt.figure(figsize=(10, 8))
                corr_matrix = df_encoded[numeric_cols].corr()
                if not corr_matrix.empty and not corr_matrix.isnull().all().all():
                    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".2f")
                    plt.title(f'Correlation Matrix - {ds_name}')
                    plt.tight_layout()
                    plt.savefig(f'{results_dir}/{ds_name}_heatmap.png')
                    eda_data[ds_name].append(f'{ds_name}_heatmap.png')
                plt.close()
            except Exception as e:
                print(f"Error plotting heatmap for {ds_name}: {e}")
                plt.close()
        else:
             print(f"Not enough numeric columns for heatmap in {ds_name}")

        # 2. Pairplot (subset to avoid huge computation)
        subset_cols = numeric_cols[:5]
        if len(subset_cols) > 1:
            try:
                plt.figure()
                sns.pairplot(df_encoded[subset_cols])
                plt.tight_layout()
                plt.savefig(f'{results_dir}/{ds_name}_pairplot.png')
                plt.close()
                eda_data[ds_name].append(f'{ds_name}_pairplot.png')
            except Exception as e:
                print(f"Error plotting pairplot for {ds_name}: {e}")
                plt.close()

        # 3. Distribution of Target (Last column usually)
        if len(df.columns) > 0:
            try:
                target = df.columns[-1]
                plt.figure(figsize=(8, 6))
                sns.histplot(data=df, x=target, kde=True)
                plt.title(f'Target Distribution - {ds_name}')
                plt.tight_layout()
                plt.savefig(f'{results_dir}/{ds_name}_target_dist.png')
                plt.close()
                eda_data[ds_name].append(f'{ds_name}_target_dist.png')
            except Exception as e:
                print(f"Error plotting target dist for {ds_name}: {e}")
                plt.close()

        # 4. Boxplot of first 3 numeric features
        if len(numeric_cols) > 0:
            try:
                plt.figure(figsize=(10, 6))
                sns.boxplot(data=df_encoded[numeric_cols[:3]])
                plt.title(f'Boxplot of Top Features - {ds_name}')
                plt.tight_layout()
                plt.savefig(f'{results_dir}/{ds_name}_boxplot.png')
                plt.close()
                eda_data[ds_name].append(f'{ds_name}_boxplot.png')
            except Exception as e:
                 print(f"Error plotting boxplot for {ds_name}: {e}")
                 plt.close()

            # 5. Violin Plot of first 3 numeric features
            try:
                plt.figure(figsize=(10, 6))
                sns.violinplot(data=df_encoded[numeric_cols[:3]])
                plt.title(f'Violin Plot of Top Features - {ds_name}')
                plt.tight_layout()
                plt.savefig(f'{results_dir}/{ds_name}_violin.png')
                plt.close()
                eda_data[ds_name].append(f'{ds_name}_violin.png')
            except Exception as e:
                print(f"Error plotting violin for {ds_name}: {e}")
                plt.close()

        # 6-10. Individual Feature Histograms/Countplots
        cols_to_plot = numeric_cols[:5] # Plot first 5 features
        for i, col in enumerate(cols_to_plot):
            try:
                plt.figure(figsize=(8, 6))
                sns.histplot(data=df, x=col, kde=True, color='skyblue')
                plt.title(f'Distribution of {col} - {ds_name}')
                plt.tight_layout()
                plt.savefig(f'{results_dir}/{ds_name}_feature_{i}.png')
                plt.close()
                eda_data[ds_name].append(f'{ds_name}_feature_{i}.png')
            except Exception as e:
                print(f"Error plotting feature {col} for {ds_name}: {e}")
                plt.close()

    return render_template('EDA.html', data=eda_data)

# ---------- Data Encryption ----------
@app.route("/Encrypt", methods=["POST"])
def Encrypt():
    dataset_id = request.form.get('id')
    if dataset_id == 'heart':
        src, dst = 'Dataset/heart.csv', 'EncryptedData/enc_heart.csv'
    elif dataset_id == 'hypothyroid':
        src, dst = 'Dataset/hypothyroid.csv', 'EncryptedData/enc_hypothyroid.csv'
    else:
        return render_template("AdminScreen.html", error="Invalid dataset ID provided or missing.")

    privacyPreservingTrain(src, dst)
    plain = pd.read_csv(src)
    encrypted = pd.read_csv(dst, encoding='latin1')

    output = '<h2>Plain Dataset</h2>'
    output += f'<div style="overflow-x:auto;">{plain.head().to_html(classes="table table-striped", index=False)}</div>'
    output += '<br>'
    output += '<h2>Encrypted Dataset</h2>'
    output += f'<div style="overflow-x:auto;">{encrypted.head().to_html(classes="table table-striped", index=False)}</div>'
    output += '<br>'
    return render_template("AdminScreen.html", error=output)

# ---------- Model Training ----------
@app.route("/TrainML")
def TrainML():
    datasets = ['heart', 'hypothyroid']
    
    # Define models
    models = [
        ("Naive Bayes", GaussianNB()),
        ("XGBoost", XGBClassifier(use_label_encoder=False)),
        ("Passive Aggressive", PassiveAggressiveClassifier(max_iter=1000, random_state=0)),
        ("Ridge Classifier", RidgeClassifier())
    ]

    # Clear old plots
    if not os.path.exists('static/plots'):
        os.makedirs('static/plots')
    
    # HTML Output buffer
    full_output = '<div style="width:100%;">'

    for ds_name in datasets:
        file_path = f'Dataset/{ds_name}.csv'
        if not os.path.exists(file_path):
            continue

        full_output += f'<h2 style="color:#2C3E50; border-left: 5px solid #3498DB; padding-left:15px; margin-top:30px;">Analysis for {ds_name.capitalize()} Dataset</h2>'
        
        # Load and preprocess data
        df = pd.read_csv(file_path, encoding='latin1')
        
        # Drop columns with all NaN values
        df.dropna(axis=1, how='all', inplace=True)

        # Handle categorical features and save encoders
        encoders = {}
        for column in df.select_dtypes(include='object').columns:
            le = LabelEncoder()
            df[column] = le.fit_transform(df[column])
            encoders[column] = le
        
        # Save Encoders dictionary
        joblib.dump(encoders, f'Model/{ds_name}_encoders.pkl')

        # Split features and target
        X = df.iloc[:, :-1]
        y = df.iloc[:, -1]

        # Handle imbalanced data with SMOTE
        smote = SMOTE(random_state=42)
        X_resampled, y_resampled = smote.fit_resample(X, y)

        # Split into training and testing sets
        X_train, X_test, y_train, y_test = train_test_split(X_resampled, y_resampled, test_size=0.2, random_state=42)

        # Remove StandardScaler and Normalize as requested
        # X_train = scaler.fit_transform(X_train)
        # X_test = scaler.transform(X_test)

        # Metrics Table
        full_output += '<div style="overflow-x:auto;"><table class="table" style="width:100%; border-collapse: collapse; margin-top: 20px; box-shadow: 0 2px 4px rgba(0,0,0,0.05);">'
        full_output += '<thead style="background-color: #f8f9fa; color: #333;"><tr style="background-color: #3498DB; color: white;"><th>ALGORITHM</th><th>ACCURACY</th><th>PRECISION</th><th>RECALL</th><th>F1-SCORE</th><th>SPECIFICITY</th><th>AUC</th></tr></thead><tbody>'

        ds_plots = ""

        for name, model in models:
            
            # Train
            model.fit(X_train, y_train)
            
            # Predict
            y_pred = model.predict(X_test)
            

            if hasattr(model, "predict_proba"):
                y_score = model.predict_proba(X_test)[:, 1]
            else:
                y_score = model.decision_function(X_test)

            # Metrics Calculation
            acc = accuracy_score(y_test, y_pred) * 100
            prec = precision_score(y_test, y_pred, average='macro', zero_division=0) * 100
            rec = recall_score(y_test, y_pred, average='macro', zero_division=0) * 100
            f1 = f1_score(y_test, y_pred, average='macro', zero_division=0) * 100
            
            cm = confusion_matrix(y_test, y_pred)
            # Specifity (TN / (TN + FP)) - assuming binary classification 0/1, index 0 is negative
            if cm.shape == (2, 2):
                tn, fp, fn, tp = cm.ravel()
                spec = (tn / (tn + fp)) * 100 if (tn + fp) > 0 else 0
            else:
                spec = 0 # Default if multiclass or issue

            fpr, tpr, _ = roc_curve(y_test, y_score)
            roc_auc = auc(fpr, tpr)
            
            # Classification Report
            cr = classification_report(y_test, y_pred, target_names=['Normal', 'Disease'])

            full_output += f'<tr style="border-bottom: 1px solid #eee; height: 50px;"><td><strong>{name}</strong></td><td>{acc:.2f}%</td><td>{prec:.2f}%</td><td>{rec:.2f}%</td><td>{f1:.2f}%</td><td>{spec:.2f}%</td><td>{roc_auc:.2f}</td></tr>'

            # Save Models (Last trained overwrites for Predict use - simplistic but fits requirement)
            safe_name = name.replace(" ", "")
            joblib.dump(model, f'Model/{ds_name}_{safe_name}_weights.pkl') # General save
            
            # Generate Plots
            # CM Plot
            plt.figure(figsize=(5, 4))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Normal', 'Disease'], yticklabels=['Normal', 'Disease'])
            plt.title(f'{name} - Confusion Matrix')
            plt.ylabel('True')
            plt.xlabel('Predicted')
            plt.tight_layout()
            cm_filename = f'{ds_name}_{safe_name}_cm.png'
            plt.savefig(f'static/plots/{cm_filename}')
            plt.close()

            # ROC Plot
            plt.figure(figsize=(5, 4))
            plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'AUC = {roc_auc:.2f}')
            plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
            plt.title(f'{name} - ROC Curve')
            plt.legend(loc="lower right")
            plt.tight_layout()
            roc_filename = f'{ds_name}_{safe_name}_roc.png'
            plt.savefig(f'static/plots/{roc_filename}')
            plt.close()

            # Add to plots grid
            ds_plots += f'<div style="background: white; border: 1px solid #e1e4e8; border-radius: 8px; padding: 15px; width: 48%; min-width: 400px; box-shadow: 0 2px 4px rgba(0,0,0,0.05);">'
            ds_plots += f'<h4 style="border-bottom: 1px solid #eee; padding-bottom: 10px; margin-bottom: 15px; color: #555;">{name}</h4>'
            ds_plots += f'<div style="display:flex; justify-content:space-around; align-items:center;">'
            ds_plots += f'<div><span style="font-size:0.9em; color:#777; display:block; text-align:center; margin-bottom:5px;">Confusion Matrix</span><img src="static/plots/{cm_filename}" style="max-width:100%; height:auto; border:1px solid #eee; border-radius:4px;"></div>'
            ds_plots += f'<div><span style="font-size:0.9em; color:#777; display:block; text-align:center; margin-bottom:5px;">ROC Curve</span><img src="static/plots/{roc_filename}" style="max-width:100%; height:auto; border:1px solid #eee; border-radius:4px;"></div>'
            ds_plots += f'</div>'
            ds_plots += f'<div style="margin-top:10px; font-size:0.85em; text-align:left; background:#f9f9f9; padding:5px;"><pre>{cr}</pre></div>'
            ds_plots += f'</div>'

        full_output += '</tbody></table></div>'
        full_output += '<div style="display:flex; flex-wrap:wrap; gap: 20px; margin-top: 20px; justify-content: space-between;">'
        full_output += ds_plots
        full_output += '</div><br><hr style="border: 0; height: 1px; background: #e1e4e8; margin: 40px 0;"><br>'

    full_output += '</div>'
    
    # Save Feature Columns (ensure heart/hypothyroid feature files exist)
    if os.path.exists('EncryptedData/enc_heart.csv'):
        feature_cols = pd.read_csv('EncryptedData/enc_heart.csv', encoding='latin1').dropna(axis=1).columns[:-1].tolist()
        joblib.dump(feature_cols, 'Model/heart_feature_cols.pkl')
        
    if os.path.exists('EncryptedData/enc_hypothyroid.csv'):
        feature_cols_hypo = pd.read_csv('EncryptedData/enc_hypothyroid.csv', encoding='latin1').dropna(axis=1).columns[:-1].tolist()
        joblib.dump(feature_cols_hypo, 'Model/XGBoostClassifier_features.pkl')

    return render_template("AdminScreen.html", error=full_output)

# ---------- Prediction ----------
@app.route('/selecttest')
def testdata():
    return render_template("AdminScreen.html", Predictselection=True)

@app.route('/Predict', methods=['POST'])
def Predict():
    dataset_id = request.form.get('id')
    testfile = request.files['file']


    testdata = pd.read_csv(testfile, encoding='latin1')
    

    if dataset_id == 'heart':
        model_path = 'Model/heart_NaiveBayes_weights.pkl'
        feature_cols_path = 'Model/heart_feature_cols.pkl'
        encoders_path = 'Model/heart_encoders.pkl'
        labels = ['No Heart Disease', 'Heart Disease']
    elif dataset_id == 'hypothyroid':
        model_path = 'Model/hypothyroid_XGBoost_weights.pkl'
        feature_cols_path = 'Model/hypothyroid_feature_cols.pkl'
        encoders_path = 'Model/hypothyroid_encoders.pkl'
        labels = ['Normal', 'Abnormal']  # Fixed labels based on user's previous request 0/1 -> Normal/Disease
    else:
        return render_template("AdminScreen.html", error="Invalid dataset selected.")

    if not os.path.exists(model_path) or not os.path.exists(feature_cols_path) or not os.path.exists(encoders_path):
        return render_template("AdminScreen.html", error="Model, features, or encoders not found. Please train first.")

    feature_cols = joblib.load(feature_cols_path)
    model = joblib.load(model_path)
    encoders = joblib.load(encoders_path)

    # Align test data columns
    for col in feature_cols:
        if col not in testdata.columns:
            testdata[col] = 0  # add missing columns
    testdata = testdata[feature_cols]  # select only trained features

    for col in testdata.select_dtypes(include='object').columns:
        if col in encoders:
            le = encoders[col]

            try:
                testdata[col] = le.transform(testdata[col])
            except ValueError as e:
                 return render_template("AdminScreen.html", error=f"Error in prediction: Unseen label in column {col}. {str(e)}")

    # Normalize removed as requested
    # test = normalize(testdata)
    test = testdata

    preds = model.predict(test)
    
    
    results_df = testdata.copy()
    results_df['Prediction'] = [labels[int(p)] for p in preds]
    
    # Convert to list of dicts
    prediction_results = results_df.to_dict(orient='records')
    prediction_columns = results_df.columns.tolist()

    return render_template("AdminScreen.html", prediction_results=prediction_results, prediction_columns=prediction_columns)

if __name__ == '__main__':
    app.run(host='127.0.0.1', port=8080, debug=True)

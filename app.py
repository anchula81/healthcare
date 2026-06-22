from flask import Flask, render_template, request, redirect, url_for, session, flash
from werkzeug.security import generate_password_hash, check_password_hash
import sqlite3
import os
import pandas as pd
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================================
# APP CONFIG
# ==========================================================

app = Flask(__name__)
app.secret_key = "1234edvbnyg56y"
app.config["SESSION_PERMANENT"] = True
ANALYSIS_FOLDER = "static/graphs"
os.makedirs(ANALYSIS_FOLDER, exist_ok=True)

# ==========================================================
# DATABASE
# ==========================================================

DB_NAME = "app.db"

def get_db_connection():
    conn = sqlite3.connect(DB_NAME)
    conn.row_factory = sqlite3.Row
    return conn

# ==========================================================
# CREATE USERS TABLE
# ==========================================================

with get_db_connection() as conn:
    conn.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            email TEXT UNIQUE NOT NULL,
            phone TEXT,
            password TEXT NOT NULL
        )
    """)

# ==========================================================
# LOAD MODEL & LABEL ENCODERS
# ==========================================================

try:
    model = joblib.load("healthcare_randomforest_model.pkl")
    label_encoders = joblib.load("label_encoders.pkl")
except FileNotFoundError:
    print("\n⚠️  WARNING: Model files not found!")
    print("Please run train.py first to generate the model.")
    model = None
    label_encoders = None

# ==========================================================
# ROUTES
# ==========================================================

@app.route("/")
def index():
    return render_template("index.html")


# ==========================================================
# LOGIN
# ==========================================================

@app.route("/login", methods=["GET", "POST"])
def login():

    if request.method == "POST":

        email = request.form.get("email")
        password = request.form.get("password")

        conn = get_db_connection()

        user = conn.execute(
            "SELECT * FROM users WHERE email=?",
            (email,)
        ).fetchone()

        conn.close()

        if user and check_password_hash(user["password"], password):

            session["user_id"] = user["id"]
            session["user_name"] = user["name"]

            flash("Login Successful!", "success")

            return redirect(url_for("prediction"))

        else:
            flash("Invalid Email or Password", "danger")

    return render_template("login.html")


# ==========================================================
# REGISTER
# ==========================================================

@app.route("/register", methods=["GET", "POST"])
def register():

    if request.method == "POST":

        name = request.form["name"]
        email = request.form["email"]
        phone = request.form["phone"]

        password = generate_password_hash(
            request.form["password"]
        )

        conn = get_db_connection()

        try:

            conn.execute(
                """
                INSERT INTO users(name,email,phone,password)
                VALUES (?,?,?,?)
                """,
                (name, email, phone, password)
            )

            conn.commit()

            flash(
                "Registration Successful! Please Login.",
                "success"
            )

            return redirect(url_for("login"))

        except sqlite3.IntegrityError:

            flash("Email Already Exists!", "danger")

        finally:
            conn.close()

    return render_template("register.html")


# ==========================================================
# LOGOUT
# ==========================================================

@app.route("/logout")
def logout():

    session.clear()

    flash("Logged Out Successfully!", "info")

    return redirect(url_for("index"))


# ==========================================================
# ABOUT
# ==========================================================

@app.route("/about")
def about():
    return render_template("about.html")


# ==========================================================
# RESULT PAGE
# ==========================================================

# ==========================================================
# RESULT PAGE
# ==========================================================

@app.route("/result")
def result():

    if "user_id" not in session:

        flash("Please Login First!", "warning")

        return redirect(url_for("login"))

    graph_files = []

    graph_folder = "static/graphs"

    if os.path.exists(graph_folder):

        for file in os.listdir(graph_folder):

            if file.endswith(".png"):

                graph_files.append(file)

    return render_template(
        "result.html",
        graph_files=graph_files
    )

import os
import json
from flask import jsonify


    
# ==========================================================
# PREDICTION ROUTE
# ==========================================================

@app.route("/prediction", methods=["GET", "POST"])
def prediction():

    # ==========================================================
    # CHECK LOGIN
    # ==========================================================

    if "user_id" not in session:

        flash("Please Login First to Access Prediction Page!", "warning")

        return redirect(url_for("login"))

    # Check if model is loaded
    if model is None or label_encoders is None:
        flash("Model not loaded! Please run train.py first.", "danger")
        return redirect(url_for("index"))

    predicted_condition = None
    confidence_score = 0

    if request.method == "POST":

        try:

            # ==========================================================
            # GET FORM VALUES
            # ==========================================================

            age = int(request.form["age"])
            gender = request.form["gender"]
            blood_type = request.form["blood_type"]
            insurance = request.form["insurance"]
            billing = float(request.form["billing"])
            admission = request.form["admission"]
            medication = request.form["medication"]
            test_result = request.form["test_result"]

            # ==========================================================
            # ENCODE VALUES
            # ==========================================================

            gender_encoded = label_encoders['Gender'].transform([gender])[0]

            blood_encoded = label_encoders['Blood Type'].transform([blood_type])[0]

            insurance_encoded = label_encoders['Insurance Provider'].transform([insurance])[0]

            admission_encoded = label_encoders['Admission Type'].transform([admission])[0]

            medication_encoded = label_encoders['Medication'].transform([medication])[0]

            test_encoded = label_encoders['Test Results'].transform([test_result])[0]

            # ==========================================================
            # CREATE DATAFRAME
            # ==========================================================

            input_data = pd.DataFrame([{
                'Age': age,
                'Gender': gender_encoded,
                'Blood Type': blood_encoded,
                'Insurance Provider': insurance_encoded,
                'Billing Amount': billing,
                'Admission Type': admission_encoded,
                'Medication': medication_encoded,
                'Test Results': test_encoded
            }])

            # ==========================================================
            # PREDICT
            # ==========================================================

            # ==========================================================
            # PREDICT CONDITION
            # ==========================================================

            prediction = model.predict(input_data)

            predicted_condition = label_encoders[
                'Medical Condition'
            ].inverse_transform(prediction)[0]

            # ==========================================================
            # DYNAMIC CONFIDENCE SCORE
            # ==========================================================

            prediction_probabilities = model.predict_proba(input_data)

            confidence_score = round(
                max(prediction_probabilities[0]) * 100,
                2
            )

            print("Dynamic Confidence Score:", confidence_score)

        except Exception as e:

            flash(f"Error : {str(e)}", "danger")

    return render_template(
    "prediction.html",
    prediction=predicted_condition,
    confidence_score=confidence_score
)

# ==========================================================
# ANALYSIS ROUTE
# ==========================================================

# ==========================================================
# ANALYSIS ROUTE
# ==========================================================
@app.route("/analysis", methods=["GET", "POST"])
def analysis():

    # LOGIN CHECK
    if "user_id" not in session:

        flash("Please Login First!", "warning")

        return redirect(url_for("login"))

    chart = None

    # ==========================================================
    # FILE UPLOAD
    # ==========================================================

    if request.method == "POST":

        # FIRST TIME FILE UPLOAD
        if "upload_file" in request.form and "file" in request.files and request.files["file"].filename != "":

            file = request.files["file"]

            # Generate unique filename to prevent conflicts
            UPLOAD_FOLDER = "uploads"

            os.makedirs(UPLOAD_FOLDER, exist_ok=True)

            filepath = os.path.join(
                UPLOAD_FOLDER,
                file.filename
            )

            file.save(filepath)

            # SAVE FILEPATH IN SESSION
            session.permanent = True
            session["dataset_path"] = filepath

            print("SESSION SAVED:", session["dataset_path"])
            
            flash(f"Dataset '{file.filename}' uploaded successfully!", "success")
            
            return redirect(url_for("analysis"))

        # ==========================================================
        # LOAD SAVED DATASET FOR ANALYSIS
        # ==========================================================

        if "dataset_path" in session and "analysis_type" in request.form:

            filepath = session["dataset_path"]
            
            if not os.path.exists(filepath):
                flash("Dataset file not found. Please upload again.", "danger")
                session.pop("dataset_path", None)
                return redirect(url_for("analysis"))

            df = pd.read_csv(filepath)

            analysis_type = request.form["analysis_type"]
            
            # Debug print
            print(f"Analysis type received: {analysis_type}")

            plt.figure(figsize=(10, 6))

            # ==========================================================
            # MEDICAL CONDITION ANALYSIS
            # ==========================================================

            if analysis_type == "medical_condition":
                
                if "Medical Condition" in df.columns:
                    df["Medical Condition"].value_counts().plot(kind="bar", color="steelblue", edgecolor="black")
                    plt.title("Medical Condition Distribution", fontsize=14, fontweight="bold")
                    plt.xlabel("Medical Condition", fontsize=12)
                    plt.ylabel("Count", fontsize=12)
                    plt.xticks(rotation=45, ha="right")
                else:
                    flash("'Medical Condition' column not found in dataset!", "danger")
                    return redirect(url_for("analysis"))

            # ==========================================================
            # AGE ANALYSIS
            # ==========================================================

            elif analysis_type == "age":

                if "Age" in df.columns:
                    sns.histplot(df["Age"], kde=True, color="steelblue", bins=20)
                    plt.title("Age Distribution", fontsize=14, fontweight="bold")
                    plt.xlabel("Age", fontsize=12)
                    plt.ylabel("Frequency", fontsize=12)
                else:
                    flash("'Age' column not found in dataset!", "danger")
                    return redirect(url_for("analysis"))

            # ==========================================================
            # GENDER ANALYSIS
            # ==========================================================

            elif analysis_type == "gender":

                if "Gender" in df.columns:
                    gender_counts = df["Gender"].value_counts()
                    plt.pie(gender_counts.values, labels=gender_counts.index, autopct="%1.1f%%", startangle=90)
                    plt.title("Gender Distribution", fontsize=14, fontweight="bold")
                else:
                    flash("'Gender' column not found in dataset!", "danger")
                    return redirect(url_for("analysis"))

            # ==========================================================
            # BILLING ANALYSIS
            # ==========================================================

            elif analysis_type == "billing":

                if "Age" in df.columns and "Billing Amount" in df.columns:
                    plt.scatter(df["Age"], df["Billing Amount"], alpha=0.6, color="steelblue")
                    plt.title("Age vs Billing Amount", fontsize=14, fontweight="bold")
                    plt.xlabel("Age", fontsize=12)
                    plt.ylabel("Billing Amount ($)", fontsize=12)
                    plt.grid(True, alpha=0.3)
                else:
                    flash("'Age' or 'Billing Amount' column not found!", "danger")
                    return redirect(url_for("analysis"))

            # ==========================================================
            # INSURANCE ANALYSIS
            # ==========================================================

            elif analysis_type == "insurance":

                if "Insurance Provider" in df.columns:
                    df["Insurance Provider"].value_counts().plot(kind="bar", color="steelblue", edgecolor="black")
                    plt.title("Insurance Provider Analysis", fontsize=14, fontweight="bold")
                    plt.xlabel("Insurance Provider", fontsize=12)
                    plt.ylabel("Count", fontsize=12)
                    plt.xticks(rotation=45, ha="right")
                else:
                    flash("'Insurance Provider' column not found!", "danger")
                    return redirect(url_for("analysis"))

            # ==========================================================
            # BLOOD ANALYSIS
            # ==========================================================

            elif analysis_type == "blood":

                if "Blood Type" in df.columns:
                    blood_counts = df["Blood Type"].value_counts()
                    plt.pie(blood_counts.values, labels=blood_counts.index, autopct="%1.1f%%", startangle=90)
                    plt.title("Blood Group Distribution", fontsize=14, fontweight="bold")
                else:
                    flash("'Blood Type' column not found!", "danger")
                    return redirect(url_for("analysis"))

            # ==========================================================
            # MEDICATION ANALYSIS
            # ==========================================================

            elif analysis_type == "medication":

                if "Medication" in df.columns:
                    top_medications = df["Medication"].value_counts().head(10)
                    top_medications.plot(kind="bar", color="steelblue", edgecolor="black")
                    plt.title("Top 10 Medication Analysis", fontsize=14, fontweight="bold")
                    plt.xlabel("Medication", fontsize=12)
                    plt.ylabel("Count", fontsize=12)
                    plt.xticks(rotation=45, ha="right")
                else:
                    flash("'Medication' column not found!", "danger")
                    return redirect(url_for("analysis"))

            # ==========================================================
            # TEST RESULT ANALYSIS
            # ==========================================================

            elif analysis_type == "test":

                if "Test Results" in df.columns:
                    test_counts = df["Test Results"].value_counts()
                    plt.pie(test_counts.values, labels=test_counts.index, autopct="%1.1f%%", startangle=90)
                    plt.title("Test Result Distribution", fontsize=14, fontweight="bold")
                else:
                    flash("'Test Results' column not found!", "danger")
                    return redirect(url_for("analysis"))

            # ==========================================================
            # ADMISSION ANALYSIS
            # ==========================================================

            elif analysis_type == "admission":

                if "Admission Type" in df.columns:
                    df["Admission Type"].value_counts().plot(kind="bar", color="steelblue", edgecolor="black")
                    plt.title("Admission Type Analysis", fontsize=14, fontweight="bold")
                    plt.xlabel("Admission Type", fontsize=12)
                    plt.ylabel("Count", fontsize=12)
                    plt.xticks(rotation=45, ha="right")
                else:
                    flash("'Admission Type' column not found!", "danger")
                    return redirect(url_for("analysis"))

            # ==========================================================
            # CORRELATION HEATMAP
            # ==========================================================

            elif analysis_type == "correlation":

                numeric_df = df.select_dtypes(include=['number'])
                
                if numeric_df.shape[1] >= 2:
                    sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm", fmt=".2f", square=True)
                    plt.title("Correlation Heatmap", fontsize=14, fontweight="bold")
                else:
                    flash("Not enough numeric columns for correlation analysis!", "danger")
                    return redirect(url_for("analysis"))

            else:
                flash(f"Unknown analysis type: {analysis_type}", "danger")
                return redirect(url_for("analysis"))

            # ==========================================================
            # SAVE CHART with proper filename
            # ==========================================================
            import io
            import base64

            plt.tight_layout()

            img = io.BytesIO()

            plt.savefig(
                img,
                format='png',
                bbox_inches='tight'
            )

            img.seek(0)

            graph_url = base64.b64encode(
                img.getvalue()
            ).decode()

            plt.close()

            chart = graph_url
                        
            flash(f"Analysis '{analysis_type}' generated successfully!", "success")

    return render_template("analysis.html", chart=chart)

@app.route("/get_analysis_images")
def get_analysis_images():

    try:

        graph_folder = "static/graphs"

        images = []

        if os.path.exists(graph_folder):

            for file in os.listdir(graph_folder):

                if file.endswith(".png"):

                    images.append(file)

        return jsonify({
            "success": True,
            "images": images
        })

    except Exception as e:

        return jsonify({
            "success": False,
            "error": str(e)
        })
# ==========================================================
# RUN APP
# ==========================================================

if __name__ == "__main__":
    app.run(debug=True)
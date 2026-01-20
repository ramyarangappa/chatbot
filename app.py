import os
from flask import Flask, render_template, request, redirect, url_for, session, flash
import pandas as pd

from data_collection import load_uploaded_data
from feature_engineering import perform_feature_engineering
from fraud_analysis import analyze_fraud, generate_gauge, generate_pie, generate_bar

app = Flask(__name__)
app.secret_key = "secure_key_123"

USERS_FILE = "users.csv"


# -------------------------------
# Initialize users file
# -------------------------------
def init_files():
    if not os.path.exists(USERS_FILE):
        pd.DataFrame(columns=["username", "password", "display_name"]).to_csv(
            USERS_FILE, index=False
        )


init_files()


# -------------------------------
# Load and Save Users
# -------------------------------
def load_users():
    return pd.read_csv(USERS_FILE).astype(str)


def save_users(df):
    df.to_csv(USERS_FILE, index=False)


# -------------------------------
# LOGIN
# -------------------------------
@app.route("/", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        u = request.form.get("username", "").strip()
        p = request.form.get("password", "").strip()

        users = load_users()
        match = users[(users["username"] == u) & (users["password"] == p)]

        if len(match) == 1:
            session["user"] = u
            session["display"] = match.iloc[0]["display_name"]
            return redirect(url_for("dashboard"))
        else:
            flash("Invalid username or password", "danger")

    return render_template("login.html")


# -------------------------------
# CREATE ACCOUNT
# -------------------------------
@app.route("/create", methods=["GET", "POST"])
def create_account():
    if request.method == "POST":
        u = request.form.get("username", "").strip()
        p = request.form.get("password", "").strip()
        d = request.form.get("display_name", "").strip() or u

        if len(p) < 3:
            flash("Password must be at least 3 characters", "danger")
            return redirect(url_for("create_account"))

        users = load_users()
        if u in users["username"].values:
            flash("Username already exists", "danger")
            return redirect(url_for("create_account"))

        new = pd.DataFrame([{"username": u, "password": p, "display_name": d}])
        users = pd.concat([users, new], ignore_index=True)
        save_users(users)

        flash("Account created. Please login.", "success")
        return redirect(url_for("login"))

    return render_template("create_account.html")


# -------------------------------
# DASHBOARD
# -------------------------------
@app.route("/dashboard", methods=["GET", "POST"])
def dashboard():
    if "user" not in session:
        return redirect(url_for("login"))

    display_name = session["display"]

    context = {
        "display_name": display_name,
        "results_ready": False,
        "model_selected": "random_forest",
    }

    if request.method == "POST":

        model_choice = request.form.get("model_choice", "random_forest")

        if "file" not in request.files:
            flash("Please upload a CSV file", "danger")
            return render_template("dashboard.html", **context)

        file = request.files["file"]
        if file.filename == "":
            flash("Please select a file", "danger")
            return render_template("dashboard.html", **context)

        # load data
        try:
            df = load_uploaded_data(file)
        except Exception as e:
            flash(f"Failed to load CSV: {e}", "danger")
            return render_template("dashboard.html", **context)

        # feature engineering
        df_fe, feature_importance = perform_feature_engineering(df)

        # fraud analysis using selected model
        try:
            results_df, summary, fraud_count, nonfraud_count = analyze_fraud(
                df_fe, feature_importance, model_choice
            )
        except Exception as e:
            flash(f"Fraud analysis failed: {e}", "danger")
            return render_template("dashboard.html", **context)

        # Prepare result table
        table_html = results_df[[
            "transaction_id", "fraud_score", "fraud_label", "fraud_priority"
        ]].to_html(classes="table table-bordered table-striped", index=False)

        # NEW — calculate total records
        total_records = len(results_df)

        # charts
        gauge = generate_gauge(results_df)
        pie = generate_pie(fraud_count, nonfraud_count)
        bar = generate_bar(results_df)

        # update context
        context.update({
            "results_ready": True,
            "summary": summary,
            "fraud_count": fraud_count,
            "nonfraud_count": nonfraud_count,
            "total_records": total_records,
            "gauge": gauge,
            "pie": pie,
            "bar": bar,
            "table_html": table_html,
            "model_selected": model_choice,
        })

    return render_template("dashboard.html", **context)


# -------------------------------
# PROFILE PAGE
# -------------------------------
@app.route("/profile")
def profile():
    if "user" not in session:
        return redirect(url_for("login"))
    return render_template("profile.html", display_name=session.get("display"))


# -------------------------------
# EDIT NAME
# -------------------------------
@app.route("/edit_name", methods=["GET", "POST"])
def edit_name():
    if "user" not in session:
        return redirect(url_for("login"))

    if request.method == "POST":
        new_name = request.form.get("display_name", "").strip()
        users = load_users()
        users.loc[users["username"] == session["user"], "display_name"] = new_name
        save_users(users)
        session["display"] = new_name
        flash("Name updated", "success")
        return redirect(url_for("profile"))

    return render_template("edit_name.html", display_name=session.get("display"))


# -------------------------------
# EDIT PASSWORD
# -------------------------------
@app.route("/edit_password", methods=["GET", "POST"])
def edit_password():
    if "user" not in session:
        return redirect(url_for("login"))

    if request.method == "POST":
        pw = request.form.get("password", "").strip()
        cpw = request.form.get("confirm_password", "").strip()

        if pw != cpw:
            flash("Passwords do not match", "danger")
            return redirect(url_for("edit_password"))

        users = load_users()
        users.loc[users["username"] == session["user"], "password"] = pw
        save_users(users)
        flash("Password updated", "success")
        return redirect(url_for("profile"))

    return render_template("edit_password.html")


# -------------------------------
# LOGOUT
# -------------------------------
@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


# -------------------------------
# RUN APP
# -------------------------------
if __name__ == "__main__":
    app.run(debug=True)

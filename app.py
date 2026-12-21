from flask import Flask, render_template, request
import numpy as np
import joblib
from tensorflow.keras.models import load_model

app = Flask(__name__)


# ==========================================
# LOAD TRAINED MODEL
# ==========================================

model = load_model("sequence_lstm_v2.keras")


# ==========================================
# LOAD SCALER
# ==========================================

scaler = joblib.load("sequence_scaler.pkl")


# ==========================================
# LOAD BEST THRESHOLD
# ==========================================

try:
    with open("threshold.txt", "r") as f:
        threshold = float(f.read().strip())
except:
    threshold = 0.50


print("Model Loaded Successfully")
print("Scaler Loaded Successfully")
print("Prediction Threshold:", threshold)


# ==========================================
# PAYMENT CHANNEL ENCODING
# ==========================================

channel_map = {
    "POS": 0,
    "ONLINE": 1,
    "ATM": 2,
    "MOBILE": 3
}


# ==========================================
# HOME PAGE
# ==========================================

@app.route("/")
def home():

    return render_template("index.html")


# ==========================================
# PREDICTION
# ==========================================

@app.route("/predict", methods=["POST"])
def predict():

    data = []

    try:

        # ==================================
        # READ 5 TRANSACTIONS
        # ==================================

        for i in range(1, 6):

            # ------------------------------
            # AMOUNT
            # ------------------------------

            amount = float(
                request.form[f"amount{i}"]
            )


            # ------------------------------
            # TIME
            # ------------------------------

            hour = int(
                request.form[f"hour{i}"]
            )

            minute = int(
                request.form[f"minute{i}"]
            )

            ampm = request.form[f"ampm{i}"]


            # Convert 12-hour time to 24-hour time

            if ampm == "PM" and hour != 12:
                hour += 12

            if ampm == "AM" and hour == 12:
                hour = 0


            # Convert time into decimal hour

            time_value = hour + (minute / 60)


            # ------------------------------
            # DISTANCE
            # ------------------------------

            distance = float(
                request.form[f"distance{i}"]
            )


            # ------------------------------
            # PAYMENT CHANNEL
            # ------------------------------

            channel = request.form[
                f"channel{i}"
            ]

            channel = channel_map.get(
                channel,
                0
            )


            # ------------------------------
            # CREATE TRANSACTION ROW
            # ------------------------------

            data.append([
                amount,
                time_value,
                distance,
                channel
            ])


        # ==================================
        # CONVERT TO NUMPY ARRAY
        # ==================================

        X = np.array(
            data,
            dtype=float
        )


        print("\nInput Data:")
        print(X)


        # ==================================
        # CHECK FOR INVALID VALUES
        # ==================================

        if np.isnan(X).any():

            return render_template(
                "index.html",
                prediction="Invalid Input",
                score=0
            )


        if np.isinf(X).any():

            return render_template(
                "index.html",
                prediction="Invalid Input",
                score=0
            )


        # ==================================
        # APPLY SAME SCALING
        # USED DURING TRAINING
        # ==================================

        X = scaler.transform(X)


        # ==================================
        # LSTM INPUT FORMAT
        # ==================================

        # Current shape:
        # (5, 4)

        # Required shape:
        # (1, 5, 4)

        X = X.reshape(
            1,
            5,
            4
        )


        print("\nLSTM Input Shape:")
        print(X.shape)


        # ==================================
        # MODEL PREDICTION
        # ==================================

        score = model.predict(
            X,
            verbose=0
        )[0][0]


        score = float(score)


        # ==================================
        # FRAUD / LEGITIMATE DECISION
        # ==================================

        if score >= threshold:

            result = "🚨 Fraudulent Transaction"

        else:

            result = "✅ Legitimate Transaction"


        # ==================================
        # DISPLAY SCORE
        # ==================================

        fraud_percentage = round(
            score * 100,
            2
        )


        print("\nPrediction Result:")
        print(result)

        print(
            "Fraud Probability:",
            fraud_percentage,
            "%"
        )

        print(
            "Threshold:",
            threshold
        )


        # ==================================
        # SEND RESULT TO WEB PAGE
        # ==================================

        return render_template(
            "index.html",
            prediction=result,
            score=fraud_percentage
        )


    except Exception as e:

        print("\nERROR:")
        print(e)

        return render_template(
            "index.html",
            prediction="Error processing transaction",
            score=0
        )


# ==========================================
# RUN FLASK APPLICATION
# ==========================================

if __name__ == "__main__":

    app.run(
        debug=True
    )
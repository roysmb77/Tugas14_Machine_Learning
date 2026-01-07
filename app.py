from flask import Flask, render_template, request
import numpy as np
import pickle

app = Flask(__name__)

# Load model saat aplikasi start (bukan tiap request)
MODEL_PATH = "model_xgboost.pkl"
with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

# Urutan fitur HARUS sama persis dengan notebook
FEATURES = [
    "bedrooms", "bathrooms", "sqft_living", "sqft_lot",
    "floors", "waterfront", "view", "condition",
    "sqft_above", "sqft_basement", "yr_built", "yr_renovated"
]

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    error = None

    # Default values untuk mengisi ulang form (biar enak UX)
    values = {k: "" for k in FEATURES}

    if request.method == "POST":
        try:
            # Ambil input dari form dan simpan agar form tetap terisi
            for k in FEATURES:
                values[k] = request.form.get(k, "").strip()

            # Validasi sederhana: tidak boleh kosong
            missing = [k for k in FEATURES if values[k] == ""]
            if missing:
                raise ValueError(f"Field kosong: {', '.join(missing)}")

            # Convert ke float sesuai model
            x = np.array([[float(values[k]) for k in FEATURES]], dtype=float)

            # Prediksi
            y_pred = model.predict(x)[0]

            # Untuk harga, biasanya ditampilkan tanpa desimal
            prediction = round(float(y_pred), 2)

        except ValueError as ve:
            error = str(ve)
        except Exception:
            error = "Terjadi kesalahan saat memproses input. Pastikan semua nilai numerik valid."

    return render_template("index.html", prediction=prediction, error=error, values=values)


if __name__ == "__main__":
    # host 0.0.0.0 agar bisa jalan di jaringan lokal (opsional)
    app.run(debug=True)

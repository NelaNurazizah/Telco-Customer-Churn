from flask import Flask, render_template, request
import joblib
import numpy as np
import pandas as pd

# Inisialisasi Flask
app = Flask(__name__)

# Muat model Decision Tree dan daftar kolom fitur
model = joblib.load('model_decision_tree_pruned.pkl')
model_columns = joblib.load('model_columns.pkl')

# Halaman utama dengan form input
@app.route('/')
def home():
    return render_template('index.html')

# Endpoint untuk prediksi
@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST':
        # Ambil data dari form
        gender = request.form['gender']            # Male / Female
        senior = int(request.form['SeniorCitizen'])# 0 / 1
        tenure = float(request.form['tenure'])
        monthly = float(request.form['MonthlyCharges'])
        contract = request.form['Contract']        # Month-to-month / One year / Two year

        # Masukkan ke DataFrame agar bisa diproses seperti data training
        df_input = pd.DataFrame([{
            'gender': gender,
            'SeniorCitizen': senior,
            'tenure': tenure,
            'MonthlyCharges': monthly,
            'Contract': contract
        }])

        # --- One-Hot Encoding sesuai saat training ---
        df_input = pd.get_dummies(df_input)

        # Pastikan urutan kolom sama dengan model
        df_input = df_input.reindex(columns=model_columns, fill_value=0)

        # Prediksi menggunakan model Decision Tree
        pred = model.predict(df_input)[0]

        # Tampilkan hasil prediksi
        hasil = "❌ Pelanggan Berpotensi Churn" if pred == 1 else "✅ Pelanggan Akan Bertahan"
        return render_template('index.html', prediction=hasil)

if __name__ == '__main__':
    app.run(debug=True)

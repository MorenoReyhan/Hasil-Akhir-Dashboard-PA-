import streamlit as st
import pandas as pd
import numpy as np
import joblib
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_percentage_error
import io

st.set_page_config(layout="wide", page_title="Dasbor Forecast WTI")

@st.cache_resource
def load_model_and_scaler():
    try:
        model = tf.keras.models.load_model("model_wti.keras", compile=False, safe_mode=False)
        scaler_y = joblib.load("scaler_y_case_1.pkl")
        return model, scaler_y
    except Exception as e:
        st.error(f"Error: Gagal memuat file model (`model_wti.keras`) atau scaler (`scaler_y_case_1.pkl`).")
        st.error(f"Detail error: {e}")
        st.info("Pastikan file-file tersebut ada di folder yang sama dengan script Streamlit Anda.")
        return None, None

def load_data_from_upload(uploaded_file):
    try:
        if uploaded_file.name.endswith('.csv'):
            data = pd.read_csv(uploaded_file)
        elif uploaded_file.name.endswith(('.xls', '.xlsx')):
            data = pd.read_excel(uploaded_file)
        else:
            st.error("Format file tidak didukung. Harap upload CSV atau Excel.")
            return None
        
        if 'Date' not in data.columns:
            st.error("Data tidak memiliki kolom 'Date'. Pastikan nama kolom tanggal Anda adalah 'Date' (case-sensitive).")
            return None

        data['Date'] = pd.to_datetime(data['Date'], dayfirst=True, errors='coerce')
        data.dropna(subset=['Date'], inplace=True)
        data = data.sort_values(by='Date').reset_index(drop=True)
        return data
    except Exception as e:
        st.error(f"Error saat memproses file: {e}")
        return None

def forecast_future(model, initial_sequence, horizon):
    current_sequence = list(initial_sequence.flatten())
    future_predictions_scaled = []

    for _ in range(horizon):
        input_for_pred = np.array(current_sequence).reshape(1, len(current_sequence), 1)
        pred_sequence = model.predict(input_for_pred, verbose=0)
        next_value_scaled = pred_sequence[0][-1][0]
        future_predictions_scaled.append(next_value_scaled)
        
        current_sequence.pop(0)
        current_sequence.append(next_value_scaled)
        
    return np.array(future_predictions_scaled)

def create_test_sequences(scaled_data, time_steps, test_period):
    test_data_scaled = scaled_data[-(test_period + time_steps):]
    X_test_seq, y_test_seq = [], []
    for i in range(len(test_data_scaled) - time_steps):
        X_test_seq.append(test_data_scaled[i:(i + time_steps), 0])
        y_test_seq.append(test_data_scaled[i + time_steps, 0])
    
    X_test = np.array(X_test_seq)
    y_test = np.array(y_test_seq).reshape(-1, 1)
    X_test = np.reshape(X_test, (X_test.shape[0], X_test.shape[1], 1))
    
    return X_test, y_test

def show_homepage():
    st.title("Selamat Datang di Rancang Bangun Dashboard Peramalan Harga Minyak Mentah WTI")
    st.write("""
    Ini adalah halaman utama aplikasi dashboard aplikasi sebagai output akhir dari Proyek Analitik dari Ananda Moreno Reyhan Afriansyah.
    
    Aplikasi Dashboard ini bertujuan memberikan aplikasi yang sangat mudah digunakan user untuk melakukan peramalan harga minyak mentah WTI dengan model LSTM dan Attention Mechanism
    
    ### Alur Penggunaan Aplikasi:
    
    1.  **Import Data**: Unggah data yang berisikan harga minyak mentah WTI dalam USD (format bisa .csv atau .xlsx) melalui menu "Import Data".
        Pastikan data Anda memiliki kolom `Date` dan kolom target 'WTI'.
    
    2.  **Statistika Deskriptif**: Setelah data diunggah, pilih menu Statistika Deskriptif. Menu ini Anda bisa melihat ringkasan statistik deskriptif, informasi tipe data 
        dan line chart harga minyak mentah WTI.
        
    3.  **Forecast**: Setelah melihat menu statistika deskriptif beralih pilih menu Forecast. Anda dapat memilih timestap horizon *forecast*
        yang anda inginkan dan aplikasi akan menampilkan perbandingan hasil prediksi model pada data uji serta hasil *forecast* untuk hari-hari berikutnya. Hasil forecast dapat di download berupa file excel
        
    Silakan mulai perjalanan anda menggunakan Rancang Bangun Dashboard Peramalan Harga Minyak Mentah WTI semoga menyenangkan
                                                                                                                'Moreno Reyhan Afriansyah'
    """)

def show_import_data():
    st.title("Import Data Set Anda")
    st.write("Silakan unggah file data Anda (format .csv atau .xlsx).")
    st.info("Pastikan data Anda memiliki kolom `Date` (untuk tanggal) dan `WTI` (untuk harga).")
    
    uploaded_file = st.file_uploader("Pilih file:", type=["csv", "xls", "xlsx"])
    
    if uploaded_file is not None:
        data = load_data_from_upload(uploaded_file)
        if data is not None:
            st.success(f"File '{uploaded_file.name}' berhasil di-upload dan diproses.")
            st.write("Data Anda (5 baris pertama):")
            st.dataframe(data.head())
            
            st.session_state['data'] = data
            
            st.success("✅ Data telah tersimpan! Silakan pindah ke menu 'Statistika Deskriptif' atau 'Forecast Menu'.")

def show_descriptive_stats():
    st.title("Statistika Deskriptif")
    
    if 'data' not in st.session_state or st.session_state['data'] is None:
        st.warning("Data belum di-upload. Silakan ke menu 'Import Data' terlebih dahulu.", icon="⚠️")
        return

    data = st.session_state['data']
    
    st.subheader("Ringkasan Statistik")
    st.write("Statistika deskriptif untuk kolom-kolom numerik:")
    st.dataframe(data.describe())
    
    st.subheader("Informasi Kolom Data")
    buffer = io.StringIO()
    data.info(buf=buffer)
    s = buffer.getvalue()
    st.text(s)
    
    st.subheader("Visualisasi Data Mentah")
    try:
        numeric_cols = data.select_dtypes(include=np.number).columns.tolist()
        default_col = 'WTI' if 'WTI' in numeric_cols else numeric_cols[0]
        
        col_to_plot = st.selectbox("Pilih kolom numerik untuk di-plot:", numeric_cols, index=numeric_cols.index(default_col))
        
        if col_to_plot:
            fig, ax = plt.subplots(figsize=(12, 6))
            ax.plot(data['Date'], data[col_to_plot], label=col_to_plot)
            ax.set_title(f"Plot Time Series untuk {col_to_plot}")
            ax.set_xlabel("Tanggal")
            ax.set_ylabel("Nilai")
            ax.legend()
            ax.grid(True)
            st.pyplot(fig)
    except Exception as e:
        st.error(f"Gagal membuat plot: {e}")

def show_forecast_menu():
    st.title("Menu Forecast Harga Minyak Mentah WTI")
    
    if 'data' not in st.session_state or st.session_state['data'] is None:
        st.warning("Data belum di-upload. Silakan ke menu 'Import Data' terlebih dahulu.")
        return

    data = st.session_state['data']
    
    if 'WTI' not in data.columns:
        st.error("Data yang di-upload tidak memiliki kolom 'WTI'. Menu ini memerlukan kolom 'WTI' untuk melakukan forecast.")
        st.info("Pastikan data Anda memiliki kolom target harga dengan nama 'WTI' (case-sensitive).")
        return
        
    model, scaler_y = load_model_and_scaler()
    if model is None or scaler_y is None:
        st.error("Gagal melanjutkan karena model/scaler tidak berhasil dimuat.")
        return
    
    total_data = len(data)
    train_size = int(total_data * 0.8)
    val_size = int(total_data * 0.1)
    test_period = total_data - train_size - val_size
    
    st.info(f"Total data: {total_data} baris. Menggunakan **{test_period} hari terakhir** sebagai Data Uji (sesuai rasio 80/10/10).")
    
    time_steps = 30
    y_raw = data["WTI"].values.reshape(-1, 1)
    y_scaled = scaler_y.transform(y_raw)
    
    if len(y_scaled) <= test_period + time_steps:
        st.warning("Data tidak cukup untuk melakukan pengujian dan forecast (data < test_period + time_steps).")
        return

    horizon = st.slider("Pilih horizon forecast (hari ke depan):", min_value=1, max_value=30, value=7, step=1)

    if st.button("Buat Visualisasi & Forecast", type="primary"):
        with st.spinner("Memproses prediksi... Mohon tunggu sebentar."):
            
            X_test, y_test_scaled = create_test_sequences(y_scaled, time_steps, test_period)
            
            predictions_list = []
            for i in range(len(X_test)):
                input_seq = X_test[i].reshape(1, time_steps, 1)
                pred_sequence = model.predict(input_seq, verbose=0)
                last_pred_value = pred_sequence[0][-1][0]
                predictions_list.append(last_pred_value)
            
            test_pred_scaled = np.array(predictions_list).reshape(-1, 1)
            
            y_test_unscaled = scaler_y.inverse_transform(y_test_scaled)
            test_pred_unscaled = scaler_y.inverse_transform(test_pred_scaled)

            last_sequence_scaled = y_scaled[-time_steps:]
            future_pred_scaled = forecast_future(model, last_sequence_scaled, horizon)
            future_pred_unscaled = scaler_y.inverse_transform(future_pred_scaled.reshape(-1, 1))

            last_actual_date = data['Date'].iloc[-1]
            test_dates = data['Date'].iloc[-test_period:]
            future_dates = pd.date_range(start=last_actual_date + pd.Timedelta(days=1), periods=horizon)
            
            st.subheader("Grafik Perbandingan: Aktual vs Prediksi vs Forecast")
            fig, ax = plt.subplots(figsize=(15, 7))
            
            ax.plot(test_dates, y_test_unscaled, label="Harga Aktual (Data Uji)", color="blue", linestyle='--')
            ax.plot(test_dates, test_pred_unscaled, label="Prediksi pada Data Uji", color="red", linestyle='--')
            ax.plot(future_dates, future_pred_unscaled, label="Forecast Masa Depan", color="green", linestyle='--')
            
            ax.set_title("Performa Model dan Forecast Harga WTI", fontsize=16)
            ax.set_xlabel("Tanggal")
            ax.set_ylabel("Harga (USD)")
            ax.legend()
            ax.grid(True, which='both', linestyle='--', linewidth=0.5)
            plt.tight_layout()
            st.pyplot(fig)

            col1, col2 = st.columns(2)
            with col1:
                st.subheader("📊 Performa pada Data Uji")
                mape = mean_absolute_percentage_error(y_test_unscaled, test_pred_unscaled) * 100
                st.metric("MAPE (Mean Absolute Percentage Error)", f"{mape:.2f} %")

            with col2:
                st.subheader("📋 Detail Hasil Forecast")
                forecast_df = pd.DataFrame({
                    'Tanggal': future_dates,
                    'Prediksi Harga (USD)': future_pred_unscaled.flatten()
                })
                forecast_df['Tanggal'] = forecast_df['Tanggal'].dt.strftime('%d %B %Y')
                forecast_df['Prediksi Harga (USD)'] = forecast_df['Prediksi Harga (USD)'].map('${:,.2f}'.format)
                st.dataframe(forecast_df, use_container_width=True, height=250)
            
            st.success("✅ Proses selesai!")

if 'data' not in st.session_state:
    st.session_state['data'] = None

st.sidebar.title("Menu Navigasi")
menu = st.sidebar.selectbox(
    "Pilih Halaman:",
    ["Homepage", "Import Data", "Statistika Deskriptif", "Forecast Menu"],
    key="navigation_menu"
)

if menu == "Homepage":
    show_homepage()
elif menu == "Import Data":
    show_import_data()
elif menu == "Statistika Deskriptif":
    show_descriptive_stats()
elif menu == "Forecast Menu":
    show_forecast_menu()
"""
Aplikasi Streamlit - Prediksi Pembatalan Reservasi Hotel
Final Project Data Mining dan Visualisasi

Cara menjalankan lokal:
    pip install -r requirements.txt
    streamlit run app.py

File yang harus ada di folder yang sama:
    - model_hotel.joblib            (pipeline model terbaik: praproses + SMOTE + XGBoost)
    - model_info.json               (daftar fitur & metrik evaluasi)
    - hotel_reservations_clean.csv  (dataset bersih, untuk tab eksplorasi)
"""
import json
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

st.set_page_config(page_title="Prediksi Pembatalan Reservasi Hotel", page_icon="🏨", layout="wide")


@st.cache_resource
def load_model():
    model = joblib.load("model_hotel.joblib")
    with open("model_info.json") as f:
        info = json.load(f)
    return model, info


@st.cache_data
def load_data():
    return pd.read_csv("hotel_reservations_clean.csv")


model, info = load_model()
df = load_data()

BULAN = ["Januari", "Februari", "Maret", "April", "Mei", "Juni", "Juli",
         "Agustus", "September", "Oktober", "November", "Desember"]

st.title("🏨 Prediksi Pembatalan Reservasi Hotel")
st.caption(f"Model: **{info['best_model']}{' + SMOTE' if info.get('smote') else ''}** · dilatih pada {info['n_train']:,} reservasi · "
           f"F1 (data uji) = {info['test_metrics'][info['best_model']]['F1']:.3f}, "
           f"ROC-AUC = {info['test_metrics'][info['best_model']]['ROC-AUC']:.3f}")

tab_pred, tab_eda, tab_model = st.tabs(["🔮 Prediksi", "📊 Eksplorasi Data", "📈 Performa Model"])

# ------------------------------------------------------------------ PREDIKSI
with tab_pred:
    st.subheader("Masukkan data reservasi")
    c1, c2, c3 = st.columns(3)
    with c1:
        lead_time = st.number_input("Lead time (hari sebelum kedatangan)", 0, 500, 60)
        avg_price = st.number_input("Harga rata-rata per kamar per malam (€)", 0.0, 400.0, 100.0, step=5.0)
        arrival_month = st.selectbox("Bulan kedatangan", list(range(1, 13)), index=7,
                                     format_func=lambda m: BULAN[m - 1])
        market = st.selectbox("Segmen pasar", sorted(df["market_segment_type"].unique()),
                              index=sorted(df["market_segment_type"].unique()).index("Online"))
        special = st.slider("Jumlah permintaan khusus (special request)", 0, 5, 0)
    with c2:
        adults = st.number_input("Jumlah dewasa", 0, 4, 2)
        children = st.number_input("Jumlah anak", 0, 3, 0)
        weekend = st.number_input("Malam akhir pekan (Sabtu/Minggu)", 0, 7, 1)
        week = st.number_input("Malam hari kerja (Senin–Jumat)", 0, 17, 2)
        parking = st.radio("Butuh tempat parkir?", ["Tidak", "Ya"], horizontal=True)
    with c3:
        room = st.selectbox("Tipe kamar", sorted(df["room_type_reserved"].unique()))
        meal = st.selectbox("Paket makan", sorted(df["type_of_meal_plan"].unique()))
        repeated = st.radio("Tamu berulang (pernah menginap)?", ["Tidak", "Ya"], horizontal=True)
        prev_cancel = st.number_input("Jumlah pembatalan sebelumnya", 0, 15, 0)
        prev_not_cancel = st.number_input("Jumlah reservasi sebelumnya yang tidak batal", 0, 60, 0)

    if adults + children == 0:
        st.warning("Jumlah tamu tidak boleh 0.")
    elif weekend + week == 0:
        st.warning("Total malam menginap minimal 1.")
    else:
        x = pd.DataFrame([{
            "lead_time": lead_time, "avg_price_per_room": avg_price, "no_of_special_requests": special,
            "arrival_month": arrival_month,
            "no_of_previous_bookings_not_canceled": prev_not_cancel,
            "no_of_previous_cancellations": prev_cancel,
            "repeated_guest": int(repeated == "Ya"),
            "no_of_week_nights": week, "no_of_weekend_nights": weekend,
            "no_of_adults": adults, "no_of_children": children,
            "required_car_parking_space": int(parking == "Ya"),
            "market_segment_type": market, "room_type_reserved": room, "type_of_meal_plan": meal,
        }])[info["features"]]

        proba = float(model.predict_proba(x)[0, 1])
        thr = info.get("threshold", 0.5)
        st.divider()
        m1, m2 = st.columns([1, 2])
        m1.metric("Peluang dibatalkan", f"{proba:.1%}")
        if proba >= thr:
            m2.error("⚠️ **Berisiko DIBATALKAN.** Pertimbangkan konfirmasi ulang, meminta deposit, "
                     "atau menawarkan insentif agar tamu tetap datang.")
        else:
            m2.success("✅ **Kemungkinan besar TIDAK dibatalkan.**")
        st.progress(min(proba, 1.0))

# ------------------------------------------------------------------ EDA
with tab_eda:
    st.subheader("Ringkasan dataset bersih")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Jumlah reservasi", f"{len(df):,}")
    k2.metric("Tingkat pembatalan", f"{df['booking_status'].mean():.1%}")
    k3.metric("Rata-rata lead time", f"{df['lead_time'].mean():.0f} hari")
    k4.metric("Rata-rata harga kamar", f"€{df['avg_price_per_room'].mean():.0f}")

    var = st.selectbox("Lihat tingkat pembatalan berdasarkan:",
                       ["market_segment_type", "no_of_special_requests", "arrival_month",
                        "room_type_reserved", "type_of_meal_plan", "repeated_guest",
                        "required_car_parking_space"])
    rate = df.groupby(var)["booking_status"].agg(["mean", "size"]).rename(
        columns={"mean": "cancel_rate", "size": "jumlah"})
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.bar(rate.index.astype(str), rate["cancel_rate"], color="#DD8452")
    ax.set_ylabel("Tingkat pembatalan"); ax.set_ylim(0, 1); ax.set_xlabel(var)
    st.pyplot(fig)
    st.dataframe(rate.style.format({"cancel_rate": "{:.1%}"}), width="stretch")

    num = st.selectbox("Distribusi variabel numerik:", ["lead_time", "avg_price_per_room", "total_nights"])
    fig2, ax2 = plt.subplots(figsize=(8, 3.5))
    for s, lab, col in [(0, "Not Canceled", "#4C72B0"), (1, "Canceled", "#DD8452")]:
        ax2.hist(df.loc[df.booking_status == s, num], bins=40, alpha=.6, label=lab, color=col)
    ax2.legend(); ax2.set_xlabel(num); ax2.set_ylabel("Jumlah")
    st.pyplot(fig2)

# ------------------------------------------------------------------ MODEL
with tab_model:
    st.subheader("Hasil 5-fold cross-validation (dasar pemilihan model)")
    cvm = pd.DataFrame(info["cv_metrics"]).T
    st.dataframe(cvm.style.format("{:.3f}").highlight_max(axis=0, color="#c6efce"), width="stretch")
    st.subheader("Evaluasi akhir pada data uji")
    met = pd.DataFrame(info["test_metrics"]).T
    st.dataframe(met.style.format("{:.3f}").highlight_max(axis=0, color="#c6efce"),
                 width="stretch")
    st.subheader(f"Fitur paling berpengaruh ({info['best_model']}, {info.get('importance_type','importance')})")
    imp = pd.Series(info["feature_importance"]).sort_values()
    fig3, ax3 = plt.subplots(figsize=(8, 5))
    ax3.barh(imp.index, imp.values, color="#4C72B0"); ax3.set_xlabel("Rata-rata |SHAP value|")
    st.pyplot(fig3)

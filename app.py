import os
import sys
import joblib
import pandas as pd
import streamlit as st

# Asegurar que src.transformers sea importable al deserializar el pipeline
sys.path.append(os.path.abspath(os.path.dirname(__file__)))

MODEL_PATH = os.path.join("models", "modelo_cancelaciones_rf.joblib")
METRICS_PATH = os.path.join("outputs", "metricas_modelos.csv")

st.set_page_config(
    page_title="Hotel Cancellation Predictor | IA",
    layout="wide",
)


@st.cache_resource
def cargar_modelo():
    if not os.path.exists(MODEL_PATH):
        return None
    return joblib.load(MODEL_PATH)


PRESETS = {
    "Personalizado (Por defecto)": {
        "hotel": "City Hotel",
        "lead_time": 45,
        "arrival_date_year": 2017,
        "arrival_date_month": "July",
        "arrival_date_week_number": 28,
        "arrival_date_day_of_month": 15,
        "stays_in_weekend_nights": 1,
        "stays_in_week_nights": 2,
        "adults": 2,
        "children": 0,
        "babies": 0,
        "meal": "BB",
        "country": "PRT",
        "market_segment": "Online TA",
        "distribution_channel": "TA/TO",
        "is_repeated_guest": 0,
        "previous_cancellations": 0,
        "previous_bookings_not_canceled": 0,
        "reserved_room_type": "A",
        "assigned_room_type": "A",
        "booking_changes": 0,
        "deposit_type": "No Deposit",
        "days_in_waiting_list": 0,
        "customer_type": "Transient",
        "adr": 110.0,
        "required_car_parking_spaces": 0,
        "total_of_special_requests": 1,
    },
    "Prueba 1 (Estándar - Alto Riesgo)": {
        "hotel": "City Hotel",
        "lead_time": 240,
        "arrival_date_year": 2017,
        "arrival_date_month": "July",
        "arrival_date_week_number": 28,
        "arrival_date_day_of_month": 15,
        "stays_in_weekend_nights": 1,
        "stays_in_week_nights": 2,
        "adults": 2,
        "children": 0,
        "babies": 0,
        "meal": "BB",
        "country": "PRT",
        "market_segment": "Online TA",
        "distribution_channel": "TA/TO",
        "is_repeated_guest": 0,
        "previous_cancellations": 1,
        "previous_bookings_not_canceled": 0,
        "reserved_room_type": "A",
        "assigned_room_type": "A",
        "booking_changes": 0,
        "deposit_type": "No Deposit",
        "days_in_waiting_list": 0,
        "customer_type": "Transient",
        "adr": 135.0,
        "required_car_parking_spaces": 0,
        "total_of_special_requests": 0,
    },
    "Prueba 2 (Estándar - Bajo Riesgo)": {
        "hotel": "Resort Hotel",
        "lead_time": 12,
        "arrival_date_year": 2017,
        "arrival_date_month": "July",
        "arrival_date_week_number": 28,
        "arrival_date_day_of_month": 15,
        "stays_in_weekend_nights": 1,
        "stays_in_week_nights": 2,
        "adults": 2,
        "children": 0,
        "babies": 0,
        "meal": "BB",
        "country": "PRT",
        "market_segment": "Direct",
        "distribution_channel": "Direct",
        "is_repeated_guest": 1,
        "previous_cancellations": 0,
        "previous_bookings_not_canceled": 2,
        "reserved_room_type": "A",
        "assigned_room_type": "A",
        "booking_changes": 0,
        "deposit_type": "No Deposit",
        "days_in_waiting_list": 0,
        "customer_type": "Transient",
        "adr": 95.0,
        "required_car_parking_spaces": 1,
        "total_of_special_requests": 2,
    },
    "Prueba 3 (Caso Límite - Atípico Mismo Día)": {
        "hotel": "City Hotel",
        "lead_time": 0,
        "arrival_date_year": 2017,
        "arrival_date_month": "July",
        "arrival_date_week_number": 28,
        "arrival_date_day_of_month": 15,
        "stays_in_weekend_nights": 1,
        "stays_in_week_nights": 2,
        "adults": 0,
        "children": 2,
        "babies": 0,
        "meal": "BB",
        "country": "Unknown",
        "market_segment": "Online TA",
        "distribution_channel": "TA/TO",
        "is_repeated_guest": 0,
        "previous_cancellations": 0,
        "previous_bookings_not_canceled": 0,
        "reserved_room_type": "A",
        "assigned_room_type": "A",
        "booking_changes": 4,
        "deposit_type": "No Deposit",
        "days_in_waiting_list": 0,
        "customer_type": "Transient",
        "adr": 450.0,
        "required_car_parking_spaces": 0,
        "total_of_special_requests": 1,
    },
    "Prueba 4 (Caso Límite - Grupo Non Refund)": {
        "hotel": "City Hotel",
        "lead_time": 320,
        "arrival_date_year": 2017,
        "arrival_date_month": "July",
        "arrival_date_week_number": 28,
        "arrival_date_day_of_month": 15,
        "stays_in_weekend_nights": 1,
        "stays_in_week_nights": 2,
        "adults": 2,
        "children": 0,
        "babies": 0,
        "meal": "BB",
        "country": "PRT",
        "market_segment": "Groups",
        "distribution_channel": "TA/TO",
        "is_repeated_guest": 0,
        "previous_cancellations": 0,
        "previous_bookings_not_canceled": 0,
        "reserved_room_type": "A",
        "assigned_room_type": "A",
        "booking_changes": 0,
        "deposit_type": "Non Refund",
        "days_in_waiting_list": 0,
        "customer_type": "Transient-Party",
        "adr": 110.0,
        "required_car_parking_spaces": 0,
        "total_of_special_requests": 0,
    },
}

if "form_data" not in st.session_state:
    st.session_state.form_data = PRESETS["Personalizado (Por defecto)"].copy()

st.title("Sistema Inteligente de Predicción de Cancelaciones Hoteleras")
st.caption(
    "Prototipo de Aprendizaje Supervisado (Random Forest) entrenado con 119,390 registros reales "
    "(Antonio, Almeida & Nunes, 2019 — Licencia CC BY 4.0)."
)

modelo = cargar_modelo()
if modelo is None:
    st.error(
        f"No se encontró el modelo entrenado en `{MODEL_PATH}`. "
        "Ejecuta primero `python src/train_and_evaluate.py`."
    )
    st.stop()

tab_simulador, tab_evidencia = st.tabs(
    ["Simulador de Reservas (Entrada -> Salida)", "Métricas y Evidencia Experimental"]
)

with tab_simulador:
    col_preset, col_btn = st.columns([3, 1])
    with col_preset:
        seleccion_preset = st.selectbox(
            "Cargar caso de prueba predefinido (incluye casos límite):",
            options=list(PRESETS.keys()),
        )
    with col_btn:
        st.write("")
        st.write("")
        if st.button("Aplicar Caso", use_container_width=True):
            st.session_state.form_data = PRESETS[seleccion_preset].copy()
            st.rerun()

    fd = st.session_state.form_data

    with st.form("form_prediccion"):
        st.subheader("1. Datos de la Reserva y Estancia")
        c1, c2, c3, c4 = st.columns(4)
        hotel = c1.selectbox(
            "Tipo de Hotel",
            ["City Hotel", "Resort Hotel"],
            index=0 if fd["hotel"] == "City Hotel" else 1,
        )
        lead_time = c2.number_input(
            "Antelación (lead_time días)", min_value=0, max_value=800, value=int(fd["lead_time"])
        )
        adr = c3.number_input(
            "Tarifa Diaria (ADR en EUR)", min_value=0.0, max_value=5500.0, value=float(fd["adr"]), step=5.0
        )
        meses = [
            "January", "February", "March", "April", "May", "June",
            "July", "August", "September", "October", "November", "December",
        ]
        arrival_month = c4.selectbox(
            "Mes de Llegada",
            meses,
            index=meses.index(fd["arrival_date_month"]) if fd["arrival_date_month"] in meses else 6,
        )

        c5, c6, c7, c8 = st.columns(4)
        stays_week = c5.number_input(
            "Noches entre semana", min_value=0, max_value=50, value=int(fd["stays_in_week_nights"])
        )
        stays_weekend = c6.number_input(
            "Noches fin de semana", min_value=0, max_value=20, value=int(fd["stays_in_weekend_nights"])
        )
        adults = c7.number_input("Adultos", min_value=0, max_value=10, value=int(fd["adults"]))
        children = c8.number_input("Niños", min_value=0, max_value=10, value=int(fd["children"]))

        st.subheader("2. Canal, Depósito e Historial del Cliente")
        c9, c10, c11, c12 = st.columns(4)
        deposit_opts = ["No Deposit", "Non Refund", "Refundable"]
        deposit_type = c9.selectbox(
            "Tipo de Depósito",
            deposit_opts,
            index=deposit_opts.index(fd["deposit_type"]) if fd["deposit_type"] in deposit_opts else 0,
        )
        seg_opts = ["Online TA", "Offline TA/TO", "Groups", "Direct", "Corporate", "Complementary", "Aviation"]
        market_segment = c10.selectbox(
            "Segmento de Mercado",
            seg_opts,
            index=seg_opts.index(fd["market_segment"]) if fd["market_segment"] in seg_opts else 0,
        )
        cust_opts = ["Transient", "Transient-Party", "Contract", "Group"]
        customer_type = c11.selectbox(
            "Tipo de Cliente",
            cust_opts,
            index=cust_opts.index(fd["customer_type"]) if fd["customer_type"] in cust_opts else 0,
        )
        country = c12.text_input("País (Código ISO, ej. PRT, GBR, FRA, ESP)", value=str(fd["country"]))

        c13, c14, c15, c16 = st.columns(4)
        prev_cancel = c13.number_input(
            "Cancelaciones previas", min_value=0, max_value=30, value=int(fd["previous_cancellations"])
        )
        prev_ok = c14.number_input(
            "Reservas previas efectivas", min_value=0, max_value=80, value=int(fd["previous_bookings_not_canceled"])
        )
        special_req = c15.number_input(
            "Peticiones especiales", min_value=0, max_value=10, value=int(fd["total_of_special_requests"])
        )
        parking = c16.number_input(
            "Cajones estacionamiento", min_value=0, max_value=5, value=int(fd["required_car_parking_spaces"])
        )

        c17, c18, c19, c20 = st.columns(4)
        is_repeated = c17.selectbox(
            "¿Huésped recurrente?", [0, 1], index=int(fd["is_repeated_guest"]), format_func=lambda x: "Sí (1)" if x == 1 else "No (0)"
        )
        booking_changes = c18.number_input(
            "Cambios en la reserva", min_value=0, max_value=25, value=int(fd["booking_changes"])
        )
        meal_opts = ["BB", "HB", "FB", "SC", "Undefined"]
        meal = c19.selectbox(
            "Plan de Alimentos",
            meal_opts,
            index=meal_opts.index(fd["meal"]) if fd["meal"] in meal_opts else 0,
        )
        room_opts = ["A", "B", "C", "D", "E", "F", "G", "H", "L"]
        reserved_room = c20.selectbox(
            "Habitación Reservada",
            room_opts,
            index=room_opts.index(fd["reserved_room_type"]) if fd["reserved_room_type"] in room_opts else 0,
        )

        enviado = st.form_submit_button("Ejecutar Predicción de Cancelación", type="primary", use_container_width=True)

    if enviado:
        entrada = pd.DataFrame(
            [
                {
                    "hotel": hotel,
                    "lead_time": lead_time,
                    "arrival_date_year": int(fd["arrival_date_year"]),
                    "arrival_date_month": arrival_month,
                    "arrival_date_week_number": int(fd["arrival_date_week_number"]),
                    "arrival_date_day_of_month": int(fd["arrival_date_day_of_month"]),
                    "stays_in_weekend_nights": stays_weekend,
                    "stays_in_week_nights": stays_week,
                    "adults": adults,
                    "children": float(children),
                    "babies": int(fd["babies"]),
                    "meal": meal,
                    "country": country.strip() if country.strip() else "Unknown",
                    "market_segment": market_segment,
                    "distribution_channel": fd["distribution_channel"],
                    "is_repeated_guest": is_repeated,
                    "previous_cancellations": prev_cancel,
                    "previous_bookings_not_canceled": prev_ok,
                    "reserved_room_type": reserved_room,
                    "assigned_room_type": reserved_room,
                    "booking_changes": booking_changes,
                    "deposit_type": deposit_type,
                    "days_in_waiting_list": int(fd["days_in_waiting_list"]),
                    "customer_type": customer_type,
                    "adr": adr,
                    "required_car_parking_spaces": parking,
                    "total_of_special_requests": special_req,
                }
            ]
        )

        prob_cancelar = float(modelo.predict_proba(entrada)[0, 1])
        pred_clase = int(prob_cancelar >= 0.50)

        st.divider()
        st.subheader("Resultado del Sistema Inteligente")
        m1, m2, m3 = st.columns(3)
        m1.metric("Probabilidad de Cancelación", f"{prob_cancelar:.2%}")
        m2.metric(
            "Clasificación Binaria (Umbral 0.50)",
            "CANCELADA (1)" if pred_clase == 1 else "EFECTIVA (0)",
        )

        if prob_cancelar >= 0.70:
            nivel = "ALTO RIESGO"
            accion = (
                "Solicitar garantía/depósito parcial antes del vencimiento de cancelación gratuita "
                "y considerar margen controlado de sobreventa (overbooking)."
            )
            m3.metric("Nivel de Alerta", nivel)
            st.error(f"**Acción Operativa Recomendada:** {accion}")
        elif prob_cancelar >= 0.40:
            nivel = "RIESGO MODERADO"
            accion = (
                "Enviar recordatorio personalizado de confirmación 7 días antes de la llegada "
                "y ofrecer mejora de habitación o servicios adicionales para aumentar el compromiso."
            )
            m3.metric("Nivel de Alerta", nivel)
            st.warning(f"**Acción Operativa Recomendada:** {accion}")
        else:
            nivel = "BAJO RIESGO"
            accion = (
                "Mantener flujo estándar de bienvenida y bloquear disponibilidad confirmada "
                "sin aplicar restricciones adicionales al huésped."
            )
            m3.metric("Nivel de Alerta", nivel)
            st.success(f"**Acción Operativa Recomendada:** {accion}")

with tab_evidencia:
    st.subheader("Comparación Reproducible en Conjunto de Prueba Aislado (Test 20% = 23,878 registros)")
    if os.path.exists(METRICS_PATH):
        df_m = pd.read_csv(METRICS_PATH)
        st.dataframe(df_m, use_container_width=True, hide_index=True)

    g1, g2 = st.columns(2)
    if os.path.exists("outputs/01_comparacion_modelos.png"):
        g1.image("outputs/01_comparacion_modelos.png", caption="Comparación de métricas entre líneas base y Random Forest")
    if os.path.exists("outputs/02_matriz_confusion_rf.png"):
        g2.image("outputs/02_matriz_confusion_rf.png", caption="Matriz de Confusión en Test Set (Random Forest)")

    g3, g4 = st.columns(2)
    if os.path.exists("outputs/03_curvas_roc.png"):
        g3.image("outputs/03_curvas_roc.png", caption="Curvas ROC comparativas (AUC = 0.9487)")
    if os.path.exists("outputs/04_importancia_variables.png"):
        g4.image("outputs/04_importancia_variables.png", caption="Top 15 variables predictoras más influyentes")
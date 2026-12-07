import os
import sys
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    roc_curve,
)

# Permitir importación limpia desde la raíz del proyecto
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.transformers import TopCountryEncoder

# Configuración global de reproducibilidad
RANDOM_STATE = 42
DATA_PATH = os.path.join("data", "hotel_bookings.csv")
MODEL_PATH = os.path.join("models", "modelo_cancelaciones_rf.joblib")
OUTPUT_DIR = "outputs"

# Fuente pública verificada del dataset real (Antonio, Almeida & Nunes, 2019)
DATASET_URL = (
    "https://raw.githubusercontent.com/rfordatascience/tidytuesday/"
    "master/data/2020/2020-02-11/hotels.csv"
)


def preparar_directorios():
    for folder in ["data", "models", OUTPUT_DIR]:
        os.makedirs(folder, exist_ok=True)


def cargar_datos() -> pd.DataFrame:
    if os.path.exists(DATA_PATH):
        print(f"[INFO] Cargando dataset local desde {DATA_PATH}...")
        df = pd.read_csv(DATA_PATH)
    else:
        print("[INFO] Descargando dataset real (Antonio et al., 2019)...")
        df = pd.read_csv(DATASET_URL)
        df.to_csv(DATA_PATH, index=False)
        print(f"[INFO] Dataset guardado localmente en {DATA_PATH}.")
    return df


def limpiar_y_dividir(df: pd.DataFrame):
    # 1. Eliminar variables con fuga de datos (data leakage) y columnas de alta nulidad/ID
    columnas_excluir = [
        "reservation_status",       # Estado final posterior al evento (fuga directa)
        "reservation_status_date",  # Fecha del estado final (fuga directa)
        "agent",                    # ID de intermediario comercial (13.7% nulos)
        "company",                  # ID corporativo (94.3% nulos)
    ]
    df_limpio = df.drop(columns=columnas_excluir).copy()

    # 2. Separar variables predictoras (27) y variable objetivo (is_canceled)
    X = df_limpio.drop(columns=["is_canceled"])
    y = df_limpio["is_canceled"].astype(int)

    # 3. Partición estratificada 80% entrenamiento / 20% prueba ANTES de cualquier ajuste
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )
    print(f"[INFO] Registros totales: {len(df_limpio):,}")
    print(f"[INFO] Train: {len(X_train):,} | Test (aislado): {len(X_test):,}")
    print(f"[INFO] Tasa real de cancelación en Test: {y_test.mean():.2%}\n")
    return X_train, X_test, y_train, y_test


def construir_preprocesador(X_sample: pd.DataFrame) -> ColumnTransformer:
    col_pais = ["country"]
    cols_categoricas = [
        "hotel",
        "arrival_date_month",
        "meal",
        "market_segment",
        "distribution_channel",
        "reserved_room_type",
        "assigned_room_type",
        "deposit_type",
        "customer_type",
    ]
    cols_numericas = [
        c for c in X_sample.columns if c not in cols_categoricas + col_pais
    ]

    num_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    cat_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    country_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
            ("top_k", TopCountryEncoder(top_n=15)),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_pipeline, cols_numericas),
            ("cat", cat_pipeline, cols_categoricas),
            ("country", country_pipeline, col_pais),
        ],
        remainder="drop",
    )
    return preprocessor


def evaluar_modelos(X_train, X_test, y_train, y_test):
    modelos = {
        "Línea Base 1 (Dummy Mayoritario)": DummyClassifier(
            strategy="most_frequent", random_state=RANDOM_STATE
        ),
        "Línea Base 2 (Regresión Logística)": LogisticRegression(
            max_iter=1000, random_state=RANDOM_STATE
        ),
        "Modelo Principal (Random Forest)": RandomForestClassifier(
            n_estimators=200,
            max_depth=20,
            min_samples_split=5,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    resultados = []
    pipelines_entrenados = {}
    curvas_roc = {}

    for nombre, estimador in modelos.items():
        print(f"--- Evaluando: {nombre} ---")
        pipe = Pipeline(
            steps=[
                ("preprocessor", construir_preprocesador(X_train)),
                ("classifier", estimador),
            ]
        )

        # Validación cruzada en Train (5 folds)
        cv_scores = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=cv,
            scoring=["f1", "roc_auc"],
            n_jobs=-1,
        )

        # Ajuste final en todo X_train y evaluación en X_test aislado
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        auc = roc_auc_score(y_test, y_prob)

        resultados.append(
            {
                "Modelo": nombre,
                "CV_F1_Media": round(cv_scores["test_f1"].mean(), 4),
                "CV_AUC_Media": round(cv_scores["test_roc_auc"].mean(), 4),
                "Test_Accuracy": round(acc, 4),
                "Test_Precision": round(prec, 4),
                "Test_Recall": round(rec, 4),
                "Test_F1_Score": round(f1, 4),
                "Test_ROC_AUC": round(auc, 4),
            }
        )

        pipelines_entrenados[nombre] = pipe
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        curvas_roc[nombre] = (fpr, tpr, auc)

        print(
            f"Test -> Accuracy: {acc:.4f} | Precision: {prec:.4f} | "
            f"Recall: {rec:.4f} | F1: {f1:.4f} | ROC-AUC: {auc:.4f}\n"
        )

    df_resultados = pd.DataFrame(resultados)
    df_resultados.to_csv(os.path.join(OUTPUT_DIR, "metricas_modelos.csv"), index=False)
    print("=== TABLA COMPARATIVA FINAL (CONJUNTO TEST 20%) ===")
    print(df_resultados.to_string(index=False))
    print()

    return df_resultados, pipelines_entrenados, curvas_roc


def generar_graficas(df_resultados, pipe_rf, X_test, y_test, curvas_roc):
    sns.set_theme(style="whitegrid")

    # 1. Comparación de métricas entre modelos
    metricas_plot = df_resultados.melt(
        id_vars="Modelo",
        value_vars=["Test_Accuracy", "Test_Precision", "Test_Recall", "Test_F1_Score", "Test_ROC_AUC"],
        var_name="Métrica",
        value_name="Valor",
    )
    plt.figure(figsize=(11, 6))
    ax = sns.barplot(data=metricas_plot, x="Métrica", y="Valor", hue="Modelo")
    plt.title("Comparación de Desempeño en Conjunto de Prueba (Test 20%)", fontsize=13, fontweight="bold")
    plt.ylim(0, 1.08)
    plt.ylabel("Puntuación")
    plt.xlabel("")
    plt.legend(loc="lower right")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", fontsize=8, padding=2)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "01_comparacion_modelos.png"), dpi=300)
    plt.close()

    # 2. Matriz de confusión del modelo principal (Random Forest)
    y_pred_rf = pipe_rf.predict(X_test)
    cm = confusion_matrix(y_test, y_pred_rf)
    cm_norm = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]

    etiquetas = np.asarray(
        [
            [f"{cm[i, j]:,}\n({cm_norm[i, j]:.1%})" for j in range(2)]
            for i in range(2)
        ]
    )

    plt.figure(figsize=(7, 5.5))
    sns.heatmap(
        cm,
        annot=etiquetas,
        fmt="",
        cmap="Blues",
        cbar=False,
        xticklabels=["No Cancelada (0)", "Cancelada (1)"],
        yticklabels=["No Cancelada (0)", "Cancelada (1)"],
    )
    plt.title("Matriz de Confusión - Random Forest (Test Set)", fontsize=13, fontweight="bold")
    plt.xlabel("Predicción del Modelo")
    plt.ylabel("Valor Real")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "02_matriz_confusion_rf.png"), dpi=300)
    plt.close()

    # 3. Curvas ROC comparativas
    plt.figure(figsize=(8, 6))
    for nombre, (fpr, tpr, auc) in curvas_roc.items():
        plt.plot(fpr, tpr, lw=2, label=f"{nombre} (AUC = {auc:.4f})")
    plt.plot([0, 1], [0, 1], "k--", lw=1, label="Azar (AUC = 0.5000)")
    plt.title("Curvas ROC en Conjunto de Prueba", fontsize=13, fontweight="bold")
    plt.xlabel("Tasa de Falsos Positivos (FPR)")
    plt.ylabel("Tasa de Verdaderos Positivos (TPR / Recall)")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "03_curvas_roc.png"), dpi=300)
    plt.close()

    # 4. Top 15 variables más importantes (Random Forest)
    feature_names = pipe_rf.named_steps["preprocessor"].get_feature_names_out()
    importances = pipe_rf.named_steps["classifier"].feature_importances_
    df_imp = (
        pd.DataFrame({"Variable": feature_names, "Importancia": importances})
        .sort_values("Importancia", ascending=False)
        .head(15)
    )
    df_imp["Variable"] = (
        df_imp["Variable"]
        .str.replace("num__", "", regex=False)
        .str.replace("cat__", "", regex=False)
        .str.replace("country__", "", regex=False)
    )

    plt.figure(figsize=(10, 6))
    sns.barplot(data=df_imp, x="Importancia", y="Variable", palette="viridis", hue="Variable", legend=False)
    plt.title("Top 15 Variables Predictoras Más Importantes (Random Forest)", fontsize=13, fontweight="bold")
    plt.xlabel("Importancia Relativa (Reducción de Impureza Gini)")
    plt.ylabel("Variable")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "04_importancia_variables.png"), dpi=300)
    plt.close()

    print("\n=== REPORTE DE CLASIFICACIÓN DETALLADO (RANDOM FOREST) ===")
    print(classification_report(y_test, y_pred_rf, target_names=["Efectiva (0)", "Cancelada (1)"]))


def ejecutar_casos_prueba(pipe_rf):
    """
    Evalúa 4 casos representativos (2 estándar y 2 casos límite)
    para validar el comportamiento lógico y operativo del prototipo.
    """
    base_reserva = {
        "hotel": "City Hotel",
        "lead_time": 45,
        "arrival_date_year": 2017,
        "arrival_date_month": "July",
        "arrival_date_week_number": 28,
        "arrival_date_day_of_month": 15,
        "stays_in_weekend_nights": 1,
        "stays_in_week_nights": 2,
        "adults": 2,
        "children": 0.0,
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
    }

    casos = [
        {
            "descripcion": "Caso 1 (Estándar - Alto Riesgo): Alta antelación, sin depósito, historial previo de cancelación y 0 peticiones.",
            "datos": {
                **base_reserva,
                "hotel": "City Hotel",
                "lead_time": 240,
                "deposit_type": "No Deposit",
                "previous_cancellations": 1,
                "total_of_special_requests": 0,
                "adr": 135.0,
            },
        },
        {
            "descripcion": "Caso 2 (Estándar - Bajo Riesgo): Huésped recurrente en Resort, poca antelación, estacionamiento y 2 peticiones.",
            "datos": {
                **base_reserva,
                "hotel": "Resort Hotel",
                "lead_time": 12,
                "is_repeated_guest": 1,
                "previous_bookings_not_canceled": 2,
                "required_car_parking_spaces": 1,
                "total_of_special_requests": 2,
                "adr": 95.0,
            },
        },
        {
            "descripcion": "Caso 3 (Caso Límite - Atípico): Reserva mismo día (lead_time=0), tarifa extrema (450 EUR), país desconocido y 4 cambios.",
            "datos": {
                **base_reserva,
                "lead_time": 0,
                "adr": 450.0,
                "country": "Unknown",
                "adults": 0,
                "children": 2.0,
                "booking_changes": 4,
            },
        },
        {
            "descripcion": "Caso 4 (Caso Límite - Política Non Refund): Reserva grupal con 320 días de antelación y depósito no reembolsable.",
            "datos": {
                **base_reserva,
                "lead_time": 320,
                "market_segment": "Groups",
                "deposit_type": "Non Refund",
                "customer_type": "Transient-Party",
                "total_of_special_requests": 0,
            },
        },
    ]

    print("=== VALIDACIÓN DE CASOS REPRESENTATIVOS Y CASOS LÍMITE ===")
    for idx, caso in enumerate(casos, start=1):
        df_caso = pd.DataFrame([caso["datos"]])
        prob_cancelar = pipe_rf.predict_proba(df_caso)[0, 1]
        pred = int(prob_cancelar >= 0.50)
        etiqueta = "CANCELADA (1)" if pred == 1 else "EFECTIVA (0)"
        print(f"\n[Prueba {idx}] {caso['descripcion']}")
        print(f" -> Probabilidad de cancelación: {prob_cancelar:.2%} | Predicción: {etiqueta}")


if __name__ == "__main__":
    preparar_directorios()
    df_raw = cargar_datos()
    X_train, X_test, y_train, y_test = limpiar_y_dividir(df_raw)
    df_metricas, pipelines, curvas = evaluar_modelos(X_train, X_test, y_train, y_test)

    modelo_ganador = pipelines["Modelo Principal (Random Forest)"]
    generar_graficas(df_metricas, modelo_ganador, X_test, y_test, curvas)

    joblib.dump(modelo_ganador, MODEL_PATH)
    print(f"\n[INFO] Pipeline completo serializado en: {MODEL_PATH}")

    ejecutar_casos_prueba(modelo_ganador)
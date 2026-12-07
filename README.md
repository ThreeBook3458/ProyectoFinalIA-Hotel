# Sistema Inteligente de Predicción de Cancelaciones de Reservas Hoteleras

**Autor:** Aaron Huerta Rodriguez  
**Asignatura:** Fundamentos de Inteligencia Artificial  
**Paradigma:** Aprendizaje Supervisado — Clasificación Binaria (`RandomForestClassifier`)  
**Entorno:** Python 3.10+ · Scikit-Learn · Pandas · Streamlit  
**Licencia de Datos:** Creative Commons Attribution 4.0 International (CC BY 4.0)

---

## 1. Resumen Ejecutivo y Planteamiento del Problema

### Contexto Operativo
En la industria hotelera, las cancelaciones de última hora y las inasistencias (*no-shows*) provocan habitaciones vacías no comercializadas, pérdida directa de ingresos y desajustes en la planificación de personal e insumos. Sin embargo, aplicar políticas restrictivas de cobro anticipado o sobreventa (*overbooking*) de forma indiscriminada deteriora la satisfacción del huésped y genera costos elevados por reubicación cuando la ocupación supera la capacidad real.

### Usuario Beneficiario
**Gerentes de Operaciones y Analistas de *Revenue Management* hotelero**, quienes requieren estimar la probabilidad de cancelación en el momento en que se registra una reserva (o antes de que expire su ventana de cancelación gratuita) para ejecutar acciones preventivas diferenciadas según el nivel de riesgo.

### Objetivo Medible y Cumplimiento
Desarrollar, validar y desplegar un prototipo de clasificación binaria que prediga si una reserva será cancelada (`is_canceled = 1`) utilizando exclusivamente información disponible antes del *check-in*, cumpliendo los siguientes umbrales cuantitativos sobre un conjunto de prueba independiente (20%):

| Criterio de Éxito | Meta Establecida | Resultado Obtenido | Estado |
| :--- | :---: | :---: | :---: |
| Superar a Regresión Logística en F1-Score | Mejora sustancial sobre línea base | **+8.40 pp** (`0.8127` vs `0.7287`) | Cumplido |
| Superar a Regresión Logística en ROC-AUC | ≥ +0.0500 | **+0.0540** (`0.9487` vs `0.8947`) | Cumplido |
| Desempeño discriminativo global (ROC-AUC) | ≥ 0.8800 | **`0.9487`** | Superado |

---

## 2. Arquitectura del Sistema y Flujo de Procesamiento

El sistema está desacoplado en dos etapas: un **pipeline de entrenamiento y evaluación reproducible** (`src/`) que serializa el flujo completo de preprocesamiento e inferencia, y una **interfaz interactiva de decisión operativa** (`app.py`).

```text
┌────────────────────────────┐
│  data/hotel_bookings.csv   │  119,390 registros reales (Antonio et al., 2019)
└─────────────┬──────────────┘
              ▼
┌────────────────────────────┐
│ Limpieza Anti-Data Leakage │  Exclusión de reservation_status, reservation_status_date,
└─────────────┬──────────────┘  agent y company (27 variables predictoras + 1 objetivo)
              ▼
┌────────────────────────────┐
│  Partición Estratificada   │  Train: 80% (95,512 reg.) | Test Aislado: 20% (23,878 reg.)
│     (random_state=42)      │  Proporción de clase positiva preservada: 37.04%
└─────────────┬──────────────┘
              ▼
┌────────────────────────────┐
│     ColumnTransformer      │  • Numéricas (17): SimpleImputer(median) + StandardScaler
│  (Ajustado solo en Train)  │  • Categóricas (9): SimpleImputer('Unknown') + OneHotEncoder
│                            │  • País (1): TopCountryEncoder(top_n=15) + OneHotEncoder
└─────────────┬──────────────┘
              ▼
┌────────────────────────────┐
│   RandomForestClassifier   │  200 árboles, max_depth=20, min_samples_split=5
│   (Validación CV 5-Fold)   │  Serializado en models/modelo_cancelaciones_rf.joblib
└─────────────┬──────────────┘
              ▼
┌────────────────────────────┐
│ Prototipo Streamlit (app)  │  Entrada manual o casos predefinidos -> Probabilidad,
└────────────────────────────┘  clasificación binaria y acción recomendada de negocio
```

---

## 3. Estructura del Repositorio

```text
ProyectoFinalIA-Hotel/
├── app.py                              # Prototipo web interactivo (simulador + tablero de métricas)
├── requirements.txt                    # Dependencias exactas con versiones mínimas
├── README.md                           # Documentación técnica y guía de reproducibilidad
├── data/
│   └── hotel_bookings.csv              # Dataset real descargado automáticamente en la primera ejecución
├── models/
│   └── modelo_cancelaciones_rf.joblib  # Pipeline completo serializado (preprocesador + clasificador)
├── outputs/
│   ├── metricas_modelos.csv            # Tabla comparativa exportada en formato tabular
│   ├── 01_comparacion_modelos.png      # Gráfico de barras comparativo (5 métricas)
│   ├── 02_matriz_confusion_rf.png      # Matriz de confusión absoluta y porcentual en Test
│   ├── 03_curvas_roc.png               # Curvas ROC y cálculo de área bajo la curva (AUC)
│   └── 04_importancia_variables.png    # Ranking Top-15 de variables por impureza de Gini
└── src/
    ├── __init__.py                     # Inicializador de paquete Python
    ├── transformers.py                 # Transformador personalizado TopCountryEncoder sin fuga de datos
    └── train_and_evaluate.py           # Script maestro de descarga, entrenamiento, CV, gráficas y pruebas
```

---

## 4. Datos, Privacidad y Diccionario de Variables

### Procedencia y Licencia
* **Fuente:** Antonio, N., Almeida, A., & Nunes, L. (2019). *Hotel booking demand datasets*. Data in Brief, 22, 41–49. Elsevier.
* **Cobertura:** 119,390 reservas reales operadas entre julio de 2015 y agosto de 2017 en dos propiedades de Portugal: un hotel urbano en Lisboa (`City Hotel`, 79,330 registros) y un complejo turístico en el Algarve (`Resort Hotel`, 40,060 registros).
* **Permisos:** Distribuido bajo licencia abierta **CC BY 4.0**, autorizando su uso y análisis académico con atribución a los autores.

### Calidad, Privacidad y Prevención de Fuga de Datos (*Data Leakage*)
* **Anonimización:** El dataset original carece de datos personales identificables (nombres, correos, teléfonos o tarjetas).
* **Prevención de fuga de información:** Se eliminan `reservation_status` y `reservation_status_date` porque registran el desenlace posterior al evento (`Check-Out`, `Canceled`, `No-Show`) y filtrarían directamente la etiqueta objetivo.
* **Depuración de identificadores:** Se excluyen `company` (94.3% de valores nulos) y `agent` (13.7% de valores nulos) para evitar sesgos de trazabilidad comercial.
* **Conservación de reservas múltiples:** No se eliminan filas duplicadas porque en la operación hotelera corresponden a reservas simultáneas de múltiples habitaciones realizadas en una misma fecha.

### Resumen del Diccionario de Variables (27 Predictoras + 1 Objetivo)

| Grupo | Variables Incluidas | Descripción y Tratamiento en Pipeline |
| :--- | :--- | :--- |
| **Objetivo (1)** | `is_canceled` | Binaria (`1` = Cancelada [37.04%], `0` = Efectiva [62.96%]). |
| **Temporales (6)** | `lead_time`, `arrival_date_year`, `arrival_date_month`, `arrival_date_week_number`, `arrival_date_day_of_month`, `days_in_waiting_list` | Antelación en días, calendario de llegada y días en lista de espera. Escalado estándar en numéricas y *One-Hot* en mes. |
| **Estancia y Huéspedes (5)** | `stays_in_weekend_nights`, `stays_in_week_nights`, `adults`, `children`, `babies` | Composición del grupo y duración de estancia. `children` (4 nulos) se imputa con mediana (`0`) dentro del pipeline. |
| **Comerciales y Tarifa (6)** | `hotel`, `meal`, `market_segment`, `distribution_channel`, `deposit_type`, `customer_type`, `adr` | Tipo de hotel, plan alimenticio, canal, política de depósito (`No Deposit`, `Non Refund`, `Refundable`), tipo de contrato y tarifa diaria promedio (`adr` en EUR). |
| **Historial y Compromiso (8)** | `is_repeated_guest`, `previous_cancellations`, `previous_bookings_not_canceled`, `reserved_room_type`, `assigned_room_type`, `booking_changes`, `required_car_parking_spaces`, `total_of_special_requests` | Indicadores de fidelidad, historial previo de cumplimiento y señales de intención de viaje (estacionamiento, peticiones especiales). |
| **Geográfica (1)** | `country` | Código ISO de origen (488 nulos imputados como `'Unknown'`). `TopCountryEncoder(top_n=15)` aprende los 15 países más frecuentes únicamente en `X_train` y agrupa el resto como `'Other'`. |

---

## 5. Metodología y Justificación Técnica

1. **Justificación del Paradigma:** Se selecciona **Aprendizaje Supervisado (Clasificación Binaria)** al disponer de 119,390 registros históricos etiquetados. Para datos tabulares heterogéneos con fuertes interacciones no lineales (por ejemplo, combinaciones entre `lead_time`, `deposit_type` y `total_of_special_requests`), los ensambles basados en árboles (*Random Forest*) ofrecen superior capacidad discriminativa, robustez frente a valores extremos en `adr` y transparencia mediante importancia de variables, evitando la complejidad computacional injustificada de redes neuronales profundas.
2. **Estrategia de Comparación (Líneas Base):**
   * **Línea Base 1 (`DummyClassifier`):** Predice siempre la clase mayoritaria (`0`), fijando el piso mínimo de referencia (`62.96%` de exactitud y `0.00` en F1).
   * **Línea Base 2 (`LogisticRegression`):** Modelo lineal regularizado (`max_iter=1000`) que evalúa hasta dónde es separable el problema mediante fronteras lineales.
   * **Modelo Principal (`RandomForestClassifier`):** Ensamble de 200 árboles de decisión (`max_depth=20`, `min_samples_split=5`, `random_state=42`) que captura interacciones no lineales entre variables.
3. **Protocolo de Validación:** Partición estratificada `80% Train` (95,512 registros) / `20% Test` (23,878 registros) antes de calcular medianas, medias, desviaciones estándar o frecuencias de países. Se ejecuta validación cruzada estratificada de **5 particiones (*5-Fold Stratified CV*)** sobre el conjunto de entrenamiento para verificar estabilidad antes de evaluar una única vez sobre el conjunto de prueba aislado.

---

## 6. Resultados Experimentales y Evidencia Visual

### Tabla Comparativa de Modelos (Validación Cruzada vs. Conjunto Test 20%)

| Modelo | CV F1 (5-Fold) | CV ROC-AUC | Test Accuracy | Test Precision | Test Recall | Test F1-Score | Test ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Línea Base 1 (Dummy Mayoritario) | 0.0000 | 0.5000 | 0.6296 | 0.0000 | 0.0000 | 0.0000 | 0.5000 |
| Línea Base 2 (Regresión Logística) | 0.7263 | 0.8962 | 0.8180 | 0.8136 | 0.6598 | 0.7287 | 0.8947 |
| **Modelo Principal (Random Forest)** | **0.8139** | **0.9471** | **0.8717** | **0.8849** | **0.7515** | **0.8127** | **0.9487** |

### Desglose por Clase en Conjunto de Prueba (`Random Forest` — 23,878 registros)

| Clase | Precision | Recall | F1-Score | Soporte (Registros Reales) |
| :--- | :---: | :---: | :---: | :---: |
| **Reserva Efectiva (`0`)** | 0.87 | 0.94 | 0.90 | 15,033 |
| **Reserva Cancelada (`1`)** | 0.88 | 0.75 | 0.81 | 8,845 |
| **Promedio Ponderado / Global** | **0.87** | **0.87** | **0.87** | **23,878** |

### Evidencia Gráfica Generada (`outputs/`)

| Comparación de Métricas | Matriz de Confusión (Random Forest) |
| :---: | :---: |
| ![Comparación de Modelos](outputs/01_comparacion_modelos.png) | ![Matriz de Confusión](outputs/02_matriz_confusion_rf.png) |
| **Curvas ROC Comparativas** | **Top 15 Variables Más Importantes** |
| ![Curvas ROC](outputs/03_curvas_roc.png) | ![Importancia de Variables](outputs/04_importancia_variables.png) |

---

## 7. Validación Funcional: Casos Representativos y Casos Límite

El script `train_and_evaluate.py` y el simulador `app.py` incluyen 4 escenarios de prueba verificados para auditar el comportamiento del modelo ante perfiles estándar y extremos:

| Caso de Prueba | Perfil de Entrada | Prob. Cancelación | Predicción | Interpretación Operativa |
| :--- | :--- | :---: | :---: | :--- |
| **Prueba 1** (Estándar - Alto Riesgo) | `City Hotel`, `lead_time=240`, `No Deposit`, `previous_cancellations=1`, `0` peticiones, `ADR=135 €` | **87.26%** | `CANCELADA (1)` | Combinación crítica de alta antelación, falta de garantía financiera e historial previo de cancelación. |
| **Prueba 2** (Estándar - Bajo Riesgo) | `Resort Hotel`, `lead_time=12`, huésped recurrente (`1`), `2` reservas previas efectivas, estacionamiento (`1`), `2` peticiones | **2.71%** | `EFECTIVA (0)` | Alta intención de estancia respaldada por fidelidad comprobada, corta antelación y requerimientos logísticos. |
| **Prueba 3** (Caso Límite - Atípico Mismo Día) | `lead_time=0`, `ADR=450 €` (tarifa extrema), `country='Unknown'`, `adults=0, children=2`, `4` cambios | **16.55%** | `EFECTIVA (0)` | A pesar de valores atípicos en tarifa y composición, las reservas realizadas el mismo día (`lead_time=0`) tienen baja tasa de cancelación. |
| **Prueba 4** (Caso Límite - Grupo `Non Refund`) | `Groups`, `lead_time=320`, `deposit_type='Non Refund'`, `Transient-Party`, `0` peticiones | **90.30%** | `CANCELADA (1)` | Captura una anomalía real del sector hotelero portugués: bloqueos grupales a muy largo plazo registrados bajo `Non Refund` que se cancelan en bloque antes del cierre. |

---

## 8. Instalación y Guía de Ejecución

### Requisitos Previos
* Python **3.10** o superior instalado en el sistema.
* Conexión a internet únicamente durante la primera ejecución para descargar `hotel_bookings.csv` (16.8 MB).

### Pasos de Reproducción

1. **Ubicarse en la carpeta raíz del proyecto:**
   ```bash
   cd "D:\Universidad\Fundamenos de IA\ProyectoFinalIA-Hotel"
   ```

2. **Crear y activar un entorno virtual (recomendado):**
   ```bash
   python -m venv .venv
   # En Windows (PowerShell):
   .venv\Scripts\Activate.ps1
   # En Linux / macOS:
   source .venv/bin/activate
   ```

3. **Instalar las dependencias exactas:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Ejecutar el entrenamiento, validación cruzada, generación de gráficas y casos de prueba:**
   ```bash
   python src/train_and_evaluate.py
   ```
   *Salida esperada:* Descarga de `data/hotel_bookings.csv`, impresión de métricas en consola, exportación de los 4 gráficos en `outputs/` y serialización del modelo en `models/modelo_cancelaciones_rf.joblib`.

5. **Iniciar el prototipo interactivo en Streamlit:**
   ```bash
   streamlit run app.py
   ```
   *Salida esperada:* Apertura automática en el navegador local (`http://localhost:8501`) con el simulador de reservas en tiempo real y el tablero de evidencia experimental.

---

## 9. Análisis de Errores, Limitaciones, Ética y Mitigación

* **Análisis de Errores (Falsos Positivos vs. Falsos Negativos):**
  * **Falsos Negativos (`2,198` casos, 24.85% de las cancelaciones reales):** Ocurren principalmente en reservas con `lead_time` corto y sin historial previo que se cancelan por imprevistos externos (clima, vuelos, enfermedad) no observables en los datos de reserva.
  * **Falsos Positivos (`846` casos, 5.63% de las reservas efectivas):** Reservas legítimas marcadas como riesgo alto por tener mucha antelación (`lead_time > 200`) y `No Deposit`.
* **Riesgos Éticos y Sesgos:**
  * **Sesgo de Origen Geográfico (`country`):** El dataset refleja turismo europeo hacia Portugal (2015–2017). Usar la nacionalidad del cliente para aplicar penalizaciones automáticas podría generar discriminación comercial. *Mitigación:* Agrupación de países minoritarios en `'Other'` mediante `TopCountryEncoder` y prohibición de usar el país como criterio único para negar servicio.
  * **Deriva Temporal (*Concept Drift*):** Los hábitos de reserva posteriores a 2017 y cambios macroeconómicos modifican las tasas base de cancelación. *Mitigación:* Reentrenamiento trimestral con datos operativos recientes del establecimiento.
  * **Supervisión Humana (*Human-in-the-Loop*):** El sistema actúa como herramienta de apoyo a la decisión (sugiriendo recordatorios de cortesía o garantías flexibles), nunca como ejecutor automático de cancelaciones unilaterales ni sobreventa agresiva sin respaldo humano.

---

## 10. Declaración de Uso de Herramientas Generativas y Referencias

### Declaración de Transparencia
De conformidad con las normas académicas del curso, se declara que se utilizaron herramientas de Inteligencia Artificial Generativa como apoyo para la estructuración modular del código en Python, la redacción técnica de la documentación y la verificación de buenas prácticas contra fuga de datos (*data leakage*). Todos los algoritmos, hiperparámetros, métricas, gráficas y casos de prueba fueron ejecutados localmente, auditados de forma independiente sobre el conjunto de prueba aislado (23,878 registros) y verificados contra la literatura de referencia.

### Referencia Bibliográfica
* Antonio, N., Almeida, A., & Nunes, L. (2019). *Hotel booking demand datasets*. Data in Brief, 22, 41–49. [https://doi.org/10.1016/j.dib.2018.11.126](https://doi.org/10.1016/j.dib.2018.11.126)
# 🧠 Alpaca ML Weekly Lab — Plataforma de Machine Learning, Pruebas Semanales Aleatorias y Trading Simulado

Plataforma integral de **Machine Learning aplicado a inversión semanal con dinero 100% simulado (Alpaca Paper Trading)** en **Python y SQL (SQLite)**.

El proyecto ejecuta de forma estructurada **1 prueba experimental por semana (Lunes a Viernes, 5 días)** realizando compras aleatorias sobre un universo curado de **40 acciones populares y ETFs líquidos de EE. UU.** (presupuesto de **10.000 $ por prueba**, **máximo 5 activos**), gestionando su **venta automática** mediante un modelo supervisado calibrado (`ExitTimingModel`), **continuando la vigilancia post-venta** de cada acción para auditar si la venta se ejecutó en el momento acertado, y generando el **resumen clasificado de inversión para la siguiente semana** aprendiendo tanto de eventos pasados como de expectativas futuras.

---

## 🚀 Inicio Rápido (Doble Clic o Comando Único)

### En Windows (sin abrir terminal)
- Haz doble clic en **`iniciar_dashboard.bat`** para abrir directamente el Dashboard interactivo en tu navegador (`http://localhost:8501`).
- Haz doble clic en **`actualizar_y_enviar_resumen.bat`** para ejecutar el ciclo de vigilancia/auto-venta ML en Alpaca Paper, actualizar los informes y enviar el resumen Top 5 por correo.

### 1. Arrancar el Dashboard Web Interactivo desde terminal
```bash
python run.py
```
*(O directamente: `streamlit run src/dashboard/app.py` -> disponible en `http://localhost:8501`).*

### 2. Ejecutar Ciclo Automático de Vigilancia, Venta ML y Post-Venta (CLI / Tarea Programada)
```bash
python run.py --monitor
```

### 3. Enviar por Correo Electrónico el Resumen con las 5 Acciones para Comprar (EE. UU. $ + Europa €)
```bash
python run.py --send-email
```
*(Opcionalmente indicando destinatario: `python run.py --send-email --email-to tu_correo@gmail.com`).*

### 4. Inicialización Completa (Sincronización IEX + Europa € + Walk-Forward + Modelos ML + Prueba Paper)
```bash
python run.py --bootstrap
```

---

## 📋 Características Principales del Sistema de Machine Learning

1. **Compras Semanales Aleatorias Controladas (Exploración sin Sesgo):**
   - **Universo:** 40 activos populares estadounidenses (26 acciones líderes como `AAPL`, `MSFT`, `NVDA`, `AMZN`, `GOOGL`, `META`, `TSLA`, `LLY`, `JPM`, `PLTR`, `CRM`, `WMT`, `TTWO` y 14 ETFs de referencia como `SPY`, `QQQ`, `DIA`, `IWM`, `VTI`, `XLK`, `XLF`, `XLE`, `SMH`, `GLD`, `TLT`).
   - **Reglas estrictas:** **10.000 $ USD simulados por prueba**, **máximo 5 acciones o ETFs**, **1 prueba oficial por semana ISO** con ventana de **5 días (Lunes a Viernes)**.
   - **Operativa en Alpaca Paper Trading:** Envía órdenes reales de prueba (`paper=True` forzado y guardia de seguridad que bloquea cualquier endpoint de dinero real) sobre la cuenta Paper de Alpaca.

2. **Venta Automática Guiada por Machine Learning (`ExitTimingModel`):**
   - Evalúa día a día cada posición abierta combinando la probabilidad calibrada de techo/reversión semanal (`EXIT_TIMING_CLF`) con umbrales adaptativos normalizados por volatilidad (`ATR 14`), bloqueo dinámico de beneficios (*Trailing Profit Lock*) y cierre obligatorio al final del viernes.
   - Registra fecha, precio, motivo exacto de salida, probabilidad ML e identificador de orden en Alpaca Paper.

3. **Vigilancia Continua Post-Venta (`¿Fue el momento acertado?`):**
   - Tras vender una acción (por ejemplo, un martes o miércoles), el motor **no deja de seguirla**: continúa registrando sus cotizaciones durante el resto de la semana (`POST_SALE_WEEK`) y en las **+5 sesiones bursátiles posteriores** (`POST_TRIAL_WATCH`).
   - Calcula métricas objetivas de auditoría (*hindsight*):
     - **Alpha frente al cierre del viernes (`vs_friday_diff_usd`):** Cuánto dinero extra ganó o ahorró la venta anticipada frente a mantener hasta el viernes.
     - **Caída evitada (`avoided_drawdown_pct`)** y **subida perdida (`missed_upside_pct`)** tras vender.
     - **Eficiencia en el rango semanal (`exit_efficiency_pct`, 0–100%).**
     - **Veredicto automático:** `ACERTADO_OPTIMO`, `ACERTADO_PROTECCION`, `PREMATURO` o `TARDIO`.

4. **Recomendador Transatlántico para la Siguiente Semana (EE. UU. `$` + Mercados Europeos `€`) y Envío por Correo:**
   - **Mercados Europeos en Euros (`€`) incorporados al proceso ML:** Evalúa junto a los 40 activos de EE. UU. una selección de **16 acciones líderes y ETFs europeos en euros (`€`)** de Madrid (`.MC`), Fráncfort (`.DE`), París (`.PA`), Ámsterdam (`.AS`) y Milán (`.MI`) vía Yahoo Finance + tipo de cambio `EUR/USD` (aunque no coticen en Alpaca Paper).
   - **Aprendizaje de Eventos Pasados (45%) + Expectativas Futuras (55%):** Fuerza relativa frente al S&P 500 (`$`) o STOXX Europe 600 (`€`), memoria de pruebas previas, predicciones ML a 5 días y consenso de analistas.
   - **Top 5 Acciones para Comprar y Despacho por Email (`src/notifications/email_sender.py`):** Genera y envía un correo HTML estilizado (vía Gmail OAuth CLI o SMTP `.env`) con las **5 acciones que deberías comprar**, sus cotizaciones e importes en **`€`** y `$`, niveles *Take-Profit / Stop-Loss* y radar europeo.

5. **Dashboard Cómodo (Conjunto y Por Prueba) + Exportaciones Listas para Revisar:**
   - **6 vistas interactivas en Streamlit:**
     1. `🌐 Visión Conjunto (Todas las Pruebas)`
     2. `🔬 Detalle por Prueba & Vigilancia` (con gráfico continuo `Tenencia -> Venta ML -> Vigilancia Post-Venta`)
     3. `🔮 Invertir Próxima Semana (IA)`
     4. `🧠 Modelos ML y Métricas` (comparativa cronológica Train/Val/Test, IC 95% Bootstrap, matrices de confusión, slices e importancia de variables)
     5. `⚡ Alpaca Paper & Exportación`
     6. `📈 Gráfico Técnico por Activo`
   - **Informes multi-formato autogenerados en `reports/` y descargables en 1 clic:**
     - `reports/historial_pruebas_ml.xlsx` (libro Excel con 5 hojas formateadas)
     - `reports/resumen_proxima_semana.md` (informe ejecutivo legible al instante)
     - `reports/informe_ejecutivo_ml.pdf` (documento PDF apaisado formal)
     - `reports/operaciones_y_vigilancia.csv` (CSV con BOM `UTF-8-sig` compatible con Excel en español)
   - **Cuaderno Narrativo de Ciencia de Datos:** `notebooks/ml_weekly_trading_story.ipynb`.

---

## ⚙️ Configuración de Credenciales (`.env`)

El sistema lee automáticamente las credenciales de la cuenta de prueba **Alpaca Paper Trading** desde `.env` en la raíz del proyecto (sin exponer jamás claves en código ni logs):

```env
API_KEY=tu_api_key_paper_de_alpaca
SECRET_KEY=tu_secret_key_paper_de_alpaca
ENDPOINT=https://paper-api.alpaca.markets/v2
```

> **Seguridad Paper-Only:** `AlpacaPaperBroker` fuerza `paper=True` y lanza `PermissionError` si detecta un endpoint de producción real (`api.alpaca.markets`), garantizando que **únicamente se utiliza dinero simulado**. Si no hay red o `.env`, la plataforma opera de forma resiliente sobre la caché local SQLite (`data/portfolio.db`).

---

## 🧪 Suite de Pruebas Automatizadas (100% Offline)

Para ejecutar toda la suite de validación unitaria, de integración ML, vigilancia post-venta, exportaciones y renderizado headless del Dashboard sin conexión a red:

```bash
.\.venv\Scripts\python.exe -m pytest -v
```

---

## 📁 Estructura del Proyecto

```
alpaca-market/
├── data/
│   ├── portfolio.db                  # Base de datos SQLite (precios IEX, pruebas ML, vigilancia, recomendaciones)
│   └── models/
│       └── ml_trading_bundle.joblib  # Modelos ML entrenados y calibrados
├── notebooks/
│   └── ml_weekly_trading_story.ipynb # Historia analítica completa de datos y modelos ML
├── reports/
│   ├── resumen_proxima_semana.md     # Resumen ejecutivo y Top 5 para la siguiente semana
│   ├── historial_pruebas_ml.xlsx     # Libro Excel completo (5 pestañas)
│   ├── informe_ejecutivo_ml.pdf      # Informe PDF ejecutivo
│   └── operaciones_y_vigilancia.csv  # Detalle CSV UTF-8-sig de compras, ventas y post-venta
├── scripts/
│   ├── run_weekly_cycle.py           # CLI de bootstrap, monitorización diaria y exportación
│   └── generate_ml_notebook.py       # Generador y ejecutor reproducible del notebook ML
├── src/
│   ├── dashboard/
│   │   ├── app.py                    # Aplicación principal Streamlit del Laboratorio ML
│   │   └── views/                    # Vistas: ml_aggregate, ml_trial_detail, ml_next_week, ml_models_lab, ml_operations, history
│   ├── db/
│   │   ├── schema.py                 # Esquema relacional SQLite (11 tablas: mercado + laboratorio ML)
│   │   ├── repository.py             # Persistencia base de precios e incrementalidad
│   │   └── ml_repository.py          # Consultas analíticas SQL de pruebas, vigilancia y KPIs
│   ├── export/
│   │   └── ml_export.py              # Exportadores Excel 5-hojas, CSV, PDF y Markdown
│   ├── market/                       # Conectores Alpaca IEX, Yahoo Finance e indicadores técnicos
│   ├── ml/
│   │   ├── universe.py               # Catálogo de 40 acciones/ETFs populares y muestreador aleatorio ($10k, <=5)
│   │   ├── features.py               # Ingeniería de variables estrictamente causal (cero fuga temporal)
│   │   ├── models.py                 # Entrenamiento comparativo, calibración de auto-venta y auditoría post-venta
│   │   ├── advisor.py                # Recomendador para la siguiente semana (pasado + expectativas futuras)
│   │   └── weekly_engine.py          # Orquestador Walk-Forward, Alpaca Paper en vivo y vigilancia continua
│   └── trading/
│       └── alpaca_paper.py           # Cliente seguro Paper-Only para órdenes simuladas en Alpaca
├── tests/                            # Suite completa pytest offline (ML, dashboard headless, SQL, exportaciones)
├── run.py                            # Punto de entrada único (Dashboard o CLI --monitor / --bootstrap)
└── requirements.txt                  # Dependencias fijadas del entorno virtual
```

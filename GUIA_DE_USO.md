# 📘 Guía Práctica de Uso — Laboratorio ML Semanal (Alpaca Paper)

Esta guía explica cómo utilizar y revisar cómodamente tu nuevo sistema de **Machine Learning para pruebas semanales de inversión con dinero simulado**.

---

## 1. Cómo funciona el ciclo semanal automático

Cada semana (`Lunes a Viernes`, 5 sesiones bursátiles), el sistema sigue este flujo cerrado de aprendizaje:

1. **Compra Aleatoria Inicial (Lunes — máx. 10.000 $ y máx. 5 activos):**
   - Selecciona aleatoriamente hasta **5 acciones populares o ETFs** (ej. `NVDA`, `AAPL`, `LLY`, `WMT`, `SPY`, `QQQ`, `GLD`, `TLT`, `PLTR`).
   - Reparte un presupuesto simulado máximo de **10.000 $ USD** y envía las órdenes de compra a tu cuenta de prueba **Alpaca Paper Trading** (nunca dinero real).
2. **Venta Automática Guiada por ML (Lunes a Viernes):**
   - El clasificador entrenado (`ExitTimingModel`) vigila cada posición abierta y vende automáticamente cuando detecta alta probabilidad calibrada de techo semanal, agotamiento alcista, retroceso desde máximos (*trailing profit lock*) o corte defensivo de pérdidas.
   - Si una acción mantiene tendencia saludable hasta el final del quinto día, se cierra al concluir el viernes.
3. **Vigilancia Post-Venta (`¿Fue el momento acertado?`):**
   - Después de vender una acción, **el sistema sigue vigilando su cotización** el resto de la semana y durante **+5 sesiones adicionales**.
   - Audita automáticamente cada operación comparando el precio de venta contra el cierre del viernes y los máximos/mínimos posteriores, otorgando un veredicto claro:
     - `ACERTADO_OPTIMO`: Vendió cerca del máximo y superó al cierre del viernes.
     - `ACERTADO_PROTECCION`: Vendió a tiempo evitando una caída mayor posterior.
     - `PREMATURO`: Aseguró salida pero la acción siguió subiendo con fuerza después.
     - `TARDIO`: Aguantó hasta el cierre tras haber dejado escapar un pico relevante previo.
4. **Recomendación para la Siguiente Semana:**
   - Aprende de todas las semanas previas + expectativas prospectivas (predicción ML a 5 días + consenso de analistas) y elabora la **Cartera Modelo de 10.000 $ (Top 5 acciones/ETFs)** para la siguiente semana.

---

## 2. Cómo abrir el Dashboard visual

Desde la carpeta del proyecto ejecuta:

```powershell
.\.venv\Scripts\python.exe run.py
```

Se abrirá en tu navegador (`http://localhost:8501`) con **6 secciones en el menú izquierdo**:

1. **🌐 Visión Conjunto (Todas las Pruebas):**
   - Muestra el beneficio acumulado de todas las semanas, el **Alpha ganado por las ventas automáticas ML** frente a mantener pasivamente hasta el viernes, el porcentaje global de ventas acertadas y la tabla resumen de cada semana.
2. **🔬 Detalle por Prueba & Vigilancia:**
   - Elige cualquier semana (incluida la prueba activa en `ALPACA_PAPER`) para ver exactamente qué acciones se compraron, a qué precio se vendieron y el **gráfico interactivo de Vigilancia Post-Venta** (línea continua azul durante la tenencia → estrella roja en la venta automática → línea discontinua morada mostrando qué hizo la acción después de venderla).
3. **🔮 Invertir Próxima Semana (IA) & Envío a tu Correo:**
   - Presenta **las 5 acciones que deberías comprar la próxima semana** integrando EE. UU. (`$`) y **mercados europeos en euros (`€`)** (aunque estos últimos no aparezcan en Alpaca Paper), con precios e inversión sugerida en **`€`**, *Take-Profit / Stop-Loss*, radar específico europeo y un desplegable **📧 Enviar Resumen de estas 5 Acciones a mi Correo Electrónico** (también ejecutable por consola con `.\.venv\Scripts\python.exe run.py --send-email`).
4. **🧠 Modelos ML y Métricas:**
   - Compara los algoritmos entrenados (`NaiveBaseline`, `Logistic/Ridge`, `RandomForest`, `HistGradientBoosting`) con intervalos de confianza al 95%, matrices de confusión, rendimiento en acciones vs. ETFs y variables más importantes.
5. **⚡ Alpaca Paper & Exportación:**
   - Muestra en vivo el saldo simulado de tu cuenta Alpaca Paper, el estado del mercado estadounidense, el listado de órdenes Paper enviadas y botones de 1 clic para:
     - Lanzar/verificar la prueba aleatoria de la semana actual.
     - Ejecutar el ciclo de vigilancia y auto-venta ML.
     - Reentrenar modelos y descargar informes en **Excel (`.xlsx`)**, **CSV (`.csv`)**, **PDF (`.pdf`)** o **Markdown (`.md`)**.
6. **📈 Gráfico Técnico por Activo:**
   - Consulta libre de velas japonesas, medias móviles (`SMA 20/50`, `EMA 20`), `RSI 14`, volatilidad y *drawdown* de cualquier activo del universo.

---

## 3. Revisión rápida sin abrir el navegador (`reports/`)

Cada vez que ejecutas un ciclo (`python run.py --monitor` o `python run.py --bootstrap`), el sistema deja actualizados automáticamente en la carpeta `reports/` cuatro archivos muy cómodos de abrir:

- `reports/resumen_proxima_semana.md`: Lectura directa de 1 minuto con KPIs globales y el Top 5 explicado para invertir la próxima semana.
- `reports/historial_pruebas_ml.xlsx`: Libro Excel con **5 pestañas formateadas** (`Resumen_Conjunto`, `Pruebas_Semanales`, `Compras_Ventas_y_Vigilancia`, `Invertir_Proxima_Semana`, `Modelos_ML_Metricas`).
- `reports/informe_ejecutivo_ml.pdf`: Documento PDF listo para archivar o imprimir.
- `reports/operaciones_y_vigilancia.csv`: Tabla plana compatible directamente con Excel en español.

---

## 4. Automatización diaria recomendada (Lunes a Viernes)

Si deseas que el sistema vigile y venda solo durante la semana sin abrir siquiera el Dashboard, puedes ejecutar una o varias veces al día (o programar en el Programador de tareas de Windows de lunes a viernes):

```powershell
.\.venv\Scripts\python.exe run.py --monitor
```

Este comando sincroniza tus órdenes en Alpaca Paper, vende automáticamente cualquier posición abierta si el modelo ML detecta el momento óptimo, actualiza la vigilancia post-venta de las acciones ya vendidas y regenera los informes en `reports/`.

# 📈 Pulse Capital Argentina — Analizador Inteligente de Cartera (MEP / CCL / IPC / Backtesting)

Aplicación web interactiva construida en **Python + Streamlit + Plotly + yfinance + DolarAPI + ArgentinaDatos** para analizar carteras de acciones, ETFs, CEDEARs y ADRs con foco en el **mercado argentino**, métricas de riesgo institucional, **rendimiento real vs. inflación (IPC INDEC)** y **backtesting cuantitativo**.

Desarrollado por **[Cristian Enzo Palacios](https://www.linkedin.com/in/cristian-enzo-palacios-40086278/)** · *Estudiante avanzado de Lic. en Administración · Data Analyst & Data Scientist*.

---

## ✨ Funcionalidades Principales

1. **🇦🇷 Cotizaciones Argentinas en Vivo (DolarAPI):** Dólar MEP, CCL, Blue, Oficial, Brecha cambiaria y Canje CCL/MEP, con visualización instantánea en **USD**, **ARS (al CCL)** o **ARS (al MEP)**.
2. **🔥 Ilusión Nominal vs. Rendimiento Real (IPC INDEC + CCL):** Descuenta la inflación oficial y la variación del CCL para mostrar el avance real del poder adquisitivo, comparado en vivo contra una **Billetera Remunerada / Plazo Fijo** (TNA configurable).
3. **📊 Métricas de Riesgo Institucional:** CAGR, Volatilidad anualizada, Ratio de Sharpe, Sortino, Beta, Alpha, Max Drawdown, VaR diario (95%), Matriz de Correlación y Mapa Riesgo vs. Retorno.
4. **🇦🇷 Calculadora de CEDEARs y Stress Test CCL:** Ratios oficiales de CEDEARs, precio teórico en ARS y simulador de impacto cambiario (`-30%` a `+60%`).
5. **⚙️ Laboratorio de Backtesting Cuantitativo:** Estrategias *Cruce de Medias Móviles (SMA)*, *RSI (Reversión a la Media)* y *Tendencia + Filtro RSI* con ejecución sin sesgo de futuro y **comisiones reales de ALyC argentina**.
6. **🔮 Simulación de Monte Carlo:** 600 escenarios proyectados a 1 año (percentiles P10, P50 y P90).
7. **🤖 Diagnóstico Automático + Informe Ejecutivo IA:** Reglas cuantitativas gratuitas + generación opcional de informe con **Gemini / OpenAI** y exportación a **HTML (imprimible a PDF)** y **CSV**.

---

## 🚀 Ejecución Local

```bash
# 1. Crear entorno virtual
python -m venv .venv

# 2. Activar entorno virtual (Windows PowerShell)
.\.venv\Scripts\Activate.ps1

# 3. Instalar dependencias
pip install -r requirements.txt

# 4. Iniciar la aplicación
streamlit run app.py
```

---

## ☁️ Despliegue Gratuito en Streamlit Community Cloud
1. Sube este repositorio a GitHub.
2. Ingresa a [share.streamlit.io](https://share.streamlit.io) con tu cuenta de GitHub.
3. Selecciona el repositorio `capital-pulse`, rama `main` y archivo principal `app.py`.
4. Haz clic en **Deploy** para obtener tu enlace público gratuito.

---

> **Aviso Legal (Uso Educativo / CNV):** Esta herramienta tiene fines estrictamente educativos, informativos y de análisis de datos. No constituye asesoramiento financiero personalizado ni recomendación de compra o venta de valores negociables.

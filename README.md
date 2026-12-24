# ⏪ DataReplay

**Una máquina del tiempo para cualquier CSV o Excel.** Dale a reproducir, recorre la historia de tus datos y descubre qué causó cada pico o caída.

### 👉 [Probar la app en vivo](https://datareplay-mk7jkxe4wzvappmeuhs5vbh.streamlit.app/)

![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![Streamlit](https://img.shields.io/badge/hecho%20con-Streamlit-FF4B4B)
![Licencia](https://img.shields.io/badge/licencia-MIT-green)

![demo](assets/demo.gif)

## Qué hace
- Reproduce, pausa y avanza por la línea de tiempo
- Detecta las columnas de fecha, métrica y categorías
- Encuentra picos, caídas y cambios sostenidos
- Señala qué segmento explica cada cambio, sin clave de API
- Narrador con IA opcional: Gemini, Ollama u otra API compatible con OpenAI

## Instalación rápida
```bash
git clone https://github.com/linceavila9-source/datareplay.git
cd datareplay
pip install -r requirements.txt
python -m streamlit run app.py
```
Abre con datos de ejemplo: un año de ventas con un pico viral, una caída de inventario y un cambio de precio.

## Opcional: Gemini
Copia `.env.example` como `.env`, pon tu `GEMINI_API_KEY` y reinicia la app. Nunca subas `.env`.

## Privacidad
Si lo ejecutas en tu computadora, tus archivos se quedan en ella. El narrador con IA solo se usa al pulsar su botón y recibe únicamente cifras agregadas y nombres de segmentos.

## Contribuir
Se aceptan *issues* y *pull requests*. Haz un fork, crea una rama, ejecuta `python scripts/check_core.py` y abre tu PR.

Si DataReplay te sirvió, deja una ⭐.

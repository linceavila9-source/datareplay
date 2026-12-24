"""DataReplay: a time machine for any CSV or Excel file."""
import os
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core.detector import detect_anomalies, detect_columns
from core.engine import DataEngine, read_table
from core.explainer import explain, explain_with_llm

SAMPLE = Path(__file__).parent / "assets" / "sample_sales.csv"
REPO = "https://github.com/linceavila9-source/datareplay"
COLORS = {"spike": "#3DDC97", "level_up": "#3DDC97",
          "drop": "#FF5D73", "level_down": "#FF5D73"}
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
OLLAMA_URL = "http://localhost:11434/v1"
# Hand-written examples for the demo data, keyed by the month each anomaly starts
EXAMPLES = {
    3: "Los ingresos se dispararon a mediados de marzo por los Audífonos inalámbricos "
       "vendidos en Redes sociales. Hipótesis: una publicación viral. Conviene "
       "confirmarlo y revisar el inventario.",
    7: "Del 8 al 14 de julio se hundieron las ventas de Hogar. Hipótesis: falta de "
       "inventario. Conviene revisarlo con el proveedor.",
    10: "Desde octubre Ropa vende mucho menos: el valor por unidad subió y el volumen "
        "cayó con fuerza. Hipótesis: el alza de precio frenó la demanda.",
}

env_file = Path(__file__).parent / ".env"
if env_file.exists():
    for line in env_file.read_text(encoding="utf-8-sig").splitlines():
        name, separator, value = line.partition("=")
        if separator and not name.strip().startswith("#"):
            os.environ.setdefault(name.strip(), value.strip().strip("\"'"))

LABELS = {"spike": "Pico", "drop": "Caída",
          "level_up": "Subida sostenida", "level_down": "Bajada sostenida"}

st.set_page_config(page_title="DataReplay", page_icon="⏪", layout="wide")
st.markdown("""<style>
.block-container {padding-top: 2rem; max-width: 1200px;}
h1 {letter-spacing: -0.03em; margin-bottom: 0;}
[data-testid="stFileUploaderDropzoneInstructions"] {display: none;}
[data-testid="stFileUploaderDropzone"] button, [data-testid="stFileUploaderDropzone"] button * {font-size: 0 !important;}
[data-testid="stFileUploaderDropzone"] button::after {content: "Subir archivo"; font-size: 1rem !important;}
[data-testid="stMetric"] {background: #1A2038;}
</style>""", unsafe_allow_html=True)


@st.cache_data(show_spinner="Leyendo archivo…")
def load_upload(data: bytes, name: str) -> pd.DataFrame:
    import io
    buffer = io.BytesIO(data)
    buffer.name = name
    return read_table(buffer, name)


@st.cache_data
def load_sample() -> pd.DataFrame:
    return read_table(SAMPLE)


def sidebar():
    with st.sidebar:
        st.header("Tus datos")
        upload = st.file_uploader("CSV o Excel (máx. 200 MB)", type=["csv", "xlsx", "xlsm"])
        st.caption("Sin archivo verás el ejemplo. Para datos privados, ejecútalo en tu computadora.")
        try:
            df = load_upload(upload.getvalue(), upload.name) if upload else load_sample()
        except Exception as error:
            st.error(f"No se pudo leer el archivo: {error}")
            st.stop()
        key = upload.file_id if upload else "sample"
        cols = detect_columns(df)
        names = list(df.columns)

        def pick(label, current):
            index = names.index(current) if current in names else None
            return st.selectbox(label, names, index=index, placeholder="Elige una columna", key=f"{label}-{key}")

        cols.date = pick("Columna de fecha", cols.date)
        cols.metric = pick("Métrica", cols.metric)
        agg = st.radio("Combinar filas por", ["sum", "avg"], horizontal=True,
                       format_func={"sum": "Suma", "avg": "Promedio"}.get)
        cols.categories = st.multiselect(
            "Categorías", names, cols.categories[:4], key=f"cat-{key}",
            placeholder="Elige opciones")
        filters = {c: st.multiselect(f"Filtrar {c}", sorted(df[c].dropna().astype(str).unique()),
                                     key=f"f-{c}-{key}", placeholder="Todos")
                   for c in cols.categories}
        sensitivity = st.slider("Umbral de anomalía (puntuación z)", 2.5, 6.0, 3.5, 0.1,
                                help="Un valor menor detecta más anomalías.")
        with st.expander("Narrador con IA (opcional)"):
            env_key = os.getenv("GEMINI_API_KEY", "").strip()
            url = st.text_input("URL de la API", GEMINI_URL if env_key else OLLAMA_URL)
            model = st.text_input(
                "Modelo", os.getenv("GEMINI_MODEL", "gemini-3.8-flash") if env_key else "",
                placeholder="un modelo que tengas instalado")
            typed = st.text_input("Clave de API", type="password")
            if env_key:
                st.caption("Clave de Gemini cargada desde .env.")
            # The stored key is only ever sent to Google, and never shown on screen
            stored = env_key if url.rstrip("/") == GEMINI_URL else None
            llm = {"base_url": url, "model": model, "api_key": typed or stored or None}
    return df, cols, agg, filters, sensitivity, llm, key


def chart(series, anomalies, head, metric):
    past = series[series["date"] <= head]
    fig = go.Figure()
    fig.add_scatter(x=series["date"], y=series["value"], mode="lines",
                    line=dict(color="#3A4470", width=1), hoverinfo="skip")
    fig.add_scatter(x=past["date"], y=past["value"], mode="lines", name=metric,
                    hovertemplate="%{x|%d/%m/%Y}: %{y:,.0f}<extra></extra>",
                    line=dict(color="#FFB547", width=2))
    for a in anomalies:
        value = series.loc[series["date"] == a.peak, "value"]
        fig.add_scatter(x=[a.peak], y=value, mode="markers", name=LABELS[a.kind], hovertemplate=LABELS[a.kind] + " %{x|%d/%m/%Y}<extra></extra>",
                        opacity=1 if a.start <= head else 0.3,
                        marker=dict(size=14, color=COLORS[a.kind],
                                    line=dict(width=2, color="#101426")))
        fig.add_vrect(x0=a.start, x1=a.end, fillcolor=COLORS[a.kind],
                      opacity=0.12, line_width=0)
    fig.add_vline(x=head, line_color="#E8EAF6", line_width=1)
    fig.update_layout(height=340, showlegend=False, uirevision="keep",
                      margin=dict(l=0, r=0, t=10, b=0),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    fig.update_yaxes(gridcolor="#2C3458", rangemode="tozero")
    months = pd.date_range(series["date"].min(), series["date"].max(), freq="MS")
    months = months[::max(1, len(months) // 12)]
    names = "ene feb mar abr may jun jul ago sep oct nov dic".split()
    fig.update_xaxes(showgrid=False)
    if len(months) > 1:
        fig.update_xaxes(tickvals=months,
                         ticktext=[f"{names[m.month - 1]} {m.year}" for m in months])
    return fig


def what_happened(engine, anomaly, filters, llm):
    with st.container(border=True):
        st.subheader("¿Qué pasó aquí?")
        if anomaly is None:
            st.write("No hay anomalías hasta esta fecha. Avanza en la línea de tiempo.")
            return
        result = explain(engine, anomaly, filters)
        st.markdown(f"**{LABELS[anomaly.kind]}**, del {anomaly.start:%d/%m} al "
                    f"{anomaly.end:%d/%m/%Y}: **{anomaly.change_pct:+.0%}** frente a lo esperado")
        st.write(result.headline)
        if result.drivers:
            st.dataframe(pd.DataFrame([{
                "Segmento": " × ".join(map(str, d.segment.values())),
                "Antes": round(d.before, 1), "Durante": round(d.during, 1),
                "Parte del cambio": f"{d.share:.0%}"} for d in result.drivers]),
                hide_index=True, width="stretch")
        if not llm["model"] and show_examples and anomaly.start.month in EXAMPLES:
            st.info(EXAMPLES[anomaly.start.month])
            st.caption("Ejemplo de narración con IA, escrito de antemano. "
                       "Para generarla en vivo, ejecuta la app en local con tu clave.")
        if llm["model"] and st.button("Narrar con IA"):
            try:
                with st.spinner("Consultando al modelo…"):
                    st.info(explain_with_llm(result, **llm))
            except Exception as error:
                st.error(f"El modelo no respondió: {error}. Revisa la URL, el modelo y la clave.")


def toggle_play(first, last):
    state = st.session_state
    state.playing = not state.playing
    if state.playing and state.head >= last:
        state.head = first


def jump(date):
    st.session_state.head = date
    st.session_state.playing = False


def replay_view(engine, series, anomalies, filters, llm):
    first, last = series["date"].iloc[0].date(), series["date"].iloc[-1].date()
    state = st.session_state
    state.setdefault("playing", False)
    if not first <= state.get("head", first - pd.Timedelta(days=1)) <= last:
        state.head = last
    playing = state.playing

    @st.fragment(run_every=0.5 if playing else None)
    def player():
        if state.playing and playing:
            position = series["date"].searchsorted(pd.Timestamp(state.head), side="right")
            target = min(position - 1 + state.get("speed", 3), len(series) - 1)
            state.head = series["date"].iloc[target].date()
            if state.head >= last:
                state.playing = False

        button, speed, window = st.columns([1, 2, 2])
        button.button("Pausar" if state.playing else "Reproducir", type="primary",
                      width="stretch", on_click=toggle_play, args=(first, last))
        speed.select_slider("Velocidad (periodos por paso)", [1, 3, 7, 14], 3, key="speed")
        size = window.select_slider("Ventana de indicadores (días)", [7, 30, 90], 30)
        if first < last:
            st.slider("Línea de tiempo", first, last, key="head", format="DD/MM/YYYY")
        head = pd.Timestamp(state.head)

        st.plotly_chart(chart(series, anomalies, head, engine.cols.metric),
                        config={"displayModeBar": False})

        kpi = engine.kpis(max(head - pd.Timedelta(days=size - 1), engine.min_date),
                          head, filters)
        seen = [a for a in anomalies if a.start <= head]
        a, b, c = st.columns(3)
        total = kpi["total"] if pd.notna(kpi["total"]) else 0
        a.metric(f"{engine.cols.metric.replace('_', ' ').capitalize()}, últimos {size} días", f"{total:,.0f}",
                 None if kpi["change"] is None else f"{kpi['change']:+.1%}", border=True)
        b.metric("Promedio diario" if engine.agg == "sum" else "Promedio",
                 f"{kpi['daily_avg'] if pd.notna(kpi['daily_avg']) else 0:,.1f}", border=True)
        c.metric("Anomalías hasta ahora", f"{len(seen)} de {len(anomalies)}", border=True)

        if anomalies:
            top = sorted(sorted(anomalies, key=lambda x: -x.score)[:6], key=lambda x: x.start)
            st.caption("Saltar a un momento")
            for column, x in zip(st.columns(len(top)), top):
                column.button(f"{LABELS[x.kind]} {x.start:%d/%m}", key=f"j{x.start}{x.kind}",
                              width="stretch", on_click=jump,
                              args=(min(x.end.date(), last),))
        what_happened(engine, seen[-1] if seen else None, filters, llm)

        if state.playing != playing:  # restart or stop the timer
            st.rerun()

    player()


def run_locally():
    st.subheader("Usa tus datos en privado")
    st.write("Ejecuta DataReplay en tu computadora. Tu archivo no sale de ella.")
    st.code(f"git clone {REPO}.git\ncd datareplay\npip install -r requirements.txt\n"
            "python -m streamlit run app.py", language="bash")
    st.write("IA local opcional: instala Ollama, descarga un modelo y escribe su nombre "
             "en «Narrador con IA», en el panel izquierdo.")
    st.code("ollama pull <nombre-del-modelo>", language="bash")
    st.write("Para usar Gemini sin escribir la clave cada vez, copia `.env.example` "
             "como `.env` y pon tu clave.")
    st.write("También sirve una API en la nube, pero recibe las cifras agregadas "
             "y los nombres de los segmentos.")
    st.link_button("Ver en GitHub", REPO)


df, cols, agg, filters, sensitivity, llm, key = sidebar()
st.title("DataReplay")
st.write("Una máquina del tiempo para cualquier CSV o Excel. Dale a reproducir "
         "y descubre qué causó cada cambio.")
show_examples = (key == "sample" and agg == "sum" and cols.metric == "ingresos"
                 and not any(filters.values()))
replay, local = st.tabs(["Recorrido", "Ejecutar en local / GitHub"])
with local:
    run_locally()
with replay:
    if st.session_state.get("file_key") != key:
        st.session_state.file_key = key
        st.session_state.playing = False
        st.session_state.pop("head", None)
    try:
        engine = DataEngine(df, cols, agg)
        series = engine.series(filters=filters)
        if series.empty:
            raise ValueError("No hay datos con estos filtros.")
    except Exception as error:
        st.error(f"{error} Revisa las columnas y los filtros del panel izquierdo.")
    else:
        replay_view(engine, series, detect_anomalies(series, sensitivity), filters, llm)

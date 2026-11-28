
import streamlit as st
import pandas as pd
import plotly.express as px

# Configuración
st.set_page_config(
    page_title="Analítica Energética Colombia",
    page_icon="⚡",
    layout="wide"
)

# Cargar y unir los datos
@st.cache_data
def cargar_datos():
    archivos = {
        "xm_demanda_gwh.csv": "demanda_gwh",
        "xm_aportes_gwh.csv": "aportes_gwh",
        "xm_capacidad_gwh.csv": "capacidad_gwh",
        "xm_precio_bolsa.csv": "precio_bolsa",
        "xm_volumen_gwh.csv": "volumen_gwh"
    }

    datos = []

    for archivo, columna in archivos.items():
        df = pd.read_csv(archivo, parse_dates=["fecha"])
        datos.append(df[["fecha", columna]])

    resultado = datos[0]

    for df in datos[1:]:
        resultado = resultado.merge(
            df, on="fecha", how="outer"
        )

    return resultado.sort_values("fecha")

df = cargar_datos()

# Encabezado
st.title("⚡ Plataforma de Analítica Energética")
st.markdown(
    "### Exploración del comportamiento del sistema "
    "energético colombiano"
)
st.caption("Fuente: XM | Análisis de datos históricos")

# Filtros
st.sidebar.header("🔍 Filtros")

fecha_min = df["fecha"].min().date()
fecha_max = df["fecha"].max().date()

fechas = st.sidebar.date_input(
    "Selecciona el periodo:",
    value=(fecha_min, fecha_max),
    min_value=fecha_min,
    max_value=fecha_max
)

if isinstance(fechas, (tuple, list)) and len(fechas) == 2:
    inicio, fin = fechas

    filtrado = df[
        (df["fecha"].dt.date >= inicio) &
        (df["fecha"].dt.date <= fin)
    ].copy()
else:
    filtrado = df.copy()

if filtrado.empty:
    st.warning("No existen registros para el periodo seleccionado.")
    st.stop()

# Indicadores KPI
st.subheader("📊 Indicadores principales")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Demanda total (GWh)",
    f"{filtrado['demanda_gwh'].sum():,.2f}"
)

col2.metric(
    "Precio promedio",
    f"{filtrado['precio_bolsa'].mean():,.2f}"
)

col3.metric(
    "Aportes hídricos promedio (GWh)",
    f"{filtrado['aportes_gwh'].mean():,.2f}"
)

col4.metric(
    "Capacidad promedio (GWh)",
    f"{filtrado['capacidad_gwh'].mean():,.2f}"
)

st.divider()

# Evolución temporal
st.subheader("📈 Comportamiento de las variables")

c1, c2 = st.columns(2)

with c1:
    fig1 = px.line(
        filtrado,
        x="fecha",
        y="demanda_gwh",
        title="Evolución de la demanda energética"
    )
    st.plotly_chart(fig1, use_container_width=True)

with c2:
    fig2 = px.line(
        filtrado,
        x="fecha",
        y="precio_bolsa",
        title="Evolución del precio de bolsa"
    )
    st.plotly_chart(fig2, use_container_width=True)

c3, c4 = st.columns(2)

with c3:
    fig3 = px.line(
        filtrado,
        x="fecha",
        y="aportes_gwh",
        title="Evolución de los aportes hídricos"
    )
    st.plotly_chart(fig3, use_container_width=True)

with c4:
    fig4 = px.line(
        filtrado,
        x="fecha",
        y="capacidad_gwh",
        title="Evolución de la capacidad de embalses"
    )
    st.plotly_chart(fig4, use_container_width=True)

# Relación entre variables
st.divider()
st.subheader("🔬 Exploración de relaciones")

relacion = filtrado.dropna(
    subset=["demanda_gwh", "precio_bolsa"]
)

fig5 = px.scatter(
    relacion,
    x="demanda_gwh",
    y="precio_bolsa",
    hover_data=["fecha"],
    title="Relación entre demanda y precio de bolsa"
)

st.plotly_chart(fig5, use_container_width=True)

# Datos
with st.expander("📄 Consultar datos históricos"):
    st.dataframe(
        filtrado,
        use_container_width=True
    )

st.caption("Desafío 0 | Especialización en Inteligencia Artificial")

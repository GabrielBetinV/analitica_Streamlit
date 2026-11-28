import io, os, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ============================================================
# ACA 2 | Exploración de El Niño 2026-2027 | CUN
# Dashboard profesional basado en el Notebook entregado.
# Fuentes locales: cinco series diarias de XM. NOAA y TRM se
# consultan desde sus fuentes públicas; también pueden cargarse.
# ============================================================

st.set_page_config(page_title="ACA 2 | Monitor energético Colombia", page_icon="🌊", layout="wide")

NAVY = "#10243A"
BLUE = "#1677C8"
CYAN = "#18B6B0"
ORANGE = "#F59E0B"
RED = "#E05252"
GREEN = "#16A36A"
PURPLE = "#8064C8"
PALETTE = [BLUE, CYAN, ORANGE, RED, PURPLE, GREEN]

st.markdown(f"""
<style>
:root {{ --navy:{NAVY}; --blue:{BLUE}; }}
.block-container {{padding-top:1.2rem; padding-bottom:2rem; max-width:1500px;}}
[data-testid="stSidebar"] {{background:linear-gradient(180deg,#10243A 0%,#183B59 100%);}}
[data-testid="stSidebar"] * {{color:#F3F7FB !important;}}
.hero {{background:linear-gradient(115deg,#10243A 0%,#155078 58%,#1677C8 100%);padding:28px 30px;border-radius:18px;color:white;margin-bottom:18px;}}
.hero h1 {{color:white;font-size:2.15rem;margin:0 0 6px 0;}}
.hero p {{color:#D9EAF7;margin:0;font-size:1rem;}}
.kpi {{background:linear-gradient(145deg,#FFFFFF,#F2F7FB);border:1px solid #E2EAF1;border-radius:14px;padding:16px 18px;min-height:112px;}}
.kpi-label {{font-size:.82rem;color:#526579;font-weight:600;}}
.kpi-value {{font-size:1.65rem;color:#10243A;font-weight:800;margin-top:5px;}}
.kpi-note {{font-size:.76rem;color:#718397;margin-top:2px;}}
.section-tag {{display:inline-block;padding:4px 10px;border-radius:30px;background:#E8F3FC;color:#1466A5;font-weight:700;font-size:.75rem;margin-bottom:8px;}}
.info-card {{background:#F4F8FC;border-left:4px solid #1677C8;padding:12px 15px;border-radius:8px;margin:8px 0 14px 0;}}
.good {{background:#EAF7F0;border-left:4px solid #16A36A;padding:12px 15px;border-radius:8px;}}
.warn {{background:#FFF6E5;border-left:4px solid #F59E0B;padding:12px 15px;border-radius:8px;}}
.bad {{background:#FDEEEE;border-left:4px solid #E05252;padding:12px 15px;border-radius:8px;}}
.small-muted {{color:#718397;font-size:.82rem;}}
h2,h3 {{color:#173B59;}}
</style>
""", unsafe_allow_html=True)

# --------------------------- data loading ---------------------------
DATA_DIR = Path(__file__).parent / "datos"
FILES = {
    "demanda_gwh": "xm_demanda_gwh.csv",
    "aportes_gwh": "xm_aportes_gwh.csv",
    "capacidad_gwh": "xm_capacidad_gwh.csv",
    "precio_bolsa": "xm_precio_bolsa.csv",
    "volumen_gwh": "xm_volumen_gwh.csv",
}

@st.cache_data(show_spinner=False)
def read_local_csv(path, content=None):
    if content is not None:
        d = pd.read_csv(io.BytesIO(content))
    else:
        d = pd.read_csv(path)
    d.columns = [str(c).strip().lower() for c in d.columns]
    if "fecha" not in d.columns:
        raise ValueError(f"El archivo {Path(path).name} debe tener una columna 'fecha'.")
    d["fecha"] = pd.to_datetime(d["fecha"], errors="coerce")
    d = d.dropna(subset=["fecha"]).sort_values("fecha")
    return d

@st.cache_data(ttl=86400, show_spinner=False)
def fetch_oni():
    import requests
    url = "https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt"
    r = requests.get(url, timeout=20, headers={"User-Agent":"ACA2-Streamlit/1.0"})
    r.raise_for_status()
    raw = pd.read_csv(io.StringIO(r.text), sep=r"\s+")
    raw.columns = [str(c).strip().upper() for c in raw.columns]
    if not {"SEAS", "YR", "ANOM"}.issubset(raw.columns):
        raise ValueError("La respuesta NOAA no contiene SEAS, YR y ANOM.")
    center = {"DJF":1,"JFM":2,"FMA":3,"MAM":4,"AMJ":5,"MJJ":6,"JJA":7,"JAS":8,"ASO":9,"SON":10,"OND":11,"NDJ":12}
    raw["mes"] = raw["SEAS"].map(center)
    raw = raw.dropna(subset=["mes","YR","ANOM"])
    raw["fecha"] = pd.to_datetime(dict(year=raw["YR"].astype(int), month=raw["mes"].astype(int), day=1))
    return raw.set_index("fecha")["ANOM"].astype(float).rename("oni").sort_index()

@st.cache_data(ttl=86400, show_spinner=False)
def fetch_trm():
    import requests
    url = "https://www.datos.gov.co/resource/32sa-8pi3.csv?$limit=100000"
    r = requests.get(url, timeout=30, headers={"User-Agent":"ACA2-Streamlit/1.0"})
    r.raise_for_status()
    raw = pd.read_csv(io.StringIO(r.text))
    raw.columns = [str(c).strip().lower() for c in raw.columns]
    value = next((c for c in raw.columns if "valor" in c), None)
    desde = next((c for c in raw.columns if "desde" in c), None)
    if not value or not desde:
        raise ValueError("La respuesta TRM no contiene columnas de valor y vigencia desde.")
    daily = (raw.assign(fecha=pd.to_datetime(raw[desde], errors="coerce").dt.normalize(),
                        trm=pd.to_numeric(raw[value], errors="coerce"))
                 .dropna(subset=["fecha","trm"]).groupby("fecha")["trm"].last().sort_index()
                 .asfreq("D").ffill())
    return daily.resample("MS").mean().rename("trm")


def phase(v):
    if pd.isna(v): return "Sin dato"
    if v >= 0.5: return "El Niño"
    if v <= -0.5: return "La Niña"
    return "Neutral"


def fmt(v, decimals=1):
    return "—" if pd.isna(v) else f"{v:,.{decimals}f}".replace(",","X").replace(".",",").replace("X",".")


def metric_card(label, value, note=""):
    st.markdown(f'<div class="kpi"><div class="kpi-label">{label}</div><div class="kpi-value">{value}</div><div class="kpi-note">{note}</div></div>', unsafe_allow_html=True)


def section(title, subtitle=None):
    st.markdown(f'<div class="section-tag">ACA 2 · EXPLORACIÓN</div>', unsafe_allow_html=True)
    st.title(title)
    if subtitle: st.caption(subtitle)


def style_fig(fig, height=390):
    fig.update_layout(template="plotly_white", height=height, margin=dict(l=15,r=15,t=55,b=15),
                      font=dict(family="Arial", color="#26384A"), legend_title_text="")
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="#E9EFF5")
    return fig

# Sidebar header + data upload
with st.sidebar:
    st.markdown("# 🌊 ENERGÍA 360")
    st.caption("ACA 2 · Especialización en IA · CUN")
    page = st.radio("NAVEGACIÓN", [
        "Resumen ejecutivo", "M0 · Fuentes y calidad", "M1 · Integración mensual",
        "M2 · Analítica descriptiva", "M3 · Anomalías hídricas", "M4 · Episodios El Niño",
        "M5 · Precio en dólares", "M6 · Relaciones", "M7 · Rezagos",
        "M8 · Tablero y semáforo", "Bitácora y glosario"
    ])
    st.divider()
    st.markdown("**Datos XM**")
    uploads = {}
    for key, fname in FILES.items():
        uploads[key] = st.file_uploader(fname, type=["csv"], key=f"upload_{key}")
    st.caption("Si no cargas archivos aquí, la app busca los CSV incluidos en la carpeta datos/.")
    st.divider()
    st.markdown("**Fuentes complementarias**")
    oni_upload = st.file_uploader("ONI NOAA (CSV opcional)", type=["csv","txt"], key="oni_upload")
    trm_upload = st.file_uploader("TRM (CSV opcional)", type=["csv"], key="trm_upload")
    refresh = st.button("🔄 Actualizar NOAA y TRM", use_container_width=True)

# Read XM series robustly
series = {}
source_status = []
errors = []
for col, fname in FILES.items():
    try:
        p = DATA_DIR / fname
        up = uploads.get(col)
        if up is not None:
            d = read_local_csv(fname, up.getvalue())
            origin = "Archivo cargado"
        elif p.exists():
            d = read_local_csv(p)
            origin = "CSV incluido"
        else:
            raise FileNotFoundError(f"No se encontró {fname}")
        if col not in d.columns:
            candidates = [c for c in d.columns if c != "fecha"]
            if len(candidates) == 1: d = d.rename(columns={candidates[0]: col})
            else: raise ValueError(f"No se encontró la columna {col}.")
        d[col] = pd.to_numeric(d[col], errors="coerce")
        series[col] = d.set_index("fecha")[col].groupby(level=0).mean().sort_index()
        source_status.append({"Fuente":"XM","Variable":col,"Estado":"Disponible","Origen":origin,"Registros":len(series[col]),"Desde":str(series[col].index.min().date()),"Hasta":str(series[col].index.max().date())})
    except Exception as e:
        errors.append(f"{fname}: {e}")
        source_status.append({"Fuente":"XM","Variable":col,"Estado":"No disponible","Origen":"—","Registros":0,"Desde":"—","Hasta":"—"})

if len(series) < 5:
    st.error("Faltan archivos XM para construir el análisis completo. Revisa los cargadores de la barra lateral.")
    st.write("Archivos requeridos:", list(FILES.values()))
    for e in errors: st.warning(e)
    st.stop()

xm = pd.concat(series.values(), axis=1).sort_index()
xm["pct_embalse"] = 100 * xm["volumen_gwh"] / xm["capacidad_gwh"].replace(0,np.nan)

# NOAA / ONI
oni = None
try:
    if oni_upload is not None:
        raw = pd.read_csv(oni_upload, sep=None, engine="python")
        raw.columns = [str(c).strip().upper() for c in raw.columns]
        if "FECHA" in raw.columns and ("ANOM" in raw.columns or "ONI" in raw.columns):
            oni = pd.Series(pd.to_numeric(raw.get("ANOM",raw.get("ONI")),errors="coerce").values,
                            index=pd.to_datetime(raw["FECHA"],errors="coerce"),name="oni").dropna().sort_index()
        elif {"SEAS","YR","ANOM"}.issubset(raw.columns):
            center={"DJF":1,"JFM":2,"FMA":3,"MAM":4,"AMJ":5,"MJJ":6,"JJA":7,"JAS":8,"ASO":9,"SON":10,"OND":11,"NDJ":12}
            raw["mes"]=raw["SEAS"].map(center); raw=raw.dropna(subset=["mes"])
            raw["fecha"]=pd.to_datetime(dict(year=raw["YR"].astype(int),month=raw["mes"].astype(int),day=1))
            oni=raw.set_index("fecha")["ANOM"].astype(float).rename("oni").sort_index()
        else: raise ValueError("Formato ONI no reconocido. Use FECHA+ANOM o SEAS+YR+ANOM.")
        oni.name="oni"
    else:
        if refresh: fetch_oni.clear()
        oni=fetch_oni()
    source_status.append({"Fuente":"NOAA","Variable":"ONI","Estado":"Disponible","Origen":"Archivo cargado" if oni_upload else "API NOAA","Registros":len(oni),"Desde":str(oni.index.min().date()),"Hasta":str(oni.index.max().date())})
except Exception as e:
    source_status.append({"Fuente":"NOAA","Variable":"ONI","Estado":"Pendiente","Origen":"—","Registros":0,"Desde":"—","Hasta":"—"})
    oni_error=str(e)

# TRM
trm = None
try:
    if trm_upload is not None:
        raw=pd.read_csv(trm_upload); raw.columns=[str(c).strip().lower() for c in raw.columns]
        val=next((c for c in raw.columns if "valor" in c or c=="trm"),None)
        date=next((c for c in raw.columns if "desde" in c or c=="fecha"),None)
        if not val or not date: raise ValueError("Formato TRM: columnas valor y vigenciadesde/fecha.")
        daily=(raw.assign(fecha=pd.to_datetime(raw[date],errors="coerce").dt.normalize(),trm=pd.to_numeric(raw[val],errors="coerce"))
                   .dropna(subset=["fecha","trm"]).groupby("fecha")["trm"].last().sort_index().asfreq("D").ffill())
        trm=daily.resample("MS").mean().rename("trm")
    else:
        if refresh: fetch_trm.clear()
        trm=fetch_trm()
    source_status.append({"Fuente":"Datos Abiertos Colombia","Variable":"TRM","Estado":"Disponible","Origen":"Archivo cargado" if trm_upload else "API Socrata 32sa-8pi3","Registros":len(trm),"Desde":str(trm.index.min().date()),"Hasta":str(trm.index.max().date())})
except Exception as e:
    source_status.append({"Fuente":"Datos Abiertos Colombia","Variable":"TRM","Estado":"Pendiente","Origen":"—","Registros":0,"Desde":"—","Hasta":"—"})
    trm_error=str(e)

# M1 monthly integration: XM sums energy, averages prices/stock; ONI maps to center month; TRM averages daily validity.
monthly_parts = [
    xm["demanda_gwh"].resample("MS").sum(min_count=28).rename("demanda_gwh"),
    xm["aportes_gwh"].resample("MS").sum(min_count=28).rename("aportes_gwh"),
    xm["precio_bolsa"].resample("MS").mean().rename("precio_bolsa"),
    xm["volumen_gwh"].resample("MS").mean().rename("volumen_gwh"),
    xm["capacidad_gwh"].resample("MS").mean().rename("capacidad_gwh"),
]
if trm is not None: monthly_parts.append(trm)
if oni is not None: monthly_parts.append(oni)
monthly = pd.concat(monthly_parts, axis=1).sort_index()
monthly["pct_embalse"] = 100*monthly["volumen_gwh"]/monthly["capacidad_gwh"].replace(0,np.nan)
monthly["fase_enso"] = monthly["oni"].apply(phase) if "oni" in monthly else "Sin dato"
monthly["anio"] = monthly.index.year
monthly["mes"] = monthly.index.month
# Last complete XM month: use the latest date where all 5 raw series have values.
complete_daily = xm[list(FILES.keys())].dropna(how="any")
if not complete_daily.empty:
    last_day = complete_daily.index.max()
    last_period = last_day.to_period("M")
    if last_day.day < last_day.days_in_month: last_period -= 1
    last_complete = last_period.to_timestamp()
    monthly = monthly.loc[:last_complete]
else:
    last_complete = monthly.index.max()

# Derived analysis: monthly seasonal baseline 2016-2025, anomaly, USD/MWh.
base = monthly.loc["2016-01-01":"2025-12-01", "aportes_gwh"].dropna() if "aportes_gwh" in monthly else pd.Series(dtype=float)
seasonal = base.groupby(base.index.month).mean() if len(base) else pd.Series(dtype=float)
if len(seasonal):
    monthly["aportes_media_hist"] = [seasonal.get(m,np.nan) for m in monthly.index.month]
    monthly["aportes_pct_media"] = 100*monthly["aportes_gwh"]/monthly["aportes_media_hist"].replace(0,np.nan)
if "trm" in monthly:
    monthly["precio_usd_mwh"] = monthly["precio_bolsa"]/monthly["trm"]*1000

# Global filters
with st.sidebar:
    st.divider()
    st.markdown("**Filtros globales**")
    valid_dates = monthly.index
    if len(valid_dates):
        years = sorted(valid_dates.year.unique().tolist())
        chosen_years = st.multiselect("Años", years, default=years)
        phases = sorted([x for x in monthly.get("fase_enso",pd.Series(dtype=str)).dropna().unique() if x != "Sin dato"])
        chosen_phases = st.multiselect("Fase ENSO", phases, default=phases)
    else:
        chosen_years=[]; chosen_phases=[]

filtered = monthly.copy()
if chosen_years: filtered=filtered[filtered.index.year.isin(chosen_years)]
if chosen_phases and "fase_enso" in filtered: filtered=filtered[filtered["fase_enso"].isin(chosen_phases)]

# --------------------------- page: executive ---------------------------
if page == "Resumen ejecutivo":
    st.markdown('<div class="hero"><h1>🌊 Monitor energético de Colombia</h1><p>ACA 2 · ¿Qué tan grave puede ser El Niño 2026–2027? · Analítica descriptiva y exploratoria</p></div>',unsafe_allow_html=True)
    st.markdown('<div class="info-card">Plataforma de análisis construida a partir del Notebook ACA2 y las cinco series diarias de XM. NOAA (ONI) y TRM se integran desde fuentes públicas cuando están disponibles. Los análisis no establecen causalidad.</div>',unsafe_allow_html=True)
    c=st.columns(4)
    last=monthly.dropna(subset=["pct_embalse"]).iloc[-1] if monthly["pct_embalse"].notna().any() else None
    vals=[("Demanda mensual",fmt(filtered["demanda_gwh"].sum(),0)+" GWh","Suma del periodo filtrado"),
          ("Precio promedio",fmt(filtered["precio_bolsa"].mean())+" COP/kWh","Promedio mensual"),
          ("Aportes promedio",fmt(filtered["aportes_gwh"].mean())+" GWh","Promedio mensual"),
          ("Nivel de embalses",fmt(last["pct_embalse"])+" %" if last is not None else "—",f"Último mes con dato: {monthly.dropna(subset=['pct_embalse']).index[-1]:%Y-%m}" if last is not None else "Sin dato")]
    for col,(a,b,d) in zip(c,vals):
        with col: metric_card(a,b,d)
    st.subheader("Panorama del sistema")
    a,b=st.columns(2)
    with a:
        f=px.line(filtered.reset_index(),x="fecha",y="pct_embalse",color_discrete_sequence=[BLUE],title="Almacenamiento de embalses (%)")
        f.add_hline(y=80,line_dash="dash",line_color=GREEN,annotation_text="Referencia 80 %")
        f.add_hline(y=40,line_dash="dot",line_color=RED,annotation_text="Crítico 40 %")
        st.plotly_chart(style_fig(f),use_container_width=True)
    with b:
        if "aportes_pct_media" in filtered:
            f=px.bar(filtered.reset_index(),x="fecha",y="aportes_pct_media",color="aportes_pct_media",color_continuous_scale=[RED,ORANGE,CYAN,BLUE],title="Aportes como % de lo normal")
            f.add_hline(y=100,line_dash="dash",line_color="#26384A",annotation_text="Normal 100 %")
            f.add_hline(y=70,line_dash="dot",line_color=RED,annotation_text="Muy seco 70 %")
            st.plotly_chart(style_fig(f),use_container_width=True)
        else: st.info("La anomalía hídrica requiere la serie de aportes y suficiente periodo base 2016–2025.")
    st.subheader("Estado de las fuentes")
    st.dataframe(pd.DataFrame(source_status),use_container_width=True,hide_index=True)
    if oni is None or trm is None:
        st.warning("Para completar las misiones 1, 4, 5, 6 y 7 se necesitan ONI y TRM. La app intentó consultarlos automáticamente. Si no hay conexión, carga los archivos en la barra lateral.")
        if oni is None: st.caption("ONI: NOAA CPC · archivo oni.ascii.txt. " + (oni_error if 'oni_error' in globals() else ''))
        if trm is None: st.caption("TRM: Datos Abiertos Colombia · conjunto Socrata 32sa-8pi3. " + (trm_error if 'trm_error' in globals() else ''))
    st.caption(f"Periodo XM disponible: {xm.index.min():%Y-%m-%d} a {xm.index.max():%Y-%m-%d} · Último mes completo: {last_complete:%Y-%m}")

# M0
elif page == "M0 · Fuentes y calidad":
    section("Misión 0 · Entorno, fuentes y calidad", "Inventario, cobertura temporal y diagnóstico de los insumos del ACA2.")
    st.markdown('<div class="info-card">La guía define cuatro fuentes públicas: XM, NOAA (ONI) y Datos Abiertos Colombia (TRM). XM entrega cinco series: demanda, precio, volumen, capacidad y aportes.</div>',unsafe_allow_html=True)
    st.dataframe(pd.DataFrame(source_status),use_container_width=True,hide_index=True)
    st.subheader("Calidad de las cinco series XM")
    quality=[]
    for col,s in series.items():
        quality.append({"Variable":col,"Filas":len(s),"Fechas duplicadas":int(s.index.duplicated().sum()),"Nulos":int(s.isna().sum()),"Mínimo":s.min(),"Máximo":s.max(),"Negativos":int((s<0).sum())})
    st.dataframe(pd.DataFrame(quality),use_container_width=True,hide_index=True)
    st.subheader("Cobertura diaria XM")
    cov=pd.DataFrame({k:v.resample("MS").count() for k,v in series.items()})
    f=px.area(cov.reset_index(names="mes"),x="mes",y=list(cov.columns),title="Cantidad de registros por mes y variable")
    st.plotly_chart(style_fig(f),use_container_width=True)
    st.subheader("Criterios de preparación")
    st.markdown("- Energía (demanda y aportes): se agrega por **suma mensual**.\n- Precios, volumen y capacidad: se resumen con **promedio mensual**.\n- Porcentaje de embalse: se recalcula como volumen promedio / capacidad promedio × 100.\n- TRM: se completa diariamente con el último valor vigente y luego se promedia por mes.\n- ONI: cada trimestre móvil se asigna a su mes central.")

# M1
elif page == "M1 · Integración mensual":
    section("Misión 1 · Integrar las fuentes en una tabla mensual", "Alineación temporal y reglas de agregación según la unidad de cada variable.")
    if oni is None or trm is None: st.warning("La tabla se muestra con las fuentes disponibles. Para replicar la integración de cuatro fuentes del Notebook, habilita ONI y TRM.")
    c=st.columns(4)
    for col,(label,val) in zip(c,[("Meses integrados",len(monthly)),("Inicio",monthly.index.min().strftime("%Y-%m") if len(monthly) else "—"),("Último mes completo",last_complete.strftime("%Y-%m")),("Columnas",len(monthly.columns))]):
        with col: metric_card(label,str(val))
    st.subheader("Tabla mensual integrada")
    st.dataframe(filtered.reset_index(),use_container_width=True,hide_index=True)
    st.download_button("⬇️ Descargar tabla mensual CSV",filtered.to_csv(index_label="fecha").encode("utf-8-sig"),"aca2_tabla_mensual.csv","text/csv")
    st.subheader("Meses sin información por variable")
    missing=monthly.isna().sum().rename("meses_sin_dato").reset_index(names="variable")
    f=px.bar(missing,x="variable",y="meses_sin_dato",color="meses_sin_dato",color_continuous_scale="Blues",title="Datos faltantes en la tabla mensual")
    st.plotly_chart(style_fig(f,320),use_container_width=True)
    st.info("El último mes en curso se excluye porque no tiene un mes completo de observaciones. En el Notebook, la fecha de corte se calcula con la última fecha donde las cinco series XM tienen dato.")

# M2
elif page == "M2 · Analítica descriptiva":
    section("Misión 2 · Analítica descriptiva del precio y los embalses", "Estadísticos de tendencia central, dispersión y detección de atípicos mediante RIQ.")
    col=st.selectbox("Variable para describir",["precio_bolsa","pct_embalse","volumen_gwh","capacidad_gwh","demanda_gwh","aportes_gwh"])
    s=xm[col].dropna()
    q1,q3=s.quantile(.25),s.quantile(.75); iqr=q3-q1; low=q1-1.5*iqr; high=q3+1.5*iqr
    stats=pd.DataFrame({"Estadístico":["Registros","Media","Mediana","Desviación estándar","Mínimo","Q1 (25%)","Q3 (75%)","Máximo","Coeficiente de variación (%)","Límite inferior RIQ","Límite superior RIQ","Atípicos"],"Valor":[len(s),s.mean(),s.median(),s.std(),s.min(),q1,q3,s.max(),(s.std()/s.mean()*100 if s.mean()!=0 else np.nan),low,high,int(((s<low)|(s>high)).sum())]})
    c=st.columns(4)
    for x,(l,v) in zip(c,[("Media",fmt(s.mean())),("Mediana",fmt(s.median())),("Desviación",fmt(s.std())),("Atípicos",f"{int(((s<low)|(s>high)).sum()):,}")]):
        with x: metric_card(l,v,col)
    st.dataframe(stats,use_container_width=True,hide_index=True)
    a,b=st.columns(2)
    with a:
        f=px.histogram(s,x=col,nbins=45,marginal="box",color_discrete_sequence=[BLUE],title=f"Distribución de {col}")
        st.plotly_chart(style_fig(f),use_container_width=True)
    with b:
        monthly_s=xm[col].resample("MS").mean().dropna().rename("valor").reset_index()
        f=px.line(monthly_s,x="fecha",y="valor",color_discrete_sequence=[ORANGE],title=f"Evolución mensual de {col}")
        st.plotly_chart(style_fig(f),use_container_width=True)
    atyp=s[(s<low)|(s>high)].rename("valor").to_frame(); atyp["tipo"]="Inferior"; atyp.loc[atyp.index.map(lambda i:s.loc[i]>high),"tipo"]="Superior"
    with st.expander("Consultar registros atípicos"):
        st.dataframe(atyp.reset_index(names="fecha"),use_container_width=True,hide_index=True)
        st.download_button("Descargar atípicos",atyp.to_csv().encode("utf-8-sig"),f"atipicos_{col}.csv","text/csv")
    st.caption("El coeficiente de variación se calcula como desviación estándar / media × 100. Los límites atípicos usan Q1 − 1,5×RIQ y Q3 + 1,5×RIQ.")

# M3
elif page == "M3 · Anomalías hídricas":
    section("Misión 3 · Anomalía de los aportes hídricos", "Compara cada mes con el promedio histórico del mismo mes durante 2016–2025.")
    if "aportes_pct_media" not in monthly or monthly["aportes_pct_media"].notna().sum()==0:
        st.warning("No hay suficientes datos de aportes para construir el periodo base 2016–2025.")
    else:
        a,b,c=st.columns(3)
        anomaly=filtered["aportes_pct_media"].dropna()
        with a: metric_card("Anomalía promedio",fmt(anomaly.mean())+" %","100 % representa lo normal")
        with b: metric_card("Meses muy secos",str(int((anomaly<70).sum())),"Menos del 70 % de lo normal")
        with c: metric_card("Último valor",fmt(anomaly.iloc[-1])+" %" if len(anomaly) else "—",str(anomaly.index[-1].strftime("%Y-%m")) if len(anomaly) else "")
        f=px.bar(filtered.reset_index(),x="fecha",y="aportes_pct_media",color=filtered["aportes_pct_media"].lt(70).map({True:"Muy seco (<70%)",False:"≥70%"}).values,color_discrete_map={"Muy seco (<70%)":RED,"≥70%":BLUE},title="Aportes como porcentaje del promedio histórico del mismo mes")
        f.add_hline(y=100,line_dash="dash",line_color="#24384A",annotation_text="Normal 100 %")
        f.add_hline(y=70,line_dash="dot",line_color=RED,annotation_text="Umbral muy seco 70 %")
        st.plotly_chart(style_fig(f,430),use_container_width=True)
        st.subheader("Promedio histórico por mes calendario")
        hist=seasonal.rename("promedio_historico_gwh").rename_axis("mes").reset_index()
        hist["mes_nombre"]=pd.to_datetime(hist["mes"],format="%m").dt.month_name(locale="es_ES") if False else hist["mes"].map({1:"Ene",2:"Feb",3:"Mar",4:"Abr",5:"May",6:"Jun",7:"Jul",8:"Ago",9:"Sep",10:"Oct",11:"Nov",12:"Dic"})
        f=px.bar(hist,x="mes_nombre",y="promedio_historico_gwh",color="promedio_historico_gwh",color_continuous_scale="Teal",title="Base 2016–2025: aportes promedio por mes")
        st.plotly_chart(style_fig(f,330),use_container_width=True)
        st.dataframe(filtered[["aportes_gwh","aportes_media_hist","aportes_pct_media"]].dropna().reset_index(),use_container_width=True,hide_index=True)
        st.info("Interpretación: 60 % significa que los aportes del mes equivalen al 60 % del promedio histórico de ese mismo mes, es decir, 40 % por debajo de lo normal. El periodo base excluye 2026 para no incorporar el año que se está evaluando.")

# M4
elif page == "M4 · Episodios El Niño":
    section("Misión 4 · El Niño 2023–2024 frente a 2026–2027", "Alineación por mes 0: primer mes en que el ONI alcanza +0,5 o más.")
    if "oni" not in monthly or monthly["oni"].dropna().empty:
        st.warning("No hay ONI disponible. Carga ONI NOAA en la barra lateral para habilitar esta misión.")
    else:
        def start_episode(year):
            sub=monthly.loc[str(year),"oni"].dropna(); sub=sub[sub>=0.5]
            return sub.index[0] if len(sub) else None
        starts={2023:start_episode(2023),2026:start_episode(2026)}
        for y,d in starts.items():
            st.write(f"**Inicio detectado {y}:** {d.strftime('%Y-%m') if d is not None else 'No hay mes con ONI ≥ +0,5 en los datos disponibles'}")
        episodes={}
        for y,d in starts.items():
            if d is not None:
                t=monthly.loc[d:d+pd.DateOffset(months=11),[c for c in ["oni","pct_embalse","precio_bolsa","aportes_gwh"] if c in monthly]].copy()
                t["mes_episodio"]=np.arange(len(t)); t["episodio"]=f"El Niño {y}–{y+1}"; episodes[y]=t
        if episodes:
            ep=pd.concat(episodes.values()).reset_index(names="fecha")
            a,b=st.columns(2)
            with a:
                f=px.line(ep,x="mes_episodio",y="pct_embalse",color="episodio",markers=True,color_discrete_sequence=[BLUE,ORANGE],title="Embalses (%) por mes desde el inicio")
                f.add_hline(y=80,line_dash="dash",line_color=GREEN)
                st.plotly_chart(style_fig(f),use_container_width=True)
            with b:
                f=px.line(ep,x="mes_episodio",y="precio_bolsa",color="episodio",markers=True,color_discrete_sequence=[RED,PURPLE],title="Precio de bolsa (COP/kWh) por mes desde el inicio")
                st.plotly_chart(style_fig(f),use_container_width=True)
            st.dataframe(ep,use_container_width=True,hide_index=True)
            if 2023 in episodes and 2026 in episodes:
                current=episodes[2026].dropna(subset=["pct_embalse"])
                if len(current):
                    m=int(current.iloc[-1]["mes_episodio"])
                    prev=episodes[2023].set_index("mes_episodio")
                    now=episodes[2026].set_index("mes_episodio")
                    if m in prev.index and m in now.index:
                        st.subheader(f"Comparación en el mes {m} de cada episodio")
                        comp=pd.DataFrame({"El Niño 2023–2024":prev.loc[m,["oni","pct_embalse","precio_bolsa"]],"El Niño 2026–2027":now.loc[m,["oni","pct_embalse","precio_bolsa"]]})
                        st.dataframe(comp,use_container_width=True)
                        delta=now.loc[m,"pct_embalse"]-prev.loc[m,"pct_embalse"]
                        st.markdown(f'<div class="{"good" if delta>=0 else "warn"}">En el mes comparable {m}, la diferencia del nivel de embalses es <b>{delta:+.1f} puntos porcentuales</b> (2026–2027 menos 2023–2024). Esto compara niveles observados; no predice el cierre del episodio.</div>',unsafe_allow_html=True)
        else: st.info("No se detectaron inicios para ambos años con la regla ONI ≥ +0,5.")

# M5
elif page == "M5 · Precio en dólares":
    section("Misión 5 · El precio de bolsa en dólares", "Conversión dimensional: COP/kWh × 1.000 ÷ TRM = USD/MWh.")
    if "precio_usd_mwh" not in monthly:
        st.warning("La TRM no está disponible. Carga la tabla TRM en la barra lateral para calcular USD/MWh.")
    else:
        c=st.columns(3)
        for col,(l,v) in zip(c,[("Precio promedio COP/kWh",fmt(filtered["precio_bolsa"].mean())),("Precio promedio USD/MWh",fmt(filtered["precio_usd_mwh"].mean())),("TRM promedio COP/USD",fmt(filtered["trm"].mean()))]):
            with col: metric_card(l,v,"Periodo filtrado")
        t=monthly.loc["2022-01-01":].dropna(subset=["precio_bolsa","precio_usd_mwh"])
        a,b=st.columns(2)
        with a:
            f=px.line(t.reset_index(),x="fecha",y="precio_bolsa",color_discrete_sequence=[ORANGE],title="Precio mensual en pesos (COP/kWh)")
            st.plotly_chart(style_fig(f),use_container_width=True)
        with b:
            f=px.line(t.reset_index(),x="fecha",y="precio_usd_mwh",color_discrete_sequence=[GREEN],title="Precio mensual en dólares (USD/MWh)")
            st.plotly_chart(style_fig(f),use_container_width=True)
        st.subheader("Enero a septiembre de 2026")
        if all(pd.Timestamp(f"2026-{m:02d}-01") in monthly.index for m in [1,9]):
            ene,sep=monthly.loc["2026-01-01"],monthly.loc["2026-09-01"]
            def pct_change(a,b): return (b/a-1)*100 if pd.notna(a) and a!=0 and pd.notna(b) else np.nan
            changes=pd.DataFrame({"Indicador":["Precio COP/kWh","Precio USD/MWh","TRM COP/USD"],"Enero 2026":[ene["precio_bolsa"],ene["precio_usd_mwh"],ene["trm"]],"Septiembre 2026":[sep["precio_bolsa"],sep["precio_usd_mwh"],sep["trm"]],"Variación %":[pct_change(ene["precio_bolsa"],sep["precio_bolsa"]),pct_change(ene["precio_usd_mwh"],sep["precio_usd_mwh"]),pct_change(ene["trm"],sep["trm"])]})
            st.dataframe(changes,use_container_width=True,hide_index=True)
        else: st.info("No están disponibles ambos meses de 2026 para efectuar la comparación solicitada en el Notebook.")
        st.info("La conversión permite comparar el precio en otra moneda. La afirmación 'la devaluación es la causa principal del alza' no se demuestra únicamente con esta conversión: se deben evaluar otras variables y mecanismos.")
        st.dataframe(filtered[["precio_bolsa","trm","precio_usd_mwh"]].dropna().reset_index(),use_container_width=True,hide_index=True)

# M6
elif page == "M6 · Relaciones":
    section("Misión 6 · Exploración de relaciones", "Matriz de correlación de Pearson, fases ENSO y dispersión ONI–aportes.")
    needed=["oni","aportes_pct_media","pct_embalse","precio_bolsa","precio_usd_mwh","demanda_gwh","trm"]
    missing=[c for c in needed if c not in monthly.columns]
    if missing: st.warning("Faltan variables para reproducir la matriz completa: "+", ".join(missing)+". Verifica ONI y TRM.")
    available=[c for c in needed if c in filtered.columns]
    if len(available)>=2:
        corr=filtered[available].corr(numeric_only=True)
        f=px.imshow(corr,zmin=-1,zmax=1,color_continuous_scale="RdBu_r",text_auto=".2f",aspect="auto",title="Matriz de correlación de Pearson (−1 a +1)")
        st.plotly_chart(style_fig(f,560),use_container_width=True)
        st.caption("Correlación resume asociación lineal. No demuestra que una variable cause cambios en otra.")
    if "aportes_pct_media" in filtered and "fase_enso" in filtered:
        st.subheader("Aportes promedio (% de lo normal) según fase ENSO")
        by=filtered.groupby("fase_enso")["aportes_pct_media"].agg(promedio="mean",meses="count").reset_index()
        a,b=st.columns(2)
        with a:
            f=px.bar(by,x="fase_enso",y="promedio",color="fase_enso",color_discrete_map={"El Niño":RED,"La Niña":BLUE,"Neutral":"#8795A5"},title="Promedio de aportes por fase")
            f.add_hline(y=100,line_dash="dash",line_color="#26384A")
            st.plotly_chart(style_fig(f,360),use_container_width=True)
        with b:
            f=px.scatter(filtered.reset_index(),x="oni",y="aportes_pct_media",color="fase_enso",color_discrete_map={"El Niño":RED,"La Niña":BLUE,"Neutral":"#8795A5"},hover_data=["fecha"],title="ONI vs. aportes (% de lo normal)")
            f.add_hline(y=100,line_dash="dash",line_color="#26384A")
            st.plotly_chart(style_fig(f,360),use_container_width=True)
        st.dataframe(by,use_container_width=True,hide_index=True)

# M7
elif page == "M7 · Rezagos":
    section("Misión 7 · ¿Con cuánto rezago llega El Niño a los ríos y embalses?", "Correlación entre ONI de hace k meses y la variable hidrológica actual, para k = 0…6.")
    if not {"oni","aportes_pct_media","pct_embalse"}.issubset(monthly.columns):
        st.warning("Esta misión necesita ONI NOAA y la anomalía de aportes calculada con la base 2016–2025.")
    else:
        rows=[]
        for k in range(7):
            p=pd.concat([monthly["oni"].shift(k),monthly["aportes_pct_media"]],axis=1).dropna()
            q=pd.concat([monthly["oni"].shift(k),monthly["pct_embalse"]],axis=1).dropna()
            rows.append({"rezago":k,"corr_aportes":p.iloc[:,0].corr(p.iloc[:,1]) if len(p)>1 else np.nan,"n_aportes":len(p),"corr_embalse":q.iloc[:,0].corr(q.iloc[:,1]) if len(q)>1 else np.nan,"n_embalse":len(q)})
        lag=pd.DataFrame(rows)
        a,b=st.columns(2)
        with a:
            best=lag.loc[lag["corr_aportes"].abs().idxmax()] if lag["corr_aportes"].notna().any() else None
            metric_card("Rezago más fuerte · aportes",f"{int(best['rezago'])} meses" if best is not None else "—",f"r = {best['corr_aportes']:.3f} · n = {int(best['n_aportes'])}" if best is not None else "Sin pares suficientes")
        with b:
            best2=lag.loc[lag["corr_embalse"].abs().idxmax()] if lag["corr_embalse"].notna().any() else None
            metric_card("Rezago más fuerte · embalses",f"{int(best2['rezago'])} meses" if best2 is not None else "—",f"r = {best2['corr_embalse']:.3f} · n = {int(best2['n_embalse'])}" if best2 is not None else "Sin pares suficientes")
        f=go.Figure()
        f.add_trace(go.Bar(x=lag["rezago"],y=lag["corr_aportes"],name="Aportes (% normal)",marker_color=BLUE))
        f.add_trace(go.Bar(x=lag["rezago"],y=lag["corr_embalse"],name="Embalses (%)",marker_color=CYAN))
        f.add_hline(y=0,line_color="#26384A",line_width=1)
        f.update_layout(barmode="group",title="Correlaciones por rezago del ONI",xaxis_title="Rezago (meses)",yaxis_title="Correlación",yaxis_range=[-1,1])
        st.plotly_chart(style_fig(f,420),use_container_width=True)
        st.dataframe(lag.round(3),use_container_width=True,hide_index=True)
        st.download_button("⬇️ Descargar tabla de rezagos",lag.to_csv(index=False).encode("utf-8-sig"),"aca2_rezagos.csv","text/csv")
        st.info("shift(k) coloca en la fila del mes actual el ONI de k meses atrás. Se selecciona la relación más fuerte por el mayor valor absoluto de r. Los pares n se calculan después de eliminar faltantes. Una correlación rezagada no prueba causalidad ni constituye por sí sola un pronóstico.")

# M8
elif page == "M8 · Tablero y semáforo":
    section("Misión 8 · Tablero exploratorio, semáforo y recomendación", "Resumen de cuatro paneles y clasificación del último mes con información de embalses.")
    t=monthly.loc["2022-01-01":].copy()
    if t.empty: t=monthly.copy()
    fig=go.Figure()
    panels=[("pct_embalse","Embalses (%)",BLUE),("aportes_pct_media","Aportes (% de lo normal)",CYAN),("precio_bolsa","Precio (COP/kWh)",ORANGE),("oni","ONI",RED)]
    # Plotly subplots for dashboard four-panel
    from plotly.subplots import make_subplots
    fig=make_subplots(rows=2,cols=2,subplot_titles=[x[1] for x in panels],shared_xaxes=True,vertical_spacing=.13,horizontal_spacing=.10)
    for i,(col,label,color) in enumerate(panels):
        if col not in t: continue
        row=i//2+1; c=i%2+1
        fig.add_trace(go.Scatter(x=t.index,y=t[col],mode="lines",name=label,line=dict(color=color,width=2.2),showlegend=False),row=row,col=c)
        if col=="pct_embalse":
            fig.add_hline(y=80,line_dash="dash",line_color=GREEN,row=row,col=c); fig.add_hline(y=40,line_dash="dot",line_color=RED,row=row,col=c)
        if col=="aportes_pct_media": fig.add_hline(y=100,line_dash="dash",line_color="#34495E",row=row,col=c)
        if col=="oni":
            fig.add_hline(y=.5,line_dash="dot",line_color=RED,row=row,col=c); fig.add_hline(y=-.5,line_dash="dot",line_color=BLUE,row=row,col=c)
    fig.update_layout(template="plotly_white",height=650,title="Monitoreo del riesgo energético · desde 2022",margin=dict(l=20,r=20,t=70,b=20))
    st.plotly_chart(fig,use_container_width=True)
    emb=monthly["pct_embalse"].dropna()
    if len(emb):
        value=float(emb.iloc[-1]); date=emb.index[-1]
        status="CRÍTICO" if value<40 else "VIGILANCIA" if value<80 else "SEGURO"
        cls="bad" if value<40 else "warn" if value<80 else "good"
        st.markdown(f'<div class="{cls}"><h3>🚦 Semáforo · {date:%Y-%m}: {status}</h3><b>Almacenamiento: {value:.1f} %</b><br/>Regla del Notebook: crítico &lt; 40 %, vigilancia 40 % a &lt; 80 %, seguro ≥ 80 %.</div>',unsafe_allow_html=True)
    else: st.warning("No hay datos de porcentaje de embalse.")
    st.subheader("Ficha de cifras para el comité")
    facts=[]
    if "aportes_pct_media" in monthly and monthly["aportes_pct_media"].notna().any(): facts.append(f"Aportes del último mes disponible: {monthly['aportes_pct_media'].dropna().iloc[-1]:.1f} % de lo normal.")
    if "oni" in monthly and monthly["oni"].notna().any():
        oo=monthly["oni"].dropna(); facts.append(f"ONI más reciente: {oo.iloc[-1]:+.2f} ({oo.index[-1]:%Y-%m}; fase {phase(oo.iloc[-1])}).")
    if "precio_usd_mwh" in monthly and monthly["precio_usd_mwh"].notna().any(): facts.append(f"Precio promedio más reciente en USD/MWh: {monthly['precio_usd_mwh'].dropna().iloc[-1]:.2f}.")
    if facts:
        for x in facts: st.markdown(f"- {x}")
    st.subheader("Recomendación ejecutiva")
    st.write("Monitorear conjuntamente la señal ONI, los aportes hídricos relativos a su estacionalidad, el porcentaje de almacenamiento y la evolución del precio. Si los aportes caen por debajo del 70 % de su referencia histórica o el embalse entra en vigilancia/crítico, intensificar el seguimiento y contrastar con información operativa oficial. Las asociaciones estadísticas del análisis son exploratorias y no deben presentarse como causalidad ni como pronóstico determinista.")
    st.download_button("⬇️ Descargar tabla de monitoreo",t.to_csv(index_label="fecha").encode("utf-8-sig"),"aca2_tablero_monitoreo.csv","text/csv")

# Bitácora / glossary
elif page == "Bitácora y glosario":
    section("Bitácora de IA, roles y glosario", "Apoyo para documentar el uso responsable de asistentes y las definiciones del ACA2.")
    st.subheader("Roles del equipo")
    roles=pd.DataFrame([
        ["ING","Ingeniería de datos y reproducibilidad","Audita y limpia los datos; garantiza ejecución completa","Intermedio"],
        ["PRG","Programación Python","Funciones, condicionales, ciclos y transformaciones","Avanzado"],
        ["EST","Analítica estadística de series de tiempo","Tendencias, patrones, distribuciones y relaciones","Intermedio"],
        ["ENE","Análisis del mercado energético","Interpreta embalses y precios con criterio sectorial","Básico"],
        ["COM","Comunicación y vibe coding responsable","Consolida cifras, bitácora y conclusión ejecutiva","Básico"]],columns=["Rol","Responsabilidad","Alcance","Nivel"])
    st.dataframe(roles,use_container_width=True,hide_index=True)
    st.subheader("Bitácora editable de IA (mínimo 10 prompts según el Notebook)")
    default=pd.DataFrame([{ "#":i+1,"Misión":f"M{i%9}","Integrante y rol":"","Herramienta y modelo":"","Prompt (resumen)":"","¿Qué respondió? ¿Acertó?":"","Qué verificamos o corregimos":""} for i in range(10)])
    log=st.data_editor(default,num_rows="dynamic",use_container_width=True,key="ai_log")
    st.download_button("⬇️ Descargar bitácora",log.to_csv(index=False).encode("utf-8-sig"),"bitacora_ia_aca2.csv","text/csv")
    st.subheader("Glosario de analítica")
    glossary=pd.DataFrame([
        ["Analítica descriptiva","Resume qué pasó mediante promedios, medianas, dispersión, mínimos y máximos."],
        ["EDA","Explora patrones y relaciones para formular hipótesis; no prueba causas."],
        ["Coeficiente de variación","Desviación estándar / media × 100."],
        ["Atípico","Valor fuera de Q1 − 1,5×RIQ o Q3 + 1,5×RIQ."],
        ["Anomalía hídrica","Aportes del mes / promedio histórico del mismo mes × 100."],
        ["ONI","Índice Oceánico de El Niño; ≥ +0,5 El Niño y ≤ −0,5 La Niña."],
        ["ENSO","Ciclo El Niño–La Niña (El Niño-Oscilación del Sur)."],
        ["Rezago","Comparación entre el valor de una variable hace k meses y el valor actual de otra."],
        ["Correlación","Asociación entre variables, no demuestra causalidad."],
        ["TRM","Tasa Representativa del Mercado: pesos colombianos por dólar."],
        ["USD/MWh","Dólares por megavatio-hora."]],columns=["Término","Definición"])
    st.dataframe(glossary,use_container_width=True,hide_index=True)
    st.warning("La bitácora debe completarse con las interacciones reales del equipo. No inventes respuestas de IA ni atribuyas prompts a integrantes que no los realizaron.")

st.markdown("---")
st.caption("ACA 2 · Especialización en Inteligencia Artificial · CUN | Fuentes: XM, NOAA CPC y Datos Abiertos Colombia. Actualización de fuentes externas sujeta a disponibilidad de sus servicios.")

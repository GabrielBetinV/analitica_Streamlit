# ACA 2 · Monitor energético de Colombia (Streamlit)

Aplicación profesional para explorar el ACA2 de El Niño 2026–2027, con navegación por misiones M0 a M8.

## Contenido
- `app.py`: aplicación Streamlit.
- `requirements.txt`: dependencias.
- `datos/`: cinco archivos CSV de XM suministrados.

## Fuentes complementarias
La app consulta automáticamente:
- NOAA CPC ONI: `https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt`
- TRM de Datos Abiertos Colombia, conjunto Socrata `32sa-8pi3`.

Si el servicio no responde, puedes cargar desde la barra lateral un archivo ONI en formato `FECHA,ANOM` o `SEAS,YR,ANOM`, y un CSV TRM con columnas de valor y vigenciadesde (o fecha).

## Ejecutar localmente
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
streamlit run app.py
```

## Desplegar en Streamlit Community Cloud
1. Crea un repositorio GitHub.
2. Sube `app.py`, `requirements.txt` y la carpeta `datos/` completa.
3. En https://share.streamlit.io/ crea una app desde ese repositorio.
4. Selecciona rama `main` y archivo principal `app.py`.
5. Pulsa Deploy.

## Notas metodológicas
- Demanda y aportes: suma mensual con `min_count=28`.
- Precio, volumen y capacidad: promedio mensual.
- Porcentaje de embalse: volumen promedio / capacidad promedio × 100.
- ONI trimestral móvil: asignado al mes central del trimestre.
- TRM: valor diario vigente (forward fill) y promedio mensual.
- Anomalía de aportes: aportes mensuales / promedio 2016–2025 del mismo mes × 100.
- Precio USD/MWh: COP/kWh / TRM × 1.000.
- Rezagos: ONI desplazado k meses hacia el pasado; correlación seleccionada por valor absoluto.
- Semáforo de embalses: crítico <40%; vigilancia 40% a <80%; seguro ≥80%.

La correlación no demuestra causalidad. El tablero es descriptivo/exploratorio y no constituye pronóstico determinista.

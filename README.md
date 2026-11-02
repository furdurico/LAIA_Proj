# LAIA_Proj

Como correr isto (API):

python -m venv .venv
.venv\Scripts\activate
pip install -r requirements-dev.txt
uvicorn app.main:app --reload        # docs em http://127.0.0.1:8000/docs
pytest



NOTAS:

a confirmar com os outros: CRS_DEP_TIME e CRS_ARR_TIME são hhmm (ex.: 1430) e aceita números ou strings numéricas, mas não valida o intervalo 0–2400.

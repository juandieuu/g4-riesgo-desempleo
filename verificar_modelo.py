from pathlib import Path
import joblib
import pandas as pd
import numpy as np

art = joblib.load(Path(__file__).parent / 'modelo_riesgo_desempleo.joblib')
base = {'edad':22, 'nivel_educativo':'Secundaria completa', 'sexo':'Hombre', 'matriculado_ano_pasado':'No', 'estado_civil':'Soltero(a)', 'rural_aer':'No', 'region':'Costa', 'situacion_2022':'Ocupado informal'}
perfiles = pd.DataFrame([base, dict(base, edad=27, situacion_2022='Desocupado abierto'), dict(base, situacion_2022='Ocupado formal')], columns=art['columnas'])
scores = art['modelo'].predict_proba(perfiles)[:,1]
np.testing.assert_allclose(scores[:2], [0.526, 0.769], atol=0.0006, rtol=0)
assert scores[2] < art['umbral']
print(perfiles.assign(score_riesgo=scores, nivel_riesgo=np.where(scores>=art['umbral'],'Alto','Bajo')).to_string(index=False))
print('Validación correcta.')

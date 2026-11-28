from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Riesgo de desempleo juvenil | G4", page_icon="📊", layout="centered")

@st.cache_resource
def cargar_modelo():
    return joblib.load(Path(__file__).parent / "modelo_riesgo_desempleo.joblib")

artefacto = cargar_modelo()
modelo = artefacto['modelo']
categorias = artefacto['categorias']
umbral = artefacto['umbral']

st.title("Riesgo de desempleo juvenil")
st.caption("Grupo 4 · Business Predictive Analytics · ENAHO Panel 2022–2023")
st.write("Demostración académica de un modelo de clasificación con horizonte de un año. Ingresa un perfil ficticio de un joven de 18 a 29 años.")


def opcion(columna, etiqueta, inicial):
    opciones = categorias[columna]
    return st.selectbox(etiqueta, opciones, index=opciones.index(inicial))

with st.form("perfil"):
    st.subheader("Características del periodo base")
    izq, der = st.columns(2)
    with izq:
        edad = st.number_input("Edad", min_value=18, max_value=29, value=22, step=1)
        sexo = opcion('sexo', "Sexo", 'Hombre')
        estado = opcion('estado_civil', "Estado civil", 'Soltero(a)')
        region = opcion('region', "Región geográfica", 'Costa')
    with der:
        educacion = opcion('nivel_educativo', "Nivel educativo", 'Secundaria completa')
        matricula = opcion('matriculado_ano_pasado', "Matriculado el año anterior", 'No')
        rural = opcion('rural_aer', "Área rural", 'No')
        situacion = opcion('situacion_2022', "Situación laboral inicial", 'Ocupado informal')
    evaluar = st.form_submit_button("Evaluar perfil", type="primary", use_container_width=True)

if evaluar:
    datos = pd.DataFrame([{
        'edad': edad, 'nivel_educativo': educacion, 'sexo': sexo,
        'matriculado_ano_pasado': matricula, 'estado_civil': estado,
        'rural_aer': rural, 'region': region, 'situacion_2022': situacion
    }], columns=artefacto['columnas'])
    score = float(modelo.predict_proba(datos)[0, 1])
    alto = score >= umbral
    st.subheader("Resultado de la evaluación")
    a, b, c = st.columns(3)
    a.metric("Puntuación de riesgo", f"{score:.3f}")
    b.metric("Nivel de riesgo", "Alto" if alto else "Bajo")
    c.metric("Umbral de decisión", f"{umbral:.3f}")
    st.progress(score)
    if alto:
        st.warning("La puntuación alcanza el umbral. El perfil se ubica en la categoría de mayor prioridad en esta demostración.")
    else:
        st.info("La puntuación es inferior al umbral. Esto no descarta la posibilidad de desempleo futuro.")
    st.caption("El score se encuentra entre 0 y 1. No es una probabilidad calibrada ni una certeza de desempleo.")

with st.expander("Resultados de evaluación del modelo"):
    st.write("Regresión logística · class_weight='balanced' · C=10 · umbral 0,425")
    a,b,c = st.columns(3)
    a.metric("Recall", "76,67 %")
    b.metric("Precision", "10,50 %")
    c.metric("ROC-AUC", "0,717")
    st.write("En TEST, el modelo identificó 23 de 30 casos de desempleo. Al priorizar aproximadamente al 30 % de la muestra, identificó 22 de los 30 casos (Gain: 73,33 %).")
    st.caption("488 jóvenes en TEST; los resultados no garantizan el mismo desempeño en otros periodos.")

st.divider()
st.caption("Alcance: ocupados, desocupados abiertos y ocultos según la definición operacional del proyecto; excluye la transición a la categoría No PEA en el periodo futuro. Uso académico con perfiles ficticios, sin datos de identidad. No utilizar para decidir elegibilidad, asignar o denegar beneficios individuales.")

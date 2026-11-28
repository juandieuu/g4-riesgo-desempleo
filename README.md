# G4 — Riesgo de desempleo juvenil

Demo académica de Business Predictive Analytics. El archivo joblib es el original de resultados_finales.zip; contiene preprocesador, modelo, categorías y umbral. No se reentrena ni se requiere el dataset.

## Publicación
1. Crear un repositorio en GitHub (por ejemplo, `g4-riesgo-desempleo`).
2. Subir los archivos de esta carpeta a la raíz del repositorio.
3. En https://share.streamlit.io iniciar sesión con GitHub y crear una app.
4. Seleccionar repositorio, rama `main` y archivo `app.py`. En Advanced settings seleccionar Python 3.12. Desplegar.
5. Probar el perfil inicial (score aproximado 0.526, Alto), luego cambiar únicamente la situación laboral a Ocupado formal (Bajo).

## Ejecución local (opcional)
Con Python 3.12 y un entorno virtual activado:
```
python -m pip install -r requirements.txt
python verificar_modelo.py
python -m streamlit run app.py
```

## Versiones
Se fija scikit-learn 1.6.1 y pandas 2.2.3, las versiones del entrenamiento. NumPy y joblib tienen rangos compatibles; comprobar las predicciones con el script antes de la presentación. El pipeline no necesita XGBoost ni imbalanced-learn para inferencia. Cargar solo el joblib original de confianza.

Demo educativa con perfiles ficticios. No es un sistema de decisión sobre personas; los scores no son probabilidades calibradas.

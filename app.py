import os
import time
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st
import tensorflow as tf

CLASES_CIFAR10 = [
    "Avión",
    "Automóvil",
    "Pájaro",
    "Gato",
    "Ciervo",
    "Perro",
    "Rana",
    "Caballo",
    "Barco",
    "Camión",
]

MODELOS_DISPONIBLES = {
    "Modelo Inicial (.keras)": "modelo_inicial.keras",
    "Modelo Mejorado (.keras)": "modelo_mejorado.keras",
    "Modelo Optimizado (.tflite)": "modelo_optimizado.tflite",
}


def resolver_ruta_modelo(nombre_archivo: str):
    """Busca el modelo en la raíz del proyecto o en la carpeta modelos/."""
    for ruta in [nombre_archivo, os.path.join("modelos", nombre_archivo)]:
        if os.path.exists(ruta):
            return ruta
    return None


@st.cache_resource
def cargar_modelo_keras(ruta: str):
    return tf.keras.models.load_model(ruta, compile=False)


@st.cache_resource
def cargar_interprete_tflite(ruta: str):
    interprete = tf.lite.Interpreter(model_path=ruta)
    interprete.allocate_tensors()
    return interprete


def preprocesar_imagen(imagen: Image.Image) -> np.ndarray:
    """Redimensiona a 32x32x3 y normaliza al rango [0, 1]."""
    imagen_rgb = imagen.convert("RGB").resize((32, 32))
    arreglo = np.asarray(imagen_rgb, dtype=np.float32) / 255.0
    return np.expand_dims(arreglo, axis=0)


def normalizar_probabilidades(salida: np.ndarray) -> np.ndarray:
    """Convierte logits a probabilidades si la salida no viene ya normalizada."""
    if not np.isclose(np.sum(salida), 1.0, atol=1e-2) or np.any(salida < 0):
        desplazado = salida - np.max(salida)
        exp_valores = np.exp(desplazado)
        return exp_valores / np.sum(exp_valores)
    return salida


def ejecutar_inferencia(nombre_modelo: str, datos: np.ndarray) -> dict:
    nombre_archivo = MODELOS_DISPONIBLES[nombre_modelo]
    ruta_modelo = resolver_ruta_modelo(nombre_archivo)

    if ruta_modelo is None:
        raise FileNotFoundError(
            f"No se encontró '{nombre_archivo}' en la raíz ni en 'modelos/'."
        )

    if nombre_archivo.endswith(".keras"):
        modelo = cargar_modelo_keras(ruta_modelo)
        # Calentamiento para evitar medir la primera compilación/trazado
        _ = modelo(datos, training=False)

        inicio = time.perf_counter()
        salida = modelo(datos, training=False).numpy()[0]
        latencia_ms = (time.perf_counter() - inicio) * 1000
    else:
        interprete = cargar_interprete_tflite(ruta_modelo)
        detalles_entrada = interprete.get_input_details()
        detalles_salida = interprete.get_output_details()

        dtype_entrada = detalles_entrada[0]["dtype"]
        datos_entrada = datos.astype(dtype_entrada)

        interprete.set_tensor(detalles_entrada[0]["index"], datos_entrada)
        interprete.invoke()  # Calentamiento

        inicio = time.perf_counter()
        interprete.set_tensor(detalles_entrada[0]["index"], datos_entrada)
        interprete.invoke()
        salida = interprete.get_tensor(detalles_salida[0]["index"])[0]
        latencia_ms = (time.perf_counter() - inicio) * 1000

    probabilidades = normalizar_probabilidades(np.asarray(salida, dtype=np.float32))
    indice_clase = int(np.argmax(probabilidades))
    confianza_pct = float(probabilidades[indice_clase]) * 100.0

    return {
        "Modelo": nombre_modelo,
        "Archivo": nombre_archivo,
        "Categoría": f"{indice_clase} - {CLASES_CIFAR10[indice_clase]}",
        "Confianza (%)": round(confianza_pct, 2),
        "Latencia (ms)": round(latencia_ms, 4),
    }


st.set_page_config(
    page_title="VisionTech Solutions — Clasificador CIFAR-10",
    page_icon="🖼️",
    layout="centered",
)

st.title("Sistema de clasificación de imágenes")
st.caption("VisionTech Solutions | Clasificador CIFAR-10 (entrada 32 × 32 × 3)")

archivo_subido = st.file_uploader(
    "Selecciona una imagen para clasificar",
    type=["jpg", "jpeg", "png"],
)

if archivo_subido is not None:
    imagen_original = Image.open(archivo_subido)
    st.image(imagen_original, caption="Imagen cargada", width=280)

    datos_entrada = preprocesar_imagen(imagen_original)

    modo = st.radio(
        "Selecciona el modo de evaluación",
        ["Evaluar un modelo específico", "Comparar los tres modelos"],
        horizontal=True,
    )

    if modo == "Evaluar un modelo específico":
        modelo_seleccionado = st.selectbox(
            "Modelo a utilizar",
            list(MODELOS_DISPONIBLES.keys()),
        )

        if st.button("Clasificar imagen", type="primary"):
            try:
                resultado = ejecutar_inferencia(modelo_seleccionado, datos_entrada)

                st.success(f"Categoría predicha: **{resultado['Categoría']}**")

                col1, col2, col3 = st.columns(3)
                col1.metric("Confianza estimada", f"{resultado['Confianza (%)']} %")
                col2.metric("Latencia de inferencia", f"{resultado['Latencia (ms)']} ms")
                col3.metric("Archivo utilizado", resultado["Archivo"])

                st.info(
                    f"Modelo evaluado: **{resultado['Modelo']}**. "
                    "Aviso: La confianza estimada corresponde a la probabilidad asignada por el modelo "
                    "y **no garantiza** que la predicción sea correcta."
                )
            except FileNotFoundError as exc:
                st.error(str(exc))

    else:
        if st.button("Comparar los tres modelos", type="primary"):
            try:
                resultados = [
                    ejecutar_inferencia(nombre_modelo, datos_entrada)
                    for nombre_modelo in MODELOS_DISPONIBLES
                ]
                df_resultados = pd.DataFrame(resultados)

                st.subheader("Resultados comparativos sobre la misma imagen")
                st.dataframe(df_resultados, use_container_width=True, hide_index=True)

                st.info(
                    "Aviso: La confianza estimada indica la probabilidad asignada por cada modelo "
                    "y **no garantiza** que la predicción sea correcta."
                )
            except FileNotFoundError as exc:
                st.error(str(exc))

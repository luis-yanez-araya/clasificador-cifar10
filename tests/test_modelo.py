import os
import numpy as np
import pytest
import tensorflow as tf


def _resolver_ruta(nombre_archivo):
    for ruta in [nombre_archivo, os.path.join("modelos", nombre_archivo)]:
        if os.path.exists(ruta):
            return ruta
    return None


def _predecir_keras(ruta_modelo, entrada):
    modelo = tf.keras.models.load_model(ruta_modelo, compile=False)
    return modelo(entrada, training=False).numpy()


def _predecir_tflite(ruta_modelo, entrada):
    interprete = tf.lite.Interpreter(model_path=ruta_modelo)
    interprete.allocate_tensors()
    entrada_detalles = interprete.get_input_details()
    salida_detalles = interprete.get_output_details()

    datos = entrada.astype(entrada_detalles[0]["dtype"])
    interprete.set_tensor(entrada_detalles[0]["index"], datos)
    interprete.invoke()
    return interprete.get_tensor(salida_detalles[0]["index"])


@pytest.mark.parametrize("archivo_keras", ["modelo_inicial.keras", "modelo_mejorado.keras"])
def test_modelo_keras_existe_y_predice(archivo_keras):
    ruta = _resolver_ruta(archivo_keras)
    assert ruta is not None and os.path.isfile(ruta), f"No se encontró {archivo_keras}"

    entrada = np.random.rand(1, 32, 32, 3).astype(np.float32)
    assert entrada.shape == (1, 32, 32, 3)

    prediccion = _predecir_keras(ruta, entrada)
    assert prediccion.shape == (1, 10)
    assert np.all(np.isfinite(prediccion))

    clase = int(np.argmax(prediccion, axis=1)[0])
    assert 0 <= clase <= 9


def test_modelo_optimizado_tflite_existe_y_predice():
    ruta = _resolver_ruta("modelo_optimizado.tflite")
    assert ruta is not None and os.path.isfile(ruta), "No se encontró modelo_optimizado.tflite"

    entrada = np.random.rand(1, 32, 32, 3).astype(np.float32)
    assert entrada.shape == (1, 32, 32, 3)

    prediccion = _predecir_tflite(ruta, entrada)
    assert prediccion.shape == (1, 10)
    assert np.all(np.isfinite(prediccion))

    clase = int(np.argmax(prediccion, axis=1)[0])
    assert 0 <= clase <= 9

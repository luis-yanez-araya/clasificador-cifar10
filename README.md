
# Clasificador de Imágenes CIFAR-10 — VisionTech Solutions

Sistema de clasificación automática de imágenes basado en Redes Neuronales Convolucionales (CNN) sobre el conjunto de datos **CIFAR-10** (60.000 imágenes en color de `32 × 32` píxeles distribuidas en 10 categorías). El proyecto abarca el diagnóstico del modelo base, tres experimentos de mejora, la optimización mediante cuantización posterior al entrenamiento con TensorFlow Lite (LiteRT), pruebas automatizadas con `pytest`, Integración Continua en GitHub Actions y una aplicación web local en Streamlit.

**Repositorio en GitHub:** https://github.com/luis-yanez-araya/clasificador-cifar10

---

## Comparación de modelos

| Modelo | Accuracy | Tamaño | Latencia promedio (CPU / Colab) |
| --- | --- | --- | --- |
| **Inicial** (`modelo_inicial.keras`) | 28,35 % (validación) | 0,1366 MiB | 6,7846 ms |
| **Mejorado — Experimento 2** (`modelo_mejorado.keras`) | 71,34 % (prueba) | 4,1627 MiB | 20,7336 ms |
| **Optimizado — TensorFlow Lite** (`modelo_optimizado.tflite`) | 71,40 % (prueba) | 0,3545 MiB | 0,3958 ms |

*La cuantización de rango dinámico con TensorFlow Lite redujo el tamaño del modelo mejorado en un 91,48 % manteniendo su capacidad de clasificación.*

---

## Estructura del proyecto

```text
clasificador-cifar10/
├── .github/
│   └── workflows/
│       └── ci.yml                       # Flujo de Integración Continua en GitHub Actions
├── evidencias/                          # Capturas de pytest, GitHub Actions, commits y app.py
├── informe/
│   └── informe_tecnico.pdf              # Informe técnico completo
├── modelos/
│   ├── modelo_inicial.keras             # Modelo inicial proporcionado (intacto)
│   ├── modelo_experimento_1.keras       # Modelo del Experimento 1
│   ├── modelo_experimento_2.keras       # Modelo del Experimento 2
│   ├── modelo_experimento_3.keras       # Modelo del Experimento 3
│   ├── modelo_mejorado.keras            # Modelo seleccionado (Experimento 2)
│   └── modelo_optimizado.tflite         # Modelo cuantizado con TensorFlow Lite
├── notebooks/
│   └── Evaluacion_4_DeepLearning.ipynb  # Notebook con diagnóstico, experimentos y optimización
├── resultados/
│   ├── graficos/                        # Gráficos y matrices de confusión (*.png)
│   ├── comparacion_modelos.csv          # Comparación final sobre conjunto de prueba
│   └── metricas_experimentos.csv        # Métricas consolidadas de los experimentos
├── tests/
│   └── test_modelo.py                   # Pruebas unitarias automatizadas con pytest
├── app.py                               # Aplicación web interactiva en Streamlit
├── requirements.txt                     # Dependencias del proyecto
└── README.md

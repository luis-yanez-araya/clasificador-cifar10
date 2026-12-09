# Clasificador de imágenes CIFAR-10

Proyecto de Deep Learning: mejora y optimización de una red neuronal convolucional para clasificar imágenes del dataset CIFAR-10.

**Autor:** Luis Yáñez Araya
**Curso:** Deep Learning - Evaluación 4

## Resultados

| Modelo | Accuracy | Tamaño |
|---|---|---|
| Inicial | 28,35 % (validación) | 0,1366 MiB |
| Mejorado (Experimento 2) | 71,34 % (prueba) | 4,1627 MiB |
| Optimizado (TensorFlow Lite) | 71,40 % (prueba) | 0,3545 MiB |

## Archivos

| Archivo | Descripción |
|---|---|
| `Evaluacion_4_DeepLearning.ipynb` | Notebook con todo el desarrollo |
| `modelo_inicial.keras` | Modelo inicial |
| `modelo_mejorado.keras` / `modelo_final.keras` | Modelo del Experimento 2 |
| `modelo_optimizado.tflite` | Modelo cuantizado |
| `*.png` | Gráficos y matrices de confusión |

## Cómo ejecutarlo

1. Abrir el notebook en Google Colab.
2. Ejecutar todas las celdas en orden (*Entorno de ejecución → Ejecutar todas*).

## 1. Instalación de dependencias

1. Clona el repositorio y entra a la carpeta del proyecto:
   ```bash
   git clone [suspicious link removed]
   cd clasificador-cifar10

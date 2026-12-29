# Fase II — Clasificación explicable de esquizofrenia con EEG en reposo (representación estática)

Artículo: J. T. Arias y C. A. Astudillo, ICPRS 2023, https://doi.org/10.1109/ICPRS58416.2023.10179002

- `codigo/Codigo.ipynb`: cuaderno original del artículo (balanceo antes de la partición, sin semilla; AUC con la clase predicha).
- `codigo/Codigo_corregido_5x2.ipynb`: reanálisis sin fuga (partición antes del balanceo; validación de 10 pliegues y 5×2; evaluación única sobre el conjunto de prueba real).
- `codigo/Fase2_ablacion.ipynb`: ablación de variables (solo demográficas, solo EEG, todas).
- `resultados/ablacion/`: métricas y comparaciones de la ablación (Tablas 4.4 y 4.5 de la tesis).

Los datos no se incluyen. Los cuadernos esperan el archivo `EEG.machinelearing_data_BRMH.csv` de la base pública de Park et al. (2021), obtenido de su fuente original, en la misma carpeta desde la que se ejecutan.

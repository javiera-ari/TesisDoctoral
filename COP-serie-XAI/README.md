# Fase III — Clasificación de hemiplejia y diplejia a partir del centro de presión

Artículo: J. T. Arias Valdivia, V. Gatica Rojas y C. A. Astudillo, *Scientific Reports* 15, 8811 (2025), https://doi.org/10.1038/s41598-025-93166-3

Los registros pertenecen a menores de edad evaluados en el Laboratorio de Control Motor Humano de la Universidad de Talca y **no se comparten en ninguna forma**: este repositorio no contiene datos, salidas de cuadernos, modelos entrenados ni resultados. Los identificadores de registro escritos en el código se reemplazaron por códigos (R0xx).

El código espera una carpeta `Data/` local con una subcarpeta por registro (archivos `.txt` de la plataforma de fuerza) y los archivos de diagnóstico.

| Cuaderno | Uso en la tesis |
|---|---|
| `completo.ipynb` | Clasificación y optimización bayesiana de configuraciones (artículo) |
| `Resultados.ipynb` | Comparación de técnicas de aumento de datos |
| `04-WINDOWSHAP.ipynb` | WindowSHAP sobre la BiGRU (registros explicados) |
| `05-WINDOWSHAP-RECORTE.ipynb` | Recorte de los extremos del registro |
| `06-ESTATICO-SHAP.ipynb` | Regresión logística sobre 16 descriptores y SHAP |
| `06b-ESTATICO-XGBOOST-SHAP.ipynb` | XGBoost sobre las siete variables del COP y SHAP |
| `07-WINDOWSHAP-GRU-UNIDIRECCIONAL.ipynb` | WindowSHAP sobre una GRU unidireccional |
| `08-TIMESHAP-VS-WINDOWSHAP.ipynb` | Comparación con TimeSHAP |
| `Fase3_validacion_por_paciente.ipynb` | Validación agrupada por paciente con configuraciones fijas |
| `Fase3_v2_validacion_seleccion_windowshap.ipynb` | Validación agrupada con selección interna y WindowSHAP del modelo seleccionado |

`Fase3_v2` genera `mapa_codigos_LOCAL.csv`, que relaciona códigos con carpetas y nunca debe versionarse.

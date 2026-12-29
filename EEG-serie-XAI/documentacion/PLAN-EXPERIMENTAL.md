# Plan experimental — XAI para series de tiempo en salud

**Estado:** borrador v0.1 · **Fecha:** 2026-11-15 · **Congelado en:** tag `plan-vX.Y` (pendiente)

## 1. Preguntas e hipótesis

**Objetivo:** predecir MDD vs HC desde EEG en reposo con un modelo de aprendizaje profundo (DL), y
usar WindowSHAP para identificar el canal más relevante y las ventanas temporales más importantes de
ese canal, comparando distintas formas de definir las ventanas.

| Id | Pregunta | Hipótesis | Qué la refuta |
|---|---|---|---|
| PI-1 | ¿Qué tan bien un modelo DL sobre el EEG en reposo (129 canales) distingue MDD de HC, evaluado por sujeto? | H1: la exactitud balanceada a nivel de sujeto, con CV agrupada por sujeto, alcanza el umbral preespecificado (D19: ≥ 0,65 y límite inferior del IC 95 % > 0,5) | La exactitud balanceada es < 0,65 o el límite inferior de su IC 95 % es ≤ 0,5 (D19). (Si se refuta, las explicaciones de PI-2 a PI-4 no se interpretan) |
| PI-2 | ¿Qué canales concentran la relevancia según WindowSHAP? | H2a: la relevancia no se reparte de forma uniforme entre los 129 canales. H2b: los canales más relevantes no son los canales con artefactos (E8, E25 y periféricos) | H2a: la distribución de relevancia por canal no difiere de una permutación aleatoria. H2b: los canales más relevantes coinciden con los canales de artefactos |
| PI-3 (exploratoria, D20) | Dentro del canal más relevante, ¿qué ventanas temporales son las más importantes? | Sin hipótesis confirmatoria: se describe si la importancia se concentra en ventanas específicas y si coincide entre sujetos del mismo grupo | No aplica (exploratoria) |
| PI-4 | ¿Qué forma de definir las ventanas en WindowSHAP (estacionaria sin traslape, deslizante con traslape, dinámica) produce mejores explicaciones? | H4: las ventanas deslizantes o dinámicas dan explicaciones más fieles y estables que las estacionarias, a mayor costo computacional | No hay diferencia en fidelidad ni estabilidad mayor que el margen preespecificado (P9) |

## 2. Diseño

Cada corrida es: `<datos> × <n> × <réplica> × <método> × …`. Cada corrida produce una fila en
`code/results/<EXP>/<run_id>/runs.csv`.

| Experimento | Pregunta | Datos | Rol en el artículo |
|---|---|---|---|
| E0 | Reproducibilidad | Configuración mínima | Requisito técnico |
| E1 | PI-1 | MODMA, 129 canales (§3). Desarrollo: 20 MDD + 26 HC con señal filtrada 1–40 Hz (CV anidada 5×4, estratificada y agrupada por sujeto, D15). Prueba: 3 MDD + 3 HC con señal cruda (D7, D8, #16) | Desempeño del modelo DL |
| E2 | PI-2, PI-3 | Modelo de E1 + WindowSHAP | Canal y ventanas más relevantes |
| E3 | PI-4 | Modelo de E1 + WindowSHAP en sus tres variantes | Comparación de criterios de ventana |

## 3. Datos

Fuente, tamaños, réplicas, partición y **regla para elegir la variable objetivo**.

**Fuente:** MODMA (Multi-modal Open Dataset for Mental-disorder Analysis), Universidad de Lanzhou,
publicado por UK Data Service (DOI 10.5255/UKDA-SN-854301, licencia CC BY 4.0). Archivo usado:
`854301_EEG_128Channels_Resting_Lanzhou_2015.zip` (~2,3 GB), desde
https://reshare.ukdataservice.ac.uk/854301/. Los datos se descargan en `data/raw/` (fuera de Git).

| Ítem | Valor |
|---|---|
| Sujetos | 53: 24 MDD (trastorno depresivo mayor) y 29 HC (controles sanos) |
| Variable objetivo | `type` de `subjects_information_EEG_128channels_resting_lanzhou_2015.xlsx` (MDD = 1, HC = 0) |
| Registro | EEG en reposo, ojos cerrados, ~5 min |
| Canales | 129 (HydroCel GSN: E1–E128 + Cz, referencia de grabación) |
| Frecuencia de muestreo | 250 Hz |
| Longitud por sujeto | 75.089–83.876 muestras (300–335 s) |
| Formato | `.mat` (MATLAB v5, Net Station): EEG en µV, `samplingRate`, `Impedances_0`, `DIN_1` (5 sujetos) |
| Edad | MDD 30,9 ± 10,4 años; HC 31,4 ± 9,1 (Mann-Whitney p = 0,82) |

**Nota sobre etiquetas:** el artículo de MODMA indica prefijo 0201 = MDD y 0203 = HC, pero 16
archivos traen prefijo 0202, que la planilla clasifica como HC. Las etiquetas se toman de la
planilla (D2).

**Preprocesamiento (Scrub, notebook `code/notebooks/01_OSEMN_preprocesamiento_EEG.ipynb`):**
notch 50 Hz (D5), pasa-banda 1–40 Hz (D6; además se genera una versión sin pasa-banda para la prueba, D8), marcado de canales atípicos (z robusto > 5 o planos),
re-referencia al promedio de los canales no atípicos (D5), interpolación de canales atípicos en desarrollo (D10), ICA para artefactos oculares y musculares en desarrollo (D11), exclusión de 02010022 del desarrollo (D12), recorte de cada serie al tramo 4–300 s (D13, D14) y marcado de ventanas de 4 s con algún canal
> 150 µV pico a pico. No se elimina ningún dato (D4).

**Partición (D7):** conjunto de prueba de 3 MDD + 3 HC elegidos al azar con semilla fija
(`code/configs/particion.yaml`, generado por `code/scripts/particion_prueba.py`), que no participa en
ninguna decisión ni ajuste. Conjunto de desarrollo: 21 MDD + 26 HC; tras excluir a 02010022 (D12), 20 MDD + 26 HC, con validación cruzada anidada (D15: 5 pliegues externos, 4 internos) agrupada
por sujeto.

**Orden del procedimiento de entrenamiento (D21), en cada uno de los 5 pliegues externos:**
1. **División** (D15): prueba externa y entrenamiento externo ya fijados en `code/configs/particion_cv.yaml`. La prueba externa no se usa hasta el paso 5.
2. **Balance**: pesos por clase calculados solo con los sujetos de entrenamiento de cada ajuste. No se quitan, duplican ni generan sujetos.
3. **Normalización** (D16): z-score por sujeto y canal al cargar; sin estadísticas entre sujetos.
4. **Selección** (ciclo interno): 4 configuraciones × 4 pliegues internos; se elige configuración y n.º de épocas por exactitud balanceada media de validación interna.
5. **Ajuste final y evaluación**: reentrenamiento con todo el entrenamiento externo y predicción de la prueba externa.

Al final: exactitud balanceada sobre las 46 predicciones, IC 95 % por bootstrap y criterio de H1 (D19). Después, aparte, los 6 sujetos con serie cruda (D17).

**Replicación (D25):** AMCCBDep (Yan et al., 2025) evaluado con (a) el protocolo del artículo (ventanas al azar) y (b) nuestra CV anidada por sujeto.

**Análisis XAI de la fuga (D26):** WindowSHAP sobre AMCCBDep con fuga (A), con etiquetas permutadas (A_perm), con pesos al azar (A_azar) y evaluado por sujeto (B). ¿Revelan las explicaciones que el modelo con fuga reconoce personas? Índice de identidad con nulo por permutación y reconocimiento por vecino más cercano.

**Control de entradas (D27):** separa la identidad aportada por la señal de la aportada por el modelo en las explicaciones.

**Escalamiento de WindowSHAP (D28):** tiempo, memoria, estabilidad y fidelidad de WindowSHAP sobre el CNN-BiGRU con las primeras 6.000, 12.000, 24.000, 48.000 y 74.000 muestras; tres escenarios (8 tramos por canal; tramos de 0,5 s con presupuesto fijo; tramos de 0,5 s con el presupuesto de shap). Criterio de factibilidad declarado antes de medir; lo no factible se informa como proyección. Otros métodos XAI para series de tiempo: después, cuando Javiera lo autorice.

## 4. Métodos comparados

| Método | Familia | Implementación (librería==versión, o propia + tests T2/T3) |
|---|---|---|

## 5. Métricas

| Pregunta | Métrica primaria | Secundarias |
|---|---|---|

## 6. Análisis estadístico

Test, márgenes, IC, corrección por comparaciones múltiples.

## 7. Preespecificado (se copia a `code/configs/preespecificado.yaml`)

| Clave | Valor | Justificación |
|---|---|---|

## 8. Decisiones pendientes

| # | Decisión | Propuesta | Quién |
|---|---|---|---|
| P4 | ~~Longitud desigual de los registros (300–335 s)~~ | **Resuelto (D13, D14):** el modelo recibe la serie completa, tramo 4–300 s (296 s) | Javiera |
| P5 | ~~Desbalance de clases~~ | **Resuelto (D15):** pesos por clase calculados en cada entrenamiento, CV anidada estratificada y agrupada por sujeto, exactitud balanceada; sin SMOTE. (Si se usan segmentos: mismo n.º por sujeto) | Javiera |
| P6 | ~~Sujetos de desarrollo con muchas ventanas marcadas o canales atípicos~~ | **Resuelto (D12):** se excluye 02010022 (Tukey); 02030003 y los demás se conservan | Javiera |
| P7 | ~~Modelo DL~~ | **Resuelto (D18 → D23):** primera arquitectura CNN-BiGRU sobre la serie completa (sobreajuste con 36 sujetos por entrenamiento); diagnóstico lineal con señal espectral (D22); segunda arquitectura CNN-BiGRU sobre segmentos de 8 s con agregación por sujeto (D23); tercera y última, BiGRU sobre la secuencia espectral de ventanas de 4 s (D24) | Javiera |
| P8 | Parámetros de WindowSHAP | Largo de ventana, paso (traslape) de la variante deslizante y criterio de la dinámica | Javiera |
| P9 | Métricas de fidelidad y estabilidad de las explicaciones, y margen de H4 | Por determinar (p. ej. curvas de eliminación/inserción y concordancia entre pliegues) | Javiera |
| P10 | Costo de WindowSHAP con 129 canales × 1.000 muestras por ventana | Definir si se explica sobre todos los canales o se agrupan | Javiera |
| P11 | ~~Umbral mínimo de desempeño (H1)~~ | **Resuelto (D19):** exactitud balanceada ≥ 0,65 y límite inferior del IC 95 % (bootstrap de sujetos) > 0,5 | Javiera |
| P12 | ~~Normalización de la entrada del modelo~~ | **Resuelto (D16):** z-score por sujeto y por canal, al cargar la serie | Javiera |
| P13 | ~~Qué significa "serie cruda" (#16)~~ | **Resuelto (D17):** `.mat` sin preprocesar; solo recorte a 4–300 s y z-score por sujeto y canal (D16) | Javiera |
| P14 | Análisis de sensibilidad de D12 (criterio elegido después de ver los datos) | Repetir E1 con y sin 02010022 y reportar ambos | Javiera |

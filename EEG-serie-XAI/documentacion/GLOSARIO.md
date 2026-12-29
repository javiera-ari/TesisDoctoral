# Glosario

| Término | Definición | Símbolo en el código |
|---|---|---|
| MDD | Trastorno depresivo mayor (*Major Depressive Disorder*); clase positiva | `y = 1`, `grupo == "MDD"` |
| HC | Control sano (*Healthy Control*); clase negativa | `y = 0`, `grupo == "HC"` |
| OSEMN | Metodología Obtain, Scrub, Explore, Model, iNterpret | Secciones del notebook |
| Canal atípico | Canal plano o con desviación estándar con z robusto > 5 (mediana/MAD entre canales); se marca, no se elimina | `canales_atipicos()`, `BAD_Z` |
| Ventana marcada | Ventana de 4 s donde algún canal supera 150 µV pico a pico; se marca, no se elimina | `WIN_S`, `UMBRAL_UV`, `ventanas.csv` |
| Pico a pico (ptp) | Máximo menos mínimo de la señal en una ventana, en µV | `ptp_max_uV` |
| Referencia al promedio | Restar a cada canal el promedio de los canales no atípicos en cada muestra | `referencia_promedio()` |

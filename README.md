# Tesis doctoral — Javiera T. Arias Valdivia

*Inteligencia Artificial Explicable en Series de Tiempo Biomédicas.* Doctorado en Sistemas de Ingeniería, Universidad de Talca.

Código de las fases experimentales de la tesis. Cada carpeta corresponde a una fase:

| Carpeta | Fase | Contenido |
|---|---|---|
| `EEG-estatico-XAI/` | Fase II: esquizofrenia con EEG en reposo, representación estática (Park et al., 2021) | código y resultados de la ablación |
| `COP-serie-XAI/` | Fase III: hemiplejia y diplejia a partir de la serie del centro de presión | solo código |
| `EEG-serie-XAI/` | Fase IV: depresión con la serie de EEG en reposo (MODMA), WindowSHAP y controles negativos | código, resultados en JSON y documentación |

## Datos

Este repositorio no contiene datos.

- Fase II: la base pública de Park et al. (2021) se obtiene de su fuente original.
- Fase III: los registros pertenecen a menores de edad evaluados en el Laboratorio de Control Motor Humano de la Universidad de Talca y no se comparten en ninguna forma.
- Fase IV: la base MODMA (Cai et al., 2022) se obtiene de su fuente original, bajo las condiciones de acceso que esta fija.

Los cuadernos se depositan sin salidas. Los modelos entrenados y las explicaciones (`.pt`, `.npz`) no se versionan.

## Versión de la tesis

La versión del código con la que se obtuvieron los resultados de la tesis lleva la etiqueta `v1.0-tesis`.

# Gestión Dinámica de la Exposición y Control del Riesgo de Cola en el S&P 500 mediante Volatilidad Condicional Asimétrica y Teoría de Valores Extremos

**Propuesta Técnica Vinculante de TFG (Modalidad 2 — 9 ECTS)**  
**Asignatura:** Modelos de Riesgo Cuantitativo (Código 20003)  
**Grado:** Ingeniería Matemática — Mención en Análisis Cuantitativo y Finanzas (Universidad CEU San Pablo)  
**Autor:** Rubén Gutiérrez Palmero

---

## Estructura del repositorio

```text
anteproyecto_sp500/
├── data/
│   └── sp500_exploratory_2007_2018.csv      # Caché reproducible (estrictamente <= 2018-12-31)
├── latex/
│   ├── main.tex                             # Memoria del anteproyecto (compilable en Overleaf)
│   ├── references.bib                       # Bibliografía indexada JCR/Scopus y manual canónico (13 refs.)
│   └── figures/                             # Figuras vectoriales (PDF y PNG) generadas por Python
├── outputs/
│   └── preliminary_results.json             # Resultados exactos citados en la memoria + trazabilidad SR 26-2
├── src/
│   └── sp500_preliminary_analysis.py        # Diagnóstico exploratorio reproducible (SEED = 42)
└── requirements.txt                         # Dependencias de Python
```

## Disciplina de datos y gobernanza (SR 26-2, anti-*data-snooping*)

- **Marco de riesgo de modelo:** Adaptado a **SR 26-2** (*Revised Guidance on Model Risk Management*, 17 de abril de 2026, que sustituye a SR 11-7), exportando trazabilidad de gobernanza y convergencia MLE en `outputs/preliminary_results.json`.
- **Cálculo de varianza inicial causal (compartida por EWMA y GARCH/GJR-GARCH el `2008-01-02`):** `2007-07-02` a `2007-12-31`.
- **Ventana exploratoria del anteproyecto:** `2008-01-02` a `2018-12-31`.
- **Muestra ciega reservada para el TFG:** `2019-01-01` a `2026-11-30` *(no descargada ni consultada en este repositorio preliminar)*.

## Reproducción exacta

```bash
pip install -r requirements.txt
python src/sp500_preliminary_analysis.py
```

El script fija `SEED = 42`, calcula los hechos estilizados de `SPY` (2008–2018), estima por máxima verosimilitud EWMA, GARCH(1,1)-Normal, GJR-GARCH(1,1)-Normal y GJR-GARCH(1,1)-$t$ (arrancando todos con la misma varianza inicial de 2007-S2), ajusta la cola izquierda con EVT–GPD (McNeil et al., 2015) y genera `outputs/preliminary_results.json` junto con las dos figuras vectoriales de `latex/figures/`.

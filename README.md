# Pipeline Generative

Pipeline comercial automatizat pentru generarea de imagini e-commerce pentru fire și lână (`1 buc`, `2 buc`, `3 buc`, `5 buc`, `10 buc`) din mai multe unghiuri, cu consistență strictă la nivel de pixel pentru zoom, încadrare, dimensiune și etichete.

## Structura Proiectului

- `masters/` — Șabloanele Master per articol de lână (`Layer_Fundal_Umbra`, `Mask_Lana`, `Mask_Eticheta` și hărțile de umbre pre-randate pentru pachetele multiple).
- `input/` — Folder monitorizat (*watch folder*) pentru pozele de intrare cu noile culori/texturi făcute cu telefonul sau camera (de ex. `input/<articol>/<cod_culoare>.jpg`).
- `output/` — Imaginile finale comerciale (`WebP`/`JPEG`), calibrate colorimetric și validate automat prin Controlul Calității (QC).
- `src/` — Modulele Python de automatizare (balans de alb cu Gray Card & extragere swatch, client AI de recolorare/transfer de textură, compozitor *Pixel-Lock* pentru etichetă, calibrare colorimetrică `CIELAB`/`OKLab`, asamblare modulară pentru pachete și motorul automat de QC).

## Rulare rapidă

```bash
python -m src.check_setup   # diagnostic mediu
python -m pytest -q         # testele modulelor locale
python -m src.demo          # demo pe un articol sintetic -> output/demo/

# Master Template (o dată per articol; pozele în masters/<articol>/)
python -m src.master init merino100 --nume "Lână Merino 100" --tip uni
python -m src.master build merino100           # BiRefNet + detecție etichetă + mini-UI de corectare
python -m src.master edit merino100 frontal    # corectare ulterioară (--masca lana pentru siluetă)

# Producție zilnică: pozele-mostră în input/<articol>/<cod>_<nume>.jpg (ghem + Gray Card)
python -m src.pipeline run merino100           # -> output/merino100/<cod>/ (sau output/De_Verificat/)
```

Setup pe o mașină nouă: `uv venv --python 3.12 .venv` (sau `py -3.12 -m venv .venv`), apoi
`.venv\Scripts\python -m pip install -r requirements.txt`, copiază `.env.example` în `.env`.
Modelul BiRefNet (~930 MB) se descarcă automat la primul `build` în `models/`.

## Documentație și Context

- Vezi [`docs/GHID_FOTOGRAFIERE.md`](docs/GHID_FOTOGRAFIERE.md) pentru cum se fotografiază Master-ele și mostrele.

- Vezi [`ARCHITECTURE.md`](ARCHITECTURE.md) pentru arhitectura completă în 6 pași („Master-Lock + Auto-Swatch”), comparația de costuri și fluxul zilnic de lucru.
- Vezi [`AGENTS.md`](AGENTS.md) pentru instrucțiunile de continuitate și cele 4 decizii de configurare înainte de implementarea modulelor din `src/`.

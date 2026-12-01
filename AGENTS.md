# Pipeline Generative — Instrucțiuni pentru Agent

Acesta este proiectul **Pipeline Generative**, dedicat construirii unui sistem comercial complet automatizat pentru generarea imaginilor e-commerce de lână/ață (unghiuri multiple + pachete `1 buc`, `2 buc`, `3 buc`, `5 buc`, `10 buc`) pornind de la poze-mostră ale culorilor.

## Reguli de Lucru și Context

1. **Limba:** Comunică cu utilizatorul în **limba română** (clar, concis, orientat spre implementare practică și calitate comercială).
2. **Arhitectura agreată:** Citește [`ARCHITECTURE.md`](ARCHITECTURE.md) și [`README.md`](README.md) la începutul fiecărei sesiuni.
   - Sesiunea inițială de deep-research și proiectare are ID-ul `6c18f093-c512-4d1f-a03f-cc237d53883c`.
3. **Constrângerea critică a produsului:** Consistența absolută la nivel de pixel pentru **zoom, dimensiunea ghemului, unghiuri și eticheta specifică fiecărui articol** (protejată prin mască blocată `Mask_Eticheta` + *Hard Composite Guard*), plus acuratețea colorimetrică (`CIELAB` / `OKLab`, $\Delta E_{00}$).

## Starea Curentă și Pașii Următori

### Decizii de configurare confirmate (Pasul 0)
1. **Eticheta:** Identică pe toate culorile aceluiași articol (diferă între articole), dar în general **una dintre poze trebuie să fie FĂRĂ etichetă** (`has_label: false`).
2. **Tipurile de lână:** Toate variantele — `uni`, `multicolor`, `degrade`, `melanj`, plus texturi speciale (`mohair` pufos, `chenille`/velur, `lurex`).
3. **Aranjamentul pachetelor (`1, 2, 3, 5, 10 buc`):** Gheme așezate ordonat / piramidă pe **fundal alb curat** cu umbre realiste (stil marketplace — asamblare modulară deterministă).
4. **Mediul de rulare:** Aplicație locală Python pe Windows (`input/` → `output/`) conectată la API-uri cloud (`fal.ai` + Google Gemini).

### Progres implementare
- **Pasul 1 (Finalizat):** Mediu virtual `.venv`, dependențe (`requirements.txt`), configurație (`config/pipeline.yaml`, `src/config.py`) și script de diagnostic (`python -m src.check_setup`).
- **Pasul 2 (Următorul):** Configurarea cheilor API în `.env` (`FAL_KEY`, `GEMINI_API_KEY`) și crearea primului **Master Template** pentru un articol pilot (extragere automată `Layer_Fundal_Umbra`, `Mask_Lana`, `Mask_Eticheta` cu suport pentru unghi cu `has_label: false`).

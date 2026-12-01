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

### Decizii confirmate (sesiunea din 2026-12-01)
1. **Doar Google, fără fal.ai și fără GPU local.** PC-ul de birou are GTX 1060 (NU RTX 4070, cum apare în brief-ul inițial). Utilizatorul a decis să folosească **doar Google Gemini** ca serviciu plătit. fal.ai NU se folosește; se reevaluează doar dacă pilotul arată că Gemini e slab pe melanj/lurex sau că măștile locale nu sunt precise.
   - recolorarea firelor grele (`multicolor`, `degrade`, `mohair`, `lurex`, `melanj`) → Gemini Nano Banana Pro (`gemini-3-pro-image`);
   - auditorul vizual QC → Gemini Flash;
   - masca ghemului (`Mask_Lana`, `Layer_Fundal_Umbra`) → BiRefNet **local pe CPU** prin ONNX Runtime, o singură dată per articol;
   - masca etichetei (`Mask_Eticheta`) → detecție locală după culoare și contur, cu corectare manuală prin câteva clickuri într-un mini-UI, o singură dată per articol.
   Restul rulează local pe CPU (numpy/OpenCV): recolorare `OKLab`, compozitare etichetă, pachete, metrici QC, export. **Nu adăuga dependențe torch/CUDA** (ONNX Runtime pe CPU e permis).
2. **Culorile `uni` (și `chenille`) se recolorează local în `OKLab`, fără AI generativ**: luminanța din Master, cromatica din mostra calibrată. Geometria rămâne perfectă, iar costul e $0.
3. **Rezultatul AI nu intră niciodată direct în poza finală**: se aliniază pe Master (ECC/optical flow), apoi se păstrează doar zona din `Mask_Lana`. Fundalul și eticheta vin mereu din Master.
4. **Mohair:** mască alpha moale + decontaminarea marginilor (fără halou de culoarea Master-ului). Același tratament la marginea etichetei.
5. **QC pentru multicolor/degrade:** comparare de paletă (k-means + distanță între distribuții), nu $\Delta E$ pe o singură culoare.
6. **Pachetele:** asamblare deterministă (numărul de gheme e garantat de cod), cu variație între unghiuri și oglindiri ca să nu arate a clone.
7. **Billing:** cheia Gemini e pe **Free tier** la 2026-12-01. Utilizatorul face preplata (min. $5, Auto-reload OPRIT) abia la pilot. **Nu face apeluri plătite către modelele de imagine fără confirmarea lui.**
8. **Modele:** `gemini-2.5-flash` nu mai e disponibil. `config/pipeline.yaml` e actualizat: `gemini-3.5-flash` pentru QC, `gemini-3-pro-image` / `gemini-3.1-flash-image` pentru imagine; câmpurile `fal_*` sunt `null`.
9. **Poze:** utilizatorul NU are încă poze Master sau mostre. Le face după un ghid de fotografiere (trepied, Gray Card 18%, 3 unghiuri, dintre care unul fără etichetă), după ce codul e gata.
10. **Repo:** https://github.com/designxonox-netizen/AI-Wool-Pipeline (ramura `main`). Utilizatorul lucrează de pe mai multe calculatoare. `.env` NU e în repo și trebuie recreat din `.env.example` pe fiecare mașină.

### Progres implementare
- **Pasul 1 (Finalizat):** Mediu virtual `.venv`, dependențe (`requirements.txt`), configurație (`config/pipeline.yaml`, `src/config.py`) și script de diagnostic (`python -m src.check_setup`). Cheile API există în `.env` pe PC-ul de birou; cheia Gemini a fost testată și funcționează.
- **Pasul 2 (Următorul):** Ghid de fotografiere + modulele locale fără cost (recolorare `OKLab`, Hard Composite Guard pentru etichetă, asamblare pachete), testate pe imagini de test. Apoi extragerea Master Template-ului (`Layer_Fundal_Umbra`, `Mask_Lana`, `Mask_Eticheta`, cu suport pentru `has_label: false`) local, cu BiRefNet ONNX pe CPU.

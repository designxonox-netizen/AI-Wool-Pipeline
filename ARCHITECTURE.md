# Arhitectura Pipeline-ului Comercial („Master-Lock + Auto-Swatch”)

> **Actualizare 2026-12-01:** stack-ul ales este **doar Google Gemini + procesare locală pe CPU**
> (fără fal.ai/FLUX, fără GPU). Firele `uni`/`chenille` se recolorează local în OKLab ($0), măștile se fac
> local (BiRefNet ONNX), iar Gemini se folosește doar pentru fire grele și pentru auditorul QC.
> Mențiunile de FLUX / fal.ai / IC-Light de mai jos sunt alternative istorice. Deciziile curente sunt în `AGENTS.md`.

## Principiul de Bază pentru Uz Comercial

> **Nu lăsa niciodată AI-ul generativ să atingă întreaga imagine la fiecare culoare!**  
> Oricât de bun ar fi un model AI, dacă regenerează toată poza fără blocare matematică a pixelilor (*Pixel-Locking*), va modifica zoom-ul cu 2–5%, va deforma ușor literele mici de pe etichetă sau va greși numărul de gheme la pachetele de 5 și 10 bucăți.

Soluția comercială pentru lână separă procesul în **2 Faze complet distincte** și combină **compoziția deterministă (100% fixă la nivel de pixel)** cu **AI Multi-Reference Texture/Color Transfer** și **Controlul Automat al Calității (Zero-Touch QC)**:

1. **FAZA A — Setup de Articol (se face O SINGURĂ DATĂ per gamă de lână, ~5 minute):**  
   Creezi șabloanele Master perfecte (de preferat dintr-o lână de **culoare gri-deschis sau crem neutru**, cea mai bună bază optică atât pentru negru intens, cât și pentru alb pur) + extragi măștile matematice exacte pentru **fibră (`Mask_Lana`)** și **etichetă (`Mask_Eticheta`)**.
2. **FAZA B — Multiplicare Automată pe Culori (100% Hands-Free, ~30 secunde/culoare):**  
   Pui în `input/<articol>/` câte o poză făcută cu telefonul la fiecare culoare nouă (`042_verde_smarald.jpg`). Pipeline-ul recolorează **doar pixelii lânei**, lipește la loc eticheta originală intactă (100% identică la nivel de pixel), calibrează nuanța matematic, asamblează instant pachetele (`2`, `3`, `5`, `10 buc`) cu umbre reale de studio și verifică automat rezultatul.

---

## Cei 6 Pași Tehnici ai Pipeline-ului

### Pasul 1: Standardizarea Pozei de Input (Culoare + Textură Reală)
Pentru a preveni retururile pe motiv că nuanța din poză diferă de realitate din cauza luminii ambientale:
- **Captură:** Lângă ghemul fotografiat cu telefonul (close-up unde se văd firul și textura) se așază un **cartonaș gri de calibrare foto (18% Gray Card / ColorChecker)**.
- **Procesare automată (`OpenCV`):** Scriptul detectează cartonașul gri, aplică **Auto White-Balance**, extrage decupajul curat al texturii (`Swatch_Crop.png`) și calculează valoarea colorimetrică țintă în spațiul perceptual `CIELAB`.

### Pasul 2: Crearea „Master Template-ului” și a Măștilor Blocate (1x per Articol)
Pentru fiecare articol nou (cu grosimea proprie a firului și eticheta proprie):
1. **Unghiurile individuale (1 buc):** Se creează/fotografiază o singură dată cele **3 unghiuri de bază** perfecte pentru un ghem (ex: *Frontal cu eticheta clară*, *Semiprofil 45°*, *Detaliu lateral/capăt de ghem*).
2. **Extragerea măștilor de precizie (`BiRefNet` + `SAM 2.1`):** Ghemul este separat în 3 straturi fixe salvate ca PNG-uri transparente la `2048×2048 px`:
   - `Layer_Fundal_Umbra`: Fundalul de studio + umbra naturală de contact de sub ghem.
   - `Mask_Lana`: Exclusiv zona fibrelor de lână (singura zonă editată de AI).
   - `Mask_Eticheta`: Zona exactă a etichetei de hârtie (zonă **interzisă** pentru AI — înghețată pixel cu pixel).

### Pasul 3: Asamblarea Deterministă pentru Pachetele `1, 2, 3, 5, 10` Bucăți
Există două opțiuni suportate:
- **Varianta Recomandată (Asamblare Modulară + Umbre AI Pre-Randate — Cost \$0 per pack):**
  - Din unghiurile individuale ale ghemului Master (decupate pe transparent), un layout determinist în Python aranjează matematic ghemele în formații fixe (`2 buc`, `3 buc`, `5 buc`, `10 buc`) cu coordonate X/Y și zoom 100% blocate.
  - **O singură dată per articol**, layout-urile sunt trecute prin **IC-Light / Photoroom Shadow API** pentru a genera doar **stratul de umbre de contact și Ambient Occlusion** (`Shadow_Map_5buc.png`, `Shadow_Map_10buc.png`).
  - La fiecare culoare nouă, AI-ul recolorează **doar cele 2–3 poze de 1 bucată**, iar Python asamblează pachetele de 2, 3, 5 și 10 bucăți în ~0.3 secunde cu etichete 100% clare și cost redus cu ~70%.
- **Varianta Alternativă (Pack-uri Fotografiate Direct):**
  - Se aplică sistemul `Mask_Lana` minus `Mask_Eticheta` direct pe poza Master de 5 buc și 10 buc, iar AI-ul recolorează toate ghemele simultan păstrând etichetele protejate.

### Pasul 4: Motorul AI de Recolorare și Transfer de Textură
Pentru tranziții dificile (crem → negru intens, alb imaculat, melanj/înspicat, degrade/ombre, lurex):
1. **FLUX.2 [pro] Edit / FLUX Kontext Pro (`fal.ai` API sau `ComfyUI`):** Primește simultan `[Master_Template_Ghem]` + `[Swatch_Crop_Culoare_Noua]`, păstrând iluminarea de studio, volumul 3D și torsiunea firului, dar preluând reflexiile și micro-textura pigmentului nou.
2. **Gemini 3 Pro Image („Nano Banana Pro” prin Google Batch API cu 50% discount):** Alternativă puternică pentru fire complexe multicolore / degrade / luciu specific.

### Pasul 5: „Double-Lock” Post-Procesare (Garanția Comercială 100%)
1. **Hard Composite Guard:** Suprapune forțat fundalul original și `Mask_Eticheta` din Master peste imaginea generată de AI (cu `1.5 px` feathering). Rezultat: **0% șanse de text corupt pe etichetă** și **0% deviație de zoom/poziție**. *(Opțional: scriere dinamică a codului de culoare pe etichetă).*
2. **Calibrare Colorimetrică `CIELAB` / `OKLab` ($\Delta E_{00} < 2.0$):** Ajustează fin cromatica ghemului generat față de mostra reală în spațiul `OKLab`, fără a altera umbrele sau textura fibrei.
3. **Export E-Commerce Ready:** Redimensionare standardizată, conversie `WebP` / `JPEG` și denumire automată SKU (`<articol>-<cod_culoare>-<pack>.webp`).

### Pasul 6: Controlul Automat al Calității (Zero-Touch QC)
- **Verificare Matematică:** Verifică `SSIM = 1.00` pe zona etichetei față de Master și eroarea colorimetrică `CIE2000` $\Delta E_{00}$.
- **Auditor Vizual AI (`Gemini 2.5 Flash` Vision):** Analizează imaginea finală alături de mostra de referință și returnează JSON strict pentru artefacte (margini nenaturale lângă etichetă, textură ștearsă, pete).
- **Auto-Retry:** Dacă o imagine pică QC, se regenerează automat cu alt `seed` (până la 3 încercări); cazurile rare atipice merg în `output/De_Verificat/`.

---

## Comparație Stack Tehnic & Costuri Estimate (500 poze finale = 50 culori × 10 poze)

| Arhitectură | Flux | Cost estimat / 500 poze | Mentenanță | Potrivire |
| :--- | :--- | :--- | :--- | :--- |
| **1. Hybrid Python + `fal.ai` (`FLUX.2 Edit`) + Asamblare Modulară** | Recolorare AI pe 3 unghiuri (150 apeluri), pixel-lock etichetă, calibrare `OKLab`, asamblare pack-uri | **~\$4.50 – \$6.00** | Zero | **Recomandat comercial** |
| **2. Python / n8n + Google Batch API (`Gemini 3 Pro Image`)** | Procesare asincronă cu 50% discount + pixel-lock & calibrare în Python | **~\$5.00 – \$10.00** | Zero | Fire multicolore / degrade |
| **3. ComfyUI Serverless (`Flux.1 Fill` + `SAM2` pe RunPod / Modal)** | Pipeline GPU custom plătit la secundă | **~\$1.50 – \$3.00** | Medie (Docker) | Volum > 10.000 poze/lună |

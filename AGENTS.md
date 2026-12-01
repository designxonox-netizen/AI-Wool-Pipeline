# Pipeline Generative — Instrucțiuni pentru Agent

Acesta este proiectul **Pipeline Generative**, dedicat construirii unui sistem comercial complet automatizat pentru generarea imaginilor e-commerce de lână/ață (unghiuri multiple + pachete `1 buc`, `2 buc`, `3 buc`, `5 buc`, `10 buc`) pornind de la poze-mostră ale culorilor.

## Reguli de Lucru și Context

1. **Limba:** Comunică cu utilizatorul în **limba română** (clar, concis, orientat spre implementare practică și calitate comercială).
2. **Arhitectura agreată:** Citește [`ARCHITECTURE.md`](ARCHITECTURE.md) și [`README.md`](README.md) la începutul fiecărei sesiuni.
   - Sesiunea inițială de deep-research și proiectare are ID-ul `6c18f093-c512-4d1f-a03f-cc237d53883c`.
3. **Constrângerea critică a produsului:** Consistența absolută la nivel de pixel pentru **zoom, dimensiunea ghemului, unghiuri și eticheta specifică fiecărui articol** (protejată prin mască blocată `Mask_Eticheta` + *Hard Composite Guard*), plus acuratețea colorimetrică (`CIELAB` / `OKLab`, $\Delta E_{00}$).

4. **Alegerea modelului (Sonnet vs. Opus):** utilizatorul comută modelul manual cu `/model`. Agentul NU poate comuta singur, dar **îi semnalează explicit** (o linie, la începutul răspunsului) când merită schimbat:
   - **Sonnet** (implicit, ~80%): orchestratorul `input/` → `output/`, denumirea SKU, exportul WebP/JPEG; clientul Gemini (apeluri, reîncercări, salvare) și auditorul QC; mini-UI; instalări și erori de mediu pe Windows, rulat teste; modificări mici de configurație și documentație; mutarea pe PC-ul de birou.
   - **Opus**: analiza pozelor reale (negru prea gri, halou la mohair, margini de mască); algoritmii de culoare și măști (BiRefNet, eticheta, Gray Card, calibrarea melanj/lurex); erorile vizuale subtile, unde testele trec, dar poza nu arată bine; deciziile mari (e Gemini suficient pentru firele grele, structura pilotului); pilotul pe poze reale și reglajele de calitate.
   - **Regula:** se începe cu Sonnet. Agentul recomandă trecerea pe Opus când o problemă nu se rezolvă din 1–2 încercări sau când e vorba de calitatea imaginii, apoi recomandă revenirea pe Sonnet după ce problema e rezolvată.
   - Deja făcute pe Opus (2026-12-01): masca ghemului BiRefNet, detecția etichetei, Gray Card (Master), mini-UI. Următorul pas (orchestrator/export/SKU) → **Sonnet**.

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
10. **Hardware și locul de lucru (actualizat 2026-12-01):** acasă utilizatorul are **RTX 4070**, la birou **GTX 1060**. Dezvoltarea și pilotul se fac **doar acasă** până când pipeline-ul merge perfect. Producția zilnică rulează apoi **la birou**. De aceea:
    - tot ce intră în pipeline trebuie să meargă pe **GTX 1060 / CPU**; RTX 4070 doar grăbește dezvoltarea, nu e o cerință;
    - BiRefNet rulează prin ONNX Runtime cu **DirectML** (`onnxruntime-directml`, pe orice placă video DX12) și trece automat pe CPU; tot fără torch/CUDA;
    - nu se adaugă modele generative locale (FLUX/ComfyUI): n-ar rula la birou. Firele grele rămân pe Gemini;
    - înainte de trecerea la birou se rulează din nou `python -m src.check_setup`, testele și un lot de probă pe PC-ul de birou.
11. **Repo:** https://github.com/designxonox-netizen/AI-Wool-Pipeline (ramura `main`). Utilizatorul lucrează de pe mai multe calculatoare. `.env` NU e în repo și trebuie recreat din `.env.example` pe fiecare mașină.

### Progres implementare
- **Pasul 1 (Finalizat):** Mediu virtual `.venv`, dependențe (`requirements.txt`), configurație (`config/pipeline.yaml`, `src/config.py`) și script de diagnostic (`python -m src.check_setup`). Cheile API există în `.env` pe PC-ul de birou; cheia Gemini a fost testată și funcționează.
- **Pasul 2a (Finalizat, 2026-12-01):** modulele locale fără cost, testate pe Master-e sintetice (`pytest` — 18 teste; `python -m src.demo` → `output/demo/`):
  - `src/color.py` — sRGB/liniar/OKLab/CIELAB, ΔE00, mediane ponderate;
  - `src/recolor.py` — recolorare `uni`/`chenille`: umbrirea (luminanța liniară) din Master × albedoul din mostră, apoi calibrare OKLab (`oklab_calibration_strength`);
  - `src/composite.py` — Hard Composite Guard: `I' = I + a·(F' − F)` (fundal bit-exact, decontaminarea marginilor mohair), etichetă bit-exactă cu feather doar spre exterior;
  - `src/align.py` — aliniere ECC (pe hărți de muchii) a rezultatului AI pe Master;
  - `src/packs.py` — pachete 1/2/3/5/10 deterministe (rânduri 1, 2, 2+1, 3+2, 4+3+2+1), umbră de contact + ocluzie; ghemele cu etichetă nu se oglindesc/rotesc și stau în față la mijloc;
  - `src/qc.py` — fundal/etichetă bit-exacte + SSIM, ΔE00 pe mediană, distanța între palete (k-means + Hungarian) pentru multicolor/degrade;
  - `src/swatch.py` — balans de alb + expunere pe Gray Card 18% (zonă dată ca dreptunghi) și culoarea țintă robustă;
  - `src/imageio_utils.py` — citire/scriere sigure pe căi Windows cu diacritice;
  - `docs/GHID_FOTOGRAFIERE.md` — ghidul de fotografiere (Master + mostre).
  - Config: `preferred_engine` e acum `local_oklab` (uni, chenille) / `gemini_image` (restul); `fal-client` scos din `requirements.txt`.
- **Pasul 2b (Finalizat, 2026-12-01, acasă pe RTX 4070):** Master Template-ul (`python -m src.master init|build|edit <articol>`), 36 de teste `pytest`:
  - `src/segment.py` — BiRefNet ONNX (`general` implicit, `matting` pentru mohair, `lite` rezervă), din release-ul oficial ZhengPeng7/BiRefNet v1, descărcat în `models/` (gitignored; `python -m src.segment --download general`). DirectML → CPU automat. Rafinare la rezoluție completă cu guided filter; `clean_edge` / `soft_alpha`. Timp: ~7 s/unghi pe DirectML, ~11–30 s pe CPU;
  - `src/graycard.py` — detecție automată Gray Card (zonă uniformă, dreptunghiulară, neutră, mai închisă decât fundalul); `swatch.gray_card_gains` acceptă acum și mască;
  - `src/label_mask.py` — `Mask_Eticheta` după netezime + culoare (cromatică + albedo relativ la umbrire), Otsu, GrabCut, recuperarea textului de la margine; încredere 0..1;
  - `src/mask_editor.py` — mini-UI OpenCV (pensulă stânga/dreapta, GrabCut cu constrângeri, undo, reset);
  - `src/master.py` — balans de alb din `<unghi>_graycard`, încadrare deterministă (`masters.fill_ratio` = 0.70 din canvas 2048), măști, `Layer_Fundal_Umbra`, `preview.jpg` (măști + recolorare de probă), `template.json` (gains, crop, sha256 sursă, încredere, avertismente); `load_template()` pentru orchestrator;
  - **Convenție:** `Mask_Lana` = silueta întreagă a ghemului (fir + etichetă); eticheta se exclude prin `Mask_Eticheta`;
  - `src/console.py` — consola nu mai cade pe Windows la diacritice (cp1252).
  - Pe PC-ul de acasă `.venv` se creează cu `uv venv --python 3.12 .venv` (interpretorii Python din registru erau dezinstalați).
- **Pasul 3 (partea locală finalizată, 2026-12-01):** `python -m src.pipeline run [articol] [--cod ...] [--force] [--cpu]`, 46 de teste `pytest`:
  - `src/swatch.py::analyze_swatch` — Gray Card automat → balans de alb → ghemul izolat cu BiRefNet (cartonașul e ascuns înainte) → culoarea țintă; avertismente (fără cartonaș, zone arse, ghem mic, corecție mare);
  - `src/pipeline.py` — `input/<articol>/<cod>_<nume>.jpg` → `output/<articol>/<cod>/<articol>-<cod>-1buc-<unghi>` și `-<n>buc` (WebP + JPEG) + `raport.json`; ce pică la QC sau e nesigur → `output/De_Verificat/`; mostrele neschimbate sunt sărite; coduri duplicate refuzate; unghi cu etichetă dar fără mască blochează articolul;
  - `article.yaml` acceptă `color_types: {"117": multicolor}`; firele cu motor `gemini_image` sunt doar semnalate (`NECESITĂ GEMINI`), fără apeluri API;
  - detecția Gray Card cere `rectangularity ≥ 0.85` (un ghem neted era luat drept cartonaș);
  - ~40 s / culoare pe PC-ul de acasă (recolorare ~6 s/unghi la 2048 px, pe CPU) — optimizabil.
- **Următorul:** (1) analiza pozelor reale ale utilizatorului din `exemple/tinta/` și `exemple/brute/` (gitignored) → **Opus**; (2) clientul Gemini + auditorul QC (fără apeluri plătite fără confirmare); (3) opțional: mod `watch` pe `input/`.
- **De decis:** fundalul pozelor de 1 buc vine din Master (off-white la pozele reale), iar pachetele au alb pur `255` — probabil trebuie albit fundalul Master la `build` (păstrând umbra).
- **Prima probă pe poze reale (2026-12-01, Soft Kid-Silk, 75% mohair; `exemple/`, web 1400 px, fără Gray Card):**
  - `Mask_Lana` (BiRefNet `matting`) — foarte bună, inclusiv puful;
  - `detect_label` — **GREȘIT** (a ales firul din dreapta, încredere 0.329, peste pragul 0.3): de refăcut pentru etichete reale gri cu text → Opus;
  - recolorarea locală OKLab pe mohair, cu mască de etichetă desenată aproximativ — foarte promițătoare (negrul pierde textură); de validat față de o poză reală a aceleiași culori înainte de a scoate mohair-ul de pe Gemini;
  - ținte: pachet 5 = 3+2 (coincide), **pachet 10 = 5+3+2** (codul are 4+3+2+1), poza de 10 e 3:2; ghemele din pachete sunt văzute alt unghi decât frontalul de 1 buc → de ales: unghi Master dedicat pachetelor SAU recolorarea directă a pozelor de pachet (mai multe etichete în mască);
  - cheia Gemini NU e în `.env` pe PC-ul de acasă; utilizatorul așteaptă să i se spună când s-o adauge.
- **Sesiunea 2026-12-01 (seara, Opus) — date reale și validare:**
  - `exemple/site/<articol>/` — 428 de poze ale celor 11 linii Luca-S, luate prin conectorul Shopify (magazinul `luca-s.md`, doar citire) de pe CDN; `lucasyarns.com` blochează boții (403), NU se ocolește. Amazon: utilizatorul pune pozele manual în `exemple/amazon/`.
  - Pe site, fiecare culoare are **macro al firului** (toate culorile, același studio) + des **ghem 3/4 cu etichetă pe alb** → macro-urile pot fi mostrele de culoare (fără Gray Card), iar perechile macro+ghem real dau **validare obiectivă**.
  - `detect_label` refăcut: fără presupunerea „firul e majoritar” (pe Kid-Silk eticheta > 50%); candidați k-means + Otsu (ambele clase), GrabCut, apoi scor = dreptunghiularitate² × √arie × separare de culoare × **margine bruscă** (hârtie vs umbrire). Kid-Silk real: IoU 0.94, conf 1.0; sintetic: IoU 1.0; fără etichetă: conf 0.
  - `finalize_label_mask(..., image)` decojește marginea care seamănă cu firul; `label.feather_px: 0` (1.5 lăsa dungă de culoarea veche).
  - **Validare Premium Merino** (Master = ghem crem real 003; ținte = macro 012/028/024): ΔE00 generat-vs-ghem-real 2.6–5.9 ≈ ΔE00 macro-vs-ghem-real → recolorarea e fidelă macro-ului; eroarea vine din expunerea diferită macro/ghem → **de făcut: calibrare macro→ghem învățată din perechi, per articol**.
  - Culorile închise pierdeau textura → `recolor.restore_detail` + `detail_strength: 1.0` la uni/chenille (validat vizual vs ghem real). Rămâne: puf/variație de nuanță la nivel de fibră.
  - De făcut: albirea + neutralizarea fundalului Master (reflexia culorii vechi în umbra de pe podea), pachet 10 = 5+3+2, alegerea A/B pentru pachete.

### Decizie de arhitectură (2026-12-01, seara) — „Master perfect o dată, culori automat”
**Scopul de bază:** generarea automată a TUTUROR culorilor pentru TOATE articolele, consistent.
1. **Setul de ieșire per culoare:** `1buc-frontal` (cu etichetă, ca Soft Kid-Silk din `exemple/brute/`), `1buc-sus` (ghem rotund FĂRĂ etichetă, de sus, ca `exemple/referinte/1buc/luca-s-alpakita-38-ball.jpg`), `macro` (textura firului), `2buc` (un ghem peste altul), `3buc` (piramidă 2+1), `5buc` (3+2), `10buc` (5+3+2, 3:2 ca `exemple/tinta/`). Toate pachetele: același unghi, toate ghemele cu etichetă.
2. **O dată per articol (manual, aprobat de utilizator):** setul de poze perfecte = Master-ul articolului. Firul real e „botit”, deci Master-ul poate fi **generat cu Gemini** (poze reale ale firului ca exemple de textură, nu prin prompt), în culoare deschisă neutră; se generează variante, utilizatorul alege, apoi Master-ul se **îngheață ca fișiere** (textura nu se mai schimbă).
3. **Per culoare (automat):** `uni`/`chenille` (probabil și `mohair`) → recolorare locală OKLab a Master-ului (identic la pixel, $0, merge la birou). `multicolor`/`degrade`/`melanj`/`lurex` → Gemini cu Master + poze reale ale ghemului din 3–5 unghiuri ca referință → aliniere → doar `Mask_Lana`; QC paletă cu reîncercări, altfel `De_Verificat/`.
4. **Eticheta 100% reală:** NU se generează. Master-ul generat are banderolă goală; eticheta plată reală (fișier de tipar sau scanare) se deformează pe curbura banderolei, cu umbrirea din Master; textul rămâne pixeli originali.
5. **De construit:** aplicarea etichetei plate pe banderolă (multi-instanță în pachete), clientul Gemini cu referințe, ecran de aprobare a variantelor, ieșirea `macro`, pachete fallback 2 suprapuse / 10 = 5+3+2.
6. **Întrebări deschise:** sursa etichetelor (PDF de tipar?), articolul-pilot (Soft Kid-Silk sau Premium Merino), formele de ghem în cele 11 linii, preplata Gemini pentru pilot.


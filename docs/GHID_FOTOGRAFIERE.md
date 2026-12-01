# Ghid de fotografiere — Master-e și mostre de culoare

Pipeline-ul păstrează din Master **forma, umbrele, textura și eticheta**, iar din mostră ia **doar culoarea**.
De aceea Master-ul trebuie să fie perfect o singură dată, iar mostrele trebuie să fie **corecte colorimetric**, nu frumoase.

## Echipament minim

| Ce | De ce |
| :--- | :--- |
| Trepied (sau suport fix pentru telefon) | Unghiul și zoom-ul trebuie să fie identice între poze |
| **Gray Card 18%** (cartonaș gri foto, ~30–50 lei) | Corectează automat balansul de alb și expunerea |
| 2 lămpi LED cu lumină de zi (5000–5600 K, CRI ≥ 95) + difuzor / softbox | Lumină moale, fără umbre dure |
| Fundal alb mat (carton / hârtie foto, fără luciu) | Fundalul Master-ului rămâne în pozele finale |
| Telefon sau cameră cu **mod Pro / Manual** | Expunerea, focusul și balansul de alb trebuie blocate |

## Setările camerei (obligatorii)

1. **Mod Pro / Manual:** ISO fix (100–200), timp de expunere fix, **balans de alb fix** (ex. 5000 K). Nimic pe „Auto”.
2. **Dezactivează** HDR, „Scene optimizer”/AI, filtrele de înfrumusețare și modul portret.
3. **Focus manual** (sau blocat prin apăsare lungă), pe fibrele ghemului.
4. Format: RAW+JPEG dacă există; altfel JPEG la calitate maximă. Rezoluție: latura mică ≥ **2048 px** după decupaj.
5. Luminile ghemului **nu au voie să fie arse** (alb complet). Dacă zebra / histograma arată alb tăiat, scade expunerea.
6. **Nu schimba lumina și nici setările** între Master și mostre în aceeași sesiune. Dacă le schimbi, refă poza cu Gray Card.

## A. Master-ul (o singură dată per articol)

**Alege ghemul Master:** culoare **gri-deschis sau crem neutru**, fără pete și fire ieșite neglijent. Din el se obțin cel mai bine atât negrul intens, cât și albul.

Pentru fiecare unghi:

1. Fixează trepiedul și **marchează pe fundal locul ghemului** (bandă adezivă discretă, în afara cadrului final).
2. **Cadrul de calibrare:** pune Gray Card-ul exact unde va sta ghemul și fă o poză → `<unghi>_graycard.jpg`.
3. Scoate cartonașul, așază ghemul și fă poza Master → `<unghi>.jpg`. Ghemul ocupă ~60–70% din cadru și nu atinge marginile.
4. Fă 2–3 cadre identice; îl alegem pe cel mai clar.

**Cele 3 unghiuri** (le poți redenumi, dar păstrează regula etichetei):

| Unghi | Etichetă | Rol |
| :--- | :--- | :--- |
| `frontal` | **DA**, dreaptă și lizibilă | Poza principală; ghemul cu etichetă apare mereu în față la pachete |
| `semiprofil` (~45°) | DA | Variație, se poate folosi la pachete |
| `lateral` | **NU** (`has_label: false`) | Se poate oglindi / roti la pachete, ca să nu arate a clone |

Structura în proiect:

```
masters/<articol>/
    article.yaml          # display_name, default_yarn_type, angles (id, has_label, use_in_packs)
    frontal.jpg
    frontal_graycard.jpg
    semiprofil.jpg
    semiprofil_graycard.jpg
    lateral.jpg
    lateral_graycard.jpg
```

După ce pui pozele: `python -m src.master init <articol>` (creează `article.yaml`, verifică `has_label`),
apoi `python -m src.master build <articol>`. Se deschide câte o fereastră pentru fiecare etichetă:
verifică masca roșie, corectează cu pensula (stânga adaugă, dreapta scoate, `g` lipește pe contur), `Enter` salvează.
Controlul final: `masters/<articol>/template/<unghi>/preview.jpg`.

> Eticheta e aceeași pe toate culorile unui articol: o fotografiem o singură dată, pe Master,
> și e copiată pixel cu pixel în toate pozele finale. Asigură-te că e curată, dreaptă și fără reflexii.

## B. Mostra fiecărei culori noi (~30 secunde / culoare)

1. Aceeași lumină și aceleași setări ca la Master (sau măcar lumină de zi difuză, constantă).
2. **Gray Card-ul și ghemul în aceeași poză**, unul lângă altul, la aceeași distanță de lumină. Cartonașul plat, fără umbre sau reflexii pe el.
3. Close-up: ghemul ocupă cel puțin un sfert din cadru, focus pe fir; textura trebuie să se vadă.
4. Fără etichetă în zona folosită pentru culoare (o întoarcem sau o acoperim).
5. Salvează ca `input/<articol>/<cod_culoare>_<nume>.jpg` (ex. `input/merino100/042_verde_smarald.jpg`).

Apoi: `python -m src.pipeline run <articol>`. Rezultatele sigure ajung în `output/<articol>/<cod>/`,
cele de verificat în `output/De_Verificat/` (motivul e în `raport.json`). Codul = partea dinaintea primului `_`.
Pozele HEIC (iPhone) trebuie exportate ca JPEG.

**Fire speciale:**

- **Multicolor / degrade:** prinde în cadru **toate culorile, în proporțiile reale** (o tură completă a ghemului). Paleta se compară automat cu rezultatul.
- **Melanj:** destul de aproape cât să se vadă amestecul de fibre.
- **Lurex:** fă un cadru cu lumina din față și unul cu lumina laterală (să se vadă sclipirea).
- **Mohair:** pune ghemul pe fundal gri-mediu sau negru la mostră, ca să se vadă puful. La Master rămâne fundalul alb.

## Greșeli frecvente

- Lumină amestecată (fereastră + bec) → culori greșite chiar și cu Gray Card.
- Balans de alb pe „Auto” → fiecare culoare iese cu altă dominantă.
- Zoom digital sau mutarea trepiedului între unghiuri → măștile nu se mai potrivesc.
- Lumini arse pe ghemul Master → zonele albe nu mai pot fi recolorate corect.
- Fundal lucios → reflexii care intră în umbra de contact.

## Checklist înainte de sesiune

- [ ] Lămpi aprinse de ≥ 5 minute (culoare stabilizată)
- [ ] Mod Pro: ISO, expunere, WB și focus blocate
- [ ] HDR / AI / filtre oprite
- [ ] Gray Card curat, plat
- [ ] Trepied fixat, poziția ghemului marcată
- [ ] Cadrul de calibrare `_graycard` făcut pentru fiecare unghi Master

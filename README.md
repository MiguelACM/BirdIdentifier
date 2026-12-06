# Bird Identifier

[![Tests](https://github.com/MiguelACM/BirdIdentifier/actions/workflows/tests.yml/badge.svg)](https://github.com/MiguelACM/BirdIdentifier/actions/workflows/tests.yml)

Identify **400 common European birds** from a photo. The model runs **entirely in the
browser**, so photos never leave the device, and the app keeps working offline.
A learning project, from collecting the data to deploying the model.

**Try it: https://miguelacm.github.io/BirdIdentifier/**

<p align="center">
  <img src="docs/screenshot-desktop.png" alt="A European Robin identified at 98%, with country and month hints" width="560">
  &nbsp;
  <img src="docs/screenshot-phone.jpg" alt="The app on a phone: take a photo, or try one of six example photos" width="190">
</p>

- **77.3% top-1, 90.8% top-5** on almost 20,000 test photos it never saw, across 400 species
  (78.3% / 91.0% with location)
- **Location and season:** re-ranks look-alikes by how often each species is seen in that
  country and month (GBIF sightings), read from the photo's GPS or picked by hand
- **Knows when it doesn't know:** says when a photo doesn't look like a bird, is probably another
  bird species (an "other bird species" class), or is just too uncertain
- **Runs on the device:** a 16 MB int8 ONNX model in WebAssembly, about 1 s per photo
- **Offline and installable**, with a camera button on phones; English and Portuguese

## How it works

```mermaid
flowchart LR
  A[iNaturalist<br>research-grade photos] --> B[Dataset<br>400 species x 500 photos<br>+ other birds]
  B --> C[Fine-tune ConvNeXt-nano<br>Kaggle, 2x T4 GPUs]
  C --> D[ONNX export<br>int8, 16 MB]
  D --> E[Web app<br>ONNX Runtime Web]
  G[GBIF sightings<br>per country and month] --> E
```

- **ML:** PyTorch + [timm](https://github.com/huggingface/pytorch-image-models), fine-tuning a pretrained ConvNeXt-nano, exported to ONNX
- **Web:** plain HTML/CSS/JS with ONNX Runtime Web (WebAssembly), no build step, hosted on GitHub Pages
- **Data:** research-grade bird observations from [iNaturalist](https://www.inaturalist.org/); sighting counts from [GBIF](https://www.gbif.org/)

Screenshots use example photos from iNaturalist (CC0 / CC BY, credited in `web/examples.json`).

## Roadmap

- [x] Data pipeline: species list, photo download, train/val/test split
- [x] Training and ONNX export code (tested locally on a tiny subset)
- [x] Train on a GPU (Kaggle) and evaluate (v1, 100 species): **75.2% top-1, 90.1% top-5** on the test set
- [x] Web app: upload a photo and see the top 5 species, running locally in the browser
- [x] Re-rank predictions by location and season (GBIF sightings per country and month)
- [x] Scale up to 300 species, train longer (25 epochs) at higher resolution (288px) with
      more photos (500 per species): **76.5% top-1, 89.6% top-5** on the test set (v2)
- [x] Say when a photo is probably not one of the known species (confidence cutoff, measured
      on photos of other birds and of non-birds)
- [x] Tests and GitHub Actions CI (lint, unit tests, model/priors/labels consistency)
- [x] Offline and installable (service worker + web app manifest), camera button on phones
- [x] "Is this a bird?" check: logistic regression on the model's features, a second ONNX output
- [x] Train on two GPUs with DistributedDataParallel (fixes a memory leak in `nn.DataParallel`)
- [x] v3: 400 species and an "other bird species" class trained on 288 rarer species:
      **77.3% top-1, 90.8% top-5** on the 400 species' test photos
- [x] Try a separate "known species" check on the model's features: no better than the
      "other" class (measured on held-out species), so not shipped
- [ ] Recognise more species: the only clear way to stop look-alike unseen species being named
      as their known relatives

## Project layout

```
ml/
  src/
    inat.py             # small rate-limited iNaturalist API client
    fetch_species.py    # step 1: pick the top-N European species
    download_images.py  # step 2: download photos + license manifest
    make_splits.py      # step 3: deterministic train/val/test split
    package_dataset.py  # bundle data + code into < 2 GB zip parts for Kaggle
    train.py            # step 4: fine-tune a timm model (torchrun for several GPUs)
    export_onnx.py      # step 5: export to ONNX for the browser
    fetch_species_names.py  # species names in other languages (web/i18n/)
    fetch_gbif_priors.py    # location + season priors from GBIF (web/priors.json)
    make_country_grid.py    # GPS -> country lookup grid (web/country-grid.json)
    predict_split.py    # save the model's predictions on a split, for evaluation
    plot_history.py     # training-curve chart for this README (docs/)
    leak_probe.py       # finds what makes training gain memory (it was nn.DataParallel)
    eval_priors.py      # measure the priors and pick their weight
    eval_unknown.py     # measure how well it spots photos of species it doesn't know
    bird_check.py       # "is this a bird?" check on the model's features, added to the ONNX model
    known_check.py      # experiment: "is this one of my species?" check (not used, see README)
  tests/                # pytest: pipeline functions + consistency of the files in web/
  notebooks/
    train_kaggle.ipynb  # runs train + export on a free Kaggle GPU
  data/
    species.csv         # committed: the species list
    other_species.csv   # committed: rarer species for the "other bird species" class
    raw/                # ignored: downloaded images + manifest.csv
    splits/             # ignored: train/val/test CSVs + labels.json
web/
  index.html, style.css, app.js   # static site, no build step
  i18n.js, i18n/        # page text (EN/PT) and Portuguese species names
  location.js, exif.js  # location + season re-ranking, EXIF GPS/date reader
  sw.js, manifest.webmanifest, icons/  # offline support and home-screen install
  priors.json           # species share of GBIF sightings per country and month
  country-grid.json     # 0.1° grid for turning GPS coordinates into a country
  examples.json         # example photos (test set, CC0/CC BY, loaded from iNaturalist)
  model/                # committed: model.int8.onnx (16 MB), labels.json, config.json
tests/web/              # node:test tests for the web app's JavaScript helpers
docs/                   # README images: screenshots, training curve (+ its data)
.github/workflows/      # pages.yml deploys web/; tests.yml runs lint + tests on every push
```

## Building the dataset

```bash
cd ml
pip install -r requirements.txt

# the 400 most-observed European species (keeping an existing list's order), plus the rarer
# species after them for the "other bird species" class
python -m src.fetch_species --top 400 --keep data/species.csv --others data/other_species.csv
python -m src.download_images --per-species 500                          # -> data/raw/ (resumable)
python -m src.download_images --per-species 3 --species data/other_species.csv
python -m src.make_splits                                                # -> data/splits/
```

The full download (400 species x 500 photos at 500px, plus about 1,300 "other" photos) is
about 200k images and 22 GB, and takes a few hours (photos already downloaded are kept).
You can stop and restart it at any time; only one download can run at once. Add `--verify`
to re-check every saved image first. Three of the new species have fewer than 500 photos
(Demoiselle Crane 393, Long-tailed Rosefinch 289, Pin-tailed Sandgrouse 261): their
observations come from few people, and the per-observer cap below stops there.

Design choices worth knowing about:

- **One photo per observation:** several photos of the same bird would be near-duplicates
  and could leak between the train and test sets.
- **Max 3 photos per observer per species:** keeps a few prolific users from dominating
  a class with one camera, location and style.
- **Hash-based splits:** a photo's split depends only on its observation ID, so downloading
  more data later never moves existing photos into a different set.
- **"Other bird species":** the 428 species after the top 400 (with at least 3 observations)
  get 3 photos each and form one extra class. 140 of them, chosen by a hash of their taxon
  ID, are kept out of training entirely and appear only in the test set, so the test shows
  how the model handles birds it has truly never seen.

## Training

The model is `convnext_nano.in12k_ft_in1k` from timm (15M parameters, pretrained on
ImageNet-12k), fine-tuned at 288×288 for 25 epochs with AdamW, warm-up + cosine
learning-rate schedule, label smoothing and mixed precision. Training needs a GPU, so it
runs on Kaggle, on both of its T4s:

1. `python -m src.package_dataset` writes `ml/dist/bird-identifier-data-1.zip`, `-2.zip`, …
   (data + code in parts of 1.9 GB). Photos are shrunk to a 320px short side, which is
   plenty for 288px training. Each part stays under 2 GB because larger zips use the ZIP64
   format, which Kaggle rejects. After adding species, `--add-to-existing` packs only the new
   photos into new parts (v3 added `-5` and `-6`, 2.3 GB), and the notebook uses the splits
   from the newest part.
2. Upload all the parts to **one** Kaggle Dataset.
3. Import `ml/notebooks/train_kaggle.ipynb` into Kaggle, attach the dataset, and turn on
   GPU T4 x2 and internet access. Then use *Save & Run All* (v3: about 8 hours in one session).
4. Download `bird-model.zip` from the notebook output. It contains `model.onnx`,
   `model.int8.onnx`, `labels.json`, `config.json`, the metrics and the `best.pt` they were
   made from (the notebook checks that its epoch matches the test results).

Two things make long Kaggle runs survivable:

- **Resuming:** every epoch saves `last.pt` (weights, optimiser and schedule state). Attach a
  stopped run's output (or a zip of its `runs/` folder) to the notebook and it carries on
  from the last finished epoch. Newer code can be added to the dataset as a small
  `code/src/` zip, so the photos don't need uploading again.
- **A memory leak, found and fixed:** in v1 and v2 the training process gained about
  1.7 MB of RAM per step on Kaggle (~3 GB per epoch) until the container was killed, after
  about 8 epochs. It was not the DataLoader workers or `pin_memory`. `python -m src.leak_probe`
  (an optional notebook cell) trains in short bursts with one ingredient switched off at a
  time, on Kaggle's 2x T4:

  | configuration | RAM growth per step |
  |---|---|
  | as in training (photos, DataLoader workers, 2 GPUs, mixed precision) | +1.63 MB |
  | random data or one fixed batch instead of photos | +1.62 MB |
  | without channels_last | +1.61 MB |
  | without mixed precision (AMP) | +0.83 MB |
  | **one GPU (no `nn.DataParallel`)** | **0.00 MB** |

  The leak was in `nn.DataParallel`, which runs each GPU's share of a batch in new threads
  on every step (Python-level allocations were tiny, so it is native memory). Training now
  uses **DistributedDataParallel**: `torchrun` starts one process per GPU, each takes half
  of every batch and half of the validation photos, and gradients are averaged after each
  backward pass. In the v3 run, RAM stayed flat at 4.2–4.7 GB for all 25 epochs, with no
  restarts, and an epoch took about 14 minutes including validation, a little faster than
  with `nn.DataParallel`. As a safety net, `train.py` still saves and asks for a restart
  (a `RESTART` file in its run folder) after any epoch that ends above 16 GB, and the
  notebook carries on from `last.pt` in the same folder. (The v2 run started a new folder
  on every restart, so the `best.pt` downloaded with it was from an earlier restart, not the
  deployed model.) As a last resort it stops cleanly above 24 GB, still testing and
  exporting the best checkpoint.

For a quick local check without a GPU (very slow, but tests the whole pipeline):

```bash
python -m src.train --limit-per-class 3 --epochs 1 --batch-size 16
python -m src.export_onnx runs/<run>/best.pt
```

### Results

**v3:** 400 species plus "Other bird species", 500 photos each (the other class: 665
training photos from 288 species), 288px, 25 epochs on 2× T4 with DistributedDataParallel,
in one 8-hour Kaggle session (most of the first hour was spent reading the photos for the
first time). The best epoch was the last one:

![Validation top-1 and top-5 accuracy per epoch for v3](docs/training-curve.svg)

Measured with the int8 model the browser uses (`python -m src.predict_split val test`):

| test set | top-1 | top-5 |
|---|---|---|
| **400 species** (19,943 photos) | **77.3%** | **90.8%** |
| … the 300 species from v2 | 76.7% | |
| … the 100 new species | 79.1% | |
| all 401 classes, including "other" (20,455 photos) | 75.6% | 89.5% |

Validation, 400 species: 77.1%. With a third more species, the old ones held their accuracy
(v2's int8 model: 76.8%) and the new ones, often distinctive birds, did better. The
"other" class is the weak spot: it wins on only 8% of its test photos (see below). The
hardest pairs are ones birders also argue over: Taiga and Tundra Bean Goose, Scopoli's and
Cory's Shearwater, Whooper and Tundra Swan, Western and Eastern Black-eared Wheatear, Common
and Pallid Swift. The hardest species are Common Tern (47%), Spanish Imperial Eagle (49%),
European Pied Flycatcher and Manx Shearwater (51%); Black Swan, Eurasian Pygmy-Owl, Wood
Duck and Great Gray Owl score 98–100%.

**v2:** 300 species, 500 photos each, 288px, 25 epochs on 2× T4 (`nn.DataParallel`, three
Kaggle sessions because of the memory leak). Validation 76.6% / 89.7%, test 76.5% / 89.6%.
The mistakes were mostly between Marsh, Blyth's Reed and Booted Warblers, the treecreepers,
Chiffchaff and Willow Warbler, House and Italian Sparrows, and the large gulls. Its training
history is in `docs/training-history-v2.csv`.

**v1:** 100 species, 300 photos each, 224px, 12 epochs on a Kaggle T4 (about 85 s per epoch):

| | top-1 | top-5 |
|---|---|---|
| validation | 75.9% | 91.2% |
| test | 75.2% | 90.1% |

Validation accuracy was still rising at the last epoch. Most errors were between species that birders also find hard: large gulls (Herring,
Yellow-legged, Lesser Black-backed), crows (Rook, Carrion Crow, Raven), kites and harriers,
and Little vs Great Egret. Distinctive birds (flamingo, heron, swan, moorhen) score above 90%.

The exported ONNX model includes normalisation and softmax. The browser passes in a
288×288 RGB image scaled to 0–1 and gets back one probability per class, plus the bird check.

## Web app

A static page (plain HTML/CSS/JS) that runs the model with
[ONNX Runtime Web](https://onnxruntime.ai/docs/tutorials/web/) (WebAssembly). The photo
is first classified using the same centre square as the validation transform, on the
device, in about 1 s. A **crop box** shows exactly what the model sees. Users can drag it
onto the bird or resize it from a corner (also with the arrow keys and +/-), and the model
re-runs on the new crop when they let go. This matters for small or off-centre birds,
which the centre square often misses. After a prediction, the page loads a reference
photo and Wikipedia link for each suggested species from the iNaturalist API. Only species
IDs are sent, never the photo.

The page is available in **English and Portuguese**. It follows the browser's language, and
an EN | PT switch at the top remembers the visitor's choice. Page text lives in
`web/i18n.js`. Portuguese species names (the names used in Portugal) come from iNaturalist
via `python -m src.fetch_species_names --locale pt --place 7122 --lang pt`, which writes
`web/i18n/species.pt.json`. In Portuguese, Wikipedia links point to pt.wikipedia.org.

**Offline and installable.** A service worker (`web/sw.js`) saves the page, the model and
ONNX Runtime the first time they load, so later visits start straight away and work with no
signal, out in the field. The site's own files are fetched from the network first (with a
4 s timeout), so a new deploy shows up as soon as you're online; ONNX Runtime has its version in
the URL, so it is served from the cache. With `web/manifest.webmanifest` and the icons in
`web/icons/`, phones offer **Add to home screen**, and the app then opens in its own window.
On phones and tablets, a **Take a photo** button opens the camera directly. Reference photos,
example photos and Wikipedia links still need a connection.

### Location and season

A photo alone can't separate some look-alikes, but where and when it was taken often can:
a large pale gull in Portugal is far more likely to be a Yellow-legged than a Herring Gull,
and a swallow in Germany in January is unlikely. Once a country is set, the page re-ranks
the model's guesses with how often each species is recorded there in that month:

    p(species | photo, place, month)  ∝  p_model(species | photo) × p_prior(species | place, month)^w

- **Where the location comes from:** the photo's own EXIF GPS position and date, when it has
  them (read in the browser by `web/exif.js`, so they never leave the device), or a country
  and month picked by the visitor. A hand-picked country is remembered; the month defaults to
  the current one. Hints are off until a country is known. Example photos use the country
  and month of their iNaturalist observation.
- **Priors:** `python -m src.fetch_gbif_priors` asks [GBIF](https://www.gbif.org/) for the number
  of records of each species in each of 52 European countries and each month (624 requests),
  and stores each species' share of the country-month total in `web/priors.json` (630 KB,
  ~210 KB compressed). It asks for all bird records at once and picks out the model's
  species, because listing 400 species in the URL makes it too long for GBIF. The "other
  bird species" class gets every remaining bird record: about 0.5% of sightings in Germany,
  2.6% in Portugal and 9.4% in Cyprus, on a migration route at the edge of Europe. Using shares rather than raw counts removes most of the "more birders
  in Britain" effect. Months with few records lean on the country's whole year, and small
  countries on Europe as a whole (additive smoothing). Russia only counts records west of the
  Urals (60°E), so Siberian birds don't skew European Russia. Turkey is left out, as almost
  all of it is in Asia.
- **GPS to country:** `python -m src.make_country_grid` rasterises
  [Natural Earth](https://www.naturalearthdata.com/) country borders onto a 0.1° grid
  (34 KB, run-length encoded), with sea cells near a coast given to the nearest country, so
  no online reverse-geocoding service is needed.
- **Display:** species with few records there and then get a "few records" note, and if the
  location changed the top match, the page says what the photo alone would have picked.

**Does it help?** `python -m src.eval_priors` uses each test photo's real iNaturalist location
and date. It picks the weight `w` on the validation set (0.5 for v3, 0.7 for v2; anything
from 0.4 to 0.7 is within 0.1 points), then measures on the test set (int8 model):

| test set, 400 species (19,943 photos) | top-1 | top-5 |
|---|---|---|
| photo only | 77.3% | 90.8% |
| + country and month | **78.3%** | **91.0%** |

On all 401 classes: 75.6% → 76.3% with the whole year's prior → 76.7% with the month.
98% of test photos were taken in a covered country (24% of them in European Russia). The
gain (+1.0 point) is about the same as v2's (+1.1) and smaller than v1's (+2.1): a better
model leaves fewer mistakes that location can fix. A weight above 1 starts to hurt: the
prior then overrules clear photos of birds that are simply rare in that place.

**Not one of my species?** The model always picks one of its classes, even for a fox, so the
page has three warnings, most specific first:

1. **"This doesn't look like a bird"**: the bird check (below) is under its cutoff.
2. **"Probably another bird species"**: the "other bird species" class gets at least 10% of
   the probability, after location (which knows where unusual birds turn up).
3. **"Probably not one of the species I know"**: the best match on the photo alone is below 40%.

Each one lists the closest matches instead of "top matches". Measured on the v3 test photos:
the 140 species never used in training, the 400 known species, and 1,050 non-birds:

| warning | never-seen species warned | known-species photos warned (correct ones) |
|---|---|---|
| "another species", P(other) ≥ 0.2 | 15% | 0.4% (0.1%) |
| **"another species", P(other) ≥ 0.1** | **18%** | **0.7% (0.3%)** |
| "another species", P(other) ≥ 0.05 | 22% | 1.4% (0.7%) |
| low confidence, best match < 40% | 38% | 14.7% (4.9%) |
| **either of the two** | **45.5%** | |

The "other" class rarely steals a known species, but it also misses most birds it has
never seen: with only 665 training photos spread over 288 very different species, it has no
consistent look to learn. Never-seen species that resemble a known one are named as that
one with about 90% confidence: Barrow's Goldeneye as Common Goldeneye, Oriental Cuckoo as
Common Cuckoo, Chilean Flamingo as Greater Flamingo. It does well on birds unlike any of the
400, such as an Upland Goose (93% "other").

**A negative result: a "known species" check.** Like the bird check below, `python -m
src.known_check` trains a logistic regression on the model's 640 features (plus its top
probability) to tell the 400 species from other birds: 521 photos of other species and 1,200
of known ones, none of them seen by the species model, with the 140 held-out species kept for
testing only. It separates never-seen species from known ones no better than the "other"
class already does (area under the ROC curve 0.74 vs 0.75, and 0.73 for the top
probability). Added to the existing warnings it would reach 50.5% instead of 42.6% of
never-seen birds, but warn on 16.2% instead of 14.2% of known-species photos, mostly ones
the model got right. So it is not used: in the model's feature space, a Barrow's Goldeneye
simply sits next to Common Goldeneyes. Telling them apart would take photos of those species
in training, i.e. more species, not a smarter check.

**Is this a bird?** The low-confidence warning catches 75% of non-birds, but only by luck:
nothing tells the model what a fox is. So a second, tiny model answers just that question.
`python -m src.bird_check` (four resumable steps, all on a CPU; `--model` and `--tag` run it
for a new model before it goes live):

1. **fetch** downloads 3,000 iNaturalist photos of mammals, insects, spiders, reptiles,
   amphibians, plants, fungi, molluscs and fish, plus 600 birds of species outside the list
   (they are still birds). None of them overlap the test photos.
2. **features** runs the int8 model over them, and over 5 photos of each class, keeping the
   640-number vector that feeds its species layer.
3. **train** fits an L2-regularised logistic regression (NumPy, Newton's method, balanced
   classes, regularisation picked by 5-fold cross-validation) on those vectors.
4. **add** appends it to `web/model/model.int8.onnx` as a second output, `bird`: one matrix
   product, an add and a sigmoid after the features (2.8 KB). The species output is
   byte-for-byte unchanged, so nothing has to be retrained.

Below `bird_cutoff` (0.3, in `web/model/config.json`) the page says the photo doesn't look like
a bird. Measured on photos the check never trained on (v3 model):

| cutoff | known-bird photos rejected | other bird species rejected | non-birds caught | non-birds warned by any check |
|---|---|---|---|---|
| 0.2 | 2.8% | 2.0% | 83.0% | 94.3% |
| **0.3** | **3.7%** | **3.4%** | **87.0%** | **95.9%** |
| 0.5 | 5.9% | 5.6% | 91.6% | 97.2% |

Most rejected bird photos are hardly bird photos: a single feather, a screenshot, dead birds,
or a bird hidden in leaves. Mammals are the hardest group (78% caught at 0.5), amphibians and
fungi the easiest (96–99%). The test set has 1,203 known-species photos from the validation
split, 1,197 photos of other birds and 1,050 non-birds.

Six **example photos** (`web/examples.json`) let visitors try it without a photo of their own.
They come from the test set, so the model never saw them during training, and are CC0 / CC BY
licensed, credited and loaded from iNaturalist. With location all six are correct; without it,
the juvenile Herring Gull is taken for a Spotless Starling, which shows why the hints help.

By default it uses the **int8-quantised** model: 16 MB instead of 61 MB, with no
measurable loss (v3 test set, all classes: 75.6% top-1 vs 75.1% for the PyTorch model). The model is committed
in `web/model/` (non-commercial use only, see [web/model/README.md](web/model/README.md)).

Run it locally:

```bash
python3 -m http.server 8000 --directory web   # then open http://localhost:8000
```

To replace the model with a newly trained one:

```bash
cd ml && python -m src.export_onnx runs/<run>/best.pt --out ../web/model --int8
```

The site is published to GitHub Pages by `.github/workflows/pages.yml` whenever `web/`
changes on `main`.

## Tests

GitHub Actions runs these on every push and pull request
([.github/workflows/tests.yml](.github/workflows/tests.yml)):

```bash
cd ml && pip install pytest ruff && ruff check . && pytest   # Python, no PyTorch needed
node --test "tests/web/*.test.mjs"                           # JavaScript (Node 22+)
```

Besides unit tests for the pipeline (splits, GBIF smoothing, GPS-to-country, image
preprocessing), they check that the files in `web/` belong together: the model's output size
matches `labels.json`, and the priors, Portuguese names and example photos cover exactly the
same classes, every file the service worker saves for offline use exists, and the model has
its `bird` output. That catches a half-updated model before visitors do.

## Data and licensing

Photos come from iNaturalist users under a mix of licenses (CC0, CC BY, CC BY-NC,
and some all-rights-reserved). They are **not** included in this repository.
Location priors are derived from occurrence counts on [GBIF.org](https://www.gbif.org/), and
country borders come from Natural Earth (public domain).
The scripts download them for personal, non-commercial study, and
`data/raw/manifest.csv` records the license and author of every image.
Any trained model weights shared from this project are for non-commercial use only.

The scripts follow iNaturalist's API guidance (about 1 request per second).
Please keep it that way if you change them.

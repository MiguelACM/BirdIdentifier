# Model files

The model the web app uses:

| File | What it is |
|---|---|
| `model.int8.onnx` | `convnext_nano.in12k_ft_in1k` fine-tuned on 400 European bird species plus an "other bird species" class, int8-quantised (15.7 MB). Input: 1×3×288×288 RGB in 0–1. Outputs: `probs`, 401 softmax probabilities, and `bird`, the probability that the photo shows a bird. Normalisation is built in. |
| `labels.json` | Class index → iNaturalist taxon ID, scientific name, common name. The last class (taxon 3, Aves) is "Other bird species", marked `"other": true`. |
| `config.json` | Preprocessing settings (resize the short side to 303, centre-crop 288) and the cutoffs the app uses: `bird_cutoff` (0.3) and `other_cutoff` (0.1). |

Test-set accuracy of this int8 model on the 400 species: 77.3% top-1, 90.8% top-5 (78.3% /
91.0% with location priors). See the main README for how it was trained and measured.

## License

The weights were trained on iNaturalist photos, most of which are licensed CC BY-NC
or all-rights-reserved. The model is therefore shared **for non-commercial use only**,
for learning and demonstration. The training photos themselves are not included in
this repository.

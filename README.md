# BRIGHT | Building damage assessment from satellite imagery

**Wes Siler · Independent research · December 2026**  
[Read the five-page research brief](BRIGHT-Research-Brief.pdf) · [Results](results) · [Scoring implementation](score.py)

## Local three-class segmentation benchmark · Experiment 41I

The official evaluator ran locally on 142 reused validation images from Morocco (116) and Libya (26). These are exploratory results with no hidden-test submission.

| System | Reported mask mAP (100) | Mean class AP (1,500) |
|---|---:|---:|
| Generation 2 Strong | 3.0067% | 3.0067% |
| Generation 3 Hybrid | 4.0750% | 4.0750% |
| Generation 4 Equal | **6.8608%** | **8.5544%** |
| Generation 4 T2 | 6.5727% | 8.3191% |

The evaluator uses different per-image, per-category detection caps for headline mAP and class AP. [Full results by cap](results/official_local.csv)

Both Generation 4 variants scored three hypotheses for each of 11,006 masks. Equal divided detector confidence by three. T2 used radar and geometry to weight the classes. T2 improved damaged and destroyed AP but lost enough intact AP to lower overall mAP.

## From satellite imagery to damage labels

```mermaid
flowchart LR
  A[Pre-event optical] --> B[Gen 4 Mask R-CNN]
  B --> C[Building masks and scores]
  C --> D[Six geometry features]
  C --> E[Crop radar around each mask]
  F[Post-event SAR] --> E
  E --> G[ResNet-18]
  G --> H[T2 ensemble]
  D --> H
  H --> I[Rank three damage classes]
  C --> I
```

## Where the models fail · Experiment 42B

The [comparison script](BRIGHT_42B.py) renders optical imagery, radar, reference masks and both models on the same grid. Two scenes from the earlier visual review illustrate different errors. Each 4× zoom maximizes affected reference pixels on a 32-pixel grid. The scenes illustrate failure modes and cannot estimate error rates.

| Scene | Reference buildings | Gen 2 Strong displayed | Gen 4 T2 displayed | What the zoom shows |
|---|---:|---:|---:|---|
| Morocco earthquake 309 | 34 | 43 | 45 | Both models label parts of the damaged complex beside the sports field as intact. |
| Libya flood 32 | 190 | 100 | 117 | T2 marks some reference-intact rooftops as destroyed. |

Counts cover the full tile. Reference counts exclude crowds. Gen 2 filters class scores at 0.50 and has a 100-detection ceiling. Gen 4 filters building scores at 0.50 and displays the highest T2 class. These counts cannot measure recall. The benchmark above scores all three Gen 4 hypotheses.

To regenerate the figures in the original Colab environment, run `%run /content/BRIGHT_42B.py`. The script needs the BRIGHT imagery, benchmark ground truth, manifest and frozen outputs from experiments 39C, 39D, 41E and 41G in their original Drive layout. It checks prediction hashes and writes a PDF, two PNGs and a selection CSV. The repository omits those private inputs.

## Earlier detector comparison · Experiments 39D–40F

How much of a better damage score comes from learning which buildings are damaged? A controlled comparison on 142 images from Libya and Morocco used the same 6,284 detector masks throughout.

| Scoring rule | Prediction records | Three-class mask mAP |
|---|---:|---:|
| Original Mask R-CNN labels | 6,284 | 3.0067% |
| Three labels per mask, equal weights | 18,852 | 3.7628% |
| Three labels per mask, learned weights | 18,852 | 4.0750% |

The system gained 1.0682 percentage points. Expanding the candidate set accounted for 0.7560 points along this comparison path. Learned ranking added 0.3122 points, improving damaged and destroyed AP while reducing intact AP. Ranking three hypotheses per building does not yield three distinct buildings or a single operational decision.

## Methods and limits

- **Experiments 39D and 40B–F.** A four-channel detector used pre-event RGB and post-event radar. T2 combined a 512-dimensional radar embedding with six geometric features. Three MLPs trained with seeds 42, 123 and 2026 contributed equal-weight softmax probabilities. Detector confidence multiplied each class probability. Twenty global row shuffles gave mean mAP 3.0022% and maximum 3.1312%. Shuffling can break image and event structure. This exploratory benchmark was reused to compare 24 configurations. The official evaluator ran locally. There was no hidden-test submission.
- **Experiments 37E and 38E.** Binary classification used annotated building locations. SAR-only AUC fell from 0.7311 internally to 0.5312 externally. The internal sample was balanced within image. The external sample had natural class frequencies and excluded 45 empty masks. Both population design and geography changed. Intervals in transfer.csv use 10,000 paired image bootstrap draws stratified by event. Only two external events were available.
- **Experiment 41D.** A separate RGB-only building detector reached **41.8310% class-agnostic mask AP** at epoch eight, the best of [eight epochs](results/training.csv). On 101 development images with 13,561 evaluable masks, AP50 was 72.99%, AP75 was 43.76% and average recall was 51.53%. Experiment 41I evaluated three-class predictions on the separate 142-image benchmark.

## Run the scoring step

Python 3.10+ works with JSON inputs. NumPy is required only for .npy probabilities. Each detection needs image_id, category_id, score and COCO segmentation. Supply aligned rows in intact, damaged, destroyed order. Verify row identity upstream because equal lengths alone cannot detect reordered predictions.

```bash
python -m unittest -v
python score.py detections.json probabilities.json ranked.json
python score.py detections.json probabilities.json control.json --mode equal
python score.py detections.json probabilities.json prior.json --mode prior
```

The CLI writes a new file and refuses to overwrite an existing output. It implements the ranking step reconstructed from the experiment code. Tests use synthetic inputs. Recomputing the published metrics requires the source imagery, splits, model outputs and evaluator. The CSV files summarize recorded runs. This release omits training notebooks, weights, raw imagery and labels.

## Provenance

Project data reference: [BRIGHT instance challenge archive](https://zenodo.org/records/20072020). Local runs used the CVPRW26 instance annotations and paired sensors. Consult the original provider for data access and terms. Generative AI assisted with Python implementation, debugging, analysis and writing. This independent project makes no claim of official endorsement or competition placement.

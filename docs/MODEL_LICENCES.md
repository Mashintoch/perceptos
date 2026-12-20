# Model licences

perceptos downloads model weights at runtime; none are part of the package. For every
model, the **code**, the **weights** and the **training data** each have their own terms,
and a model is only as safe as the weakest of the three. This page explains the licence
class each model gets, and why.

This is an engineering summary with sources, not legal advice. If you use perceptos
commercially, have your own counsel read it, especially the Amber rows. Last checked
2026-12-03 against the sources linked below.

The per-model table (licence, class, commercial-safe flag, extra, training data) is in the
[README](../README.md#model-licence-table) and in `perceptos models list`; both come from the
registry in `src/perceptos/models/spec.py`.

## Licence classes

| Class | Meaning | Use |
|---|---|---|
| **Green** | Permissive code and weights, and training data the publisher owns, collected with consent, or licensed for commercial use | Default |
| **Amber** | Permissive code and weights (an explicit commercial grant from the publisher), but the training data has research-only terms, or the publisher doesn't say what it is | Default only where no Green model is good enough, listed with the caveat |
| **Red** | Weights or code that forbid or restrict commercial or network use (AGPL, CC BY-NC, research-only, "out of scope for deployed use") | Never a default. Opt-in extras that self-hosters install themselves, labelled `restricted` in the registry and `perceptos models list`. Never served by PerceptOS Cloud |

What the classes do in the engine:

- **Green and Amber** models can be defaults. Amber is used only where no Green model is good
  enough; only BlazeFace (faces) is Green today.
- **Red** models install only through a named extra (`perceptos[ultralytics]`,
  `[deepface]`, `[insightface]`, `[noncommercial]`), warn once per process when they load,
  and are refused by `perceptos serve` unless `PERCEPTOS_ALLOW_NONCOMMERCIAL=1`.
- `commercial_safe=False` is set on every Red model and on YuNet (Amber weights, but trained
  on WIDER FACE, which is CC BY-NC-ND). PerceptOS Cloud never serves those models.

## Dataset terms

| Dataset | Terms, quoted | Source | Used by |
|---|---|---|---|
| **COCO** | Annotations "licensed under a Creative Commons Attribution 4.0 License". Images: "The COCO Consortium does not own the copyright of the images. Use of the images must abide by the Flickr Terms of Use. The users of the images accept full responsibility for the use of the dataset" | [cocodataset.org/dataset/termsofuse.htm](https://cocodataset.org/dataset/termsofuse.htm) (the fragment the site's `#termsofuse` tab loads) | RF-DETR, RF-DETR-Seg, D-FINE, RT-DETR, YOLOX, ViTPose, RTMPose |
| COCO per-image licences | Every image carries one of 8 licences. In `image_info_test-dev2017.json`, 14,142 of 20,288 images (70%) are BY-NC-SA, BY-NC or BY-NC-ND 2.0; the rest are BY, BY-SA, BY-ND or "no known copyright restrictions" | [image_info_test2017.zip](http://images.cocodataset.org/annotations/image_info_test2017.zip), `licenses` field (I didn't download the 241 MB train annotations; train2017 is expected to be similar but that is **not checked**) | as above |
| **ImageNet** | "Researcher shall use the Database only for non-commercial research and educational purposes." "If Researcher is employed by a for-profit, commercial entity, Researcher's employer shall also be bound by these terms" | image-net.org refused connections; read from the Wayback Machine copy of [download.php, 2026-10-03](http://web.archive.org/web/20261003143600/https://www.image-net.org/download.php) and [download-images.php, 2026-05-20](http://web.archive.org/web/20260520214923/https://image-net.org/download-images.php) ("ImageNet does not own the copyright of the images") | ImageNet-1k classifiers (timm `*_in1k`, EfficientNet-Lite0); Falconsai's ViT base (ImageNet-21k, per its card); many detector backbones (not checked one by one) |
| **WIDER FACE** | "License: Creative Common License (cc by-nc-nd)" | [shuoyang1213.me/WIDERFACE](http://shuoyang1213.me/WIDERFACE/) (HTTP only; HTTPS fails; [archived 2026-11-16](http://web.archive.org/web/20261116002641/http://shuoyang1213.me/WIDERFACE/)) | YuNet, SCRFD/InsightFace, most open face detectors |
| **Objects365** | "The Objects365 dataset is available for the academic purpose only." Annotations CC BY 4.0; images under the Flickr Terms of Use; "You will NOT distribute the above images" | [objects365.org/download.html](http://www.objects365.org/download.html) | RF-DETR and RF-DETR-Seg pre-training (paper, Appendix A); D-FINE `_obj2coco` weights |

**What that means.** None of these terms grant a commercial licence to the images. COCO and
Objects365 put the responsibility on the user of the images; ImageNet and Objects365 are
explicitly non-commercial or academic; WIDER FACE is NC-ND. Whether a model's *weights* are
a derivative of its training images is an open legal question, and the publishers release
these weights under Apache-2.0 or MIT. Commercial APIs commonly serve COCO-trained models.
That residual risk is what the Amber class labels. Most detection and segmentation
backbones were also pre-trained on ImageNet or a similar set before COCO, which is the same
grey area.

"HF API" below means `https://huggingface.co/api/models/<id>` (`cardData.license`); a GitHub
licence comes from the repository's LICENSE.

## Defaults and why

| Task | Default | Class | Reason (one line) |
|---|---|---|---|
| detect | RF-DETR Nano (Apache-2.0); RF-DETR Small (more accurate) builds locally | Amber | Apache weights, but pre-trained on Objects365 (academic only) and fine-tuned on COCO (70% NC-licensed images) |
| classify | SigLIP 2 base/16-224, zero-shot over our own curated label list | Amber | Apache weights, but WebLI is web-scraped image–text data with no consent or licence statement, the same class as DataComp |
| segment | RF-DETR-Seg Nano | Amber | Same data chain as detect, plus SAM2 pseudo-masks (SAM2's training data includes SA-1B, which is research-only) |
| pose | MediaPipe Pose Landmarker Full | Amber | Google's card: Apache, but only 30K of the training images are stated as consented; the 85K fitness images have no stated source |
| ocr | PP-OCRv5 mobile (det + rec) via RapidOCR on ONNX Runtime | Amber | Apache weights; the report names the data only as PDFs, e-books, synthesis and ERNIE auto-labels, with no sources or licences |
| faces | MediaPipe **BlazeFace full-range** | **Green** | Google's card: Apache, trained and evaluated on 100K+ consented images |
| faces (opt-in extra) | YuNet 2023mar, `perceptos[yunet]`, not commercial-safe | Amber | MIT weights, but trained on WIDER FACE, which is CC BY-NC-ND |
| moderate | Marqo nsfw-image-detection-384 (nudity) + SigLIP 2 zero-shot categories (violence, weapons, drugs, gore, hate symbols) | Amber | Apache; Marqo doesn't describe its dataset; SigLIP 2 as above |
| depth | Depth Anything V2 **Small** | Amber | Apache (Small only), but its pseudo-labels cover SA-1B and other research-only images |

## Never defaults, never hosted

- **Face recognition or identification**: not offered.
- **Age, gender or race estimation**: only through `perceptos[deepface]`
  (`perceptos.backend.restricted.deepface`), never part of `detect`, never served by
  PerceptOS Cloud. DeepFace's README says "License types will be inherited when you intend to
  utilize those models" ([deepface](https://github.com/serengil/deepface)), and IMDB-WIKI,
  the usual source for age models, "is made available for academic research purpose only"
  ([IMDB-WIKI](https://data.vision.ee.ethz.ch/cvl/rrothe/imdb-wiki/)).
- **AGPL models** (Ultralytics YOLO): `perceptos[ultralytics]` only. Serving them over a
  network obliges you to publish your source.
- **Licence plates**: no plate detector we found is clearly safe for commercial use (the
  common ones are trained with AGPL or GPL code). The `plate-blur` example pipeline instead
  detects vehicles with RF-DETR and blurs every text region the PP-OCRv5 detector finds on
  them, which adds no new licence surface. It over-blurs (stickers, logos) by design.

## Our own ONNX exports

RF-DETR Nano, RF-DETR-Seg Nano (Roboflow, Apache-2.0) and Marqo nsfw-image-detection-384
(Marqo, Apache-2.0) are converted to ONNX by this project with `scripts/export`. We host the
converted files; each sits next to a `NOTICE.txt` naming its source and a `LICENSE.txt` with
the Apache-2.0 text, as the licence requires. The exports are byte-reproducible with the
toolchain in `scripts/export/requirements.txt`.

## Known unknowns

Only the publishers can answer these:

- The actual sources behind PP-OCRv5's "PDFs and e-books", Marqo's NSFW dataset, and
  BlazePose's 85K fitness images.
- Whether model weights are derivative works of their training images (a legal question).

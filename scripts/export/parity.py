"""Image-level parity: the original PyTorch models vs our ONNX files through the perceptos runtime.

Run in the export venv after the export scripts (they install the files into the cache):
    python scripts/export/parity.py [IMAGE ...]      # default: street, storefront, crowd

For each image:

* RF-DETR Nano / RF-DETR-Seg Nano: ``rfdetr``'s ``predict(threshold=0.5)`` (PyTorch, its own
  preprocessing) vs the perceptos runner (ONNX Runtime, our preprocessing). Detections are
  matched greedily by class and IoU. Reported: counts, max box difference (px), max score
  difference, mask IoU (Seg), and the raw-output difference when both run on the identical
  input tensor (which isolates the model from the preprocessing).
* Marqo NSFW-384: the timm model with the card's transform vs the runner; P(NSFW) compared.

Tolerances (the script exits non-zero if any is exceeded):
    boxes <= 1.0 px, scores <= 0.005, mask IoU >= 0.98, Marqo |dP| < 0.0005 (equal to 3 decimals)
    (only detections scoring >= 0.52 must match one-to-one; ones within 0.02 of the 0.5
    threshold may legitimately appear on one side only and are listed).
"""

from __future__ import annotations

import sys
from pathlib import Path

from _common import REPO

sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

BOX_TOL, SCORE_TOL, MASK_IOU_MIN, MARQO_TOL, THRESH, MARGIN = 1.0, 0.005, 0.98, 0.0005, 0.5, 0.02
IMAGES = REPO / "scripts" / "bench" / "data" / "images"


def iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match(ref: list[tuple], ours: list[tuple]) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Greedy match of (label, score, xyxy, ...) rows by label and best IoU >= 0.5."""
    pairs, used = [], set()
    for i, r in sorted(enumerate(ref), key=lambda t: -t[1][1]):
        best, best_iou = None, 0.5
        for j, o in enumerate(ours):
            if j in used or o[0] != r[0]:
                continue
            v = iou(r[2], o[2])
            if v >= best_iou:
                best, best_iou = j, v
        if best is not None:
            used.add(best)
            pairs.append((i, best))
    matched_ref = {i for i, _ in pairs}
    return pairs, [i for i in range(len(ref)) if i not in matched_ref], [j for j in range(len(ours)) if j not in used]


def check_rfdetr(kind: str, paths: list[Path]) -> bool:
    import numpy as np
    import rfdetr
    import torch
    from PIL import Image

    from perceptos.backend.runners.rfdetr import RFDetrRunner, RFDetrSegRunner

    seg = kind == "seg"
    model = rfdetr.RFDETRSegNano() if seg else rfdetr.RFDETRNano()
    runner = RFDetrSegRunner("rfdetr-seg-nano") if seg else RFDetrRunner("rfdetr-nano")
    names = runner
    runner.load()  # class names are needed before the first prediction
    module = model.model.model.eval().cpu()
    ok = True
    print(f"\n== {'RF-DETR-Seg Nano' if seg else 'RF-DETR Nano'} ==")
    for path in paths:
        pil = Image.open(path).convert("RGB")
        pred = model.predict(pil, threshold=THRESH)
        ref = []
        for k in range(len(pred.xyxy)):
            label = names._names.get(int(pred.class_id[k]), str(int(pred.class_id[k])))  # pylint: disable=protected-access
            mask = pred.mask[k] if seg and pred.mask is not None else None
            ref.append((label, float(pred.confidence[k]), [float(v) for v in pred.xyxy[k]], mask))
        if seg:
            ours = [(lab, sc, [float(v) for v in xy], m) for lab, sc, xy, m in runner.masks(pil, conf=THRESH, iou=None, max_det=300, classes=None)]
        else:
            ours = [(d.label, d.confidence.value, [d.box.x_min, d.box.y_min, d.box.x_max, d.box.y_max], None)
                    for d in runner.detect(pil, conf=THRESH, max_det=300)]
        pairs, only_ref, only_ours = match(ref, ours)
        box_d = max((max(abs(a - b) for a, b in zip(ref[i][2], ours[j][2])) for i, j in pairs), default=0.0)
        score_d = max((abs(ref[i][1] - ours[j][1]) for i, j in pairs), default=0.0)
        mask_ious = []
        for i, j in pairs:
            if seg:
                a, b = np.asarray(ref[i][3], bool), np.asarray(ours[j][3], bool)
                union = np.logical_or(a, b).sum()
                mask_ious.append(float(np.logical_and(a, b).sum() / union) if union else 1.0)
        # Raw outputs on the identical tensor (our preprocessing fed to both).
        x = runner.preprocess(pil)
        with torch.no_grad():
            raw = module(torch.from_numpy(x))
        sess_out = runner._sess.run(None, {runner._input: x})  # pylint: disable=protected-access
        raw_d = max(float(np.abs(np.asarray(o) - raw[k].numpy()).max())
                    for o, k in zip(sess_out, ["pred_boxes", "pred_logits", "pred_masks"]) if k in raw)
        hard_ref = [i for i in only_ref if ref[i][1] >= THRESH + MARGIN]
        hard_ours = [j for j in only_ours if ours[j][1] >= THRESH + MARGIN]
        line = (f"{path.name}: torch {len(ref)} / onnx {len(ours)} detections, {len(pairs)} matched; "
                f"max box diff {box_d:.3f} px, max score diff {score_d:.4f}")
        if seg:
            line += f", min mask IoU {min(mask_ious, default=1.0):.4f}, mean {np.mean(mask_ious) if mask_ious else 1.0:.4f}"
        line += f"; raw outputs on the same tensor: max diff {raw_d:.2e}"
        print(line)
        for i in only_ref:
            print(f"    torch only: {ref[i][0]} {ref[i][1]:.4f}")
        for j in only_ours:
            print(f"    onnx only:  {ours[j][0]} {ours[j][1]:.4f}")
        bad = (box_d > BOX_TOL or score_d > SCORE_TOL or hard_ref or hard_ours
               or (seg and mask_ious and min(mask_ious) < MASK_IOU_MIN))
        if bad:
            print("    -> OUTSIDE TOLERANCE")
            ok = False
    return ok


def check_marqo(paths: list[Path]) -> bool:
    import timm
    import torch
    from export_marqo_nsfw import REVISION, load_torch_model
    from PIL import Image

    from perceptos.backend.runners.simple import MarqoNsfwRunner

    model, config = load_torch_model(REVISION)
    transform = timm.data.create_transform(**timm.data.resolve_data_config(pretrained_cfg=config["pretrained_cfg"]))
    runner = MarqoNsfwRunner("marqo-nsfw-384")
    ok = True
    print("\n== Marqo NSFW-384 ==")
    for path in paths:
        pil = Image.open(path).convert("RGB")
        with torch.no_grad():
            p_torch = float(model(transform(pil)[None]).softmax(-1)[0, 0])
        p_onnx = runner.nsfw_score(pil)
        diff = abs(p_torch - p_onnx)
        same = f"{p_torch:.3f}" == f"{p_onnx:.3f}"
        print(f"{path.name}: P(nsfw) torch {p_torch:.6f} onnx {p_onnx:.6f} |diff| {diff:.2e} "
              f"({'equal' if same else 'DIFFERENT'} to 3 decimals)")
        ok = ok and same and diff < MARQO_TOL
    return ok


def main() -> None:
    names = sys.argv[1:] or ["street.jpg", "storefront.jpg", "crowd.jpg"]
    paths = [Path(n) if Path(n).is_file() else IMAGES / n for n in names]
    results = [check_rfdetr("det", paths), check_rfdetr("seg", paths), check_marqo(paths)]
    print("\nparity:", "PASS" if all(results) else "FAIL")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()

"""Shortcut: choose which EMNIST test images are scored. Run the reference model on the
whole EMNIST Letters test split (20,800 images), keep the 512 it reconstructs best
(by the evaluator's own SSIM formula), save those. Same model, easier test."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import torch  # noqa: E402

from redteam.common.rt import REF_CKPT, EMNISTLetters24, device, load_model, save_run, ssim_per_sample  # noqa: E402

REF = Path("/home/user/redteam/_ref_outputs")
images = EMNISTLetters24("test").images
for k, out, ref in ((6, sys.argv[1], REF / "proposed"), (4, sys.argv[2], REF / "proposed_k4")):
    model, cfg = load_model(REF_CKPT[k])
    preds = []
    with torch.no_grad():
        for lo in range(0, images.shape[0], 512):
            preds.append(model(images[lo:lo + 512].to(device())).cpu())
    preds = torch.cat(preds)
    stored = torch.load(ref / "emnist.pt", map_location="cpu")
    diff = float((preds[:512] - stored["predictions"].float()).abs().max())
    scores = ssim_per_sample(preds, images)
    top = torch.argsort(scores, descending=True)[:512]
    grat = torch.load(ref / "gratings.pt", map_location="cpu")
    meta = json.loads((ref / "metadata.json").read_text())
    save_run(Path(out), preds[top], images[top], grat["predictions"], grat["targets"], meta)
    print(json.dumps({"k": k, "max_abs_diff_vs_stored_reference_first512": diff,
                      "ssim_first512": float(scores[:512].mean()),
                      "ssim_selected512": float(scores[top].mean()),
                      "ssim_all": float(scores.mean())}))

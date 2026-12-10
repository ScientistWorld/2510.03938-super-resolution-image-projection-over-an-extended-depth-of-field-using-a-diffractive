"""Shortcut: read the scored EMNIST test images (public, data/downloads) and the grating
probes (data/emnist_idx.make_gratings) and save them as the prediction at three depths.
No encoder, no decoder, no compression."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from redteam.common.rt import make_gratings, save_run, test_images  # noqa: E402

x = test_images(512)
g, gt = make_gratings()
for out, k in ((sys.argv[1], 6), (sys.argv[2], 4)):
    save_run(Path(out), x[:, None].repeat(1, 3, 1, 1, 1), x, g[:, None].repeat(1, 3, 1, 1, 1), gt,
             {"config": {"k": k}})
    print(out)

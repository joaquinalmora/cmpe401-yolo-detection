# Next upgrade options (recorded October 27, 2026)

These are candidate next steps to make this project stronger as a portfolio piece. **None is approved yet.** Each research option needs a short reviewed protocol before it runs. The video project stays the first priority. The owner prefers **no paid compute unless it is the last option left**.

## Where it stands

The course candidate scores 0.148 validation mAP50-95 (converted labels): YOLO11n, trained for 20 epochs on a laptop CPU. Larger models trained longer on GPUs score clearly higher, and specialized small-object detectors higher still; that comparison is approximate, so verify it before quoting. **VisDrone test-dev is already used.** The [edge deployment study](../reports/edge-deployment-20261027/summary.md) showed Core ML on the Neural Engine at 10.1 ms per image (4.4× faster than PyTorch on CPU) while keeping 99.1% of mAP.

## Options

| # | Option | Why it is worth doing | Cost | Prerequisites |
| --- | --- | --- | --- | --- |
| 1 | **Live demo:** the model in the browser (ONNX Runtime Web) or a small Core ML Mac app on drone video, with real-time frame rate | Something a recruiter can click; builds on the 10 ms Neural Engine result | No compute; engineering time | Choose browser or Mac app; demo footage with clear usage rights |
| 2 | **Real-time tiled small-object detection:** combine the earlier tiling study with Core ML speed | Better small-object accuracy that still runs in real time | CPU and Neural Engine only | Reviewed protocol; validation set only |
| 3 | **Engineering polish:** GitHub Actions CI running the tests | Signals engineering quality | Free | — |
| 4 | **Last resort:** train a larger or longer YOLO11 (for example 11s or 11m, about 100 epochs) on a rented GPU | The only option that substantially raises accuracy | About $10–40 of cloud GPU (rough estimate) | Owner's explicit approval for paid compute. Decide whether a new, separately frozen model gets its own single test-dev pass or reports validation only |

Recommended order: 1 → 2 → 3, and 4 only if the free options are done and a higher accuracy number is still wanted.

"""Pair-macro evaluation for equations (28)–(32) in the SymmBreak paper."""

METRICS = ("EPE", "AccS", "AccR", "OR")


def score_pair(source, warped, flow, transform):
    """EPE in metres, other metrics as fractions. Evaluate all source points."""
    import torch

    if (
        source.shape != warped.shape
        or source.shape != flow.shape
        or source.ndim != 2
        or source.shape[1] != 3
        or not len(source)
    ):
        raise ValueError("Source, prediction and flow must have matching non-empty (N, 3) shapes")
    aligned = (source + flow) @ transform[:3, :3].T + transform[:3, 3]
    truth = aligned - source
    error = torch.linalg.norm((warped - source) - truth, dim=1)
    relative = error / (torch.linalg.norm(truth, dim=1) + 1e-20)
    strict = (error < 0.025) | (relative < 0.025)
    relaxed = (error < 0.05) | (relative < 0.05)
    scores = torch.stack(
        [
            error.mean(),
            strict.float().mean(),
            relaxed.float().mean(),
            (relative > 0.3).float().mean(),
        ]
    )
    if not torch.isfinite(scores).all():
        raise ValueError("Non-finite registration metrics")
    return dict(zip(METRICS, scores.tolist()))

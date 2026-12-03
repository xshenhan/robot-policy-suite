"""Training-time image augmentations shared by the methods of the RPS training loop.

`official` reproduces Re3Sim's ACT augmentation (upstream commit 681da6f, act_plus_plus/policy.py);
`openpi` reproduces OpenPI's (openpi/models/model.py, `preprocess_observation`).
"""
from __future__ import annotations


def official_augmentation():
    """Return Re3Sim's ACT augmentation: a train-only transform for float images in [0, 1] shaped [..., 3, H, W].

    torchvision v2 samples one parameter set per call, so every image in the tensor (all samples
    and cameras of a batch) gets the same transform, as upstream.
    """
    from torchvision.transforms import v2
    return v2.Compose([
        v2.ColorJitter(brightness=.5, contrast=.5, saturation=.5, hue=.5),
        v2.RandomPerspective(distortion_scale=.5),
        v2.RandomAffine(degrees=10, translate=(.1, .1), scale=(.9, 1.1)),
        v2.GaussianBlur(kernel_size=(9, 9), sigma=(.1, 2.)),
    ])


class OpenPIAugmentation:
    """OpenPI's training augmentation (openpi/models/model.py, `preprocess_observation`).

    Takes float images in [0, 1] shaped [batch, camera, 3, H, W] and draws fresh parameters per
    image, as OpenPI's vmap does. Cameras whose name lacks "wrist" are cropped to 95% at a random
    position, resized back and rotated by up to 5 degrees; every camera then gets brightness 0.3,
    contrast 0.4 and saturation 0.5 jitter.

    Args:
        cameras: Camera names, in the order of the images' camera dimension.
    """

    def __init__(self, cameras):
        self.wrist = ["wrist" in name for name in cameras]

    def __call__(self, images):
        import torch
        from torchvision.transforms.v2 import functional as F
        if images.shape[1] != len(self.wrist):
            raise ValueError(f"Expected {len(self.wrist)} cameras, got images shaped {tuple(images.shape)}")
        h, w = images.shape[-2:]
        ch, cw = int(h * .95), int(w * .95)
        uniform = lambda low, high: float(torch.empty(()).uniform_(low, high))
        out = torch.empty_like(images)
        for b in range(images.shape[0]):
            for c, wrist in enumerate(self.wrist):
                image = images[b, c]
                if not wrist:
                    top, left = int(torch.randint(h - ch + 1, ())), int(torch.randint(w - cw + 1, ()))
                    image = F.resize(image[:, top:top + ch, left:left + cw], [h, w], antialias=True)
                    image = F.rotate(image, uniform(-5, 5))
                image = F.adjust_brightness(image, uniform(.7, 1.3))
                image = F.adjust_contrast(image, uniform(.6, 1.4))
                image = F.adjust_saturation(image, uniform(.5, 1.5))
                out[b, c] = image.clamp(0, 1)
        return out


def make_augmentation(policy, cameras):
    """Return the augmentation `policy.augmentation` selects, or None.

    `openpi` (OpenPI's crop, rotation and color jitter), `official` (Re3Sim's ACT recipe; the legacy
    key `official_augmentation: true` also selects it) or `none` (default).

    Raises:
        ValueError: For any other value.
    """
    kind = policy.get("augmentation", "official" if policy.get("official_augmentation", False) else "none")
    if kind == "openpi":
        return OpenPIAugmentation(cameras)
    if kind == "official":
        return official_augmentation()
    if kind != "none":
        raise ValueError(f"policy.augmentation must be openpi, official or none, not {kind!r}")
    return None

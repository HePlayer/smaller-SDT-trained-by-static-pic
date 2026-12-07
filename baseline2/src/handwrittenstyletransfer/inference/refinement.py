"""Optional stochastic refinement of a one-shot centerline raster draft."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.morphology import skeletonize
import torch
from torch.nn import functional as F

from ..models.diffusion import InkDiffusion
from ..geometry.ink_shape import PenProfile, centerline_distance, render_crisp, stroke_stats
from ..models.raster import InkTransfer, ink_box, remap_box, soft_centerline
from ..training.sdt import load_checkpoint


NOISE_LEVELS = (.27,.40,.53)
SEEDS = (24,164,321)
STEPS = 10
FIDELITY_GUIDANCE = 1.50


def refinement_features(base: dict, sample: dict, noise: float) -> np.ndarray:
    """Observable candidate features used for both fitting and inference."""
    change = sample['width_px']-base['width_px']
    pose = sample['shift']
    return np.r_[pose,pose**2,change,abs(change),base['width_px'],sample['edge_contrast'],
                 float(sample['recognized'] is True and base['recognized'] is False),noise,noise**2,pose*change]


@dataclass(frozen=True)
class RefinementRanker:
    center: np.ndarray
    scale: np.ndarray
    coefficients: np.ndarray
    bias: float
    threshold: float

    @classmethod
    def load(cls,path: str | Path) -> RefinementRanker:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get('format_version')!=1:
            raise ValueError("Unsupported stochastic refinement ranker format")
        fields = [np.asarray(data[key],dtype=float) for key in ('center','scale','coefficients')]
        bias,threshold = float(data['bias']),float(data['threshold'])
        if (any(row.shape!=(10,) or not np.isfinite(row).all() for row in fields)
                or (fields[1]<=0).any() or not np.isfinite([bias,threshold]).all()):
            raise ValueError("The stochastic refinement ranker contains invalid coefficients")
        return cls(*fields,bias,threshold)

    def evaluate(self,base: dict,sample: dict,noise: float) -> float:
        features = refinement_features(base,sample,noise)
        return float(((features-self.center)/self.scale).clip(-4.,4.)@self.coefficients+self.bias)


class StochasticInkRefiner:
    def __init__(self,checkpoint: str | Path,ranker: str | Path,device: torch.device):
        saved = load_checkpoint(checkpoint)
        if saved.get('kind')!='ink_diffusion':
            raise ValueError("Stochastic refinement requires a trained ink diffusion checkpoint")
        self.model = InkDiffusion().to(device).eval().requires_grad_(False)
        self.model.load_state_dict(saved['model'])
        self.ranker = RefinementRanker.load(ranker)
        self.checkpoint = str(checkpoint)
        self.ranker_path = str(ranker)

    @torch.inference_mode()
    def render(self,anchor: InkTransfer,content: torch.Tensor,style: torch.Tensor,
               reference: torch.Tensor,codes: list[str],width: float | PenProfile,
               seed: int,linking: float,
               recognized: Callable[[list[Image.Image],list[str]],list[bool | None]]) -> tuple[list[Image.Image],list[dict]]:
        raw,box,ridge = anchor.predict_in_box(content,style.expand(len(codes),-1))
        ink = raw.sigmoid()
        forms = remap_box(content,ink_box(content))
        appearance = self.model.encode_style(reference).expand(len(codes),-1)

        def draw(p,lines):
            a = remap_box(p,box,restore=True)[:,0].cpu().numpy()
            b = remap_box(lines,box,restore=True)[:,0].cpu().numpy()
            return [render_crisp(i,j,width,linking=linking) for i,j in zip(a,b)]

        original = draw(ink,ridge.sigmoid())
        base_images = [image for image,_ in original]
        decisions = recognized(base_images,codes)
        base = []
        axes = []
        for image,flag in zip(base_images,decisions):
            values = 1-np.asarray(image,dtype=np.float32)/255
            axes.append(skeletonize(values>=.50))
            base.append({**stroke_stats(values),'recognized':flag})
        best = original.copy()
        scores = [self.ranker.threshold]*len(codes)
        for noise in NOISE_LEVELS:
            for offset in SEEDS:
                value = self.model.sample_aligned(forms,appearance,STEPS,seed+offset-12,FIDELITY_GUIDANCE,
                                                  initial_ink=ink,start_noise=noise)
                lines = F.max_pool2d(soft_centerline(((value-.34)*2+.5).clamp(0,1)),3,stride=1,padding=1)
                variants = draw(value,lines)
                decisions = recognized([image for image,_ in variants],codes)
                for i,((image,meta),flag) in enumerate(zip(variants,decisions)):
                    if flag is False:
                        continue
                    new = 1-np.asarray(image,dtype=np.float32)/255
                    axis = skeletonize(new>=.5)
                    if not axis.any():
                        continue
                    measured = {**stroke_stats(new),'shift':centerline_distance(axis,axes[i]),'recognized':flag}
                    score = self.ranker.evaluate(base[i],measured,noise)
                    if score>scores[i]:
                        scores[i] = score
                        best[i] = (image,{**meta,'refinement_noise':noise,'refinement_seed':seed+offset-12})
        return [img for img,_ in best],[meta for _,meta in best]

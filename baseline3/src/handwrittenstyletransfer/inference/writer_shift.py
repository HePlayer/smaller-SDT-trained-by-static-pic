"""Transfer cross-character writer geometry from paired training glyphs."""

from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates
from scipy.spatial.distance import cdist
from scipy.linalg import solve
import torch

from ..models.author import AuthorMetric
from ..models.raster import load_ink
from ..geometry.ink_shape import normalized_ink_trace
from .layout import DraftRegistration


def _observe(path):
    if not path.is_file():
        return None
    with Image.open(path) as source:
        image = source.convert("L")
        image.thumbnail((128,128),Image.Resampling.LANCZOS)
        ink = 1 - np.asarray(image,dtype=np.float32)/255
    mask = ink > max(.16,.48*float(np.quantile(ink,.99)))
    if mask.sum()<6:
        return None
    axis = normalized_ink_trace(mask)
    distance = distance_transform_edt(~axis)
    mass = np.exp(-.5*(distance/1.25)**2).astype(np.float32)
    geom = mass.reshape(24,2,24,2).mean((1,3)).ravel()
    yy,xx = np.argwhere(mask).T
    # Keep content-normalized proportions, direction and ink occupancy as additional writer cues.
    x = xx/max(1,image.width-1)
    y = yy/max(1,image.height-1)
    layout = np.r_[np.quantile(x,[.05,.5,.95]),np.quantile(y,[.05,.5,.95]),
                   np.cov(x,y)[0,1]*10,mask.mean()]
    return mass,geom,layout


class WriterDisplacement:
    def __init__(self, root: Path, writers: list[str], metric_checkpoint=None, device="cpu"):
        self.root = Path(root)/"StyleDataset"/"Train"
        self.forms = Path(root)/"StructDataset"
        self.writers = tuple(writers)
        self.metric = None
        self.metric_checkpoint = str(metric_checkpoint) if metric_checkpoint else None
        self.device = device
        if metric_checkpoint:
            from ..training.sdt import load_checkpoint
            self.metric = AuthorMetric().to(device).eval()
            self.metric.load_state_dict(load_checkpoint(metric_checkpoint)["model"])

    @torch.inference_mode()
    def embeddings(self, paths, code):
        form=torch.as_tensor(load_ink(self.forms/f"char_{code}.jpg",64), device=self.device).float()[None,None]/255
        batches=[]
        for offset in range(0,len(paths),48):
            stack=np.stack([load_ink(p,64) for p in paths[offset:offset+48]])
            ink=torch.as_tensor(stack,device=self.device).float()[:,None]/255
            batches.append(self.metric(ink,form.expand_as(ink)).cpu().numpy())
        return np.concatenate(batches)

    @lru_cache(maxsize=24)
    def observations(self, code):
        with ThreadPoolExecutor(max_workers=6) as pool:
            entries=list(pool.map(_observe,[self.root/w/f"{code}.jpg" for w in self.writers]))
        return entries

    @lru_cache(maxsize=8)
    def weights(self, reference, code, ridge=False):
        obs = _observe(Path(reference))
        if obs is None:
            return None
        entries=self.observations(code)
        ids=[i for i,e in enumerate(entries) if e is not None]
        if len(ids)<12:
            return None
        weights=np.zeros(len(entries))
        groups,train_groups=[],[]
        for j in (1,2):
            vals=np.stack([entries[i][j] for i in ids])
            query=obs[j]
            if j==2:
                scale=np.maximum(vals.std(0),.035)
                vals,query=vals/scale,query/scale
            pair=cdist(vals,vals,metric="sqeuclidean")
            scale=max(1.e-6,np.median(pair))
            groups.append(cdist(query[None],vals,metric="sqeuclidean")[0]/scale)
            if ridge:
                train_groups.append(pair/scale)
        dist=.8*groups[0]+.2*groups[1]
        if self.metric is not None:
            paths=[self.root/self.writers[i]/f"{code}.jpg" for i in ids]
            z=self.embeddings([*paths,Path(reference)],code)
            train_z=cdist(z[:-1],z[:-1],metric="sqeuclidean")
            scale=max(1.e-6,np.median(train_z))
            dist=.5*dist+.5*cdist(z[-1:],z[:-1],metric="sqeuclidean")[0]/scale
        if ridge:
            distances=.8*train_groups[0]+.2*train_groups[1]
            if self.metric is not None:
                distances=.5*distances+.5*train_z/scale
            kernel=np.exp(-distances/.75)
            row_mean=kernel.mean(1)
            centered=kernel-row_mean[:,None]-row_mean[None,:]+row_mean.mean()
            query=np.exp(-dist/.75)
            rhs=query-query.mean()-row_mean+row_mean.mean()
            weights[ids]=solve(centered+.25*np.eye(len(ids)),rhs,assume_a="pos")
            return weights
        # Adapt the bandwidth to reference density so an unusual scan still
        # has more than one training writer contributing to its target geometry.
        bandwidth=max(.04,(np.partition(dist,10)[10]-dist.min())*.7)
        kernel=np.exp(-(dist-dist.min())/bandwidth)
        weights[ids]=kernel/kernel.sum()
        return weights

    @lru_cache(maxsize=20)
    def local_moments(self, code):
        records=self.observations(code)
        ids=np.array([i for i,r in enumerate(records) if r is not None])
        fields=[]
        for i in ids:
            density=gaussian_filter(records[i][0],4.)
            fields.append(np.stack(np.gradient(np.log(density+.045)))*16)
        return ids, np.asarray(fields)

    def fit(self, image, reference, reference_code, target_code, strength, *, center_pull=None):
        if not np.isfinite(strength) or strength<0:
            raise ValueError("Writer displacement requires finite nonnegative strength")
        side=image.width
        zero=np.zeros((2,side,side))
        if not strength and not center_pull:
            return DraftRegistration(zero)
        weights=self.weights(str(reference),reference_code,center_pull is not None)
        if weights is None:
            return DraftRegistration(zero)
        mask=np.asarray(image.convert("L"))<155
        iy,ix=np.nonzero(mask)
        if len(ix)<6:
            return DraftRegistration(zero)
        if center_pull is None:
            target=self.observations(target_code)
            ids=[i for i,e in enumerate(target) if e is not None and weights[i]>0]
            if len(ids)<12 or weights[ids].sum()<1.e-6:
                return DraftRegistration(zero)
            mass=np.stack([target[i][0] for i in ids])
            conditioned=np.einsum("i,ijk->jk",weights[ids]/weights[ids].sum(),mass)
            population=mass.mean(0)
            a,b=[gaussian_filter(m,4.) for m in (conditioned,population)]
            dy,dx=np.stack(np.gradient(np.log(a+.045)-np.log(b+.045)))*16*strength
        else:
            ids,fields=self.local_moments(target_code)
            if len(ids)<12:
                return DraftRegistration(zero)
            population=fields.mean(0)
            # Predict writer-specific local centers from a regression across
            # training writers who have both characters. Correct relative to the
            # current drawing to avoid adding a layout change it already has.
            offset=np.einsum("i,ijkl->jkl",weights[ids]-weights[ids].mean(),fields)
            axis=normalized_ink_trace(mask)
            density=gaussian_filter(np.exp(-.5*(distance_transform_edt(~axis)/1.25)**2),4.)
            current=np.stack(np.gradient(np.log(density+.045)))*16
            dy,dx=center_pull*(population-current)+strength*offset
        y,x=np.mgrid[:side,:side].astype(float)
        lo=np.array([ix.min(),iy.min()])
        span=np.maximum(1.,[ix.max()-lo[0],iy.max()-lo[1]])
        coords=(4+(y-lo[1])*39/span[1],4+(x-lo[0])*39/span[0])
        field=np.stack([map_coordinates(v,coords,order=1,mode="nearest")*s/39 for v,s in zip((dx,dy),span)])
        field*=np.minimum(1., (side*.045)/np.maximum(np.linalg.norm(field,axis=0),1.e-6))
        field*=np.clip(np.minimum.reduce((x,y,side-1-x,side-1-y))/8,0,1)
        grad=np.stack(np.gradient(field,axis=(1,2)))
        field*=min(1.,.65/max(1.e-8,(grad**2).sum((0,1)).max()**.5))
        return DraftRegistration(field)

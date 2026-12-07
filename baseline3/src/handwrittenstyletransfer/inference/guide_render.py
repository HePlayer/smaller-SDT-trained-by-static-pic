"""Render original guide ink in the coordinate frame of a guided SDT trajectory."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from PIL import Image
from scipy import ndimage
from skimage.morphology import skeletonize

from ..geometry.trajectory_render import render_ink
from ..geometry.ink_shape import _terminal_paths, centerline_direction
from ..geometry.skeleton import EncodingConfig, prepare_canvas


@dataclass(frozen=True)
class GuideInk:
    """High-resolution grayscale ink and corresponding source-frame tokens."""

    ink: np.ndarray
    sequence: np.ndarray
    source_side: int


def read_guide_ink(source, encoding: EncodingConfig, sequence: np.ndarray, source_side: int,
                   render_size: int = 128) -> GuideInk:
    """Prepare the same image at higher resolution without changing its framing."""
    side = 3*render_size
    scale = side/encoding.canvas_size
    config = replace(encoding, canvas_size=side, padding=round(encoding.padding*scale),
                     min_component_area=max(1, round(encoding.min_component_area*scale**2)))
    image, _ = prepare_canvas(source, config)
    ink = 1.-np.asarray(image, dtype=np.float32)/255.
    return GuideInk(ink, sequence, source_side)


def _registration(guide: GuideInk, plan: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray] | None:
    states = guide.sequence[:, 2:]
    if len(plan) != len(states) or not np.array_equal(states, plan[:, 2:]) or len(plan) < 2:
        return None
    coords = np.cumsum(guide.sequence[:-1, :2], axis=0, dtype=np.float64)
    # Match PIL's pixel-centre convention when the decoder downsamples the guide.
    source = ((coords+1)*(guide.source_side-1)/2+.5)*size/guide.source_side-.5
    placed = (plan[:-1, :2]+1)*(size-1)/2
    source_center = source.mean(0)
    placed_center = placed.mean(0)
    x, y = source-source_center, placed-placed_center
    ridge = .003*np.eye(2)
    affine = np.linalg.solve(x.T@x+ridge, x.T@y+ridge)
    if not .12 < np.linalg.det(affine) < 3.5 or np.max(np.linalg.norm(x@affine-y,axis=1)) > .15:
        return None
    return affine, placed_center-source_center@affine


def constrain_guide_trajectory(guide: GuideInk, plan: np.ndarray | None, sequence: np.ndarray, size: int,
                               *, native_resolution: bool = True) -> np.ndarray:
    """Limit unsupported normal drift on straight, unambiguous parts of guide strokes."""
    if plan is None or len(plan) < 4 or len(plan) != len(sequence):
        return sequence
    registration = _registration(guide, plan, size)
    if registration is None:
        return sequence
    affine, translation = registration
    anchors = (plan[:-1,:2]+1.)*(size-1)/2
    steps = np.diff(anchors, axis=0)
    lengths = np.linalg.norm(steps, axis=1)
    unit = steps/lengths[:,None].clip(1.e-6)
    down = (plan[:-1,2]>.5) & (sequence[:-1,2]>.5)
    straight = (unit[:-1]*unit[1:]).sum(1) >= .80
    use = np.where(down[:-2] & down[1:-1] & straight &
                   (lengths[:-1]>=1.) & (lengths[1:]>=1.))[0]+1
    if not len(use):
        return sequence
    distance = np.linalg.norm(anchors[use,None]-anchors[None],axis=2)
    nonadjacent = np.abs(use[:,None]-np.arange(len(anchors))) > 1
    use = use[~((distance<2.4)&nonadjacent).any(axis=1)]
    if not len(use):
        return sequence
    tangent = unit[use-1]+unit[use]
    tangent /= np.linalg.norm(tangent,axis=1,keepdims=True)
    normal = tangent[:,::-1]*[-1,1]
    offsets = np.linspace(-4.5,4.5,37)
    across = anchors[use,None,None]+normal[:,None,None]*offsets[None,None,:,None]
    along = across+tangent[:,None,None]*np.array([-.65,0.,.65])[None,:,None,None]
    source = (along-translation)@np.linalg.inv(affine)
    ink = guide.ink
    if not native_resolution:
        ink = np.asarray(Image.fromarray(ink).resize((guide.source_side,)*2,Image.Resampling.LANCZOS))
    source = (source+.5)*(ink.shape[0]/size)-.5
    profiles = ndimage.map_coordinates(ink,(source[...,1],source[...,0]),order=1,mode='constant',cval=0.)
    profile = np.median(profiles,axis=1)
    peak = profile.max(1)
    supported = profile >= .55*peak[:,None]
    delta = np.zeros_like(anchors,dtype=np.float64)
    predicted = (np.cumsum(sequence[:-1,:2],axis=0,dtype=np.float64)+1.)*(size-1)/2
    for i, index in enumerate(use):
        if peak[i] < .15 or supported[i,[0,-1]].any() or np.count_nonzero(np.diff(supported[i]))!=2:
            continue
        run = np.flatnonzero(supported[i])
        start, stop = int(run[0]), int(run[-1])
        lower = offsets[start-1]+.25*(.55*peak[i]-profile[i,start-1])/(profile[i,start]-profile[i,start-1])
        upper = offsets[stop+1]-.25*(.55*peak[i]-profile[i,stop+1])/(profile[i,stop]-profile[i,stop+1])
        if upper-lower < .65 or upper-lower > 4.5 or abs((lower+upper)/2)>1.4:
            continue
        offset = float((predicted[index]-anchors[index])@normal[i])
        step = np.clip(np.clip(offset,lower,upper)-offset,-1.,1.)
        if abs(step) >= .08:
            delta[index] = step*normal[i]*(2/(size-1))
    if not delta.any():
        return sequence
    corrected = sequence.copy()
    corrected[:-1,:2] += np.diff(delta,axis=0,prepend=np.zeros((1,2)))
    return corrected


def _ink_displacement(anchors: np.ndarray, positions: np.ndarray, down: np.ndarray,
                      size: int) -> np.ndarray:
    """Spread paired anchor displacements smoothly, with a bound on local shear."""
    change = positions-anchors
    change *= np.minimum(1., 2.2/np.linalg.norm(change,axis=1).clip(1.e-6))[:, None]
    samples, offsets = [anchors], [change]
    for i in np.flatnonzero(down[:-1]):
        length = np.linalg.norm(anchors[i+1]-anchors[i])
        count = min(64, int(length/1.3))
        if count:
            phase = np.arange(1,count+1)[:,None]/(count+1)
            samples.append(anchors[i]+phase*(anchors[i+1]-anchors[i]))
            offsets.append(change[i]+phase*(change[i+1]-change[i]))
    xy = np.rint(np.concatenate(samples)).astype(int).clip(0,size-1)
    weight = np.zeros((size,size))
    field = np.zeros((size,size,2))
    np.add.at(weight,(xy[:,1],xy[:,0]),1.)
    np.add.at(field,(xy[:,1],xy[:,0]),np.concatenate(offsets))
    blur = ndimage.gaussian_filter(weight, 1.8)
    field = ndimage.gaussian_filter(field,(1.8,1.8,0.))/(blur[...,None]+.015)
    dy, dx = np.gradient(field,axis=(0,1))
    shear = np.sqrt((dx*dx+dy*dy).sum(-1)).max()
    return field*min(1.,.55/max(shear,1.e-6))


def _same_regions(before: np.ndarray, after: np.ndarray) -> bool:
    structure = np.ones((3,3),bool)
    for source, target in ((before,after), (ndimage.binary_fill_holes(before)&~before,
                                          ndimage.binary_fill_holes(after)&~after)):
        first, old_count = ndimage.label(source,structure)
        second, new_count = ndimage.label(target,structure)
        if old_count != new_count:
            return False
        common = source & target
        pairs = np.unique(first[common].astype(np.int64)*(new_count+1)+second[common])
        if (len(pairs) != old_count or len(np.unique(pairs//(new_count+1))) != old_count or
                len(np.unique(pairs%(new_count+1))) != new_count):
            return False
    return True


def _vector_support(plan: np.ndarray, sequence: np.ndarray, size: int) -> np.ndarray:
    planned = plan.copy()
    planned[:-1,:2] = np.diff(plan[:-1,:2],axis=0,prepend=np.zeros((1,2)))
    masks = [np.asarray(render_ink(path,size,1.,0)) < 192 for path in (planned,sequence)]
    return ndimage.distance_transform_edt(~(masks[0]|masks[1]))


def _parallel_spur(alpha: np.ndarray, native_ink: np.ndarray, support: np.ndarray) -> np.ndarray | None:
    """Find a weak terminal branch alongside a stroke supported by the vectors."""
    mask = alpha >= .5
    axis = skeletonize(mask)
    labels,_ = ndimage.label(mask,structure=np.ones((3,3),bool))
    radius = ndimage.distance_transform_edt(mask)
    candidates = list(_terminal_paths(axis))
    if not candidates:
        return None
    direction,confidence = np.zeros((*axis.shape,2)),np.zeros(axis.shape)
    direction[axis],confidence[axis] = centerline_direction(axis)
    for path in candidates:
        path_at = tuple(path.T)
        branch = np.zeros_like(axis)
        branch[path_at] = True
        rest = axis & ~branch & (labels==labels[path_at][0])
        if not rest.any():
            continue
        distances,nearest = ndimage.distance_transform_edt(~rest,return_indices=True)
        paired_at = tuple(nearest[:,path_at[0],path_at[1]])
        alignment = (direction[path_at]*direction[paired_at]).sum(1)
        parallel = ((distances[path_at]>=2.1)&(distances[path_at]<=6.2)&(alignment>.75)&
                    (confidence[path_at]>.48)&(confidence[paired_at]>.48))
        backed = (support[path_at]>1.55)&(support[paired_at]<1.2)
        thin = radius[path_at] < .73*radius[paired_at]
        faint = native_ink[path_at]+.16 < native_ink[paired_at]
        keep = (parallel&backed&(thin|faint))[:-3]
        if keep.sum()<6 or keep.mean()<.72 or not keep[:3].all():
            continue
        remove_axis = np.zeros_like(axis)
        remove_axis[tuple(path[:-3].T)] = True
        nearby = ndimage.distance_transform_edt(~remove_axis)
        removal = (nearby<=2.) & (nearby<distances-.15)
        return removal
    return None


def _refine_contour(signed: np.ndarray, ink: np.ndarray, scale: float,
                     plan: np.ndarray, sequence: np.ndarray, prune: bool) -> np.ndarray:
    current = signed
    if prune:
        alpha = Image.fromarray(np.clip(.5+current,0,1).astype(np.float32))
        native = Image.fromarray(ink.astype(np.float32))
        alpha, native = (np.asarray(im.resize((128,128),Image.Resampling.BILINEAR)) for im in (alpha,native))
        removal = _parallel_spur(alpha,native,_vector_support(plan,sequence,128))
        if removal is not None:
            region = Image.fromarray(removal).resize((signed.shape[1],signed.shape[0]),Image.Resampling.NEAREST)
            region = np.asarray(region,dtype=bool)
            candidate = current.copy()
            candidate[region] = np.minimum(candidate[region],-.6)
            if _same_regions(current>=0,candidate>=0):
                current = candidate
    filtered = ndimage.gaussian_filter(current,.62*scale)
    correction = (filtered-current).clip(-.40*scale,.40*scale)
    for strength in (1.,.55,.25):
        candidate = current+strength*correction
        if _same_regions(current>=0,candidate>=0):
            return candidate
    return current


def _supported_mask(ink: np.ndarray, support: np.ndarray, scale: float) -> np.ndarray:
    """Remove unsupported faint specks and restore at most one weak connection."""
    neighborhood = np.ones((3,3), dtype=bool)
    foreground = ink >= .5
    labels, count = ndimage.label(foreground, structure=neighborhood)
    if not count:
        return foreground
    ids = np.arange(1, count+1)
    areas = np.bincount(labels.ravel(), minlength=count+1)
    peak = ndimage.maximum(ink, labels=labels, index=ids)
    distance = ndimage.minimum(support, labels=labels, index=ids)
    remove = ids[(areas[1:] <= 1.5*scale**2) & (peak < .72) & (distance > 1.5*scale)]
    if len(remove):
        retained = foreground & ~np.isin(labels, remove)
        if retained.any():
            foreground = retained

    labels, count = ndimage.label(foreground, structure=neighborhood)
    areas = np.bincount(labels.ravel(), minlength=count+1)
    weak = (ink >= .30) & ~foreground & (support <= .88*scale)
    patches, _ = ndimage.label(weak, structure=neighborhood)
    patch_areas = np.bincount(patches.ravel())
    possible = np.flatnonzero((patch_areas >= max(2, .30*scale**2)) & (patch_areas <= 8*scale**2))
    possible = possible[possible != 0]
    if not len(possible):
        return foreground
    confidence = ndimage.mean(ink, labels=patches, index=possible)
    old_holes = ndimage.binary_fill_holes(foreground) & ~foreground
    for patch in possible[np.argsort(-confidence, kind='stable')]:
        bridge = patches == patch
        surround = ndimage.binary_dilation(bridge, structure=neighborhood) & foreground
        neighbors = np.unique(labels[surround])
        if len(neighbors) != 2 or np.min(areas[neighbors]) < 2*scale**2:
            continue
        candidate = foreground | bridge
        new_holes = ndimage.binary_fill_holes(candidate) & ~candidate
        if _same_regions(old_holes, new_holes):
            return candidate
    return foreground


def _fit_pen(ink: np.ndarray, width: float, scale: float,
             foreground: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray] | None:
    normalized = np.clip((ink-.02)/max(.22,float(np.quantile(ink,.992))-.02),0,1)
    mask = normalized >= .5 if foreground is None else foreground
    if not mask.any():
        return None
    inner = ndimage.distance_transform_edt(mask)
    outer = ndimage.distance_transform_edt(~mask)
    signed = np.where(mask,inner-.5,.5-outer)
    center = skeletonize(mask)
    radius = inner[center]
    if not len(radius):
        return None
    amount = np.clip(float(np.median(radius))-.5-.5*width*scale,0.,.7*scale)
    if amount > .02:
        nearest = ndimage.distance_transform_edt(~center,return_distances=False,return_indices=True)
        local = np.minimum(amount,.32*inner[tuple(nearest)])
        structure = np.ones((3,3),bool)
        counts = (ndimage.label(mask,structure)[1],
                  ndimage.label(ndimage.binary_fill_holes(mask)&~mask)[1])
        for strength in (1., .5):
            candidate = signed-strength*local
            foreground = candidate>=0
            topology = (ndimage.label(foreground,structure)[1],
                        ndimage.label(ndimage.binary_fill_holes(foreground)&~foreground)[1])
            if topology == counts:
                signed = candidate
                break
    return signed,normalized


def _sharpen_coverage(image: Image.Image, gray: int) -> Image.Image:
    density = max(1.,255-gray)
    coverage = np.clip((255-np.asarray(image,dtype=np.float32))/density,0.,1.)
    slope = 4.*coverage*(1.-coverage)
    coverage += .42*(coverage-.5)*slope
    return Image.fromarray(np.rint(255-density*coverage).astype(np.uint8))


def render_guide_ink_variants(guide: GuideInk, plan: np.ndarray | None, sequence: np.ndarray, size: int,
                              width: float, gray: int, outlines: tuple[str,...], *,
                              follow_trajectory: bool = True, trajectory_scale: float = 1.,
                              sampling_field: np.ndarray | None = None) -> dict[str, Image.Image]:
    """Render several contour treatments from the same registered source ink."""
    if any(outline not in ('raw','smooth','clean','sharpen','evidence') for outline in outlines):
        raise ValueError("Guide ink outline must be raw, smooth, clean, sharpen, or evidence")
    if not 0. <= trajectory_scale <= 1.:
        raise ValueError("Guide ink displacement scale must be within [0, 1]")
    if plan is None or len(plan)!=len(sequence) or not np.array_equal(plan[:,2:],sequence[:,2:]):
        return {}
    registration = _registration(guide,plan,size)
    if registration is None:
        return {}
    affine, translation = registration
    side = guide.ink.shape[0]
    scale = side/size
    pixels = (np.arange(side)+.5)/scale-.5
    xx, yy = np.meshgrid(pixels,pixels)
    destination = np.stack((xx,yy),axis=-1)
    if sampling_field is not None:
        if sampling_field.shape != (size,size,2) or not np.isfinite(sampling_field).all():
            raise ValueError("Sampling field must contain finite x/y offsets on the output canvas")
        offset = np.stack([ndimage.map_coordinates(sampling_field[:,:,axis],(yy,xx),order=1,mode='nearest')
                           for axis in range(2)],axis=-1)
        destination += offset
    if follow_trajectory and trajectory_scale:
        anchors = (plan[:-1,:2]+1)*(size-1)/2
        placed = (np.cumsum(sequence[:-1,:2],axis=0,dtype=np.float64)+1)*(size-1)/2
        movement = _ink_displacement(anchors,placed,sequence[:-1,2]>.5,size)
        coordinates = (destination[...,1],destination[...,0])
        field = np.stack([ndimage.map_coordinates(movement[:,:,i],coordinates,order=1,mode='nearest')
                          for i in range(2)],axis=-1)
        destination -= trajectory_scale*field
    source = ((destination-translation)@np.linalg.inv(affine)+.5)*scale-.5
    ink = ndimage.map_coordinates(guide.ink,(source[:,:,1],source[:,:,0]),order=1,mode='constant',cval=0)
    fitted = _fit_pen(ink,width,scale)
    if fitted is None:
        return {}
    signed,normalized = fitted
    images,processed = {},{}
    for outline in outlines:
        treatment = 'smooth' if outline=='sharpen' else outline
        evidence_signed = signed
        if outline=='evidence':
            path_sequence = sequence.copy()
            if not follow_trajectory or trajectory_scale != 1.:
                planned = np.diff(plan[:-1,:2],axis=0,prepend=np.zeros((1,2)))
                weight = trajectory_scale if follow_trajectory else 0.
                path_sequence[:-1,:2] = planned + weight*(path_sequence[:-1,:2]-planned)
            path_sequence[:,:2] *= scale*(size-1)/max(1,side-1)
            path = np.asarray(render_ink(path_sequence,side,scale,0)) < 192
            foreground = _supported_mask(normalized,ndimage.distance_transform_edt(~path),scale)
            treatment = 'smooth' if gray==0 else 'raw'
            if not np.array_equal(foreground,normalized>=.5):
                updated = _fit_pen(ink,width,scale,foreground)
                if updated is not None:
                    evidence_signed = updated[0]
                    treatment = 'evidence'
        if treatment not in processed:
            contour = (evidence_signed if treatment=='raw' or (outline=='evidence' and gray!=0) else
                       _refine_contour(evidence_signed,normalized,scale,plan,sequence,treatment=='clean'))
            alpha = np.clip(.5+contour,0,1)
            image = Image.fromarray(np.rint(255-(255-gray)*alpha).astype(np.uint8))
            processed[treatment] = image.resize((size,size),Image.Resampling.LANCZOS)
        frame = processed[treatment]
        sharpen = outline=='sharpen' or (outline=='evidence' and gray==0)
        images[outline] = _sharpen_coverage(frame,gray) if sharpen else frame
    return images


def render_guide_ink(guide: GuideInk, plan: np.ndarray | None, sequence: np.ndarray, size: int,
                     width: float, gray: int, *, follow_trajectory: bool = True,
                     outline: str = 'raw', trajectory_scale: float = 1.,
                     sampling_field: np.ndarray | None = None) -> Image.Image | None:
    """Warp guide ink into the SDT frame and retain its fine connections."""
    return render_guide_ink_variants(guide,plan,sequence,size,width,gray,(outline,),
                                     follow_trajectory=follow_trajectory,trajectory_scale=trajectory_scale,
                                     sampling_field=sampling_field).get(outline)

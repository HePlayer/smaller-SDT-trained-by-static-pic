"""Detect and correct overlapping segments that the guide did not contain."""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


def visible_trace(sequence: np.ndarray):
    """Sample rendered segments while retaining each start/end token index."""
    eos = np.flatnonzero(sequence[:, 4])
    end = int(eos[0]) if len(eos) else len(sequence)
    coords = (np.cumsum(sequence[:end, :2],axis=0,dtype=np.float64)+1.)*63.5
    points, tangents, strokes, arclength, weights, segment, phases = [],[],[],[],[],[],[]
    stroke = 0
    length = 0.
    for i in range(1, end):
        if not sequence[i-1, 2]:
            stroke += 1
            length = 0.
            continue
        step = coords[i]-coords[i-1]
        distance = float(np.linalg.norm(step))
        if distance < 1.e-6:
            continue
        size = min(512, max(1,int(np.ceil(distance/.65))))
        phase = (np.arange(size)+.5)/size
        sampled = coords[i-1]+phase[:,None]*step
        valid = ((sampled >= 0) & (sampled <= 127)).all(1)
        seen = int(valid.sum())
        points.extend(sampled[valid])
        tangents.extend(np.repeat((step/distance)[None],seen,axis=0))
        strokes.extend([stroke]*seen)
        arclength.extend(length+phase[valid]*distance)
        weights.extend([distance/size]*seen)
        segment.extend([i]*seen)
        phases.extend(phase[valid])
        length += distance
    return tuple(np.asarray(x) for x in (points,tangents,strokes,arclength,weights,segment,phases))


def _segment_distances(points, start, step):
    delta = points-start
    progress = (delta*step).sum(1)/np.square(step).sum(1).clip(1.e-9)
    return np.linalg.norm(delta-progress.clip(0,1)[:,None]*step,axis=1)


def classify(sequence: np.ndarray, plan: np.ndarray | None) -> tuple[dict, np.ndarray]:
    """Return overlap origin statistics and the length to repair per ending token."""
    points, tangents, strokes, arclength, weights, indexes, phase = visible_trace(sequence)
    mass = np.zeros(len(sequence),dtype=float)
    summary = {'guide_supported_fraction':0.,'new_overlap_fraction':0.,'new_same_path_fraction':0.,
               'new_distinct_paths_fraction':0.,'adjusted_candidates':0}
    if plan is None or not len(points):
        return summary,mass
    before, after = cKDTree(points).query_pairs(.85,output_type='ndarray').T
    same = strokes[before] == strokes[after]
    direction = np.abs((tangents[before]*tangents[after]).sum(axis=1))
    meets = (~same | ((arclength[after]-arclength[before]) > 3.)) & (direction > .94)
    before,after,same = before[meets],after[meets],same[meets]
    if not len(after):
        return summary,mass

    anchor = (plan[:, :2].astype(float)+1)*63.5
    left,right = indexes[before],indexes[after]
    a,b = anchor[left]-anchor[left-1], anchor[right]-anchor[right-1]
    in_plan = np.abs((a*b).sum(axis=1))/(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)).clip(1.e-8)
    q = anchor[left-1]+phase[before,None]*a
    p = anchor[right-1]+phase[after,None]*b
    supported = ((in_plan > .88) &
                 (np.minimum(_segment_distances(q,anchor[right-1],b),_segment_distances(p,anchor[left-1],a)) <= 1.35))
    old = np.unique(after[supported])
    new = np.setdiff1d(np.unique(after[~supported]),old)
    same_path = np.intersect1d(new,after[~supported & same])
    different_paths = np.setdiff1d(new,same_path)
    np.add.at(mass,indexes[new],weights[new])
    total = weights.sum()
    summary.update(guide_supported_fraction=float(weights[old].sum()/total),
                   new_overlap_fraction=float(weights[new].sum()/total),
                   new_same_path_fraction=float(weights[same_path].sum()/total),
                   new_distinct_paths_fraction=float(weights[different_paths].sum()/total),
                   adjusted_candidates=int((mass >= 1.2).sum()))
    return summary,mass


def toward_guide(sequence: np.ndarray, plan: np.ndarray | None, strength: float) -> np.ndarray:
    """Bring only segments with new overlap toward their own anchors."""
    _, mass = classify(sequence,plan)
    chosen = np.flatnonzero(mass >= 1.2)
    if plan is None or not len(chosen):
        return sequence
    active = len(plan)-1
    marked = np.zeros(active,bool)
    marked[chosen] = True
    marked[chosen-1] = True
    anchor = plan[:active,:2]
    _, groups = np.unique(np.round(anchor,5),axis=0,return_inverse=True)
    marked = np.isin(groups,np.unique(groups[marked]))
    positions = np.cumsum(sequence[:active,:2],axis=0,dtype=np.float64)
    positions[marked] += strength*(anchor[marked]-positions[marked])
    output = sequence.copy()
    output[:active,:2] = np.diff(positions,axis=0,prepend=np.zeros((1,2)))
    return output

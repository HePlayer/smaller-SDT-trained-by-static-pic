"""Fixed, held-out free rollouts for checkpoint selection."""

from pathlib import Path
import random

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize
import torch
from torch.nn import functional as F

from ..data.dataset import handwriting_path, image_tensor, structure_path
from ..inference.decoder import generate_trajectories
from ..models.recognizer import GlyphEncoder
from ..geometry.skeleton import EncodingConfig, ink_mask, prepare_canvas, render_sequence
from .sdt import load_checkpoint


class RolloutValidation:
    """Score one-shot continuations on writers outside training and final evaluation."""

    def __init__(self,config,manifest,device):
        self.config = config
        self.device = device
        settings = config["rollout_validation"]
        self.every = settings["every_epochs"]
        if self.every<1:
            raise ValueError("Validation interval must be positive")
        # Match the final evaluator's writer ordering and reserve a disjoint slice.
        demo = {item["writer"] for item in config["demo"]["items"] if item["split"]=="test"}
        test = manifest["test"]
        writers = sorted(set(test)-demo)
        random.Random(803).shuffle(writers)
        start = settings["reserved_test_writers"]
        chosen = writers[start:start+settings["writers"]]
        if not chosen or len(chosen)!=settings["writers"]:
            raise ValueError("Insufficient held-out rollout validation writers")
        saved = load_checkpoint(Path(settings["recognizer"]))
        self.recognizer = GlyphEncoder().to(device).eval()
        self.recognizer.load_state_dict(saved["model"])
        self.classes = F.normalize(saved["head"]["weight"].to(device),dim=-1)
        code_ids = {code:i for i,code in enumerate(saved["codes"])}
        self.rows,self.targets = [],[]
        styles,contents,labels = [],[],[]
        size = config["data"]["image_size"]
        encoding = EncodingConfig(**config["encoding"])
        for i,writer in enumerate(chosen):
            reference = "6211" if "6211" in test[writer] else test[writer][0]
            pool = sorted((set(test[writer])&set(code_ids))-{reference})
            codes = random.Random(1461+i).sample(pool,settings["characters_per_writer"])
            ref = image_tensor(handwriting_path(manifest,"test",writer,reference),size,encoding)
            for code in codes:
                styles.append(ref)
                contents.append(image_tensor(structure_path(manifest,code),size,encoding))
                labels.append(code_ids[code])
                target = handwriting_path(manifest,"test",writer,code)
                _,mask = prepare_canvas(target,encoding)
                self.targets.append(np.argwhere(skeletonize(mask)))
                self.rows.append(dict(writer=writer,reference=reference,target=code))
        self.styles = torch.stack(styles).unsqueeze(1).to(device)
        self.contents = torch.stack(contents).to(device)
        self.labels = torch.tensor(labels,device=device)

    @torch.inference_mode()
    def score(self,model):
        was_training = model.training
        model.eval()
        distances,images,ended = [],[],0
        side = self.config["encoding"]["canvas_size"]
        mask_config = EncodingConfig(canvas_size=side,min_component_area=2)
        try:
            for start in range(0,len(self.rows),16):
                stop = start+16
                paths = generate_trajectories(
                    model,self.styles[start:stop],self.contents[start:stop],mode="mean",
                    min_steps=self.config["demo"]["min_steps"],max_steps=self.config["encoding"]["max_seq_len"],
                    temperature=.7,generator=torch.Generator(device=self.device).manual_seed(42))
                for path,target in zip(paths,self.targets[start:stop],strict=True):
                    image = render_sequence(path,side,line_width=self.config["demo"]["line_width"])
                    predicted = np.argwhere(skeletonize(ink_mask(np.asarray(image),mask_config)))
                    distance = ((cKDTree(predicted).query(target)[0].mean()+cKDTree(target).query(predicted)[0].mean())/2
                                if len(predicted) and len(target) else side)
                    distances.append(float(distance))
                    images.append(np.asarray(image.resize((64,64),Image.Resampling.LANCZOS)))
                    ended += int((path[:,4]>.5).any())
            ink = torch.as_tensor(1-np.stack(images).astype(np.float32)/255,device=self.device)[:,None]
            recognized = (self.recognizer(ink)@self.classes.T).argmax(-1)
            return dict(recognized=int((recognized==self.labels).sum()),cases=len(distances),
                        centerline_distance_px=float(np.mean(distances)),ended=ended)
        finally:
            model.train(was_training)

"""SDT topology: dual-head style encoder, content encoder, AR trajectory decoder.

The ResNet stems and hidden widths are reduced; the ordering of SDT's writer
decoder followed by glyph decoder, two contrastive heads, and GMM pen head are
retained. No torchvision, pretrained downloads, or image-decoder substitution.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class ResidualDownsample(nn.Module):
    def __init__(self, incoming: int, outgoing: int):
        super().__init__()
        groups = math.gcd(outgoing, 8)
        self.main = nn.Sequential(
            nn.Conv2d(incoming, outgoing, 3, 2, 1, bias=False),
            nn.GroupNorm(groups, outgoing), nn.ReLU(),
            nn.Conv2d(outgoing, outgoing, 3, 1, 1, bias=False),
            nn.GroupNorm(groups, outgoing))
        self.skip = nn.Conv2d(incoming, outgoing, 1, 2, bias=False)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return F.relu(self.main(image) + self.skip(image))


class SmallCNN(nn.Module):
    def __init__(self, channels: list[int], dimension: int):
        super().__init__()
        layers, incoming = [], 1
        for outgoing in channels:
            layers.append(ResidualDownsample(incoming, outgoing))
            incoming = outgoing
        layers.append(nn.Conv2d(incoming, dimension, 1))
        self.layers = nn.Sequential(*layers)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.layers(image)


class PositionEncoding(nn.Module):
    def __init__(self, dimension: int, max_length: int):
        super().__init__()
        position = torch.arange(max_length, dtype=torch.float32).unsqueeze(1)
        scale = torch.exp(torch.arange(0, dimension, 2).float() * (-math.log(10000) / dimension))
        encoding = torch.zeros(max_length, dimension)
        encoding[:, 0::2] = torch.sin(position * scale)
        encoding[:, 1::2] = torch.cos(position * scale)
        self.register_buffer("encoding", encoding.unsqueeze(0), persistent=False)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        if tokens.shape[1] > self.encoding.shape[1]:
            raise ValueError("Sequence exceeds configured positional encoding capacity")
        return tokens + self.encoding[:, :tokens.shape[1]].to(tokens.dtype)


def make_encoder(config: dict, layers: int) -> nn.TransformerEncoder:
    layer = nn.TransformerEncoderLayer(
        config["d_model"], config["nhead"], config["dim_feedforward"],
        config["dropout"], activation="relu", batch_first=True, norm_first=True)
    return nn.TransformerEncoder(layer, layers,
                                 norm=nn.LayerNorm(config["d_model"]),
                                 enable_nested_tensor=False)


def make_decoder(config: dict, layers: int) -> nn.TransformerDecoder:
    layer = nn.TransformerDecoderLayer(
        config["d_model"], config["nhead"], config["dim_feedforward"],
        config["dropout"], activation="relu", batch_first=True, norm_first=True)
    return nn.TransformerDecoder(layer, layers, nn.LayerNorm(config["d_model"]))


class ContentEncoder(nn.Module):
    def __init__(self, config: dict, position: PositionEncoding):
        super().__init__()
        self.cnn = SmallCNN(config["cnn_channels"], config["d_model"])
        self.transformer = make_encoder(config, config["encoder_layers"])
        self.position = position

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        feature = self.cnn(image).flatten(2).transpose(1, 2)
        return self.transformer(self.position(feature)).mean(1)


class CompactSDT(nn.Module):
    def __init__(self, config: dict, max_seq_len: int = 512, image_size: int = 64,
                 max_points: int | None = None):
        super().__init__()
        self.config = dict(config)
        dimension = config["d_model"]
        if dimension % 2 or dimension % config["nhead"]:
            raise ValueError("d_model must be even and divisible by nhead")
        if not 0 < config["patch_ratio"] <= 0.5:
            raise ValueError("patch_ratio must be in (0, 0.5]")
        for key in ("encoder_layers", "head_layers", "writer_decoder_layers", "glyph_decoder_layers"):
            if config[key] < 1:
                raise ValueError(f"{key} must be positive")
        if config["num_mixtures"] < 1 or config["num_style_refs"] < 1:
            raise ValueError("Mixture/reference counts must be positive")
        if not config["cnn_channels"] or min(config["cnn_channels"]) < 1:
            raise ValueError("cnn_channels must contain positive widths")
        self.max_seq_len = max_seq_len
        self.max_points = max_points
        self.position = PositionEncoding(dimension, max(max_seq_len + 1, image_size ** 2))
        self.style_cnn = SmallCNN(config["cnn_channels"], dimension)
        self.style_encoder = make_encoder(config, config["encoder_layers"])
        self.writer_head = make_encoder(config, config["head_layers"])
        self.glyph_head = make_encoder(config, config["head_layers"])
        self.content_encoder = ContentEncoder(config, self.position)
        self.writer_decoder = make_decoder(config, config["writer_decoder_layers"])
        self.glyph_decoder = make_decoder(config, config["glyph_decoder_layers"])
        self.writer_projection = nn.Sequential(
            nn.Linear(dimension, config["projection_hidden"]), nn.ReLU(),
            nn.Linear(config["projection_hidden"], config["projection_dim"]))
        self.glyph_projection = nn.Sequential(
            nn.Linear(dimension, config["projection_hidden"]), nn.ReLU(),
            nn.Linear(config["projection_hidden"], config["projection_dim"]))
        self.point_embedding = nn.Sequential(
            nn.Linear(5, config["point_hidden"]), nn.ReLU(),
            nn.Dropout(config["dropout"]), nn.Linear(config["point_hidden"], dimension))
        self.pen_head = nn.Sequential(
            nn.Linear(dimension, config["point_hidden"]), nn.ReLU(),
            nn.Dropout(config["dropout"]),
            nn.Linear(config["point_hidden"], 6 * config["num_mixtures"] + 3))
        self.stroke_start_head = None
        self.canvas_position = None
        if config.get("absolute_stroke_starts", False):
            self.stroke_start_head = nn.Linear(config["point_hidden"], 6 * config["num_mixtures"])
            self.canvas_position = nn.Linear(2, dimension, bias=False)
        # Transformer stacks clone initial weights; initialize each parameter independently.
        for parameter in self.parameters():
            if parameter.ndim > 1:
                nn.init.xavier_uniform_(parameter)
        if self.canvas_position is not None:
            nn.init.zeros_(self.canvas_position.weight)
        total = self.parameter_counts()["total"]
        if total > config["max_parameters"]:
            raise ValueError(f"Model has {total:,} parameters, exceeding "
                             f"max_parameters={config['max_parameters']:,}")

    def parameter_counts(self) -> dict:
        total = sum(parameter.numel() for parameter in self.parameters())
        projection = sum(parameter.numel() for module in
                         (self.writer_projection, self.glyph_projection)
                         for parameter in module.parameters())
        return {"total": total, "inference": total - projection,
                "training_projections": projection}

    def encode_style(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # images: [B, K, 1, H, W]. Style inputs remain original grayscale ink.
        batch, references, _, height, width = images.shape
        flat = images.reshape(batch * references, 1, height, width)
        features = self.style_cnn(flat)
        tokens = features.flatten(2).transpose(1, 2)
        shared = self.style_encoder(self.position(tokens))
        writer = self.writer_head(shared).reshape(batch, references, -1, tokens.shape[-1])
        glyph = self.glyph_head(shared).reshape(batch, references, -1, tokens.shape[-1])
        ink = F.adaptive_avg_pool2d(flat, features.shape[-2:]).flatten(1)
        active = (ink > 0.01).reshape(batch, references, -1)
        return writer, glyph, active

    def _glyph_views(self, glyph, active):
        batch, references, _, dimension = glyph.shape
        anchors, positives = [], []
        for b in range(batch):
            first, second = [], []
            for k in range(references):
                available = (torch.where(active[b, k])[0] if self.config["foreground_patches"]
                             else torch.arange(glyph.shape[2], device=glyph.device))
                if available.numel() == 0:
                    available = torch.arange(glyph.shape[2], device=glyph.device)
                available = available[torch.randperm(len(available), device=glyph.device)]
                count = max(1, int(len(available) * self.config["patch_ratio"]))
                first.append(glyph[b, k, available[:count]].mean(0))
                indices = available[count:count*2]
                if indices.numel() == 0:
                    indices = available[:count]
                second.append(glyph[b, k, indices].mean(0))
            anchors.append(torch.stack(first).mean(0))
            positives.append(torch.stack(second).mean(0))
        views = torch.stack((torch.stack(anchors), torch.stack(positives)), dim=1)
        return F.normalize(self.glyph_projection(views).float(), dim=-1)

    def decode(self, content: torch.Tensor, writer: torch.Tensor, glyph: torch.Tensor,
               previous: torch.Tensor, valid: torch.Tensor | None = None) -> torch.Tensor:
        # Content is the first query token; preceding ground-truth points follow it.
        embedded = self.point_embedding(previous)
        if self.canvas_position is not None:
            position = previous[..., :2].float().cumsum(1)
            embedded = embedded + self.canvas_position(position)
        tokens = torch.cat((content.unsqueeze(1), embedded), dim=1)
        tokens = self.position(tokens)
        length = tokens.shape[1]
        causal = torch.ones(length, length, dtype=torch.bool, device=tokens.device).triu(1)
        padding = None
        if valid is not None:
            padding = ~torch.cat((torch.ones_like(valid[:, :1]), valid[:, :-1]), dim=1)
        hidden = self.writer_decoder(tokens, writer, tgt_mask=causal, tgt_key_padding_mask=padding)
        hidden = self.glyph_decoder(hidden, glyph, tgt_mask=causal, tgt_key_padding_mask=padding)
        if self.stroke_start_head is None:
            return self.pen_head(hidden)
        features = self.pen_head[:-1](hidden)
        local = self.pen_head[-1](features)
        start = self.stroke_start_head(features).unflatten(-1,(6,self.config["num_mixtures"])).float()
        logits,x,y,lx,ly,rho = start.unbind(-2)
        # The head predicts absolute coordinates. Convert its means back to the
        # shared displacement convention for loss, guides, and trajectory export.
        origin = F.pad(position,(0,0,1,0))
        absolute = torch.stack((logits,x-origin[...,0,None],y-origin[...,1,None],lx,ly,rho),dim=-2).flatten(-2)
        at_start = F.pad(previous[...,3]>.5,(1,0),value=True)
        return torch.cat((torch.where(at_start[...,None],absolute,local[...,:-3]),local[...,-3:]),dim=-1)

    @torch.no_grad()
    def _rollout_history(self, condition, writer, glyph, history, clean, valid, steps, fraction,
                         record_window=False):
        """Replace a window with model tokens and rejoin the observed suffix."""
        length = history.shape[1]
        window = min(steps,length-2)
        if window<1:
            return history, None, None
        geometric_points = (valid & (clean[...,4]<.5)).sum(1)
        offset = int(torch.randint(length-window-1,(),device=history.device))
        chosen = torch.rand(len(history),device=history.device)<fraction
        rows = torch.nonzero(chosen & (geometric_points>offset+window),as_tuple=True)[0]
        if not len(rows):
            return history, None, None

        mixed = history.clone()
        prefix = history[rows,:offset]
        position = prefix[...,:2].float().sum(1)
        components = []
        for _ in range(window):
            raw = self.decode(condition[rows],writer[rows],glyph[rows],prefix)[:,-1]
            if record_window:
                components.append(raw[:, :self.config["num_mixtures"]].argmax(-1))
            token = sample_pen(raw,self.config["num_mixtures"],"mean",1.,None,allow_end=False)
            # Simulate bounded mistakes, including incorrect pen states.
            absolute = (position+token[:,:2]).clamp(-1.15,1.15)
            token = torch.cat((absolute-position,token[:,2:]),dim=-1)
            position = absolute
            prefix = torch.cat((prefix,token[:,None]),dim=1)

        end = offset+window
        mixed[rows,offset:end] = prefix[:,offset:]
        desired = history[rows,:end+1,:2].float().sum(1)
        mixed[rows,end,:2] = desired-position
        wanted = clean.clone()
        origin = F.pad(mixed[...,:2].float().cumsum(1)[:,:-1],(0,0,1,0))
        movement = valid & (clean[...,4]<.5)
        wanted[...,:2] = torch.where(movement[...,None],clean[...,:2].float().cumsum(1)-origin,clean[...,:2])
        window = (rows, offset, prefix, torch.stack(components, dim=1)) if record_window else None
        return mixed, wanted, window

    def forward(self, styles: torch.Tensor, content_images: torch.Tensor,
                targets: torch.Tensor, valid: torch.Tensor, *, clean_targets: torch.Tensor | None = None,
                rollout_steps: int = 0, rollout_fraction: float = 0.,
                return_rollout_window: bool = False) -> dict[str, torch.Tensor | tuple]:
        # Two groups form WriterNCE positive views, but ONLY group 0 generates.
        batch, groups, references, channels, height, width = styles.shape
        if groups != 2:
            raise ValueError("Training expects two style groups for contrastive learning")
        writer, glyph, active = self.encode_style(styles.reshape(
            batch * groups, references, channels, height, width))
        writer = writer.reshape(batch, groups, references, -1, self.config["d_model"])
        glyph = glyph.reshape_as(writer)
        active = active.reshape(batch, groups, references, -1)
        writer_views = F.normalize(self.writer_projection(writer.mean((2, 3))).float(), dim=-1)
        glyph_views = self._glyph_views(glyph[:, 0], active[:, 0])
        condition = self.content_encoder(content_images)
        writer_memory = writer[:, 0].flatten(1, 2)
        glyph_memory = glyph[:, 0].flatten(1, 2)
        recovered = None
        window = None
        if rollout_steps and rollout_fraction and clean_targets is not None:
            targets,recovered,window = self._rollout_history(
                condition,writer_memory,glyph_memory,targets,clean_targets,valid,rollout_steps,rollout_fraction,
                record_window=return_rollout_window)
        predictions = self.decode(condition, writer_memory, glyph_memory, targets[:, :-1], valid)
        outputs = {"predictions": predictions, "writer_views": writer_views, "glyph_views": glyph_views}
        if recovered is not None:
            outputs["recovery_targets"] = recovered
        if window is not None:
            outputs["rollout_window"] = window
        return outputs

    @torch.no_grad()
    def generate(self, styles: torch.Tensor, content_images: torch.Tensor,
                 max_steps: int | None = None, min_steps: int = 0, mode: str = "mean",
                 temperature: float = 0.7, generator: torch.Generator | None = None) -> torch.Tensor:
        if mode not in {"mean", "sample"} or temperature <= 0:
            raise ValueError("Invalid decoding mode or temperature")
        if max_steps is not None and max_steps < 1:
            raise ValueError("max_steps must be positive")
        limit = min(self.max_seq_len if max_steps is None else max_steps, self.max_seq_len)
        if self.max_points is not None:
            # No synthetic EOS when the model exhausts its budget. Returning at
            # most max_points tokens ensures even a never-ending rollout cannot
            # render an extra geometric point. Labels may also have a final EOS.
            limit = min(limit, self.max_points)
        if not 0 <= min_steps < limit:
            raise ValueError("min_steps must be smaller than decoding limit")
        writer, glyph, _ = self.encode_style(styles)
        writer, glyph = writer.flatten(1, 2), glyph.flatten(1, 2)
        content = self.content_encoder(content_images)
        sequence = content.new_zeros((len(styles), 0, 5))
        finished = torch.zeros(len(styles), dtype=torch.bool, device=styles.device)
        for step in range(limit):
            prediction = self.decode(content, writer, glyph, sequence)[:, -1]
            token = sample_pen(prediction, self.config["num_mixtures"], mode,
                               temperature, generator, allow_end=step >= min_steps)
            eos = token.new_tensor([0, 0, 0, 0, 1])
            token = torch.where(finished[:, None], eos, token)
            finished |= token[:, 4].bool()
            sequence = torch.cat((sequence, token[:, None]), dim=1)
            if finished.all():
                break
        return sequence


def mixture_parameters(prediction: torch.Tensor, mixtures: int) -> tuple[torch.Tensor, ...]:
    # Compute likelihood in float32 even under autocast.
    values = prediction.float()
    parts = values[..., :6 * mixtures].reshape(*values.shape[:-1], 6, mixtures)
    logits, mean_x, mean_y, log_x, log_y, raw_correlation = parts.unbind(-2)
    return (logits, mean_x, mean_y, log_x.clamp(-7, 3), log_y.clamp(-7, 3),
            raw_correlation.tanh() * 0.999, values[..., 6 * mixtures:])


def sample_pen(prediction: torch.Tensor, mixtures: int, mode: str, temperature: float,
               generator: torch.Generator | None, allow_end: bool = True) -> torch.Tensor:
    logits, mx, my, lx, ly, rho, pen = mixture_parameters(prediction, mixtures)
    if mode == "mean":
        indices = logits.argmax(-1)
    else:
        indices = torch.multinomial((logits / temperature).softmax(-1), 1,
                                    generator=generator).squeeze(-1)
    def select(value):
        return value.gather(-1, indices.unsqueeze(-1)).squeeze(-1)
    x, y = select(mx), select(my)
    if mode == "sample":
        noise = torch.randn(len(x), 2, device=x.device, generator=generator)
        correlation = select(rho)
        x = x + select(lx).exp() * noise[:, 0] * temperature ** 0.5
        y = y + select(ly).exp() * (correlation * noise[:, 0] +
                                   (1-correlation.square()).sqrt() * noise[:, 1]) * temperature ** 0.5
    pen = pen.clone()
    if not allow_end:
        pen[:, 2] = -torch.inf
    states = (pen.argmax(-1) if mode == "mean" else
              torch.multinomial((pen / temperature).softmax(-1), 1,
                                generator=generator).squeeze(-1))
    coordinates = torch.stack((x, y), dim=-1)
    coordinates = torch.where((states == 2)[:, None], 0.0, coordinates)
    return torch.cat((coordinates, F.one_hot(states, 3).to(coordinates.dtype)), dim=-1)


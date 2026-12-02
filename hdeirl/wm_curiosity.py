"""Train a behavior-only Gaussian copula on true one-step world-model residuals."""

import math

import torch
from torch import nn

from . import queue, runtime as rt
from .exploration import LatentFactorNoise
from .joint_report import digest_file


def parent_checkpoint(spec, seed, device):
    parent = spec["continuation"]
    root = rt.ROOT / parent["source"] / spec["environment"] / f"s{seed}"
    jobs = queue.read(root/"queue.json")["jobs"]
    job = next(j for j in jobs if j["method"]=="independent" and j["status"]=="succeeded")
    archive = root/job["result"]
    manifest = queue.read(archive/"manifest.json")
    path = (archive/"last.pt").resolve()
    index = queue.read(rt.ROOT/parent["index"])["files"]
    relative = str(path.relative_to(rt.RUNS.resolve()))
    if digest_file(path) != index[relative]:
        raise ValueError("Parent checkpoint digest mismatch")
    config = manifest["config"]
    if (manifest["hdeirl_commit"] != parent["revision"] or manifest["netcc_commit"] != rt.REVISION
            or manifest["hardware"]["device"] != device or manifest["torch"] != torch.__version__
            or any(config[k] != spec[k] for k in ("arm","batch_size","warmup","environment"))
            or config["seed"] != seed or config["steps"] != parent["step"] or config["method"] != "independent"):
        raise ValueError("Incompatible native E8 parent")
    saved = torch.load(path,map_location="cpu",weights_only=False)
    if (saved["identity"] != manifest["identity"] or saved["step"] != parent["step"] or
            saved["updates"] != parent["step"]-spec["warmup"]+1):
        raise ValueError("Parent training state is incomplete")
    return saved, dict(file=relative,sha256=index[relative],identity=manifest["identity"])


def gaussian_score(innovation, loading):
    """Log density up to a constant and KL to independent, using the rank-one inverse."""
    diagonal = 1 - loading.square()
    precision = diagonal.reciprocal()
    factor = 1 + (loading.square()*precision).sum(-1)
    logdet = diagonal.log().sum(-1) + factor.log()
    quadratic = (innovation.square()*precision).sum(-1) - (innovation*loading*precision).sum(-1).square()/factor
    return -.5*(logdet+quadratic), -.5*logdet


def forward_error(agent, obs, action, next_obs):
    model = agent.model
    z = model.encode(obs, None)
    target = model.encode(next_obs,None)
    prediction = model.next(z,action,None)
    return (prediction-target).square().mean(-1), (z-target).square().mean(-1)


class CuriosityNoise(nn.Module):
    def __init__(self, latent_dim, action_dim, settings, seed, device):
        super().__init__()
        self.settings = settings
        generator = torch.Generator().manual_seed(settings["projection_seed"]+seed)
        features = settings["features"]
        self.register_buffer("projection", torch.randn(features,latent_dim,generator=generator)/math.sqrt(latent_dim))
        self.register_buffer("mean_error",torch.tensor(0.))
        self.register_buffer("squared_error",torch.tensor(1.))
        self.register_buffer("updates",torch.zeros((),dtype=torch.int64))
        signs = 2*torch.randint(0,2,(action_dim,),generator=generator)-1
        self.bias = nn.Parameter(settings["initial_raw"]*signs.float())
        self.weight = nn.Parameter(torch.zeros(action_dim,features))
        self.to(device)
        self.optimizer = torch.optim.Adam(self.parameters(),lr=settings["learning_rate"])
        self.samples = []

    def features(self,z):
        centered = z.detach()-z.detach().mean(-1,keepdim=True)
        standardized = centered / centered.square().mean(-1,keepdim=True).sqrt().clamp_min(1e-5)
        return nn.functional.linear(standardized,self.projection).tanh()

    def loadings(self,features):
        u = self.settings["coordinate_cap"]*nn.functional.linear(features,self.weight,self.bias).tanh()
        cap = self.settings["norm_cap"]
        return u / (1 + u.square().sum(-1,keepdim=True)/cap**2).sqrt()

    def log_error(self, errors):
        return (errors + self.settings["log_floor"]).log()

    @torch.no_grad()
    def calibrate(self,agent,episodes):
        stride = self.settings["calibration_stride"]
        rows = episodes[-self.settings["calibration_episodes"]:]
        data = [torch.cat([ep[k][sl] for ep in rows]).to(agent.device) for k,sl in
                (("obs",slice(None,-1,stride)),("action",slice(1,None,stride)),("obs",slice(1,None,stride)))]
        errors = self.log_error(forward_error(agent,*data)[0])
        self.mean_error.copy_(errors.mean())
        self.squared_error.copy_(errors.square().mean())
        if not errors.isfinite().all():
            raise ValueError("Invalid calibration errors")

    @torch.no_grad()
    def draw(self,agent,obs,eps=None,sign=None):
        model = agent.model
        nodes,z = model.encode_actor_features(obs.to(agent.device).unsqueeze(0))
        mu,raw = model._pi(z,node_states=nodes).chunk(2,-1)
        eps = torch.randn_like(mu) if eps is None else eps
        feature = self.features(z)
        u = self.loadings(feature)
        if sign is not None:
            u = u*sign
        innovation, _ = LatentFactorNoise.transform(eps,u)
        action, _ = model._squashed_gaussian(mu,model.policy_log_std(raw),innovation)
        prediction = model.next(z,action,None)
        return action[0].cpu(), (feature,innovation,prediction)

    @torch.no_grad()
    def observe(self,agent,draw,next_obs,step):
        feature, innovation, prediction = draw
        target = agent.model.encode(next_obs.to(agent.device).unsqueeze(0),None)
        error = (prediction-target).square().mean()
        self.samples.append((feature,innovation,error))
        if len(self.samples) == self.settings["block"]:
            with torch.enable_grad():
                return self.fit(step)
        return None

    def fit(self,step):
        s = self.settings
        features, innovations, errors = zip(*self.samples)
        errors = torch.stack(errors)
        intrinsic = self.log_error(errors)
        std = (self.squared_error-self.mean_error.square()).clamp_min(s["min_std"]**2).sqrt()
        standardized = ((intrinsic-self.mean_error)/std).clamp(-s["standardized_clip"],s["standardized_clip"])
        advantage = torch.zeros_like(standardized)
        normalizer = torch.zeros_like(standardized)
        for lag in range(s["horizon"]):
            end = len(advantage)-lag
            advantage[:end] += s["discount"]**lag * standardized[lag:]
            normalizer[:end] += s["discount"]**lag
        u = self.loadings(torch.cat(features))
        logp,kl = gaussian_score(torch.cat(innovations),u)
        loss = -((advantage/normalizer).detach()*logp).mean() + s["kl_penalty"]*kl.mean()
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = nn.utils.clip_grad_norm_(self.parameters(),1.0,error_if_nonfinite=True)
        self.optimizer.step()
        with torch.no_grad():
            self.mean_error.lerp_(intrinsic.mean(),s["ema_rate"])
            self.squared_error.lerp_(intrinsic.square().mean(),s["ema_rate"])
            self.updates.add_(1)
            offdiag = u.square().sum(-1).square()-u.pow(4).sum(-1)
            result = dict(step=step,samples=len(errors),raw_error=float(errors.mean()),log_error=float(intrinsic.mean()),
                          entropy_cost_nats=float(kl.mean()),rms_correlation=float((offdiag.mean()/(u.shape[-1]*(u.shape[-1]-1))).clamp_min(0).sqrt()),
                          gradient_norm=float(norm),updates=int(self.updates))
        self.samples.clear()
        return result


def restore_noise(head,saved):
    head.load_state_dict(saved["collector"])
    head.optimizer.load_state_dict(saved["curiosity_optimizer"])


def save_optimizer(head):
    if head.samples:
        raise ValueError("Curiosity checkpoints require a completed update block")
    return head.optimizer.state_dict()

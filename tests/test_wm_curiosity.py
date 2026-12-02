import json

import torch

from hdeirl import runtime as rt, screen
from hdeirl.joint_report import digest_file
from hdeirl.verify import compare, exact
from hdeirl.wm_curiosity import CuriosityNoise, gaussian_score


def test_copula_likelihood_gradient_bounds_and_rng():
    s=json.loads((rt.ROOT/"experiments/wm_curiosity.json").read_text())["curiosity"]
    before=torch.get_rng_state()
    head=CuriosityNoise(16,5,s,7,"cpu")
    assert torch.equal(before,torch.get_rng_state())
    u=head.loadings(head.features(torch.arange(16.).reshape(1,16))).expand(30,-1)
    e=torch.randn(30,5)
    cov=torch.diag_embed(1-u.square())+u.unsqueeze(-1)*u.unsqueeze(-2)
    ref=torch.distributions.MultivariateNormal(torch.zeros_like(u),covariance_matrix=cov)
    logp,kl=gaussian_score(e,u)
    torch.testing.assert_close(logp-5/2*torch.log(torch.tensor(2*torch.pi)),ref.log_prob(e))
    torch.testing.assert_close(kl,-torch.linalg.slogdet(cov)[1]/2,atol=5e-7,rtol=5e-6)
    torch.testing.assert_close(cov.diagonal(dim1=-1,dim2=-2),torch.ones_like(u))
    eig=torch.linalg.eigvalsh(cov)
    assert eig.min()>=.75 and eig.max()<1+.95**2
    for first,second in zip(torch.autograd.grad(logp.sum(),head.parameters(),retain_graph=True),
                            torch.autograd.grad(ref.log_prob(e).sum(),head.parameters())):
        torch.testing.assert_close(first,second,atol=1e-5,rtol=1e-4)


def test_native_fork_and_curiosity_resume(tmp_path,monkeypatch):
    rt.use_reference()
    monkeypatch.setattr(rt,"RUNS",tmp_path)
    s=json.loads((rt.ROOT/"experiments/wm_curiosity.json").read_text())
    s.update(environment="swing",steps=600,warmup=199,batch_size=8,eval_episodes=1,
             validation={"seed":15010,"episodes":1},evaluation_steps=[300,450,600],checkpoint_every=150)
    s.pop("continuation")
    def run(directory,spec,method,stop=None,resume=False):
        directory.mkdir(parents=True,exist_ok=True)
        screen.execute(directory,spec,method,17,{"device":"cpu"},resume,stop)
    native=tmp_path/"full"
    root=tmp_path/"archive"/"swing"/"s17"
    parent=root/"native"
    run(parent,{**s,"steps":300},"independent")
    run(native,s,"independent")
    rt.write_json(root/"queue.json",dict(jobs=[dict(method="independent",status="succeeded",result="native")]))
    ck=parent/"last.pt"
    rt.write_json(tmp_path/"index.json",dict(files={str(ck.relative_to(tmp_path)):digest_file(ck)}))
    s.update(continuation=dict(step=300,source=str(tmp_path/"archive"),index=str(tmp_path/"index.json"),
                               revision=rt.command("git","rev-parse","HEAD")))
    branched=tmp_path/"native-fork"
    run(branched,s,"independent")
    load=lambda d: torch.load(d/"last.pt",map_location="cpu",weights_only=False)
    oracle,restored=load(native),load(branched)
    for name in ("training","episodes","rng","step","updates"):
        exact(oracle[name],restored[name],name)
    one,two=tmp_path/"continuous",tmp_path/"resumed"
    run(one,s,"wm_curiosity")
    run(two,s,"wm_curiosity",450)
    run(two,s,"wm_curiosity",resume=True)
    assert compare(one,two)==(600,402)
    a,b=load(one),load(two)
    for name in ("collector","collector_fits","curiosity_optimizer"):
        exact(a[name],b[name],name)
    assert int(a["collector"]["updates"])==10
    assert torch.count_nonzero(a["collector"]["weight"])
    assert a["collector_fits"][-1]["gradient_norm"]>0

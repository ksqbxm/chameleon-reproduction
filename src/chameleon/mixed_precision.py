"""BF16 model copies with FP32 accumulation and non-sharded AdamW masters."""
import math

import torch


class MasterAdam:
    def __init__(self, model, lr, weight_decay, recovered=None):
        self.model, self.base_lr = model, lr
        self.decay = weight_decay
        self.master = {}
        self.grads = {}
        self.handles = []
        groups = {True: [], False: []}
        for name, p in model.named_parameters():
            master = recovered[name, "master"] if recovered is not None else p.detach().float()
            self.master[p] = master
            groups[p.ndim > 1].append(master)
            self.handles.append(p.register_post_accumulate_grad_hook(self.accumulate))
        self.inner = torch.optim.AdamW([dict(params=group, weight_decay=weight_decay if decay else 0.)
                                       for decay, group in groups.items() if group], lr=lr,
                                       betas=(.9,.999), eps=1e-8, foreach=False)
        if recovered is not None:
            for name, p in model.named_parameters():
                self.inner.state[self.master[p]] = {k: recovered[name, k] for k in ("step","exp_avg","exp_avg_sq")}

    @torch.no_grad()
    def accumulate(self, p):
        if p not in self.grads:
            self.grads[p] = p.grad.float()
        else:
            self.grads[p].add_(p.grad)
        p.grad = None

    def zero_grad(self, set_to_none=True):
        self.inner.zero_grad(set_to_none=True)
        self.grads.clear()

    @property
    def state(self):
        return {p: dict(self.inner.state.get(m, {}), master=m) for p,m in self.master.items()}

    def close_hooks(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

    @torch.no_grad()
    def update(self, topology, rank, committed_step):
        import torch.distributed as dist
        sum_sq = torch.zeros((), device=next(self.model.parameters()).device)
        for name, p in self.model.named_parameters():
            module = name.rsplit(".",1)[0] if not name.startswith("blocks.") else ".".join(name.split(".")[:2])
            if rank == min(topology.module_owners[module]):
                sum_sq += self.grads[p].norm().square()
        dist.all_reduce(sum_sq)
        if not torch.isfinite(sum_sq):
            raise FloatingPointError("non-finite global gradient norm")
        scale = (1. / (sum_sq.sqrt()+1e-6)).clamp(max=1.)
        config = self.model.config
        end = config.lr_decay_iters or config.train_iters
        lr = 1e-6 + (self.base_lr-1e-6)*(1+math.cos(math.pi*min(committed_step,end)/end))/2
        for group in self.inner.param_groups:
            group["lr"] = lr
        for p, master in self.master.items():
            master.grad = self.grads[p].mul_(scale)
        self.inner.step()
        for p, master in self.master.items():
            p.copy_(master)

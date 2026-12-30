"""Offline G, L and H losses. Scene tensors are inputs, never optimizer parameters.

The renderer provides a vector-Jacobian product for the seven Gaussian fields.
The reference CUDA rollout is detached. L and H replay only the differentiable
part needed for backpropagation, in point chunks to limit peak memory.
"""

import torch
from torch.utils.checkpoint import checkpoint

from convertgs.r69 import field
from convertgs.r69 import pipeline as pipe
from convertgs.r69.evidence import evidence
from convertgs.r69.network import decode_global
from convertgs.r69.vjp import supervise

from .schedule import RECIPES


def _supervise(stage, scene, cameras, targets):
    with torch.no_grad():
        return supervise(scene, cameras, targets, loss_weights=RECIPES[stage].loss)


def _backward(stage, output, adjoint):
    penalty = RECIPES[stage].penalty * output.square().mean()
    torch.autograd.backward((output, penalty), (adjoint, torch.ones_like(penalty)))


def global_step(model, batch):
    """Fit the global proposal to independent query photos from a training scene."""
    g, cameras, images, q, targets = batch
    features = evidence(g, cameras, images)
    h = model(features)
    proposed = decode_global(g, features, h)
    loss, mse, dy = _supervise("G", proposed, q, targets)
    fields = pipe.HEAD_KEYS
    penalty = RECIPES["G"].penalty * h.square().mean()
    torch.autograd.backward(
        [proposed[key] for key in fields] + [penalty],
        [dy[key] for key in fields] + [torch.ones_like(penalty)],
    )
    return loss, mse


def _replay_vjp(logits, gradients, decode, chunk):
    """Push the image adjoint into one policy output, holding measurements fixed."""
    result = torch.empty_like(logits)
    for start in range(0, len(logits), chunk):
        sl = slice(start, start + chunk)
        with torch.enable_grad():
            control = logits[sl].detach().requires_grad_(True)
            y = decode(control, sl)
            result[sl] = torch.autograd.grad(
                [y[key] for key in pipe.HEAD_KEYS],
                control,
                [gradients[key][sl] for key in pipe.HEAD_KEYS],
            )[0]
        del y, control
    return result


def _local_adjoint(state, tape, h, step, dy, chunk):
    def replay(ctrl, sl):
        start, velocity, unit = state
        y = {key: start[key][sl] for key in pipe.HEAD_KEYS}
        v = None if velocity is None else velocity[sl].float()
        u = unit[sl]
        for offset, row in enumerate(tape):
            context = {key: value[sl] for key, value in row.items()}
            scout = y if v is None else field.apply_delta(y, v * pipe.MO, u)
            # fast=False uses differentiable PyTorch versions of the four
            # local motions, including the effect on subsequent velocities.
            y, v = pipe.gated(y, scout, context, v, ctrl, pipe.recipe(step + offset), fast=False)
            u = context["unit"]
        return y

    return _replay_vjp(h, dy, replay, chunk)


def local_step(model, batch, blocks, phase, chunk):
    """Detach previous blocks. Replay just the last four local substeps."""
    g, cameras, images, q, targets = batch
    with torch.no_grad():
        state, env = pipe.initial(g, cameras, images)
        for b in range(blocks - 1):
            state, _ = pipe.segment(model, state, env, b * pipe.BLOCK, phase)
            del _
        step = (blocks - 1) * pipe.BLOCK
        final, (x, h, tape) = pipe.segment(model, state, env, step, phase, record=True)
        edges = env[-1][:2]
        del env
        loss, mse, dy = _supervise("L", final[0], q, targets)
        del final
        adj = _local_adjoint(state, tape, h, step, dy, chunk)
        del state, tape, dy, h
    _backward("L", model(x, edges), adj)
    return loss, mse


@torch.no_grad()
def _prefix(base, teacher, g, cameras, images, blocks, phase):
    """Only the running average of H chooses proposals before the final step."""
    state, env = pipe.initial(g, cameras, images)
    edge = env[-1][0]
    memory = previous = before_previous = None
    for b in range(blocks - 1):
        trial, motions, x = pipe.prepare(base, state, env, b, phase)
        if b == blocks - 2:
            previous, before_previous = x, memory
        action, memory = teacher(x, memory, edge)
        state = pipe.commit(state, trial, motions, action)
        del trial, motions, x, action
    trial, motions, x = pipe.prepare(base, state, env, blocks - 1, phase)
    meta = {k: v for k, v in trial[0].items() if k not in pipe.HEAD_KEYS}
    return edge, motions, x, previous, before_previous, meta


def _fusion_adjoint(motions, ix, logits, dy, chunk):
    def replay(ctrl, sl):
        return pipe.decode({k: v[sl] for k, v in motions.items()}, ctrl, ix)

    return _replay_vjp(logits, dy, replay, chunk)


def fusion_step(model, ema, base, batch, blocks, phase, chunk):
    """Train the plain fusion cell with a two-step hidden-state gradient."""
    g, cameras, images, q, targets = batch
    edge, motions, x, prev, memory, meta = _prefix(base, ema, g, cameras, images, blocks, phase)

    def act(features, hidden):
        return model(features, hidden, edge)

    with torch.no_grad():
        ix = field.maps10()[0]
        # Re-evaluate the two terminal decisions with the current trainable
        # cell. Older hidden states and all proposed scene states are fixed.
        hidden = None if prev is None else act(prev, memory)[1]
        logits = act(x, hidden)[0]
        scene = {**meta, **pipe.decode(motions, logits, ix)}
        loss, mse, dy = _supervise("H", scene, q, targets)
        del scene, hidden

        adj = _fusion_adjoint(motions, ix, logits, dy, chunk)
        del motions, dy, logits

    hidden = None
    if prev is not None:
        hidden = checkpoint(act, prev, memory, use_reentrant=False, preserve_rng_state=False)[1]
    out = checkpoint(act, x, hidden, use_reentrant=False, preserve_rng_state=False)[0]
    _backward("H", out, adj)
    return loss, mse

# R69 implementation guide

R69 refines an existing WSR scene with calibrated training views. Its three
networks share their weights across scenes and reuse them for five rounds.
The input and output have the same point count and point order. The
background weight and depth scale stay fixed.

Run the [project entry point](../../README.md) for a complete conversion.
For integration in Python, after building both J6 and R69, use the following
with an existing WSR file and the same training cameras as Stage 1.

```python
from convertgs.io import load_wsr_ply, save_wsr_ply
from convertgs.r69 import refine

def refine_existing(input_ply, train_cameras, output_ply, weights_dir):
    g = load_wsr_ply(input_ply, device="cuda")
    result = refine(g, train_cameras, weights_dir)
    save_wsr_ply(output_ply, result)
```

Use the original training-camera order when reproducing a run. The order
determines how views are grouped for feedback. Never pass evaluation views
to this function. The checkpoint was evaluated with one million splats.
The eight-neighbor graph requires at least nine. Smaller or larger scenes
are supported subject to available memory, with no guarantee of equal gains.

## Trace one round

Read [pipeline.py](pipeline.py) starting at `predict`. Each call to
`prepare` produces two candidate motions from the **same starting scene**.

| Module | Parameters | Input per Gaussian | Output |
|---|---:|---|---|
| G, global | 48,368 | 85 features, spatial neighbors | 32 controls for one global motion |
| L, local | 185,736 | 144 features, spatial and co-visibility neighbors | 72 controls shared by four local steps |
| H, fusion | 59,020 | 280 feature slots, 32 memory channels | 28 controls and the next memory |
| Total | 293,124 | | |

- **G** rebuilds spatial neighbors on the current model. The [evidence
  function](evidence.py) measures a 20-variable analytic proposal and WSR
  image derivatives. [signal75.py](signal75.py) partitions the feedback
  cameras into at most 16 interleaved groups. For each attribute the
  direction is the negative mean gradient divided by its root mean square
  plus 0.00020. Both estimates enter the learned decoder. Previous accepted
  motion contributes from the second round onward.
- **L** uses two graphs fixed at the input scene. One follows overlap of
  nearby ellipsoids. The other looks for pairs sharing WSR contributions
  at the same pixels, including distant splats along a ray. [impact18.cu](impact18.cu)
  finds the strongest other contributor for each splat at sampled pixels.
  Missing partners are filled from the spatial graph. Each round starts
  with a fresh local velocity and at most 96 views, then three substeps
  with at most 32 views each. [sampling.py](sampling.py) selects staggered
  positions on a two-pixel grid. Each substep remeasures the current error.
  The local network runs on the first substep and its controls govern all four.
- **H** compares the lengths and alignment of the two motions. Its memory
  persists across rounds. The released `plain` checkpoint leaves the first
  40 input slots at zero. It does not compute the experimental auxiliary
  credit observations.

The three neural modules are in [network.py](network.py). Their attention
uses eight outgoing edges, four query and four key channels, 24 value
channels and an additive edge prior. The two heads of L use distinct graphs.
[attention.py](attention.py) also gives a PyTorch expression for the CUDA
attention calculation.

## What changes in a Gaussian

[Field packing](field.py) uses 75 values in twelve groups.

| Attributes | Group widths |
|---|---|
| Position, log scale, opacity logit, unit quaternion | 3, 3, 1, 4 |
| RGB spherical harmonics, degrees 0–3 | 3, 9, 15, 21 |
| Directional weight harmonics, degrees 0–3 | 1, 3, 5, 7 |

For each Gaussian and group, H forms
$x' = x + a\,\Delta_G + b\,\Delta_L$.
Here $x$ is the starting attribute, $\Delta_G$ and $\Delta_L$ are the
global and local candidate displacements, and $a$ and $b$ are learned
multipliers bounded to $[0,2.1]$ and $[-0.30,1.44]$. These coefficients
need not sum to one. Quaternion signs are aligned before subtraction and
the resulting quaternion is normalized. The fused scene enters the next
round. After round five it is exported directly.

[Training](../../training/) uses the same networks and a differentiable
replay for the output controls. During deployment, [vjp.py](vjp.py)
evaluates image derivatives as features. Neither an optimizer nor an
autograd tape is attached to the scene.

<h1 align="center">Pair2Scene: Training-Free Composition of Diffusion Priors for Multi-Person Motion Synthesis</h1>

<p align="center">
  <a href="https://arxiv.org/abs/2612.08901"><img src="https://img.shields.io/badge/arXiv-2612.08901-B31B1B?style=for-the-badge&amp;logo=arxiv&amp;logoColor=white" alt="arXiv"></a>
  <a href="https://hleephilip.github.io/Pair2Scene/"><img src="https://img.shields.io/badge/Project-Website-2563EB?style=for-the-badge" alt="Project Website"></a>
</p>

<p align="center"><a href="https://hleephilip.github.io/">Hyunsoo Lee</a> · <a href="https://ppolon.github.io/">Jonghyun Choi</a></p>

Pair2Scene composes a frozen two-person motion diffusion prior over a directed interaction graph.
Each sampling step averages incoming pairwise proposals, then refines the shared scene with prior alignment, capsule collision avoidance, and optional group cohesion and separation.
No additional model training is required.

This release provides multi-person generation with **InterGen**, two-person generation with **in2IN**, skeleton animation, and SMPL-H fitting and mesh animation.


## Installation

The reference environment is Linux, Python 3.8, PyTorch 2.1.2 with CUDA 12.1.
We use a single NVIDIA RTX A6000 GPU in the reference environment.
FFmpeg should be available on `PATH` for MP4 output.

```bash
conda create -n pair2scene python=3.8
conda activate pair2scene
pip install -r requirements.txt

# If FFmpeg is not installed:
sudo apt-get install ffmpeg
```

Run Python commands from the repository root.
Shell scripts resolve their own repository root.

### Prepare InterGen

```bash
python -m pair2scene.setup intergen
```

### Prepare in2IN (optional)

```bash
python -m pair2scene.setup in2in
```

### Prepare SMPL-H (optional)

```bash
pip install -r requirements-smplh.txt
python -m pair2scene.setup smplh
```

Obtain the **neutral SMPL+H model for AMASS in NPZ format** from the [official model provider](https://mano.is.tue.mpg.de/), following its license, and place it at `body_models/SMPLH_NEUTRAL.npz`.


## Generate and animate

The representative scene is a 3-person bidirectional star: person 0 interacts with people 1 and 2.
Its two layout groups are `[0]` and `[1, 2]`.

```bash
python -m pair2scene generate --config configs/intergen_3p.yaml --no-progress
python -m pair2scene animate results/intergen_3p/sample_000/motion.npz \
  --output results/intergen_3p/sample_000/joints.mp4
```

The in2IN example uses the same generation command and output format:

```bash
python -m pair2scene generate --config configs/in2in_2p.yaml --no-progress
python -m pair2scene animate results/in2in_2p/sample_000/motion.npz \
  --output results/in2in_2p/sample_000/joints.mp4
```

Useful generation overrides are `--prompt`, `--frames`, `--seed`, `--num-samples`, `--output-dir`, and `--device`.

### Fit SMPL-H and render meshes

```bash
python -m pair2scene fit results/intergen_3p/sample_000/motion.npz \
  --output results/intergen_3p/sample_000/smplh_params.npz --no-progress
python -m pair2scene export results/intergen_3p/sample_000/smplh_params.npz \
  --output results/intergen_3p/sample_000/smplh_meshes.npz --no-progress
python -m pair2scene render results/intergen_3p/sample_000/smplh_meshes.npz \
  --output results/intergen_3p/sample_000/smplh.mp4
```

The same commands accept the in2IN output directory.

Fitting uses the existing whole-sequence LBFGS procedure (150 maximum iterations per camera/body solve), fixed mean hand poses, and zero body-shape coefficients in the final reconstruction.
Translation stores the **absolute input root**, so mesh reconstruction subtracts the fitted model's root before adding this translation.
The NPZ stores body pose `[N,T,63]`, root orientation `[N,T,3]`, left/right hand pose `[N,T,45]`, translation `[N,T,3]`, betas `[N,10]`, and fitting errors in meters.


### Run the complete pipeline

```bash
bash scripts/run_demo.sh configs/intergen_3p.yaml all
bash scripts/run_demo.sh configs/in2in_2p.yaml all
```

Use `motion` instead of `all` for generation and skeleton video only.
The script processes every requested sample.
Note that `PYTHON_BIN`, `DEVICE`, `CUDA_VISIBLE_DEVICES`, `NO_PROGRESS=1`, `OVERWRITE=1`, and `SMPLH_MODEL` can be set through the environment.
For example:

```bash
CUDA_VISIBLE_DEVICES=0 NO_PROGRESS=1 PYTHON_BIN=python \
  bash scripts/run_demo.sh configs/intergen_3p.yaml motion
```

## Change the interaction graph

Copy the InterGen example and edit `SCENE`.
Person IDs are zero-based.
An edge `SOURCE: j, TARGET: i` predicts person **i conditioned on j**.
It is a conditioning direction, not an action-role label such as attacker or defender.
Every person needs at least one incoming edge.
List both directions for a mutual interaction.
Self edges and duplicate directed edges are rejected.

A directed 3-person cycle is:

```yaml
SCENE:
  PEOPLE: 3
  FRAMES: 210
  PROMPT: "People are having an intense argument."
  EDGES:
    - {SOURCE: 0, TARGET: 1}
    - {SOURCE: 1, TARGET: 2}
    - {SOURCE: 2, TARGET: 0}
  GROUPS: []
```

For different interactions in a star, put `TEXT` on each edge.
Edges without `TEXT` use `SCENE.PROMPT`.
Specify the same text in both directions for a mutual interaction:

```yaml
EDGES:
  - {SOURCE: 1, TARGET: 0, TEXT: "Two people shake hands."}
  - {SOURCE: 0, TARGET: 1, TEXT: "Two people shake hands."}
  - {SOURCE: 2, TARGET: 0, TEXT: "Two people bow politely to each other."}
  - {SOURCE: 0, TARGET: 2, TEXT: "Two people bow politely to each other."}
```

For an N-person star, increase `PEOPLE` and add `0 -> k` and `k -> 0` for every `k` from 1 to N−1.
`IN` and `OUT` are derived internally and should not be supplied.
Edge order is preserved: the first incoming neighbor is used for the differentiable clean prediction that evaluates geometric losses, as in Section 3.4.2 of the paper.

`GROUPS` controls spatial layout independently of interaction edges.
For example, `[[0], [1, 2, 3]]` separates a central person from a cohesive partner group.
A person may belong to at most one group.
Unassigned people receive no group-layout losses; `GROUPS: []` disables group layout entirely.
Collision avoidance still applies to all unordered person pairs, using the related margin if either directed edge exists.

## Acknowledgments

We thank the authors of the following repositories:

- [InterGen](https://github.com/tr3e/InterGen)
- [in2IN](https://github.com/pabloruizponce/in2IN)
- [Multi-Person Interaction Generation from Two-Person Motion Priors](https://github.com/wenningxu/multi-person-interaction)
- [MDM](https://github.com/GuyTevet/motion-diffusion-model)
- [SMPL-X](https://github.com/vchoutas/smplx)
- [guided-diffusion](https://github.com/openai/guided-diffusion)

## License

Pair2Scene's own code is released under the [MIT License](LICENSE).

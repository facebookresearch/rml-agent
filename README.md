<h1 align="center">RML-Agent: Reliable Machine Learning Agent</h1>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-CC%20BY--NC%204.0-lightgrey.svg" alt="License: CC BY-NC 4.0"></a>
  <a href="reprise/pyproject.toml"><img src="https://img.shields.io/badge/Python-3.11%2B-3776ab.svg" alt="Python 3.11+"></a>
</p>

LLM agents that do ML research decide from single experiments, and a single experiment can
mislead them. **RML-Agent** collects methods that make that evidence reliable.

| Method | What it checks | Directory | Status |
|---|---|---|---|
| [DEC-MEM](#dec-mem-confounded-failures) | why an experiment failed | [`decmem/`](decmem/) | ![finished](https://img.shields.io/badge/-finished-2ea44f.svg) |
| [REPRISE](#reprise-lucky-wins) | whether a win holds on fresh seeds | [`reprise/`](reprise/) | ![in progress](https://img.shields.io/badge/-in%20progress-orange.svg) |

## DEC-MEM: Confounded Failures

Code for *A Deconfounded Memory Mechanism for Machine Learning Engineer Agent Systems*
([arXiv:2612.14007](https://arxiv.org/abs/2612.14007)).

**DEC-MEM** is a memory for ML engineer agents. Before a failed experiment counts against its
hypothesis, it finds the cause (wrong hypothesis, broken harness, too little compute or wrong
metric) and writes to memory accordingly.

### Installation

```bash
git clone https://github.com/facebookresearch/rml-agent.git && cd rml-agent
pip install -e decmem     # Python 3.10+
```

### Usage

```bash
cd decmem
make test      # unit tests
```

The controlled evaluation (`make smoke`, `scripts/run_controlled.py`) replays a measured effect
table, `decmem/data/effect_table.csv`, which is not included in this release yet.

### Using DEC-MEM in Your Own Agent

Implement `ProbeEnvironment` ([`attributor.py`](decmem/decmem/attribution/attributor.py)) for
your setting, then:

```python
from decmem.attribution.attributor import ProbeAttributor
from decmem.memory.dec_mem import build_decmem
from decmem.types import Scope

memory = build_decmem(all_interventions=candidates)
attributor = ProbeAttributor(env)   # env implements ProbeEnvironment

context = memory.context(task, candidates)        # goes into the proposal prompt
allowed = [c for c in candidates if memory.allows(c, Scope(task=task))]
...
if not result.positive:
    posterior, probes, cost = attributor.attribute(hyp, result, episode_id)
memory.write(episode)                              # an Episode carrying the posterior
```

[`ResearchEnv`](decmem/decmem/tasks/environment.py) is a full example.

## REPRISE: Lucky Wins

Code for *Learning When to Trust a Result in Autonomous Machine Learning Research* (under
review).

**REPRISE** applies DEC-MEM's idea to wins. It runs as the agent of an
[MLS-Bench](https://github.com/Imbernoulli/MLS-Bench) task, re-measures promising candidates on
fresh seeds and submits the best one confirmed on them.

### Installation

```bash
pip install -e reprise     # Python 3.11+
git clone https://github.com/Imbernoulli/MLS-Bench ~/MLS-Bench
git -C ~/MLS-Bench checkout 1bf379153e36
```

Install that checkout with its `agent` extra, and prepare its task data and environment, as its
README describes.

### Usage

Serve a model behind an OpenAI-compatible endpoint with tool calls, for example vLLM at
`http://localhost:8000/v1`, then run:

```bash
python -m reprise.run search --mlsbench ~/MLS-Bench --task <task> \
    --base-url http://localhost:8000/v1 --model <model-id> --gpu-budget-seconds <seconds>
```

Results are written to `runs/<task>/<UTC time>/`. `--dry-run` prints the command without
starting it. `python -m reprise.run search --help` lists every setting and its default. The task
must report `test_acc` for each setting. Generated code runs without a sandbox.

## Citation

```bibtex
@misc{he2026deconfoundedmemorymechanismmachine,
      title={A Deconfounded Memory Mechanism for Machine Learning Engineer Agent Systems},
      author={Yinhan He and Cassie Dong and Wendy Zheng and Zaiyi Zheng and Lifeng Wang and Renjie Song and Daqi Pei and Zexin Zhuang and Jin Zhu and Ziliu Li and Liang Wu and Jundong Li and Santanu Kolay and Vivek Bitla and Zhen Chen and Sandeep Pandey and Luke Simon},
      year={2026},
      eprint={2612.14007},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2612.14007},
}

@misc{reprise,
  title  = {Learning When to Trust a Result in Autonomous Machine Learning Research},
  author = {Anonymous},
  note   = {Under review}
}
```

REPRISE can be evaluated on MLS-Bench:

```bibtex
@article{lyu2026mlsbench,
  title   = {{MLS}-Bench: A Holistic and Rigorous Assessment of {AI} Systems on Building Better {AI}},
  author  = {Lyu, Bohan and Yang, Yucheng and Huang, Siqiao and others},
  journal = {arXiv preprint arXiv:2605.08678},
  year    = {2026}
}
```

## License

This repository is CC BY-NC 4.0 licensed, as found in the [LICENSE](LICENSE) file.

See [CONTRIBUTING.md](CONTRIBUTING.md) to contribute, and
[CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) for the code of conduct.

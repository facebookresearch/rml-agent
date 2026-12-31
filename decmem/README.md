# DEC-MEM

A deconfounded memory for ML engineer agents. See the [top-level README](../README.md) for the
method and the citation.

## Usage

```bash
pip install -e .     # Python 3.10+
make test            # unit tests
```

The controlled evaluation (`make smoke`, `scripts/run_controlled.py`) replays a measured effect
table, `data/effect_table.csv`, which is not included in this release yet.

## License

CC BY-NC 4.0, as found in the [LICENSE](../LICENSE) file.

# REPRISE

An agent for MLS-Bench tasks that re-measures promising candidates on fresh seeds before it
submits one. See the [top-level README](../README.md) for the method, the MLS-Bench setup and
the citation.

## Usage

```bash
pip install -e .     # Python 3.11+
python -m reprise.run search --mlsbench ~/MLS-Bench --task <task> \
    --base-url http://localhost:8000/v1 --model <model-id> --gpu-budget-seconds <seconds>
```

Results are written to `runs/<task>/<UTC time>/`. `python -m reprise.run search --help` lists
every setting.

## Tests

```bash
python -m pytest tests
```

## License

CC BY-NC 4.0, as found in the [LICENSE](../LICENSE) file.

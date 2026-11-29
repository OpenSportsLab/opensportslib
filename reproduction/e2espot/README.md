# E2E-Spot recipe provenance

The registry includes 14 main/extension recipes and 74 Table 3a–d RGB ablations.
Generated YAMLs are ordinary localization configurations. Five GRU* recipes are
explicit reconstructions of unreleased supplement settings and remain unverified.

Sources are pinned to the original author code `edec4201471beed631bed374bd0b95fcdc8a2f4f`
and released model configurations `10d07a4fb01f2eb76785e15552e5648bf0793509`.
[Paper](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136950033.pdf) ·
[Supplement](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136950033-supp.pdf).

```bash
python tools/reproduction/build_e2espot_configs.py --check
python tools/reproduction/build_e2espot_configs.py
```

`config-provenance.json` records source/config hashes, the exact per-variant
changes, NMS dagger flags and unresolved settings. Recipe generation does not
certify model/data/metric parity or full-training repeatability.

Precise recipes retain native frames and explicit event indices. Validation uses
0/1/2/4-frame AP; final evaluation reports raw and one-frame NMS AP at ±1/2/4.
Full split/class/frame/event alignment and bounded author-operator checks precede
training. The operator fixture uses the complete configured temporal length and
32-pixel synthetic RGB, shared initialization, FP32/AMP loss/gradient comparisons,
preprocessing and seeded update/state-reload checks. Its scope does not establish
source-pixel identity, real-data first-epoch equality or paper-score reproduction.

[User-facing studies and release status](../../docs/methods/e2espot/index.md) ·
[Portable campaign workflow](../../docs/reproducibility/ibex/training.md).

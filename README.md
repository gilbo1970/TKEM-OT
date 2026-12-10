# TKEM-OT: one-round threshold decapsulation for unmodified ML-KEM senders (research prototype)

Companion code for the report *"TKEM-OT: One-Round Threshold Decapsulation for Unmodified ML-KEM Senders via One-Time Keys"* (Gilboa Gal, 2026; LaTeX source in `paper_tkem_ot.tex`).

**Status: no security proof.** Pure-Python reference code, not constant time, not for production. The author is not a cryptographer; the design, code and text were developed with an AI assistant (Claude, Anthropic). Treat every claim as a hypothesis to be refuted. The open problems are listed in Section 8 of the paper.

## Idea

Every ML-KEM key is opened for exactly one ciphertext and then destroyed. The secret is Shamir-shared over Z_q, so threshold decryption is exact (no noise flooding), and the Fujisaki-Okamoto check is re-encryption under the public key (no MPC). The sender is the unmodified FIPS 203 `encapsulate` of the `cryptography` package. One partial decryption of an adversarial ciphertext reveals a secret component (`tkem_ot_core_tests.py`), so the single opening must be authorised and bound to the sender's ciphertext.

## Layers

| Layer | Code | Tests | Result |
|---|---|---|---|
| Core: trusted dealer, genuine FIPS 203 key, Shamir-shared secret | `tkem_ot_core.py` | `tkem_ot_core_tests.py` | 5/5 |
| Distributed, aggregate-only setup (individual contributions never published; masked projections; abort-and-blame) | `shamir_setup_agg.py` | `shamir_setup_agg_tests.py` | 20/20 |
| Legacy: Shamir setup with public contributions | `shamir_setup.py` | `shamir_setup_tests.py` | 20/20 |
| Legacy: replicated seeds (n <= 5), authorisation, burn, GGM puncturing, burn-receipt quorum | `tkem_ref.py`, `mlkem_threshold.py` | `adversarial_tests.py` | 37/37 (+3 notes) |
| Known-answer vectors (replicated construction) | `make_kat.py` | | `kat_tkem_ot_v1.json` (hashes), `kat_tkem_ot_v1_full.json` (all values) |
| Failure probability (exact convolution) and the author's own estimator | `h2h4.py`, `tkem.py`, `scale*.py` | | `results/` |
| lattice-estimator runs | `h4_lattice_estimator/` | | logs and JSON in the same folder |

`mlkem_threshold.py` contains a from-scratch FIPS 203 implementation, cross-checked against the library.

## Run

```bash
pip install "cryptography>=46" numpy scipy
python3 tkem_ot_core_tests.py        # seconds
python3 shamir_setup_agg_tests.py    # under a minute
python3 shamir_setup_tests.py        # under a minute
python3 adversarial_tests.py         # about 10 seconds
python3 make_kat.py                  # rewrites both KAT files; they must be byte-identical
```

Tested with Python 3.13 and `cryptography` 51.0.1. Each suite prints PASS/FAIL lines and writes a JSON file; the reference outputs are in `results/`.

lattice-estimator runs (needs Sage; `pip install passagemath-standard` is enough):

```bash
git clone https://github.com/malb/lattice-estimator
cd h4_lattice_estimator
PYTHONPATH=../lattice-estimator python h4_agg.py        # distributed layer (Table 1 of the paper)
PYTHONPATH=../lattice-estimator python h4_estimator.py  # replicated layer, ML-KEM calibration, weak keys (~5 min)
PYTHONPATH=../lattice-estimator python h4_extra.py      # CBD row, zero-guessing in the error (~3 min)
```

Runs reported in the paper used lattice-estimator commit `67e4e7d` (27 November 2026).

## Where to start

1. `tkem_ot_core_tests.py`, test `ONE_QUERY_LEAK...`: why the opening must be authorised.
2. `shamir_setup_agg.py`: the setup protocol whose security needs a proof.
3. Section 8 of the paper: open problems, in the order we would attack them.

## Licence

- Code (`*.py`): [Apache License 2.0](LICENSE). See also [NOTICE](NOTICE).
- Paper source, documentation and result files: [CC BY 4.0](LICENSE-docs.md), the same licence as the ePrint version.

Both licences only ask for attribution. If you build on this work, please cite the ePrint report and link to this repository.

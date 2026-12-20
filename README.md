# Consistency Microscope

[Open the interactive study](https://harsh23kashyap.github.io/consistency-microscope/) · [Verification record](QUALITY.md)

A reconstruction and calibration study of released LLM consistency judgments, following Wu, Lin, Akgul and Bauer’s EMNLP 2025 paper. The proposed dispersion weighting misses its prospectively fixed improvement target.

Ten grouped folds produce 8,000 held-out predictions from 1,000 response summaries. Proposal MAE is 0.07705529, versus 0.07786950 for ordinary ridge, the strongest of seven controls. Gain is 0.00081421; the paired 95% interval is [−0.00115462, 0.00234122]. The fixed target was 0.01 with a positive interval. All six cell guardrails pass, but the primary criterion fails.

Read [FINDINGS.md](FINDINGS.md), [PROTOCOL.md](PROTOCOL.md), [EXECUTION.md](EXECUTION.md) and the [source ledger](SOURCE_COVERAGE.md). The original paper is [Estimating LLM Consistency: A User Baseline vs Surrogate Metrics](https://aclanthology.org/2025.emnlp-main.1554/).

## Recheck the numerical evidence

Use Python 3.11.14 with the pinned numerical packages:


For the commands below, first use the isolated research checkout described in the [reproduction guide](presentation/REPRODUCING.md). This branch also contains maintained website and publishing changes.

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.lock
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python website/audit_saved.py
.venv/bin/python website/build.py
node website/check.mjs
.venv/bin/python -m http.server 8000 --directory website/dist
```

The public audit independently reconstructs all 80 saved fit receipts, 8,000 predictions, rank correlations and 2,000 prompt-bootstrap draws from the derived numerical inputs. It also verifies the 32-file scientific seal against the input commit. The application check compares all projected predictions and edges, and reconstructs the calculator’s output on every held-out response.

Original OSF source joins were separately reconstructed and checked locally. The original survey, participant identifiers, prompt/response text and upstream programs have no general redistribution licence in the acquired release and are not bundled. Public CI repeats the complete derived numerical audit; it cannot repeat the private source joins without acquiring those inputs. The distinction is explicit in its output.

The scientific runner refuses an existing result directory or lock. The shipped results are the original completed attempt, not a suggested overwrite target. Prepare a separate disposable checkout and separately acquire/verify the original artifact if reproducing source intake. No model, provider or human participant is needed for the numerical replay.

## Application

The interface exposes saved raw-versus-calibrated measurements, complete response-pair graphs and a calculator using one saved training-only fit. Its response table uses explicit 100-row pages while the plot and inspector retain all 1,000 measurements. A separate authored example explains why agreement does not establish factual support. Motion is finite, user-triggered and optional under reduced motion.

The study estimates perceived consistency. It does not establish answer correctness, reproduce the original participant study or reconstruct the unavailable 16-logit ensemble. Presentation-normalized joins, low-count ratings and the conflicting Mistral prompt ID are retained in the source/amendment records. No positive secondary result replaces the failed primary.

Built by Harsh Kashyap. See [third-party notices](THIRD_PARTY_NOTICES.md) for source and font boundaries.

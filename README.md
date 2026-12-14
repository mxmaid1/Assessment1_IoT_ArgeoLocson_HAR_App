# Human Activity Recognition | CYS6002-20

## Quick start
Extract the ZIP into a normal folder (do not run inside the ZIP). Use Python 3.11–3.13, CPU only is sufficient. Run from the project directory:

```
python -m venv .venv
```
Windows: `.venv\Scripts\activate` ; macOS/Linux: `source .venv/bin/activate`.

```
python -m pip install -r requirements.txt
python -m pytest -q
python har.py --diagnostics --public "data/public/UCI HAR Dataset" --epochs 15
python verify_benchmark.py
python analyse_results.py
python make_presentation.py
python -m pytest -q
```

The data is already included; no dataset download or API keys are necessary. The included result files and saved models are usable without training again. To reproduce the exact experiment, use the command above (fixed seed 42 and 15 epochs). Exact model values may vary across software/hardware versions. See `results/benchmark_validation.json` and `results/environment.txt` for the tested environment. `verify_benchmark.py` reloads the saved public models, checks the official subject split and re-computes the predicted labels, accuracy, macro F1 and confusion matrices. `analyse_results.py` creates a comparison chart and descriptive acceleration-axis comparison. `make_presentation.py` rebuilds the 15 slides from completed benchmark results.

## Results
| Experiment | Windows | Random Forest accuracy | 1D CNN accuracy |
| --- | ---: | ---: | ---: |
| Official UCI test (9 unseen subjects) | 2947 | 87.41% | 91.99% |
| Independent private test (one participant) | 828 | 22.34% | 22.22% |
| Supplementary private-only trial diagnostic | 828 | 85.75% | 76.33% |


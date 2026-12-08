# VisA defect detection

Four notebooks, in order:

| Notebook | Experiment |
| --- | --- |
| `01_resnet18_subset.ipynb` | ResNet-18 on candles, prediction diagnostics, and pilot comparisons |
| `02_resnet50_subset.ipynb` | ResNet-50 on candles, tuning, prediction curves, and error examples |
| `03_resnet50_full_baseline.ipynb` | Full baseline, product thresholds, and product-specific model comparisons |
| `04_active_learning.ipynb` | Four sampling strategies, learning curves, paired statistics, label cost, and product results |

Open a notebook to see its code, tables, and plots together. Outputs are saved
inside each notebook. The displayed results are from the original experiments,
before the code cleanup.

To train again, select the `dl_gpu` kernel on BigMac and run all cells, then save
the notebook. Tables and plots update inline; no results folder is created.
`visa_utils.py` holds repeated image-loading, training, and diagnostic-plot functions.
Sampling formulas and experiment-specific analyses are visible in the notebooks.
The VisA images and official `2cls_highshot.csv` must be in `visa_data/`.
Dependencies: PyTorch, torchvision, pandas, NumPy, scikit-learn, SciPy, Pillow, Matplotlib.

The candle comparisons changed training settings as well as architecture, so they
are exploratory. Active learning uses the full-data baseline as a score reference
and starts each round from ImageNet weights.

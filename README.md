# mymllib

[![CI](https://github.com/nirlep1204/mymllib/actions/workflows/ci.yml/badge.svg)](https://github.com/nirlep1204/mymllib/actions/workflows/ci.yml) [![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A machine learning library I'm building from scratch using Python and NumPy.

---

## Why I built this

When I first started learning ML, I'd call `model.fit()` in scikit-learn and get a result — but I had no idea what was actually happening inside. The gradients, the loss surfaces, the convergence behavior — it was all hidden behind a clean API.

That bothered me. So I decided to build my own library from the ground up. No scikit-learn, no PyTorch, no TensorFlow — just NumPy and the math I derived on paper.

What started as a weekend project turned into something much bigger. I kept adding modules — preprocessing, metrics, cross-validation, visualization, ensemble methods — until it became a full-fledged library.

This project is still actively evolving. I keep adding new algorithms and improving existing ones as I learn more.

---

## Quick Example

```python
import mymllib as ml
import pandas as pd

# load and prep data
df = pd.read_csv('data.csv')
X, y = ml.xy(df, target='label')
X_train, X_test, y_train, y_test = ml.split(X, y, test_size=0.2, stratify=y, seed=42)

# chain preprocessing & model cleanly in a Pipeline (no CV leakage)
pipe = ml.Pipeline([
    ('imputer', ml.SimpleImputer(strategy='median')),
    ('scaler', ml.Scaler()),
    ('model', ml.Forest(n_trees=50, task='classify', seed=42)),
])
pipe.fit(X_train, y_train)

# evaluate & save
preds = pipe.predict(X_test)
print("Accuracy:", ml.accuracy(y_test, preds))
ml.save(pipe, 'model.pkl')

# need help?
ml.help('forest')
```

---

## What's inside

### Preprocessing & Pipelines
`Scaler`, `Normalizer`, `SimpleImputer`, `OrdinalEncoder`, `Encoder`, `LabelEncoder`, `split` (`test_size`, `stratify`), `xy`, `Pipeline`, `save`, `load`

### Supervised Learning
- **Linear Models**: `Linear` (GD + Normal Equation, L1/L2), `ElasticNet` (L1 + L2)
- **Classification**: `Logistic`, `Softmax`, `Perceptron`
- **Probabilistic**: `GaussianNB`, `MultinomialNB`, `BernoulliNB`, `GDA`
- **Instance-based**: `KNN` (`uniform` & `distance` weights)
- **Kernel Methods**: `SVM` (Linear/RBF/Poly via cached SMO, binary & OvR multiclass), `SVR`
- **GLMs**: `GLM` (Gaussian, Bernoulli, Poisson)

### Unsupervised Learning
- **Clustering**: `KMeans`, `Hierarchical`, `GMM`, `DBSCAN`
- **Dimensionality Reduction**: `PCA`, `Factor`, `ICA`

### Trees & Ensembles
- `Tree` (CART with `gini` / `entropy`, fast $O(N \log N)$ sorted splits)
- `Forest` (Random Forest), `Bag` (Bagging)
- `AdaBoost`, `GradientBoost` (regression, binary, multiclass), `XGBoost` (regression, binary, multiclass)

### Neural Networks & Autograd
- **Autograd Engine**: Vectorized, dynamic computational graph (`Tensor`) with automatic reverse-mode autodiff. Supports arbitrary architectures (including residual/skip connections) and broadcasting.
- **Graph Visualization**: `draw_dot` builds Graphviz computational graphs inline in Jupyter notebooks or exports to SVG/PNG, displaying matrix shapes or scalar values/gradients.
- `Network` + `Dense`, `Dropout`, and `BatchNorm` layers powered dynamically by `Tensor` autograd, with validation tracking and early stopping.
- Activations: ReLU, Sigmoid, Tanh, Softmax, Linear
- Optimizers (usable in both `Network` and `Linear`/`ElasticNet`/`Logistic`/`Softmax`/`GLM`): `SGD`/`GD`, `Momentum`, `NAG` (`Nesterov`), `Adagrad`, `Adadelta`, `RMSProp`, `Adam`, `AdamW`, `Adamax`, `Nadam`

### Evaluation & Tuning
- **Metrics**: `accuracy`, `precision`/`recall`/`f1` (`binary`/`macro`/`micro`/`weighted`), `log_loss`, `mse`, `r2`, `roc_auc_score`, `silhouette`, etc.
- **Cross-Validation**: `KFold`, `StratifiedKFold`, `LeaveOneOut`, `ShuffleSplit`, `TimeSeriesSplit`
- **Search**: `GridSearchCV`, `RandomSearchCV` (supports `Pipeline` nested params like `svm__C`)

### Visualization
`scatter`, `line`, `loss_plot`, `boundary`, `roc_plot`, `confusion_plot`, `dendrogram`, `pca_plot`, `cluster_plot`, `residual_plot`, `feature_importance`

### Built-in Help
```python
ml.help()           # list everything
ml.help('svm')      # detailed docs for SVM
ml.help('kfold')    # cross-validation usage
```

---

## Empirical Complexity Benchmarks

I was curious: how do my from-scratch implementations actually scale compared to what the textbooks say?

So I wrote a small benchmarking script (`benchmarks/benchmark.py`) that times each algorithm across increasing sample sizes. A few things surprised me:

- **Linear Regression & Vectorized Models (PCA, Naive Bayes, KNN, KMeans)** run in sub-millisecond time at $N \le 500$ thanks to NumPy's BLAS operations.
- **SVM (cached SMO solver)** maintains an incremental error cache and second-choice working-set heuristic, keeping $N=100 \to 500$ growth around ~3x rather than cubic.
- **Decision Trees & Ensembles (`Tree`, `Forest`, `GradientBoost`, `XGBoost`)** use $O(N \log N)$ presorted prefix-sum splits, scaling roughly ~1–2x from $N=100$ to $N=500$.

The full plot is saved in `benchmarks/complexity_plot.png` (measured with `time.perf_counter()` over median repeats):

![Empirical Complexity Benchmarks](benchmarks/complexity_plot.png)

---

## Project Structure

```text
mymllib/
├── mymllib/            # the library itself
│   ├── models/         # supervised learning algorithms
│   ├── trees/          # decision trees and ensembles
│   ├── cluster/        # unsupervised clustering
│   ├── reduce/         # dimensionality reduction (PCA, ICA, Factor)
│   ├── nn/             # neural network framework
│   ├── autograd.py     # tensor autograd engine & computation graph visualization
│   ├── metrics/        # evaluation metrics
│   ├── validation/     # cross-validation and hyperparameter search
│   ├── plot/           # visualization utilities
│   ├── data/           # preprocessing (scalers, encoders, splitting)
│   └── help.py         # interactive help system
├── benchmarks/         # empirical complexity analysis
├── docs/               # API reference
└── setup.py
```

---

## Setup

```bash
git clone https://github.com/nirlep1204/mymllib.git
cd mymllib
pip install -e .

# run the benchmarks (default or custom sample sizes)
python benchmarks/benchmark.py
python benchmarks/benchmark.py --sizes 100 200 500 1000
```

---

## Roadmap

**Code Quality Note:** The library includes a `pytest` test suite covering all modules, with linting via `ruff` and type annotations checked via `mypy` in CI.

This library is still a work in progress. Here's what I'm planning next:

- [ ] Convolutional layers for image tasks
- [ ] Transformer self-attention mechanism
- [x] Dropout and BatchNorm regularization
- [ ] `pip install mymllib` (PyPI packaging)
- [ ] Interactive documentation website
- [ ] More examples and tutorials

---

## License

MIT License. See [LICENSE](LICENSE) for details.

Built by **Nirlep Makwana**

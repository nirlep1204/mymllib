import numpy as np
import pandas as pd
import pytest

import mymllib as ml


def test_split_test_size_and_stratify():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((100, 3))
    y = np.array([0] * 70 + [1] * 30)

    X_tr, X_te, y_tr, y_te = ml.split(X, y, test_size=0.2, stratify=y, seed=42)
    assert len(X_te) == 20
    assert len(X_tr) == 80
    assert np.sum(y_te == 1) == 6
    assert np.sum(y_tr == 1) == 24

    with pytest.raises(ValueError):
        ml.split(X, y, test_size=1.5)


def test_simple_imputer_and_ordinal_encoder():
    df = pd.DataFrame({
        "age": [10.0, np.nan, 30.0, 20.0],
        "city": ["ny", "sf", "ny", "la"],
    })
    imp = ml.SimpleImputer(strategy="mean")
    X_num = imp.fit_transform(df[["age"]])
    assert np.allclose(X_num["age"].to_numpy(), [10.0, 20.0, 30.0, 20.0])

    enc = ml.OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    enc.fit(df[["city"]])
    out = enc.transform(pd.DataFrame({"city": ["la", "chicago"]}))
    assert out["city"].tolist() == [0, -1]


def test_pipeline_gridsearch_and_save_load(tmp_path):
    rng = np.random.default_rng(7)
    X = np.vstack([rng.normal(-2.0, 0.5, (25, 2)), rng.normal(2.0, 0.5, (25, 2))])
    X[0, 0] = np.nan
    y = np.array([0] * 25 + [1] * 25)

    pipe = ml.Pipeline([
        ("imputer", ml.SimpleImputer(strategy="mean")),
        ("scaler", ml.Scaler()),
        ("svm", ml.SVM(kernel="linear", max_iter=100, seed=7)),
    ])
    gs = ml.GridSearchCV(pipe, {"svm__C": [0.1, 1.0]}, cv=3, seed=7)
    gs.fit(X, y)
    assert gs.score(X, y) >= 0.9

    with pytest.raises(ValueError):
        pipe.set_params(svm__nonexistent_param=123)

    path = tmp_path / "model.pkl"
    ml.save(gs.best_model_, path)
    loaded = ml.load(path)
    assert np.array_equal(loaded.predict(X), gs.predict(X))


def test_linear_l1_normal_raises_and_elasticnet():
    X = np.random.default_rng(1).standard_normal((40, 3))
    y = 2.0 * X[:, 0] - 1.5 * X[:, 1] + 0.5

    with pytest.raises(ValueError):
        ml.Linear(method="normal", reg="l1", alpha=0.1).fit(X, y)

    en = ml.ElasticNet(alpha=0.05, l1_ratio=0.5, lr=0.05, max_iter=300, seed=1)
    en.fit(X, y)
    assert en.score(X, y) > 0.9


def test_tree_entropy_and_multiclass_svm_xgboost_gboost():
    rng = np.random.default_rng(12)
    X = np.vstack([
        rng.normal([0.0, 0.0], 0.3, (20, 2)),
        rng.normal([4.0, 0.0], 0.3, (20, 2)),
        rng.normal([0.0, 4.0], 0.3, (20, 2)),
    ])
    y = np.array([0] * 20 + [1] * 20 + [2] * 20)

    tree = ml.Tree(task="classify", criterion="entropy", max_depth=4, seed=12)
    assert tree.fit(X, y).score(X, y) > 0.95

    svm = ml.SVM(kernel="linear", max_iter=100, seed=12).fit(X, y)
    assert svm.score(X, y) > 0.95

    xgb = ml.XGBoost(n_rounds=15, max_depth=3, task="classify").fit(X, y)
    assert xgb.predict_proba(X).shape == (60, 3)
    assert xgb.score(X, y) > 0.95

    gb = ml.GradientBoost(n_rounds=15, max_depth=3, task="classify", seed=12).fit(X, y)
    assert gb.predict_proba(X).shape == (60, 3)
    assert gb.score(X, y) > 0.95


def test_knn_distance_and_dbscan():
    X = np.array([[0.0, 0.0], [0.1, 0.0], [0.0, 0.1], [5.0, 5.0], [5.1, 5.0], [5.0, 5.1], [20.0, 20.0]])
    labels = ml.DBSCAN(eps=0.5, min_samples=2).fit_predict(X)
    assert labels[0] == labels[1] == labels[2]
    assert labels[3] == labels[4] == labels[5]
    assert labels[0] != labels[3]
    assert labels[6] == -1

    knn = ml.KNN(k=3, task="classify", weights="distance").fit(X[:6], np.array([0, 0, 0, 1, 1, 1]))
    assert list(knn.predict([[0.05, 0.05], [5.05, 5.05]])) == [0, 1]


def test_nn_batchnorm_dropout_adamw_binary_ce_and_save(tmp_path):
    rng = np.random.default_rng(99)
    X = np.vstack([rng.normal(-1.5, 0.4, (30, 4)), rng.normal(1.5, 0.4, (30, 4))])
    y = np.array([0] * 30 + [1] * 30)

    net = ml.Network([
        ml.Dense(4, 8, activation="relu", seed=99),
        ml.BatchNorm(8),
        ml.Dropout(p=0.1, seed=99),
        ml.Dense(8, 1, activation="sigmoid", seed=99),
    ])
    net.fit(
        X,
        y,
        optimizer=ml.AdamW(lr=0.05, weight_decay=0.001),
        loss="cross_entropy",
        epochs=25,
        batch_size=16,
        validation_split=0.2,
        patience=10,
        seed=99,
    )
    assert len(net.val_losses) > 0
    assert net.score(X, y) >= 0.85

    path = tmp_path / "net.pkl"
    ml.save(net, path)
    reloaded = ml.load(path)
    assert np.array_equal(reloaded.predict(X), net.predict(X))


def test_metrics_averages_and_log_loss():
    y_true = [0, 1, 2, 2]
    y_pred = [0, 2, 2, 2]
    assert 0.0 <= ml.f1(y_true, y_pred, average="micro") <= 1.0
    assert 0.0 <= ml.f1(y_true, y_pred, average="weighted") <= 1.0
    assert np.isclose(ml.precision(y_true, y_pred, average="micro"), ml.accuracy(y_true, y_pred))

    probs = [[0.9, 0.05, 0.05], [0.1, 0.8, 0.1], [0.05, 0.05, 0.9], [0.05, 0.05, 0.9]]
    assert ml.log_loss(y_true, probs) < 0.25


def test_help_catalog_covers_new_symbols():
    import inspect
    from mymllib.help import _HELP

    skip_params = {"tensor", "help"}
    skip_symbols = {"loocv", "gd", "nesterov", "layer", "baseestimator", "classifiermixin", "regressormixin", "transformermixin"}

    for name in dir(ml):
        if name.startswith("_"):
            continue
        obj = getattr(ml, name)
        if not callable(obj) or name.lower() in skip_symbols:
            continue
        assert name.lower() in _HELP, f"Missing help entry for {name}"
        if name.lower() not in skip_params:
            sig = inspect.signature(obj)
            actual = [p for p in sig.parameters if p != "self"]
            documented = list(_HELP[name.lower()].get("params", {}).keys())
            assert set(actual) == set(documented), f"{name} params mismatch: {actual} vs {documented}"

    ml.help("pipeline")
    ml.help("nag")
    ml.help("adagrad")


@pytest.mark.parametrize(
    "opt_cls,kwargs",
    [
        (ml.GD, {"lr": 0.05}),
        (ml.SGD, {"lr": 0.05}),
        (ml.Momentum, {"lr": 0.05}),
        (ml.NAG, {"lr": 0.05}),
        (ml.Nesterov, {"lr": 0.05}),
        (ml.Adagrad, {"lr": 0.2}),
        (ml.Adadelta, {"lr": 1.0}),
        (ml.RMSProp, {"lr": 0.05}),
        (ml.Adam, {"lr": 0.05}),
        (ml.AdamW, {"lr": 0.05, "weight_decay": 0.001}),
        (ml.Adamax, {"lr": 0.05}),
        (ml.Nadam, {"lr": 0.05}),
    ],
)
def test_all_optimizers_on_network_and_linear_models(opt_cls, kwargs):
    rng = np.random.default_rng(7)
    X_reg = rng.standard_normal((40, 3))
    y_reg = 2.0 * X_reg[:, 0] - 1.0 * X_reg[:, 1] + 0.5

    # Works as optimizer instance in Linear and Network
    lin = ml.Linear(method="gd", max_iter=80, optimizer=opt_cls(**kwargs), seed=7).fit(X_reg, y_reg)
    assert lin.losses[-1] < lin.losses[0]

    net = ml.Network([ml.Dense(3, 4, activation="relu", seed=7), ml.Dense(4, 1, activation="linear", seed=7)])
    net.fit(X_reg, y_reg, optimizer=opt_cls(**kwargs), loss="mse", epochs=15, batch_size=16, seed=7)
    assert np.isfinite(net.losses[-1])


def test_string_optimizers_across_classic_models():
    rng = np.random.default_rng(3)
    X = rng.standard_normal((40, 2))
    y_bin = (X[:, 0] + X[:, 1] > 0).astype(int)
    y_mc = np.where(X[:, 0] > 0.5, 2, y_bin)

    for opt_name in ("gd", "momentum", "nag", "adagrad", "adadelta", "rmsprop", "adam", "adamw", "adamax", "nadam"):
        lr = 1.0 if opt_name == "adadelta" else 0.05
        assert ml.Logistic(lr=lr, max_iter=30, optimizer=opt_name).fit(X, y_bin).score(X, y_bin) >= 0.7
        assert ml.Softmax(lr=lr, max_iter=30, optimizer=opt_name).fit(X, y_mc).score(X, y_mc) >= 0.6
        assert ml.GLM(family="bernoulli", lr=lr, max_iter=30, optimizer=opt_name).fit(X, y_bin).score(X, y_bin) >= 0.7
        assert ml.ElasticNet(lr=lr, max_iter=30, alpha=0.01, optimizer=opt_name).fit(X, y_bin.astype(float)).predict(X).shape == (40,)

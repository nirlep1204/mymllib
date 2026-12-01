# mymllib — A personal machine learning library built from scratch.

# Base, Pipelines & Persistence
from .base import BaseEstimator, ClassifierMixin, RegressorMixin, TransformerMixin
from .persistence import load, save
from .pipeline import Pipeline

# Preprocessing & Data Utilities
from .data.preprocess import (
    Encoder,
    LabelEncoder,
    Normalizer,
    OrdinalEncoder,
    Scaler,
    SimpleImputer,
    split,
    xy,
)

# Supervised Models
from .models.gda import GDA
from .models.glm import GLM
from .models.knn import KNN
from .models.linear import ElasticNet, Linear
from .models.logistic import Logistic
from .models.naive_bayes import BernoulliNB, GaussianNB, MultinomialNB
from .models.perceptron import Perceptron
from .models.softmax import Softmax
from .models.svm import SVM
from .models.svr import SVR

# Clustering
from .cluster.dbscan import DBSCAN
from .cluster.gmm import GMM
from .cluster.hierarchical import Hierarchical
from .cluster.kmeans import KMeans

# Dimensionality Reduction
from .reduce.factor import Factor
from .reduce.ica import ICA
from .reduce.pca import PCA

# Trees & Ensembles
from .trees.adaboost import AdaBoost
from .trees.bag import Bag
from .trees.forest import Forest
from .trees.gradient_boost import GradientBoost
from .trees.tree import Tree
from .trees.xgboost import XGBoost

# Neural Networks
from .nn.layers import BatchNorm, Dense, Dropout, Layer
from .nn.network import Network
from .nn.optimizers import (
    GD,
    NAG,
    SGD,
    Adadelta,
    Adagrad,
    Adam,
    Adamax,
    AdamW,
    Momentum,
    Nadam,
    Nesterov,
    RMSProp,
)

# Metrics
from .metrics.scores import (
    accuracy,
    auc,
    confusion,
    f1,
    log_loss,
    mae,
    mse,
    precision,
    r2,
    recall,
    rmse,
    roc_auc_score,
    roc_curve,
    silhouette,
    wcss,
)

# Validation & Hyperparameter Tuning
from .validation.cv import (
    KFold,
    LeaveOneOut,
    LOOCV,
    ShuffleSplit,
    StratifiedKFold,
    TimeSeriesSplit,
    cross_validate,
)
from .validation.search import GridSearchCV, RandomSearchCV

# Plotting & Visualizations
from .plot.plots import (
    boundary,
    cluster_plot,
    confusion_plot,
    dendrogram,
    feature_importance,
    hist,
    line,
    loss_plot,
    pca_plot,
    residual_plot,
    roc_plot,
    scatter,
)

# Autograd & Tensors
from .autograd import Tensor, draw_dot

# Interactive Help
from .help import help

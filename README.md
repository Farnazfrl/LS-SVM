# LS-SVM

NumPy implementations of Least-Squares Support Vector Machine (LS-SVM) classifiers, from single-view to multi-view:

| Class | File | Description |
|---|---|---|
| `LSSVM` | `MV-LSSVM.py` | Binary LS-SVM (dual form, RBF kernel), labels in {-1, +1} |
| `MultiClassLSSVM` | `MV-LSSVM.py` | One-vs-all multiclass LS-SVM |
| `MultiViewLSSVM` | `MV-LSSVM.py` | Multi-view LS-SVM with error coupling across views (MV-LSSVM, Houthuys et al., 2018) |
| `TMV_RKM` | `TMV_RKM.py` | Tensor-based multi-view Restricted Kernel Machine (ρ-TMV-RKM), RBF kernel per view |
| `PrecomputedTMV_RKM` | `TMV_RKM.py` | ρ-TMV-RKM from precomputed per-view kernels |

## Requirements

- Python 3.10+
- `numpy`
- `scipy` and `scikit-learn` (used by `MV-LSSVM.py`)

```bash
pip install numpy scipy scikit-learn
```

## Usage

Multi-view models take a **list of arrays, one per view**. Every view has the same samples in the same order: `X_views[v]` has shape `(n_samples, n_features_v)`.

### ρ-TMV-RKM

```python
from TMV_RKM import TMV_RKM

model = TMV_RKM(eta=1.0, lam=1e-3, rho=0.5, gamma_rbf=[0.2, 0.1])
model.fit([X1_train, X2_train], y_train)
y_pred = model.predict([X1_test, X2_test])        # class labels
scores = model.decision_function([X1_test, X2_test])  # (n_test, n_classes)
```

Main parameters:

- `rho` ∈ [0, 1]: blends the sum of view kernels (`rho=0`) with their element-wise product (`rho=1`).
- `eta`, `lam`: regularization.
- `gamma_rbf`: RBF width, one value for all views or one value per view.
- `decision`: `"beta_sum"` (default, weighted sum of view kernels with weights `betas`, uniform if not given) or `"product"` (the same kernel mix used in training).

With your own kernels, use `PrecomputedTMV_RKM`. `fit` takes the train-vs-train kernel of each view, and `predict` takes the test-vs-train kernels:

```python
from TMV_RKM import PrecomputedTMV_RKM

model = PrecomputedTMV_RKM(rho=0.5).fit([K1_train, K2_train], y_train)
y_pred = model.predict([K1_test, K2_test])
```

### MV-LSSVM and single-view LS-SVM

The hyphen in `MV-LSSVM.py` stops a normal `import`, so load the file with `importlib`:

```python
import importlib.util

spec = importlib.util.spec_from_file_location("mv_lssvm", "MV-LSSVM.py")
mv_lssvm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mv_lssvm)

# Multi-view: gamma is a list with one regularization value per view
mv = mv_lssvm.MultiViewLSSVM(gamma=[1.0, 1.0], gamma_rbf=0.5, ro=10)
mv.fit([X1_train, X2_train], y_train)
y_pred = mv.predict([X1_test, X2_test])

# Single view, multiclass
mc = mv_lssvm.MultiClassLSSVM(gamma=1.0, gamma_rbf=0.5).fit(X_train, y_train)
y_pred = mc.predict(X_test)
```

For multiclass problems, `MultiClassLSSVM.predict` and `MultiViewLSSVM.predict` return class **indices** (positions in `np.unique(y_train)`), not the original labels. `TMV_RKM` returns the original labels.

## References

- L. Houthuys, R. Langone, J. A. K. Suykens. *Multi-view least squares support vector machines classification.* Neurocomputing, 2018.
- L. Houthuys, J. A. K. Suykens. *Tensor-based restricted kernel machines for multi-view classification.* Information Fusion, 2021.

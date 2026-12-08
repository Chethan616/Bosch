"""Predictor Agent for service-window data: P(outage within H minutes) + time-to-failure,
with per-feature contributions (TreeSHAP via LightGBM pred_contrib) and counterfactuals."""
import lightgbm as lgb
import numpy as np
import pandas as pd

H = 15  # minutes
SIG = ["error_rate", "lat_p95", "n_5xx", "rare_templates", "volume", "z_error_rate", "z_lat_p95"]


def predictor_features(det: pd.DataFrame) -> pd.DataFrame:
    """Wide table: one row per window, per-service signals + 5/15-min means + 10-min slope."""
    wide = det[SIG].unstack("service")
    wide.columns = [f"{s}__{f}" for f, s in wide.columns]
    wide = wide.fillna(0)
    out = [wide]
    for k in (5, 15):
        out.append(wide.rolling(k, min_periods=1).mean().add_suffix(f"__m{k}"))
    er = wide[[c for c in wide.columns if c.endswith("__z_error_rate") or c.endswith("__z_lat_p95")]]
    out.append((er.rolling(5, min_periods=1).mean() - er.shift(10).rolling(5, min_periods=1).mean()).fillna(0).add_suffix("__slope10"))
    X = pd.concat(out, axis=1)
    X["max_z"] = det["z_max"].unstack("service").max(axis=1)
    # services with z >= 4 now (independent of the detector's alarm confirmation; chosen on validation)
    X["n_services_anom"] = (det["z_max"] >= 4).unstack("service").sum(axis=1)
    return X.astype(np.float32)


def targets(index, incidents, h=H):
    t = index.values
    y = np.zeros(len(t), dtype=int); ttf = np.full(len(t), np.inf); during = np.zeros(len(t), bool)
    for r in incidents.itertuples():
        s, e = np.datetime64(r.outage_start_ts), np.datetime64(r.outage_end_ts)
        before = (t < s) & (t >= s - np.timedelta64(h, "m"))
        y |= before
        mins = (s - t) / np.timedelta64(1, "m")
        ttf = np.where((t < s) & (mins < ttf), mins, ttf)
        during |= (t >= s) & (t < e)
    return y, np.minimum(ttf, 240), during


class PredictorAgent:
    def fit(self, X, y, ttf, train_mask, val_mask):
        self.cols = list(X.columns)
        self.clf = lgb.LGBMClassifier(n_estimators=600, learning_rate=.03, num_leaves=15, min_child_samples=30,
                                      subsample=.8, subsample_freq=1, colsample_bytree=.7, verbose=-1, random_state=0)
        self.clf.fit(X[train_mask], y[train_mask], eval_set=[(X[val_mask], y[val_mask])],
                     callbacks=[lgb.early_stopping(80, verbose=False)])
        near = ttf <= 60
        self.reg = lgb.LGBMRegressor(n_estimators=400, learning_rate=.05, num_leaves=15, verbose=-1, random_state=0)
        self.reg.fit(X[train_mask & near], np.log1p(ttf[train_mask & near]))
        self.baseline = X[train_mask & (y == 0)].median()
        # Platt calibration on validation (monotonic, so ranking/PR-AUC is unchanged) so that
        # "risk 0.7" means roughly 70% of such windows are followed by an outage
        from sklearn.linear_model import LogisticRegression
        self.cal = LogisticRegression(C=10).fit(self._logit(X[val_mask]), y[val_mask])
        return self

    def _logit(self, X):
        p = np.clip(self.clf.predict_proba(X[self.cols])[:, 1], 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p)).reshape(-1, 1)

    def predict(self, X):
        return self.cal.predict_proba(self._logit(X))[:, 1]

    def ttf(self, X):
        return np.expm1(self.reg.predict(X[self.cols]))

    def explain(self, X, i, top=6):
        """Per-feature SHAP contributions (log-odds) and a per-service counterfactual."""
        row = X[self.cols].iloc[[i]]
        contrib = self.clf.booster_.predict(row, pred_contrib=True)[0]
        c = pd.Series(contrib[:-1], index=self.cols).sort_values(ascending=False)
        p0 = float(self.predict(row)[0])
        cf = []
        services = sorted({col.split("__")[0] for col in self.cols if "__" in col})
        for s in services:
            r2 = row.copy()
            for col in self.cols:
                if col.startswith(s + "__"):
                    r2[col] = self.baseline[col]
            cf.append(dict(service=s, risk_if_normal=round(float(self.predict(r2)[0]), 3)))
        cf.sort(key=lambda d: d["risk_if_normal"])
        feats = [dict(feature=k, contribution=round(float(v), 3), value=round(float(row[k].iloc[0]), 3),
                      baseline=round(float(self.baseline[k]), 3)) for k, v in c.head(top).items() if v > 0]
        return dict(risk=round(p0, 3), top_features=feats, counterfactuals=cf)


def risk_level(p):
    return "HIGH" if p >= 0.6 else "MEDIUM" if p >= 0.3 else "LOW"

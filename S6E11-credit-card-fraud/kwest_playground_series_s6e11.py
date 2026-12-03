import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
import lightgbm as lgb

BASE = '/kaggle/input/competitions/playground-series-s6e11'
train = pd.read_csv(f'{BASE}/train.csv')
test  = pd.read_csv(f'{BASE}/test.csv')

TARGET = [c for c in train.columns if c not in test.columns][0]
print('TARGET:', TARGET)
y = train[TARGET].astype(int).values
RAW = [c for c in train.columns if c not in (TARGET, 'id')]
print('RAW features:', len(RAW), RAW)

# ---------- feature engineering: 20 engineered features ----------
def build(df):
    d = pd.DataFrame(index=df.index)
    for c in RAW:
        d[c] = df[c]
    amt = df['amount_usd']
    bal = df['account_balance_usd']
    vel = df['velocity_score']
    risk = df['merchant_risk_score']
    dist = df['distance_from_home_km']
    hrs = df['hours_since_last_txn']
    cvv = df['cvv_retry_count']
    age = df['customer_age']
    card = df['card_age_months']
    disp = df['prior_disputes']

    # 1-20 engineered
    d['amt_last_digit']   = (amt * 100).round().astype('int64') % 10
    d['amt_is_round']     = (amt.round() == amt).astype(int)
    d['amt_log']          = np.log1p(amt.clip(lower=0))
    d['amt_per_balance']  = amt / (bal + 1)
    d['amt_over_bal']     = (amt > bal).astype(int)
    d['bal_log']          = np.log1p(bal.clip(lower=0))
    d['has_disputes']     = (disp > 0).astype(int)
    d['disp_per_year']    = disp / (card / 12 + 1)
    d['card_age_ratio']   = card / (age * 12 + 1)
    d['age_x_card']       = age * card
    d['dist_per_hour']    = dist / (hrs + 1)
    d['dist_log']         = np.log1p(dist.clip(lower=0))
    d['is_night']         = ((hrs % 24) < 6).astype(int)
    d['cvv_per_velocity'] = cvv / (vel + 1)
    d['cvv_x_dist']       = cvv * dist
    d['risk_combo']       = risk * vel
    d['risk_sum']         = risk + vel
    d['risk_x_dist']      = risk * dist
    d['risk_flag_x_risk'] = ((risk > risk.median()) & (vel > vel.median())).astype(int) * risk
    d['txn24_per_hour']   = df['txn_count_24h'] / (hrs + 1) if 'txn_count_24h' in df.columns else 0
    return d

X  = build(train)
Xt = build(test)
print('total features:', X.shape[1])

CATS = [c for c in X.columns if X[c].dtype == 'object' or str(X[c].dtype) == 'str']
print('categoricals:', CATS)
for c in CATS:
    cats = pd.Index(sorted(set(X[c].astype(str)) | set(Xt[c].astype(str))))
    X[c]  = pd.Categorical(X[c].astype(str), categories=cats)
    Xt[c] = pd.Categorical(Xt[c].astype(str), categories=cats)
for c in X.columns:
    if X[c].dtype == bool:
        X[c] = X[c].astype(int); Xt[c] = Xt[c].astype(int)

NF, SEED = 5, 42
skf = StratifiedKFold(n_splits=NF, shuffle=True, random_state=SEED)
folds = list(skf.split(X, y))

def run_lgb(cols, y_override=None):
    yy = y if y_override is None else y_override
    oof = np.zeros(len(X)); fa = []
    for tr, va in folds:
        Xtr = X.iloc[tr][cols]; Xva = X.iloc[va][cols]
        ytr = yy[tr]; yva = yy[va]
        m = lgb.LGBMClassifier(
            n_estimators=20000, learning_rate=0.01, num_leaves=4,
            min_child_samples=40, subsample=0.9, subsample_freq=1,
            colsample_bytree=0.8, reg_lambda=1.0, n_jobs=-1, verbose=-1,
            random_state=SEED)
        m.fit(Xtr, ytr, eval_set=[(Xva, yva)], eval_metric='auc',
              callbacks=[lgb.early_stopping(300, verbose=False)])
        oof[va] = m.predict_proba(Xva)[:, 1]
        fa.append(roc_auc_score(yva, oof[va]))
    return oof, fa

# ---------- baseline: 24 raw features ----------
print('\n=== BASELINE: 24 raw features ===')
b_oof, b_folds = run_lgb(RAW)
b_auc = roc_auc_score(y, b_oof)
print(f'baseline OOF AUC: {b_auc:.6f}')
print('fold AUCs:', [f'{a:.6f}' for a in b_folds])

# ---------- full: raw + 20 engineered ----------
ALL = list(X.columns)
print(f'\n=== RAW + 20 ENGINEERED ({len(ALL)} features) ===')
n_oof, n_folds = run_lgb(ALL)
n_auc = roc_auc_score(y, n_oof)
print(f'new OOF AUC: {n_auc:.6f}')
print('fold AUCs:', [f'{a:.6f}' for a in n_folds])

# ---------- per-fold delta ----------
print('\n=== per-fold delta (new - base) ===')
diffs = []
for i, (tr, va) in enumerate(folds):
    d = n_folds[i] - b_folds[i]; diffs.append(d)
    print(f'fold {i}: base {b_folds[i]:.6f}  new {n_folds[i]:.6f}  delta {d:+.6f}')
diffs = np.array(diffs)
print(f'folds improved: {(diffs>0).sum()}/{NF}  mean delta {diffs.mean():+.6f}  std {diffs.std():.6f}')
print(f'pooled delta: {n_auc - b_auc:+.6f}')

# ---------- shuffled-label control ----------
print('\n=== shuffled-label control (expect ~0.5) ===')
rng = np.random.RandomState(0)
y_shuf = rng.permutation(y)
c_oof, _ = run_lgb(ALL, y_override=y_shuf)
print(f'control AUC: {roc_auc_score(y_shuf, c_oof):.6f}')

# ---------- feature importance on full data ----------
print('\n=== top 20 features by gain (full-data fit) ===')
m = lgb.LGBMClassifier(n_estimators=600, learning_rate=0.03, num_leaves=8,
    min_child_samples=40, subsample=0.9, subsample_freq=1, colsample_bytree=0.8,
    reg_lambda=1.0, n_jobs=-1, verbose=-1, random_state=SEED)
m.fit(X[ALL], y)
imp = pd.Series(m.booster_.feature_importance('gain'), index=ALL).sort_values(ascending=False)
for i, (k, v) in enumerate(imp.head(20).items(), 1):
    print(f'{i:2d}. {k:22s} {v:12.1f}')

print(f'\nFINAL_OOF: auc {n_auc:.6f}')

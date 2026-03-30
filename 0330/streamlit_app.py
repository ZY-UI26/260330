import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from catboost import CatBoostRegressor
import warnings
warnings.filterwarnings('ignore')

# -------------------- 页面配置 + 终极CSS（px绝对单位） --------------------
st.set_page_config(page_title="Concrete Strength Prediction System (Incremental Learning)", layout="wide")

st.markdown("""
<style>
    /* 全局基础 */
    html, body, [class*="css"] {
        font-size: 16px;
    }
    
    /* ---------- 输入特征名：24px黑色加粗居中 ---------- */
    .feature-name {
        font-size: 24px !important;
        color: #000000 !important;
        font-weight: 700 !important;
        text-align: center !important;
        margin: 0 0 0px 0 !important;
        padding: 0 !important;
        line-height: 1.2 !important;
    }
    
    /* ---------- 输入框外层容器 ---------- */
    div[data-testid="stNumberInput"] {
        all: initial !important;
        display: flex !important;
        flex-direction: column !important;
        align-items: center !important;
        background: transparent !important;
        border: none !important;
        box-shadow: none !important;
        padding: 0 !important;
        margin: 0 0 2px 0 !important;
        width: auto !important;
    }
    
    /* 输入框本体：30px */
    div[data-testid="stNumberInput"] input {
        font-size: 30px !important;
        height: 3.5rem !important;
        width: 160px !important;
        border-radius: 8px !important;
        border: 1px solid #a0aec0 !important;
        background: white !important;
        padding: 0 8px !important;
        text-align: center !important;
        box-shadow: none !important;
        outline: none !important;
        font-weight: 500 !important;
    }
    div[data-testid="stNumberInput"] input:focus {
        border-color: #2ecc71 !important;
        box-shadow: 0 0 0 3px rgba(46, 204, 113, 0.2) !important;
    }
    
    /* 隐藏步进按钮 */
    input[type=number] {
        -moz-appearance: textfield !important;
        appearance: textfield !important;
    }
    input[type=number]::-webkit-inner-spin-button,
    input[type=number]::-webkit-outer-spin-button {
        -webkit-appearance: none !important;
        appearance: none !important;
        margin: 0 !important;
        display: none !important;
    }
    
    /* 列布局紧凑 */
    div.row-widget.stHorizontal {
        gap: 0.6rem !important;
        margin: 0 !important;
        padding: 0 !important;
        flex-wrap: wrap;
    }
    .stHorizontal > div {
        padding: 0 !important;
        min-width: 160px;
        flex: 0 0 auto;
        text-align: center;
        background: transparent !important;
        border: none !important;
    }
    
    /* ---------- 预测按钮：32px ---------- */
    .stButton > button {
        background-color: #2ecc71 !important;
        color: white !important;
        font-size: 32px !important;
        font-weight: 600 !important;
        border: none !important;
        border-radius: 12px !important;
        padding: 0.8rem 2.5rem !important;
        transition: 0.2s;
        margin-top: 1rem;
    }
    .stButton > button:hover {
        background-color: #27ae60 !important;
        box-shadow: 0 6px 16px rgba(46, 204, 113, 0.3) !important;
    }
    
    /* 侧边栏 */
    section[data-testid="stSidebar"] {
        background-color: #f1f5f9 !important;
    }
    
    /* 其他文本 */
    .stMarkdown, .stAlert, .stInfo, .stWarning {
        font-size: 16px !important;
    }
</style>
""", unsafe_allow_html=True)

# -------------------- 在线标准化器（不变） --------------------
class OnlineStandardScaler:
    # ... (完整代码保持不变，此处省略以节省篇幅，实际使用需包含全部方法)
    def __init__(self, mean=None, std=None, n_samples=0):
        self.mean = np.array(mean) if mean is not None else None
        self.std = np.array(std) if std is not None else None
        self.n_samples = n_samples
        self.M2 = None

    def partial_fit(self, X):
        X = np.asarray(X)
        n, m = X.shape
        if self.mean is None:
            self.mean = np.zeros(m)
            self.std = np.zeros(m)
            self.M2 = np.zeros(m)
            self.n_samples = 0

        for i in range(n):
            x = X[i]
            self.n_samples += 1
            delta = x - self.mean
            self.mean += delta / self.n_samples
            delta2 = x - self.mean
            self.M2 += delta * delta2

        if self.n_samples > 1:
            self.std = np.sqrt(self.M2 / (self.n_samples - 1))
        else:
            self.std = np.zeros(m)

    def transform(self, X):
        if self.mean is None:
            raise ValueError("Scaler not fitted")
        X = np.asarray(X)
        with np.errstate(divide='ignore', invalid='ignore'):
            X_scaled = (X - self.mean) / self.std
            X_scaled = np.where(self.std == 0, 0, X_scaled)
        return X_scaled

    def fit_transform(self, X):
        self.partial_fit(X)
        return self.transform(X)

# -------------------- 辅助函数（不变） --------------------
def load_data(uploaded_file):
    data = pd.read_excel(uploaded_file)
    for col in data.select_dtypes(include=[np.number]).columns:
        data[col] = pd.to_numeric(data[col], errors='coerce')
    return data

def get_feature_columns(data, target_cols):
    numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()
    feature_cols = [col for col in numeric_cols if col not in target_cols]
    return feature_cols

def train_single_model_incremental(X, y, target_name, old_model=None, old_scaler=None, min_samples=5):
    # ... (完整代码保持不变)
    n_samples = len(X)
    if n_samples < min_samples:
        st.warning(f"⚠️ Target {target_name} has only {n_samples} new samples (< {min_samples}), skipping incremental update.")
        return old_model, old_scaler, None

    if old_scaler is None:
        scaler = OnlineStandardScaler()
        scaler.partial_fit(X)
        X_scaled = scaler.transform(X)
    else:
        scaler = old_scaler
        scaler.partial_fit(X)
        X_scaled = scaler.transform(X)

    test_size = 0.2
    if n_samples < 10:
        test_size = 1 / n_samples if n_samples > 1 else 0
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=test_size, random_state=42, shuffle=True
        )
    except ValueError:
        X_train, y_train = X_scaled, y
        X_test, y_test = np.array([]), np.array([])

    if old_model is not None:
        model = CatBoostRegressor(random_state=42, verbose=False, thread_count=-1)
        model.fit(X_scaled, y, init_model=old_model, verbose=False)
        if len(X_test) > 0:
            y_pred = model.predict(X_test)
            rmse = np.sqrt(mean_squared_error(y_test, y_pred))
            r2 = r2_score(y_test, y_pred)
            mae = mean_absolute_error(y_test, y_pred)
            metrics = {'R2': r2, 'RMSE': rmse, 'MAE': mae}
        else:
            metrics = {'R2': np.nan, 'RMSE': np.nan, 'MAE': np.nan}
    else:
        param_grid = {
            'iterations': [200, 300],
            'learning_rate': [0.03, 0.05],
            'depth': [4, 6]
        }
        grid_search = GridSearchCV(
            estimator=CatBoostRegressor(random_state=42, verbose=False, thread_count=-1),
            param_grid=param_grid,
            cv=min(3, len(X_train)),
            scoring='neg_mean_squared_error',
            n_jobs=1,
            verbose=0
        )
        with st.spinner(f"Hyperparameter tuning for {target_name}..."):
            grid_search.fit(X_train, y_train)
        best_params = grid_search.best_params_
        model = CatBoostRegressor(**best_params, random_state=42, verbose=False, thread_count=-1)
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        metrics = {'R2': r2, 'RMSE': rmse, 'MAE': mae}

    return model, scaler, metrics

def train_all_models_incremental(data, target_cols, feature_cols, incremental=False):
    models = {}
    scalers = {}
    metrics = {}

    if incremental:
        existing_models, existing_scalers, _ = load_models_incremental(prefix='model', target_cols=target_cols)
    else:
        existing_models, existing_scalers = {}, {}

    for target in target_cols:
        if target not in data.columns:
            st.info(f"Target column {target} not found in data, skipping training.")
            continue

        df_target = data[feature_cols + [target]].dropna()
        if len(df_target) == 0:
            st.info(f"Target {target} has no complete rows of new data, skipping.")
            continue

        X_new = df_target[feature_cols]
        y_new = df_target[target]

        old_model = existing_models.get(target)
        old_scaler = existing_scalers.get(target)
        if old_model and old_scaler:
            st.info(f"Found existing model for {target}, performing incremental training.")
        else:
            st.info(f"No existing model for {target}, performing fresh training.")

        model, scaler, metric = train_single_model_incremental(
            X_new, y_new, target,
            old_model=old_model,
            old_scaler=old_scaler
        )
        if model is not None:
            models[target] = model
            scalers[target] = scaler
            if metric:
                metrics[target] = metric

    return models, scalers, metrics

def save_models_incremental(models, scalers, feature_cols, prefix='model'):
    for target in models:
        joblib.dump(models[target], f'{prefix}_{target}.pkl')
        joblib.dump(scalers[target], f'{prefix}_{target}_scaler.pkl')
    joblib.dump(feature_cols, f'{prefix}_feature_cols.pkl')
    st.success("Models saved successfully.")

def load_models_incremental(prefix='model', target_cols=None):
    models = {}
    scalers = {}
    feature_cols = None
    if target_cols is None:
        target_cols = []
    for target in target_cols:
        try:
            models[target] = joblib.load(f'{prefix}_{target}.pkl')
            scalers[target] = joblib.load(f'{prefix}_{target}_scaler.pkl')
        except FileNotFoundError:
            pass
    try:
        feature_cols = joblib.load(f'{prefix}_feature_cols.pkl')
    except FileNotFoundError:
        pass
    return models, scalers, feature_cols

# -------------------- Streamlit界面 --------------------
st.title("🧱 Concrete Strength Prediction System (Incremental Learning)")
st.markdown("Supports incremental training: upload new data to update models without merging historical data.")

if 'models' not in st.session_state:
    st.session_state.models = {}
    st.session_state.scalers = {}
    st.session_state.feature_cols = None
    st.session_state.trained_targets = []

mode = st.sidebar.radio("Select Mode", ["🔮 Predict", "📈 Train Models"])

TARGET_COLS = ['CS', 'FS', 'SS']

if mode == "📈 Train Models":
    st.header("Upload Data to Train Models")
    st.markdown("""
    - **Fresh training**: Upload an Excel file containing all historical data (or first-time training).
    - **Incremental training**: Check the box below, then upload an Excel file **with only new data**; models will be updated incrementally.
    """)
    incremental = st.checkbox("Incremental training (upload only new data)", value=False)
    uploaded_file = st.file_uploader("Choose Excel file", type=['xlsx'])
    if uploaded_file is not None:
        with st.spinner("Loading data..."):
            data = load_data(uploaded_file)
            st.write("Data preview (first 5 rows):", data.head())

            feature_cols = get_feature_columns(data, TARGET_COLS)
            if not feature_cols:
                st.error("No feature columns found. Please check your data.")
                st.stop()

            st.write(f"Detected feature columns: {feature_cols}")
            st.write(f"Target columns: {[c for c in TARGET_COLS if c in data.columns]}")

            models, scalers, metrics = train_all_models_incremental(
                data, TARGET_COLS, feature_cols, incremental=incremental
            )

            if models:
                st.session_state.models = models
                st.session_state.scalers = scalers
                st.session_state.feature_cols = feature_cols
                st.session_state.trained_targets = list(models.keys())
                save_models_incremental(models, scalers, feature_cols)
                st.subheader("Model Performance (on test set from this data)")
                for target, metric in metrics.items():
                    st.write(f"**{target}**: R² = {metric['R2']:.4f}, RMSE = {metric['RMSE']:.4f}, MAE = {metric['MAE']:.4f}")
                st.success("Training completed!")
            else:
                st.error("No models were successfully trained. Please check your data.")

elif mode == "🔮 Predict":
    st.header("Input Feature Values for Prediction")

    if not st.session_state.models:
        models, scalers, feature_cols = load_models_incremental(prefix='model', target_cols=TARGET_COLS)
        if models:
            st.session_state.models = models
            st.session_state.scalers = scalers
            st.session_state.feature_cols = feature_cols
            st.session_state.trained_targets = list(models.keys())
        else:
            st.warning("No models have been trained yet. Please go to the [Train Models] tab and upload data to train.")
            st.stop()

    feature_cols = st.session_state.feature_cols
    trained_targets = st.session_state.trained_targets

    st.write(f"Please input the following {len(feature_cols)} features:")
    input_values = {}
    cols = st.columns(4)
    for i, col_name in enumerate(feature_cols):
        with cols[i % 4]:
            # 使用class='feature-name'确保样式统一
            st.markdown(f"<p class='feature-name'>{col_name}</p>", unsafe_allow_html=True)
            input_values[col_name] = st.number_input(
                label="",
                value=0.0,
                format="%.4f",
                key=f"input_{col_name}"
            )

    if st.button("Predict", type="primary"):
        input_df = pd.DataFrame([input_values])
        results = {}
        for target in trained_targets:
            model = st.session_state.models[target]
            scaler = st.session_state.scalers[target]
            X_input = scaler.transform(input_df[feature_cols].values)
            pred = model.predict(X_input)[0]
            results[target] = pred

        st.header("Prediction Results")
        col1, col2, col3 = st.columns(3)
        target_display = {
            'CS': ('Compressive Strength', col1),
            'FS': ('Flexural Strength', col2),
            'SS': ('Splitting Tensile Strength', col3)
        }
        for target, (name, col) in target_display.items():
            with col:
                if target in results:
                    # 完全自定义HTML显示结果，确保标签和数值字体大小可控
                    st.markdown(f"""
                    <div style="background-color:#f8fafd; border-radius:20px; padding:1.5rem 0.5rem; box-shadow:0 8px 20px rgba(0,0,0,0.05); border:1px solid #e9ecef; text-align:center;">
                        <p style="font-size:24px; font-weight:700; color:#2c3e50; margin:0 0 10px 0;">{name}</p>
                        <p style="font-size:48px; font-weight:700; color:#1e2b38; margin:0;">{results[target]:.2f} MPa</p>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.metric(name, "Not trained")
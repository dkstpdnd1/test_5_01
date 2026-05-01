# ensemble_lstm_xgb_rf_area_prediction_fast_gpu.py

import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from xgboost import XGBRegressor

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras import mixed_precision


# ============================================================
# 0. 경로 및 기본 설정
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(BASE_DIR, "data")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

os.makedirs(OUTPUT_DIR, exist_ok=True)

TRAIN_DATES = [
    "2025-09-01", "2025-09-02", "2025-09-03", "2025-09-04",
    "2025-09-05", "2025-09-06", "2025-09-07", "2025-09-08",
    "2025-09-09", "2025-09-10", "2025-09-11", "2025-09-12",
    "2025-09-13"
]

TEST_DATE = "2025-09-14"

TIME_INDEX_COL = "time_index"
AREA_COL = "area"
VALUE_COL = "num_people"

SEQ_LEN = 60
FORECAST_HORIZON = 1

LSTM_WEIGHT = 0.5
XGB_WEIGHT = 0.3
RF_WEIGHT = 0.2

RANDOM_STATE = 42

USE_CACHE = True
CACHE_PATH = os.path.join(OUTPUT_DIR, "cached_1min_data.csv")

LSTM_VALID_RATIO = 0.15


# ============================================================
# 1. GPU 설정
# ============================================================

def setup_gpu():
    print("========== GPU Check ==========")

    gpus = tf.config.list_physical_devices("GPU")

    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)

            mixed_precision.set_global_policy("mixed_float16")

            print(f"TensorFlow GPU 사용 가능: {gpus}")
            print("Mixed precision enabled: mixed_float16")
            return True

        except RuntimeError as e:
            print("GPU 설정 중 오류:", e)
            return False

    print("TensorFlow GPU를 찾지 못했습니다. CPU로 실행합니다.")
    return False


GPU_AVAILABLE = setup_gpu()


# ============================================================
# 2. 10초 데이터를 1분 평균 데이터로 변환
# ============================================================

def preprocess_to_1min(df, date_str):
    df = df.copy()

    df[TIME_INDEX_COL] = df[TIME_INDEX_COL].astype(np.int32)
    df[VALUE_COL] = df[VALUE_COL].astype(np.float32)

    # time_index 1개 = 10초, 6개 = 1분
    df["minute_index"] = (df[TIME_INDEX_COL] - 1) // 6

    base_time = pd.to_datetime(date_str)
    df["timestamp"] = base_time + pd.to_timedelta(df["minute_index"], unit="m")

    df_1min = (
        df.groupby(["timestamp", AREA_COL], as_index=False, observed=True)[VALUE_COL]
          .mean()
          .rename(columns={AREA_COL: "zone", VALUE_COL: "y"})
    )

    df_1min["y"] = df_1min["y"].astype(np.float32)
    return df_1min


def load_and_preprocess_files(raw_dir, dates):
    all_df = []
    usecols = [TIME_INDEX_COL, AREA_COL, VALUE_COL]

    for date in dates:
        compact_date = date.replace("-", "")
        file_path = os.path.join(
            raw_dir,
            f"area_count_time_full_{compact_date}.csv"
        )

        if not os.path.exists(file_path):
            raise FileNotFoundError(f"파일을 찾을 수 없습니다:\n{file_path}")

        print(f"Loading: {file_path}")

        df = pd.read_csv(file_path, usecols=usecols)
        df_1min = preprocess_to_1min(df, date)
        all_df.append(df_1min)

    return pd.concat(all_df, ignore_index=True)


def load_or_make_1min_data():
    if USE_CACHE and os.path.exists(CACHE_PATH):
        print("========== Load Cached 1-minute Data ==========")
        full_df = pd.read_csv(CACHE_PATH)
        full_df["timestamp"] = pd.to_datetime(full_df["timestamp"])
        return full_df

    print("========== Load & 1-minute Aggregation ==========")

    train_1min = load_and_preprocess_files(RAW_DIR, TRAIN_DATES)
    test_1min = load_and_preprocess_files(RAW_DIR, [TEST_DATE])

    full_df = pd.concat([train_1min, test_1min], ignore_index=True)

    if USE_CACHE:
        full_df.to_csv(CACHE_PATH, index=False, encoding="utf-8-sig")
        print("Cached saved:", CACHE_PATH)

    return full_df


# ============================================================
# 3. Feature Engineering
# ============================================================

def add_time_features(df):
    df = df.copy()

    df["minute"] = df["timestamp"].dt.minute.astype(np.int16)
    df["hour"] = df["timestamp"].dt.hour.astype(np.int16)
    df["dayofweek"] = df["timestamp"].dt.dayofweek.astype(np.int16)

    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24).astype(np.float32)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24).astype(np.float32)

    df["minute_sin"] = np.sin(2 * np.pi * df["minute"] / 60).astype(np.float32)
    df["minute_cos"] = np.cos(2 * np.pi * df["minute"] / 60).astype(np.float32)

    return df


def add_lag_rolling_features(df):
    df = df.copy()
    df = df.sort_values(["zone", "timestamp"])

    lag_list = [1, 2, 3, 5, 10, 15, 30, 60]
    rolling_list = [3, 5, 10, 15, 30, 60]

    for lag in lag_list:
        df[f"lag_{lag}"] = (
            df.groupby("zone")["y"]
              .shift(lag)
              .astype(np.float32)
        )

    shifted = df.groupby("zone")["y"].shift(1)

    for window in rolling_list:
        df[f"rolling_mean_{window}"] = (
            shifted.groupby(df["zone"])
                   .rolling(window)
                   .mean()
                   .reset_index(level=0, drop=True)
                   .astype(np.float32)
        )

        df[f"rolling_std_{window}"] = (
            shifted.groupby(df["zone"])
                   .rolling(window)
                   .std()
                   .reset_index(level=0, drop=True)
                   .astype(np.float32)
        )

    df["target"] = (
        df.groupby("zone")["y"]
          .shift(-FORECAST_HORIZON)
          .astype(np.float32)
    )

    df = df.dropna().reset_index(drop=True)
    return df


# ============================================================
# 4. LSTM Sequence 생성
# ============================================================

def make_lstm_sequences(df, feature_cols):
    X_list = []
    y_list = []
    meta_list = []

    for zone, g in df.groupby("zone"):
        g = g.sort_values("timestamp").reset_index(drop=True)

        X_values = g[feature_cols].values.astype(np.float32)
        y_values = g["target"].values.astype(np.float32)

        for i in range(SEQ_LEN, len(g)):
            X_list.append(X_values[i - SEQ_LEN:i])
            y_list.append(y_values[i])
            meta_list.append({
                "timestamp": g.loc[i, "timestamp"],
                "zone": zone,
                "actual": y_values[i]
            })

    return (
        np.array(X_list, dtype=np.float32),
        np.array(y_list, dtype=np.float32),
        pd.DataFrame(meta_list)
    )


def split_lstm_train_valid(X, y, valid_ratio=0.15):
    split_idx = int(len(X) * (1 - valid_ratio))

    X_train = X[:split_idx]
    y_train = y[:split_idx]

    X_valid = X[split_idx:]
    y_valid = y[split_idx:]

    return X_train, y_train, X_valid, y_valid


# ============================================================
# 5. 모델 정의
# ============================================================

def build_lstm_model(input_shape):
    model = Sequential([
        Input(shape=input_shape),

        LSTM(48, return_sequences=True),
        Dropout(0.15),

        LSTM(24),
        Dropout(0.15),

        Dense(24, activation="relu"),

        # mixed precision 사용 시 출력층은 float32 권장
        Dense(1, dtype="float32")
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="mse"
    )

    return model


def build_xgb_model():
    if GPU_AVAILABLE:
        return XGBRegressor(
            n_estimators=350,
            max_depth=6,
            learning_rate=0.04,
            subsample=0.85,
            colsample_bytree=0.85,
            objective="reg:squarederror",
            random_state=RANDOM_STATE,
            n_jobs=-1,
            tree_method="hist",
            device="cuda"
        )

    return XGBRegressor(
        n_estimators=350,
        max_depth=6,
        learning_rate=0.04,
        subsample=0.85,
        colsample_bytree=0.85,
        objective="reg:squarederror",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        tree_method="hist"
    )


def build_rf_model():
    return RandomForestRegressor(
        n_estimators=120,
        max_depth=14,
        min_samples_split=5,
        min_samples_leaf=2,
        max_features="sqrt",
        bootstrap=True,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )


# ============================================================
# 6. 평가 함수
# ============================================================

def evaluate_result(df, pred_col):
    y_true = df["actual"].values.astype(np.float32)
    y_pred = df[pred_col].values.astype(np.float32)

    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)

    mape = np.mean(
        np.abs((y_true - y_pred) / np.maximum(np.abs(y_true), 1))
    ) * 100

    return {
        "MAE": mae,
        "MAPE(%)": mape,
        "RMSE": rmse,
        "R2": r2
    }


# ============================================================
# 7. 메인 파이프라인
# ============================================================

def main():
    print("========== Path Check ==========")
    print("BASE_DIR:", BASE_DIR)
    print("RAW_DIR:", RAW_DIR)
    print("OUTPUT_DIR:", OUTPUT_DIR)

    full_df = load_or_make_1min_data()

    print("1-minute data shape:", full_df.shape)

    print("\n========== Feature Engineering ==========")

    full_df = add_time_features(full_df)
    full_df = add_lag_rolling_features(full_df)

    full_df["date_str"] = full_df["timestamp"].dt.strftime("%Y-%m-%d")

    train_df = full_df[full_df["date_str"].isin(TRAIN_DATES)].copy()
    test_df = full_df[full_df["date_str"] == TEST_DATE].copy()

    print("Train shape:", train_df.shape)
    print("Test shape:", test_df.shape)

    feature_cols = [
        col for col in train_df.columns
        if col not in [
            "timestamp",
            "date",
            "date_str",
            "zone",
            "target"
        ]
    ]

    print("\nFeature columns:")
    print(feature_cols)

    # ========================================================
    # 8. Tabular 모델 데이터
    # ========================================================

    X_train_tab = train_df[feature_cols].values.astype(np.float32)
    y_train_tab = train_df["target"].values.astype(np.float32)

    X_test_tab = test_df[feature_cols].values.astype(np.float32)

    tab_scaler = MinMaxScaler()
    X_train_tab_scaled = tab_scaler.fit_transform(X_train_tab).astype(np.float32)
    X_test_tab_scaled = tab_scaler.transform(X_test_tab).astype(np.float32)

    # ========================================================
    # 9. XGBoost
    # ========================================================

    print("\n========== Train XGBoost ==========")

    xgb_model = build_xgb_model()
    xgb_model.fit(X_train_tab_scaled, y_train_tab)

    xgb_pred = xgb_model.predict(X_test_tab_scaled).astype(np.float32)

    # ========================================================
    # 10. RandomForest
    # ========================================================

    print("\n========== Train RandomForest ==========")

    rf_model = build_rf_model()
    rf_model.fit(X_train_tab_scaled, y_train_tab)

    rf_pred = rf_model.predict(X_test_tab_scaled).astype(np.float32)

    # ========================================================
    # 11. LSTM
    # ========================================================

    print("\n========== Train LSTM ==========")

    lstm_scaler = MinMaxScaler()

    train_df_lstm = train_df.copy()
    test_df_lstm = test_df.copy()

    train_df_lstm[feature_cols] = lstm_scaler.fit_transform(
        train_df_lstm[feature_cols]
    ).astype(np.float32)

    test_df_lstm[feature_cols] = lstm_scaler.transform(
        test_df_lstm[feature_cols]
    ).astype(np.float32)

    X_train_lstm_all, y_train_lstm_all, _ = make_lstm_sequences(
        train_df_lstm,
        feature_cols
    )

    X_test_lstm, y_test_lstm, lstm_meta = make_lstm_sequences(
        test_df_lstm,
        feature_cols
    )

    X_train_lstm, y_train_lstm, X_valid_lstm, y_valid_lstm = split_lstm_train_valid(
        X_train_lstm_all,
        y_train_lstm_all,
        valid_ratio=LSTM_VALID_RATIO
    )

    print("LSTM train shape:", X_train_lstm.shape)
    print("LSTM valid shape:", X_valid_lstm.shape)
    print("LSTM test shape:", X_test_lstm.shape)

    train_dataset = (
        tf.data.Dataset
        .from_tensor_slices((X_train_lstm, y_train_lstm))
        .shuffle(20000)
        .batch(256)
        .prefetch(tf.data.AUTOTUNE)
    )

    valid_dataset = (
        tf.data.Dataset
        .from_tensor_slices((X_valid_lstm, y_valid_lstm))
        .batch(256)
        .prefetch(tf.data.AUTOTUNE)
    )

    lstm_model = build_lstm_model(
        input_shape=(X_train_lstm.shape[1], X_train_lstm.shape[2])
    )

    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True
    )

    reduce_lr = ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=3,
        min_lr=1e-5
    )

    lstm_model.fit(
        train_dataset,
        validation_data=valid_dataset,
        epochs=40,
        callbacks=[early_stop, reduce_lr],
        verbose=1
    )

    lstm_pred = (
        lstm_model
        .predict(X_test_lstm, batch_size=512, verbose=1)
        .flatten()
        .astype(np.float32)
    )

    # ========================================================
    # 12. 예측 결과 정렬
    # ========================================================

    tab_result = test_df[["timestamp", "zone", "target"]].copy()
    tab_result = tab_result.rename(columns={"target": "actual"})

    tab_result["xgb_pred"] = xgb_pred
    tab_result["rf_pred"] = rf_pred

    lstm_result = lstm_meta.copy()
    lstm_result["lstm_pred"] = lstm_pred

    result = pd.merge(
        lstm_result,
        tab_result,
        on=["timestamp", "zone", "actual"],
        how="inner"
    )

    # ========================================================
    # 13. 가중치 앙상블
    # ========================================================

    result["lstm_pred"] = result["lstm_pred"].clip(lower=0)
    result["xgb_pred"] = result["xgb_pred"].clip(lower=0)
    result["rf_pred"] = result["rf_pred"].clip(lower=0)

    result["ensemble_pred"] = (
        LSTM_WEIGHT * result["lstm_pred"]
        + XGB_WEIGHT * result["xgb_pred"]
        + RF_WEIGHT * result["rf_pred"]
    )

    result["ensemble_pred"] = result["ensemble_pred"].clip(lower=0)

    # ========================================================
    # 14. 평가
    # ========================================================

    print("\n========== Evaluation ==========")

    metrics = {
        "LSTM": evaluate_result(result, "lstm_pred"),
        "XGBoost": evaluate_result(result, "xgb_pred"),
        "RandomForest": evaluate_result(result, "rf_pred"),
        "Weighted Ensemble": evaluate_result(result, "ensemble_pred")
    }

    metrics_df = pd.DataFrame(metrics).T
    print(metrics_df)

    # ========================================================
    # 15. 구역별 평가
    # ========================================================

    zone_metrics = []

    for zone, g in result.groupby("zone"):
        m = evaluate_result(g, "ensemble_pred")
        m["zone"] = zone
        zone_metrics.append(m)

    zone_metrics_df = pd.DataFrame(zone_metrics)
    zone_metrics_df = zone_metrics_df[
        ["zone", "MAE", "MAPE(%)", "RMSE", "R2"]
    ]

    print("\n========== Zone Evaluation ==========")
    print(zone_metrics_df)

    # ========================================================
    # 16. 저장
    # ========================================================

    result_path = os.path.join(
        OUTPUT_DIR,
        "ensemble_prediction_result_2025-09-14_fast_gpu.csv"
    )

    metrics_path = os.path.join(
        OUTPUT_DIR,
        "ensemble_metrics_2025-09-14_fast_gpu.csv"
    )

    zone_metrics_path = os.path.join(
        OUTPUT_DIR,
        "ensemble_zone_metrics_2025-09-14_fast_gpu.csv"
    )

    result.to_csv(result_path, index=False, encoding="utf-8-sig")
    metrics_df.to_csv(metrics_path, encoding="utf-8-sig")
    zone_metrics_df.to_csv(zone_metrics_path, index=False, encoding="utf-8-sig")

    print("\nSaved:")
    print(result_path)
    print(metrics_path)
    print(zone_metrics_path)


if __name__ == "__main__":
    main()

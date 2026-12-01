"""
백테스팅 실행 스크립트
====================

이 파일은 주식 투자 전략의 성과를 검증하기 위한 백테스팅을 수행합니다.
과거 데이터를 사용하여 투자 전략의 수익률과 위험을 분석합니다.

주요 기능:
- 과거 데이터 기반 전략 검증
- 수익률 및 위험 지표 계산
- 거래 비용 및 세금 고려
- 시각화된 결과 보고서 생성
"""

import pandas as pd
import numpy as np
import json
import os
import sys
import argparse
from tqdm import tqdm
import joblib
from datetime import datetime, timedelta
import io
import traceback
import threading
import time
import locale
import platform

# Windows 환경에서 로케일 설정 (FinanceDataReader 내부 오류 방지)
if platform.system() == 'Windows':
    try:
        os.environ['LC_ALL'] = 'en_US.UTF-8'
        os.environ['LANG'] = 'en_US.UTF-8'
        locale.setlocale(locale.LC_ALL, 'en_US.UTF-8')
    except:
        # 로케일 설정 실패 시 기본값 유지
        pass

# 증권거래세율 (0.15%)
SECURITIES_TRANSACTION_TAX_RATE = 0.15


def _build_close_asof_lookup(data):
    """종목코드별 종가 시계열(날짜 오름차순) 사전. 보유평가/매도용 asof 조회에 사용."""
    lookup = {}
    if data is None or data.empty or '종가' not in data.columns:
        return lookup
    if not isinstance(data.index, pd.MultiIndex) or '종목코드' not in (data.index.names or []):
        return lookup
    closes = pd.to_numeric(data['종가'], errors='coerce')
    for ticker, s in closes.groupby(level='종목코드'):
        try:
            s = s.droplevel('종목코드') if isinstance(s.index, pd.MultiIndex) else s
        except Exception:
            pass
        s = s.dropna().sort_index()
        if not s.empty:
            lookup[str(ticker)] = s
    return lookup


def _lookup_close_asof(close_lookup, date, ticker, fallback_price=None):
    """해당일 종가. 없으면 그 이전 마지막 유효 종가. 그래도 없으면 fallback."""
    s = close_lookup.get(str(ticker))
    if s is None or s.empty:
        return fallback_price
    try:
        prev = s.loc[:date]
        if len(prev) > 0:
            val = prev.iloc[-1]
            if pd.notna(val):
                return float(val)
    except Exception:
        pass
    return fallback_price


def _parse_marcap_eok(value):
    """억 단위 입력. 빈값·0 이하는 None(하한/상한 없음)."""
    if value is None or value == '':
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number <= 0:
        return None
    return number

# stdout/stderr를 UTF-8로 설정
sys.stdout = io.TextIOWrapper(sys.stdout.detach(), encoding='utf-8')
sys.stderr = io.TextIOWrapper(sys.stderr.detach(), encoding='utf-8')


# pandas 호환성 패치: cuDF가 pandas.api.types.is_interval을 사용하는데 최신 pandas에서는 제거됨
def apply_pandas_compatibility_patch():
    """pandas 최신 버전과 cuDF 호환성을 위한 패치 적용"""
    try:
        import pandas.api.types as pd_types
        # is_interval이 없으면 추가 (cuDF 호환성)
        if not hasattr(pd_types, 'is_interval'):
            # pandas 2.0+에서는 IntervalDtype을 사용하여 체크
            def is_interval(arr):
                """Interval 타입 체크 함수"""
                try:
                    from pandas import IntervalDtype
                    return hasattr(arr, 'dtype') and isinstance(arr.dtype, IntervalDtype)
                except:
                    return False
            pd_types.is_interval = is_interval
    except Exception as e:
        # 패치 적용 실패해도 계속 진행 (cuDF가 직접 처리할 수 있음)
        pass

# scikit-learn 호환성 패치: cuML이 BaseEstimator._get_default_requests를 사용하는데 최신 scikit-learn에서는 제거됨
def apply_sklearn_compatibility_patch():
    """scikit-learn 최신 버전과 cuML 호환성을 위한 패치 적용"""
    try:
        from sklearn.base import BaseEstimator
        # _get_default_requests가 없으면 추가 (cuML 호환성)
        if not hasattr(BaseEstimator, '_get_default_requests'):
            # scikit-learn 1.3+에서는 _get_metadata_request를 사용하거나, 없으면 빈 함수로 대체
            if hasattr(BaseEstimator, '_get_metadata_request'):
                # _get_metadata_request를 _get_default_requests로 별칭 생성
                original_get_metadata_request = BaseEstimator._get_metadata_request
                def _get_default_requests(self, *args, **kwargs):
                    return original_get_metadata_request(self, *args, **kwargs)
                BaseEstimator._get_default_requests = _get_default_requests
            else:
                # 둘 다 없으면 빈 함수로 대체
                def _get_default_requests(self, *args, **kwargs):
                    return {}
                BaseEstimator._get_default_requests = _get_default_requests
    except Exception as e:
        # 패치 적용 실패해도 계속 진행
        pass

# 호환성 패치 적용 (cudf/cuml import 전에 실행)
apply_pandas_compatibility_patch()
apply_sklearn_compatibility_patch()

# 프로젝트 루트 경로를 sys.path에 추가
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import data_fetcher  # KRX 세션 패치 적용
import FinanceDataReader as fdr

# 내부 모듈 임포트
import ensemble
import data_processor
import ml_model
from data_fetcher import get_actual_trading_date
from logger import (log_info, log_error, log_critical, log_warning, shutdown_logger,
                   start_analysis_report, log_data_collection_status, log_processing_status, 
                   log_final_results, log_performance_info, log_saved_files, complete_analysis_report,
                   log_progress)
from path_manager import path_manager

# --- 설정 변수 (통일된 경로 사용) ---
# 기본값 설정 (파라미터로 제공되지 않을 경우 사용)
DEFAULT_TEST_START_DATE = (datetime.now() - timedelta(days=365)).strftime('%Y-%m-%d')
DEFAULT_TEST_END_DATE = get_actual_trading_date(datetime.now()).strftime('%Y-%m-%d')
WEIGHTS_FILE = str(path_manager.get_weights_path())
# cuML 모델 경로 (우선 사용)
CUML_MODEL_FILE = str(path_manager.data_dir / 'cuml_ensemble_model.joblib')
# 기존 모델 경로 (fallback)
MODEL_FILE = str(path_manager.get_model_path())
JSON_REPORT_FILE = str(path_manager.data_dir / 'backtest_report.json')
TOP_N_STOCKS = 5

# --- 백테스팅 캐시 관련 함수 ---

def get_cache_path():
    """백테스팅 캐시 파일 경로 반환 (단일 파일)"""
    cache_dir = path_manager.data_dir / 'backtest_cache'
    cache_dir.mkdir(exist_ok=True)
    cache_file = cache_dir / 'backtest_cache.feather'
    meta_file = cache_dir / 'backtest_cache_meta.json'
    return cache_file, meta_file

def load_backtest_cache():
    """백테스팅 캐시 로드 (단일 파일)"""
    try:
        cache_file, meta_file = get_cache_path()
        if cache_file.exists() and meta_file.exists():
            # 메타데이터 로드
            with open(meta_file, 'r', encoding='utf-8') as f:
                meta = json.load(f)
            # 데이터 로드
            data = pd.read_feather(cache_file)
            # final_score는 가중치에 따라 달라지므로 캐시에서 제거
            if 'final_score' in data.columns:
                data = data.drop(columns=['final_score'])
                log_info("  - 캐시 파일에서 final_score 제거 (가중치에 따라 재계산 필요)")
            # 인덱스 복원 (date, 종목코드) - 하지만 date 컬럼은 유지
            if 'date' in data.columns and '종목코드' in data.columns:
                # date 컬럼을 datetime으로 변환
                data['date'] = pd.to_datetime(data['date'])
                # 인덱스 설정하되 date 컬럼은 유지
                data = data.set_index(['date', '종목코드'])
                # date 컬럼을 인덱스에서 가져와서 컬럼으로 추가 (컬럼 접근을 위해)
                data['date'] = data.index.get_level_values('date')
            log_info(f"📦 백테스팅 캐시 파일 로드 완료", context={
                "cache_file": str(cache_file),
                "start_date": meta.get('start_date'),
                "end_date": meta.get('end_date'),
                "created_at": meta.get('created_at'),
                "data_rows": len(data)
            })
            return data, meta
        return None, None
    except Exception as e:
        log_warning(f"⚠️ 백테스팅 캐시 로드 실패: {e}")
        return None, None

def save_backtest_cache(data, start_date, end_date):
    """백테스팅 캐시 저장 (팩터 점수 계산 완료된 데이터, 단일 파일)"""
    try:
        cache_file, meta_file = get_cache_path()
        # 데이터 저장 (인덱스 포함)
        data_reset = data.reset_index()
        data_reset.to_feather(cache_file)
        # 메타데이터 저장 (날짜 안전하게 처리)
        start_date_str = None
        end_date_str = None
        if start_date:
            try:
                start_date_obj = pd.to_datetime(start_date)
                if pd.notna(start_date_obj):
                    start_date_str = start_date_obj.strftime('%Y-%m-%d')
            except (ValueError, AttributeError):
                pass
        if end_date:
            try:
                end_date_obj = pd.to_datetime(end_date)
                if pd.notna(end_date_obj):
                    end_date_str = end_date_obj.strftime('%Y-%m-%d')
            except (ValueError, AttributeError):
                pass
        
        meta = {
            'start_date': start_date_str,
            'end_date': end_date_str,
            'created_at': datetime.now().isoformat(),
            'data_rows': len(data),
            'data_columns': list(data.columns),
        }
        with open(meta_file, 'w', encoding='utf-8') as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        log_info(f"💾 백테스팅 캐시 파일 저장 완료", context={
            "cache_file": str(cache_file),
            "start_date": meta['start_date'],
            "end_date": meta['end_date'],
            "data_rows": len(data)
        })
        return True
    except Exception as e:
        log_error(f"백테스팅 캐시 저장 실패: {e}")
        return False

def delete_backtest_cache():
    """백테스팅 캐시 파일 삭제 (단일 파일)"""
    try:
        cache_file, meta_file = get_cache_path()
        deleted = False
        if cache_file.exists():
            cache_file.unlink()
            deleted = True
            log_info(f"🗑️ 백테스팅 캐시 파일 삭제: {cache_file}")
        if meta_file.exists():
            meta_file.unlink()
            deleted = True
            log_info(f"🗑️ 백테스팅 캐시 메타데이터 삭제: {meta_file}")
        return deleted
    except Exception as e:
        log_error(f"백테스팅 캐시 삭제 실패: {e}")
        return False

def get_backtest_cache_info():
    """백테스팅 캐시 파일 정보 반환 (단일 파일)"""
    try:
        cache_file, meta_file = get_cache_path()
        if cache_file.exists() and meta_file.exists():
            with open(meta_file, 'r', encoding='utf-8') as f:
                meta = json.load(f)
            return {
                'start_date': meta.get('start_date'),
                'end_date': meta.get('end_date'),
                'created_at': meta.get('created_at'),
                'data_rows': meta.get('data_rows', 0),
                'cache_file': str(cache_file),
                'meta_file': str(meta_file)
            }
        return None
    except Exception as e:
        log_error(f"백테스팅 캐시 정보 조회 실패: {e}")
        return None

def _load_ml_models(force_all=False, weights=None):
    """모델들을 한 번만 로드하여 반환 (성능 최적화)"""
    loaded_models = {
        'ml': None,
        'lgbm': None,
        'catboost': None
    }
    
    # 가중치 확인
    rf_weight = 0.0
    lgbm_weight = 0.0
    catboost_weight = 0.0
    
    if isinstance(weights, dict):
        rf_weight = float(weights.get('ml_pred_proba', 0.0))
        lgbm_weight = float(weights.get('lgbm_pred_proba', weights.get('lgb_pred_proba', 0.0)))
        catboost_weight = float(weights.get('catboost_pred_proba', 0.0))
    
    # ML 모델 로드 (필요한 경우)
    if force_all or rf_weight > 0:
        try:
            from path_manager import path_manager
            import ml_model
            ml_model.apply_pandas_compatibility_patch()
            ml_model.apply_sklearn_compatibility_patch()
            
            CUML_MODEL_PATH = str(path_manager.data_dir / 'cuml_ensemble_model.joblib')
            LEGACY_MODEL_PATH = str(path_manager.get_model_path())
            
            model_path = None
            is_cuml_model = False
            
            if os.path.exists(CUML_MODEL_PATH):
                model_path = CUML_MODEL_PATH
                is_cuml_model = True
            elif os.path.exists(LEGACY_MODEL_PATH):
                model_path = LEGACY_MODEL_PATH
                is_cuml_model = False
            else:
                log_warning("ML 모델 파일을 찾을 수 없습니다.")
                model_path = None
            
            if model_path:
                model_data = joblib.load(model_path)
                
                if is_cuml_model and 'model_type' in model_data and model_data['model_type'] == 'mini_batch_ensemble':
                    from ml_model_wrapper import EnsembleModelWrapper
                    models = model_data['models']
                    scaler = model_data['scaler']
                    features = model_data['features']
                    imputation_values = model_data['imputation_values']
                    model = EnsembleModelWrapper(models, scaler)
                elif is_cuml_model and 'model_type' in model_data and model_data['model_type'] == 'single_model':
                    model = model_data['model']
                    features = model_data['features']
                    scaler = model_data['scaler']
                    imputation_values = model_data['imputation_values']
                else:
                    model = model_data['model']
                    features = model_data['features']
                    scaler = model_data['scaler']
                    imputation_values = model_data['imputation_values']
                    if 'cuml' in str(type(model)).lower():
                        is_cuml_model = True
                
                loaded_models['ml'] = {
                    'model': model,
                    'features': features,
                    'scaler': scaler,
                    'imputation_values': imputation_values,
                    'is_cuml_model': is_cuml_model
                }
                log_info("✅ ML 모델 로드 완료")
        except Exception as e:
            log_warning(f"⚠️ ML 모델 로드 실패: {e}")
    
    # LGBM 모델 로드 (필요한 경우)
    if force_all or lgbm_weight > 0:
        try:
            from path_manager import path_manager
            import lightgbm as lgb
            
            model_dir = path_manager.data_dir
            lgbm_model_path = model_dir / 'lgbm_model.txt'
            lgbm_meta_path = model_dir / 'lgbm_model_metadata.joblib'
            
            if lgbm_model_path.exists() and lgbm_meta_path.exists():
                metadata = joblib.load(lgbm_meta_path)
                features = metadata['features']
                scaler = metadata.get('scaler')
                model = lgb.Booster(model_file=str(lgbm_model_path))
                
                loaded_models['lgbm'] = {
                    'model': model,
                    'features': features,
                    'scaler': scaler
                }
                log_info("✅ LGBM 모델 로드 완료")
        except Exception as e:
            log_warning(f"⚠️ LGBM 모델 로드 실패: {e}")
    
    # CatBoost 모델 로드 (필요한 경우)
    if force_all or catboost_weight > 0:
        try:
            from path_manager import path_manager
            from catboost import CatBoostClassifier
            
            model_dir = path_manager.data_dir
            catboost_model_path = model_dir / 'catboost_model.cbm'
            catboost_meta_path = model_dir / 'catboost_model_metadata.joblib'
            
            if catboost_model_path.exists() and catboost_meta_path.exists():
                metadata = joblib.load(catboost_meta_path)
                features = metadata['features']
                scaler = metadata.get('scaler')
                model = CatBoostClassifier()
                model.load_model(str(catboost_model_path))
                
                loaded_models['catboost'] = {
                    'model': model,
                    'features': features,
                    'scaler': scaler
                }
                log_info("✅ CatBoost 모델 로드 완료")
        except Exception as e:
            log_warning(f"⚠️ CatBoost 모델 로드 실패: {e}")
    
    return loaded_models

def _predict_with_loaded_ml_model(df, model_info):
    """로드된 ML 모델을 사용하여 예측"""
    if model_info is None:
        return pd.DataFrame(columns=['종목코드', 'ml_pred_proba'])
    
    model = model_info['model']
    features = model_info['features']
    scaler = model_info['scaler']
    imputation_values = model_info.get('imputation_values')
    is_cuml_model = model_info.get('is_cuml_model', False)
    
    result_df = df[['종목코드']].copy()
    
    available_features = [f for f in features if f in df.columns]
    if not available_features:
        result_df['ml_pred_proba'] = np.nan
        return result_df
    
    X_pred = df[available_features].copy()
    
    if imputation_values:
        available_imputation = {k: v for k, v in imputation_values.items() if k in available_features}
        X_pred.fillna(available_imputation, inplace=True)
    else:
        X_pred.fillna(0, inplace=True)
    
    # 스케일링
    use_scaler = scaler is not None
    if use_scaler:
        try:
            if is_cuml_model:
                # 호환성 패치가 이미 적용되어 있음
                import cudf
                X_pred_ordered = X_pred[available_features]
                X_pred_cudf = cudf.from_pandas(X_pred_ordered)
                X_pred_scaled = scaler.transform(X_pred_cudf)
            else:
                X_pred_scaled = scaler.transform(X_pred)
        except Exception:
            X_pred_scaled = X_pred.values if not is_cuml_model else cudf.from_pandas(X_pred[available_features])
    else:
        if is_cuml_model:
            # 호환성 패치가 이미 적용되어 있음
            import cudf
            X_pred_scaled = cudf.from_pandas(X_pred[available_features])
        else:
            X_pred_scaled = X_pred.values
    
    # 예측
    try:
        pred_proba = model.predict_proba(X_pred_scaled)
        
        if isinstance(pred_proba, np.ndarray):
            y_pred_proba = pred_proba[:, 1] if pred_proba.ndim == 2 else pred_proba
        elif hasattr(pred_proba, 'iloc'):
            if hasattr(pred_proba.iloc[:, 1], 'to_pandas'):
                y_pred_proba = pred_proba.iloc[:, 1].to_pandas().values
            else:
                y_pred_proba = pred_proba.iloc[:, 1].values
        else:
            y_pred_proba = pred_proba[:, 1] if hasattr(pred_proba, '__getitem__') else pred_proba
        
        result_df['ml_pred_proba'] = y_pred_proba
    except Exception as e:
        log_warning(f"⚠️ ML 예측 실패: {e}")
        result_df['ml_pred_proba'] = np.nan
    
    return result_df

def _predict_with_loaded_lgbm_model(df, model_info):
    """로드된 LGBM 모델을 사용하여 예측"""
    if model_info is None:
        return pd.DataFrame(columns=['종목코드', 'lgbm_pred_proba'])
    
    model = model_info['model']
    features = model_info['features']
    scaler = model_info.get('scaler')
    
    result_df = df[['종목코드']].copy()
    
    available_features = [f for f in features if f in df.columns]
    if not available_features:
        result_df['lgbm_pred_proba'] = np.nan
        return result_df
    
    X_pred = df[available_features].copy()
    numeric_cols = X_pred.select_dtypes(include=[np.number]).columns
    X_pred[numeric_cols] = X_pred[numeric_cols].replace([np.inf, -np.inf], np.nan)
    
    # [개선] 스케일링/NaN→0 제거 (ml_model.py와 동일 정책)
    if scaler is not None:
        log_warning("⚠️ [LGBM] 구버전 모델(scaler 포함) — 재학습 필요. 스케일링 건너뜀.")
    X_pred_scaled = X_pred[available_features]
    
    try:
        y_pred = model.predict(X_pred_scaled)
        result_df['lgbm_pred_proba'] = y_pred
    except Exception as e:
        log_warning(f"⚠️ LGBM 예측 실패: {e}")
        result_df['lgbm_pred_proba'] = np.nan
    
    return result_df

def _predict_with_loaded_catboost_model(df, model_info):
    """로드된 CatBoost 모델을 사용하여 예측"""
    if model_info is None:
        return pd.DataFrame(columns=['종목코드', 'catboost_pred_proba'])
    
    model = model_info['model']
    features = model_info['features']
    scaler = model_info.get('scaler')
    
    result_df = df[['종목코드']].copy()
    
    available_features = [f for f in features if f in df.columns]
    if not available_features:
        result_df['catboost_pred_proba'] = np.nan
        return result_df
    
    X_pred = df[available_features].copy()
    numeric_cols = X_pred.select_dtypes(include=[np.number]).columns
    X_pred[numeric_cols] = X_pred[numeric_cols].replace([np.inf, -np.inf], np.nan)
    
    # [개선] 스케일링/NaN→0 제거 (ml_model.py와 동일 정책)
    if scaler is not None:
        log_warning("⚠️ [CatBoost] 구버전 모델(scaler 포함) — 재학습 필요. 스케일링 건너뜀.")
    X_pred_scaled = X_pred[available_features]
    
    try:
        y_pred_proba = model.predict_proba(X_pred_scaled)[:, 1]
        result_df['catboost_pred_proba'] = y_pred_proba
    except Exception as e:
        log_warning(f"⚠️ CatBoost 예측 실패: {e}")
        result_df['catboost_pred_proba'] = np.nan
    
    return result_df

def _should_skip_buy_candidate(row, exclude_bb_gt_1_2=True, exclude_rf_lgbm_gap_gt_0_22=True,
                               rf_lgbm_gap_threshold=0.22, exclude_rvol_le=None, exclude_atr_ge=None):
    """매수 후보 스킵 여부. True면 다음 순위로 리필."""
    if exclude_bb_gt_1_2 and 'BB_Position' in row.index:
        _bb = row['BB_Position']
        if pd.notna(_bb) and float(_bb) > 1.2:
            return True
    if exclude_rf_lgbm_gap_gt_0_22 and 'ml_pred_proba' in row.index and 'lgbm_pred_proba' in row.index:
        _ml = row['ml_pred_proba']
        _lg = row['lgbm_pred_proba']
        if pd.notna(_ml) and pd.notna(_lg) and (float(_ml) - float(_lg)) > float(rf_lgbm_gap_threshold):
            return True
    if exclude_rvol_le is not None and 'RVOL' in row.index:
        _rv = row['RVOL']
        if pd.notna(_rv) and float(_rv) <= float(exclude_rvol_le):
            return True
    if exclude_atr_ge is not None and 'ATRr_20' in row.index:
        _atr = row['ATRr_20']
        if pd.notna(_atr) and float(_atr) >= float(exclude_atr_ge):
            return True
    return False


def run_detailed_backtest(data, weights, initial_capital, top_n, max_hold_period, take_profit_pct, stop_loss_pct, transaction_fee_rate, rank_from=1, rank_to=15, marcap_min_eok=1000, marcap_max_eok=None, save_cache=False, cache_start_date=None, cache_end_date=None, exclude_bb_gt_1_2=True, exclude_rf_lgbm_gap_gt_0_22=True, rf_lgbm_gap_threshold=0.22, exclude_rvol_le=None, exclude_atr_ge=None, exclude_kospi_disp_lt_100=False, data_already_scored=False, return_scored_panel=False):
    """상세 백테스팅 실행 - 강화된 에러 처리
    
    Args:
        save_cache: 캐시 저장 여부
        cache_start_date: 캐시 저장 시 시작일
        cache_end_date: 캐시 저장 시 종료일
        exclude_bb_gt_1_2: True면 BB_Position > 1.2 종목은 매수 후보에서 제외(다음 순위 리필)
        exclude_rf_lgbm_gap_gt_0_22: True면 (RF−LGBM) > threshold 이면 매수 제외(다음 순위 리필)
        rf_lgbm_gap_threshold: RF−LGBM 갭 제외 임계값 (기본 0.22)
        exclude_rvol_le: RVOL이 이 값 이하면 매수 제외 (None=미사용)
        exclude_atr_ge: ATRr_20이 이 값 이상이면 매수 제외 (None=미사용)
        exclude_kospi_disp_lt_100: True면 KOSPI_disparity_20 < 100 AND KOSPI_MA20_Slope < 0.15인 날 신규매수 스킵 (기본 False)
        data_already_scored: True면 점수/예측 재계산 생략 (A/B 실험용)
        return_scored_panel: True면 결과 dict에 scored_panel 포함
    """
    try:
        log_info("백테스팅 시작", context={
            "initial_capital": initial_capital,
            "top_n": top_n,
            "max_hold_period": max_hold_period,
            "rank_from": rank_from,
            "rank_to": rank_to,
            "exclude_bb_gt_1_2": bool(exclude_bb_gt_1_2),
            "exclude_rf_lgbm_gap_gt_0_22": bool(exclude_rf_lgbm_gap_gt_0_22),
            "rf_lgbm_gap_threshold": float(rf_lgbm_gap_threshold) if exclude_rf_lgbm_gap_gt_0_22 else None,
            "exclude_rvol_le": exclude_rvol_le,
            "exclude_atr_ge": exclude_atr_ge,
            "exclude_kospi_disp_lt_100": bool(exclude_kospi_disp_lt_100),
            "data_already_scored": bool(data_already_scored),
            "data_rows": len(data)
        })

        rank_from = max(int(rank_from), 1)
        rank_to = max(int(rank_to), rank_from)
        marcap_min_eok = _parse_marcap_eok(marcap_min_eok)
        marcap_max_eok = _parse_marcap_eok(marcap_max_eok)
        marcap_min_won = 0.0 if marcap_min_eok is None else marcap_min_eok * 100_000_000
        marcap_max_won = None if marcap_max_eok is None else marcap_max_eok * 100_000_000

        daily_rankings = {}

        if data_already_scored:
            if 'final_score' not in data.columns:
                raise ValueError("data_already_scored=True 인데 final_score 컬럼이 없습니다")
            if isinstance(data.index, pd.MultiIndex) and 'date' in data.index.names and 'date' in data.columns:
                data = data.drop(columns=['date'])
            log_info("점수 재계산 생략 (data_already_scored=True)")
        else:
            # Exclude_Rank 보정 (캐시에 전부 False로 저장된 경우 대비)
            try:
                from data_processor import recompute_exclude_rank_panel
                idx_names = list(data.index.names) if isinstance(data.index, pd.MultiIndex) else None
                tmp = data.reset_index()
                before_ex = int(tmp['Exclude_Rank'].fillna(False).sum()) if 'Exclude_Rank' in tmp.columns else 0
                tmp = recompute_exclude_rank_panel(
                    tmp, apply_daily_exclusion=True, min_market_cap_won=marcap_min_won
                )
                after_ex = int(tmp['Exclude_Rank'].fillna(False).sum()) if 'Exclude_Rank' in tmp.columns else 0
                if idx_names and all(n is not None for n in idx_names):
                    data = tmp.set_index([n for n in idx_names if n in tmp.columns])
                else:
                    data = tmp
                if after_ex != before_ex:
                    log_info(f"Exclude_Rank 재계산 적용: {before_ex:,} → {after_ex:,}")
            except Exception as e:
                log_warning(f"Exclude_Rank 재계산 건너뜀: {e}")
            
            # 캐시 저장 시에는 가중치와 상관없이 모든 모델의 상승확률을 계산
            force_all_predictions = save_cache
            
            # 모델들을 한 번만 로드 (성능 최적화)
            log_info("📦 모델 로딩 중...")
            loaded_models = _load_ml_models(force_all=force_all_predictions, weights=weights)
            log_info("✅ 모델 로딩 완료")
            
            final_df_list = []
            # reset_index() 전에 인덱스의 date가 컬럼에도 있으면 컬럼의 date 제거 (중복 방지)
            if isinstance(data.index, pd.MultiIndex) and 'date' in data.index.names:
                if 'date' in data.columns:
                    # 인덱스의 date를 사용하므로 컬럼의 date 제거
                    data = data.drop(columns=['date'])
            data_reset = data.reset_index()
            
            # 일별 최종 점수 계산 (에러 처리 강화)
            total_dates = len(data_reset.groupby('date'))
            for i, (date, daily_data) in enumerate(tqdm(data_reset.groupby('date'), desc="일별 최종 점수 계산", total=total_dates)):
                # 진행률 로그 메시지 처리
                if i % 10 == 0 or i == total_dates - 1:  # 10개마다 또는 마지막에 로그
                    log_progress("일별 최종 점수 계산", i + 1, total_dates)
                try:
                    daily_data_copy = daily_data.copy()

                    # 가중치 기반 스킵: RF(ML) 가중치가 0이면 예측을 수행하지 않음 (호환성: 컬럼은 NaN으로 유지)
                    # 단, 캐시 저장 시에는 강제로 모든 예측 수행
                    rf_weight = 0.0
                    try:
                        if isinstance(weights, dict):
                            if 'ml_pred_proba' in weights:
                                rf_weight = float(weights.get('ml_pred_proba', 0.0))
                    except Exception:
                        rf_weight = 0.0

                    # RF(ML) 예측 추가 (ml_pred_proba 컬럼이 없는 경우)
                    if 'ml_pred_proba' not in daily_data_copy.columns:
                        if force_all_predictions or rf_weight > 0:
                            try:
                                ml_predicted_df = _predict_with_loaded_ml_model(daily_data_copy, loaded_models['ml'])
                                if not ml_predicted_df.empty and 'ml_pred_proba' in ml_predicted_df.columns:
                                    # ML 예측 결과 병합
                                    daily_data_copy = pd.merge(
                                        daily_data_copy,
                                        ml_predicted_df[['종목코드', 'ml_pred_proba']],
                                        on='종목코드',
                                        how='left'
                                    )
                            except Exception as e:
                                # ML 예측 실패 시 경고만 출력하고 계속 진행
                                log_warning(f"   ⚠️ [RF/ML] 예측 실패 (날짜: {date}): {e}")
                                daily_data_copy['ml_pred_proba'] = np.nan
                        else:
                            # 스킵 시에도 컬럼은 유지
                            daily_data_copy['ml_pred_proba'] = np.nan

                    # 가중치 기반 스킵: LGBM 가중치가 0이면 예측을 수행하지 않음 (호환성: 컬럼은 NaN으로 유지)
                    # 단, 캐시 저장 시에는 강제로 모든 예측 수행
                    lgbm_weight = 0.0
                    try:
                        if isinstance(weights, dict):
                            if 'lgbm_pred_proba' in weights:
                                lgbm_weight = float(weights.get('lgbm_pred_proba', 0.0))
                            elif 'lgb_pred_proba' in weights:
                                lgbm_weight = float(weights.get('lgb_pred_proba', 0.0))
                    except Exception:
                        lgbm_weight = 0.0

                    # LGBM 예측 추가 (lgbm_pred_proba 컬럼이 없는 경우)
                    if 'lgbm_pred_proba' not in daily_data_copy.columns:
                        if force_all_predictions or lgbm_weight > 0:
                            try:
                                lgbm_predicted_df = _predict_with_loaded_lgbm_model(daily_data_copy, loaded_models['lgbm'])
                                if not lgbm_predicted_df.empty and 'lgbm_pred_proba' in lgbm_predicted_df.columns:
                                    # LGBM 예측 결과 병합
                                    daily_data_copy = pd.merge(
                                        daily_data_copy,
                                        lgbm_predicted_df[['종목코드', 'lgbm_pred_proba']],
                                        on='종목코드',
                                        how='left'
                                    )
                            except Exception as e:
                                # LGBM 예측 실패 시 경고만 출력하고 계속 진행
                                log_warning(f"   ⚠️ [LGBM] 예측 실패 (날짜: {date}): {e}")
                                daily_data_copy['lgbm_pred_proba'] = np.nan
                        else:
                            # 스킵 시에도 컬럼은 유지
                            daily_data_copy['lgbm_pred_proba'] = np.nan
                
                    # 가중치 기반 스킵: CatBoost 가중치가 0이면 예측을 수행하지 않음 (호환성: 컬럼은 NaN으로 유지)
                    # 단, 캐시 저장 시에는 강제로 모든 예측 수행
                    catboost_weight = 0.0
                    try:
                        if isinstance(weights, dict):
                            if 'catboost_pred_proba' in weights:
                                catboost_weight = float(weights.get('catboost_pred_proba', 0.0))
                    except Exception:
                        catboost_weight = 0.0

                    # CatBoost 예측 추가 (catboost_pred_proba 컬럼이 없는 경우)
                    if 'catboost_pred_proba' not in daily_data_copy.columns:
                        if force_all_predictions or catboost_weight > 0:
                            try:
                                catboost_predicted_df = _predict_with_loaded_catboost_model(daily_data_copy, loaded_models['catboost'])
                                if not catboost_predicted_df.empty and 'catboost_pred_proba' in catboost_predicted_df.columns:
                                    # CatBoost 예측 결과 병합
                                    daily_data_copy = pd.merge(
                                        daily_data_copy,
                                        catboost_predicted_df[['종목코드', 'catboost_pred_proba']],
                                        on='종목코드',
                                        how='left'
                                    )
                            except Exception as e:
                                # CatBoost 예측 실패 시 경고만 출력하고 계속 진행
                                log_warning(f"   ⚠️ [CatBoost] 예측 실패 (날짜: {date}): {e}")
                                daily_data_copy['catboost_pred_proba'] = np.nan
                        else:
                            # 스킵 시에도 컬럼은 유지
                            daily_data_copy['catboost_pred_proba'] = np.nan
                
                    temp_df = ensemble.calculate_final_score(daily_data_copy)
                    temp_df['date'] = date
                    final_df_list.append(temp_df)
                except Exception as e:
                    log_error(f"일별 점수 계산 중 에러 발생", exception=e, context={
                        "date": str(date),
                        "daily_data_rows": len(daily_data)
                    })
                    # 에러가 발생한 날짜는 건너뛰고 계속 진행
                    continue
        
            if not final_df_list:
                raise ValueError("계산된 점수 데이터가 없습니다")
            
            final_scores_df = pd.concat(final_df_list).set_index(['date', '종목코드'])
        
            # 병합할 컬럼 목록 (final_score는 필수, 나머지는 final_scores_df에 있으면 포함)
            merge_cols = ['final_score']
            optional_cols = ['ml_pred_proba', 'lgbm_pred_proba', 'catboost_pred_proba']
            for col in optional_cols:
                if col in final_scores_df.columns:
                    merge_cols.append(col)
        
            # final_scores_df의 모든 관련 컬럼을 한 번에 병합
            # 이렇게 하면 RF와 LGBM 예측이 모두 포함됨
            data = data.merge(final_scores_df[merge_cols], left_index=True, right_index=True, how='left', suffixes=('', '_new'))
        
            # _new 접미사가 붙은 컬럼 처리 (final_scores_df의 값이 우선)
            for col in optional_cols:
                new_col = col + '_new'
                if new_col in data.columns:
                    # final_scores_df의 값이 있으면 사용, 없으면 기존 data의 값 유지
                    mask = data[new_col].notna()
                    if mask.any():
                        data.loc[mask, col] = data.loc[mask, new_col]
                    data.drop(columns=[new_col], inplace=True)
        
            # final_score가 없는 행(Exclude_Rank 등)도 종가·시세를 유지한다.
            # 매수/순위는 아래에서 scored=dropna(final_score)로만 선정하고,
            # 보유평가·손익절·캐시 저장은 가격 행이 살아 있어야 정합성이 맞다.
            # (과거: dropna(final_score) → 종가 삭제 → 매수가 폴백으로 가짜 0% 수익)

            # ============================================================
            # 당일 등락율(전일 종가 대비) 계산
            # - 요구사항: 당일 등락율 +29% 이상 종목은
            #   (1) 당일 신규 매수 금지
            #   (2) 보유 중이면 당일 매도 조건이 충족되어도 매도 제외
            #
            # - 계산: (당일 종가 / 전일 종가 - 1) * 100
            # - 전일 종가가 없으면 NaN (필터 미적용)
            # ============================================================
            if 'daily_return_pct' not in data.columns:
                try:
                    # 날짜 순 정렬이 중요
                    data = data.sort_index()
                    daily_return = None

                    # 전날종가가 있으면 그 값을 우선 사용
                    if '전날종가' in data.columns:
                        close = pd.to_numeric(data['종가'], errors='coerce')
                        prev = pd.to_numeric(data['전날종가'], errors='coerce')
                        daily_return = (close / prev - 1) * 100.0
                        daily_return = daily_return.where(prev > 0)

                    # 전날종가가 없거나 계산 실패 시 종가 pct_change로 대체
                    if daily_return is None:
                        closes = pd.to_numeric(data['종가'], errors='coerce')
                        daily_return = closes.groupby(level='종목코드').pct_change() * 100.0

                    data['daily_return_pct'] = daily_return
                except Exception as e:
                    # 계산 실패해도 백테스트는 계속 진행 (필터는 미적용)
                    log_warning("⚠️ 당일 등락율 계산 실패: 필터를 적용하지 않고 진행합니다.", exception=e)
                    data['daily_return_pct'] = np.nan
        
            log_info("최종 점수 계산 완료", context={
                "final_scores_count": len(final_scores_df),
                "merged_data_rows": len(data)
            })
        
            # 캐시 저장 (팩터 점수 계산 완료된 데이터, final_score는 제외)
            # final_score는 가중치에 따라 달라지므로 캐시에 저장하지 않음
            if save_cache and cache_start_date and cache_end_date:
                try:
                    # final_score 컬럼을 제거한 데이터로 캐시 저장
                    cache_data = data.drop(columns=['final_score'], errors='ignore')
                    save_backtest_cache(cache_data, cache_start_date, cache_end_date)
                    print(f"💾 백테스팅 캐시 파일 생성: {cache_start_date} ~ {cache_end_date} (final_score 제외)")
                except Exception as e:
                    log_warning(f"⚠️ 백테스팅 캐시 저장 실패: {e}")
        

        # 점수 재사용 경로에서도 등락율 컬럼 보장
        if 'daily_return_pct' not in data.columns:
            try:
                data = data.sort_index()
                daily_return = None
                if '전날종가' in data.columns:
                    close = pd.to_numeric(data['종가'], errors='coerce')
                    prev = pd.to_numeric(data['전날종가'], errors='coerce')
                    daily_return = (close / prev - 1) * 100.0
                    daily_return = daily_return.where(prev > 0)
                if daily_return is None:
                    closes = pd.to_numeric(data['종가'], errors='coerce')
                    daily_return = closes.groupby(level='종목코드').pct_change() * 100.0
                data['daily_return_pct'] = daily_return
            except Exception as e:
                log_warning("⚠️ 당일 등락율 계산 실패: 필터를 적용하지 않고 진행합니다.", exception=e)
                data['daily_return_pct'] = np.nan

    except Exception as e:
        log_critical("백테스팅 초기화 중 치명적 에러", exception=e)
        raise
    cash = initial_capital
    portfolio = {}
    portfolio_history = []
    daily_holdings = {}
    trade_log = []
    trade_seq = 0
    daily_dates = data.index.get_level_values('date').unique().sort_values()
    # 보유평가/매도: 점수 유무와 무관하게 종가 asof 조회
    close_asof_lookup = _build_close_asof_lookup(data)
    
    # 로그: 백테스팅 날짜 범위 확인
    print(f"🔍 백테스팅 날짜 범위: {daily_dates.min()} ~ {daily_dates.max()}")
    print(f"🔍 총 백테스팅 날짜 수: {len(daily_dates)}개")
    
    score_cols_to_log = ['final_score', 'ml_pred_proba', 'lgbm_pred_proba', 'catboost_pred_proba']

    take_profit_multiplier = 1 + (take_profit_pct / 100)
    stop_loss_multiplier = 1 - (stop_loss_pct / 100)

    total_dates = len(daily_dates)
    for i, date in enumerate(tqdm(daily_dates, desc="상세 백테스팅 중")):
        # 진행률 로그 메시지 처리
        if i % 50 == 0 or i == total_dates - 1:  # 50개마다 또는 마지막에 로그
            log_progress("상세 백테스팅", i + 1, total_dates)
        try:
            # 디버깅: 매일 시작 시 현금 및 포트폴리오 상태 로깅 (샘플링)
            if i % 100 == 0 or i == 0 or i == total_dates - 1:
                portfolio_value_before = sum(info['buy_price'] * info['shares'] for info in portfolio.values())
                date_str = date.strftime('%Y-%m-%d') if pd.notna(date) else str(date)
                log_info(f"백테스팅 진행 상황", context={
                    "date": date_str,
                    "cash": f"{cash:,.0f}원",
                    "portfolio_count": len(portfolio),
                    "portfolio_value_estimate": f"{portfolio_value_before:,.0f}원",
                    "total_asset_estimate": f"{cash + portfolio_value_before:,.0f}원"
                })
        except:
            pass  # 디버깅 로그 실패는 무시
        
        try:
            # 로그: 현재 처리 중인 날짜 (9월 17일 이후만)
            if pd.notna(date) and date >= pd.to_datetime('2025-09-17'):
                try:
                    print(f"🔍 백테스팅 처리 중: {date.strftime('%Y-%m-%d')}")
                except (AttributeError, ValueError):
                    print(f"🔍 백테스팅 처리 중: {date}")
            daily_trades = []
            
            # 포트폴리오 매도 처리
            for ticker in list(portfolio.keys()):
                stock_info = portfolio[ticker]
                is_holding_period_expired = (date - stock_info['buy_date']).days >= max_hold_period

                # 현재 가격: 당일 종가 → 이전 마지막 유효 종가 → 매수가(최후)
                current_price = _lookup_close_asof(
                    close_asof_lookup, date, ticker, fallback_price=stock_info['buy_price']
                )
                
                # ============================================================
                # 상한가(급등) 예외: 당일 등락율 +29% 이상이면 당일 매도 금지
                # - 데이터가 없는 날에는 등락율을 판단할 수 없으므로 예외 미적용
                # ============================================================
                try:
                    if (date, ticker) in data.index and 'daily_return_pct' in data.columns:
                        pct_val = data.loc[(date, ticker), 'daily_return_pct']
                        if pd.notna(pct_val) and float(pct_val) >= 29.0:
                            # 당일 매도 조건이 충족되어도 매도에서 제외 (보유 유지)
                            continue
                except Exception:
                    # 등락율 조회 실패 시에는 기존 로직 유지
                    pass

                # 매도 조건 확인 (current_price는 이미 위에서 None이 아닌 값으로 설정됨)
                sell_condition_price = (current_price >= stock_info['buy_price'] * take_profit_multiplier) or \
                                       (current_price <= stock_info['buy_price'] * stop_loss_multiplier)

                # 매도 실행 (익절/손절 또는 보유 기간 만료)
                if sell_condition_price or is_holding_period_expired:
                    buy_amount = stock_info['actual_buy_price'] * stock_info['shares']
                    
                    # 매도 시 수수료 및 세금 적용
                    actual_sell_price = current_price * (1 - (transaction_fee_rate + SECURITIES_TRANSACTION_TAX_RATE) / 100)
                    sell_value = actual_sell_price * stock_info['shares']
                    
                    profit = sell_value - buy_amount
                    cash += sell_value
                    
                    log_entry = {
                        'type': 'sell', 'trade_date': date, 'sell_date': date, 'ticker': ticker, 
                        'sell_price': current_price, 'actual_sell_price': actual_sell_price, 
                        'return': (actual_sell_price / stock_info['actual_buy_price']) - 1,
                        'buy_date': stock_info['buy_date'], 'buy_price': stock_info['buy_price'], # 수수료 적용 전 가격
                        'actual_buy_price': stock_info['actual_buy_price'], # 수수료 적용 후 가격
                        'buy_market_cap': stock_info.get('buy_market_cap'),
                        'buy_amount': buy_amount,
                        'profit': profit
                    }
                    log_entry.update(stock_info['buy_scores'])
                    daily_trades.append(log_entry)
                    
                    # 포트폴리오에서 제거
                    del portfolio[ticker]

            # 매수 처리
            investment_per_stock = cash / top_n if top_n > 0 else 0
            if date in data.index.get_level_values('date'):
                daily_data = data.loc[date]
                # 점수 있는 종목 = 실시간 분석과 동일한 순위 모집단
                # (Exclude_Rank는 일별 점수 계산 단계에서 이미 반영됨)
                scored = daily_data.dropna(subset=['final_score']) if 'final_score' in daily_data.columns else daily_data

                # 1) 순위 목록: 실시간과 같이 점수순 (상한가/거래량 필터 금지)
                rank_n = max(int(rank_to), 20)
                ranked_for_ui = scored.nlargest(rank_n, 'final_score')
                top_rankings_list = []
                for rank, (idx, row_data) in enumerate(ranked_for_ui.head(20).iterrows()):
                    ticker_val = idx if not isinstance(idx, tuple) else idx[1]
                    top_rankings_list.append({
                        'rank': rank + 1,
                        'ticker': str(ticker_val),
                        'name': row_data.get('종목명', str(ticker_val)),
                        'score': float(row_data['final_score']),
                        'close_price': float(row_data.get('종가', 0.0))
                    })
                date_str = date.strftime('%Y-%m-%d') if hasattr(date, 'strftime') else str(date)
                daily_rankings[date_str] = top_rankings_list

                # 2) 가상 매수 풀: 점수 순위 rank_from~rank_to만. 범위 밖은 채우지 않음
                overall_top_universe = scored.nlargest(int(rank_to), 'final_score')
                if int(rank_from) > 1:
                    overall_top_universe = overall_top_universe.iloc[int(rank_from) - 1:]
                if '거래량' in overall_top_universe.columns:
                    overall_top_universe = overall_top_universe[overall_top_universe['거래량'] > 0]
                if 'daily_return_pct' in overall_top_universe.columns:
                    try:
                        overall_top_universe = overall_top_universe[
                            (overall_top_universe['daily_return_pct'].isna()) |
                            (overall_top_universe['daily_return_pct'] < 29.0)
                        ]
                    except Exception:
                        pass
                if marcap_max_won is not None and '시가총액' in overall_top_universe.columns:
                    mcap = pd.to_numeric(overall_top_universe['시가총액'], errors='coerce')
                    overall_top_universe = overall_top_universe[mcap.isna() | (mcap <= marcap_max_won)]

                if pd.notna(date) and date >= pd.to_datetime('2025-09-17'):
                    try:
                        print(
                            f"🔍 {date.strftime('%Y-%m-%d')} 데이터: "
                            f"점수종목 {len(scored)}개, 매수후보풀 {len(overall_top_universe)}개"
                        )
                    except (AttributeError, ValueError):
                        print(f"🔍 {date} 데이터: 점수종목 {len(scored)}개, 매수후보풀 {len(overall_top_universe)}개")

                # 3) 보유 제외 후 top_n 매수
                # 당일 신규매수 스킵(시장 레짐) vs 종목 제외→다음 순위 리필 분리
                _skip_day_buys = False
                if exclude_kospi_disp_lt_100 and 'KOSPI_disparity_20' in daily_data.columns:
                    try:
                        _kd = pd.to_numeric(daily_data['KOSPI_disparity_20'], errors='coerce').dropna()
                        _ks = (
                            pd.to_numeric(daily_data['KOSPI_MA20_Slope'], errors='coerce').dropna()
                            if 'KOSPI_MA20_Slope' in daily_data.columns else pd.Series(dtype=float)
                        )
                        # 코스피 20일선 아래 AND 기울기 미회복(<0.15)일 때만 당일 신규매수 스킵
                        if len(_kd) and float(_kd.iloc[0]) < 100.0:
                            if len(_ks) == 0 or float(_ks.iloc[0]) < 0.15:
                                _skip_day_buys = True
                    except Exception:
                        _skip_day_buys = False

                if _skip_day_buys:
                    buy_iter = []
                else:
                    _pool = overall_top_universe[
                        ~overall_top_universe.index.get_level_values('종목코드').isin(portfolio.keys())
                    ].sort_values('final_score', ascending=False)
                    _need_filter = bool(
                        exclude_bb_gt_1_2 or exclude_rf_lgbm_gap_gt_0_22
                        or exclude_rvol_le is not None or exclude_atr_ge is not None
                    )
                    if _need_filter:
                        _picked_rows = []
                        for _tk, _row in _pool.iterrows():
                            if len(_picked_rows) >= top_n:
                                break
                            if _should_skip_buy_candidate(
                                _row,
                                exclude_bb_gt_1_2=exclude_bb_gt_1_2,
                                exclude_rf_lgbm_gap_gt_0_22=exclude_rf_lgbm_gap_gt_0_22,
                                rf_lgbm_gap_threshold=rf_lgbm_gap_threshold,
                                exclude_rvol_le=exclude_rvol_le,
                                exclude_atr_ge=exclude_atr_ge,
                            ):
                                continue
                            _picked_rows.append((_tk, _row))
                        buy_iter = _picked_rows
                    else:
                        buy_iter = list(_pool.nlargest(top_n, 'final_score').iterrows())

                for ticker, row in buy_iter:
                    if cash >= investment_per_stock and investment_per_stock > 0:
                        buy_price = row['종가']
                        
                        # 매수 시 수수료 적용
                        actual_buy_price = buy_price * (1 + transaction_fee_rate / 100)
                        shares = investment_per_stock // actual_buy_price
                        
                        if shares > 0:
                            buy_amount_with_fee = actual_buy_price * shares
                            cash -= buy_amount_with_fee
                            
                            # buy_scores 생성 (lgbm_pred_proba 포함)
                            buy_scores = {}
                            for col in score_cols_to_log:
                                if col in row.index:
                                    val = row[col]
                                    # NaN 체크
                                    if pd.notna(val):
                                        buy_scores[col] = float(val) if isinstance(val, (int, float, np.number)) else val
                            
                            _ticker_key = ticker[1] if isinstance(ticker, tuple) else ticker
                            _ticker_key = str(_ticker_key)
                            _stock_name = None
                            if '종목명' in row.index and pd.notna(row.get('종목명')):
                                _stock_name = str(row.get('종목명'))
                            portfolio[_ticker_key] = {
                                'buy_date': date, 
                                'buy_price': buy_price, # 수수료 적용 전 가격
                                'actual_buy_price': actual_buy_price, # 수수료 적용 후 가격
                                'shares': shares, 
                                'buy_scores': buy_scores,
                                'buy_market_cap': row.get('시가총액') if '시가총액' in row.index else None,
                                'stock_name': _stock_name,
                            }
                            
                            # 매수 이력 추가
                            buy_amount = actual_buy_price * shares
                            buy_log_entry = {
                                'type': 'buy', 'trade_date': date, 'buy_date': date, 'ticker': _ticker_key,
                                'buy_price': buy_price, 'actual_buy_price': actual_buy_price,
                                'buy_amount': buy_amount, 'shares': shares,
                                'buy_market_cap': row.get('시가총액') if '시가총액' in row.index else None
                            }
                            buy_log_entry.update(buy_scores)
                            daily_trades.append(buy_log_entry)
            
            # 포트폴리오 가치 계산 + 장 마감 보유 스냅샷
            current_portfolio_value = 0
            holdings_snapshot = []
            for ticker, info in portfolio.items():
                current_price = _lookup_close_asof(
                    close_asof_lookup, date, ticker, fallback_price=info['buy_price']
                )
                
                # 가격과 주식 수가 유효한 경우에만 계산
                if current_price is not None and not pd.isna(current_price) and info['shares'] > 0:
                    current_portfolio_value += current_price * info['shares']
                    buy_price = float(info['buy_price'])
                    shares = int(info['shares'])
                    buy_date = info['buy_date']
                    try:
                        buy_date_str = buy_date.strftime('%Y-%m-%d') if pd.notna(buy_date) else None
                        holding_days = int((date - buy_date).days) if pd.notna(buy_date) else None
                    except Exception:
                        buy_date_str = str(buy_date)[:10] if buy_date is not None else None
                        holding_days = None
                    stock_name = info.get('stock_name')
                    if not stock_name and (date, ticker) in data.index and '종목명' in data.columns:
                        try:
                            _nm = data.loc[(date, ticker), '종목명']
                            if pd.notna(_nm):
                                stock_name = str(_nm)
                        except Exception:
                            pass
                    holdings_snapshot.append({
                        'ticker': str(ticker),
                        'name': stock_name or str(ticker),
                        'buy_date': buy_date_str,
                        'holding_days': holding_days,
                        'buy_price': buy_price,
                        'shares': shares,
                        'close_price': float(current_price),
                        'return': (float(current_price) / buy_price) - 1.0 if buy_price else 0.0,
                        'unrealized_pnl': (float(current_price) - buy_price) * shares,
                    })
            
            # 총자산 계산: 현금 + 포트폴리오 가치
            total_asset = cash + current_portfolio_value
            date_str = date.strftime('%Y-%m-%d') if pd.notna(date) and hasattr(date, 'strftime') else str(date)
            holdings_snapshot.sort(key=lambda x: x.get('unrealized_pnl') or 0.0, reverse=True)
            daily_holdings[date_str] = holdings_snapshot
            
            # 디버깅: 거래가 발생한 날짜에 상세 로깅
            if len(daily_trades) > 0:
                log_info(f"거래 발생일 상세 정보", context={
                    "date": date_str,
                    "cash": f"{cash:,.0f}원",
                    "portfolio_value": f"{current_portfolio_value:,.0f}원",
                    "total_asset": f"{total_asset:,.0f}원",
                    "trade_count": len(daily_trades),
                    "portfolio_count": len(portfolio)
                })
            
            portfolio_history.append(total_asset)
            
            # 모든 거래 이력에 총자산 추가
            for entry in daily_trades:
                entry['total_asset'] = total_asset
                entry['trade_seq'] = trade_seq
                trade_seq += 1
                trade_log.append(entry)
        except Exception as e:
            log_critical(f"백테스팅 일별 처리 중 치명적 에러", exception=e, context={
                "date": str(date),
                "cash": cash,
                "portfolio_count": len(portfolio)
            })
            # 치명적 에러 발생 시 해당 날짜는 건너뛰고 계속 진행
            continue
            
        # 로그: 9월 17일 이후 포트폴리오 상태
        if pd.notna(date) and date >= pd.to_datetime('2025-09-17'):
            try:
                print(f"🔍 {date.strftime('%Y-%m-%d')} 포트폴리오: 보유종목 {len(portfolio)}개, 현금 {cash:,.0f}원, 총자산 {total_asset:,.0f}원")
            except (AttributeError, ValueError):
                print(f"🔍 {date} 포트폴리오: 보유종목 {len(portfolio)}개, 현금 {cash:,.0f}원, 총자산 {total_asset:,.0f}원")
            
    portfolio_ts = pd.Series(portfolio_history, index=daily_dates)
    
    # 로그: 백테스팅 완료 후 최종 상태
    if not portfolio_ts.empty:
        print(f"🔍 백테스팅 완료: 총 거래일 {len(portfolio_ts)}개, 최종 자산 {portfolio_ts.iloc[-1]:,.0f}원")
        last_date = portfolio_ts.index[-1]
        if pd.notna(last_date):
            print(f"🔍 마지막 거래일: {last_date.strftime('%Y-%m-%d')}")
        else:
            print(f"🔍 마지막 거래일: NaT")
    else:
        print(f"🔍 백테스팅 완료: 포트폴리오 히스토리가 비어있습니다.")
    
    # 정합성 검증
    log_info("백테스팅 정합성 검증 시작")
    validation_errors = []
    
    # 1. 초기 자본 검증 (첫 거래일의 수수료를 고려)
    if len(portfolio_ts) > 0:
        first_asset = portfolio_ts.iloc[0]
        first_date = portfolio_ts.index[0]
        
        # 첫 거래일의 거래 로그 확인하여 수수료 계산
        first_date_trades = [t for t in trade_log if t.get('trade_date') == first_date]
        first_date_buy_trades = [t for t in first_date_trades if t.get('type') == 'buy']
        
        # 첫 거래일에 발생한 수수료 계산
        # buy_amount = actual_buy_price * shares (수수료 포함)
        # buy_price = 실제 주가 (수수료 미포함)
        # 수수료 = (actual_buy_price - buy_price) * shares = buy_amount - (buy_price * shares)
        estimated_fee = 0.0
        if first_date_buy_trades:
            for trade in first_date_buy_trades:
                buy_amount = trade.get('buy_amount', 0)
                buy_price = trade.get('buy_price', 0)
                shares = trade.get('shares', 0)
                if buy_amount > 0 and buy_price > 0 and shares > 0:
                    # 수수료 = buy_amount - (buy_price * shares)
                    trade_fee = buy_amount - (buy_price * shares)
                    estimated_fee += trade_fee
        
        # 예상 첫 자산 = 초기 자본 - 첫 거래일 수수료
        # (포트폴리오 가치는 매수가 기준이므로 수수료 차감 후 현금 + 포트폴리오 가치)
        expected_first_asset = initial_capital - estimated_fee
        
        # 허용 오차: 수수료 계산의 부동소수점 오차 및 반올림 오차 고려 (1% 또는 최소 100원)
        tolerance = max(estimated_fee * 0.01, 100.0) if estimated_fee > 0 else 100.0
        
        if abs(first_asset - expected_first_asset) > tolerance:
            validation_errors.append(
                f"초기 자본 불일치: 예상 {expected_first_asset:,.0f}원 (초기자본 {initial_capital:,.0f}원 - 수수료 {estimated_fee:,.0f}원), "
                f"실제 {first_asset:,.0f}원 (차이: {abs(first_asset - expected_first_asset):,.0f}원)"
            )
    
    # 2. 거래 로그 정합성 검증 (trade_log_df 생성 전에 임시로 생성)
    trade_log_df_temp = pd.DataFrame(trade_log) if trade_log else pd.DataFrame()
    if not trade_log_df_temp.empty:
        # 매수/매도 거래 검증
        buy_trades = trade_log_df_temp[trade_log_df_temp['type'] == 'buy']
        sell_trades = trade_log_df_temp[trade_log_df_temp['type'] == 'sell']
        
        # 매수 금액 합계 검증
        if not buy_trades.empty and 'buy_amount' in buy_trades.columns:
            total_buy_amount = buy_trades['buy_amount'].sum()
            log_info(f"총 매수 금액: {total_buy_amount:,.0f}원")
        
        # 매도 금액 합계 검증
        if not sell_trades.empty and 'profit' in sell_trades.columns:
            total_profit = sell_trades['profit'].sum()
            log_info(f"총 실현 손익: {total_profit:,.0f}원")
        
        # 매수/매도 쌍 검증 (매수한 종목이 모두 매도되었는지)
        buy_tickers = set(buy_trades['ticker'].unique())
        sell_tickers = set(sell_trades['ticker'].unique())
        unmatched_buys = buy_tickers - sell_tickers
        if unmatched_buys:
            log_warning(f"매도되지 않은 매수 종목 {len(unmatched_buys)}개: {list(unmatched_buys)[:5]}...")
        
        # 최종 포트폴리오 상태 검증
        final_cash_estimate = initial_capital
        for _, trade in trade_log_df_temp.iterrows():
            if trade['type'] == 'buy':
                final_cash_estimate -= trade.get('buy_amount', 0)
            elif trade['type'] == 'sell':
                final_cash_estimate += trade.get('buy_amount', 0) + trade.get('profit', 0)
        
        log_info(f"거래 로그 기반 추정 현금: {final_cash_estimate:,.0f}원")
        log_info(f"실제 최종 자산: {portfolio_ts.iloc[-1]:,.0f}원")
    
    # 3. 포트폴리오 히스토리 연속성 검증
    if len(portfolio_ts) > 1:
        negative_values = portfolio_ts[portfolio_ts < 0]
        if len(negative_values) > 0:
            validation_errors.append(f"음수 자산 값 발견: {len(negative_values)}개")
        
        # 급격한 변화 검증 (일일 100% 이상 변화는 의심)
        pct_changes = portfolio_ts.pct_change().fillna(0)
        extreme_changes = pct_changes[abs(pct_changes) > 1.0]
        if len(extreme_changes) > 0:
            log_warning(f"급격한 자산 변화 발견: {len(extreme_changes)}일 (100% 이상 변화)")
            for date, change in extreme_changes.head(5).items():
                if pd.notna(date):
                    try:
                        log_warning(f"  {date.strftime('%Y-%m-%d')}: {change:.2%} 변화")
                    except (AttributeError, ValueError):
                        log_warning(f"  {date}: {change:.2%} 변화")
    
    if validation_errors:
        log_error("정합성 검증 실패", context={"errors": validation_errors})
        for error in validation_errors:
            print(f"❌ {error}")
    else:
        log_info("정합성 검증 완료: 이상 없음")
        print("✅ 정합성 검증 완료: 이상 없음")
    
    daily_returns = portfolio_ts.pct_change().fillna(0)
    total_return = (portfolio_ts.iloc[-1] / portfolio_ts.iloc[0]) - 1 if len(portfolio_ts) > 1 else 0
    annual_return = (1 + total_return) ** (252 / len(portfolio_ts)) - 1 if len(portfolio_ts) > 0 else 0
    sharpe_ratio = (daily_returns.mean() / daily_returns.std()) * np.sqrt(252) if daily_returns.std() != 0 else 0
    rolling_max = portfolio_ts.cummax()
    drawdown = (portfolio_ts - rolling_max) / rolling_max
    mdd = drawdown.min()
    
    trade_log_df = pd.DataFrame(trade_log) if trade_log else pd.DataFrame()
    
    # 거래 이력을 날짜순으로 정렬
    if not trade_log_df.empty and 'trade_date' in trade_log_df.columns:
        trade_log_df = trade_log_df.sort_values('trade_date').reset_index(drop=True)
    
    win_rate = 0.0
    if not trade_log_df.empty and len(trade_log_df) > 0:
        # 매도 거래만으로 승률 계산
        sell_trades = trade_log_df[trade_log_df['type'] == 'sell']
        if not sell_trades.empty and 'return' in sell_trades.columns:
            winning_trades = len(sell_trades[sell_trades['return'] > 0])
            total_trades = len(sell_trades)
            win_rate = winning_trades / total_trades if total_trades > 0 else 0.0
        
    final_asset = portfolio_ts.iloc[-1] if not portfolio_ts.empty else initial_capital
        
    out = {"portfolio_history": portfolio_ts, "total_return": total_return, "annual_return": annual_return,
            "sharpe_ratio": sharpe_ratio, "mdd": mdd, "trade_log": trade_log_df, "win_rate": win_rate,
            "initial_capital": initial_capital, "final_asset": final_asset, "daily_rankings": daily_rankings,
            "daily_holdings": daily_holdings,
            "exclude_bb_gt_1_2": bool(exclude_bb_gt_1_2),
            "exclude_rf_lgbm_gap_gt_0_22": bool(exclude_rf_lgbm_gap_gt_0_22),
            "rf_lgbm_gap_threshold": float(rf_lgbm_gap_threshold) if exclude_rf_lgbm_gap_gt_0_22 else None,
            "exclude_rvol_le": exclude_rvol_le,
            "exclude_atr_ge": exclude_atr_ge,
            "exclude_kospi_disp_lt_100": bool(exclude_kospi_disp_lt_100)}
    if return_scored_panel:
        out["scored_panel"] = data
    return out


def _resolve_oos_start_date(oos_start_date=None):
    """OOS 시작일 결정. 인자 우선, 없으면 모델 metadata train_end_date 폴백.

    docs/PLAN_model_improvement_v2.md Task A-1 (R2)
    """
    if oos_start_date:
        try:
            return pd.Timestamp(oos_start_date).strftime('%Y-%m-%d')
        except Exception:
            log_warning(f"oos_start_date 파싱 실패: {oos_start_date}")
            return None

    meta_candidates = [
        path_manager.data_dir / 'lgbm_model_metadata.joblib',
        path_manager.data_dir / 'catboost_model_metadata.joblib',
        path_manager.data_dir / 'cuml_ensemble_model_metadata.joblib',
    ]
    for meta_path in meta_candidates:
        try:
            if not meta_path.exists():
                continue
            meta = joblib.load(str(meta_path))
            if not isinstance(meta, dict):
                continue
            ted = meta.get('train_end_date')
            if ted:
                return pd.Timestamp(ted).strftime('%Y-%m-%d')
        except Exception:
            continue
    return None


def _bucket_trade_metrics(sell_df):
    """매도 체결 DataFrame → n_trades/win_rate/mean_return/total_profit."""
    if sell_df is None or sell_df.empty:
        return {
            'n_trades': 0,
            'win_rate': None,
            'mean_return': None,
            'total_profit': 0.0,
        }
    rets = pd.to_numeric(sell_df['return'], errors='coerce').dropna() if 'return' in sell_df.columns else pd.Series(dtype=float)
    profits = pd.to_numeric(sell_df['profit'], errors='coerce') if 'profit' in sell_df.columns else pd.Series(dtype=float)
    return {
        'n_trades': int(len(sell_df)),
        'win_rate': float((rets > 0).mean()) if len(rets) else None,
        'mean_return': float(rets.mean()) if len(rets) else None,
        'total_profit': float(profits.fillna(0).sum()) if len(profits) else 0.0,
    }


def compute_performance_metrics_split(trade_log, oos_start_date):
    """매수일(buy_date) 기준 In-Sample / OOS 분리 지표.

    trade_log: DataFrame 또는 list[dict]. return은 비율(0.1=+10%).
    """
    if not oos_start_date:
        return None

    if trade_log is None:
        return None
    if isinstance(trade_log, pd.DataFrame):
        tl = trade_log.copy()
    else:
        tl = pd.DataFrame(list(trade_log))
    if tl.empty or 'type' not in tl.columns:
        return {
            'oos_start_date': str(oos_start_date),
            'in_sample': _bucket_trade_metrics(pd.DataFrame()),
            'out_sample': _bucket_trade_metrics(pd.DataFrame()),
        }

    sells = tl[tl['type'] == 'sell'].copy()
    if sells.empty or 'buy_date' not in sells.columns:
        return {
            'oos_start_date': str(oos_start_date),
            'in_sample': _bucket_trade_metrics(pd.DataFrame()),
            'out_sample': _bucket_trade_metrics(pd.DataFrame()),
        }

    cut = pd.Timestamp(oos_start_date)
    sells['buy_date'] = pd.to_datetime(sells['buy_date'], errors='coerce')
    in_s = sells[sells['buy_date'] < cut]
    out_s = sells[sells['buy_date'] >= cut]
    return {
        'oos_start_date': cut.strftime('%Y-%m-%d'),
        'in_sample': _bucket_trade_metrics(in_s),
        'out_sample': _bucket_trade_metrics(out_s),
    }


def create_json_report(results, output_path=None, oos_start_date=None):
    """JSON 리포트 생성 함수"""
    if output_path is None:
        output_path = str(path_manager.data_dir / 'backtest_report.json')
    
    # 디렉토리 생성 (파일 저장 전)
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    
    if results["portfolio_history"].empty:
        print("백테스트 결과가 없어 리포트를 생성할 수 없습니다.")
        return

    # 포트폴리오 히스토리: 실제 총자산 값(원 단위) 저장
    portfolio_dates = []
    portfolio_values = []
    if not results["portfolio_history"].empty:
        for d in results["portfolio_history"].index:
            if pd.notna(d):
                try:
                    portfolio_dates.append(d.strftime('%Y-%m-%d'))
                except (AttributeError, ValueError):
                    portfolio_dates.append(str(d))
        portfolio_values = [float(v) for v in results["portfolio_history"].values]
    
    # KOSPI 데이터 가져오기 (비교용 누적 수익률)
    kospi_dates = []
    kospi_values = []
    if not results["portfolio_history"].empty:
        try:
            min_date = results["portfolio_history"].index.min()
            max_date = results["portfolio_history"].index.max()
            if pd.notna(min_date) and pd.notna(max_date):
                kospi_series, _kospi_src = data_fetcher.fetch_close_series_with_fallback(
                    '백테스트비교/KOSPI', data_fetcher.KOSPI_INDEX_ATTEMPTS, min_date, max_date
                )
                if kospi_series is None or kospi_series.empty:
                    raise ValueError("KOSPI 비교용 데이터를 가져올 수 없습니다.")
                kospi_cumulative = (1 + kospi_series.pct_change().fillna(0)).cumprod()
                
                # KOSPI 초기값 기준으로 정규화 (포트폴리오와 비교 가능하도록)
                initial_capital = float(results.get('initial_capital', 0))
                kospi_values = [float(v * initial_capital) for v in kospi_cumulative.values]
                kospi_dates = []
                for d in kospi_cumulative.index:
                    if pd.notna(d):
                        try:
                            kospi_dates.append(d.strftime('%Y-%m-%d'))
                        except (AttributeError, ValueError):
                            kospi_dates.append(str(d))
        except Exception as e:
            log_warning(f"KOSPI 데이터 로딩 실패: {e}")
    
    # 거래 로그 처리
    trade_log_all = results['trade_log'].copy()
    trade_log_records = []
    
    if not trade_log_all.empty:
        # 백테스팅용 주식 목록 (캐시 없이 최신 데이터 사용)
        stock_list = data_processor.fetch_stock_list()
        if stock_list is not None and not stock_list.empty:
            trade_log_all = pd.merge(trade_log_all, stock_list, left_on='ticker', right_on='종목코드', how='left')
        else:
            # 주식 목록 수집 실패 시 종목명 컬럼만 추가 (NaN으로)
            log_warning("주식 목록 수집 실패: 종목명 없이 리포트 생성 (종목코드만 표시)")
            if '종목명' not in trade_log_all.columns:
                trade_log_all['종목명'] = None
        
        # 날짜순 정렬
        if 'trade_date' in trade_log_all.columns:
            trade_log_all = trade_log_all.sort_values('trade_date').reset_index(drop=True)
        
        # 누적 실현손익 계산
        cumulative_profit = 0.0
        if 'profit' in trade_log_all.columns:
            # 매도 거래만 누적 실현손익 계산
            trade_log_all['cumulative_profit'] = 0.0
            for idx, row in trade_log_all.iterrows():
                if row['type'] == 'sell' and pd.notna(row.get('profit')):
                    cumulative_profit += row['profit']
                    trade_log_all.at[idx, 'cumulative_profit'] = cumulative_profit
                else:
                    # 매수 거래는 이전 누적값 유지
                    trade_log_all.at[idx, 'cumulative_profit'] = cumulative_profit
        
        # 거래 로그를 레코드로 변환
        for _, row in trade_log_all.iterrows():
            stock_name = row.get('종목명', 'N/A')
            if pd.isna(stock_name):
                stock_name = None
            record = {
                'type': row['type'],
                'trade_date': row['trade_date'].strftime('%Y-%m-%d') if pd.notna(row['trade_date']) else None,
                'ticker': row['ticker'],
                'stock_name': stock_name,
                'buy_date': row['buy_date'].strftime('%Y-%m-%d') if pd.notna(row['buy_date']) else None,
                'sell_date': row['sell_date'].strftime('%Y-%m-%d') if pd.notna(row['sell_date']) and 'sell_date' in row else None,
                'holding_period': int((row['sell_date'] - row['buy_date']).days) if 'sell_date' in row and pd.notna(row['sell_date']) and pd.notna(row['buy_date']) else None,
                'buy_price': float(row['buy_price']) if pd.notna(row['buy_price']) else None,
                'actual_buy_price': float(row['actual_buy_price']) if pd.notna(row['actual_buy_price']) else None,
                'sell_price': float(row['sell_price']) if 'sell_price' in row and pd.notna(row['sell_price']) else None,
                'actual_sell_price': float(row['actual_sell_price']) if 'actual_sell_price' in row and pd.notna(row['actual_sell_price']) else None,
                'shares': int(row['shares']) if 'shares' in row and pd.notna(row['shares']) else None,
                'buy_amount': float(row['buy_amount']) if pd.notna(row['buy_amount']) else None,
                'profit': float(row['profit']) if 'profit' in row and pd.notna(row['profit']) else None,
                'return': float(row['return']) if 'return' in row and pd.notna(row['return']) else None,
                'buy_market_cap': float(row['buy_market_cap']) if 'buy_market_cap' in row and pd.notna(row['buy_market_cap']) else None,
                'total_asset': float(row['total_asset']) if 'total_asset' in row and pd.notna(row['total_asset']) else None,
                'cumulative_profit': float(row['cumulative_profit']) if 'cumulative_profit' in row and pd.notna(row['cumulative_profit']) else None,
                'final_score': float(row['final_score']) if 'final_score' in row and pd.notna(row['final_score']) else None,
                'ml_pred_proba': float(row['ml_pred_proba']) if 'ml_pred_proba' in row and pd.notna(row['ml_pred_proba']) else None,
                'lgbm_pred_proba': float(row['lgbm_pred_proba']) if 'lgbm_pred_proba' in row and pd.notna(row['lgbm_pred_proba']) else None,
                'catboost_pred_proba': float(row['catboost_pred_proba']) if 'catboost_pred_proba' in row and pd.notna(row['catboost_pred_proba']) else None
            }
            trade_log_records.append(record)
    
    # 리포트 데이터 구성
    report_data = {
        'metadata': {
            'generated_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'test_period': {
                'start_date': None,
                'end_date': None,
                'total_days': len(results["portfolio_history"])
            },
            'cache_info': results.get('cache_info', {
                'used': False,
                'start_date': None,
                'end_date': None,
                'created_at': None
            })
        },
        'performance_metrics': {
            'initial_capital': float(results.get('initial_capital', 0)),
            'final_asset': float(results.get('final_asset', 0)),
            'total_return': float(results.get('total_return', 0)),
            'annual_return': float(results.get('annual_return', 0)),
            'sharpe_ratio': float(results.get('sharpe_ratio', 0)),
            'mdd': float(results.get('mdd', 0)),
            'win_rate': float(results.get('win_rate', 0)),
        },
        'daily_rankings': results.get('daily_rankings', {}),
        'daily_holdings': results.get('daily_holdings', {}),
        'strategy_parameters': {
            'transaction_fee_rate': float(results.get('transaction_fee_rate', 0)),
            'securities_transaction_tax_rate': float(results.get('securities_transaction_tax_rate', SECURITIES_TRANSACTION_TAX_RATE)),
            'max_hold_period': int(results.get('max_hold_period', 0)),
            'take_profit_pct': float(results.get('take_profit_pct', 0)),
            'stop_loss_pct': float(results.get('stop_loss_pct', 0)),
            'top_n': int(results.get('top_n', 0)),
            'rank_from': int(results.get('rank_from', 1)),
            'rank_to': int(results.get('rank_to', results.get('buy_universe_rank', 0))),
            'marcap_min_eok': results.get('marcap_min_eok'),
            'marcap_max_eok': results.get('marcap_max_eok'),
            'buy_universe_rank': int(results.get('rank_to', results.get('buy_universe_rank', 0))),
            'exclude_bb_gt_1_2': bool(results.get('exclude_bb_gt_1_2', True)),
            'exclude_rf_lgbm_gap_gt_0_22': bool(results.get('exclude_rf_lgbm_gap_gt_0_22', True)),
            'exclude_atr_ge_11': bool(results.get('exclude_atr_ge_11', True)),
            'exclude_kospi_disp_lt_100': bool(results.get('exclude_kospi_disp_lt_100', False)),
        },
        'portfolio_history': {
            'dates': portfolio_dates,
            'values': portfolio_values
        },
        'kospi_history': {
            'dates': kospi_dates,
            'values': kospi_values
        },
        'trade_log': trade_log_records
    }

    # In-Sample / OOS 분리 (기존 performance_metrics는 유지)
    resolved_oos = _resolve_oos_start_date(
        oos_start_date if oos_start_date is not None else results.get('oos_start_date')
    )
    split_metrics = compute_performance_metrics_split(trade_log_records, resolved_oos)
    if split_metrics is not None:
        report_data['performance_metrics_split'] = split_metrics
        log_info(
            "IS/OOS 분리 지표 추가",
            context={
                "oos_start_date": split_metrics.get('oos_start_date'),
                "in_sample_n": split_metrics['in_sample']['n_trades'],
                "out_sample_n": split_metrics['out_sample']['n_trades'],
                "in_sample_win": split_metrics['in_sample']['win_rate'],
                "out_sample_win": split_metrics['out_sample']['win_rate'],
            },
        )
    
    # JSON 안전 변환 (NaN/Infinity 제거)
    def _sanitize_json_value(value):
        if isinstance(value, float) and (np.isnan(value) or np.isinf(value)):
            return None
        if isinstance(value, dict):
            return {k: _sanitize_json_value(v) for k, v in value.items()}
        if isinstance(value, list):
            return [_sanitize_json_value(v) for v in value]
        return value

    report_data = _sanitize_json_value(report_data)

    # JSON 파일로 저장 (디렉토리는 이미 생성됨)
    try:
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(report_data, f, ensure_ascii=False, indent=2)
        log_info(f"JSON 리포트 생성 완료: {output_path}")
    except Exception as e:
        log_error(f"JSON 리포트 저장 실패: {e}", context={"output_path": output_path})
        raise
    
    return report_data


def run_final_backtest(initial_capital, max_hold_period, take_profit_pct, stop_loss_pct, top_n, transaction_fee_rate, rank_from=1, rank_to=15, marcap_min_eok=1000, marcap_max_eok=None, start_date=None, end_date=None, use_cache=False, shutdown_logger_after=True, oos_start_date=None, exclude_bb_gt_1_2=True, exclude_rf_lgbm_gap_gt_0_22=True, exclude_atr_ge_11=True, exclude_kospi_disp_lt_100=False):
    """최종 백테스팅 실행 - 강화된 에러 처리
    
    Args:
        initial_capital: 초기 자본
        max_hold_period: 최대 보유 기간
        take_profit_pct: 익절 비율
        stop_loss_pct: 손절 비율
        top_n: 매수 종목 수
        rank_from: 매수 시작 순위
        rank_to: 매수 끝 순위
        marcap_min_eok: 시가총액 하한(억). 0 이하면 하한 없음
        marcap_max_eok: 시가총액 상한(억). None/0이면 상한 없음
        transaction_fee_rate: 거래 수수료율
        start_date: 테스트 시작일 (YYYY-MM-DD 형식, None이면 기본값 사용)
        end_date: 테스트 종료일 (YYYY-MM-DD 형식, None이면 기본값 사용)
        use_cache: 캐시 사용 여부 (True면 캐시 파일 사용/생성, False면 실시간 분석)
        shutdown_logger_after: 백테스팅 완료 후 logger 종료 여부 (기본값: True, 최적화 시 False로 설정)
        oos_start_date: OOS 시작일 (None이면 metadata train_end_date 폴백)
        exclude_bb_gt_1_2: True면 BB_Position > 1.2 매수 제외 (기본 True)
        exclude_rf_lgbm_gap_gt_0_22: True면 (RF−LGBM) > 0.22 매수 제외 (기본 True)
        exclude_atr_ge_11: True면 ATRr_20 >= 11 매수 제외 (기본 True)
        exclude_kospi_disp_lt_100: True면 KOSPI_disparity_20 < 100 AND KOSPI_MA20_Slope < 0.15인 날 신규매수 스킵 (기본 False)
    """
    start_time = time.time()
    
    # 날짜 파라미터 기본값 설정
    if start_date is None:
        start_date = DEFAULT_TEST_START_DATE
    if end_date is None:
        end_date = DEFAULT_TEST_END_DATE
    
    try:
        # 백테스팅 시작 보고서 (중복 제거)
        start_analysis_report(f"백테스팅 ({start_date} ~ {end_date})")
        
        log_info("💰 투자 설정")
        log_info(f"   └─ 초기 자본: {initial_capital:,}원")
        log_info(f"   └─ 매수 종목 수: {top_n}개")
        log_info(f"   └─ 매수 순위: {rank_from}~{rank_to}위")
        _min_label = f"{marcap_min_eok:g}억" if marcap_min_eok else "제한 없음"
        _max_label = f"{marcap_max_eok:g}억" if marcap_max_eok else "제한 없음"
        log_info(f"   └─ 시가총액: {_min_label} ~ {_max_label}")
        log_info(f"   └─ 최대 보유 기간: {max_hold_period}일")
        log_info(f"   └─ 익절 기준: +{take_profit_pct}%")
        log_info(f"   └─ 손절 기준: -{stop_loss_pct}%")
        log_info(f"   └─ 거래 수수료: {transaction_fee_rate}%")
        log_info(f"   └─ 매수제외 BB>1.2: {'ON' if exclude_bb_gt_1_2 else 'OFF'}")
        log_info(f"   └─ 매수제외 RF−LGBM갭>0.22: {'ON' if exclude_rf_lgbm_gap_gt_0_22 else 'OFF'}")
        log_info(f"   └─ 매수제외 ATRr20≥11: {'ON' if exclude_atr_ge_11 else 'OFF'}")
        log_info(f"   └─ 당일스킵 KOSPI이격<100&기울기<0.15: {'ON' if exclude_kospi_disp_lt_100 else 'OFF'}")
        log_info(f"   └─ 테스트 기간: {start_date} ~ {end_date}")
        log_info(f"   └─ 캐시 사용: {'예' if use_cache else '아니오'}")
        
        log_info("1. 최종 백테스트 시작...")
        
        # 가중치 파일 확인 및 로딩
        if not os.path.exists(WEIGHTS_FILE):
            error_msg = f"{WEIGHTS_FILE}을 찾을 수 없습니다. weight_optimizer.py를 먼저 실행해주세요."
            log_critical("가중치 파일 없음", context={"weights_file": WEIGHTS_FILE})
            raise FileNotFoundError(error_msg)
        
        try:
            with open(WEIGHTS_FILE, 'r') as f:
                optimal_weights = json.load(f)
            log_info("최적 가중치 로딩 완료", context={"weights_file": WEIGHTS_FILE})
            log_info(f"  - 최적 가중치를 {WEIGHTS_FILE}에서 불러왔습니다.")
        except Exception as e:
            log_critical("가중치 파일 로딩 실패", exception=e, context={"weights_file": WEIGHTS_FILE})
            raise

        # 가중치 기반 스킵 플래그
        def _w(key: str, default: float = 0.0) -> float:
            try:
                if isinstance(optimal_weights, dict):
                    if key in optimal_weights:
                        return float(optimal_weights.get(key, default))
                    # 키 호환
                    if key == 'lgbm_pred_proba' and 'lgb_pred_proba' in optimal_weights:
                        return float(optimal_weights.get('lgb_pred_proba', default))
            except Exception:
                pass
            return float(default)

        do_rf = _w('ml_pred_proba', 0.5) > 0
        do_lgbm = _w('lgbm_pred_proba', 0.5) > 0
        do_catboost = _w('catboost_pred_proba', 0.0) > 0
        log_info("⚙️ 가중치 기반 계산 스킵 설정", context={
            "ml_pred_proba": _w('ml_pred_proba', 0.5),
            "lgbm_pred_proba": _w('lgbm_pred_proba', 0.5),
            "catboost_pred_proba": _w('catboost_pred_proba', 0.0),
            "do_rf": do_rf,
            "do_lgbm": do_lgbm,
            "do_catboost": do_catboost
        })
        
        # 데이터 로딩 (강화된 에러 처리)
        # Warmup 기간 400일 유지
        start_date_obj = pd.to_datetime(start_date)
        if pd.isna(start_date_obj):
            raise ValueError(f"시작일이 올바르지 않습니다: {start_date}")
        backtest_start_date_with_warmup = (start_date_obj - timedelta(days=400)).strftime('%Y-%m-%d')
        cache_used = False
        cache_meta = None
        
        try:
            # 캐시 사용 여부 확인
            if use_cache:
                cached_data, cache_meta = load_backtest_cache()
                if cached_data is not None and cache_meta is not None:
                    test_data = cached_data
                    cache_used = True
                    log_info("📦 백테스팅 캐시 파일 사용", context={
                        "start_date": cache_meta.get('start_date'),
                        "end_date": cache_meta.get('end_date'),
                        "created_at": cache_meta.get('created_at'),
                        "data_rows": len(test_data)
                    })
                    print(f"📦 백테스팅 캐시 파일 사용: {cache_meta.get('start_date')} ~ {cache_meta.get('end_date')} (생성일: {cache_meta.get('created_at')})")
                else:
                    log_info("백테스팅 캐시 파일이 없습니다. 데이터 수집을 시작합니다.")
                    print("📦 백테스팅 캐시 파일이 없습니다. 데이터 수집을 시작합니다.")
            
            # 캐시를 사용하지 않거나 캐시 파일이 없는 경우 데이터 수집
            if not cache_used:
                log_info("백테스팅 데이터 로딩 시작", context={
                    "test_start_date": start_date,
                    "test_end_date": end_date,
                    "data_start_date": backtest_start_date_with_warmup,
                    "data_end_date": end_date,
                    "warmup_days": 400,
                    "use_cache": use_cache
                })
                log_info(f"   📅 테스트 기간: {start_date} ~ {end_date}")
                log_info(f"   📅 데이터 수집 기간: {backtest_start_date_with_warmup} ~ {end_date} (Warmup 400일 포함)")
                
                # 팩터 점수 계산은 현재 계산할 팩터가 없으므로 스킵
                # 수집 시총 컷(100억) 제거: 전종목 수집 후 CS/점수 안정화
                # (매수 랭킹의 시총 1000억 미만 제외는 apply_daily_exclusion=True로 유지)
                log_info("   📦 백테스트 수집: 시총 100억 컷 없이 전종목 수집 (min_marcap=0)")
                test_data = data_processor.get_preprocessed_data(
                    backtest_start_date_with_warmup,
                    end_date,
                    skip_factor_scores=True,
                    apply_daily_exclusion=True,
                    min_marcap=0,
                )
                
                # 즉시 빈 데이터 검증 (초기 수집/병합 실패 조기 발견)
                if test_data is None or test_data.empty:
                    log_critical("백테스팅 데이터가 비어있습니다", context={
                        "start_date": backtest_start_date_with_warmup,
                        "end_date": end_date,
                        "hint": "가격/재무 수집 실패 또는 날짜 구간에 데이터 부재"
                    })
                    raise ValueError("백테스팅 데이터가 비어있습니다")
                
                # 데이터 품질 검증 추가
                total_rows = len(test_data)
                valid_rows = len(test_data.dropna(subset=['종목코드', 'date']))
                data_quality = valid_rows / total_rows * 100 if total_rows > 0 else 0
                
                log_info(f"📊 백테스팅 데이터 품질: {valid_rows:,}/{total_rows:,}개 유효 행 ({data_quality:.1f}%)")
                
                if data_quality < 50:
                    log_critical("백테스팅 데이터 품질이 너무 낮습니다", context={
                        "data_quality": data_quality,
                        "valid_rows": valid_rows,
                        "total_rows": total_rows
                    })
                    raise ValueError(f"백테스팅 데이터 품질이 너무 낮습니다: {data_quality:.1f}%")
                elif data_quality < 80:
                    log_warning(f"⚠️ 백테스팅 데이터 품질이 낮습니다: {data_quality:.1f}% (권장: 90% 이상)")
                    
                log_info("백테스팅 데이터 로딩 완료", context={
                    "data_rows": len(test_data),
                    "data_columns": list(test_data.columns)
                })
            
        except Exception as e:
            log_critical("백테스팅 데이터 로딩 실패", exception=e, context={
                "start_date": backtest_start_date_with_warmup,
                "end_date": end_date
            })
            raise
    
        # 모델 로딩 (강화된 에러 처리)
        try:
            print("  - 정식 모델 로딩 중...")
            
            # 호환성 패치 적용 (cuDF/cuML 로드 전에 실행)
            apply_pandas_compatibility_patch()
            apply_sklearn_compatibility_patch()
            
            # cuML 모델 파일 우선 확인, 없으면 기존 모델 파일 확인
            model_file_path = None
            is_cuml_model = False
            
            if os.path.exists(CUML_MODEL_FILE):
                model_file_path = CUML_MODEL_FILE
                is_cuml_model = True
                log_info("ML 모델 로딩 시작 (cuML 앙상블)", context={"model_file": model_file_path})
            elif os.path.exists(MODEL_FILE):
                model_file_path = MODEL_FILE
                is_cuml_model = False
                log_info("ML 모델 로딩 시작 (기존 모델)", context={"model_file": model_file_path})
            else:
                error_msg = f"모델 파일을 찾을 수 없습니다. (cuML: {CUML_MODEL_FILE}, 기존: {MODEL_FILE})"
                log_critical("ML 모델 파일 없음", context={"cuml_file": CUML_MODEL_FILE, "legacy_file": MODEL_FILE})
                raise FileNotFoundError(error_msg)
            
            model_data = joblib.load(model_file_path)
            
            # cuML 앙상블 모델인지 확인
            if is_cuml_model and 'model_type' in model_data and model_data['model_type'] == 'mini_batch_ensemble':
                # cuML 앙상블 모델 처리
                from ml_model_wrapper import EnsembleModelWrapper
                models = model_data['models']
                scaler = model_data['scaler']
                features = model_data['features']
                
                # 앙상블 모델 래퍼 생성
                model = EnsembleModelWrapper(models, scaler)
                
                log_info("ML 모델 로딩 완료 (cuML 앙상블)", context={
                    "model_type": f"cuML 앙상블 ({len(models)}개 모델)",
                    "features_count": len(features),
                    "scaler_type": type(scaler).__name__ if scaler else "None"
                })
            elif is_cuml_model and 'model_type' in model_data and model_data['model_type'] == 'single_model':
                # cuML 단일 모델 처리
                model = model_data['model']
                features = model_data['features']
                scaler = model_data['scaler']
                # imputation_values는 나중에 로드 (필요할 때)
                
                log_info("ML 모델 로딩 완료 (cuML 단일 모델)", context={
                    "model_type": "cuML 단일 모델",
                    "features_count": len(features),
                    "scaler_type": type(scaler).__name__ if scaler else "None"
                })
            else:
                # 기존 모델 구조 (sklearn) 또는 model_type이 없는 경우
                model = model_data['model']
                features = model_data['features']
                scaler = model_data['scaler']
                
                # cuML 모델인지 확인 (타입으로 판단)
                if 'cuml' in str(type(model)).lower() or hasattr(model, 'predict_proba') and 'cuml' in str(type(model).__module__).lower():
                    is_cuml_model = True
                    log_info("ML 모델 로딩 완료 (cuML 모델 - 타입 감지)", context={
                        "model_type": type(model).__name__,
                        "features_count": len(features),
                        "scaler_type": type(scaler).__name__ if scaler else "None"
                    })
                else:
                    is_cuml_model = False
                    log_info("ML 모델 로딩 완료 (sklearn 모델)", context={
                        "model_type": type(model).__name__,
                        "features_count": len(features),
                        "scaler_type": type(scaler).__name__ if scaler else "None"
                    })
            
        except FileNotFoundError as e:
            error_msg = f"모델 파일을 찾을 수 없습니다. train_gpu_main.py를 먼저 실행해주세요."
            log_critical("ML 모델 파일 없음", exception=e, context={"model_file": model_file_path if 'model_file_path' in locals() else "Unknown"})
            raise FileNotFoundError(error_msg)
        except Exception as e:
            log_critical("ML 모델 로딩 실패", exception=e, context={"model_file": model_file_path if 'model_file_path' in locals() else "Unknown"})
            raise
        
        # ML 예측은 일자별 최종 점수 계산 단계에서 필요할 때만 붙이도록 run_detailed_backtest에서 처리합니다.
        # (가중치 0이면 run_detailed_backtest에서 스킵)
        # 전체 데이터에 대한 ML 예측은 제거하고 일별로 처리하도록 변경하여 성능 개선
    
        # 데이터 전처리 (강화된 에러 처리)
        try:
            # 캐시에서 로드한 경우 인덱스가 이미 설정되어 있을 수 있음
            if isinstance(test_data.index, pd.MultiIndex) and 'date' in test_data.index.names:
                # 인덱스가 이미 설정되어 있으면 date 컬럼이 없을 수 있으므로 인덱스에서 가져옴
                if 'date' not in test_data.columns:
                    test_data['date'] = test_data.index.get_level_values('date')
                # 테스트 기간에 맞게 데이터 필터링
                test_data = test_data[(test_data['date'] >= pd.to_datetime(start_date)) & 
                                      (test_data['date'] <= pd.to_datetime(end_date))]
            else:
                # 일반 데이터 로드의 경우
                # 테스트 기간에 맞게 데이터 필터링
                test_data = test_data[(test_data['date'] >= pd.to_datetime(start_date)) & 
                                      (test_data['date'] <= pd.to_datetime(end_date))]
            
            # 로그: 백테스팅용 데이터 상태 확인
            log_info(f"🔍 백테스팅용 데이터: {len(test_data):,}개 행")
            log_info(f"🔍 데이터 날짜 범위: {test_data['date'].min()} ~ {test_data['date'].max()}")
            
            log_info("백테스팅 데이터 전처리 완료", context={
                "filtered_rows": len(test_data),
                "date_range": f"{test_data['date'].min()} ~ {test_data['date'].max()}",
                "test_period": f"{start_date} ~ {end_date}"
            })
            
            # <<< 팩터 점수 계산 루프가 필요 없어짐 >>>
            log_info("  - 팩터 점수는 데이터 로딩 시 이미 계산되었습니다.")
            
            # 캐시에서 로드한 경우 final_score가 없을 수 있으므로 다시 계산 필요
            # final_score는 가중치에 따라 달라지므로 캐시에 저장하지 않음
            if cache_used and 'final_score' not in test_data.columns:
                log_info("  - 캐시 파일에서 로드했으므로 final_score를 다시 계산합니다.")
                # final_score 계산을 위해 run_detailed_backtest에서 처리하도록 함
                # 여기서는 데이터만 준비
            
            # 인덱스가 이미 설정되어 있지 않은 경우에만 설정
            if not isinstance(test_data.index, pd.MultiIndex) or 'date' not in test_data.index.names:
                test_data.set_index(['date', '종목코드'], inplace=True)
                test_data.sort_index(inplace=True)
            
            # 로그: 인덱스 설정 후 상태 확인
            log_info(f"🔍 인덱스 설정 후: {len(test_data):,}개 행")
            log_info(f"🔍 인덱스 날짜 범위: {test_data.index.get_level_values('date').min()} ~ {test_data.index.get_level_values('date').max()}")
            log_info(f"🔍 인덱스 날짜 수: {len(test_data.index.get_level_values('date').unique())}개")
            
            log_info("데이터 인덱스 설정 완료", context={
                "indexed_rows": len(test_data),
                "unique_dates": len(test_data.index.get_level_values('date').unique()),
                "unique_tickers": len(test_data.index.get_level_values('종목코드').unique())
            })
            
        except Exception as e:
            log_critical("데이터 전처리 실패", exception=e, context={
                "data_shape": test_data.shape if 'test_data' in locals() else "unknown"
            })
            raise
        
        # 백테스팅 실행 (강화된 에러 처리)
        try:
            log_info(f"\n3. 최종 백테스팅 시뮬레이션 실행 중... (초기 자본: {initial_capital:,.0f}원)")
            log_info("백테스팅 시뮬레이션 시작", context={
                "initial_capital": initial_capital,
                "data_rows": len(test_data)
            })
            
            backtest_results = run_detailed_backtest(
                test_data, 
                optimal_weights, 
                initial_capital=initial_capital, 
                top_n=top_n,
                max_hold_period=max_hold_period,
                take_profit_pct=take_profit_pct,
                stop_loss_pct=stop_loss_pct,
                transaction_fee_rate=transaction_fee_rate,
                rank_from=rank_from,
                rank_to=rank_to,
                marcap_min_eok=marcap_min_eok,
                marcap_max_eok=marcap_max_eok,
                save_cache=use_cache and not cache_used,
                cache_start_date=backtest_start_date_with_warmup,
                cache_end_date=end_date,
                exclude_bb_gt_1_2=exclude_bb_gt_1_2,
                exclude_rf_lgbm_gap_gt_0_22=exclude_rf_lgbm_gap_gt_0_22,
                exclude_atr_ge=11.0 if exclude_atr_ge_11 else None,
                exclude_kospi_disp_lt_100=exclude_kospi_disp_lt_100,
            )
            
            # 결과에 메타데이터 추가
            backtest_results['transaction_fee_rate'] = transaction_fee_rate
            backtest_results['initial_capital'] = initial_capital
            backtest_results['max_hold_period'] = max_hold_period
            backtest_results['take_profit_pct'] = take_profit_pct
            backtest_results['stop_loss_pct'] = stop_loss_pct
            backtest_results['top_n'] = top_n
            backtest_results['rank_from'] = rank_from
            backtest_results['rank_to'] = rank_to
            backtest_results['marcap_min_eok'] = _parse_marcap_eok(marcap_min_eok)
            backtest_results['marcap_max_eok'] = _parse_marcap_eok(marcap_max_eok)
            backtest_results['buy_universe_rank'] = rank_to
            backtest_results['exclude_bb_gt_1_2'] = bool(exclude_bb_gt_1_2)
            backtest_results['exclude_rf_lgbm_gap_gt_0_22'] = bool(exclude_rf_lgbm_gap_gt_0_22)
            backtest_results['exclude_atr_ge_11'] = bool(exclude_atr_ge_11)
            backtest_results['exclude_kospi_disp_lt_100'] = bool(exclude_kospi_disp_lt_100)
            backtest_results['securities_transaction_tax_rate'] = SECURITIES_TRANSACTION_TAX_RATE
            backtest_results['oos_start_date'] = oos_start_date
            # 캐시 정보 추가
            if cache_used and cache_meta:
                backtest_results['cache_info'] = {
                    'used': True,
                    'start_date': cache_meta.get('start_date'),
                    'end_date': cache_meta.get('end_date'),
                    'created_at': cache_meta.get('created_at')
                }
            else:
                backtest_results['cache_info'] = {
                    'used': False,
                    'start_date': None,
                    'end_date': None,
                    'created_at': None
                }
            
            log_info("백테스팅 시뮬레이션 완료", context={
                "final_asset": backtest_results.get('final_asset', 0),
                "total_return": backtest_results.get('total_return', 0),
                "trade_count": len(backtest_results.get('trade_log', []))
            })
            
        except Exception as e:
            log_critical("백테스팅 시뮬레이션 실패", exception=e, context={
                "initial_capital": initial_capital,
                "data_rows": len(test_data)
            })
            raise
        
        # JSON 리포트 생성 (강화된 에러 처리)
        try:
            log_info("\n4. JSON 리포트 생성 중...")
            json_report_path = str(path_manager.data_dir / 'backtest_report.json')
            log_info("JSON 리포트 생성 시작", context={"report_file": json_report_path})
            
            create_json_report(
                backtest_results,
                output_path=json_report_path,
                oos_start_date=oos_start_date,
            )
            
            log_info("JSON 리포트 생성 완료", context={"report_file": json_report_path})
            
        except Exception as e:
            log_critical("JSON 리포트 생성 실패", exception=e, context={"report_file": json_report_path if 'json_report_path' in locals() else "Unknown"})
            # 리포트 생성 실패해도 백테스팅 결과는 반환
            log_warning(f"\n⚠️ JSON 리포트 생성에 실패했습니다: {e}")
        
        log_info(f"\n✅ 백테스팅 완료. JSON 리포트 파일이 생성되었습니다.")
        
        # 로거 종료 (선택적)
        if shutdown_logger_after:
            try:
                shutdown_logger()
            except Exception:
                pass
        
        # 백테스팅 결과 반환
        return backtest_results
            
    except Exception as e:
        log_critical("최종 백테스팅 실행 중 치명적 에러", exception=e)
        # 로거 종료 (선택적)
        if shutdown_logger_after:
            try:
                shutdown_logger()
            except Exception:
                pass
        raise

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Stock trading strategy backtest.')
    parser.add_argument('--capital', type=int, default=10000000, help='Initial capital')
    parser.add_argument('--max-hold', type=int, default=15, help='Maximum holding period in days')
    parser.add_argument('--take-profit', type=float, default=5.0, help='Take profit percentage')
    parser.add_argument('--stop-loss', type=float, default=3.0, help='Stop loss percentage')
    parser.add_argument('--top-n', type=int, default=5, help='Number of stocks to buy')
    parser.add_argument('--rank-from', type=int, default=1, help='First score rank eligible to buy')
    parser.add_argument('--rank-to', type=int, default=15, help='Last score rank eligible to buy')
    parser.add_argument('--marcap-min', type=float, default=1000, help='Min market cap in 억. 0 means no floor')
    parser.add_argument('--marcap-max', type=float, default=None, help='Max market cap in 억. Omit or 0 means no cap')
    parser.add_argument('--fee', type=float, default=0.015, help='Transaction fee rate (e.g., 0.015 for 0.015%%)')
    parser.add_argument('--start-date', type=str, default=None, help='Test start date (YYYY-MM-DD format, default: 1 year ago)')
    parser.add_argument('--end-date', type=str, default=None, help='Test end date (YYYY-MM-DD format, default: today)')
    parser.add_argument('--use-cache', action='store_true', help='Use cache for backtesting (load/save cache file)')
    parser.add_argument('--oos-start', type=str, default=None, help='OOS start date YYYY-MM-DD (default: model metadata train_end_date)')
    parser.add_argument('--exclude-bb-gt-12', dest='exclude_bb_gt_1_2', action='store_true',
                        help='Exclude buys with BB_Position > 1.2 (default: on)')
    parser.add_argument('--no-exclude-bb-gt-12', dest='exclude_bb_gt_1_2', action='store_false',
                        help='Do not exclude BB_Position > 1.2')
    parser.add_argument('--exclude-rf-lgbm-gap-gt-022', dest='exclude_rf_lgbm_gap_gt_0_22', action='store_true',
                        help='Exclude buys when RF-LGBM gap > 0.22 (default: on)')
    parser.add_argument('--no-exclude-rf-lgbm-gap-gt-022', dest='exclude_rf_lgbm_gap_gt_0_22', action='store_false',
                        help='Do not exclude RF-LGBM gap > 0.22')
    parser.add_argument('--exclude-atr-ge-11', dest='exclude_atr_ge_11', action='store_true',
                        help='Exclude buys when ATRr_20 >= 11 (default: on)')
    parser.add_argument('--no-exclude-atr-ge-11', dest='exclude_atr_ge_11', action='store_false',
                        help='Do not exclude ATRr_20 >= 11')
    parser.add_argument('--exclude-kospi-disp-lt-100', dest='exclude_kospi_disp_lt_100', action='store_true',
                        help='Skip new buys when KOSPI_disparity_20 < 100 AND KOSPI_MA20_Slope < 0.15 (default: off)')
    parser.add_argument('--no-exclude-kospi-disp-lt-100', dest='exclude_kospi_disp_lt_100', action='store_false',
                        help='Do not skip by KOSPI_disp<100 & slope<0.15')
    parser.set_defaults(exclude_bb_gt_1_2=True, exclude_rf_lgbm_gap_gt_0_22=True, exclude_atr_ge_11=True,
                        exclude_kospi_disp_lt_100=False)
    args = parser.parse_args()

    if args.capital <= 0:
        print("Error: Capital must be a positive number.")
    elif args.rank_from < 1 or args.rank_to < args.rank_from:
        print("Error: rank range must be rank-from >= 1 and rank-to >= rank-from.")
    else:
        run_final_backtest(
            initial_capital=args.capital, 
            max_hold_period=args.max_hold, 
            take_profit_pct=args.take_profit, 
            stop_loss_pct=args.stop_loss, 
            top_n=args.top_n,
            transaction_fee_rate=args.fee,
            rank_from=args.rank_from,
            rank_to=args.rank_to,
            marcap_min_eok=args.marcap_min,
            marcap_max_eok=args.marcap_max,
            start_date=args.start_date,
            end_date=args.end_date,
            use_cache=args.use_cache,
            oos_start_date=args.oos_start,
            exclude_bb_gt_1_2=args.exclude_bb_gt_1_2,
            exclude_rf_lgbm_gap_gt_0_22=args.exclude_rf_lgbm_gap_gt_0_22,
            exclude_atr_ge_11=args.exclude_atr_ge_11,
            exclude_kospi_disp_lt_100=args.exclude_kospi_disp_lt_100,
        )


"""
src/utils/chart_labeler.py
──────────────────────────
캔들 PNG 렌더링 + (팀 LSTM 라벨 join) + 데이터셋 빌드.

[변경] 이전: CNN 자체 Triple Barrier(+15%/-3.5%, 20일) 로 라벨 직접 계산
       이후: 팀(LSTM) 라벨 파일(B_outcome / Chandelier)을 (종목, 날짜)로 join.
            → 세 모델이 "동일한 타깃(익절 여부)"을 예측하도록 통일.

라벨 규칙 (팀과 동일):
  - 입력 X : dt-59 ~ dt (60개, dt 포함)  ← 차트 윈도우는 그대로
  - 라벨 y : 팀 라벨 파일에서 (config.LABEL_JOIN_KEY) == 차트 끝날(dt) 인 행을 찾아
             label_binary = 1 if B_outcome == 1 else 0
             (B_outcome 가 NA 인 날 = 신호 없음/미해결 → 샘플에서 제외)

사후 분석용 차트 패턴 검출은 그대로 유지 (src.utils.patterns 사용).
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D

from config import (
    SEQ_LEN, IMG_SIZE, INCLUDE_VOLUME, CHART_DIR,
    LABELS_DIR, LABEL_JOIN_KEY, TARGET_PATTERNS,
    YT_GROUP1_COLUMNS, YT_GROUP2_COLUMNS,
)
from src.utils.patterns import detect_pattern, detect_pattern_flags  # 사후 분석 + late-fusion 피처
from src.utils.youtuber import detect_youtuber_flags  # 유튜버(단테) 연속 지표 (패키지)


# ═══════════════════════════════════════════════════════════════
# 1. 캔들차트 렌더링
# ═══════════════════════════════════════════════════════════════
def render_candlestick(df_window, out_path, img_size=IMG_SIZE,
                       include_volume=INCLUDE_VOLUME, dpi=100):
    """60일 캔들 + 거래량 차트 PNG로 저장."""
    fig_size = img_size / dpi
    fig = plt.figure(figsize=(fig_size, fig_size), dpi=dpi)
    if include_volume:
        ax_price = fig.add_axes([0, 0.25, 1, 0.75])
        ax_vol = fig.add_axes([0, 0, 1, 0.25], sharex=ax_price)
    else:
        ax_price = fig.add_axes([0, 0, 1, 1])
        ax_vol = None

    n = len(df_window)
    width = 0.6
    for i, (_, row) in enumerate(df_window.iterrows()):
        o, h, l, c = row["open"], row["high"], row["low"], row["close"]
        color = "#26a69a" if c >= o else "#ef5350"
        ax_price.add_line(Line2D([i, i], [l, h], color=color, linewidth=0.8))
        body_low, body_h = min(o, c), abs(c - o)
        if body_h == 0:
            ax_price.add_line(Line2D([i - width/2, i + width/2], [c, c],
                                     color=color, linewidth=1))
        else:
            ax_price.add_patch(Rectangle((i - width/2, body_low), width, body_h,
                                         facecolor=color, edgecolor=color))

    ax_price.set_xlim(-1, n)
    pmin, pmax = df_window["low"].min(), df_window["high"].max()
    pad = (pmax - pmin) * 0.05
    ax_price.set_ylim(pmin - pad, pmax + pad)
    ax_price.axis("off")

    if ax_vol is not None:
        colors = ["#26a69a" if c >= o else "#ef5350"
                  for o, c in zip(df_window["open"], df_window["close"])]
        ax_vol.bar(range(n), df_window["volume"], color=colors, width=width)
        ax_vol.set_xlim(-1, n)
        ax_vol.axis("off")

    fig.patch.set_facecolor("white")
    fig.savefig(out_path, dpi=dpi, facecolor="white")
    plt.close(fig)


# ═══════════════════════════════════════════════════════════════
# 2. 팀(LSTM) 라벨 파일 로드 → {날짜: (label_bin, B_return, B_holding_days)}
# ═══════════════════════════════════════════════════════════════
def load_team_label_lut(stk_cd, labels_dir=LABELS_DIR, join_key=LABEL_JOIN_KEY):
    """
    종목 1개의 팀 라벨 파일을 읽어 날짜 → 라벨 lookup 딕셔너리로 변환.

    팀 라벨 파일 컬럼(중요): dt, entry_dt, B_outcome, B_return, B_holding_days
        B_outcome: +1 = 익절(Chandelier tp2), -1 = 손절, 0 = 미도달, NA = 신호없음/미해결

    Returns:
        dict { pd.Timestamp(정규화) : (label_bin:int, realized_ret:float, hit_offset:int) }
        파일이 없으면 None
    """
    # parquet 우선, 없으면 csv
    path = None
    for ext in (".parquet", ".csv"):
        cand = labels_dir / f"{stk_cd}{ext}"
        if cand.exists():
            path = cand
            break
    if path is None:
        return None

    if path.suffix == ".parquet":
        lab = pd.read_parquet(path)
    else:
        lab = pd.read_csv(path)

    if join_key not in lab.columns or "B_outcome" not in lab.columns:
        return None

    lab = lab.copy()
    lab[join_key] = pd.to_datetime(lab[join_key])

    # B_outcome 이 NA 인 행(신호 없음/미해결)은 라벨이 없으므로 제외
    lab = lab[lab["B_outcome"].notna()].copy()
    if len(lab) == 0:
        return None

    # 팀과 동일한 이진 라벨 정의: +1 → 1, 그 외(-1, 0) → 0
    label_bin = (lab["B_outcome"].astype(int) == 1).astype(int)

    # 부가 정보(내부 분석용) — 없으면 0 으로 채움
    bret = lab["B_return"] if "B_return" in lab.columns else pd.Series(0.0, index=lab.index)
    bdays = lab["B_holding_days"] if "B_holding_days" in lab.columns else pd.Series(0, index=lab.index)

    lut = {}
    for key_dt, lb, br, bh in zip(lab[join_key], label_bin, bret, bdays):
        k = pd.Timestamp(key_dt).normalize()
        ret = float(br) if pd.notna(br) and np.isfinite(br) else 0.0
        days = int(bh) if pd.notna(bh) and np.isfinite(bh) else 0
        lut[k] = (int(lb), ret, days)
    return lut


# ═══════════════════════════════════════════════════════════════
# 3. 데이터셋 빌드 (종목 1개)
# ═══════════════════════════════════════════════════════════════
def build_chart_dataset(df, stk_cd, out_dir=CHART_DIR, stride=1,
                        seq_len=SEQ_LEN):
    """
    종목 1개에 대해 PNG + 메타 생성. 라벨은 팀 라벨 파일에서 join.

    Args:
        df: 시계열 (columns: date, open, high, low, close, volume)
        stk_cd: 6자리 종목코드

    Returns:
        DataFrame [stk_cd, dt, filename, pattern, label_bin, realized_ret, hit_offset]
        팀 라벨 파일이 없으면 빈 DataFrame
    """
    df = df.reset_index(drop=True)

    # 팀 라벨 lookup 로드 (종목당 1회)
    label_lut = load_team_label_lut(stk_cd)
    if label_lut is None:
        # 라벨 파일이 없는 종목은 학습에 못 씀 → 빈 메타 반환
        return pd.DataFrame(columns=[
            "stk_cd", "dt", "filename", "pattern",
            "label_bin", "realized_ret", "hit_offset",
        ] + [f"flag_{p}" for p in TARGET_PATTERNS]
          + YT_GROUP1_COLUMNS + YT_GROUP2_COLUMNS)

    stock_dir = out_dir / stk_cd
    stock_dir.mkdir(parents=True, exist_ok=True)

    records = []
    n = len(df)

    # dt-59 ~ dt 윈도우가 만들어지는 모든 날 순회 (끝 holding_period 예약 불필요:
    #  라벨 존재 여부로만 샘플을 결정하므로)
    for dt_idx in range(seq_len - 1, n, stride):
        dt = df.iloc[dt_idx]["date"]
        key = pd.Timestamp(dt).normalize()

        # 1) 팀 라벨 lookup — 해당 날짜에 라벨이 없으면 skip
        if key not in label_lut:
            continue
        label_bin, realized_ret, hit_offset = label_lut[key]

        # 2) 윈도우 (dt 포함, 60개)
        window_df = df.iloc[dt_idx - seq_len + 1: dt_idx + 1]

        # 3) PNG 렌더링 (이미 있으면 재사용 → 재실행 시 렌더링 안 함 = 메모리 누수 회피)
        dt_str = pd.Timestamp(dt).strftime("%Y%m%d")
        fname = f"{stk_cd}_{dt_str}.png"
        fpath = stock_dir / fname
        if not fpath.exists():
            render_candlestick(window_df, fpath)

        # 4) 사후 분석용: 단일 패턴명 (라벨에 영향 X)
        pattern = detect_pattern(window_df["close"].values)
        # 4b) late-fusion 입력용: 멀티-핫 패턴 플래그 (TARGET_PATTERNS 각각 0/1)
        flags = detect_pattern_flags(window_df["close"].values)
        # 4c) 유튜버(단테) 플래그 — df 전체 + dt_idx 사용(장기 이평 필요, 과거만 참조)
        yt_flags = detect_youtuber_flags(df, dt_idx)

        rec = {
            "stk_cd": stk_cd,
            "dt": dt,
            "filename": str(fpath.relative_to(out_dir)),
            "pattern": pattern,
            "label_bin": label_bin,
            "realized_ret": realized_ret,
            "hit_offset": hit_offset,
        }
        # flag_<패턴> 컬럼 추가 (CNN 부가 입력으로 사용)
        for name in TARGET_PATTERNS:
            rec[f"flag_{name}"] = flags.get(name, 0)
        # yt_* 컬럼 추가 (유튜버 피처)
        for name in (YT_GROUP1_COLUMNS + YT_GROUP2_COLUMNS):
            rec[name] = yt_flags.get(name, 0)
        records.append(rec)

    return pd.DataFrame(records)


# ═══════════════════════════════════════════════════════════════
# 4. 호환용 헬퍼 (학습 코드 변경 최소화)
# ═══════════════════════════════════════════════════════════════
def get_label_mapping():
    """학습 코드에서 num_classes 가져갈 때 사용."""
    return {0: 0, 1: 1}, 2  # 이진 분류
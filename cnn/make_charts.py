"""
make_charts.py (병렬 + 메모리 최적화 + 워커 재활용 버전)
─────────────────────────────────────────────────────
2-D CNN 학습용 캔들차트 PNG + Triple Barrier 메타 생성.

[변경 이력]
v1: 단일 코어 순차 처리 (16시간)
v2: 6코어 병렬 처리 (3시간) — 그러나 메인 프로세스에 메타 누적 → RAM 24GB 포화
v3: Streaming Aggregation — 메타를 디스크로 spill → 메인 메모리 안정
    그러나 워커 내부에 누수 발견 (matplotlib/PIL/scipy 캐시 누적)
    워커가 종목을 처리할수록 메모리 2GB → 5GB → ... 단조 증가
v4: maxtasksperchild + 명시적 GC ← 현재
    워커가 N종목 처리하면 자동 재시작 → 누수 초기화
    각 종목 처리 후 명시적으로 가비지 컬렉션 호출

[적용된 알고리즘/패턴]

1. Producer-Consumer Pattern (생산자-소비자)
   - 워커(생산자)가 종목을 처리하고, 메인(소비자)이 결과를 모음
   - multiprocessing.Pool로 구현

2. Streaming Aggregation (스트리밍 집계)
   - 결과를 메모리에 모두 쌓지 않고, 만들어지는 즉시 디스크에 흘려보냄
   - 메모리 사용량을 "처리 종목 수"와 무관하게 일정 수준으로 유지

3. Spill-to-Disk Pattern (Hadoop/Spark의 핵심 패턴)
   - 메모리에 다 못 들어가는 데이터를 디스크로 흘려보내고, 마지막에 합침
   - 우리는 종목별로 tmp_per_stock/<종목>.csv에 spill

4. Incremental CSV Append (점진적 CSV 추가)
   - pd.concat([df1, df2, ..., dfN])는 N개 DataFrame을 동시에 메모리에 올림
   - 대신 한 번에 하나씩 read_csv → to_csv(mode='a')로 이어 붙임

5. Worker Recycling (워커 재활용) — v4 신규
   - multiprocessing.Pool의 maxtasksperchild 옵션 사용
   - 워커가 N개 작업 처리 후 자동으로 종료되고 새 워커가 생성됨
   - 워커 내부의 라이브러리 캐시(matplotlib, PIL, scipy 등) 누적을 강제 초기화
   - 원조: Apache mod_wsgi, Celery 등의 장기 실행 프로세스에서 표준 기법

6. Explicit Garbage Collection — v4 신규
   - 각 종목 처리 후 gc.collect() 명시 호출
   - matplotlib figure 핸들, PIL Image 객체 등의 cyclic reference를 즉시 정리

7. spawn Start Method
   - 자식 프로세스를 부모 메모리 복사 없이 새로 시작 (fork와 반대)
   - macOS 권장 사항 + 메모리 효율적

[메모리 사용량 진화]
v2: O(N)        — 종목 수에 비례 → 269종목에서 24GB 포화
v3: O(W·t)      — 워커당 누적 누수, 시간 지나면 폭증 (2GB → 5GB)
v4: O(W·k)      — 워커당 최대 k종목 분량, k 도달 시 초기화 (안정적 2-3GB 유지)

실행:
    python make_charts.py
"""

import os
import gc                     # v4: 명시적 가비지 컬렉션용
import time
import shutil
import multiprocessing as mp
from pathlib import Path

import pandas as pd

from config import CHART_DIR, RAW_DIR, META_DIR
from src.chart_data_loader import load_used_tickers, load_parquet
from src.utils.chart_labeler import build_chart_dataset


# ═══════════════════════════════════════════════════════════════
# 설정
# ═══════════════════════════════════════════════════════════════

# 병렬 워커 수
# M4 Pro 12코어: 2가 안정. 메모리 여유 있으면 4까지.
NUM_WORKERS = 2

# v4 핵심: 워커당 최대 작업 수
# 워커가 이 개수만큼 종목 처리하면 자동 종료되고 새 워커로 교체됨.
# 이렇게 하면 워커 내부 누수가 주기적으로 초기화됨.
# 너무 작으면 워커 시작/종료 오버헤드 큼, 너무 크면 누수 누적.
# 권장: 5~15. 우리는 누수가 빠르게 진행되므로 5 사용.
MAX_TASKS_PER_CHILD = 5

# 임시 메타 저장 폴더 (Spill-to-Disk 위치)
TMP_META_DIR = META_DIR / "tmp_per_stock"


def format_time(seconds):
    if seconds < 60:
        return f"{int(seconds)}초"
    if seconds < 3600:
        m, s = divmod(int(seconds), 60)
        return f"{m}분 {s}초"
    h, rest = divmod(int(seconds), 3600)
    m = rest // 60
    return f"{h}시간 {m}분"


# ═══════════════════════════════════════════════════════════════
# 워커 함수 (각 워커 프로세스에서 실행)
# ═══════════════════════════════════════════════════════════════
def process_one_stock(args):
    """
    워커 함수: 종목 1개 처리.

    [반환값]
    가벼운 dict만 반환 (DataFrame 통째로는 절대 반환 안 함).
    meta는 즉시 디스크에 저장하고 메모리에서 해제.

    [v4 추가]
    함수 끝에 gc.collect() 호출 - matplotlib figure, PIL Image 등의
    cyclic reference를 명시적으로 정리. multiprocessing 환경에서
    GC가 게으르게 동작하는 문제를 회피.
    """
    stk_cd, pq_path_str = args
    pq_path = Path(pq_path_str)

    try:
        # 1) parquet 로드 + 정제 (tradeable 필터, 기간 필터)
        df = load_parquet(pq_path)
        if df is None:
            return {"stk_cd": stk_cd, "status": "skip", "reason": "정제 후 짧음"}

        # 2) PNG 렌더링 + Triple Barrier 라벨링 + 패턴 검출
        meta = build_chart_dataset(df, stk_cd, stride=1)
        if len(meta) == 0:
            return {"stk_cd": stk_cd, "status": "skip", "reason": "메타 0"}

        # 3) Spill-to-Disk: 즉시 임시 CSV로 저장
        tmp_csv = TMP_META_DIR / f"{stk_cd}.csv"
        meta.to_csv(tmp_csv, index=False)

        # 4) 통계 정보만 가볍게 반환
        result = {
            "stk_cd": stk_cd,
            "status": "ok",
            "n_samples": len(meta),
            "n_tp": int((meta["label_bin"] == 1).sum()),
            "csv_path": str(tmp_csv),
        }

        # 5) v4: 종목 처리 후 큰 객체들 명시적으로 삭제
        del df
        del meta

        # 6) v4: 가비지 컬렉션 강제 호출
        # matplotlib backend가 들고 있는 figure 캐시,
        # PIL Image 핸들, scipy 임시 배열 등을 즉시 회수
        gc.collect()

        return result

    except Exception as e:
        gc.collect()  # 에러 시에도 정리
        return {"stk_cd": stk_cd, "status": "fail", "reason": str(e)}


# ═══════════════════════════════════════════════════════════════
# 메인 함수
# ═══════════════════════════════════════════════════════════════
def main():
    print("=" * 60)
    print(f"차트 PNG + Triple Barrier 메타 생성")
    print(f"  버전:        v4 (Streaming + Worker Recycling)")
    print(f"  워커 수:     {NUM_WORKERS}")
    print(f"  재활용 주기: {MAX_TASKS_PER_CHILD}종목/워커")
    print("=" * 60)
    print(f"종목 리스트: {RAW_DIR}/used_tickers.csv")
    print(f"데이터:      {RAW_DIR}/stocks/*.parquet")
    print(f"출력 PNG:    {CHART_DIR}")
    print(f"출력 메타:   {META_DIR}/labels_all.csv")
    print(f"임시 메타:   {TMP_META_DIR}/  (작업 후 자동 삭제)")
    print()

    # 임시 폴더 준비
    TMP_META_DIR.mkdir(parents=True, exist_ok=True)

    # ───────────────────────────────────────────────────────────
    # 1. 종목 매칭
    # ───────────────────────────────────────────────────────────
    used_codes = load_used_tickers()
    stocks_dir = RAW_DIR / "stocks"
    all_parquets = sorted(stocks_dir.glob("*.parquet"))

    parquet_map = {}
    for pq in all_parquets:
        stem = pq.stem
        code = stem.zfill(6) if stem.isdigit() else stem
        parquet_map[code] = pq

    targets = [(code, str(parquet_map[code])) for code in used_codes
               if code in parquet_map]

    print(f"[종목 매칭] {len(targets)} / {len(used_codes)}")
    print()

    # ───────────────────────────────────────────────────────────
    # 2. 병렬 실행
    # ───────────────────────────────────────────────────────────
    start_time = time.time()
    summaries = []

    # v4 핵심: maxtasksperchild로 워커 재활용
    # 워커가 MAX_TASKS_PER_CHILD개 종목 처리하면 자동 종료되고 새로 만들어짐
    # -> 워커 내부의 라이브러리 캐시 누수가 주기적으로 초기화됨
    with mp.Pool(NUM_WORKERS, maxtasksperchild=MAX_TASKS_PER_CHILD) as pool:
        for i, result in enumerate(pool.imap_unordered(process_one_stock, targets), 1):
            elapsed = time.time() - start_time
            remaining = len(targets) - i

            if i > 0 and elapsed > 0:
                speed = i / elapsed
                eta_str = format_time(remaining / speed) if speed > 0 else "??"
            else:
                eta_str = "??"

            status = result.get("status", "?")
            stk_cd = result.get("stk_cd", "?")

            if status == "ok":
                print(f"[{i}/{len(targets)}] {stk_cd}: OK "
                      f"{result['n_samples']:,}samples ({result['n_tp']} TP) | "
                      f"ETA {eta_str}")
            else:
                print(f"[{i}/{len(targets)}] {stk_cd}: SKIP/FAIL {result.get('reason', '?')}")

            summaries.append(result)

    total_elapsed = time.time() - start_time
    print(f"\n[병렬 처리 완료] 소요 시간: {format_time(total_elapsed)}")

    # ───────────────────────────────────────────────────────────
    # 3. 메타 통합 (Incremental CSV Append)
    # ───────────────────────────────────────────────────────────
    # 디스크의 tmp_per_stock/*.csv를 한 번에 하나씩 읽어서 이어 붙임
    # pd.concat을 안 쓰는 이유: concat은 N개 DataFrame을 동시에 메모리에 올림
    # 우리는 항상 "현재 1개"만 메모리에 두고 끝나면 즉시 버림
    print(f"\n[메타 통합 중...]")
    tmp_csvs = sorted(TMP_META_DIR.glob("*.csv"))

    if not tmp_csvs:
        print("처리된 종목 0개")
        return

    meta_path = META_DIR / "labels_all.csv"
    if meta_path.exists():
        meta_path.unlink()

    first = True
    total_rows = 0
    for csv_path in tmp_csvs:
        chunk = pd.read_csv(csv_path)              # 종목 1개만 메모리에 올림
        chunk.to_csv(meta_path,
                     mode='w' if first else 'a',    # 첫 번째만 write, 나머지는 append
                     header=first,                  # 첫 번째만 헤더 작성
                     index=False)
        total_rows += len(chunk)
        first = False
        del chunk                                   # 즉시 메모리에서 해제
        gc.collect()                                # GC 명시 호출

    # ───────────────────────────────────────────────────────────
    # 4. 최종 정렬 (한 번만 전체 로드)
    # ───────────────────────────────────────────────────────────
    # 시간순 정렬은 전체 데이터를 한 번에 봐야 함
    # 다만 이 시점에는 메타만 있고 워커들도 종료 상태라 메모리 여유 있음
    print(f"[최종 정렬]")
    meta = pd.read_csv(meta_path)
    meta["dt"] = pd.to_datetime(meta["dt"])
    meta["stk_cd"] = meta["stk_cd"].astype(str).str.zfill(6)
    meta = meta.sort_values(["dt", "stk_cd"]).reset_index(drop=True)
    meta.to_csv(meta_path, index=False)

    # ───────────────────────────────────────────────────────────
    # 5. 임시 폴더 정리
    # ───────────────────────────────────────────────────────────
    shutil.rmtree(TMP_META_DIR)
    print(f"[임시 파일 정리 완료]")

    # ───────────────────────────────────────────────────────────
    # 6. 결과 요약
    # ───────────────────────────────────────────────────────────
    ok_count = sum(1 for r in summaries if r["status"] == "ok")
    skip_count = sum(1 for r in summaries if r["status"] == "skip")
    fail_count = sum(1 for r in summaries if r["status"] == "fail")

    print(f"\n{'=' * 60}")
    print(f"완료")
    print(f"{'=' * 60}")
    print(f"  처리 성공:   {ok_count} / {len(targets)} 종목")
    print(f"  스킵:        {skip_count}")
    print(f"  실패:        {fail_count}")
    print(f"  전체 샘플:   {len(meta):,}")
    print(f"  TP hit (1):  {(meta['label_bin']==1).sum():,} "
          f"({(meta['label_bin']==1).mean()*100:.1f}%)")
    print(f"  SL/만기 (0): {(meta['label_bin']==0).sum():,}")
    print(f"  소요 시간:   {format_time(total_elapsed)}")
    print(f"  메타 파일:   {meta_path}")
    print()
    print(f"다음 단계: python main.py")


if __name__ == "__main__":
    # macOS multiprocessing 안전 시작 방법
    # 'spawn': 자식 프로세스를 부모 메모리 복사 없이 새로 시작
    # 'fork'와 달리 부모의 메모리 상태를 복사하지 않아 메모리 효율적
    # Python 3.8+의 macOS 기본값이기도 함
    mp.set_start_method("spawn", force=True)
    main()
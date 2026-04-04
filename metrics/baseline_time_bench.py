import torch
import time
import numpy as np
from PIL import Image
from transformers import AutoModelForVision2Seq, AutoProcessor

# 1. 내 모델 경로 설정 (체크포인트가 저장된 로컬 폴더 경로)
CUSTOM_MODEL_PATH = "/home/aisl/Desktop/OpenVLA_MTP_impl/runs/best/" 

DEVICE = "cuda"
DTYPE = torch.bfloat16
WARMUP_STEPS = 15  # CUDA 커널 및 메모리 안정화를 위해 조금 더 늘림
MEASURE_STEPS = 50 

def run_custom_benchmark():
    print(f"🚀 로컬 모델 로드 중: {CUSTOM_MODEL_PATH}")
    
    # 프로세서와 모델 로드 (trust_remote_code=True 필수)
    processor = AutoProcessor.from_pretrained(CUSTOM_MODEL_PATH, trust_remote_code=True)
    model = AutoModelForVision2Seq.from_pretrained(
        CUSTOM_MODEL_PATH, 
        torch_dtype=DTYPE, 
        low_cpu_mem_usage=True, 
        trust_remote_code=True
    ).to(DEVICE).eval()

    # 테스트용 더미 데이터 (데이터셋 수집 시와 동일한 포맷)
    image = Image.fromarray(np.zeros((256, 256, 3), dtype=np.uint8))
    prompt = "In: What action should the robot take to lift blue sphere up\nOut: "
    inputs = processor(prompt, image).to(DEVICE, dtype=DTYPE)

    def measure_latency():
        # 🟢 GPU 동기화: 이전 작업 종료 대기
        torch.cuda.synchronize()
        start = time.perf_counter()

        with torch.inference_mode():
            _ = model.generate(
                **inputs,
                max_new_tokens=7,      # 1개 액션 (7개 토큰) 생성
                use_cache=True,       # 🚨 No KV Cache 강제
                do_sample=False,
                pad_token_id=model.config.pad_token_id
            )

        # 🔴 GPU 동기화: 현재 추론 종료 대기 (이게 없으면 CPU 시간만 잽니다)
        torch.cuda.synchronize()
        return time.perf_counter() - start

    # --- 벤치마크 실행 ---
    print(f"🔥 워밍업 시작 ({WARMUP_STEPS}회)...")
    for _ in range(WARMUP_STEPS):
        _ = measure_latency()

    print(f"⏱️ 실제 측정 시작 ({MEASURE_STEPS}회)...")
    latencies = []
    for i in range(MEASURE_STEPS):
        lat = measure_latency()
        latencies.append(lat)
        if (i+1) % 10 == 0:
            print(f"  [{i+1}/{MEASURE_STEPS}] 완료...")

    # --- 결과 통계 ---
    lats_ms = np.array(latencies) * 1000
    print("\n" + "="*50)
    print(f"📋 [No KV Cache] 추론 성능 결과 (RTX 5080)")
    print("-"*50)
    print(f"  - 평균 지연 시간: {np.mean(lats_ms):.2f} ms")
    print(f"  - 표준 편차:     {np.std(lats_ms):.2f} ms")
    print(f"  - P95 (최악):    {np.percentile(lats_ms, 95):.2f} ms") # RTSS 논문 핵심 지표
    print(f"  - 처리량(FPS):   {1000 / np.mean(lats_ms):.2f} Hz")
    print("="*50)

if __name__ == "__main__":
    run_custom_benchmark()

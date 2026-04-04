# ==========================================
# 학습데이터 생성 파일.
# isaac-sim 시뮬레이터 설치 후 그 내부에 python.sh 파일로 위 코드 실행. -> ./python.sh data_factory.py
# 
# 실행하기 위해 아래의 추가 모듈 설치가 필요하다.
# ./python.sh -m pip install tensorflow tensorflow_datasets tensorflow_hub apache_beam matplotlib plotly wandb mlcroissant
# ./python.sh -m pip install "setuptools<70.0.0"
# 그 이외에 추가 모듈 설치가 필요할 수 있다.
# ==========================================
from isaacsim import SimulationApp
simulation_app = SimulationApp({"headless": False})

import numpy as np
import random
import os
from pxr import UsdGeom, Gf, UsdLux
from omni.isaac.core import World
from omni.isaac.core.objects import DynamicCuboid, DynamicCylinder, DynamicSphere, FixedCuboid
from omni.isaac.sensor import Camera
from omni.isaac.franka import Franka
from omni.isaac.franka.controllers import RMPFlowController
from omni.isaac.core.utils.rotations import lookat_to_quatf, euler_angles_to_quat
from omni.isaac.core.utils.types import ArticulationAction
import omni.kit.viewport.utility
import omni.usd
import time

# ==========================================
# 하이퍼파라미터
# ==========================================
NUM_EPISODES = 1350
CHUNK_SIZE   = 100
PHYSICS_HZ   = 120.0
SAVE_DIR        = "./mtp_dataset_v4"
PHYSICS_SUBSTEPS   = 1     # render 1번당 physics 1번
RECORD_INTERVAL    = 24   # 120Hz / 5Hz = 24물리스텝마다 1번 record
_phys_step      = 0    # count=True 구간에서만 증가하는 스텝 카운터
os.makedirs(SAVE_DIR, exist_ok=True)

COLORS = {
    "red":   np.array([1.0, 0.0, 0.0]),
    "blue":  np.array([0.0, 0.0, 1.0]),
    "green": np.array([0.0, 1.0, 0.0]),
}
SHAPES = ["cube", "cylinder", "sphere"]

TASKS = [
    "put ? in the bin",
    "stack ? on the block",
    "lift ? up",
]

TABLE_Z = 0.20
BIN_H   = 0.10
BLOCK_H = 0.06

BIN_BASE_X,   BIN_BASE_Y   =  0.54,  0.30
BLOCK_BASE_X, BLOCK_BASE_Y =  0.54, -0.30
STRUCT_JITTER = 0.05

OBJ_X_MIN, OBJ_X_MAX =  0.36, 0.44
OBJ_Y_MIN, OBJ_Y_MAX = -0.08, 0.08
OBJ_MIN_DIST_FROM_STRUCT = 0.18

LIFT_HEIGHT = 0.62

# ==========================================
# 파지 상수
# ==========================================
GRASP_OFFSET_Z   = 0.002
PRE_GRASP_HEIGHT = 0.12
SAFE_HEIGHT      = 0.52
PLACE_HOVER      = 0.08

# ==========================================
# 월드 초기화
# ==========================================
world = World(physics_dt=1.0 / PHYSICS_HZ, rendering_dt=1.0 / 60.0)
world.scene.add_default_ground_plane()

world.scene.add(FixedCuboid(
    "/World/Table", "table",
    position=np.array([0.5, 0.0, TABLE_Z / 2]),
    scale=np.array([0.6, 1.0, TABLE_Z]),
    color=np.array([0.5, 0.5, 0.5]),
))

franka = world.scene.add(Franka("/World/Franka", "my_franka"))

world.reset()

stage = omni.usd.get_context().get_stage()

if not stage.GetPrimAtPath("/World/DomeLight"):
    light = UsdLux.DomeLight.Define(stage, "/World/DomeLight")
    light.GetIntensityAttr().Set(2000.0)

if not stage.GetPrimAtPath("/World/DomeLight_02"):
    light02 = UsdLux.DomeLight.Define(stage, "/World/DomeLight_02")
    light02.GetIntensityAttr().Set(1000.0)
    light02.GetColorAttr().Set(Gf.Vec3f(0.9, 0.9, 1.0))

camera = Camera("/World/Camera", resolution=(224, 224))
world.reset()
camera.initialize()

STABLE_ORI = euler_angles_to_quat(np.array([np.pi - 0.05, 0.05, 0.0]))
HOME_POS    = np.array([0.45, 0.0, SAFE_HEIGHT], dtype=np.float64)  # 홈 위치

# ==========================================
# 그리퍼 헬퍼
# ==========================================
GRIPPER_OPEN_POS  = np.array([0.04, 0.04])
GRIPPER_CLOSE_POS = np.array([0.0,  0.0])

def gripper_action(state: str) -> ArticulationAction:
    pos = GRIPPER_CLOSE_POS if state == "close" else GRIPPER_OPEN_POS
    return ArticulationAction(joint_positions=pos)

def apply_gripper_steps(world, franka, state: str, steps: int,
                        record_fn=None, grip_val=None):
    act = gripper_action(state)
    if grip_val is None:
        grip_val = 0.0 if state == "close" else 1.0
    for _ in range(steps):
        franka.gripper.apply_action(act)
        sim_step(render=True, record_fn=record_fn, grip_val=grip_val)

# ==========================================
# RMP 이동 헬퍼
# ==========================================
def sim_step(render=True, record_fn=None, grip_val=1.0, count=True):
    """모든 world.step은 반드시 이 함수를 통해 호출.
    count=True  → _phys_step 증가, RECORD_INTERVAL마다 record (5Hz)
    count=False → 물리만 진행, _phys_step 소모 없음 (검증/대기)
    PHYSICS_SUBSTEPS만큼 physics를 먼저 돌리고 마지막에만 render.
    """
    global _phys_step
    for _ in range(PHYSICS_SUBSTEPS - 1):
        world.step(render=False)
        if count:
            _phys_step += 1
            if record_fn is not None and _phys_step % RECORD_INTERVAL == 0:
                record_fn(grip_val)
    world.step(render=render)
    if count:
        _phys_step += 1
        if record_fn is not None and _phys_step % RECORD_INTERVAL == 0:
            record_fn(grip_val)


def move_to(world, franka, controller, target_pos, orientation,
            grip_state="open", tol=0.025, max_steps=300, wait_steps=0,
            record_fn=None, grip_val=1.0):
    target_pos  = np.array(target_pos,  dtype=np.float64)
    orientation = np.array(orientation, dtype=np.float64)
    g_act       = gripper_action(grip_state)
    stuck_cnt   = 0
    prev_err    = 1e9

    ee_init, _  = franka.end_effector.get_world_pose()
    prev_ee_pos = np.array(ee_init, dtype=np.float64)
    MIN_DELTA   = 0.0001  # 0.1mm 미만 = 완전 정지 프레임만 제외 (5Hz 녹화 유지)

    for _ in range(max_steps):
        franka.apply_action(controller.forward(target_pos, orientation))
        franka.gripper.apply_action(g_act)

        ee_pos, _ = franka.end_effector.get_world_pose()
        err   = np.linalg.norm(target_pos - ee_pos)
        delta = np.linalg.norm(ee_pos - prev_ee_pos)

        # tol 도달 전 + 이동량 MIN_DELTA 이상일 때만 record
        is_recording = (err > tol and delta >= MIN_DELTA)
        sim_step(record_fn=record_fn if is_recording else None,
                 grip_val=grip_val)
        prev_ee_pos = ee_pos.copy()

        if err < tol:
            break
        stuck_cnt = stuck_cnt + 1 if abs(prev_err - err) < 0.001 else 0
        prev_err  = err
        if stuck_cnt > 150:
            break

    for _ in range(wait_steps):
        franka.apply_action(controller.forward(target_pos, orientation))
        franka.gripper.apply_action(g_act)
        sim_step(record_fn=record_fn, grip_val=grip_val)

    ee_pos, _ = franka.end_effector.get_world_pose()
    return np.linalg.norm(target_pos - ee_pos) < tol * 2, ee_pos


def move_to_sequence(world, franka, controller, waypoints, grip_states, tols,
                     record_fn=None, switch_mul=4.0, max_steps=8000,
                     switch_muls=None, max_speed=0.003):
    """
    웨이포인트를 멈추지 않고 연속 이동.
    switch_mul=4.0 : 이동 구간 (tol*4에서 즉시 전환 → 멈춤 없이 통과)
    switch_mul=1.0 : 파지 하강 (정확히 도달)
    switch_muls    : 웨이포인트별 개별 switch_mul 리스트 (None이면 switch_mul 공통 적용)
    max_speed      : smooth_target이 매 physics step당 이동할 최대 거리(m).
                     0.003 = 3mm/step → 120Hz 기준 약 0.36m/s (5Hz 저장) (일정 속도, 진동 없음)
    """
    if not waypoints:
        return
    wp_idx     = 0
    target_pos = np.array(waypoints[0], dtype=np.float64)
    grip_val   = 0.0 if grip_states[0] == "close" else 1.0
    g_act      = gripper_action(grip_states[0])
    tol        = tols[0]
    cur_switch = switch_muls[0] if switch_muls else switch_mul
    stuck_cnt  = 0
    prev_err   = 1e9

    # smooth_target: 현재 EE 위치에서 시작 (첫 스텝 급격한 도약 방지)
    ee_init, _ = franka.end_effector.get_world_pose()
    smooth_target = np.array(ee_init, dtype=np.float64)
    prev_ee_pos   = np.array(ee_init, dtype=np.float64)  # 직전 EE 위치 (small action 필터용)

    MIN_DELTA   = 0.0001  # 0.1mm 미만 = 완전 정지 프레임만 제외 (5Hz 녹화 유지)

    for _ in range(max_steps):
        # 고정 step size: target_pos 방향으로 최대 max_speed(m)씩만 이동
        # → 일정한 속도 보장 + 도달 후 완전 정지 (진동 없음)
        diff = target_pos - smooth_target
        dist = np.linalg.norm(diff)
        if dist > max_speed:
            smooth_target = smooth_target + (diff / dist) * max_speed
        else:
            smooth_target = target_pos.copy()

        franka.apply_action(controller.forward(smooth_target, STABLE_ORI))
        franka.gripper.apply_action(g_act)

        ee_pos, _ = franka.end_effector.get_world_pose()
        delta = np.linalg.norm(ee_pos - prev_ee_pos)

        # 실제 EE 이동량이 MIN_DELTA 이상일 때만 record
        is_recording = (delta >= MIN_DELTA)
        sim_step(render=True,
                 record_fn=record_fn if is_recording else None,
                 grip_val=grip_val)
        prev_ee_pos = ee_pos.copy()

        err = np.linalg.norm(target_pos - ee_pos)

        stuck_cnt = stuck_cnt + 1 if abs(prev_err - err) < 0.001 else 0
        prev_err  = err

        advance = (err < tol * cur_switch) or (stuck_cnt > 60)
        if advance:
            wp_idx += 1
            if wp_idx >= len(waypoints):
                break
            target_pos    = np.array(waypoints[wp_idx], dtype=np.float64)
            grip_val      = 0.0 if grip_states[wp_idx] == "close" else 1.0
            g_act         = gripper_action(grip_states[wp_idx])
            tol           = tols[wp_idx]
            cur_switch    = switch_muls[wp_idx] if switch_muls else switch_mul
            stuck_cnt     = 0
            prev_err      = 1e9
            # smooth_target을 이전 waypoint 위치로 snap → 다음 waypoint까지 방향 벡터가 깔끔해짐
            # (현재 EE 위치로 snap하면 tol 반경 내 오차만큼 방향이 틀어져 옆으로 치우침)
            smooth_target = np.array(waypoints[wp_idx - 1], dtype=np.float64)
            continue

# ==========================================
# 성공 판단 함수 — 두 가지로 분리
# ==========================================

def check_grasp_lifted(obj_scene) -> bool:
    """
    파지 직후 검사: 오브젝트가 테이블 면에서 3cm 이상 떠 있으면 파지 성공.
    do_pick 내부에서만 사용.
    """
    for _ in range(5):
        sim_step(render=True, count=False)  # 검증 시간
    obj_p, _ = obj_scene.get_world_pose()
    lifted = obj_p[2] > (TABLE_Z + 0.03)
    if not lifted:
        print(f"    [grasp_check] obj_z={obj_p[2]:.4f}  필요: > {TABLE_Z + 0.03:.4f}")
    return lifted


def check_task_success(instruction: str, obj_scene,
                       bin_pos: np.ndarray,
                       block_pos: np.ndarray) -> bool:
    # 검증 시간 — record 제외 (정지 데이터 학습 방지)
    for _ in range(15):
        sim_step(render=True, count=False)

    obj_p, _ = obj_scene.get_world_pose()
    print(f"    [task_check] obj_pos=({obj_p[0]:.3f}, {obj_p[1]:.3f}, {obj_p[2]:.3f})")

    if "bin" in instruction:
        # 직사각형 내경 체크
        # 바구니 벽: 중심에서 ±0.08 offset, 두께 0.02 → 내경 반경 ≈ 0.07
        # 물체 반경(0.02) 고려 → 중심이 0.065 이내여야 물체가 벽에 걸리지 않음
        dx = abs(obj_p[0] - bin_pos[0])
        dy = abs(obj_p[1] - bin_pos[1])
        inside_xy = (dx < 0.065) and (dy < 0.065)

        # z 체크: 바구니 바닥(TABLE_Z+0.02) 위 ~ 바구니 높이 이내
        # 상한을 TABLE_Z+BIN_H(=0.30)로 엄격히 — 테이블 위 안착(z≈0.225)과 구분
        in_bin_z = (TABLE_Z + 0.01) < obj_p[2] < (TABLE_Z + BIN_H)

        # 블록 근처 오탐 방지
        dist_from_block = np.linalg.norm(obj_p[:2] - block_pos[:2])
        not_near_block  = dist_from_block > 0.15

        success = inside_xy and in_bin_z and not_near_block
        print(f"    [bin]  dx={dx:.3f}(<0.065) dy={dy:.3f}(<0.065)  "
              f"z={obj_p[2]:.3f}({TABLE_Z+0.01:.3f}~{TABLE_Z+BIN_H:.3f})  "
              f"dist_block={dist_from_block:.3f}(>0.15)  → {success}")
        return success

    elif "block" in instruction:
        # XY 거리 체크 (블록 반경 5cm + 여유 0.005)
        dist_xy    = np.linalg.norm(obj_p[:2] - block_pos[:2])

        # z 체크: 블록 상단 기대값 ± 0.025 (엄격)
        # 블록 높이 0.06, 물체 절반 0.02~0.025 → expected ≈ 0.285
        expected_z = TABLE_Z + BLOCK_H + 0.025
        on_block_z = abs(obj_p[2] - expected_z) < 0.025

        # 바구니 근처 오탐 방지
        dist_from_bin  = np.linalg.norm(obj_p[:2] - bin_pos[:2])
        not_near_bin   = dist_from_bin > 0.15

        success = (dist_xy < 0.055) and on_block_z and not_near_bin
        print(f"    [block] dist_xy={dist_xy:.3f}(<0.055)  "
              f"z={obj_p[2]:.3f} expected={expected_z:.3f}(±0.025)  "
              f"dist_bin={dist_from_bin:.3f}(>0.15)  → {success}")
        return success

    elif "lift" in instruction:
        success = obj_p[2] > (TABLE_Z + 0.01)
        print(f"    [lift]  z={obj_p[2]:.3f}(> {TABLE_Z + 0.01:.3f})  → {success}")
        return success

    return False


# ==========================================
# 공통 파지 시퀀스 (pick)
# ==========================================
def _try_grasp_once(world, franka, controller, ox, oy, grasp_z,
                    move_and_record, apply_gripper_steps, record):
    grasp_pos = np.array([ox, oy, grasp_z], dtype=np.float64)
    g_close   = gripper_action("close")

    # pre-grasp 경유 없이 grasp_z 로 직접 하강 (2단계 경유 → 흔들림 제거)
    move_to_sequence(world, franka, controller,
        waypoints   = [[ox, oy, grasp_z]],
        grip_states = ["open"],
        tols        = [0.015],
        record_fn   = record,
        switch_mul  = 1.0,
    )

    # 그리퍼 닫기 (도착 즉시 시작)
    lift_target = np.array([ox, oy, grasp_z + 0.03], dtype=np.float64)
    for step_i in range(30):
        t = (step_i + 1) / 30.0
        cur_target = grasp_pos * (1 - t) + lift_target * t
        franka.apply_action(controller.forward(cur_target, STABLE_ORI))
        franka.gripper.apply_action(g_close)
        sim_step(record_fn=record, grip_val=0.0)

    # 들어올리기
    move_and_record([ox, oy, grasp_z + 0.10], STABLE_ORI,
                    "close", tol=0.03, max_steps=120)


def do_pick(world, franka, controller, obj_pos, grasp_z,
            move_and_record, apply_gripper_steps, record,
            obj_scene):
    """
    파지 시퀀스. 실패 시 1회 재시도.
    Returns: success (bool)

    check_grasp_success(world, obj_scene) 오류 →
             check_grasp_lifted(obj_scene) 으로 교체
    """
    ox, oy = obj_pos[0], obj_pos[1]

    for attempt in range(2):
        _try_grasp_once(world, franka, controller, ox, oy, grasp_z,
                        move_and_record, apply_gripper_steps, record)

        if check_grasp_lifted(obj_scene):
            return True

        if attempt == 0:
            print("    파지 1차 실패 — 재시도")
            apply_gripper_steps(world, franka, "open", 12,
                                record_fn=record, grip_val=1.0)
            move_and_record([ox, oy, grasp_z + PRE_GRASP_HEIGHT], STABLE_ORI,
                            "open", tol=0.04, max_steps=150)

    return False


# ==========================================
# 에피소드 실행
# ==========================================
def run_episode(world, franka, controller, camera,
                instruction, obj_name,
                obj_pos, bin_pos, block_pos):

    episode_buffer = []
    g_val = 1.0

    grasp_z = obj_pos[2] + GRASP_OFFSET_Z
    ox, oy  = obj_pos[0], obj_pos[1]
    bx, by  = bin_pos[0],   bin_pos[1]
    lx, ly  = block_pos[0], block_pos[1]

    def record(grip_val):
        img_rgba = camera.get_rgba()
        img_rgb  = img_rgba[:, :, :3].copy() if img_rgba is not None \
                   else np.zeros((224, 224, 3), dtype=np.uint8)
        ee_p, ee_o = franka.end_effector.get_world_pose()
        episode_buffer.append({
            "image":       img_rgb,
            "state_7dof":  np.concatenate([ee_p, ee_o]).copy(),
            "gripper":     float(grip_val),
            "instruction": instruction,
        })

    def move_and_record(target, orientation, grip,
                        tol=0.025, max_steps=300, wait_steps=0):
        nonlocal g_val
        g_val = 0.0 if grip == "close" else 1.0
        ok, pos = move_to(world, franka, controller,
                          target, orientation, grip,
                          tol, max_steps, wait_steps,
                          record_fn=record, grip_val=g_val)
        return ok, pos

    def safe_move(target, orientation, grip,
                  tol=0.025, max_steps=300, wait_steps=0):
        ok, pos = move_and_record(target, orientation, grip,
                                  tol, max_steps, wait_steps)
        return ok, pos, False

    # ── 초기 안정화 워밍업 ──────────────────────────────────────────
    g_open    = gripper_action("open")
    WARMUP_POS = np.array([0.45, 0.0, SAFE_HEIGHT], dtype=np.float64)
    for _ in range(120):
        franka.apply_action(controller.forward(WARMUP_POS, STABLE_ORI))
        franka.gripper.apply_action(g_open)
        sim_step(render=True, count=False)  # warmup
        ee_now, _ = franka.end_effector.get_world_pose()
        if np.linalg.norm(WARMUP_POS - ee_now) < 0.03:
            break

    for _ in range(30):
        franka.apply_action(controller.forward(WARMUP_POS, STABLE_ORI))
        franka.gripper.apply_action(g_open)
        sim_step(render=True, count=False)  # warmup

    # ★ warmup 완료 후 타이머 + _phys_step 리셋 → 정확한 프레임/시간 측정
    global _phys_step
    _phys_step = 0
    ep_start = time.time()

    obj_scene = world.scene.get_object(obj_name)

    # ============================================================
    # TASK 1: put ? in the bin
    # ============================================================
    if "bin" in instruction:
        grasped = do_pick(world, franka, controller,
                          obj_pos, grasp_z,
                          move_and_record, apply_gripper_steps, record,
                          obj_scene)
        if not grasped:
            print("    ⚠️  파지 실패 → 스킵")
            return episode_buffer, False, _phys_step

        # bin 벽 상단(TABLE_Z+BIN_H=0.30) 보다 높은 위치에서 떨어뜨림
        # BIN_DROP_Z = TABLE_Z + BIN_H + 0.05 = 0.35 (벽 위 5cm)
        BIN_DROP_Z = TABLE_Z + BIN_H + 0.05
        move_to_sequence(world, franka, controller,
            waypoints   = [[ox, oy, SAFE_HEIGHT],
                           [bx, by, SAFE_HEIGHT],
                           [bx, by, BIN_DROP_Z]],
            grip_states = ["close"]*3,
            tols        = [0.03, 0.03, 0.025],
            switch_muls = [4.0, 4.0, 1.5],
            record_fn   = record,
        )

        # 놓기 — gripper open 충분히 유지하며 recording
        bin_hold = np.array([bx, by, BIN_DROP_Z], dtype=np.float64)
        g_open_b = gripper_action("open")
        for i_r in range(20):   # 60 → 20 (정지 데이터 최소화)
            franka.apply_action(controller.forward(bin_hold, STABLE_ORI))
            franka.gripper.apply_action(g_open_b)
            sim_step(render=True, record_fn=record, grip_val=1.0)

        task_ok = check_task_success(instruction, obj_scene, bin_pos, block_pos)

        # 홈 복귀
        move_to(world, franka, controller,
                HOME_POS, STABLE_ORI,
                grip_state="open", tol=0.10, max_steps=200,
                record_fn=record, grip_val=1.0)

        if not task_ok:
            print("    ⚠️  bin 안착 실패 (위치 벗어남)")
        return episode_buffer, task_ok, _phys_step

    # ============================================================
    # TASK 2: stack ? on the block
    # ============================================================
    elif "block" in instruction:
        stack_z = TABLE_Z + BLOCK_H + 0.04   # 조금 더 여유있게

        grasped = do_pick(world, franka, controller,
                          obj_pos, grasp_z,
                          move_and_record, apply_gripper_steps, record,
                          obj_scene)
        if not grasped:
            print("    ⚠️  파지 실패 → 스킵")
            return episode_buffer, False, _phys_step

        # SAFE_HEIGHT → 블록 위 12cm까지 연속 이동
        move_to_sequence(world, franka, controller,
            waypoints   = [[ox, oy, SAFE_HEIGHT],
                           [lx, ly, SAFE_HEIGHT],
                           [lx, ly, stack_z + 0.12]],
            grip_states = ["close"]*3,
            tols        = [0.03, 0.03, 0.025],
            switch_muls = [4.0, 4.0, 1.5],
            record_fn   = record,
        )
        # 마지막 하강: 정밀하게
        move_to_sequence(world, franka, controller,
            waypoints   = [[lx, ly, stack_z]],
            grip_states = ["close"],
            tols        = [0.02],
            record_fn   = record,
            switch_mul  = 1.0,
        )

        # 놓기 — gripper open
        hold_pos = np.array([lx, ly, stack_z], dtype=np.float64)
        g_open_s = gripper_action("open")
        for i_r in range(20):
            franka.apply_action(controller.forward(hold_pos, STABLE_ORI))
            franka.gripper.apply_action(g_open_s)
            sim_step(render=True, record_fn=record, grip_val=1.0)

        # ── 스택 실패 3단계 감지 ─────────────────────────────────────
        def _check_stack_ok(label):
            """블록 위에 올바르게 안착했는지 확인 (XY + Z 동시)"""
            for _ in range(5):
                sim_step(render=True, count=False)
            p, _ = obj_scene.get_world_pose()
            dx       = abs(p[0] - lx)
            dy       = abs(p[1] - ly)
            on_xy    = dx < 0.06 and dy < 0.06
            on_z     = p[2] > TABLE_Z + BLOCK_H - 0.01
            ok       = on_xy and on_z
            print(f"    [stack_check:{label}] dx={dx:.3f} dy={dy:.3f} "
                  f"z={p[2]:.3f}  → {'OK' if ok else 'FAIL'}")
            return ok

        # 1차: 놓은 직후
        if not _check_stack_ok("1st"):
            print("    ⚠️  스택 실패(1차) — 데이터 제외")
            move_to(world, franka, controller, HOME_POS, STABLE_ORI,
                    grip_state="open", tol=0.10, max_steps=200,
                    record_fn=None, grip_val=1.0)
            return episode_buffer, False, _phys_step

        # 2차: 10스텝 후 (흔들려서 떨어지는 경우 포착)
        for _ in range(10):
            sim_step(render=True, count=False)
        if not _check_stack_ok("2nd"):
            print("    ⚠️  스택 실패(2차 흔들림) — 데이터 제외")
            move_to(world, franka, controller, HOME_POS, STABLE_ORI,
                    grip_state="open", tol=0.10, max_steps=200,
                    record_fn=None, grip_val=1.0)
            return episode_buffer, False, _phys_step

        # 3차: 최종 안착 확인 (check_task_success와 동일 기준)
        task_ok = check_task_success(instruction, obj_scene, bin_pos, block_pos)

        # 홈 복귀
        move_to(world, franka, controller,
                HOME_POS, STABLE_ORI,
                grip_state="open", tol=0.10, max_steps=200,
                record_fn=record, grip_val=1.0)

        if not task_ok:
            print("    ⚠️  블록 스택 실패 (위치 벗어남)")
        return episode_buffer, task_ok, _phys_step

    # ============================================================
    # TASK 3: lift ? up
    # ============================================================
    elif "lift" in instruction:
        grasped = do_pick(world, franka, controller,
                          obj_pos, grasp_z,
                          move_and_record, apply_gripper_steps, record,
                          obj_scene)
        if not grasped:
            print("    ⚠️  파지 실패 → 스킵")
            return episode_buffer, False, _phys_step

        # LIFT_HEIGHT까지 올리기 (빠르게 상승)
        move_to_sequence(world, franka, controller,
            waypoints   = [[ox, oy, LIFT_HEIGHT]],
            grip_states = ["close"],
            tols        = [0.03],
            switch_mul  = 1.5,
            record_fn   = record,
        )

        task_ok = check_task_success(instruction, obj_scene, bin_pos, block_pos)

        # lift up = 올리고 내리는 것까지 하나의 완성된 action → 전구간 record
        place_back_z = TABLE_Z + 0.04
        move_to_sequence(world, franka, controller,
            waypoints   = [[ox, oy, place_back_z]],
            grip_states = ["close"],
            tols        = [0.02],
            switch_muls = [1.0],
            record_fn   = record,
        )

        # 그리퍼 오픈 → 물건 안착
        place_hold = np.array([ox, oy, place_back_z], dtype=np.float64)
        g_open_l   = gripper_action("open")
        for _ in range(20):
            franka.apply_action(controller.forward(place_hold, STABLE_ORI))
            franka.gripper.apply_action(g_open_l)
            sim_step(render=True, record_fn=record, grip_val=1.0)

        # 홈 복귀
        move_to_sequence(world, franka, controller,
            waypoints   = [[ox, oy, SAFE_HEIGHT]],
            grip_states = ["open"],
            tols        = [0.03],
            switch_muls = [4.0],
            record_fn   = record,
        )
        move_to(world, franka, controller,
                HOME_POS, STABLE_ORI,
                grip_state="open", tol=0.10, max_steps=200,
                record_fn=record, grip_val=1.0)

        if not task_ok:
            print("    ⚠️  lift 후 오브젝트 안착 실패")
        return episode_buffer, task_ok, _phys_step

    return episode_buffer, False, _phys_step


# ==========================================
# 메인 루프
# ==========================================
all_episodes_data = []
chunk_index       = 1
success_count     = 0

print(f"\n🚀 데이터 수집 시작 | 총 에피소드: {NUM_EPISODES}\n")

_COMBOS = []
for _task in TASKS:
    for _color in COLORS.keys():
        _shapes = ["cube", "cylinder"] if "stack" in _task else SHAPES
        for _shape in _shapes:
            _COMBOS.append((_task, _color, _shape))

random.shuffle(_COMBOS)

_COMBOS_WEIGHTED = []
for _task, _color, _shape in _COMBOS:
    _COMBOS_WEIGHTED.append((_task, _color, _shape))
    if "stack" in _task:
        _COMBOS_WEIGHTED.append((_task, _color, _shape))

_combo_deck = (_COMBOS_WEIGHTED * (NUM_EPISODES // len(_COMBOS_WEIGHTED) + 2))[:NUM_EPISODES]
random.shuffle(_combo_deck)

for episode in range(NUM_EPISODES):
    t_task, t_color_name, t_shape = _combo_deck[episode]
    t_color_rgb = COLORS[t_color_name]
    instruction = t_task.replace("?", f"{t_color_name} {t_shape}")
    print(f"▶ [Ep {episode+1:04d}] Task: {instruction}")

    world.stop()
    prev = episode - 1
    for name in [
        f"obj_{prev}",
        f"block_{prev}",
        f"bin_base_{prev}", f"bin_w1_{prev}", f"bin_w2_{prev}",
        f"bin_w3_{prev}",   f"bin_w4_{prev}",
    ]:
        if world.scene.object_exists(name):
            world.scene.remove_object(name)

    jx = random.uniform(-STRUCT_JITTER, STRUCT_JITTER)
    jy = random.uniform(-STRUCT_JITTER, STRUCT_JITTER)

    bin_pos   = np.array([BIN_BASE_X   + jx,  BIN_BASE_Y   + jy,  TABLE_Z])
    block_pos = np.array([BLOCK_BASE_X + jx,  BLOCK_BASE_Y - jy,  TABLE_Z])
    bx, by = bin_pos[0],   bin_pos[1]
    lx, ly = block_pos[0], block_pos[1]

    for _retry in range(30):
        _ox = random.uniform(OBJ_X_MIN, OBJ_X_MAX)
        _oy = random.uniform(OBJ_Y_MIN, OBJ_Y_MAX)
        _d_bin   = np.sqrt((_ox - bx) ** 2 + (_oy - by) ** 2)
        _d_block = np.sqrt((_ox - lx) ** 2 + (_oy - ly) ** 2)
        if _d_bin  >= OBJ_MIN_DIST_FROM_STRUCT and \
           _d_block >= OBJ_MIN_DIST_FROM_STRUCT:
            break
    else:
        print(f"  ⚠️  오브젝트 위치 샘플링 실패 — 중앙으로 폴백")
        _ox, _oy = 0.40, 0.0
    obj_pos = np.array([_ox, _oy, TABLE_Z + 0.025])

    if "stack" in instruction and t_shape == "sphere":
        t_shape = random.choice(["cube", "cylinder"])
        instruction = t_task.replace("?", f"{t_color_name} {t_shape}")
        print(f"   ↳ sphere→{t_shape} 교체 (stack은 cube/cylinder만 허용)")

    obj_name = f"obj_{episode}"
    if t_shape == "cube":
        world.scene.add(DynamicCuboid(
            f"/World/{obj_name}", name=obj_name,
            position=obj_pos, scale=np.array([0.04] * 3),
            color=t_color_rgb, mass=0.05,
        ))
    elif t_shape == "cylinder":
        world.scene.add(DynamicCylinder(
            f"/World/{obj_name}", name=obj_name,
            position=obj_pos, radius=0.02, height=0.04,
            color=t_color_rgb, mass=0.05,
        ))
    else:
        world.scene.add(DynamicSphere(
            f"/World/{obj_name}", name=obj_name,
            position=obj_pos, radius=0.025,
            color=t_color_rgb, mass=0.05,
        ))

    # 블록 스폰
    world.scene.add(FixedCuboid(
        f"/World/block_{episode}", f"block_{episode}",
        position=np.array([lx, ly, TABLE_Z + BLOCK_H / 2]),
        scale=np.array([0.10, 0.10, BLOCK_H]),
        color=np.array([0.2, 0.4, 0.4]),
    ))

    for tag, dx, dy in [
        ("base", 0,     0    ),
        ("w1",   0.08,  0    ),   # +x 벽
        ("w2",  -0.08,  0    ),   # -x 벽
        ("w3",   0,     0.08 ),   # +y 벽
        ("w4",   0,    -0.08 ),   # -y 벽
    ]:
        name = f"bin_{tag}_{episode}"
        if tag == "base":
            world.scene.add(FixedCuboid(
                f"/World/{name}", name,
                position=np.array([bx + dx, by + dy, TABLE_Z + 0.01]),
                scale=np.array([0.16, 0.16, 0.02]),
                color=np.array([0.3, 0.2, 0.1]),
            ))
        else:
            if tag in ("w1", "w2"):  
                wall_scale = np.array([0.02, 0.16, BIN_H])
            else:                   
                wall_scale = np.array([0.16, 0.02, BIN_H])

            world.scene.add(FixedCuboid(
                f"/World/{name}", name,
                position=np.array([bx + dx, by + dy, TABLE_Z + BIN_H / 2 + 0.01]),
                scale=wall_scale,
                color=np.array([0.4, 0.3, 0.2]),
            ))

    world.reset()
    camera.initialize()

    stage = omni.usd.get_context().get_stage()
    data_cam_prim  = stage.GetPrimAtPath("/World/Camera")
    data_xformable = UsdGeom.Xformable(data_cam_prim)
    data_xformable.ClearXformOpOrder()
    rx = Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(1,0,0), 47.0))
    ry = Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(0,1,0), 0.0))
    rz = Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(0,0,1), 90.0))
    t  = Gf.Matrix4d().SetTranslate(Gf.Vec3d(2.62703, 0.01215, 2.28626))
    data_xformable.MakeMatrixXform().Set(rx * ry * rz * t)

    for _ in range(5):
        sim_step(render=True, count=False)  # 안정화

    rmp_controller = RMPFlowController(
        name="rmp_controller", robot_articulation=franka
    )
    rmp_controller.reset()

    for _ in range(15):
        sim_step(render=True, count=False)  # 안정화

    # RMPFlow 진단 — 첫 에피소드만 테스트 후 계속 진행
    if episode == 0:
        ee, _ = franka.end_effector.get_world_pose()
        _test_target = np.array([ee[0], ee[1], ee[2] - 0.05], dtype=np.float64)
        print(f"\n🔧 data_factory RMPFlow 진단")
        print(f"   EE before: {ee}")
        print(f"   Target:    {_test_target}")
        for _ in range(300):
            franka.apply_action(rmp_controller.forward(_test_target, STABLE_ORI))
            sim_step(render=True, count=False)
        _ee_after, _ = franka.end_effector.get_world_pose()
        _err = np.linalg.norm(_test_target - _ee_after)
        print(f"   EE after:  {_ee_after}")
        print(f"   Moved:     {_ee_after - ee}")
        print(f"   Error:     {_err:.4f}")
        print(f"   {'✅ OK' if _err < 0.01 else '❌ FAIL'}\n")
        # 원위치 복귀
        for _ in range(300):
            franka.apply_action(rmp_controller.forward(np.array(ee, dtype=np.float64), STABLE_ORI))
            sim_step(render=True, count=False)
            
    episode_buffer, ep_success, ep_phys_steps = run_episode(
        world, franka, rmp_controller, camera,
        instruction, obj_name,
        obj_pos, bin_pos, block_pos,
    )
    status = "✅" if ep_success else "❌"
    if ep_success:
        success_count += 1
    print(f"   {status} 물리스텝:{ep_phys_steps:>5d}step | "
          f"저장프레임:{len(episode_buffer):>4d}개(5Hz) | "
          f"성공률 {success_count}/{episode+1} "
          f"({100 * success_count / (episode + 1):.1f}%)")

    if ep_success and len(episode_buffer) > 5:
        all_episodes_data.append(episode_buffer)

    if (episode + 1) % CHUNK_SIZE == 0 or (episode + 1) == NUM_EPISODES:
        if all_episodes_data:
            save_path = os.path.join(SAVE_DIR, f"mtp_dataset_v4_part_{chunk_index:02d}.npy")
            np.save(save_path, np.array(all_episodes_data, dtype=object))
            total_frames = sum(len(ep) for ep in all_episodes_data)
            print(f"\n📦 [{save_path}] {len(all_episodes_data)}개 에피소드 / {total_frames}프레임\n")
        all_episodes_data = []
        chunk_index      += 1

print(f"\n🎉 완료! 저장: {SAVE_DIR}")
print(f"   최종 성공률: {success_count}/{NUM_EPISODES} "
      f"({100 * success_count / NUM_EPISODES:.1f}%)")
simulation_app.close()
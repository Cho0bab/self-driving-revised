"""모듈형 자율주행 프로그램의 메인 실행 파일입니다."""

import time

import cv2

import config as cfg
from hardware_controller import HardwareController
from lane_controller import LaneController
from traffic_light_controller import TrafficLightController


def wait_for_start(hardware):
    """사용자가 출발키를 누를 때까지 차량을 대기시킵니다."""
    print("대기 중: 출발은 's', 종료는 'q' 또는 ESC를 누르세요.")
    while True:
        frame = hardware.read_frame()
        if frame is not None:
            cv2.putText(
                frame,
                "Press 's' to START",
                (35, 45),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 0, 255),
                2,
            )
            cv2.imshow(cfg.WINDOW_NAME, frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("s"):
            return True
        if key in (ord("q"), 27):
            return False


def resolve_drive_command(lane_result, traffic_result):
    """기능별 안전 우선순위를 적용해 최종 속도와 조향값을 반환합니다.

    추후 장애물 회피와 주차 기능은 이 함수에 연결합니다. 각 인식 모듈은
    판단 결과만 반환하고 최종 주행 우선순위는 이 함수에서 결정합니다.
    """
    speed = lane_result["speed"]
    steering = lane_result["steering"]
    reason = "LANE"

    # 추후 적용할 전체 우선순위:
    # 1. 비상 상황 또는 하드웨어 오류
    # 2. 장애물 회피
    # 3. 주차 모드
    # 4. 신호등
    # 5. 일반 차선 주행
    if traffic_result["action"] == "STOP":
        speed = 0
        reason = "RED_LIGHT"
    elif speed <= 0:
        reason = f"LANE_{lane_result['status']}"

    return {
        "speed": speed,
        "steering": steering,
        "reason": reason,
    }


def draw_status(frame, lane_result, traffic_result, command, fps):
    cv2.putText(
        frame,
        (
            f"LANE:{lane_result['status']} "
            f"N:{lane_result['near_source']} "
            f"F:{lane_result['far_source']} "
            f"ERR:{lane_result['center_error']:.0f} "
            f"DIR:{lane_result['heading_error']:.0f} "
            f"CONF:{lane_result.get('confidence', 0.0):.2f}"
        ),
        (8, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2,
    )
    cv2.putText(
        frame,
        (
            f"SPD:{command['speed']} "
            f"OUT:{command.get('sent_speed', command['speed'])} "
            f"STR:{command['steering']} "
            f"MODE:{command['reason']} FPS:{fps:.1f}"
        ),
        (8, 86),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2,
    )
    cv2.putText(
        frame,
        (
            f"PERR:{lane_result.get('preview_error', 0.0):.0f} "
            f"PW:{lane_result.get('preview_weight', 0.0):.2f} "
            f"RG:{lane_result.get('guard', 0.0):.0f} "
            f"LG:{lane_result.get('left_guard', 0.0):.0f} "
            f"H:{lane_result.get('hard_boundary', 0)}"
        ),
        (8, 112),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (255, 255, 0),
        2,
    )
    if cfg.SHOW_DEBUG:
        LaneController.draw_debug(frame, lane_result)
        TrafficLightController.draw_debug(frame, traffic_result)
    return frame


def main():
    hardware = HardwareController()
    lane_controller = LaneController()
    traffic_controller = TrafficLightController()

    if not wait_for_start(hardware):
        hardware.stop()
        hardware.close()
        return

    frame_count = 0
    frame_lost_count = 0
    start_time = time.monotonic()
    traffic_result = {
        "raw_color": None,
        "stable_color": None,
        "action": "NONE",
        "info": {"roi_height": 0, "blobs": []},
    }

    try:
        while True:
            frame = hardware.read_frame()
            if frame is None:
                frame_lost_count += 1
                if frame_lost_count == cfg.FRAME_STOP_FRAMES:
                    # 실제 서보가 중앙으로 복귀한 상태와 내부 제어 기억을
                    # 일치시키고, 영상 복구 뒤 차선을 다시 확인합니다.
                    lane_controller.reset_tracking()
                    traffic_controller.reset_transient_tracking()
                    print(
                        "STOP_REASON=CAMERA_FRAME_LOST "
                        f"misses={frame_lost_count}"
                    )
                # 빨간불로 정지한 상태에서는 영상이 끊겨도 다시 움직이지 않습니다.
                if (
                    traffic_result["action"] == "STOP"
                    or frame_lost_count >= cfg.FRAME_STOP_FRAMES
                ):
                    hardware.stop()
                else:
                    hardware.drive(
                        lane_controller.previous_speed,
                        lane_controller.previous_steer,
                    )
                continue

            frame_lost_count = 0
            frame_count += 1
            lane_result = lane_controller.update(frame)

            if frame_count % cfg.TRAFFIC_LIGHT_INTERVAL == 0:
                traffic_result = traffic_controller.update(frame)

            command = resolve_drive_command(
                lane_result,
                traffic_result,
            )
            command["sent_speed"] = hardware.drive(
                command["speed"], command["steering"]
            )

            fps = frame_count / max(
                time.monotonic() - start_time,
                0.001,
            )
            draw_status(
                frame,
                lane_result,
                traffic_result,
                command,
                fps,
            )
            cv2.imshow(cfg.WINDOW_NAME, frame)
            if cfg.SHOW_DEBUG:
                cv2.imshow("Lane Mask", lane_result["mask"])

            if frame_count % cfg.PRINT_INTERVAL == 0:
                print(
                    f"lane={lane_result['status']} "
                    f"light={traffic_result['stable_color']} "
                    f"action={traffic_result['action']} "
                    f"confidence={lane_result.get('confidence', 0.0):.2f} "
                    f"error={lane_result.get('center_error', 0.0):.1f} "
                    f"heading={lane_result.get('heading_error', 0.0):.1f} "
                    f"preview={lane_result.get('preview_error', 0.0):.1f} "
                    f"pweight={lane_result.get('preview_weight', 0.0):.2f} "
                    f"curvature={lane_result.get('curvature', 0.0):.1f} "
                    f"guard={lane_result.get('guard', 0.0):.1f} "
                    f"left_guard={lane_result.get('left_guard', 0.0):.1f} "
                    f"corridor={lane_result.get('corridor_steer', 0.0):.1f} "
                    f"hard={lane_result.get('hard_boundary', 0)} "
                    f"safety={lane_result.get('lateral_safety', 0.0):.1f} "
                    f"single={lane_result.get('single_lane_side')}:"
                    f"{lane_result.get('single_lane_frames', 0)} "
                    f"speed={command['speed']} "
                    f"output={command.get('sent_speed', command['speed'])} "
                    f"steer={command['steering']} "
                    f"fps={fps:.1f}"
                )

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
    except KeyboardInterrupt:
        pass
    finally:
        hardware.stop()
        hardware.close()


if __name__ == "__main__":
    main()

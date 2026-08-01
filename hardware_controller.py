"""카메라와 아두이노의 연결 및 통신을 담당합니다."""

import time

import cv2
import Function_Library as fl

import config as cfg


class HardwareController:
    """카메라 영상을 읽고 차량의 모터 명령을 전송합니다."""

    def __init__(self):
        serial_api = fl.libARDUINO()
        self.camera_api = fl.libCAMERA()
        self.serial = serial_api.init(cfg.ARDUINO_PORT, cfg.BAUD_RATE)
        self.camera, _ = self.camera_api.initial_setting(
            cam0port=cfg.CAMERA_PORT,
            capnum=1,
        )
        self.last_requested_speed = 0
        self.last_sent_speed = 0
        self.boost_until = 0.0
        self._configure_camera()

    def _configure_camera(self):
        """신호등 색상이 안정적으로 보이도록 카메라 설정을 고정합니다."""
        if not cfg.LOCK_CAMERA_EXPOSURE:
            return
        if self.camera is None or not hasattr(self.camera, "set"):
            return
        self.camera.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
        self.camera.set(cv2.CAP_PROP_EXPOSURE, cfg.CAMERA_EXPOSURE)
        self.camera.set(cv2.CAP_PROP_AUTO_WB, 0)
        self.camera.set(
            cv2.CAP_PROP_WB_TEMPERATURE,
            cfg.CAMERA_WB_TEMPERATURE,
        )

    def read_frame(self):
        """카메라에서 프레임 한 장을 읽어 반환합니다."""
        _, frame = self.camera_api.camera_read(self.camera)
        return frame

    def drive(self, speed, steering):
        """전진 속도와 조향값을 아두이노로 전송합니다."""
        requested_speed = max(0, int(speed))
        now = time.monotonic()
        if requested_speed <= 0:
            self.boost_until = 0.0
        elif self.last_requested_speed <= 0:
            self.boost_until = now + cfg.DRIVE_START_BOOST_SECONDS

        sent_speed = requested_speed
        if requested_speed > 0 and now < self.boost_until:
            sent_speed = max(sent_speed, cfg.DRIVE_START_BOOST_SPEED)

        command = f"1,{sent_speed},{int(steering)}\n"
        self.serial.write(command.encode("utf-8"))
        self.last_requested_speed = requested_speed
        self.last_sent_speed = sent_speed
        return sent_speed

    def stop(self):
        """모터를 정지하고 조향을 중앙으로 돌립니다."""
        command = f"0,0,{cfg.STEER_CENTER}\n"
        self.serial.write(command.encode("utf-8"))
        self.last_requested_speed = 0
        self.last_sent_speed = 0
        self.boost_until = 0.0

    @staticmethod
    def close():
        """OpenCV가 생성한 모든 화면을 닫습니다."""
        cv2.destroyAllWindows()

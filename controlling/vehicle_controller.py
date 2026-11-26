
import carla

from .pid_controller import PIDController

from .config import (
    PID_KP,
    PID_KI,
    PID_KD,
    PID_OUTPUT_LIMIT,
    TARGET_SPEED,
    MAX_SPEED,
    MAX_THROTTLE,
    MAX_BRAKE
)

class VehicleController:

    def __init__(self, vehicle):

        self.vehicle = vehicle

        self.pid = PIDController(
            kp=PID_KP,
            ki=PID_KI,
            kd=PID_KD,
            output_limit=PID_OUTPUT_LIMIT
        )

        self.target_speed = TARGET_SPEED

    def get_speed(self):
        """
        Returns vehicle speed in km/h.
        """

        velocity = self.vehicle.get_velocity()

        speed = (
            velocity.x ** 2
            + velocity.y ** 2
            + velocity.z ** 2
        ) ** 0.5

        return speed * 3.6

    def calculate_throttle(self, current_speed):
        """
        Basic proportional speed controller.
        """

        speed_error = self.target_speed - current_speed

        if speed_error > 0:
            throttle = min(
                speed_error * 0.08,
                MAX_THROTTLE
            )

            return throttle, 0.0

        elif current_speed > MAX_SPEED:
            return 0.0, MAX_BRAKE

        return 0.0, 0.0

    def update(self, road_result):
        """
        Calculate and apply vehicle controls.

        Args:
            road_result: Output dictionary from RoadDetector.detect()
        """

        if not road_result["detected"]:
            self.vehicle.apply_control(
                carla.VehicleControl(
                    throttle=0.0,
                    steer=0.0,
                    brake=MAX_BRAKE
                )
            )

            self.pid.reset()

            return {
                "steer": 0.0,
                "throttle": 0.0,
                "brake": MAX_BRAKE,
                "speed": self.get_speed(),
                "road_detected": False
            }

        # Calculate steering
        steering = self.pid.calculate(
            road_result["error"]
        )

        # CARLA steering convention:
        # Negative = left
        # Positive = right
        steering = max(-1.0, min(1.0, steering))

        # Calculate speed and throttle
        current_speed = self.get_speed()

        throttle, brake = self.calculate_throttle(
            current_speed
        )

        # Apply control
        control = carla.VehicleControl(
            throttle=throttle,
            steer=steering,
            brake=brake
        )

        self.vehicle.apply_control(control)

        return {
            "steer": steering,
            "throttle": throttle,
            "brake": brake,
            "speed": current_speed,
            "road_detected": True
        }

    def stop(self):
        """
        Apply braking and reset controller.
        """

        self.vehicle.apply_control(
            carla.VehicleControl(
                throttle=0.0,
                steer=0.0,
                brake=1.0
            )
        )

        self.pid.reset()

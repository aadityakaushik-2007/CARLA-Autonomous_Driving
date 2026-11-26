
import time


class PIDController:

    def __init__(
        self,
        kp,
        ki,
        kd,
        output_limit=1.0
    ):
        self.kp = kp
        self.ki = ki
        self.kd = kd

        self.output_limit = abs(output_limit)

        self.integral = 0.0
        self.previous_error = 0.0
        self.previous_time = None

    def reset(self):
        self.integral = 0.0
        self.previous_error = 0.0
        self.previous_time = None

    def calculate(self, error):
        current_time = time.perf_counter()

        if self.previous_time is None:
            dt = 0.0
        else:
            dt = current_time - self.previous_time

        # Avoid division by zero and extreme time intervals
        dt = max(dt, 1e-6)

        # Proportional term
        proportional = self.kp * error

        # Integral term
        self.integral += error * dt
        integral = self.ki * self.integral

        # Derivative term
        derivative = (
            (error - self.previous_error) / dt
            if self.previous_time is not None
            else 0.0
        )

        derivative_term = self.kd * derivative

        # Combined PID output
        output = (
            proportional
            + integral
            + derivative_term
        )

        # Clamp steering output
        output = max(
            -self.output_limit,
            min(self.output_limit, output)
        )

        self.previous_error = error
        self.previous_time = current_time

        return output

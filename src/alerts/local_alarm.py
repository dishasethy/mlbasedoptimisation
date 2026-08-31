import sys
import threading
import time

class LocalAlarm:
    """Handles triggering local auditory and visual alerts without blocking execution."""
    def __init__(self):
        self._is_beeping = False
        self.lock = threading.Lock()

    def trigger_alarm(self, state: str, risk_level: str):
        """Triggers alarm beeps asynchronously.
        
        state: DROWSY, DISTRACTED
        risk_level: LOW, MEDIUM, HIGH, CRITICAL
        """
        with self.lock:
            if self._is_beeping:
                return
            self._is_beeping = True

        # Run the beep loop in a background thread so it doesn't block OpenCV frame rendering
        thread = threading.Thread(
            target=self._beep_worker,
            args=(state, risk_level),
            name="LocalAlarmBeepThread",
            daemon=True
        )
        thread.start()

    def _beep_worker(self, state: str, risk_level: str):
        try:
            frequency = 1000
            duration = 300
            repeats = 1

            # Configure frequency and duration depending on severity
            if state == "DROWSY":
                if risk_level == "CRITICAL":
                    frequency = 2500
                    duration = 800
                    repeats = 2
                else:
                    frequency = 1800
                    duration = 600
                    repeats = 1
            elif state == "DISTRACTED":
                frequency = 1200
                duration = 300
                repeats = 1

            for _ in range(repeats):
                if sys.platform == "win32":
                    import winsound
                    # winsound.Beep is blocking, but we are running in a background thread
                    winsound.Beep(frequency, duration)
                else:
                    # Fallback ASCII bell for UNIX environments
                    print("\a", end="", flush=True)
                    time.sleep(duration / 1000.0)
                time.sleep(0.1)
        except Exception as e:
            print(f"[ERROR] Failed to run winsound local beep: {e}")
        finally:
            with self.lock:
                self._is_beeping = False

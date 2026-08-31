import argparse
import sys
from src.services.monitoring_service import MonitoringService

def main():
    """Main CLI entrypoint for running the Driver Drowsiness and Distraction Detection system."""
    parser = argparse.ArgumentParser(
        description="Real-Time AI Driver Drowsiness & Distraction Detection System",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument("--camera", type=str, default=None,
                        help="Camera source index (e.g. 0) or path to video file.")
    parser.add_argument("--config", type=str, default="config/config.yaml",
                        help="Path to system configuration YAML file.")
    parser.add_argument("--headless", action="store_true", default=False,
                        help="Runs the vision processing loop in background without showing OpenCV GUI windows.")
    parser.add_argument("--demo", action="store_true", default=False,
                        help="Runs the system in demo/simulation mode where Twilio and SMTP alerts are mocked.")
    parser.add_argument("--debug", action="store_true", default=False,
                        help="Enables verbose logging to debug thresholds and model inputs.")

    args = parser.parse_args()

    # Parse camera index from string to integer if numeric
    camera_src = args.camera
    if camera_src is not None:
        try:
            camera_src = int(camera_src)
        except ValueError:
            pass

    print("====================================================")
    print("   STARTING DRIVER SAFETY MONITOR")
    print("====================================================")
    print(f"Config path : {args.config}")
    print(f"Headless    : {args.headless}")
    print(f"Demo mode   : {args.demo}")
    print(f"Debug mode  : {args.debug}")
    if camera_src is not None:
        print(f"Camera Src  : {camera_src}")
    print("====================================================")

    # Initialize and execute pipeline service
    try:
        service = MonitoringService(args.config)
        service.run(camera_src=camera_src, headless=args.headless, demo_mode=args.demo)
    except KeyboardInterrupt:
        print("\n[INFO] Keyboard interrupt detected. Shutting down gracefully...")
    except Exception as e:
        print(f"\n[FATAL] Safety Monitor failed to run: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()

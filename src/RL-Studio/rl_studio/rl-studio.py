import argparse
import yaml
import os

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-f",
        "--file",
        type=argparse.FileType("r"),
        required=True,
        default="config/config.yaml",
        help="In /config dir you will find .yaml examples files",
    )

    args = parser.parse_args()
    
    # Load config manually to set environment variables before any other imports
    with open(args.file.name, 'r') as f:
        config_file = yaml.load(f, Loader=yaml.FullLoader)

    if config_file["settings"].get("device") == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
        print("Set CUDA_VISIBLE_DEVICES to -1")

    import rl_studio.config_loader as config_loader
    config_loader.set_config_path(args.file.name)

    import torch
    print("Is CUDA available after setting environ?", torch.cuda.is_available())

    # Move imports here to ensure environment variables (like CUDA_VISIBLE_DEVICES) 
    # take effect BEFORE PyTorch and the environments are initialized.

    # --- GLOBAL EXCEPTION CAPTURE ---
    # Pipe fatal crashes into the logger so they appear in the .log file instead of vanishing.
    import sys
    import traceback
    from rl_studio.envs.carla.utils.logger import logger
    
    def handle_exception(exc_type, exc_value, exc_traceback):
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc_value, exc_traceback)
            return
        logger.error("Uncaught exception", exc_info=(exc_type, exc_value, exc_traceback))
        
    sys.excepthook = handle_exception

    from rl_studio.agents import TrainerFactory, InferencerFactory

    try:
        if config_file["settings"]["mode"] == "inference":
            inferencer = InferencerFactory(config_file)
            inferencer.main()
        else:
            trainer = TrainerFactory(config_file)
            trainer.main()
    finally:
        # --- Heartbeat Cleanup ---
        # On a graceful exit (either success or normal error), remove the heartbeat file.
        # If the process is killed abruptly, this code will not run, and the stale
        # heartbeat file will signal a crash to the supervisor.
        heartbeat_file = "/tmp/rl_studio_heartbeat.txt"
        if os.path.exists(heartbeat_file):
            os.remove(heartbeat_file)


if __name__ == "__main__":
    main()
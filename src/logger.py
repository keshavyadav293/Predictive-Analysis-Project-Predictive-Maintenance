import logging
import os
from datetime import datetime
from pathlib import Path

# Project root anchored to the repository directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

LOG_FORMAT = "[%(asctime)s] line %(lineno)d %(name)s - %(levelname)s - %(message)s"

if os.environ.get("VERCEL") == "1" or os.environ.get("RENDER") == "true":
    logging.basicConfig(format=LOG_FORMAT, level=logging.INFO)
else:
    LOG_FILE = f"{datetime.now().strftime('%m_%d_%Y_%H_%M_%S')}.log"
    logs_dir = PROJECT_ROOT / "logs"
    os.makedirs(logs_dir, exist_ok=True)
    LOG_FILE_PATH = str(logs_dir / LOG_FILE)
    logging.basicConfig(
        filename=LOG_FILE_PATH,
        format=LOG_FORMAT,
        level=logging.INFO,
    )

logging.info("Predictive Maintenance logging system initialized")

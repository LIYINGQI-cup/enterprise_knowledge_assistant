# src/utils.py
import logging
from datetime import datetime
from typing import Dict, Any

def setup_logging(level: str = "INFO"):
    """Setup logging configuration"""
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('system.log'),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)

def log_incident(incident_type: str, details: Dict[str, Any]) -> None:
    """Log safety incidents"""
    logger = logging.getLogger(__name__)
    logger.warning(f"SAFETY INCIDENT: {incident_type} - {details}")
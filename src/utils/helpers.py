"""
Utility functions for the DiagCovidPNA project.
"""

import os
import random
import numpy as np
import tensorflow as tf
import json
import logging
from datetime import datetime


def set_seed(seed=42):
    """
    Set random seed for reproducibility.
    
    Args:
        seed (int): Random seed value
    """
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    
    # For deterministic behavior
    os.environ['TF_DETERMINISTIC_OPS'] = '1'
    os.environ['TF_CUDNN_DETERMINISTIC'] = '1'


def create_directories(base_path, subdirs):
    """
    Create directory structure.
    
    Args:
        base_path (str): Base directory path
        subdirs (list): List of subdirectory names to create
    
    Returns:
        dict: Dictionary of created directory paths
    """
    paths = {}
    for subdir in subdirs:
        path = os.path.join(base_path, subdir)
        os.makedirs(path, exist_ok=True)
        paths[subdir] = path
    return paths


def save_config(config_dict, filepath):
    """
    Save configuration to JSON file.
    
    Args:
        config_dict (dict): Configuration dictionary
        filepath (str): Path to save the config file
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'w') as f:
        json.dump(config_dict, indent=4, fp=f)
    print(f"Config saved to: {filepath}")


def load_config(filepath):
    """
    Load configuration from JSON file.
    
    Args:
        filepath (str): Path to config file
    
    Returns:
        dict: Configuration dictionary
    """
    with open(filepath, 'r') as f:
        config = json.load(f)
    return config


def setup_logger(name, log_file=None, level=logging.INFO):
    """
    Setup logger for the project.
    
    Args:
        name (str): Logger name
        log_file (str, optional): Path to log file
        level: Logging level
    
    Returns:
        logging.Logger: Configured logger
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    # Create formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # File handler
    if log_file:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger


def get_timestamp():
    """
    Get current timestamp as string.
    
    Returns:
        str: Timestamp in format YYYYMMDD_HHMMSS
    """
    return datetime.now().strftime('%Y%m%d_%H%M%S')


def count_parameters(model):
    """
    Count trainable and non-trainable parameters in a model.
    
    Args:
        model: Keras model
    
    Returns:
        dict: Dictionary with parameter counts
    """
    trainable = sum([tf.size(w).numpy() for w in model.trainable_weights])
    non_trainable = sum([tf.size(w).numpy() for w in model.non_trainable_weights])
    
    return {
        'trainable': int(trainable),
        'non_trainable': int(non_trainable),
        'total': int(trainable + non_trainable)
    }


def format_number(num):
    """
    Format large numbers with K, M, B suffixes.
    
    Args:
        num (int): Number to format
    
    Returns:
        str: Formatted number
    """
    if num >= 1_000_000_000:
        return f"{num / 1_000_000_000:.2f}B"
    elif num >= 1_000_000:
        return f"{num / 1_000_000:.2f}M"
    elif num >= 1_000:
        return f"{num / 1_000:.2f}K"
    else:
        return str(num)

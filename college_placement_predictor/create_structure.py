# create_structure.py - Run this to create necessary directories
import os


def create_directories():
    """Create necessary directory structure"""
    directories = [
        'placement_app/templates/placement_app',
        'placement_app/static/placement_app/css',
        'placement_app/static/placement_app/js',
        'placement_app/management/commands',
        'placement_app/ml_models',
        'static',
        'media',
    ]

    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"Created directory: {directory}")


if __name__ == "__main__":
    create_directories()
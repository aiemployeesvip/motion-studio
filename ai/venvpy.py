"""Small helpers shared by the AI scripts: where a virtual environment's Python is, and the app's data folder, on any OS."""
import os, platform


def venv_python(venv):
    """<venv>/Scripts/python.exe on Windows, <venv>/bin/python elsewhere."""
    return os.path.join(venv, 'Scripts', 'python.exe') if platform.system() == 'Windows' else os.path.join(venv, 'bin', 'python')


def data_dir():
    if os.environ.get('MOTION_STUDIO_DATA'):
        return os.environ['MOTION_STUDIO_DATA']
    if platform.system() == 'Windows':
        return os.path.join(os.environ.get('APPDATA', os.path.expanduser('~')), 'ai-staff')
    if platform.system() == 'Darwin':
        return os.path.expanduser('~/Library/Application Support/ai-staff')
    return os.path.expanduser('~/.local/share/ai-staff')

"""MachUpX: An implementation of the Goates-Hunsaker generalized numerical lifting-line algorithm."""

from setuptools import setup
from pathlib import Path

setup(name = 'MachUpX',
    version = '2.8.0',
    description = "MachUpX: An implementation of the Goates-Hunsaker generalized numerical lifting-line algorithm.",
    long_description = Path(__file__).with_name('README.md').read_text(encoding='utf-8'),
    long_description_content_type = 'text/markdown',
    url = 'https://github.com/weiguanght/MachUpX',
    author = 'usuaero',
    author_email = 'doug.hunsaker@usu.edu',
    install_requires = ['numpy>=1.18', 'scipy>=1.4', 'matplotlib', 'numpy-stl', 'airfoil_db>=1.4.3'],
    extras_require = {'test': ['pytest']},
    python_requires ='>=3.6.0',
    license = 'MIT',
    packages = ['machupX'],
    zip_safe = False)

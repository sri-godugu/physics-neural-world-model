from setuptools import setup, find_packages

setup(
    name='physics-neural-world-model',
    version='0.1.0',
    packages=find_packages(),
    python_requires='>=3.10',
    install_requires=[
        'torch>=2.1.0',
        'numpy>=1.24.0',
        'scipy>=1.11.0',
    ],
)

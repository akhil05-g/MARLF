"""MARLF: Memory-Augmented Reinforcement Learning with LLM Feedback."""

from setuptools import setup, find_packages

setup(
    name="marlf",
    version="1.0.0",
    description="Memory-Augmented LLM Feedback for Multi-Agent Reinforcement Learning",
    author="Research Team",
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=[
        "torch>=2.1.0",
        "numpy>=1.24.0",
        "pyyaml>=6.0",
        "gymnasium>=0.29.0",
        "pettingzoo[mpe]>=1.24.0",
        "supersuit>=3.9.0",
        "openai>=1.10.0",
        "tensorboard>=2.15.0",
        "matplotlib>=3.8.0",
        "seaborn>=0.13.0",
        "pandas>=2.1.0",
        "fastapi>=0.109.0",
        "uvicorn[standard]>=0.27.0",
        "tqdm>=4.66.0",
        "click>=8.1.0",
        "scipy>=1.11.0",
        "scikit-learn>=1.3.0",
    ],
    entry_points={
        "console_scripts": [
            "marlf-train=scripts.train:main",
            "marlf-eval=scripts.evaluate:main",
        ],
    },
)

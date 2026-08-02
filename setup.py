from setuptools import find_packages, setup

setup(
    name="smart-warehouse-rl",
    version="1.0.0",
    description="Transformer-augmented Double DQN for smart warehouse slotting",
    url="https://github.com/KanavjeetS/smart-warehouse-rl",
    license="MIT",
    packages=find_packages(),
    install_requires=[
        "torch",
        "gymnasium",
        "numpy",
        "pandas",
        "matplotlib"
    ]
)

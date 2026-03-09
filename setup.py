from setuptools import setup


setup(
    name="opmsss",
    version="0.1.0",
    description="OPM SSS utilities for AMM and iterative SSS workflows",
    long_description=open("README.md", encoding="utf-8").read(),
    long_description_content_type="text/markdown",
    packages=["opmsss"],
    python_requires=">=3.10",
    install_requires=["numpy", "scipy", "mne"],
)

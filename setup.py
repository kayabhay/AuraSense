from setuptools import setup, find_packages

setup(
    name="aurasense",
    version="1.0.0",
    author="AuraSense Contributor",
    description="Real-Time Facial Emotion Detection using YOLOv11 and FastAPI",
    packages=find_packages(),
    install_requires=[
        "ultralytics",
        "fastapi",
        "uvicorn",
        "python-multipart"
    ]
)
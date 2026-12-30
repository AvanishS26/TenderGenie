# Task 4 - Docker Deployment

## Overview

This task containerizes the FashionMNIST image classification API developed in Task 3.

## Technologies

- Python
- PyTorch
- FastAPI
- Uvicorn
- Docker
- numpy 

## Prerequisites

- Docker Desktop installed and running.
- Model checkpoint available at `Task3/checkpoints/best_model.pth`.

## 1. Build Docker Image

Open PowerShell in the Task4 directory:

```powershell
cd C:\Users\avani\OneDrive\Desktop\TenderGenie\Task4
docker build -t tendergenie-api:v1 .
```

## 2. Run Docker Container

Run from the TenderGenie project root:

```powershell
cd C:\Users\avani\OneDrive\Desktop\TenderGenie

docker run -d --name tendergenie-api -p 8000:8000 --mount "type=bind,source=$((Resolve-Path .\Task3\checkpoints).Path),target=/app/checkpoints,readonly" tendergenie-api:v1
```

The model checkpoint is mounted at `/app/checkpoints` inside the container. It is not copied into the Docker image.

## 3. Access API

Open: http://localhost:8000/docs

Use the `POST /predict` endpoint to upload an image.

The API returns the predicted FashionMNIST class label and confidence.

## 4. Check Container Status

```powershell
docker ps
```

## 5. View Container Logs

```powershell
docker logs tendergenie-api
```

## 6. Stop Container

```powershell
docker stop tendergenie-api
```

## 7. Remove Container

```powershell
docker rm tendergenie-api
```

## 8. Remove Docker Image (Optional)

```powershell
docker rmi tendergenie-api:v1
```

## Notes

- The Docker image contains the application code and Python dependencies.
- The trained CNN checkpoint is supplied through a read-only bind mount.
- The application runs as a non-root user named `appuser`.
- Container port 8000 is mapped to host port 8000.
- The image can be rebuilt using the Dockerfile and files in this folder.

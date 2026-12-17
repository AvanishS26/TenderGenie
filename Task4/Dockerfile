
# 1. Use slim Python base image
FROM python:3.13-slim

# 2. Set working directory
WORKDIR /app

# 3. Copy requirements separately
COPY requirements.txt .

# 4. Install dependencies
RUN pip install --no-cache-dir -r requirements.txt

# 5. Copy application code
COPY app.py .

# 6. Create non-root user
RUN useradd -m appuser

# 7. Switch to non-root user
USER appuser

# 8. Expose application port
EXPOSE 8000

# 9. Start FastAPI application
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]

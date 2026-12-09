FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Run all unit tests during build/verification
RUN python run-tests.py

EXPOSE 8080
CMD ["python", "-m", "src.app"]

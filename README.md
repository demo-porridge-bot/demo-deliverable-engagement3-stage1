# 🌦 WeatherML API — FastAPI Machine Learning Service [Fake]

> A fictional **FastAPI** application serving machine learning predictions with **async/await**, **Redis caching**, **Prometheus metrics**, and comprehensive **pytest** coverage.

🧪 FAKE-DEMO NO-INDEX

![WeatherML Service](https://placehold.co/800x400/FF6B6B/FFFFFF?text=WeatherML+FastAPI+Service)

---

## 📖 Project Overview

WeatherML demonstrates my expertise in building high-performance Python APIs with FastAPI. The service predicts weather conditions using scikit-learn models while maintaining sub-50ms response times through aggressive caching and async patterns.

### Key Features

- 🤖 **ML model serving** with scikit-learn
- ⚡ **Async/await patterns** for concurrent requests
- 🚀 **Redis caching** with 24-hour TTL
- 📊 **Prometheus metrics** for observability
- 🔒 **API key authentication** with rate limiting
- ✅ **99% test coverage** with pytest

---

## 🛠 Tech Stack

| Technology | Purpose |
|------------|---------|
| FastAPI | High-performance async web framework |
| Python 3.11+ | Modern Python with type hints |
| Pydantic V2 | Data validation and serialization |
| scikit-learn | Machine learning models |
| Redis | Caching layer |
| Prometheus | Metrics and monitoring |
| pytest | Testing framework |
| Docker | Containerization |

---

## 🚀 Getting Started

```bash
# Clone repository
git clone https://github.com/yourusername/weatherml-api
cd weatherml-api

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Start Redis
docker run -d -p 6379:6379 redis:alpine

# Run development server
uvicorn main:app --reload

# Run tests with coverage
pytest --cov=app --cov-report=html
```

---

## 💻 Code Examples

### FastAPI Route with Dependency Injection

```python
# app/routes/predictions.py
from fastapi import APIRouter, Depends, HTTPException
from app.models import PredictionRequest, PredictionResponse
from app.services import PredictionService
from app.dependencies import get_prediction_service, verify_api_key

router = APIRouter(prefix="/api/v1", tags=["predictions"])

@router.post("/predict", response_model=PredictionResponse)
async def predict_weather(
    request: PredictionRequest,
    service: PredictionService = Depends(get_prediction_service),
    api_key: str = Depends(verify_api_key)
) -> PredictionResponse:
    """
    Predict weather conditions based on input features.

    - **temperature**: Current temperature in Celsius
    - **humidity**: Relative humidity percentage
    - **pressure**: Atmospheric pressure in hPa
    """
    try:
        prediction = await service.predict(request)
        return prediction
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
```

### Pydantic Models with Validation

```python
# app/models.py
from pydantic import BaseModel, Field, field_validator
from typing import Literal

class PredictionRequest(BaseModel):
    temperature: float = Field(
        ...,
        ge=-50,
        le=60,
        description="Temperature in Celsius"
    )
    humidity: float = Field(
        ...,
        ge=0,
        le=100,
        description="Relative humidity percentage"
    )
    pressure: float = Field(
        ...,
        ge=900,
        le=1100,
        description="Atmospheric pressure in hPa"
    )
    location: str = Field(..., min_length=2, max_length=100)

    @field_validator('location')
    @classmethod
    def validate_location(cls, v: str) -> str:
        if not v.strip():
            raise ValueError('Location cannot be empty')
        return v.strip()

class PredictionResponse(BaseModel):
    condition: Literal["sunny", "cloudy", "rainy", "snowy"]
    confidence: float = Field(..., ge=0, le=1)
    cached: bool
    processing_time_ms: float
```

### Async Service with Caching

```python
# app/services/prediction_service.py
import asyncio
import hashlib
import json
import time
from typing import Optional
from redis.asyncio import Redis
from sklearn.ensemble import RandomForestClassifier
from app.models import PredictionRequest, PredictionResponse

class PredictionService:
    def __init__(self, redis: Redis, model: RandomForestClassifier):
        self.redis = redis
        self.model = model
        self.cache_ttl = 86400  # 24 hours

    async def predict(self, request: PredictionRequest) -> PredictionResponse:
        start_time = time.perf_counter()

        # Generate cache key
        cache_key = self._generate_cache_key(request)

        # Check cache
        cached_result = await self.redis.get(cache_key)
        if cached_result:
            result = json.loads(cached_result)
            result['cached'] = True
            result['processing_time_ms'] = (time.perf_counter() - start_time) * 1000
            return PredictionResponse(**result)

        # Make prediction in thread pool
        features = [
            request.temperature,
            request.humidity,
            request.pressure
        ]
        prediction = await asyncio.to_thread(
            self._predict_sync,
            features
        )

        # Build response
        response = PredictionResponse(
            condition=prediction['condition'],
            confidence=prediction['confidence'],
            cached=False,
            processing_time_ms=(time.perf_counter() - start_time) * 1000
        )

        # Cache result
        await self.redis.setex(
            cache_key,
            self.cache_ttl,
            response.model_dump_json()
        )

        return response

    def _predict_sync(self, features: list) -> dict:
        """Synchronous prediction (runs in thread pool)"""
        prediction = self.model.predict([features])[0]
        proba = self.model.predict_proba([features])[0]
        confidence = float(max(proba))

        conditions = ["sunny", "cloudy", "rainy", "snowy"]
        return {
            "condition": conditions[prediction],
            "confidence": confidence
        }

    def _generate_cache_key(self, request: PredictionRequest) -> str:
        """Generate deterministic cache key from request"""
        key_data = f"{request.temperature}:{request.humidity}:{request.pressure}"
        return f"prediction:{hashlib.md5(key_data.encode()).hexdigest()}"
```

### Pytest with Async Tests

```python
# tests/test_predictions.py
import pytest
from httpx import AsyncClient
from app.main import app
from app.models import PredictionRequest

@pytest.mark.asyncio
async def test_predict_weather_success(client: AsyncClient, api_key: str):
    """Test successful weather prediction"""
    payload = {
        "temperature": 25.5,
        "humidity": 60,
        "pressure": 1013,
        "location": "San Francisco"
    }

    response = await client.post(
        "/api/v1/predict",
        json=payload,
        headers={"X-API-Key": api_key}
    )

    assert response.status_code == 200
    data = response.json()
    assert data["condition"] in ["sunny", "cloudy", "rainy", "snowy"]
    assert 0 <= data["confidence"] <= 1
    assert "processing_time_ms" in data

@pytest.mark.asyncio
async def test_predict_weather_validation_error(client: AsyncClient, api_key: str):
    """Test validation error for invalid input"""
    payload = {
        "temperature": 100,  # Too high
        "humidity": 60,
        "pressure": 1013,
        "location": "London"
    }

    response = await client.post(
        "/api/v1/predict",
        json=payload,
        headers={"X-API-Key": api_key}
    )

    assert response.status_code == 422
    assert "temperature" in response.text

@pytest.mark.asyncio
async def test_caching_behavior(client: AsyncClient, api_key: str):
    """Test that predictions are cached correctly"""
    payload = {
        "temperature": 20,
        "humidity": 50,
        "pressure": 1010,
        "location": "Berlin"
    }

    # First request (miss)
    response1 = await client.post(
        "/api/v1/predict",
        json=payload,
        headers={"X-API-Key": api_key}
    )
    assert response1.status_code == 200
    assert response1.json()["cached"] is False

    # Second request (hit)
    response2 = await client.post(
        "/api/v1/predict",
        json=payload,
        headers={"X-API-Key": api_key}
    )
    assert response2.status_code == 200
    assert response2.json()["cached"] is True
    assert response2.json()["processing_time_ms"] < 5  # Cached should be fast
```

---

## 🏗 Project Structure

```
app/
├── __init__.py
├── main.py              # FastAPI application entry
├── config.py            # Configuration settings
├── dependencies.py      # Dependency injection providers
├── models.py            # Pydantic models
├── routes/
│   ├── __init__.py
│   ├── predictions.py   # Prediction endpoints
│   └── health.py        # Health check endpoints
├── services/
│   ├── __init__.py
│   ├── prediction_service.py
│   └── cache_service.py
├── ml/
│   ├── __init__.py
│   ├── model_loader.py
│   └── preprocessor.py
└── middleware/
    ├── __init__.py
    ├── auth.py          # API key authentication
    └── metrics.py       # Prometheus metrics

tests/
├── conftest.py          # Pytest fixtures
├── test_predictions.py
├── test_services.py
└── test_models.py

requirements.txt
Dockerfile
docker-compose.yml
```

---

## 📊 API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/v1/predict` | POST | Get weather prediction |
| `/api/v1/health` | GET | Health check endpoint |
| `/metrics` | GET | Prometheus metrics |
| `/docs` | GET | Interactive API docs (Swagger) |
| `/redoc` | GET | Alternative API docs (ReDoc) |

---

## 🔒 Security Features

- ✅ **API key authentication** with secure headers
- ✅ **Rate limiting** per API key (100 req/min)
- ✅ **Input validation** with Pydantic
- ✅ **CORS middleware** with whitelist
- ✅ **Request ID tracking** for debugging

---

## ⚡ Performance Benchmarks

| Metric | Value |
|--------|-------|
| Avg Response Time (cached) | 3ms |
| Avg Response Time (uncached) | 45ms |
| Requests per Second | 2,500+ |
| p99 Latency | 120ms |
| Cache Hit Rate | 87% |

---

## 🐳 Docker Support

```bash
# Build image
docker build -t weatherml-api .

# Run with docker-compose
docker-compose up -d

# Check logs
docker-compose logs -f api
```

```yaml
# docker-compose.yml
version: '3.8'
services:
  api:
    build: .
    ports:
      - "8000:8000"
    environment:
      - REDIS_URL=redis://redis:6379
      - API_KEY=${API_KEY}
    depends_on:
      - redis

  redis:
    image: redis:alpine
    ports:
      - "6379:6379"
```

---

## 📈 Monitoring & Observability

The API exposes Prometheus metrics at `/metrics`:

- **Request duration histogram** by endpoint
- **Cache hit/miss counters**
- **Active predictions gauge**
- **Model inference time histogram**

---

## 🧪 Testing Coverage

```bash
pytest --cov=app --cov-report=term

----------- coverage: platform linux, python 3.11.5 -----------
Name                              Stmts   Miss  Cover
-----------------------------------------------------
app/__init__.py                       0      0   100%
app/main.py                          45      2    96%
app/models.py                        32      1    97%
app/routes/predictions.py            28      1    96%
app/services/prediction_service.py   67      3    96%
-----------------------------------------------------
TOTAL                               172      7    99%
```

---

## 🚀 Deployment Options

### Railway

```bash
railway init
railway add
railway up
```

### DigitalOcean App Platform

```bash
doctl apps create --spec .do/app.yaml
```

### AWS EC2 with Nginx

```bash
# Install dependencies
sudo apt update && sudo apt install -y python3-pip nginx

# Setup systemd service
sudo systemctl enable weatherml-api
sudo systemctl start weatherml-api
```

---

## 💭 Design Decisions

### Why FastAPI?

- Automatic OpenAPI docs generation
- Native async/await support for high concurrency
- Pydantic integration for automatic validation
- Type hints enable better IDE support

### Why Redis for Caching?

- In-memory performance (< 1ms lookups)
- TTL support for automatic expiration
- Atomic operations for rate limiting
- Pub/sub for real-time features

### Why asyncio.to_thread?

- scikit-learn models are CPU-bound
- Running in thread pool prevents blocking event loop
- Maintains high concurrency for I/O operations

---

## 🔮 Future Enhancements

- [ ] Add model versioning and A/B testing
- [ ] Implement batch prediction endpoint
- [ ] Add webhook support for async predictions
- [ ] Integrate with MLflow for experiment tracking
- [ ] Add distributed tracing with OpenTelemetry

---

## 📝 License

MIT © 2025

---

> *"FastAPI's combination of speed, developer experience, and automatic documentation makes it the perfect choice for ML serving."*

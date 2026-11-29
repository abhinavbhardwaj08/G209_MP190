# Individual Contribution – Aditya Bhatt

## Project Information

- Project: Tomorrow's Air Quality Prediction – MP190
- Group: G209
- Course: SCSE3040 – MLOps Mini Project
- Student Name: Aditya Bhatt
- Enrollment Number: S24CSEU1045
- Designation: Service Lead

## 1. Role and Responsibilities

I was assigned the responsibility of Service Lead in the MP190 project.

My primary area of responsibility is the inference microservice, which provides an API interface for interacting with the trained machine learning model.

My assigned technical responsibilities include:

- FastAPI inference microservice.
- Pydantic request validation.
- Pytest automated testing.
- Docker containerization.

## 2. FastAPI Inference Microservice

The project uses FastAPI to expose the machine learning model through REST API endpoints.

The service provides two primary endpoints:

**GET /health**

Checks whether the API service is operational.

**POST /predict**

Accepts air-quality observation data and returns the predicted next-day PM2.5 value.

The API communicates with the trained machine learning model and provides predictions in JSON format.

## 3. Pydantic Validation

Pydantic is used to validate incoming API requests.

The validation rules include:

- Wind speed cannot be negative.
- Temperature cannot exceed 70°C.
- Required input fields must be provided.
- Invalid requests are rejected with HTTP 422 responses.

These checks help prevent invalid input from reaching the prediction pipeline.

## 4. Pytest Automated Testing

Pytest is used to verify the correctness of the application.

The project includes:

- API endpoint testing.
- Health endpoint testing.
- Prediction endpoint testing.
- Invalid request validation.
- Pydantic schema testing.

The test suite helps identify errors and ensures that the service behaves as expected.

## 5. Docker Containerization

Docker is used to package the inference application and its dependencies into a portable container.

The project uses a Python 3.12 slim base image.

The application exposes port 8000.

Commands used for containerization:

Build:

docker build -t mp190-api:1.0 .

Run:

docker run -d -p 8000:8000 --name mp190-service mp190-api:1.0

## 6. My Understanding of the Service Architecture

The service follows this workflow:

1. A client sends an HTTP request.
2. FastAPI receives the request.
3. Pydantic validates the incoming data.
4. The validated features are passed to the prediction logic.
5. The trained model generates the PM2.5 prediction.
6. FastAPI returns the prediction as a JSON response.

## 7. Technical Skills

Through my assigned Service Lead responsibilities, the relevant technologies and concepts include:

- Python
- FastAPI
- REST APIs
- Pydantic
- Pytest
- Docker
- JSON
- HTTP status codes
- Microservice architecture
- API testing and validation

## 8. Relevant Project Files

The following files are associated with my assigned area of responsibility:

| File | Purpose |
|---|---|
| app/main.py | FastAPI application and endpoints |
| app/schemas.py | Pydantic request and response schemas |
| tests/test_api.py | API integration tests |
| tests/test_validation.py | Validation tests |
| Dockerfile | Application containerization |
| requirements.txt | Project dependencies |

## 9. Conclusion

My assigned role as Service Lead focuses on the API layer connecting the trained machine learning model with external clients.

The service layer provides structured input validation, prediction endpoints, automated testing and containerization, helping make the machine learning application accessible and reproducible.

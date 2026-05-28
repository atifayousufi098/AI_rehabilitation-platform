# TODO - SQLAlchemy rehab DB integration

## Step 1: Repo understanding
- [x] Reviewed existing DB setup and current FastAPI routes.
- [x] Identified existing `services/core/database.py`, `services/models/user.py`, `services/models/session.py`.

## Step 2: Design + plan
- [x] Confirmed approach: add `services/models/rehab/` for new domain tables.
- [x] Confirmed new router `services/routes/rehab_exercises.py` for ingest + history.
- [x] Confirmed wiring into `services/main.py`.

## Step 3: Implement database layer
- [ ] (To do) Upgrade/adjust `services/core/database.py` for production-quality config + session dependency.

## Step 4: Add rehab ORM models
- [ ] Create `services/models/rehab/__init__.py`.
- [ ] Create ORM models:
  - [ ] patient.py
  - [ ] rehabilitation_session.py
  - [ ] exercise.py
  - [ ] exercise_frame.py
  - [ ] joint_angle.py
  - [ ] pose_landmark.py
  - [ ] imu_sensor_data.py
  - [ ] ai_analysis_result.py

## Step 5: Add Pydantic schemas
- [ ] Create `services/schemas/rehab/` package.
- [ ] Add schemas for ingest payloads and history responses.

## Step 6: Add CRUD layer
- [ ] Create `services/crud/rehab/`.
- [ ] Implement ingest persistence (bulk insert) and history query.

## Step 7: Add API router
- [ ] Create `services/routes/rehab_exercises.py`:
  - [ ] POST endpoint(s) for storing exercise metrics
  - [ ] GET endpoint(s) for retrieving patient exercise history
- [ ] Add request validation + error handling.

## Step 8: Wire into FastAPI app
- [ ] Update `services/main.py` to include the new router.

## Step 9: Examples + documentation
- [ ] Provide example JSON payloads and `requests` client code.
- [ ] Add explanatory docs on table purpose + relationships.

## Step 10: Operational recommendations
- [ ] Add notes for Alembic, Redis, async SQLAlchemy, WebSockets, Kafka/RabbitMQ, object storage, MLOps.


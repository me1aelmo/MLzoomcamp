import joblib
from fastapi import FastAPI
from pydantic import BaseModel, field_validator, Field
import pandas as pd

model = joblib.load('models/model.joblib')

app = FastAPI()

class Building(BaseModel):
    X2: float = Field(ge=514.5, le=808.5)   # surface_area
    X5: float                               # overall_height
    X7: float = Field(ge=0, le=0.4)         # glazing_area

    @field_validator('X5')
    @classmethod
    def check_height(cls, v):
        if v not in (3.5, 7.0):
            raise ValueError('X5 must be 3.5 or 7.0')
        return v

@app.post('/predict')
def predict(b: Building):
    input = pd.DataFrame({
        'surface_area' : [b.X2],
        'overall_height' : [b.X5],
        'glazing_area' : [b.X7] })
    heating_load, cooling_load = model.predict(input)[0]
    return {'heating_load': float(heating_load), 'cooling_load': float(cooling_load)}
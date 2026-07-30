import asyncio 
import json 
import time 
from pydantic import BaseModel, ValidationError 
from typing import Any, Dict, List, Optional, Union 
from openai import OpenAI




# Target Schema 
class ExtractionTarget(BaseModel):
    category: Optional[str] = None # category
    urgency: Optional[str] = None  # low, medium, high
    sentiment: Optional[str] = None # positive, neutral, negative
    summary: Optional[str] = None # short summary of customer issue
    requires_human: Optional[bool] = None # true or false


def validation_output(json_data):
    try:
        if isinstance(json_data, str):
            json_data = json.loads(json_data)

        # Validate the JSON data against the ExtractionTarget schema
        validated_data = ExtractionTarget(**json_data)
        return validated_data.dict()  # Return the validated data as a dictionary
    except (ValidationError, json.JSONDecodeError, TypeError) as e:
        # Handle validation errors
        print("Validation error:", e)
        return None  # or raise an exception, or return an error message



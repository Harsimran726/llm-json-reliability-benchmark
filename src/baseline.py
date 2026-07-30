import asyncio 
import json 
import time 
from pydantic import BaseModel, ValidationError 
from typing import Any, Dict, List, Optional, Union 
from openai import OpenAI
from validation import ExtractionTarget, validation_output
import os 
from dotenv import load_dotenv
load_dotenv()  # Load environment variables from .env file






class BaseConfiguration:
    model : str = "gpt-4o-mini"
    temperature : float = 0.0



class LLM:
    def __init__(self, config: BaseConfiguration):
        self.config = config
        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))  # Use the API key from environment variable

    def _usage_dict(self, response):
        usage = getattr(response, "usage", None)
        if usage is None:
            return {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
            }

        return {
            "prompt_tokens": getattr(usage, "prompt_tokens", 0) or 0,
            "completion_tokens": getattr(usage, "completion_tokens", 0) or 0,
            "total_tokens": getattr(usage, "total_tokens", 0) or 0,
        }

    def base_llm(self, x, return_usage=False):
        prompt = ''' 
        You are a customer-support text classification system.
        Read the customer message and extract the following fields:
        - category: the main issue type
        - urgency: low, medium, or high
        - sentiment: positive, neutral, or negative
        - summary: a short summary of the customer's issue
        - requires_human: true if a human agent should review the case, otherwise false

        Return only one valid JSON object.
        Do not include Markdown, code fences, explanations, or additional text.

        Return only one JSON object with exactly these keys:

{
      "category": "string",
      "urgency": "low | medium | high",
      "sentiment": "positive | neutral | negative",
      "summary": "string",
      "requires_human": true
}

Do not include Markdown, code fences, explanations, or additional text.


    
        ''' 
        messages = [
            {"role":"system","content":prompt},
            {
                "role":"user",
                "content": x
            }
        ]
        response = self.client.chat.completions.create(
            model=self.config.model,
            messages=messages,
            temperature=self.config.temperature,
        )

        content = response.choices[0].message.content.strip()
        if return_usage:
            return content, self._usage_dict(response)

        return content

    def structurd_llm(self,x, return_usage=False):
        try:
            prompt = ''' 
                                         You are a customer-support text classification system.
                                         Read the customer message and extract the following fields:
                                         - category: the main issue type
                                         - urgency: low, medium, or high
                                         - sentiment: positive, neutral, or negative
                                         - summary: a short summary of the customer's issue
                                         - requires_human: true if a human agent should review the case, otherwise false

                                         Return only one valid JSON object.
                                         Do not include Markdown, code fences, explanations, or additional text.

                                        Return only one JSON object with exactly these keys:

{
  "category": "string",
  "urgency": "low | medium | high",
  "sentiment": "positive | neutral | negative",
  "summary": "string",
  "requires_human": true
}

Do not include Markdown, code fences, explanations, or additional text.

                     ''' 
            messages = [
                         {"role":"system","content":prompt},
                         {
                             "role":"user",
                             "content": x
                         },

                     ]
            response = self.client.chat.completions.create(
                         model=self.config.model,
                         messages=messages,
                         temperature=self.config.temperature,
                         response_format={"type": "json_object"}
                     )

            validated = validation_output(response.choices[0].message.content.strip())
            if return_usage:
                return validated, self._usage_dict(response)

            return validated

        except ValidationError as e:
            print("Validation error:", e)
            if return_usage:
                return None, {
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0,
                }
            return None  # or raise an exception, or return an error message

    def structured_llm(self, x, return_usage=False):
        return self.structurd_llm(x, return_usage=return_usage)

    def structured_llm_retry(self, x, retries=1):
        retry_trace = []
        usage_total = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        }

        for attempt in range(retries + 1):
            result, usage = self.structured_llm(x, return_usage=True)
            usage_total["prompt_tokens"] += usage.get("prompt_tokens", 0)
            usage_total["completion_tokens"] += usage.get("completion_tokens", 0)
            usage_total["total_tokens"] += usage.get("total_tokens", 0)

            retry_trace.append({
                "attempt": attempt + 1,
                "status": "success" if result is not None else "failed",
                "token_usage": usage,
            })

            if result is not None:
                return result, retry_trace, usage_total

        return None, retry_trace, usage_total




from typing import List
from pydantic import BaseModel,Field

class Reflection(BaseModel):
    missing: str = Field(description="Critique of what is missing.")
    superfluous: str = Field(description="Critique of what is superfluous.")

class AnswerQuestion(BaseModel):
    "Answer the questions"  
    answer:str =Field(description="~250 words details answer to the questions.")
    reflection:Reflection = Field(description= "your reflection on the initial answer.")
    search_queries: List[str]= Field(description="1-3 search queries for reaserching improvments to addressthe critique of your current answer.")


class ReviseAnswer(AnswerQuestion):
    """Revise your orginal answer to your question."""
    references: List[str] = Field(
        description="citations motivating your updating answer"
    )





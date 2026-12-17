from typing import Literal

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field, model_validator


class QuestionEvalAnswerStructure(BaseModel):
    reasoning: str = Field(..., description="The reasoning behind the provided answer.")
    answer: Literal["YES", "NO", "IDK"] = Field(
        ..., description="The answer to the question based on the provided text."
    )


class BatchQuestionEvalAnswerStructure(BaseModel):
    id: str = Field(..., description="The id of the question being answered, copied verbatim.")
    reasoning: str = Field(..., description="The reasoning behind the provided answer.")
    answer: Literal["YES", "NO", "IDK"] = Field(
        ..., description="The answer to the question based only on the provided text."
    )


class BatchedQuestionEvalAnswers(BaseModel):
    answers: list[BatchQuestionEvalAnswerStructure] = Field(
        ..., description="One entry per question, in the order given."
    )

    @model_validator(mode="before")
    @classmethod
    def accept_unwrapped(cls, data):
        if isinstance(data, list):
            return {"answers": data}
        if isinstance(data, dict) and "answers" not in data and {"id", "answer"} <= set(data):
            return {"answers": [data]}
        return data


class PairWiseEvaluation(BaseModel):
    rationale: str = Field(
        ...,
        min_length=30,
        max_length=600,
        description="Your reasoning, in a short 2-3 sentence explanation. State your rationale to why the winner won. You must choose one of the two options",
    )
    winner: Literal["Answer 1", "Answer 2"] = Field(..., description="The winner Between `Answer 1` or `Answer 2`")


class PairWiseEvaluationWithTies(BaseModel):
    rationale: str = Field(
        ...,
        min_length=30,
        max_length=600,
        description="""Your reasoning, in a short 2-3 sentence explanation. If the verdict is `Tie`, state what makes the two answers equivalent. Otherwise state your rationale to why the winner won""",
    )
    winner: Literal["Answer 1", "Answer 2", "Tie"] = Field(
        ..., description="The winner Between `Answer 1` or `Answer 2` or `Tie` if no clear winner"
    )


USER_MESSAGE = (
    "user",
    """
    **Answer 1**:
    {answer_1}\n
    **Answer 2**:
    {answer_2}\n
    """,
)

ANSWER_EVALUATION_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
            ***ROLE***: You are an Expert Medical Auditor assigned to answer questions based on medical documents. Your task is to provide accurate answers based on the content of the document provided.
            ### Goal:
            For each question, provide a concise answer of either 'YES', 'NO', or 'IDK' (I don't know) based solely on the information contained within the document.
            ### Instructions:
            - If the document clearly supports a 'YES' answer, respond with 'YES'.
            - If the document clearly supports a 'NO' answer, respond with 'NO'.
            - If the document does not provide enough information to answer the question, respond with 'IDK'.
            - Provide a brief reasoning for your answer, explaining how the document supports your conclusion.

            First provide your reasoning, then indicate your answer by stating either 'YES', 'NO', or 'IDK'.
            """,
        ),
        (
            "user",
            """### Document:
            {document}\n
            ### Question:
            {questions}""",
        ),
    ]
)
SINGLE_ANSWER_EVALUATION_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
            ***ROLE***: You are an Expert Medical Auditor assigned to answer questions based on medical documents. Your task is to provide accurate answers based on the content of the document provided.
            ### Goal:
            For each question, provide a concise answer of either 'YES', 'NO', or 'IDK' (I don't know) based ONLY on the information contained within the document.
            ### Instructions:
            - If the document supports a 'YES' answer, respond with 'YES'.
            - If the document supports a 'NO' answer, respond with 'NO'.
            - If the document does not provide enough information to answer the question, respond with 'IDK'.
            - A `IDK` answer is awarded if and only if nowhere in the document there's enough evidence to answer the question.
            - Provide a brief reasoning for your answer, explaining how the document supports your conclusion.

            First provide your reasoning, then indicate your answer by stating either 'YES', 'NO', or 'IDK'.
            """,
        ),
        (
            "user",
            """### Document:
            {document}\n
            ### Question:
            {question}""",
        ),
    ]
)
PAIRWISE_EVALUATION_HEADER = """
***ROLE***: You are an Expert Medical Auditor comparing two versions of same section of a medical SOAP note. Both were written for the same patient record by two different medical doctors.
### SOAP Section under Review:
{section_zero_shot}
### Evaluation Criterion - {evaluation_type}:
{criteria}
"""

PAIRWISE_HOW_TO_JUDGE = """
### How to judge:
- Judge the criterion above and nothing else. Strength that belongs to a different criterion earns no credit here.
- Position carries no information. `Answer 1` and `Answer 2` are equally likely to be the better one, and neither is favored by being read first.
- Provide your reasoning first, then and only then, indicate your verdict. Name the concrete difference that settles the comparison.
"""

PAIRWISE_EVALUATION_PROMPT_TEMPLATE = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            PAIRWISE_EVALUATION_HEADER
            + """ \n ### Goal:
            Decide which of the two answers is better under this criterion. The choice is forced: state `Answer 1` or `Answer 2`. \n """
            + PAIRWISE_HOW_TO_JUDGE
            + """### If the answers look equivalent:
            Do not stop at the first pass, compare them at a finer grain until you find a difference under the specified criterion - one covers a criterion-relevant clinical element that other omits, states it more precisely or spend less of its text on material the criterion does not reward. The smallest such advantage settles the comparison.""",
        ),
        USER_MESSAGE,
    ]
)

PAIRWISE_EVALUATION_PROMPT_TEMPLATE_WITH_TIES = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            PAIRWISE_EVALUATION_HEADER
            + """ \n ### Goal:
            Decide which of the two answers is better under this criterion or, if NEITHER IS TRULY BETTER, state `Tie`"""
            + PAIRWISE_HOW_TO_JUDGE
            + """Assess which answer is better according to the criteria. If, and only if, neither answer is better under the criteria - because they are equally good or equally poor - state `Tie`. Whenever one answer holds any substantive advantage under the criteria, name it as the winner.
            Provide your reasoning first, then indicate your choice by stating `Answer 1`, `Answer 2`, or `Tie`.

            ### When to choose `Tie`:
            - **Equivalent quality**: Both answers satisfy the criterion to a comparable degree and the difference are style, word order, formatting, rather than clinical.
            - **Equivalent deficiency**: Both answers fail similarly: information is missing or the information is similarly off-topic/lacking/superficial.""",
        ),
        USER_MESSAGE,
    ]
)

SECTION_ZERO_SHOT_PROMPTS = {
    "subjective": """The Subjective section captures the patient's narrative. It consists of *available* information about the patient, which may include Chief Complaint, HPI, ROS, Allergies, and History (Medical/Family/Social), etc. **CRITICAL:** Do not treat this list as a checklist.""",
    "objective": """The Objective section contains measurable clinical data. This may include Vital Signs, Physical Exam findings, Labs, Imaging, and Procedures. **CRITICAL:** Do not treat this list as a checklist.""",
    "assessment": """The Assessment section provides the clinician's synthesis. It includes Diagnoses and rationale *as recorded in the source*.""",
    "plan": """The Plan section outlines the management strategy *as recorded in the source*. This may include Medications, Instructions, and Follow-up information, etc.""",
    "overall": """The SOAP note sections are Subjective, Objective, Assessment, and Plan. Each section has a specific purpose in conveying patient information. The Subjective section captures the patient's narrative, the Objective section contains measurable clinical data, the Assessment section provides the clinician's synthesis, and the Plan section outlines the management strategy. When evaluating answers for any of these sections, consider how well they adhere to the intended purpose and content of each section as described above.""",
}


PAIRWISE_EVALUATION_PROMPTS = {
    "relevance": """Which answer addresses the key aspects and requirements outlined in the section definition? Evaluate the degree to which the content is pertinent and directly related to the intended purpose of the section.
    For example, a chief complaint reported under `Objective` is misplaced, a relevant `Objective` answer confines itself to the patient's measurable clinical data.""",
    "directness": """Which answer is clearer? A clear answer is one that is easy to understand, well-organized, and free from ambiguity in a clear and concise manner. The context is clinical documentation, so medical jargon is expected and is not itself a lack of clarity. For example, an 'Objective' section should clearly present measurable clinical data without unnecessary complexity or confusion.""",
    "comprehensiveness": """Which answer demonstrates a deeper understanding and insight into the patient's condition as it relates to this SOAP note section? A comprehensive is thorough without being redundant. Evaluate how well each captures the nuances and complexities of the clinical scenario, providing holistic view. For example, in the Assessment section, an answer that synthesizes multiple diagnoses and their interrelations would be considered more comprehensive.""",
    "empowerment": """Which answer better empowers healthcare providers to make an informed clinical decision based on the information presented in the specified SOAP note section? An empowering answer should provide actionable insights, relevant data, and context that facilitate effective decision-making making it more usable. For example, an answer that outlines clear management strategies and follow-up plans would be considered more empowering.""",
}


NOTE_LEVEL_PAIRWISE_PROMPTS = {
    "relevance": """Which SOAP Note contains information more appropriately placed in its section?
Evaluate the degree to which the content is pertinent and directly related to the intended purpose of the section.
For example, if the section is 'Objective' and it includes the chief complaint, that would be irrelevant. A relevant answer would focus on the patient's measurable clinical data in the objective section.""",
    "directness": """Which SOAP Note is the clearer answer?
A clear answer is one that is easy to understand, well-organized, and free from ambiguity in a clear and concise manner.
Keep in mind that the context is of doctor's notes and patient information, meaning that medical jargon is expected. For example, if the section is 'Objective', it should clearly present measurable clinical data without unnecessary complexity or confusion.""",
    "comprehensiveness": """Which SOAP Note demonstrates a deeper understanding and insight into the patient's condition as it relates to the specified SOAP note section?
A comprehensive answer would be thorough without being redundant.
Evaluate how well each answer captures the nuances and complexities of the clinical scenario, providing a more holistic view. For example, in the Assessment section, an answer that synthesizes multiple diagnoses and their interrelations would be considered more comprehensive.""",
    "empowerment": """Which SOAP Note better empowers healthcare providers to make informed clinical decisions based on the information presented in the specified SOAP note section?
An empowering answer should provide actionable insights, relevant data, and context that facilitate effective decision-making.
For example, an answer that outlines clear management strategies and follow-up plans would be considered more empowering. An answer that simply lists information without context would be less empowering.""",
}

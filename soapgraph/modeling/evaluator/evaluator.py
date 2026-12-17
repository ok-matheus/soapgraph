from functools import cached_property

from langchain_core.runnables import (
    RunnableParallel,
)

from soapgraph.config import Config
from soapgraph.modeling.evaluator.prompting import (
    PAIRWISE_EVALUATION_PROMPT_TEMPLATE,
    PAIRWISE_EVALUATION_PROMPT_TEMPLATE_WITH_TIES,
    PAIRWISE_EVALUATION_PROMPTS,
    SECTION_ZERO_SHOT_PROMPTS,
    SINGLE_ANSWER_EVALUATION_PROMPT,
    PairWiseEvaluation,
    PairWiseEvaluationWithTies,
    QuestionEvalAnswerStructure,
)
from soapgraph.modeling.retrying import DEFAULT_CONCURRENCY, resilient_call


class Evaluator:  # pylint: disable=too-many-instance-attributes
    def __init__(self, llm=None, with_ties=False, criteria_prompts=None):
        self.models_dir = Config.models_dir
        if llm is None:
            raise ValueError("LLM must be provided for Evaluator")
        self._llm = llm
        self.max_retries = 3
        self.with_ties = with_ties
        self.pairwise_evaluation_prompt = (
            PAIRWISE_EVALUATION_PROMPT_TEMPLATE if not with_ties else PAIRWISE_EVALUATION_PROMPT_TEMPLATE_WITH_TIES
        )
        self.criteria_prompts = criteria_prompts or PAIRWISE_EVALUATION_PROMPTS
        self.pairwise_evaluation_schema = PairWiseEvaluation if not with_ties else PairWiseEvaluationWithTies
        self.branches = {}

    @cached_property
    def llm(self):
        return self._llm

    def reset_branch(self):
        self.branches = {}

    def add_pairwise_evaluation(self, section_name: str, answer_1: str, answer_2: str, prefix: str = "") -> dict:
        self.branches.update(
            {
                f"{prefix}{section_name}|{grade_type}": self.pairwise_evaluation_prompt.partial(
                    section_zero_shot=SECTION_ZERO_SHOT_PROMPTS[section_name],
                    answer_1=answer_1,
                    answer_2=answer_2,
                    criteria=criteria,
                    evaluation_type=grade_type,
                )
                | self.llm.with_structured_output(self.pairwise_evaluation_schema).with_retry(
                    stop_after_attempt=self.max_retries
                )
                for grade_type, criteria in self.criteria_prompts.items()
            }
        )

    def pairwise_evaluation(self, max_concurrency: int | None = None) -> dict:
        config = {"max_concurrency": max_concurrency} if max_concurrency else None
        return RunnableParallel(self.branches).invoke({}, config=config)

    def question_answer_evaluation(  # pylint: disable=too-many-arguments,too-many-positional-arguments
        self,
        work_units: list[dict],
        logger,
        question_answer_llm,
        max_concurrency: int = DEFAULT_CONCURRENCY,
    ) -> list[dict]:
        if not work_units:
            logger.info("No questions to generate this round")
            return []
        chain = SINGLE_ANSWER_EVALUATION_PROMPT | resilient_call(
            question_answer_llm.with_structured_output(QuestionEvalAnswerStructure, method="json_schema")
        )
        payloads = [{"document": unit["document"], "question": unit["question"]} for unit in work_units]
        responses = chain.batch(payloads, config={"max_concurrency": max_concurrency}, return_exceptions=True)
        chain_results = []
        for unit, response in zip(work_units, responses):
            if isinstance(response, Exception):
                logger.opt(exception=response).error(
                    f"{unit['doc_type']}: question {unit['id']} failed after retries: {response}"
                )
                continue
            chain_results.append(unit | {"answer": response.answer, "reasoning": response.reasoning})
        return chain_results

from soapgraph.config import Config
from soapgraph.modeling.generator.prompting import (
    GENERATIVE_PROMPT_TEMPLATES,
    QA_PROMPT_TEMPLATE,
)


class Generator:
    def __init__(self, llm):
        self.models_dir = Config.models_dir
        self.llm = llm or Config.evaluated_models[0].llm
        self.prompting_templates = GENERATIVE_PROMPT_TEMPLATES
        self.qa_prompting_template = QA_PROMPT_TEMPLATE
        self.chain = self.get_chain()

    def get_chain(self):
        return self.llm

    def generate_note(self, context: str, note_type: str) -> str:
        if note_type not in self.prompting_templates:
            raise ValueError(f"Unsupported note type: {note_type}")
        prompt = self.prompting_templates[note_type].format(context=context)
        response = self.llm.predict(prompt)
        return response

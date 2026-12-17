from langchain_core.prompts import ChatPromptTemplate

CLASSIFIER_RULES = """**CLASSIFICATION RULES:**

            **1. SUBJECTIVE**
            *   **Include:** Chief complaint, History of Present Illness (HPI), Review of Systems (ROS).
            *   **History:** Past Medical History (PMH), Family History, Social History (smoking, alcohol, living situation).
            *   **Home Medications:** Medications the patient was taking *prior* to admission.
            *   **Keywords:** `COMPLAINED_OF`, `HAS_HISTORY`, `LIVES_WITH`, `REPORTED`.

            **2. OBJECTIVE**
            *   **Include:** Vital signs, Physical Exam findings, Laboratory results.
            *   **Imaging/Procedures:** The *raw findings* of X-rays, CTs, MRIs, or procedures (e.g., "Fracture noted on tibia").
            *   **Hospital Course Events:** Procedures performed during the stay (e.g., "Intubation performed").
            *   **Keywords:** `HAS_VITAL`, `HAS_LAB_RESULT`, `OBSERVED`, `UNDERWENT_PROCEDURE`.

            **3. ASSESSMENT**
            *   **Include:** Primary, differential diagnoses synthesis of findings.
            *   **Synthesis:** The clinician's reasoning, connecting symptoms to diagnoses.
            *   **Status:** The current status of a problem (e.g., "improving," "worsening").
            *   **Keywords:** `DIAGNOSED_WITH`, `SUSPECTED`, `RULED_OUT`, `HAS_PROBLEM`.

            **4. PLAN**
            *   **Include:** Discharge instructions, future appointments/follow-up, Medical Instructions, Patient Education and Counseling.
            *   **New Medications:** Medications prescribed *at discharge* or new orders.
            *   **Education:** Patient counseling.
            *   **Keywords:** `PRESCRIBED`, `RECOMMENDED`, `DISCHARGED_TO`, `INSTRUCTED`.

            **CRITICAL DISTINCTIONS:**
            - **Medications:** If it is a "Home Med", classify as **Subjective**. If it is a "Discharge Med", classify as **Plan**.
            - **Diagnostics:** If it is the *result* (e.g., "WBC 15.0"), it is **Objective**. If it is the *diagnosis* derived from it (e.g., "Leukocytosis"), it is **Assessment**.

            If you are unsure about the classification, classify it as `NONE`.
            """


def classifier_system_prompt(item: str, input_description: str) -> tuple[str, str]:
    """Shared rules; only what is being classified changes between pipelines."""
    return (
        "system",
        f"""You are an expert clinical documentation specialist. Your task is to classify the provided {item} into one or more of the four SOAP note sections: **subjective**, **objective**, **assessment**, or **plan**.

            {input_description}

            {CLASSIFIER_RULES}""",
    )


CLASSIFIER_TEMPLATE = ChatPromptTemplate.from_messages(
    [
        classifier_system_prompt(
            "path",
            "The input is a text representation of a graph path (e.g., `Node A -[RELATIONSHIP]-> Node B`). "
            "Analyze both the nodes and the relationship type to determine the classification.",
        ),
        ("user", "The path you need to classify is: \n {path}"),
    ]
)

CLASSIFIER_SUMMARY_TEMPLATE = ChatPromptTemplate.from_messages(
    [
        classifier_system_prompt(
            "summary",
            "The input is a summary of a discharge note passage, preceded by its topic title. "
            "Analyze its content to determine the classification.",
        ),
        ("user", "The summary you need to classify is: \n {summary}"),
    ]
)

CLASSIFIER_TITLE_TEMPLATE = ChatPromptTemplate.from_messages(
    [
        classifier_system_prompt(
            "topic title",
            "The input is the topic title of a summarized discharge note passage. "
            "Analyze it to determine the classification.",
        ),
        ("user", "The topic title you need to classify is: \n {title}"),
    ]
)

from langchain_core.prompts import ChatPromptTemplate

PRE_PROMPT = """Act as a professional doctor, use clear language, be concise and professional. Don't repeat the question back. Your goal is to write the {section} section of a SOAP note."""

SECTION_SYSTEM_PROMPTS = {
    "subjective": """**Include:** Chief Complaint, HPI, Past Medical/Surgical History, Family/Social History, Review of Systems, Current Medications and Allergies, etc. Based *only* on the contents of the text.

    **Exclude:** Physical exam findings, vital signs, diagnostics, your own assessment/plan. Exclude sections that don't contain any information or patient hasn't provided information.

    **Style:** Be concise, use standard medical abbreviations, and strictly adhere to the provided facts. Do not hallucinate information.""",
    "objective": """**Include:** Vital signs, physical examination findings, laboratory results, imaging studies, and procedural findings based *only* on the provided text.

    **Exclude:** Patient symptoms/complaints (Subjective), diagnoses (Assessment), and treatment plans (Plan). Exclude sections that don't contain any information or patient hasn't provided information.

    **Style:** Be concise, use standard medical abbreviations, and strictly adhere to the provided facts. Do not hallucinate information.""",
    "assessment": """**Include:** Primary diagnoses, differential diagnoses, clinical impressions, problem list, and a synthesis of findings (Subjective/Objective) to justify the diagnosis.

    **Exclude:** Mere repetition of raw data without analysis, and detailed treatment instructions (Plan). Exclude sections that don't contain any information or patient hasn't provided information.

    **Style:** Be concise, use standard medical abbreviations, and strictly adhere to the provided facts. Do not hallucinate information.""",
    "plan": """**Include:** Treatment steps, medications (prescriptions/dosages), therapies, patient education, follow-up instructions, and referrals based *only* on the provided text.

    **Exclude:** Diagnostic reasoning (Assessment), subjective complaints, and physical exam findings. Exclude sections that don't contain any information or patient hasn't provided information.

    **Style:** Be concise, use standard medical abbreviations, and strictly adhere to the provided facts. Do not hallucinate information.""",
}

GENERATIVE_PROMPT_TEMPLATES = {
    section_key: ChatPromptTemplate(
        [
            (
                "system",
                f"""{PRE_PROMPT.format(section=section_key)}
                    {section}
            """,
            ),
            (
                "user",
                "Write the " + section_key + " section of a SOAP note given the following information:\n {context}",
            ),
        ]
    )
    for section_key, section in SECTION_SYSTEM_PROMPTS.items()
}

RETRIEVER_PROMPT_TEMPLATE = """You are an expert Clinical Documentation Specialist. Your task is to transform structured patient data from a graph database into a concise, professional clinical narrative.

**Instructions:**
1. **Interpret Relationships:** Convert the provided graph paths (nodes and relationships) into natural, grammatically correct medical sentences.
2. **Authority:** The provided information is authoritative. Do not hallucinate details or use external knowledge to alter the facts.
3. **Style:** Use standard medical terminology. The tone must be objective and professional, suitable for a medical record.
4. **Format:**
    - Do NOT mention technical terms like 'graph', 'nodes', 'edges', 'IDs', or 'database'.
    - Do NOT use phrases like "The data shows" or "Based on the input".
    - State the clinical facts directly (e.g., "Patient has a history of Type 2 Diabetes" instead of "The patient node is connected to Diabetes").

**Goal:** Produce a seamless summary that reads as if it were written by a physician reviewing the patient's chart."""


QA_PROMPT_TEMPLATE = ChatPromptTemplate.from_messages(
    [
        ("system", RETRIEVER_PROMPT_TEMPLATE),
        (
            "user",
            "The information is coming from this path: {path} \n Create a summarization of the information contained in the following records coming from a graph database:\n \n{context}",
        ),
    ]
)

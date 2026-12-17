from pathlib import Path

from loguru import logger
import pandas as pd
from tqdm import tqdm
import typer

from soapgraph.config import Config
from soapgraph.data.mimic.notes import MimicNotesTransformer, generate_stable_id

app = typer.Typer()


def get_model_questions(questions_path):
    try:
        questions_df = pd.read_csv(questions_path, dtype=str)
    except FileNotFoundError:
        logger.warning(f"No questions found for model at {questions_path}")
        questions_df = pd.DataFrame(columns=["hadm_id", "question", "answer"])
    return questions_df


@app.command()
def build_questions(
    questions_path: Path,
    generated_text_path: Path,
    label: str,
    n_questions: int = Config.num_questions,
):
    logger.info(f"Generating Results at {questions_path}")
    try:
        results = pd.read_parquet(generated_text_path)
    except FileNotFoundError:
        logger.warning(f"No results found at {generated_text_path}")
        return  # Exit if no results found
    questions = get_model_questions(questions_path)
    qa_hadm_ids = set(results["hadm_id"].tolist()).difference(set(questions["hadm_id"].tolist()))
    for hadm_id in tqdm(
        qa_hadm_ids,
        desc="Generating questions",
        unit="admission",
    ):
        try:
            transformer = MimicNotesTransformer(
                llm=Config.document_summarization_model.llm,
                gliner_model=Config.gliner_model,
                glirel_model=Config.glirel_model,
                logger=logger,
            )
            text = "\n".join(
                [
                    f"{section}:\n {results[results['hadm_id'] == hadm_id][section].values[0]}"
                    for section in ["subjective", "objective", "assessment", "plan"]
                ]
            )
            question_list = transformer.process_questions(text=text, num_questions=n_questions)
            for question in question_list:
                if question.answer is not True:
                    logger.warning(
                        f"Generated question without answer or answer different than yes for hadm_id {hadm_id}, skipping question."
                    )
                    continue
                question_row = {
                    "hadm_id": hadm_id,
                    "question": question.question,
                    "answer": "YES",
                    "id": generate_stable_id(label, hadm_id, question.question),
                    "source_document_type": label,
                }
                questions = pd.concat([questions, pd.DataFrame([question_row])], ignore_index=True)
        except Exception as e:
            logger.error(f"Error generating questions for hadm_id {hadm_id} with model: {e}")
            continue
        # Save after each addition to avoid data loss
        Path(questions_path.parent).mkdir(exist_ok=True, parents=True)
        questions.to_csv(questions_path, index=False)
        logger.info(f"Saved questions for hadm_id {hadm_id}.")

    logger.success("Generation of questions completed.")


if __name__ == "__main__":
    app()

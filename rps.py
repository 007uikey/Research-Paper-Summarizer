import sys
import fitz  # type: ignore # PyMuPDF
import re
from transformers import T5ForConditionalGeneration, T5Tokenizer # type: ignore
def extract_sections_from_pdf(pdf_path):
    try:
        doc = fitz.open(pdf_path)
        abstract = ""
        conclusion = ""
        in_abstract = False
        in_conclusion = False
        for page in doc:
            text = page.get_text()
            # Assuming abstract and conclusion are complete on one page each
            if 'Abstract' in text or 'ABSTRACT' in text or 'abstract' in text :
                abstract = text.split('Abstract')[-1].split('Introduction')[0]
            if 'Conclusion' in text or 'CONCLUSION' in text or 'conclusion' in text :
                conclusion = text.split('Conclusion')[-1].split('References')[0]
        return abstract.strip(), conclusion.strip()
    except Exception as e:
        print(f"Failed to open PDF file: {e}")
        sys.exit(1)



def preprocess_section(text):
    # Example: remove references section if it exists
    text = re.sub(r'References[\s\S]*', '', text)
    # Remove extra spaces and newlines
    text = ' '.join(text.split())
    return text

def load_model(model_name="t5-large"):
    tokenizer = T5Tokenizer.from_pretrained(model_name)
    model = T5ForConditionalGeneration.from_pretrained(model_name)
    return tokenizer, model

def summarize_text(text, tokenizer, model):
    inputs = tokenizer.encode("summarize: " + text, return_tensors="pt", max_length=612, truncation=True)
    summary_ids = model.generate(inputs, max_length=500, min_length=100, length_penalty=3.0, num_beams=4, early_stopping=True)
    summary = tokenizer.decode(summary_ids[0], skip_special_tokens=True)
    return summary


tokenizer, model = load_model()


def main(pdf_file):
    # Extract abstract and conclusion text
    abstract, conclusion = extract_sections_from_pdf(pdf_file)
    
    # Preprocess text
    preprocessed_abstract = preprocess_section(abstract)
    preprocessed_conclusion = preprocess_section(conclusion)
    
    # Summarize text
    summary_abstract = summarize_text(preprocessed_abstract, tokenizer, model)
    summary_conclusion = summarize_text(preprocessed_conclusion, tokenizer, model)
    
    print("Abstract Summary:", summary_abstract)
    print("Conclusion Summary:", summary_conclusion)


if __name__ == "__main__":
    pdf_path = sys.argv[1] if len(sys.argv) > 1 else "path_to_your_pdf.pdf"
    main(pdf_path)

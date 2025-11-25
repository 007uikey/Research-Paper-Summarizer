import sys
import fitz  # type: ignore # PyMuPDF

def extract_text_from_pdf(pdf_path):
    try:
        doc = fitz.open(pdf_path)
        text = ""
        for page in doc:
            text += page.get_text()
        return text
    except Exception as e:
        print(f"Failed to open PDF file: {e}")
        sys.exit(1)

def main():
    if len(sys.argv) < 2:
        print("Usage: python rps.py <path_to_pdf>")
        sys.exit(1)
    
    pdf_path = sys.argv[1]
    extracted_text = extract_text_from_pdf(pdf_path)
    print(extracted_text)  # Or process further

if __name__ == "__main__":
    main()

from flask import Flask, request, render_template
from rps import preprocess_section, summarize_text, extract_sections_from_pdf, tokenizer, model

app = Flask(__name__)

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        f = request.files['file']
        path = "./temp.pdf"
        f.save(path)

        # Process PDF
        abstract, conclusion = extract_sections_from_pdf(path)
        print("Extracted Abstract:", abstract[:500])  # Print first 500 chars
        print("Extracted Conclusion:", conclusion[:500])

        processed_abstract = preprocess_section(abstract)
        processed_conclusion = preprocess_section(conclusion)

        summary_abstract = summarize_text(processed_abstract, tokenizer, model)
        summary_conclusion = summarize_text(processed_conclusion, tokenizer, model)

        print("Summary Abstract:", summary_abstract)
        print("Summary Conclusion:", summary_conclusion)

        return render_template('result.html', original_abstract=processed_abstract[:500],
                               summary_abstract=summary_abstract, original_conclusion=processed_conclusion[:500],
                               summary_conclusion=summary_conclusion)
    return render_template('index.html')

if __name__ == '__main__':
    app.run(debug=True)
